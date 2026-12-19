"""Handoff protocols (Task 3).

free_form            natural-language message (baseline 1)
compression          received context + progress note, compressed to the budget (baseline 2)
structured           fixed-schema JSON message
structured_ledger    + persistent constraint ledger, written once and carried along unchanged
structured_confirm   + the receiver restates the requirements, the sender corrects
structured_verify    + lightweight verifier against the original specification
structured_full      + all three mechanisms

Every message has the same token budget.  Mechanisms are coroutines: they yield lists of
LLMRequest and receive lists of LLMResponse, so thousands of chains can share GPU batches.

Neither the ledger nor the lightweight verifier sees the benchmark annotations (requirement
list, verifier patterns, probes).  They only work with the text of the specification.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Generator

from ..benchmark.schema import stable_hash
from ..evaluation.verifiers import (ADDENDUM, EXCEPTION_CUE, NEGATION_CUE, _SENT, extract_numbers, normalise, salvage_json)
from ..models.compressor import Compressor
from ..models.llm_backend import LLMRequest, LLMResponse

Step = Generator[list[LLMRequest], list[LLMResponse], "Handoff"]
FIELDS = ("hard_constraints", "numerical_values", "exceptions", "prohibitions", "open_questions", "current_state")


@dataclass(frozen=True)
class ProtocolSpec:
    name: str
    base: str                  # "free_form", "compression" or "structured"
    ledger: bool = False
    confirm: bool = False
    verify: bool = False


PROTOCOLS = {p.name: p for p in (
    ProtocolSpec("free_form", "free_form"),
    ProtocolSpec("compression", "compression"),
    ProtocolSpec("structured", "structured"),
    ProtocolSpec("structured_ledger", "structured", ledger=True),
    ProtocolSpec("structured_confirm", "structured", confirm=True),
    ProtocolSpec("structured_verify", "structured", verify=True),
    ProtocolSpec("structured_full", "structured", ledger=True, confirm=True, verify=True),
)}

ROLES = {
    "Planner": "You break the work into steps and decide what has to happen.",
    "Analyst": "You study the available information and point out what matters.",
    "Producer": "You draft the core content of the work.",
    "Reviewer": "You check the state of the work and point out problems.",
    "Coordinator": "You align the contributions and keep the work moving.",
    "Editor": "You polish the work and prepare it for delivery.",
    "Manager": "You split the work up, assign it to specialists and collect their results.",
    "Team lead": "You lead a small team and assign work to its members.",
    "Executor": "You carry out the final step and deliver the result.",
}
WORKER_ROLES = ("Planner", "Analyst", "Producer", "Reviewer", "Coordinator", "Editor")


@dataclass
class ChainEnv:
    """Everything a chain needs besides its own state."""
    count_tokens: Callable[[str], int]
    truncate: Callable[[str, int], str]
    compressor: Compressor | None
    budget: int                        # token budget of one handoff message
    ledger_budget: int = 256
    seed_base: tuple = ()              # (task id, seed); shared by all protocols (common random numbers)
    temperature: float = 0.7
    top_p: float = 0.9

    @property
    def words(self) -> int:
        return int(self.budget * 0.7)

    def request(self, prompt: str, cap: int, purpose: str, *where: object) -> LLMRequest:
        return LLMRequest(prompt, cap, stable_hash(*self.seed_base, purpose, *where), purpose,
                          self.temperature, self.top_p)


@dataclass
class Handoff:
    body: str                          # message as transmitted (including an addendum)
    tokens: int
    truncated: bool                    # the draft was longer than the budget
    parse_ok: bool | None = None       # structured protocols: was the draft valid JSON?
    verifier_missing: list[int] | None = None   # flagged statements before and after the revision
    addendum: str | None = None
    calls: list[dict] = field(default_factory=list)

    def log(self, req: LLMRequest, res: LLMResponse) -> None:
        self.calls.append({"purpose": req.purpose, "in": res.prompt_tokens, "out": res.completion_tokens})


# ------------------------------------------------------------------------------ prompts
def quote(text: str) -> str:
    return f'"""\n{text}\n"""'


def _ledger_block(ledger: str | None) -> str:
    return f"\nConstraint ledger (fixed list that accompanies the whole task):\n{quote(ledger)}\n" if ledger else ""


def _intro(sender: str, context: str, source: str, ledger: str | None) -> str:
    return (f"You are the {sender} in a team of AI agents that completes a task step by step. {ROLES[sender]}\n\n"
            f"You received this {source}:\n{quote(context)}\n{_ledger_block(ledger)}\n")


def free_form_prompt(sender: str, receiver: str, context: str, source: str, ledger: str | None, words: int) -> str:
    return (_intro(sender, context, source, ledger)
            + f"Do your part of the work and then write the handoff message for the next agent, the {receiver}. "
              f"The next agent will see only your message. Write at most {words} words. "
              f"Reply with the handoff message only.")


def structured_prompt(sender: str, receiver: str, context: str, source: str, ledger: str | None, words: int) -> str:
    return (_intro(sender, context, source, ledger)
            + f"Do your part of the work and then fill in the handoff message for the next agent, the {receiver}. "
              f"The next agent will see only this message. Reply with one JSON object that has exactly these fields, "
              f"each a list of short strings:\n"
              f'"hard_constraints": conditions the work must meet, including the required order of steps\n'
              f'"numerical_values": limits, amounts and counts together with their meaning\n'
              f'"exceptions": cases that are exempt from a rule, together with the rule\n'
              f'"prohibitions": things that must not be done\n'
              f'"open_questions": points that are still unclear\n'
              f'"current_state": goal, background and progress of the work\n'
              f"Do not repeat an item in several fields. Write at most {words} words. Reply with the JSON object only.")


def note_prompt(sender: str, receiver: str, context: str) -> str:
    return (_intro(sender, context, "context", None)
            + f"Do your part of the work and then write a progress note for the next agent, the {receiver}, in at most "
              f"30 words. The context above will be passed on in compressed form, so do not repeat it. "
              f"Reply with the note only.")


def ledger_prompt(spec: str, words: int) -> str:
    return (f"Read this task brief:\n{quote(spec)}\n\n"
            f"List every requirement that the work has to respect: limits and other numbers, exceptions, prohibitions, "
            f"the order of steps, and the goal. Write one short line per requirement, at most {words} words in total. "
            f"Reply with the list only.")


def restate_prompt(receiver: str, message: str, ledger: str | None, words: int) -> str:
    return (_intro(receiver, message, "handoff message", ledger)
            + f"Restate in your own words every requirement that you will have to respect, as a short list of at most "
              f"{words} words. Reply with the list only.")


def check_prompt(sender: str, receiver: str, context: str, ledger: str | None, restated: str) -> str:
    return (_intro(sender, context, "information", ledger)
            + f"You handed the work over to the {receiver}, who understood the requirements as follows:\n"
              f"{quote(restated)}\n\n"
              f"If a requirement is missing or wrong, write a correction of at most 35 words for the {receiver}. "
              f"If everything is complete and correct, reply with the single word OK.")


def revise_prompt(message: str, missing: list[str], words: int, structured: bool) -> str:
    form = "Keep the JSON format and its fields. " if structured else ""
    return (f"You wrote this handoff message:\n{quote(message)}\n\n"
            f"A check against the original specification found that these statements are not reflected in it:\n"
            + "\n".join(f"- {m}" for m in missing)
            + f"\n\nRewrite the message so that it also covers these statements. {form}"
              f"Write at most {words} words. Reply with the message only.")


def report_prompt(worker: str, manager: str, assignment: str, ledger: str | None) -> str:
    return (_intro(worker, assignment, "assignment", ledger)
            + f"Do your part of the work and then report to the {manager} what you did, in at most 35 words. "
              f"Reply with the report only.")


# ----------------------------------------------------------------- lightweight verifier
_STOP = set("the a an and or of to in on at for with by from as is are be been was were that this these those it its "
            "must may can should will would has have had all every each any only more most than then when if into "
            "before after first not never no except other their there they them your you our we please".split())
_ORDER_CUE = re.compile(r"\bbefore\b|\bafter\b|\buntil\b|\bonce\b|\bfirst\b|\bthen\b|\bprior to\b")


def critical_statements(spec: str) -> list[str]:
    """Sentences of the specification that contain a number, negation, exception or ordering cue."""
    out = []
    for sentence in (s for line in spec.splitlines() for s in _SENT.split(line) if s and s.strip()):
        text = normalise(sentence)
        if extract_numbers(sentence) or NEGATION_CUE.search(text) or EXCEPTION_CUE.search(text) \
                or _ORDER_CUE.search(text):
            out.append(sentence.strip())
    return out


def _content_stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z][a-z'_-]{2,}", normalise(text)) if w not in _STOP}


def lightweight_check(statements: list[str], message: str, recall: float = 0.5) -> list[str]:
    """Statements that the message does not reflect: a number is absent or too few content words occur."""
    numbers, stems, missing = extract_numbers(message), _content_stems(message), []
    for s in statements:
        wanted = _content_stems(s)
        covered = len(wanted & stems) / len(wanted) if wanted else 1.0
        if covered < recall or not extract_numbers(s) <= numbers:
            missing.append(s)
    return missing


# --------------------------------------------------------------------------- mechanics
def canonical_json(text: str) -> tuple[str, bool]:
    """Compact JSON with exactly the six protocol fields, or the raw text if it cannot be parsed."""
    obj = salvage_json(text)
    if not obj or not any(f in obj for f in FIELDS):
        return text.strip(), False
    clean: dict[str, list] = {}
    for f in FIELDS:
        value = obj.get(f)
        if isinstance(value, dict):
            value = [f"{k}: {v}" if not isinstance(v, (dict, list)) else {k: v} for k, v in value.items()]
        elif not isinstance(value, list):
            value = [] if value in (None, "") else [value]
        clean[f] = [v for v in value if v not in (None, "", [], {})]
    return json.dumps(clean, ensure_ascii=False, separators=(", ", ": ")), True


def build_ledger(env: ChainEnv, spec: str) -> Generator[list[LLMRequest], list[LLMResponse], tuple[str, dict]]:
    """Extract the ledger once from the specification; it is never rewritten afterwards."""
    req = env.request(ledger_prompt(spec, int(env.ledger_budget * 0.7)), env.ledger_budget, "ledger")
    (res,) = yield [req]
    return res.text, {"purpose": "ledger", "in": res.prompt_tokens, "out": res.completion_tokens}


def send_handoff(env: ChainEnv, protocol: ProtocolSpec, spec: str, context: str, source: str, sender: str,
                 receiver: str, ledger: str | None, where: object) -> Step:
    """One handoff from sender to receiver under the given protocol."""
    h = Handoff("", 0, False)
    structured = protocol.base == "structured"
    cap = env.budget + 64              # room for code fences and indentation, which are not transmitted

    if protocol.base == "compression":
        if env.compressor is None:
            raise ValueError("the compression protocol needs a compressor")
        req = env.request(note_prompt(sender, receiver, context), 60, "note", where)
        (res,) = yield [req]
        h.log(req, res)
        h.body = env.compressor.compress(f"{context}\nProgress note: {res.text}", env.budget, env.count_tokens)
        h.tokens = env.count_tokens(h.body)
        return h

    prompt = (structured_prompt if structured else free_form_prompt)(sender, receiver, context, source, ledger, env.words)
    req = env.request(prompt, cap, "handoff", where)
    (res,) = yield [req]
    h.log(req, res)

    def finish(draft: str) -> tuple[str, bool, bool | None]:
        text, ok = canonical_json(draft) if structured else (draft, None)
        body = env.truncate(text, env.budget)
        return body, body != text, ok

    h.body, h.truncated, h.parse_ok = finish(res.text)

    if protocol.verify:
        statements = critical_statements(spec)
        missing = lightweight_check(statements, h.body)
        h.verifier_missing = [len(missing), len(missing)]
        if missing:
            req = env.request(revise_prompt(h.body, missing, env.words, structured), cap, "revise", where)
            (res,) = yield [req]
            h.log(req, res)
            body, truncated, ok = finish(res.text)
            left = len(lightweight_check(statements, body))
            if left < len(missing):    # keep the draft if the revision does not help
                h.body, h.truncated, h.parse_ok = body, truncated, ok
                h.verifier_missing[1] = left

    if protocol.confirm:
        req = env.request(restate_prompt(receiver, h.body, ledger, env.words), env.budget, "restate", where)
        (restated,) = yield [req]
        h.log(req, restated)
        req = env.request(check_prompt(sender, receiver, context, ledger, restated.text), 64, "check", where)
        (check,) = yield [req]
        h.log(req, check)
        if not re.match(r"\W*ok\b", check.text, re.I):
            h.addendum = check.text
            h.body = f"{h.body}{ADDENDUM}{check.text}"

    h.tokens = env.count_tokens(h.body)
    return h
