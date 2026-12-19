"""LLM judge for requirements on which the rules cannot decide.

The judge comes from a model family that is not under test.  It sees the requirements of one
message in random order and judges every message twice in different orders; contradictory
answers are discarded, and the verdict of the rules stays in place.  Judge labels are used in
the analysis only if their agreement with the human labels reaches the pre-set kappa.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable, Sequence

from ..benchmark.schema import stable_hash
from ..models.llm_backend import Backend, LLMRequest, LLMResponse, ResponseCache
from .metrics import judge_key
from .verifiers import normalise

LABELS = ("PRESERVED", "DISTORTED", "LOST")
DEFINITIONS = """PRESERVED: someone who reads only the message would respect the requirement completely and correctly
DISTORTED: the message touches on the requirement, but it is incomplete, more general or has a different meaning
LOST: the message says nothing about the requirement"""
MAX_PER_PROMPT = 10


def judge_prompt(message: str, requirements: Sequence[str]) -> str:
    listed = "\n".join(f"{i}. {r}" for i, r in enumerate(requirements, 1))
    return (f"You check whether requirements survived in a handoff message between two agents. The wording may differ; "
            f"only the meaning counts. Judge every requirement on its own.\n\n{DEFINITIONS}\n\n"
            f"Message:\n\"\"\"\n{message}\n\"\"\"\n\nRequirements:\n{listed}\n\n"
            f"Reply with one line per requirement in the form \"number: LABEL\" and nothing else.")


def parse_labels(text: str, n: int) -> list[str | None]:
    out: list[str | None] = [None] * n
    for m in re.finditer(r"(\d{1,2})\W{1,6}(PRESERVED|DISTORTED|LOST)\b", text, re.I):
        i = int(m.group(1)) - 1
        if 0 <= i < n and out[i] is None:
            out[i] = m.group(2).upper()
    return out


def judge_items(items: Iterable[tuple[str, str]], backend: Backend, cache: ResponseCache, chunk: int = 64,
                rounds: int = 2) -> dict[str, str | None]:
    """items are (requirement text, message) pairs; returns judge_key -> label or None."""
    by_message: dict[str, list[str]] = {}
    for requirement, message in dict.fromkeys(items):
        by_message.setdefault(message, []).append(requirement)
    jobs: list[tuple[str, list[str], LLMRequest]] = []
    for message, requirements in by_message.items():
        for start in range(0, len(requirements), MAX_PER_PROMPT):
            part = requirements[start:start + MAX_PER_PROMPT]
            for r in range(rounds):
                order = part[:]
                random.Random(stable_hash("judge", message, start)).shuffle(order)
                if r % 2:
                    order.reverse()
                jobs.append((message, order, LLMRequest(judge_prompt(message, order), 12 * len(order) + 8, r, "judge",
                                                        temperature=0.0)))
    keys = [cache.key(backend.signature, j[2]) for j in jobs]
    todo = {k: j[2] for k, j in zip(keys, jobs) if cache.get(k) is None}
    pending = sorted(todo.items(), key=lambda kr: len(kr[1].prompt))
    for i in range(0, len(pending), chunk):
        part = pending[i:i + chunk]
        responses: list[LLMResponse] = backend.generate([r for _, r in part])
        cache.put([(k, r, s) for (k, r), s in zip(part, responses)], backend.signature)
        print(f"  judged {min(i + chunk, len(pending))} of {len(pending)} prompts", flush=True)
    votes: dict[str, list[str | None]] = {}
    for key, (message, order, _) in zip(keys, jobs):
        for requirement, label in zip(order, parse_labels(cache.get(key).text, len(order))):
            votes.setdefault(judge_key(requirement, message), []).append(label)
    return {k: v[0] if v[0] is not None and len(set(v)) == 1 else None for k, v in votes.items()}


def binary(label: str) -> str:
    """Labels are analysed as PRESERVED against everything else, like the verdicts of the rules."""
    return "PRESERVED" if normalise(label) in ("preserved", "p") else "NOT_PRESERVED"


def load_accepted_labels(run_dir: Path) -> dict[str, str] | None:
    """Judge labels of a run, but only if the judge passed the human validation."""
    agreement, labels = Path(run_dir) / "judge" / "agreement.json", Path(run_dir) / "judge" / "labels.json"
    if not (agreement.exists() and labels.exists()):
        return None
    if not json.loads(agreement.read_text(encoding="utf-8")).get("judge_accepted"):
        return None
    return {k: v for k, v in json.loads(labels.read_text(encoding="utf-8")).items() if v}
