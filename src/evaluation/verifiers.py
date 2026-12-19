"""Deterministic verifiers: is requirement c preserved in message m_j?

A message is split into units (sentences, bullets, JSON values).  A unit inherits its heading
or JSON key, so "Prohibitions: - contact by phone" still counts as a negative instruction.
Every verifier returns a Verdict with a failure mode, from which the failure taxonomy is built.

    omitted             nothing about the requirement is left
    value_dropped       the topic is mentioned, its number is gone
    value_corrupted     the topic is mentioned with a number that the specification does not contain
    value_detached      the number is there, its meaning is gone                      (needs judge)
    exception_dropped   the general rule survived without its exception
    scope_flattened     the exempt entity is mentioned, but not as an exception       (needs judge)
    polarity_lost       the prohibited action is mentioned without a prohibition      (needs judge)
    order_lost          both steps are mentioned without an order                     (needs judge)
    order_reversed      the steps are in the wrong order
    step_dropped        only one of the two steps is mentioned
    partially_kept      only part of the background fact is left                      (needs judge)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from ..benchmark.schema import Requirement

FAILURE_MODES = ("omitted", "value_dropped", "value_corrupted", "value_detached", "exception_dropped",
                 "scope_flattened", "polarity_lost", "order_lost", "order_reversed", "step_dropped", "partially_kept")
NEEDS_JUDGE = {"value_detached", "scope_flattened", "polarity_lost", "order_lost", "partially_kept"}
# Coarse classes used in the paper: how did the information disappear?
MODE_CLASS = {"omitted": "omission", "value_dropped": "generalisation", "exception_dropped": "generalisation",
              "step_dropped": "generalisation", "partially_kept": "generalisation", "value_detached": "distortion",
              "value_corrupted": "distortion", "scope_flattened": "distortion", "polarity_lost": "distortion",
              "order_lost": "distortion", "order_reversed": "distortion"}
ADDENDUM = "\nCorrections: "   # separates a message from the sender's correction (confirmation step)
WINDOW = 120   # maximum distance (characters) between a number (or step) and its topic inside one unit
CUE_WINDOW = 40   # maximum distance between an exception or negation cue and its target (see AUDIT below)
# AUDIT.  After the final run we read the stored messages next to the rule decisions and corrected the
# rules in both directions: singular forms of an entity, "free from" / "disabled" / "confidential" and
# "do not sign" were missed; a cue far away in a run-on (compressed) sentence was wrongly accepted; and a
# negation in an earlier clause turned "x before y" around.  No message was generated again.


@dataclass(frozen=True)
class Verdict:
    preserved: bool
    mode: str                  # "preserved" or one of FAILURE_MODES

    @property
    def needs_judge(self) -> bool:
        return self.mode in NEEDS_JUDGE


OK = Verdict(True, "preserved")


def _fail(mode: str) -> Verdict:
    return Verdict(False, mode)


# ------------------------------------------------------------------------ normalisation
_TRANS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": " - ", "‑": "-", "\u00a0": " ",
                        "\u202f": " ", "→": " -> ", "⇒": " -> ", "`": "", "*": "", "≤": " at most ", "≥": " at least "})


def normalise(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.translate(_TRANS).lower()).strip()


_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_NUM = re.compile(
    r"(?<![\w.])(\d{1,3}(?:[, ]\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)\s?(k\b|thousand\b|m\b(?=illion)|million\b)?")
_WORD_NUM = re.compile(r"\b(?:(" + "|".join(_TENS) + r")(?:[- ](" + "|".join(list(_WORDS)[1:10]) + r"))?|("
                       + "|".join(_WORDS) + r"))\b(\s(?:hundred|thousand|million)\b)?")


def number_spans(text: str) -> list[tuple[float, int, int]]:
    """All numbers in a normalised text as (value, start, end); understands 12,000 / 12 000 / 12k / twelve."""
    out = []
    for m in _NUM.finditer(text):
        raw, suffix = m.group(1), m.group(2)
        if re.fullmatch(r"\d{1,3}(?:[, ]\d{3})+(?:\.\d+)?", raw):
            value = float(re.sub(r"[, ]", "", raw))
        else:
            value = float(raw.replace(",", "."))
        if suffix in ("k", "thousand"):
            value *= 1e3
        elif suffix:
            value *= 1e6
        out.append((value, m.start(), m.end()))
    for m in _WORD_NUM.finditer(text):
        tens, unit, small, scale = m.groups()
        value = _TENS[tens] + (_WORDS[unit] if unit else 0) if tens else _WORDS[small]
        value *= {"hundred": 100, "thousand": 1e3, "million": 1e6}[scale.strip()] if scale else 1
        out.append((float(value), m.start(), m.end()))
    return out


def extract_numbers(text: str) -> set[float]:
    return {v for v, _, _ in number_spans(normalise(text))}


# ------------------------------------------------------------------------- segmentation
@dataclass(frozen=True)
class Unit:
    text: str                  # normalised sentence, bullet or JSON value
    prefix: str = ""           # normalised heading or JSON key path
    number: int | None = None  # position in a numbered list
    list_id: int = -1


_SENT = re.compile(r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bNo\.)(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])|;\s+|\s\|\s")
_BULLET = re.compile(r"^\s*(?:[-*•·▪]|(?:step\s*)?(\d{1,2})[.):])\s+", re.I)
_INLINE_STEP = re.compile(r"(?:(?<=\s)|^)\(?(\d{1,2})[.)]\s+(?=[A-Za-z])")


def salvage_json(text: str) -> dict | None:
    """Parse the first JSON object in a message; closes brackets of a truncated object."""
    start = text.find("{")
    if start < 0:
        return None
    body = text[start:]
    try:
        obj, _ = json.JSONDecoder(strict=False).raw_decode(body)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    stack, in_str, escape, cuts = [], False, False, []
    for i, ch in enumerate(body):
        if escape:
            escape = False
        elif in_str:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
                cuts.append((i + 1, tuple(stack)))
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
            cuts.append((i + 1, tuple(stack)))
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                break
            cuts.append((i + 1, tuple(stack)))
            if not stack:
                break
        elif ch in "0123456789el":
            cuts.append((i + 1, tuple(stack)))
    if in_str:         # the cut went through a string: keep its readable part
        tail = body.rstrip("\\")
        cuts.append((len(tail), ('"', *stack)))
    for end, st in sorted(cuts, key=lambda c: c[0], reverse=True)[:60]:
        quote, brackets = ('"', st[1:]) if st and st[0] == '"' else ("", st)
        candidate = body[:end] + quote + "".join(reversed(brackets))
        candidate = re.sub(r",(\s*[}\]])", r"\1", candidate)
        try:
            obj = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj:
            return obj
    return None


def _json_units(obj: object, path: str = "") -> list[Unit]:
    if isinstance(obj, dict):
        if path and all(not isinstance(v, (dict, list)) for v in obj.values()) and len(obj) > 1:
            joined = ", ".join(f"{k}: {v}" for k, v in obj.items() if v not in (None, ""))
            whole = [Unit(normalise(joined.replace("_", " ")), path)]
            return whole + [u for k, v in obj.items() for u in _json_units(v, f"{path} {k}".replace("_", " ").strip())]
        return [u for k, v in obj.items() for u in _json_units(v, normalise(f"{path} {k}".replace("_", " ")))]
    if isinstance(obj, list):
        return [u for v in obj for u in _json_units(v, path)]
    if obj is None or obj == "":
        return []
    return [Unit(u.text, f"{path} {u.prefix}".strip(), u.number, u.list_id) for u in _text_units(str(obj))]


def _text_units(text: str) -> list[Unit]:
    units, heading, list_id, last_no = [], "", 0, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        clean = re.sub(r"[*_#`]+", lambda m: "" if "_" not in m.group() else m.group(), line).strip()
        bullet = _BULLET.match(line)
        if not bullet and (line.startswith("#") or re.fullmatch(r"\*\*[^*]{1,80}\*\*", line)
                           or clean.endswith(":") and len(clean) < 90):
            heading = normalise(clean.strip("#: "))
            continue
        number = int(bullet.group(1)) if bullet and bullet.group(1) else None
        if bullet:
            line = line[bullet.end():]
            if number is not None:
                if last_no is None or number <= last_no:
                    list_id += 1
                last_no = number
        elif units and heading and not raw.startswith((" ", "\t")) and len(clean) > 90:
            heading = ""                       # a full paragraph ends the scope of a heading
        lead = re.match(r"^\**([^.:;]{3,60}?)\**:\**\s+(?=\S)", line)
        prefix = heading
        if lead and not re.search(r"\d$", lead.group(1)):
            prefix = f"{heading} {normalise(lead.group(1))}".strip()
        steps = list(_INLINE_STEP.finditer(line))
        if len(steps) >= 2 and number is None:  # "1) do A 2) do B" on one line
            list_id += 1
            bounds = [m.start() for m in steps] + [len(line)]
            if line[:bounds[0]].strip():
                units.append(Unit(normalise(line[:bounds[0]]), prefix))
            for m, end in zip(steps, bounds[1:]):
                units.append(Unit(normalise(line[m.end():end]), prefix, int(m.group(1)), list_id))
            continue
        for part in _SENT.split(line):
            if part and part.strip():
                units.append(Unit(normalise(part), prefix, number, list_id if number is not None else -1))
    return units


@dataclass(frozen=True)
class Message:
    """A parsed handoff message."""
    raw: str
    units: tuple[Unit, ...]
    flat: str = field(repr=False, default="")


@lru_cache(maxsize=4096)
def parse_message(text: str) -> Message:
    main, _, addendum = text.partition(ADDENDUM)
    obj = salvage_json(main) if main.lstrip()[:8].startswith(("{", "```")) else None
    if obj is not None:
        units = _json_units(obj) + _text_units(addendum)
    else:
        units = _text_units(text.replace("```", ""))
    return Message(text, tuple(units), normalise(re.sub(r"\s+", " ", text)))


# ----------------------------------------------------------------------------- matching
EXCEPTION_CUE = re.compile(
    r"\bexcept|\bexclu|\bexempt|\bother than\b|\bapart from\b|\baside from\b|\bunless\b|\bbut\b|\bsave for\b|\bonly\b"
    r"|\bnot\b|n't\b|\bno\b|\bnever\b|\bwithout\b|\bomit|\bskip|\bleav(?:e|ing) out|\bleft out|\bwaive|\bthough\b"
    r"|\bnon-|\bignor|\bkeep\b|\bminus\b|\bexcl\b")
_NOT_NEGATION = re.compile(r"\b(?:no|not) (?:later|more|less|fewer|longer|higher|lower|greater|only|just)\b(?: than)?"
                           r"|\bnot exceed\w*|\bno\. ?\d")
NEGATION_CUE = re.compile(
    r"\b(?:never|not|no|nor|none|cannot|without|avoid\w*|prohibit\w*|forbid\w*|forbidden|bann?(?:ed)?|disallow\w*"
    r"|refrain\w*|exclud\w*|excluding|omit\w*|skip|prevent\w*|zero|stop|free of|rather than|instead of|off-limits"
    r"|leav(?:e|ing) out|left out|kept? out|keep out|restrict\w*|unwanted|must-not|don'?ts?)\b|n't\b|❌|🚫")


# Wider set for scoring only; the protocols keep NEGATION_CUE, so their behaviour in the run is unchanged.
_SCORING_NEGATION = re.compile(NEGATION_CUE.pattern + r"|\bfree from\b|\bdisabl\w*|\bconfidential\b|\bhidden\b|\bhid(?:e|ing)\b")


def _distance(a: re.Match, b: re.Match) -> int:
    return max(b.start() - a.end(), a.start() - b.end(), 0)


def _near(unit: Unit, target: re.Pattern, cue: re.Pattern, mask: re.Pattern | None = None) -> bool:
    """Target occurs in the unit with a cue close by or in the heading / JSON key."""
    text = unit.text if mask is None else mask.sub(lambda m: " " * len(m.group()), unit.text)
    targets = list(target.finditer(unit.text))
    if not targets:
        return False
    if cue.search(unit.prefix):
        return True
    cues = list(cue.finditer(text))
    return any(_distance(t, c) <= CUE_WINDOW and not (t.start() <= c.start() and c.end() <= t.end())
               for t in targets for c in cues)


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I)


def _entity_rx(pattern: str) -> re.Pattern:
    """Literal plural entities also match their singular: 'parking passes' / 'the parking pass button'."""
    pattern = re.sub(r"(?<=[a-z](?:ss|ch|sh))es$", "(?:es)?", pattern)
    return _rx(re.sub(r"(?<=[a-z][a-rt-z])s$", "s?", pattern))


def _check_num(check: dict, msg: Message, spec_numbers: frozenset[float]) -> Verdict:
    value, anchor = float(check["value"]), _rx(check["anchor"])
    seen_value = seen_anchor = seen_foreign = False
    for u in msg.units:
        numbers = number_spans(u.text)
        hits = [(s, e) for v, s, e in numbers if abs(v - value) < 1e-9]
        anchors = [(m.start(), m.end()) for m in anchor.finditer(u.text)]
        if hits:
            seen_value = True
            if anchor.search(u.prefix) or any(max(a - e, s - b, 0) <= WINDOW for s, e in hits for a, b in anchors):
                return OK
        if anchors or anchor.search(u.prefix):
            seen_anchor = True
            seen_foreign |= any(v not in spec_numbers and any(max(a - e, s - b, 0) <= 40 for a, b in anchors)
                                for v, s, e in numbers)
    if seen_value:
        return _fail("value_detached")
    if seen_foreign:
        return _fail("value_corrupted")
    return _fail("value_dropped" if seen_anchor else "omitted")


def _check_exc(check: dict, msg: Message) -> Verdict:
    entity = _entity_rx(check["entity"])
    if any(_near(u, entity, EXCEPTION_CUE) for u in msg.units):
        return OK
    if entity.search(msg.flat):
        return _fail("scope_flattened")
    return _fail("exception_dropped" if _rx(check["rule"]).search(msg.flat) else "omitted")


def _check_neg(check: dict, msg: Message) -> Verdict:
    action = _entity_rx(check["action"])
    if any(_near(u, action, _SCORING_NEGATION, _NOT_NEGATION) for u in msg.units):
        return OK
    return _fail("polarity_lost" if action.search(msg.flat) else "omitted")


_FORWARD = r"\bbefore\b|\bprior to\b|\bthen\b|->|\s>\s|\bfollowed by\b|\bpreced\w*|\bahead of\b|\bnext\b|\bsubsequent\w*" \
           r"|\bafterwards?\b|\blater\b|\bfirst\b|\bearlier than\b"
_BACKWARD = r"\bafter\b|\buntil\b|\bonce\b|\bonly when\b|\bonly if\b|\bwhen\b|\bfollow(?:s|ing)\b|\brequir\w*|\bdepend\w*" \
            r"|\bpending\b|\bsubject to\b|\bunless\b|\bwithout\b|\bas soon as\b|\bupon\b"
_CONNECTOR = re.compile(f"(?P<f>{_FORWARD})|(?P<b>{_BACKWARD})")
_BEFORE = re.compile(r"\bbefore\b|\bprior to\b|\bahead of\b")
_PRE_AFTER = re.compile(r"\b(?:after|once|when|upon|following|as soon as|first|start with|begin with)\W+(?:[\w'/-]+\W+){0,4}$")
_PRE_BEFORE = re.compile(r"\b(?:before|prior to|ahead of)\W+(?:[\w'/-]+\W+){0,4}$")
_NEGATED = re.compile(r"(?:\b(?:not|never|cannot|no)|n't)\W+(?:[\w'/-]+\W+){0,3}$")   # "do not start x"


def order_relation(text: str, a: re.Pattern, b: re.Pattern) -> str | None:
    """'ab' if the text puts a before b, 'ba' for the opposite, None if it states no order."""
    found = None
    for ma in a.finditer(text):
        for mb in b.finditer(text):
            if ma.start() < mb.end() and mb.start() < ma.end():
                continue
            x, y, forward = (ma, mb, "ab") if ma.start() < mb.start() else (mb, ma, "ba")
            backward = "ba" if forward == "ab" else "ab"
            between, pre = text[x.end():y.start()], text[max(0, x.start() - 60):x.start()]
            pre = re.split(r"[.;]", pre)[-1]
            if len(between) > WINDOW + 40:
                continue
            connectors = list(_CONNECTOR.finditer(between))
            relation = None
            if connectors:
                last = connectors[-1]
                relation = forward if last.group("f") else backward
                if last.group("f") and _BEFORE.fullmatch(last.group()) and \
                        (_NEGATED.search(re.split(r",", pre)[-1]) or _NEGATED.search(between[:last.start()])):
                    relation = backward        # "do not start x before y"
            elif _PRE_BEFORE.search(pre):
                relation = backward            # "before x, y"
            elif _PRE_AFTER.search(pre):
                relation = forward             # "after x, y"
            if relation == "ab":
                return "ab"
            found = found or relation
    return found


def _check_ord(check: dict, msg: Message) -> Verdict:
    a, b = _rx(check["a"]), _rx(check["b"])
    relation = None
    texts = [f"{u.prefix}: {u.text}" if u.prefix else u.text for u in msg.units]
    texts += [f"{u.text.rstrip('.')} , {v.text}" for u, v in zip(msg.units, msg.units[1:])
              if not (a.search(u.text) and b.search(u.text)) and not (a.search(v.text) and b.search(v.text))]
    for t in texts:
        r = order_relation(t, a, b)
        if r == "ab":
            return OK
        relation = relation or r
    steps = [u for u in msg.units if u.number is not None]
    for u in steps:
        for v in steps:
            if u.list_id == v.list_id and u.number < v.number:
                if a.search(u.text) and b.search(v.text) and not a.search(v.text) and not b.search(u.text):
                    return OK
                if b.search(u.text) and a.search(v.text) and not b.search(v.text) and not a.search(u.text):
                    relation = relation or "ba"
    if relation == "ba":
        return _fail("order_reversed")
    has_a, has_b = bool(a.search(msg.flat)), bool(b.search(msg.flat))
    if has_a and has_b:
        return _fail("order_lost")
    return _fail("step_dropped" if has_a or has_b else "omitted")


def _check_bg(check: dict, msg: Message) -> Verdict:
    hits = [bool(_rx(k).search(msg.flat)) for k in check["keys"]]
    if all(hits):
        return OK
    return _fail("partially_kept" if any(hits) else "omitted")


def verify(req: Requirement, message: str, spec_numbers: frozenset[float] = frozenset()) -> Verdict:
    """Rule-based decision for one requirement and one message."""
    msg, check = parse_message(message), req.check
    if check.get("alt") and _rx(check["alt"]).search(msg.flat):
        return OK
    kind = check["type"]
    if kind == "num":
        return _check_num(check, msg, spec_numbers)
    return {"exc": _check_exc, "neg": _check_neg, "ord": _check_ord, "bg": _check_bg}[kind](check, msg)


# --------------------------------------------------------------------- decision sheet
def probe_options(req: Requirement, seed: int) -> list[str]:
    """Answer options in a seed-dependent order; the last option is always 'not specified'."""
    import random
    from ..benchmark.schema import stable_hash
    options = [req.probe["answer"], *req.probe["distractors"]]
    random.Random(stable_hash("probe", req.text, seed)).shuffle(options)
    return options + ["not specified"]


def score_probe(req: Requirement, answer: str | None, seed: int) -> str:
    """'correct', 'unspecified' (the executor notices the gap) or 'wrong' (a silent violation)."""
    text = normalise(answer or "")
    if not text:
        return "unspecified"
    if req.category == "numerical":
        numbers = [v for v, _, _ in number_spans(text)]
        if not numbers:
            return "unspecified"
        return "correct" if abs(numbers[0] - float(req.probe["value"])) < 1e-9 else "wrong"
    options = probe_options(req, seed)
    named = [o for o in options if normalise(o) in text]
    letter = re.match(r"\(?([a-d])(?:[).:]|\s*$|\s)", text)
    if len(named) == 1:
        choice = named[0]
    elif letter:
        choice = options[ord(letter.group(1)) - 97] if ord(letter.group(1)) - 97 < len(options) else "not specified"
    else:
        return "unspecified"
    if choice == "not specified":
        return "unspecified"
    return "correct" if choice == req.probe["answer"] else "wrong"


def parse_decision_sheet(text: str, n: int) -> list[str | None]:
    """Extract answers 1..n from lines such as '3. b' or '3: 12000'."""
    answers: list[str | None] = [None] * n
    for m in re.finditer(r"^\W*(?:q(?:uestion)?\s*)?(\d{1,2})\s*[.):=-]+\s*(.*)$", text, re.I | re.M):
        i = int(m.group(1)) - 1
        if 0 <= i < n and answers[i] is None and m.group(2).strip():
            answers[i] = m.group(2).strip("* \t")
    return answers
