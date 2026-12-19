"""Data model of the benchmark: atomic, automatically verifiable requirements."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

CATEGORIES = ("numerical", "exception", "prohibition", "ordering", "background")
DOMAINS = ("report", "analysis", "software", "support")
SPLITS = ("pilot", "main", "heldout")
REQS_PER_TASK = 10
# Position of a requirement among the ten requirements of a specification.
POSITION_BINS = {**{i: "start" for i in (0, 1, 2)},
                 **{i: "middle" for i in (3, 4, 5, 6)},
                 **{i: "end" for i in (7, 8, 9)}}
# Cyclic shift of the requirement order, indexed by seed.  Over seeds 0, 1 and 2
# the same requirement is therefore seen at different positions, which separates
# requirement type from requirement position.
POSITION_SHIFTS = (0, 3, 7)


@dataclass(frozen=True)
class Requirement:
    """One atomic requirement c in C.

    check : parameters of the deterministic verifier (see evaluation/verifiers.py)
    probe : decision question for the final executor
            {"q", "value"} for numbers, {"q", "answer", "distractors"} otherwise
    n_alternatives : size of the pool the value was drawn from (template tasks only);
            gives the source entropy log2(n) of the information-theoretic metric
    """
    id: str
    category: str
    text: str
    severity: int
    unusual: bool
    check: dict
    probe: dict
    n_alternatives: int | None = None
    template_id: str | None = None


@dataclass(frozen=True)
class Task:
    id: str
    domain: str
    split: str
    source: str            # "template" or "handcrafted"
    title: str
    intro: str
    requirements: tuple[Requirement, ...]
    index: int = 0         # running index inside the split, drives counterbalancing

    def requirement(self, rid: str) -> Requirement:
        return next(r for r in self.requirements if r.id == rid)


def validate_task(task: Task) -> None:
    """Raise ValueError if a task breaks the benchmark design."""
    if task.domain not in DOMAINS or task.split not in SPLITS:
        raise ValueError(f"{task.id}: unknown domain or split")
    if len(task.requirements) != REQS_PER_TASK:
        raise ValueError(f"{task.id}: expected {REQS_PER_TASK} requirements, got {len(task.requirements)}")
    for cat in CATEGORIES:
        reqs = [r for r in task.requirements if r.category == cat]
        if len(reqs) != 2 or {r.unusual for r in reqs} != {True, False}:
            raise ValueError(f"{task.id}: category '{cat}' needs one standard and one unusual requirement")
    for r in task.requirements:
        if r.severity not in (1, 2, 3):
            raise ValueError(f"{task.id}/{r.id}: severity must be 1, 2 or 3")
        if r.category == "numerical":
            if "value" not in r.probe:
                raise ValueError(f"{task.id}/{r.id}: numeric probe without value")
        elif len({r.probe["answer"], *r.probe["distractors"]}) != 1 + len(r.probe["distractors"]):
            raise ValueError(f"{task.id}/{r.id}: duplicated probe options")


def stable_hash(*parts: object, bits: int = 63) -> int:
    """Platform-independent hash used for seeds and identifiers."""
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> (64 - bits)


def stable_id(*parts: object, length: int = 16) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()[:length]
