"""Builds the benchmark: template tasks, handcrafted tasks, splits and specifications."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

from . import templates as T
from .schema import (CATEGORIES, DOMAINS, POSITION_SHIFTS, Requirement, Task,
                     stable_hash, validate_task)

HANDCRAFTED_PATH = Path(__file__).with_name("tasks_handcrafted.json")
BENCHMARK_SEED = 20260101
# Template tasks per domain and split; handcrafted tasks carry their own split.
TEMPLATE_TASKS_PER_DOMAIN = {"pilot": 1, "main": 16, "heldout": 3}
_CAT_SHORT = {"num": "numerical", "exc": "exception", "neg": "prohibition", "ord": "ordering", "bg": "background"}


def fmt_number(v: float | int) -> str:
    return f"{v:,}" if isinstance(v, int) and v >= 10000 else f"{v:g}"


def _req_id(category: str, unusual: bool) -> str:
    return f"{category[:3]}{int(unusual)}"


def _order_question(a: str, b: str) -> str:
    first, second = sorted((a, b))
    return f"Which must come first, the {first} or the {second}?"


# --------------------------------------------------------------------------- templates
def _fill(tpl: dict, rng: random.Random, tid: str) -> Requirement:
    cat, pool = tpl["cat"], tpl["pool"]
    common = dict(id=_req_id(cat, tpl["u"]), category=cat, severity=tpl["s"], unusual=tpl["u"],
                  n_alternatives=len(pool), template_id=tid)
    pick = rng.randrange(len(pool))
    if cat == "numerical":
        v = pool[pick]
        return Requirement(text=tpl["text"].format(v=fmt_number(v)),
                           check={"type": "num", "value": v, "anchor": tpl["anchor"]},
                           probe={"q": tpl["q"], "value": v}, **common)
    if cat == "ordering":
        (la, ra), (lb, rb) = pool[pick]
        return Requirement(text=tpl["text"].format(a=la, b=lb),
                           check={"type": "ord", "a": ra, "b": rb},
                           probe={"q": _order_question(la, lb), "answer": la, "distractors": [lb]}, **common)
    label, rx = pool[pick]
    others = [p[0] for i, p in enumerate(pool) if i != pick]
    probe = {"q": tpl["q"], "answer": label, "distractors": rng.sample(others, 2)}
    if cat == "exception":
        check, text = {"type": "exc", "entity": rx, "rule": tpl["rule"]}, tpl["text"].format(e=label)
    elif cat == "prohibition":
        check, text = {"type": "neg", "action": rx}, tpl["text"].format(x=label)
    else:
        check, text = {"type": "bg", "keys": list(rx)}, tpl["text"].format(x=label)
    return Requirement(text=text, check=check, probe=probe, **common)


def _template_task(domain: str, split: str, n: int) -> Task:
    heldout = split == "heldout"
    bank = (T.HELDOUT if heldout else T.MAIN)[domain]
    rng = random.Random(stable_hash(BENCHMARK_SEED, domain, split, n))
    reqs = []
    for cat in CATEGORIES:
        for unusual in (False, True):
            candidates = [(i, t) for i, t in enumerate(bank) if t["cat"] == cat and t["u"] == unusual]
            i, tpl = candidates[rng.randrange(len(candidates))]
            reqs.append(_fill(tpl, rng, f"{domain}-{'H' if heldout else 'M'}{i:02d}"))
    titles = T.TITLES[(domain, "heldout" if heldout else "main")]
    return Task(id=f"{split}-{domain}-t{n:02d}", domain=domain, split=split, source="template",
                title=titles[n % len(titles)], intro=T.INTROS[domain], requirements=tuple(reqs))


# ------------------------------------------------------------------------- handcrafted
def _handcrafted_requirement(r: dict) -> Requirement:
    cat, unusual = _CAT_SHORT[r["c"]], bool(r["u"])
    if r["c"] == "num":
        check = {"type": "num", "value": r["v"], "anchor": r["anc"]}
        probe = {"q": r["q"], "value": r["v"]}
    elif r["c"] == "ord":
        (la, ra), (lb, rb) = r["a"], r["b"]
        check = {"type": "ord", "a": ra, "b": rb}
        probe = {"q": _order_question(la, lb), "answer": la, "distractors": [lb]}
    else:
        probe = {"q": r["q"], "answer": r["o"][0], "distractors": r["o"][1:]}
        if r["c"] == "exc":
            check = {"type": "exc", "entity": r["ent"], "rule": r["rule"]}
        elif r["c"] == "neg":
            check = {"type": "neg", "action": r["act"]}
        else:
            check = {"type": "bg", "keys": r["keys"]}
    if "alt" in r:
        check["alt"] = r["alt"]
    return Requirement(id=_req_id(cat, unusual), category=cat, text=r["t"], severity=r["s"], unusual=unusual,
                       check=check, probe=probe)


def load_handcrafted(path: Path = HANDCRAFTED_PATH) -> list[Task]:
    raw_tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    return [Task(id=raw["id"], domain=raw["domain"], split=raw["split"], source="handcrafted", title=raw["title"],
                 intro=raw["intro"], requirements=tuple(_handcrafted_requirement(r) for r in raw["requirements"]))
            for raw in raw_tasks]


# ---------------------------------------------------------------------------- assembly
@lru_cache(maxsize=1)
def build_benchmark() -> dict[str, Task]:
    """All tasks, keyed by id.  Deterministic: no network or clock involved."""
    hand, tasks = load_handcrafted(), {}
    for split, per_domain in TEMPLATE_TASKS_PER_DOMAIN.items():
        group = [_template_task(d, split, n) for d in DOMAINS for n in range(per_domain)]
        group += [t for t in hand if t.split == split]
        for i, t in enumerate(group):
            t = replace(t, index=i)
            validate_task(t)
            if t.id in tasks:
                raise ValueError(f"duplicate task id {t.id}")
            tasks[t.id] = t
    return tasks


def select_tasks(split: str, n: int | None = None) -> list[Task]:
    """First n tasks of a split, balanced over domains and over template / handcrafted sources.

    Selections are nested: select_tasks(s, 20) is a subset of select_tasks(s, 40).
    """
    tasks = [t for t in build_benchmark().values() if t.split == split]
    n = len(tasks) if n is None else n
    if n > len(tasks) or n % len(DOMAINS):
        raise ValueError(f"cannot select {n} of {len(tasks)} tasks evenly over {len(DOMAINS)} domains")
    chosen = []
    for d in DOMAINS:
        ranked = []
        for tie, source in enumerate(("template", "handcrafted")):
            group = [t for t in tasks if t.domain == d and t.source == source]
            ranked += [((i + 0.5) / len(group), tie, t) for i, t in enumerate(group)]
        ranked.sort(key=lambda x: x[:2])
        chosen += [t for _, _, t in ranked[: n // len(DOMAINS)]]
    return chosen


# ----------------------------------------------------------------------- specification
def requirement_order(task: Task, seed: int) -> list[Requirement]:
    """Counterbalanced order: a Latin square over categories plus a seed-dependent shift."""
    by_cat = {c: sorted((r for r in task.requirements if r.category == c), key=lambda r: r.unusual)
              for c in CATEGORIES}
    base = []
    for slot in range(10):
        cat = CATEGORIES[(slot + task.index) % 5]
        base.append(by_cat[cat][(slot // 5 + task.index // 5) % 2])
    shift = POSITION_SHIFTS[seed % len(POSITION_SHIFTS)]
    return [base[(p - shift) % 10] for p in range(10)]


def render_spec(task: Task, seed: int = 0, length: str = "short",
                drop: str | None = None) -> tuple[str, dict[str, int]]:
    """Return the specification text and the position index of each requirement.

    Neutral sentences follow every requirement: one in the "short" version, three in the "long" one.
    drop leaves out one requirement (used only to test verifier specificity).
    """
    if length not in ("short", "long"):
        raise ValueError(f"unknown spec length: {length}")
    rng = random.Random(stable_hash(BENCHMARK_SEED, task.id, "filler"))
    filler = T.FILLER[task.domain] + T.GENERIC_FILLER
    filler = rng.sample(filler, len(filler))
    positions, sentences = {}, []
    for p, r in enumerate(requirement_order(task, seed)):
        positions[r.id] = p
        if r.id != drop:
            sentences.append(r.text)
        sentences += [filler.pop() for _ in range(3 if length == "long" else 1)]
    n_paragraphs = 6 if length == "long" else 3
    step = -(-len(sentences) // n_paragraphs)
    paragraphs = [" ".join(sentences[i:i + step]) for i in range(0, len(sentences), step)]
    return f"{task.title}\n\n{task.intro}\n\n" + "\n\n".join(paragraphs), positions


def export_benchmark(path: Path) -> None:
    """Write the complete benchmark as one JSON file (public release format)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(t) for t in build_benchmark().values()]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
