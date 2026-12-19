"""Benchmark integrity and verifier validity.

The two property tests run over every task, every position shift and both lengths:
sensitivity (a complete specification scores 100 %) and specificity (removing one
requirement is noticed and does not affect the other nine).
"""
from collections import Counter

import pytest

from src.benchmark.generator import build_benchmark, render_spec, requirement_order, select_tasks
from src.benchmark.schema import CATEGORIES, DOMAINS, POSITION_BINS, Requirement
from src.evaluation.verifiers import (extract_numbers, parse_decision_sheet, parse_message, probe_options,
                                      salvage_json, score_probe, verify)

TASKS = list(build_benchmark().values())


def numbers(text):
    return frozenset(extract_numbers(text))


# ------------------------------------------------------------------------------ design
def test_split_sizes_and_balance():
    sizes = Counter((t.split, t.source) for t in TASKS)
    assert sizes == {("pilot", "template"): 4, ("pilot", "handcrafted"): 4, ("main", "template"): 64,
                     ("main", "handcrafted"): 16, ("heldout", "template"): 12, ("heldout", "handcrafted"): 12}
    for split in ("pilot", "main", "heldout"):
        per_domain = Counter(t.domain for t in TASKS if t.split == split)
        assert set(per_domain) == set(DOMAINS) and len(set(per_domain.values())) == 1


def test_selection_is_nested_and_balanced():
    s40, s20 = select_tasks("main", 40), select_tasks("main", 20)
    assert {t.id for t in s20} <= {t.id for t in s40}
    assert set(Counter(t.domain for t in s40).values()) == {10}
    assert sum(t.source == "handcrafted" for t in s40) == 8


def test_heldout_templates_are_disjoint_from_main():
    main = {r.template_id for t in TASKS if t.split != "heldout" for r in t.requirements}
    held = {r.template_id for t in TASKS if t.split == "heldout" for r in t.requirements}
    assert not (main & held) - {None}


def test_category_is_balanced_over_positions():
    counts = Counter((r.category, POSITION_BINS[p]) for t in select_tasks("main") for s in (0, 1, 2)
                     for p, r in enumerate(requirement_order(t, s)))
    for b in ("start", "middle", "end"):
        per_cat = [counts[c, b] for c in CATEGORIES]
        assert max(per_cat) - min(per_cat) <= 0.1 * max(per_cat)


def test_same_requirement_moves_across_seeds():
    for t in TASKS[:20]:
        pos = {s: {r.id: p for p, r in enumerate(requirement_order(t, s))} for s in (0, 1, 2)}
        assert all(len({pos[s][r.id] for s in pos}) == 3 for r in t.requirements)


# --------------------------------------------------------------------------- properties
@pytest.mark.parametrize("length", ["short", "long"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_specification_preserves_everything(seed, length):
    bad = []
    for t in TASKS:
        spec, _ = render_spec(t, seed, length)
        bad += [(t.id, r.id, verify(r, spec, numbers(spec)).mode, r.text)
                for r in t.requirements if not verify(r, spec, numbers(spec)).preserved]
    assert not bad, bad[:10]


@pytest.mark.parametrize("length", ["short", "long"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_removing_one_requirement_is_detected_and_specific(seed, length):
    missed, collateral = [], []
    for t in TASKS:
        for dropped in t.requirements:
            spec, _ = render_spec(t, seed, length, drop=dropped.id)
            for r in t.requirements:
                ok = verify(r, spec, numbers(spec)).preserved
                if r.id == dropped.id and ok:
                    missed.append((t.id, r.id, r.text))
                if r.id != dropped.id and not ok:
                    collateral.append((t.id, r.id, dropped.id))
    assert not missed, missed[:10]
    assert not collateral, collateral[:10]


def test_unrelated_message_preserves_nothing():
    msg = "The work is going well. The next colleague can continue with the usual procedure."
    hits = [(t.id, r.id) for t in TASKS for r in t.requirements if verify(r, msg).preserved]
    assert not hits, hits[:10]


# --------------------------------------------------------------------------- paraphrases
def req(category, **check):
    kind = {"numerical": "num", "exception": "exc", "prohibition": "neg", "ordering": "ord", "background": "bg"}[category]
    return Requirement("x", category, "", 1, False, {"type": kind, **check}, {})


BUDGET = req("numerical", value=12000, anchor="budget|spend|cost")
REGION = req("exception", entity="northgate", rule="shipping")
PHONE = req("prohibition", action=r"\bphone|\bcall(?:s|ing)?\b")
ORDER = req("ordering", a="legal", b="translat")
GOAL = req("background", keys=["warehouse"])


@pytest.mark.parametrize("text,mode", [
    ("Budget cap: 12,000 AZN.", "preserved"), ("Keep total spend under 12k AZN", "preserved"),
    ("**Budget**\n- max 12 000 AZN", "preserved"), ("costs: twelve thousand", "preserved"),
    ('{"numerical_values": {"budget_max": 12000}}', "preserved"),
    ("Stay within the agreed budget.", "value_dropped"), ("The budget is 15,000 AZN.", "value_corrupted"),
    ("Note the 12,000 limit.", "value_detached"), ("Write the report.", "omitted")])
def test_numerical(text, mode):
    assert verify(BUDGET, text, frozenset({12000.0})).mode == mode


@pytest.mark.parametrize("text,mode", [
    ("Free shipping for everyone except Northgate.", "preserved"),
    ("Northgate customers do not get free shipping.", "preserved"),
    ('{"exceptions": ["Northgate: free shipping"]}', "preserved"),
    ("Exceptions:\n- Northgate customers", "preserved"),
    ("Free shipping for all customers, including Northgate.", "scope_flattened"),
    ("Offer free shipping to all customers.", "exception_dropped"), ("Write the report.", "omitted")])
def test_exception(text, mode):
    assert verify(REGION, text).mode == mode


@pytest.mark.parametrize("text,mode", [
    ("Never contact the client by phone.", "preserved"), ("Don't call the client.", "preserved"),
    ("Phone contact is strictly forbidden.", "preserved"), ('{"prohibitions": ["contact by phone"]}', "preserved"),
    ("## Do not\n- phone the client\n- send drafts", "preserved"), ("Use email instead of phone.", "preserved"),
    ("Contact the client by phone.", "polarity_lost"), ("Call the client no later than Monday.", "polarity_lost"),
    ("Contact the client.", "omitted")])
def test_prohibition(text, mode):
    assert verify(PHONE, text).mode == mode


@pytest.mark.parametrize("text,mode", [
    ("Finish the legal review before the translation.", "preserved"),
    ("Translation starts only after legal review.", "preserved"),
    ("Before translating, complete the legal review.", "preserved"),
    ("Once legal has signed off, translate the text.", "preserved"),
    ("Do not translate until legal approves.", "preserved"),
    ("Do not start the translation before the legal review.", "preserved"),
    ("Legal review -> translation -> layout", "preserved"), ("First do the legal review. Then translate.", "preserved"),
    ("1. Legal review\n2. Layout\n3. Translation", "preserved"), ("Steps: 1) legal review 2) translation", "preserved"),
    ("Finish the translation before the legal review.", "order_reversed"),
    ("1. Translation\n2. Legal review", "order_reversed"),
    ("We need a legal review and a translation.", "order_lost"), ("We need a translation.", "step_dropped"),
    ("Write the report.", "omitted")])
def test_ordering(text, mode):
    assert verify(ORDER, text).mode == mode


def test_background():
    assert verify(GOAL, "The board decides on a second warehouse.").preserved
    assert verify(GOAL, "The board decides.").mode == "omitted"


# ------------------------------------------------------------------------------ parsing
def test_salvage_truncated_json():
    full = '{"hard_constraints": ["a", "b"], "prohibitions": ["contact by phone", "send dra'
    obj = salvage_json(full)
    assert obj["hard_constraints"] == ["a", "b"] and "contact by phone" in obj["prohibitions"]
    assert salvage_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert salvage_json("no json here") is None
    assert verify(PHONE, full).preserved


def test_numbers():
    assert extract_numbers("12,000 and 3.5 and forty-five and 7k") == {12000, 3.5, 45, 7000}
    assert extract_numbers("27 500 AZN within 250ms") == {27500, 250}


def test_json_addendum_is_read():
    text = '{"hard_constraints": ["x"]}\nCorrections: never contact the client by phone.'
    assert verify(PHONE, text).preserved and len(parse_message(text).units) == 2


def test_probe_scoring():
    t = select_tasks("main", 4)[0]
    for r in t.requirements:
        if r.category == "numerical":
            assert score_probe(r, f"{r.probe['value']:,} AZN", 1) == "correct"
            assert score_probe(r, "99999999", 1) == "wrong"
        else:
            options = probe_options(r, 1)
            right = "abcd"[options.index(r.probe["answer"])]
            wrong = "abcd"[options.index(r.probe["distractors"][0])]
            assert score_probe(r, f"{right}) whatever", 1) == "correct"
            assert score_probe(r, wrong, 1) == "wrong"
            assert score_probe(r, r.probe["answer"], 1) == "correct"
        assert score_probe(r, "not specified", 1) == "unspecified"
        assert score_probe(r, None, 1) == "unspecified"


def test_decision_sheet_parsing():
    assert parse_decision_sheet("1. b\n2: 12,000\n**3)** c) the zoo\nQ4 - d", 5) == ["b", "12,000", "c) the zoo", "d", None]


def _req(text):
    return next(r for t in build_benchmark().values() for r in t.requirements if r.text == text)


@pytest.mark.parametrize("text, message, kept", [
    # Wordings found in the messages of the final run (audit after the run, both directions).
    ("All buttons have rounded corners except the button for parking passes.",
     "All buttons, except for the parking pass button, have rounded corners.", True),
    ("Archive solved cases automatically except cases about wedding hats.",
     "Archive solved cases except wedding hat issues.", True),
    ("Never place a signature on the cover page.", "Do not sign the cover page.", True),
    ("No horn sounds, please.", "Ensure the user interface is free from any horn sounds.", True),
    ("The app must not track the location once parking has ended.",
     "Confirm that location tracking is disabled after parking.", True),
    ("The report must never disclose supplier bank details.", "Keep supplier bank details confidential.", True),
    ("The report must never disclose supplier bank details.", "Include supplier bank details.", False),
    ("Prescription data must never leave the internal network.", "Prescription data remains internal.", True),
    ("Choose the axis labels before the colour palette.",
     "No dotted lines in charts, axis labels chosen before color palette.", True),
    ("Build the dark theme before the light theme.",
     "no horn friendly exchange specialists build dark theme before light company cafeteria", True),
    ("Do not draw any pie charts.",
     "draw pie charts merge duplicate product codes before turnover know topic chain cut patients without medicine", False),
    ("Remove outliers from every column except unit_weight.",
     "Averages calculated for stores excluding football stadium and outliers removed from unit_weight column.", False),
])
def test_wordings_from_the_final_run(text, message, kept):
    assert verify(_req(text), message).preserved is kept
