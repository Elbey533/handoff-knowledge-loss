import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics as M
from src.evaluation.llm_judge import binary, judge_items, parse_labels
from src.models.llm_backend import ResponseCache
from tests.fakes import FakeBackend


def test_holm():
    assert np.allclose(M.holm([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan], equal_nan=True)
    assert M.holm([0.9, 0.8]).max() <= 1.0


def test_kappa():
    assert M.cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert M.cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0
    a, b = ["y"] * 25 + ["n"] * 25, ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert M.cohens_kappa(a, b) == pytest.approx(0.4)             # textbook example
    k, low, high = M.kappa_ci(a, b)
    assert low < k < high


def test_pareto():
    assert M.pareto_front([1, 2, 3, 2], [0.5, 0.9, 0.8, 0.7]) == [True, True, False, False]


def test_channel_bits():
    assert M.channel_bits(8, 0, 0) == 3
    assert M.channel_bits(8, 0, 1) == 0
    assert M.channel_bits(8, 0, 0.25) == pytest.approx(2.25)       # erasures remove bits proportionally
    assert M.channel_bits(8, 7 / 8, 0) == pytest.approx(0, abs=1e-9)   # output independent of input
    assert M.channel_bits(2, 0.11, 0) == pytest.approx(0.5, abs=0.001)  # binary symmetric channel
    assert M.channel_bits(2, 0.5, 0.5) == pytest.approx(1 * 0.5)   # every remaining symbol is flipped


def frame(n_tasks=40, effect=0.2, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for t in range(n_tasks):
        base = rng.normal(0.6, 0.1)
        for s in (0, 1):
            for p, shift in (("a", effect), ("b", 0.0)):
                for _ in range(10):
                    rows.append(("m", f"t{t}", s, p, float(rng.random() < base + shift), rng.integers(1, 4)))
    return pd.DataFrame(rows, columns=["model", "task_id", "seed", "protocol", "y", "w"])


def test_mean_ci_weighting_and_clusters():
    df = pd.DataFrame({"task_id": ["x", "x", "y", "y"], "y": [1, 0, 1, 1], "w": [3, 1, 1, 1]})
    assert M.mean_ci(df, "y")["estimate"] == 0.75
    assert M.mean_ci(df, "y", weight="w")["estimate"] == pytest.approx(5 / 6)
    ci = M.mean_ci(df, "y")
    assert ci["n_tasks"] == 2 and ci["ci_low"] == 0.5 and ci["ci_high"] == 1.0


def test_paired_contrast():
    r = M.paired_contrast(frame(), "protocol", "a", "b", "y")
    assert r["ci_low"] < 0.2 < r["ci_high"] and r["p"] < 0.001 and r["n_tasks"] == 40
    null = [M.paired_contrast(frame(20, 0.0, s), "protocol", "a", "b", "y", n_boot=10, n_perm=500)["p"] for s in range(60)]
    assert np.mean(np.array(null) < 0.05) < 0.15                   # no inflated false positives


def test_contrast_uses_matched_units_only():
    df = frame(10)
    df = df[~((df["task_id"] == "t0") & (df["protocol"] == "a"))]
    assert M.paired_contrast(df, "protocol", "a", "b", "y")["n_tasks"] == 9
    assert "t0" not in set(M.matched(df, "protocol")["task_id"])


def test_judge_discards_contradictions(tmp_path):
    assert parse_labels("1: PRESERVED\n2) **Lost**\n3 - distorted", 4) == ["PRESERVED", "LOST", "DISTORTED", None]
    assert [binary(x) for x in ("PRESERVED", "DISTORTED", "LOST")] == ["PRESERVED", "NOT_PRESERVED", "NOT_PRESERVED"]
    items = [(f"requirement {i}", "message") for i in range(4)]
    by_content = FakeBackend(lambda r: "\n".join(
        f"{n}: {'LOST' if line.endswith('2') else 'PRESERVED'}"
        for n, line in enumerate(r.prompt.split("Requirements:\n")[1].split("\n\n")[0].splitlines(), 1)))
    labels = judge_items(items, by_content, ResponseCache(tmp_path / "a"))
    assert labels[M.judge_key("requirement 2", "message")] == "LOST"
    assert sorted(labels.values()) == ["LOST", "PRESERVED", "PRESERVED", "PRESERVED"]
    by_position = FakeBackend(lambda r: "1: PRESERVED\n2: PRESERVED\n3: LOST\n4: LOST")   # a judge with position bias
    assert set(judge_items(items, by_position, ResponseCache(tmp_path / "b")).values()) == {None}
