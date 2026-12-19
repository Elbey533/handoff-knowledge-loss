"""Traces -> CSV -> decay models, with a fake model that loses sentences at a known rate."""
import json
import random
import re
import sys

import numpy as np
import pandas as pd
import pytest

from src.agents.runner import ChainSpec, TraceStore, read_traces, run_chains
from src.benchmark.generator import select_tasks
from src.evaluation import metrics as M
from src.models.compressor import ExtractiveCompressor
from src.models.llm_backend import ResponseCache
from tests.fakes import FakeBackend, echo, received

sys.path.insert(0, "scripts")
import export_results_csv  # noqa: E402
import fit_decay_models  # noqa: E402
import validate_judge  # noqa: E402

KEEP = {"free": 0.8, "json": 0.95}


def lossy(r):
    if r.purpose != "handoff":
        return echo(r)
    sentences = re.split(r"(?<=[.])\s+", received(r.prompt).split("\n\n", 2)[-1])
    keep, rng = KEEP["json" if "JSON" in r.prompt else "free"], random.Random(r.seed)
    return " ".join(s for s in sentences if rng.random() < keep) or "Nothing."


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    chains = [ChainSpec("T", m, t.id, s, p, topo, "short", 900, 4, (2, 4), controls=p == "free_form")
              for m in ("m1", "m2") for t in select_tasks("main", 20) for s in (0, 1)
              for p, topo in (("free_form", "linear"), ("structured", "linear"), ("compression", "linear"),
                              ("free_form", "hub"))]
    store = TraceStore(out / "full" / "traces")
    run_chains(chains, FakeBackend(lossy, "fake:lossy"), ExtractiveCompressor(), ResponseCache(out / "cache"), store)
    return out / "full"


def test_fake_results_are_never_exported(run_dir):
    with pytest.raises(SystemExit, match="Refusing"):
        export_results_csv.load_traces(run_dir)


def test_pipeline(run_dir, monkeypatch, capsys):
    monkeypatch.setattr(export_results_csv, "load_traces", lambda d: read_traces(d / "traces"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(run_dir.parent)])
    export_results_csv.main()
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(run_dir.parent), "--bootstrap", "50"])
    fit_decay_models.main()
    csv = run_dir / "csv"
    long = pd.read_csv(csv / "survival_long.csv.gz")
    assert len(long) == 2 * 20 * 2 * (3 * 4 + 2) * 10

    hop = pd.read_csv(csv / "retention_by_hop.csv")
    free = hop[(hop["metric"] == "R") & (hop["model"] == "all") & (hop["protocol"] == "free_form")].set_index("k")
    for k in (1, 4):
        assert free["estimate"][k] == pytest.approx(0.8 ** k, abs=0.06)
        assert free["ci_low"][k] < free["estimate"][k] < free["ci_high"][k]

    contrasts = pd.read_csv(csv / "protocol_contrasts.csv")
    row = contrasts[(contrasts["a"] == "structured") & (contrasts["b"] == "free_form") & (contrasts["model"] == "all")
                    & (contrasts["outcome"] == "R") & (contrasts["k"] == 4)].iloc[0]
    assert row["diff"] == pytest.approx(0.95 ** 4 - 0.8 ** 4, abs=0.08) and row["p_holm"] < 0.01

    parameters = pd.read_csv(csv / "decay_model_parameters.csv")
    p = parameters[(parameters["decay_model"] == "geometric") & (parameters["outcome"] == "requirement")
                   & (parameters["protocol"] == "free_form") & (parameters["topology"] == "linear")
                   & (parameters["model"] == "all") & (parameters["category"] == "all")]["estimate"].item()
    assert p == pytest.approx(0.8, abs=0.03)

    info = pd.read_csv(csv / "information_retention.csv")
    assert (info["retained_bits"] <= info["source_bits"] + 1e-9).all()
    taxonomy = pd.read_csv(csv / "failure_taxonomy.csv")
    assert taxonomy.loc[taxonomy["n"].idxmax(), "mode"] == "omitted"     # whole sentences disappear
    for name in ("protocol_tradeoff", "topology_contrasts", "category_contrasts", "regression_loss", "task_success",
                 "decision_sheet_controls", "max_safe_chain_length", "feature_model_coefficients", "feature_model_cv",
                 "information_between_hops", "chain_metrics"):
        assert len(pd.read_csv(csv / f"{name}.csv")), name


def test_costs_follow_the_calls(run_dir):
    for t in read_traces(run_dir / "traces"):
        last = len(t["messages"]) - 1
        cost = M._cost(t, last)
        if t["topology"] == "linear":
            assert cost["total_tokens"] == sum(c["in"] + c["out"] for m in t["messages"] for c in m["calls"])
            assert cost["n_messages"] == 4
        else:                       # four assignments and the final message, not the final message for k = 2
            assert t["messages"][last]["kind"] == "final" and cost["n_messages"] == 5


def test_judge_validation_steps(run_dir, monkeypatch, capsys):
    monkeypatch.setattr(validate_judge, "load_traces", lambda d: read_traces(d / "traces"))
    folder = run_dir / "judge"
    validate_judge.sample(run_dir, folder, 60)
    items = pd.read_csv(folder / "items.csv").set_index("item")
    for i, name in enumerate(validate_judge.ANNOTATORS):
        sheet = pd.read_csv(folder / f"{name}.csv", encoding="utf-8-sig")
        assert list(sheet.columns) == ["item", "label", "requirement", "message"] and len(sheet) == 60
        with pytest.raises(SystemExit, match="no label"):
            validate_judge.read_labels(folder / f"{name}.csv")
        truth = sheet["item"].map(items["rules"]).map({"preserved": "preserved", "lost": "Lost", "undecided": "LOST"})
        sheet["label"] = np.where(np.arange(60) == i, "DISTORTED", truth)
        sheet.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig", sep=";" if i else ",")  # Excel variant
    validate_judge.score(folder, 0.7)
    result = json.loads((folder / "agreement.json").read_text())
    table = pd.read_csv(run_dir / "csv" / "judge_agreement.csv")
    assert result["judge_accepted"] is False                       # no judge labels yet
    assert table.loc[table["comparison"] == "rules vs humans", "kappa"].iloc[0] > 0.9
