"""Turn the traces of a run into CSV tables (see results/README.md for the columns).

    python scripts/export_results_csv.py --pilot      also chooses the message budget
    python scripts/export_results_csv.py              full experiment

Every number in the paper comes from these files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.runner import read_traces  # noqa: E402
from src.benchmark.schema import CATEGORIES  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.evaluation.llm_judge import load_accepted_labels  # noqa: E402
from src.modeling.decay_models import fit_logistic  # noqa: E402

CONFIGS = {"pilot": "pilot.yaml", "full": "full_experiment.yaml", "smoke": "smoke.yaml"}


def load_traces(run_dir: Path) -> list[dict]:
    traces = read_traces(run_dir / "traces")
    if not traces:
        sys.exit(f"No finished chains in {run_dir / 'traces'}. Run scripts/run_experiments.py first.")
    fake = {t["backend"] for t in traces if not t["backend"].startswith(("hf:", "anthropic:", "openai:", "openrouter:"))}
    if fake:
        sys.exit(f"Refusing to export traces of a test backend: {sorted(fake)}")
    return traces


def calibrate(long: pd.DataFrame, rule: dict) -> dict:
    """Message budget whose free-form one-hop retention is closest to the pre-set target."""
    d = long[(long["protocol"] == rule["protocol"]) & (long["topology"] == "linear") & (long["k"] == 1)]
    per_model = d.groupby(["budget", "model"])["retained"].mean().unstack()
    mean = per_model.mean(axis=1)
    chosen = int((mean - rule["target_retention"]).abs().idxmin())
    return {"message_budget": chosen, "rule": rule, "one_hop_retention": {str(b): float(v) for b, v in mean.items()},
            "per_model": {str(b): {m: float(x) for m, x in row.items()} for b, row in per_model.iterrows()},
            "truncated_share": {str(b): float(v) for b, v in d.groupby("budget")["truncated"].mean().items()}}


def with_holm(table: pd.DataFrame, family: list[str]) -> pd.DataFrame:
    """Holm correction inside every family of tests."""
    if table.empty:
        return table
    table["p_holm"] = table.groupby(family)["p"].transform(lambda p: M.holm(p.to_numpy()))
    return table


def retention_tables(linear: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tasks 1 and 2 on linear chains with short specifications."""
    pooled, out = M.add_pooled(linear), {}
    by = ["split", "protocol", "model"]

    def both(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        plain = M.summarise(frame, keys, "retained").assign(metric="R")
        weighted = M.summarise(frame, keys, "retained", weight="severity").assign(metric="R_weighted")
        body = M.summarise(frame, keys, "in_message").assign(metric="R_message_only")
        return pd.concat([plain, weighted, body], ignore_index=True)
    out["retention_by_hop"] = both(pooled, [*by, "k"])
    for name, column in (("category", "category"), ("position", "position_bin"), ("severity", "severity"),
                         ("domain", "domain"), ("unusual", "unusual"), ("source", "source")):
        out[f"retention_by_{name}"] = M.summarise(pooled, [*by, column, "k"], "retained")
    out["retention_by_category_position"] = M.summarise(pooled, [*by, "category", "position_bin", "k"], "retained")
    out["retention_by_category_unusual"] = M.summarise(pooled, [*by, "category", "unusual", "k"], "retained")
    out["loss_per_handoff"] = M.transition_rates(pooled, [*by, "k"])
    out["loss_by_sender_role"] = M.transition_rates(pooled, [*by, "sender"])
    out["loss_by_category"] = M.transition_rates(pooled, [*by, "category"])
    return out


def category_contrasts(linear: pd.DataFrame) -> pd.DataFrame:
    """Each category against the other four, and unusual against standard content, inside the same messages."""
    rows, free = [], linear[(linear["protocol"] == "free_form") & (linear["split"] != "heldout")]
    for model, g in M.add_pooled(free).groupby("model"):
        for k, d in g.groupby("k"):
            for c in CATEGORIES:
                x = d.assign(group=np.where(d["category"] == c, c, "other categories"))
                rows.append({"family": "category", "model": model, "k": k, "category": c,
                             **M.paired_contrast(x, "group", c, "other categories", "retained")})
            for c in ("all", *CATEGORIES):
                x = d if c == "all" else d[d["category"] == c]
                x = x.assign(group=np.where(x["unusual"] == 1, "unusual", "standard"))
                rows.append({"family": "unusual", "model": model, "k": k, "category": c,
                             **M.paired_contrast(x, "group", "unusual", "standard", "retained")})
            for a, b in (("middle", "start"), ("middle", "end"), ("start", "end")):
                rows.append({"family": "position", "model": model, "k": k, "category": "all",
                             **M.paired_contrast(d, "position_bin", a, b, "retained")})
    return with_holm(pd.DataFrame(rows), ["family", "model", "k"])


def protocol_contrasts(chains: pd.DataFrame) -> pd.DataFrame:
    """Every protocol against free-form, and every mechanism against the plain structured message."""
    rows, present = [], [p for p in M.PROTOCOLS if p in set(chains["protocol"])]
    pairs = [(p, "free_form") for p in present if p != "free_form"]
    pairs += [(p, "structured") for p in present if p.startswith("structured_")]
    pairs += [("structured_full", "compression")] if {"structured_full", "compression"} <= set(present) else []
    for (split, k), g in chains.groupby(["split", "k"]):
        for a, b in pairs:
            d = M.matched(g, "protocol", [a, b]) if {a, b} <= set(g["protocol"]) else g.iloc[:0]
            if d.empty:
                continue
            for model, x in M.add_pooled(d).groupby("model"):
                for outcome in ("R", "Rw", "all_critical", "success", "critical_success", "silent_error",
                                "tokens_per_handoff"):
                    rows.append({"split": split, "k": k, "model": model, "outcome": outcome,
                                 **M.paired_contrast(x, "protocol", a, b, outcome, units=("model", "task_id", "seed"))})
    table = pd.DataFrame(rows)
    return with_holm(table.dropna(subset=["diff"]), ["split", "k", "model", "outcome"]) if len(table) else table


def factor_tables(chains: pd.DataFrame, factor: str, reference: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retention and success for the levels of one design factor on matched tasks, with paired contrasts."""
    summary, contrasts = [], []
    for (protocol, k), g in chains.groupby(["protocol", "k"]):
        levels = [v for v in g[factor].unique()]
        if reference not in levels or len(levels) < 2:
            continue
        d = M.matched(g, factor)
        if d.empty:
            continue
        for model, x in M.add_pooled(d).groupby("model"):
            for outcome in ("R", "Rw", "all_critical", "success", "critical_success", "silent_error", "total_tokens"):
                for level, y in x.groupby(factor):
                    summary.append({"protocol": protocol, "k": k, "model": model, factor: level, "outcome": outcome,
                                    **M.mean_ci(y, outcome)})
                for level in levels:
                    if level != reference:
                        contrasts.append({"protocol": protocol, "k": k, "model": model, "outcome": outcome,
                                          **M.paired_contrast(x, factor, level, reference, outcome)})
    table = pd.DataFrame(contrasts)
    if len(table):
        table = with_holm(table.dropna(subset=["diff"]), ["outcome", "model"])
    return pd.DataFrame(summary), table


def success_tables(chains: pd.DataFrame, long: pd.DataFrame, controls: pd.DataFrame) -> dict[str, pd.DataFrame]:
    keys = ["split", "topology", "protocol", "model", "spec_length", "k"]
    probed, out = M.add_pooled(chains[chains["success"].notna()]), {}
    if len(probed):
        out["task_success"] = pd.concat([M.summarise(probed, keys, o).assign(outcome=o) for o in (
            "success", "critical_success", "full_success", "silent_error", "noticed_gap")], ignore_index=True)
    if len(controls):
        pooled = M.add_pooled(controls)
        pooled = pd.concat([pooled, pooled.assign(category="all")], ignore_index=True)
        out["decision_sheet_controls"] = pd.concat([
            M.summarise(pooled, ["condition", "model", "category"], o).assign(outcome=o)
            for o in ("correct", "wrong", "unspecified")], ignore_index=True)
    d = M.add_pooled(long[long["probe"].notna()])
    if len(d):      # do the verifiers predict whether an executor can use the information?
        d = pd.concat([d, d.assign(category="all")], ignore_index=True)
        for o in ("correct", "wrong", "unspecified"):
            d[o] = (d["probe"] == o).astype(float)
        out["verifier_validity"] = pd.concat([
            M.summarise(d, ["model", "category", "retained"], o).assign(outcome=o)
            for o in ("correct", "wrong", "unspecified")], ignore_index=True)
    return out


def hop_regression(long: pd.DataFrame) -> pd.DataFrame:
    """Odds of losing a requirement at one handoff, given that the sender still had it."""
    d = long[(long["topology"] == "linear") & (long["previous"] == 1)].copy()
    d["lost"] = 1 - d["retained"]
    d["log2_k"] = np.log2(d["k"])
    if d["lost"].nunique() < 2 or d["task_id"].nunique() < 5:
        return pd.DataFrame()
    models = sorted(d["model"].unique())
    table = fit_logistic(d, "lost", {"category": "background", "position_bin": "middle", "protocol": "free_form",
                                     "model": models[0], "sender": "Planner", "spec_length": "short",
                                     "source": "template", "split": "main"}, ["unusual", "severity_centred", "log2_k"])
    return table


def message_copying(traces: list[dict]) -> pd.DataFrame:
    """Share of messages that are identical to the message before them."""
    rows = []
    for t in traces:
        if t["topology"] == "linear" and t["spec_length"] == "short":
            bodies = [m["body"].strip() for m in t["messages"]]
            rows += [{"split": t["split"], "protocol": t["protocol"], "model": t["model"], "identical": int(a == b)}
                     for a, b in zip(bodies, bodies[1:])]
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).groupby(["split", "protocol", "model"])["identical"].agg(["mean", "size"])
    return table.rename(columns={"mean": "estimate", "size": "n_obs"}).reset_index()


def rule_correction_effect(long: pd.DataFrame, before: Path) -> pd.DataFrame:
    """Retention with the original rules and with the rules corrected after the run (see AUDIT in verifiers.py)."""
    if not before.exists():
        return pd.DataFrame()
    keys = ["chain_id", "k", "req_id"]
    d = long.merge(pd.read_csv(before)[[*keys, "retained"]], on=keys, suffixes=("", "_before"), validate="one_to_one")
    d = d.assign(to_retained=((d["retained"] == 1) & (d["retained_before"] == 0)).astype(int),
                 to_lost=((d["retained"] == 0) & (d["retained_before"] == 1)).astype(int))
    return d.groupby(["split", "topology", "spec_length", "protocol", "model", "k"]).agg(
        R_before=("retained_before", "mean"), R_after=("retained", "mean"), to_retained=("to_retained", "sum"),
        to_lost=("to_lost", "sum"), n_obs=("retained", "size")).reset_index()


def write(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table is None or table.empty:
            print(f"  {name}: no data, skipped")
            continue
        suffix = ".csv.gz" if name == "survival_long" else ".csv"
        table.to_csv(folder / f"{name}{suffix}", index=False, float_format="%.6g")
        print(f"  {name}{suffix}: {len(table)} rows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--run", help="name of the run folder (default: full, or pilot with --pilot)")
    p.add_argument("--out", default=str(ROOT / "results"), help="output folder of run_experiments.py")
    args = p.parse_args()
    run = args.run or ("pilot" if args.pilot else "full")
    run_dir = Path(args.out) / run
    folder, traces = run_dir / "csv", load_traces(run_dir)
    labels = load_accepted_labels(run_dir)
    print(f"{len(traces)} chains, judge labels: {'used' if labels else 'not used (rules only)'}")

    long = M.survival_frame(traces, labels)
    tables = {"survival_long": long.drop(columns=["severity_centred"])}
    if run in ("pilot", "smoke"):
        cfg = yaml.safe_load((ROOT / "configs" / CONFIGS[run]).read_text(encoding="utf-8"))
        result = calibrate(long, cfg["calibration"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "calibration.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"Free-form retention after one handoff per budget: "
              + ", ".join(f"{b}: {v:.2f}" for b, v in result["one_hop_retention"].items()))
        print(f"Chosen message budget: {result['message_budget']} tokens")
        tables["calibration"] = pd.DataFrame([{"budget": int(b), "one_hop_retention": v,
                                               "truncated_share": result["truncated_share"][b],
                                               "chosen": int(b) == result["message_budget"]}
                                              for b, v in result["one_hop_retention"].items()])
        long = long[(long["budget"] == result["message_budget"]) | (long["topology"] != "linear")]

    native = long[long["framework"] == "native"]
    chains = M.chain_frame(long)
    tables["chain_metrics"] = chains
    chains = chains[chains["framework"] == "native"]
    short, linear = chains[chains["spec_length"] == "short"], native[(native["topology"] == "linear")
                                                                     & (native["spec_length"] == "short")]
    tables |= retention_tables(linear)
    tables["category_contrasts"] = category_contrasts(linear)

    line = short[short["topology"] == "linear"]
    tradeoff = []
    for split, g in line.groupby("split"):
        for k, d in g.groupby("k"):
            d = M.matched(d, "protocol")
            if len(d):
                tradeoff.append(M.protocol_tradeoff(d).assign(split=split))
    tables["protocol_tradeoff"] = pd.concat(tradeoff, ignore_index=True) if tradeoff else pd.DataFrame()
    tables["protocol_contrasts"] = protocol_contrasts(line)
    tables["topology_summary"], tables["topology_contrasts"] = factor_tables(
        short[short["split"] != "heldout"], "topology", "linear")
    tables["length_summary"], tables["length_contrasts"] = factor_tables(
        chains[(chains["topology"] == "linear") & (chains["split"] != "heldout")], "spec_length", "short")
    all_frameworks = M.chain_frame(long[(long["topology"] == "linear") & (long["spec_length"] == "short")])
    tables["framework_summary"], tables["framework_contrasts"] = factor_tables(
        all_frameworks[all_frameworks["split"] != "heldout"], "framework", "native")

    pooled = M.add_pooled(linear)
    everything = pd.concat([pooled, pooled.assign(category="all")], ignore_index=True)
    tables["failure_taxonomy"] = M.failure_taxonomy(everything, ["split", "protocol", "model", "category"])
    tables["information_retention"] = M.information_table(everything, ["split", "protocol", "model", "category", "k"])
    tables["information_between_hops"] = M.indicator_information(pooled, ["split", "protocol", "model"])
    tables["regression_loss"] = hop_regression(native)
    tables |= success_tables(chains, native, M.control_frame(traces))
    tables["undecided_verdicts"] = M.summarise(everything, ["split", "protocol", "model", "category"], "undecided")
    tables["message_copying"] = message_copying(traces)
    tables["rule_correction_effect"] = rule_correction_effect(long, run_dir / "verdicts_before_rule_correction.csv.gz")
    print(f"Writing {folder}")
    write(tables, folder)
    print(f"Next step: python scripts/fit_decay_models.py --run {run}")


if __name__ == "__main__":
    main()
