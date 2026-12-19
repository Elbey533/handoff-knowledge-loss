"""Metrics and statistics (Tasks 1 to 3).

Level of observation: one requirement c in the message an agent receives after k stages.
`retained` is 1 if c can be recovered from that message or from the constraint ledger, if there is one.

    R_k      = mean of retained                       retention
    R_k^(w)  = sum_c w_c retained_c / sum_c w_c       weighted by severity w_c in {1, 2, 3}

All confidence intervals resample whole tasks, because requirements of a chain are dependent.
All contrasts are paired: they only use tasks, seeds and models that occur in both conditions.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ..agents.handoff_protocols import PROTOCOLS
from ..benchmark.generator import build_benchmark
from ..benchmark.schema import POSITION_BINS, stable_id
from .verifiers import MODE_CLASS, extract_numbers, verify

N_BOOT = 2000
CONDITION = ["experiment", "framework", "model", "domain", "split", "source", "task_id", "seed", "protocol", "topology",
             "spec_length", "budget"]


# ------------------------------------------------------------------------- long tables
def judge_key(requirement_text: str, message: str) -> str:
    return stable_id(requirement_text, message, length=24)


def _cost(trace: dict, index: int) -> dict:
    """Cumulative cost of everything that happened up to message `index`.

    In hub and hierarchical runs the final messages for smaller k are alternative end points,
    not part of the history, and are left out.
    """
    ledger_tokens = trace["setup_calls"][0]["out"] if trace["ledger"] else 0
    history = [m for i, m in enumerate(trace["messages"][:index + 1])
               if i == index or trace["topology"] == "linear" or m["kind"] != "final"]
    calls = trace["setup_calls"] + [c for m in history for c in m["calls"]]
    return {"n_messages": len(history), "n_calls": len(calls),
            "message_tokens": trace["messages"][index]["tokens"] + ledger_tokens,
            "transmitted_tokens": sum(m["tokens"] + ledger_tokens for m in history),
            "output_tokens": sum(c["out"] for c in calls),
            "total_tokens": sum(c["in"] + c["out"] for c in calls)}


def survival_frame(traces: Iterable[dict], judge_labels: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per chain, stage k and requirement.

    judge_labels overrides the rules only where they are undecided (Verdict.needs_judge).
    """
    tasks, rows = build_benchmark(), []
    for t in traces:
        task, numbers = tasks[t["task_id"]], frozenset(extract_numbers(t["spec"]))
        base = {"chain_id": t["chain_id"], **{c: t[c] for c in CONDITION}, "spec_tokens": t["spec_tokens"]}
        in_ledger = {r.id: verify(r, t["ledger"], numbers).preserved if t["ledger"] else False
                     for r in task.requirements}
        for i, m in enumerate(t["messages"]):
            if m["kind"] != "final":
                continue
            message = {**base, "k": m["k"], "depth": m["depth"], "sender": m["sender"], "receiver": m["receiver"],
                       "truncated": int(m["truncated"]), "parse_ok": m["parse_ok"], **_cost(t, i)}
            outcome = t["probes"].get(str(m["k"]), {}).get("outcome", {})
            for r in task.requirements:
                v = verify(r, m["body"], numbers)
                kept, mode, source = v.preserved, v.mode, "rules"
                if v.needs_judge and judge_labels:
                    label = judge_labels.get(judge_key(r.text, m["body"]))
                    if label:
                        source = "judge"
                        if label == "PRESERVED":
                            kept, mode = True, "preserved"
                rows.append({**message, "req_id": r.id, "category": r.category, "severity": r.severity,
                             "unusual": int(r.unusual), "position": t["positions"][r.id],
                             "position_bin": POSITION_BINS[t["positions"][r.id]], "template_id": r.template_id,
                             "n_alternatives": r.n_alternatives, "in_message": int(kept),
                             "in_ledger": int(in_ledger[r.id]), "retained": int(kept or in_ledger[r.id]),
                             "mode": mode, "decided_by": source, "undecided": int(v.needs_judge and source == "rules"),
                             "probe": outcome.get(r.id)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["chain_id", "req_id", "k"], ignore_index=True)
    previous = df.groupby(["chain_id", "req_id"])["retained"].shift(1)
    df["previous"] = np.where(df["topology"] == "linear", previous.fillna(1.0), np.nan)   # the specification is complete
    df["severity_centred"] = df["severity"] - 2.0
    return df


def chain_frame(long: pd.DataFrame) -> pd.DataFrame:
    """One row per chain and stage k: R_k, R_k^(w), critical requirements, cost and decision sheet."""
    keys = ["chain_id", *CONDITION, "k"]
    cost = ["n_messages", "n_calls", "message_tokens", "transmitted_tokens", "output_tokens", "total_tokens",
            "truncated", "spec_tokens", "depth"]
    df = long.assign(w_kept=long["severity"] * long["retained"],
                     critical_lost=((long["severity"] == 3) & (long["retained"] == 0)).astype(int),
                     **{o: np.where(long["probe"].isna(), np.nan, long["probe"] == o)
                        for o in ("correct", "wrong", "unspecified")})
    df["critical_failed"] = np.where(df["probe"].isna(), np.nan, (df["severity"] == 3) & (df["correct"] == 0))
    g = df.groupby(keys, sort=False)
    out = g[cost].first()
    out["R"] = g["retained"].mean()
    out["R_message"] = g["in_message"].mean()
    out["Rw"] = g["w_kept"].sum() / g["severity"].sum()
    out["all_critical"] = (g["critical_lost"].sum() == 0).astype(int)
    probed = g["correct"].count() > 0
    for name, values in {"success": g["correct"].mean(), "silent_error": g["wrong"].mean(),
                         "noticed_gap": g["unspecified"].mean(),
                         "critical_success": (g["critical_failed"].sum() == 0).astype(float),
                         "full_success": (g["correct"].mean() == 1).astype(float)}.items():
        out[name] = values.where(probed)
    out["tokens_per_handoff"] = out["total_tokens"] / g["k"].first()
    return out.reset_index()


def control_frame(traces: Iterable[dict]) -> pd.DataFrame:
    """Decision sheets with the full specification (upper reference) and an empty message (guessing)."""
    tasks, rows = build_benchmark(), []
    for t in traces:
        for name, label in (("0", "full_specification"), ("blank", "empty_message")):
            if name in t["probes"]:
                for rid, outcome in t["probes"][name]["outcome"].items():
                    rows.append({**{c: t[c] for c in CONDITION}, "condition": label, "req_id": rid,
                                 "category": tasks[t["task_id"]].requirement(rid).category,
                                 **{o: float(outcome == o) for o in ("correct", "wrong", "unspecified")}})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- statistics
def _weights(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.asarray(den) > 0)


def mean_ci(df: pd.DataFrame, value: str, weight: str | None = None, cluster: str = "task_id",
            n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """(Weighted) mean with a 95 % task bootstrap interval."""
    d = df[df[value].notna()]
    if d.empty:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_obs": 0, "n_tasks": 0}
    w = d[weight].astype(float) if weight else pd.Series(1.0, index=d.index)
    sums = pd.DataFrame({"num": d[value].astype(float) * w, "den": w}).groupby(d[cluster]).sum().to_numpy()
    n = len(sums)
    boot = _weights(n, n_boot, seed) @ sums
    values = _ratio(boot[:, 0], boot[:, 1])
    lo, hi = np.nanquantile(values, [0.025, 0.975]) if n > 1 else (np.nan, np.nan)
    return {"estimate": sums[:, 0].sum() / sums[:, 1].sum(), "ci_low": lo, "ci_high": hi, "n_obs": len(d), "n_tasks": n}


def summarise(df: pd.DataFrame, by: Sequence[str], value: str, weight: str | None = None, **kw) -> pd.DataFrame:
    rows = [{**dict(zip(by, key)), **mean_ci(group, value, weight, **kw)}
            for key, group in df.groupby(list(by), sort=True, observed=True)]
    return pd.DataFrame(rows)


def add_pooled(df: pd.DataFrame, column: str = "model", label: str = "all") -> pd.DataFrame:
    """Repeat the data with the column set to `label`, so that summaries also contain the pooled value.

    Conditions that were not run with every model get no pooled value; it would not be comparable.
    """
    if df[column].nunique() < 2:
        return df
    condition = [c for c in ("split", "topology", "protocol", "spec_length", "budget") if c in df]
    complete = df.groupby(condition)[column].transform("nunique") == df[column].nunique() if condition else slice(None)
    return pd.concat([df, df[complete].assign(**{column: label})], ignore_index=True)


def matched(df: pd.DataFrame, factor: str, levels: Sequence[str] | None = None,
            units: Sequence[str] = ("model", "task_id", "seed")) -> pd.DataFrame:
    """Keep the units that were observed under every level of `factor`."""
    levels = list(df[factor].unique()) if levels is None else list(levels)
    d = df[df[factor].isin(levels)]
    complete = d.groupby(list(units))[factor].nunique()
    keep = complete[complete == len(levels)].index
    return d[pd.MultiIndex.from_frame(d[list(units)]).isin(keep)]


def paired_contrast(df: pd.DataFrame, factor: str, a, b, value: str, weight: str | None = None,
                    units: Sequence[str] = ("model", "task_id", "seed"), cluster: str = "task_id",
                    n_boot: int = N_BOOT, n_perm: int = 10000, seed: int = 0) -> dict:
    """Difference a - b: bootstrap interval over tasks and sign-flip permutation test on task differences."""
    d = df[df[value].notna() & df[factor].isin([a, b])]
    d = matched(d, factor, [a, b], units) if len(d) else d
    empty = {"a": a, "b": b, "mean_a": np.nan, "mean_b": np.nan, "diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
             "p": np.nan, "n_tasks": 0}
    if d.empty:
        return empty
    w = d[weight].astype(float) if weight else pd.Series(1.0, index=d.index)
    table = pd.DataFrame({"num": d[value].astype(float) * w, "den": w}).groupby([d[cluster], d[factor]]).sum()
    table = table.unstack(factor)
    na, da, nb, db = (table[c, lvl].to_numpy() for lvl in (a, b) for c in ("num", "den"))
    mean_a, mean_b, n = na.sum() / da.sum(), nb.sum() / db.sum(), len(table)
    rng = np.random.default_rng(seed)
    if n < 2:
        return {**empty, "mean_a": mean_a, "mean_b": mean_b, "diff": mean_a - mean_b, "n_tasks": n}
    weights = _weights(n, n_boot, seed)
    boot = _ratio(weights @ na, weights @ da) - _ratio(weights @ nb, weights @ db)
    per_task = na / da - nb / db
    flips = rng.choice([-1.0, 1.0], size=(n_perm, n)) @ per_task / n
    p = (1 + np.sum(np.abs(flips) >= abs(per_task.mean()) - 1e-12)) / (1 + n_perm)
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return {"a": a, "b": b, "mean_a": mean_a, "mean_b": mean_b, "diff": mean_a - mean_b, "ci_low": lo, "ci_high": hi,
            "p": p, "n_tasks": n}


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm correction; missing values stay missing."""
    p = np.asarray(p, dtype=float)
    out, valid = np.full(p.shape, np.nan), np.flatnonzero(~np.isnan(p))
    running = 0.0
    for rank, i in enumerate(valid[np.argsort(p[valid], kind="stable")]):
        running = max(running, min(1.0, p[i] * (len(valid) - rank)))
        out[i] = running
    return out


def cohens_kappa(a: Sequence, b: Sequence) -> float:
    a, b = np.asarray(a), np.asarray(b)
    labels = np.union1d(a, b)
    observed = np.mean(a == b)
    expected = sum(np.mean(a == v) * np.mean(b == v) for v in labels)
    return 1.0 if expected == 1 else float((observed - expected) / (1 - expected))


def kappa_ci(a: Sequence, b: Sequence, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    a, b, rng = np.asarray(a), np.asarray(b), np.random.default_rng(seed)
    draws = [cohens_kappa(a[i], b[i]) for i in rng.integers(0, len(a), size=(n_boot, len(a)))]
    return cohens_kappa(a, b), *np.quantile(draws, [0.025, 0.975])


def pareto_front(cost: Sequence[float], quality: Sequence[float]) -> list[bool]:
    """True for points that no other point beats in both cost and quality."""
    pts = list(zip(cost, quality))
    return [not any((c <= ci and q >= qi) and (c < ci or q > qi) for c, q in pts) for ci, qi in pts]


# -------------------------------------------------------------------- failure taxonomy
def failure_taxonomy(long: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """How requirements disappear at the handoff at which they are lost (linear chains)."""
    d = long[(long["topology"] == "linear") & (long["previous"] == 1) & (long["retained"] == 0)]
    if d.empty:
        return pd.DataFrame()
    counts = d.groupby([*by, "mode"]).agg(n=("mode", "size"), share_truncated=("truncated", "mean")).reset_index()
    counts["share"] = counts["n"] / counts.groupby(list(by))["n"].transform("sum") if by else counts["n"] / len(d)
    counts["class"] = counts["mode"].map(MODE_CLASS)
    return counts


def transition_rates(long: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Loss per handoff among retained requirements and restoration among lost ones (linear chains)."""
    d = long[long["topology"] == "linear"]
    d = d.assign(loss=np.where(d["previous"] == 1, 1.0 - d["retained"], np.nan),
                 restored=np.where(d["previous"] == 0, d["retained"], np.nan))
    loss, restored = summarise(d, by, "loss"), summarise(d, by, "restored")
    return loss.merge(restored, on=list(by), suffixes=("_loss", "_restored"))


# ------------------------------------------------------------------ information theory
WRONG_SYMBOL = {"value_corrupted", "order_reversed"}


def channel_bits(n_alternatives: float, p_wrong, p_erased):
    """Information (bits) about a uniformly drawn value after a symmetric channel with erasures.

    The message shows the right value, one of the N-1 wrong ones (p_wrong) or none (p_erased):
        I = (1 - p_e) [log2 N - H2(q) - q log2(N - 1)],   q = p_w / (1 - p_e)
    """
    p_wrong, p_erased = np.asarray(p_wrong, dtype=float), np.asarray(p_erased, dtype=float)
    shown = 1 - p_erased
    q = np.clip(np.divide(p_wrong, shown, out=np.zeros_like(shown), where=shown > 0), 0, 1)
    x, y = np.where(q > 0, q, 1.0), np.where(q < 1, 1 - q, 1.0)        # 0 log 0 = 0
    entropy = -x * np.log2(x) - y * np.log2(y)
    bits = math.log2(n_alternatives) - entropy - q * math.log2(max(n_alternatives - 1, 1))
    return shown * np.maximum(0.0, bits)


def information_table(long: pd.DataFrame, by: Sequence[str], n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Retained bits per requirement; only template tasks, whose values come from a known pool."""
    d = long[long["n_alternatives"].notna()]
    d = d.assign(wrong=((d["retained"] == 0) & d["mode"].isin(WRONG_SYMBOL)).astype(float),
                 erased=((d["retained"] == 0) & ~d["mode"].isin(WRONG_SYMBOL)).astype(float))
    rows = []
    for key, g in d.groupby(list(by)):
        n_tasks = g["task_id"].nunique()
        weights = np.vstack([np.ones(n_tasks), _weights(n_tasks, n_boot, seed)])      # row 0: point estimate
        cells = g.groupby(["task_id", "n_alternatives"]).agg(
            wrong=("wrong", "sum"), erased=("erased", "sum"), total=("wrong", "size")).unstack(fill_value=0)
        got = full = 0.0
        for n in cells["total"].columns:
            wrong, erased, total = (weights @ cells[c, n].to_numpy(float) for c in ("wrong", "erased", "total"))
            got = got + total * channel_bits(n, *(np.divide(v, total, out=np.zeros_like(total), where=total > 0)
                                                  for v in (wrong, erased)))
            full = full + total * math.log2(n)
        fraction = got / full
        rows.append({**dict(zip(by, key)), "source_bits": full[0] / len(g), "retained_bits": got[0] / len(g),
                     "retained_fraction": fraction[0], "ci_low": np.quantile(fraction[1:], 0.025),
                     "ci_high": np.quantile(fraction[1:], 0.975), "n_obs": len(g), "n_tasks": n_tasks})
    return pd.DataFrame(rows)


def indicator_information(long: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Mutual information (bits, Miller-Madow corrected) between retention at handoffs k-1 and k, k >= 2."""
    d, rows = long[(long["topology"] == "linear") & (long["k"] > 1)], []
    for key, g in d.groupby([*by, "k"]):
        table = pd.crosstab(g["previous"], g["retained"]).to_numpy(float)
        n, joint = table.sum(), table / table.sum()
        pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        mask = joint > 0
        mi = float((joint[mask] * np.log2(joint[mask] / (pa @ pb)[mask])).sum())
        correction = ((pa > 0).sum() + (pb > 0).sum() - mask.sum() - 1) / (2 * n * math.log(2))
        h = -float((pa[pa > 0] * np.log2(pa[pa > 0])).sum())
        rows.append({**dict(zip([*by, "k"], key)), "mutual_information": max(0.0, mi + correction),
                     "entropy_previous": h, "n_obs": int(n)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- trade-off table
def protocol_tradeoff(chains: pd.DataFrame, by: Sequence[str] = ("model", "k")) -> pd.DataFrame:
    """Retention, token cost and task success per protocol on matched tasks, with the Pareto front."""
    rows = []
    for key, g in add_pooled(chains).groupby(list(by)):
        block = []
        for protocol in [p for p in PROTOCOLS if p in set(g["protocol"])]:
            d, row = g[g["protocol"] == protocol], {**dict(zip(by, key)), "protocol": protocol}
            for column in ("R", "Rw", "all_critical", "success", "critical_success", "silent_error",
                           "tokens_per_handoff", "message_tokens", "total_tokens", "truncated"):
                ci = mean_ci(d, column)
                row |= {column: ci["estimate"], f"{column}_low": ci["ci_low"], f"{column}_high": ci["ci_high"]}
            block.append({**row, "n_chains": len(d), "n_tasks": d["task_id"].nunique()})
        for row, flag in zip(block, pareto_front([r["tokens_per_handoff"] for r in block], [r["R"] for r in block])):
            rows.append({**row, "pareto": flag})
    return pd.DataFrame(rows)
