"""Fit the decay models of Task 4 to the exported survival table.

    python scripts/fit_decay_models.py                 full experiment
    python scripts/fit_decay_models.py --run pilot     pilot (too small for conclusions)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import add_pooled  # noqa: E402
from src.modeling.decay_models import (POPULATION_MODELS, FeatureSurvivalModel, compare_models,  # noqa: E402
                                       cross_validate_features, estimate_max_safe_chain_length, fit_decay,
                                       to_intervals)

RISKS = (0.05, 0.10, 0.20, 0.30, 0.50)
HORIZON = 12           # fitted curves are exported up to this chain length


def outcomes(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """What has to survive: an average requirement, a critical one, or all critical ones together."""
    critical = df[df["severity"] == 3]
    joint = critical.groupby(["task_id", "chain_id", "k"], as_index=False)["retained"].min()
    return {"requirement": df, "critical_requirement": critical, "all_critical": joint}


def fit_groups(long: pd.DataFrame, n_boot: int) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"decay_model_comparison": [], "decay_model_parameters": [], "decay_curves": [],
                                  "max_safe_chain_length": []}
    data = add_pooled(long)
    groups = [((*key, "all"), g) for key, g in data.groupby(["split", "topology", "protocol", "model"])]
    free = data[(data["topology"] == "linear") & (data["protocol"] == "free_form")]
    groups += [(key, g) for key, g in free.groupby(["split", "topology", "protocol", "model", "category"])]
    for number, (key, g) in enumerate(groups, 1):
        base = dict(zip(("split", "topology", "protocol", "model", "category"), key))
        if g["k"].nunique() < 2 or g["task_id"].nunique() < 4:
            continue
        print(f"  [{number}/{len(groups)}] " + " ".join(key), flush=True)
        for outcome, d in outcomes(g).items():
            if base["category"] != "all" and outcome != "requirement" or d.empty:
                continue
            tag = {**base, "outcome": outcome}
            comparison = compare_models(d)
            parametric = comparison[comparison["decay_model"] != "saturated"]
            best = parametric.loc[parametric["cv_nll"].idxmin(), "decay_model"]
            out["decay_model_comparison"] += [{**tag, **r, "selected": r["decay_model"] == best}
                                              for r in comparison.to_dict("records")]
            observed = d.groupby("k")["retained"].agg(["mean", "size"])
            for name in parametric["decay_model"]:
                fit = fit_decay(d, POPULATION_MODELS[name], n_boot=n_boot)
                label = {**tag, "decay_model": name, "selected": name == best}
                out["decay_model_parameters"] += [{**label, **r} for r in fit.parameter_table()]
                ks = range(1, HORIZON + 1)
                low, high = pd.DataFrame(fit.survival_boot(ks)).quantile([0.025, 0.975]).to_numpy()
                for i, k in enumerate(ks):
                    out["decay_curves"].append({
                        **label, "k": k, "fitted": fit.survival(ks)[i], "ci_low": low[i], "ci_high": high[i],
                        "observed": observed["mean"].get(k), "n_obs": observed["size"].get(k, 0),
                        "extrapolated": k > fit.k_observed})
                out["max_safe_chain_length"] += [{**label, **estimate_max_safe_chain_length(r, fit)} for r in RISKS]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="full")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap replicates")
    args = p.parse_args()
    folder = Path(args.out) / args.run / "csv"
    source = folder / "survival_long.csv.gz"
    if not source.exists():
        sys.exit(f"{source} not found. Run scripts/export_results_csv.py first.")
    long = pd.read_csv(source)
    calibration = folder / "calibration.csv"
    if calibration.exists():
        table = pd.read_csv(calibration)
        long = long[(long["budget"] == table.loc[table["chosen"], "budget"].iloc[0]) | (long["topology"] != "linear")]
    long = long[long["framework"] == "native"].assign(severity_centred=lambda d: d["severity"] - 2.0)

    print("Population models")
    tables = {k: pd.DataFrame(v) for k, v in fit_groups(long[long["spec_length"] == "short"], args.bootstrap).items()}

    print("Feature-conditioned survival model")
    main_tasks = long[long["split"] != "heldout"]
    intervals = to_intervals(main_tasks)
    if intervals["task_id"].nunique() >= 5 and main_tasks["retained"].nunique() > 1:
        model = FeatureSurvivalModel().fit(intervals)
        tables["feature_model_coefficients"] = model.coefficients()
        tables["feature_model_cv"], tables["feature_model_calibration"] = cross_validate_features(main_tasks)
    for name, table in tables.items():
        if table.empty:
            print(f"  {name}: not enough data, skipped")
            continue
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.6g")
        print(f"  {name}.csv: {len(table)} rows")
    print(f"Next step: python src/visualization/make_paper_figures.py --run {args.run}")


if __name__ == "__main__":
    main()
