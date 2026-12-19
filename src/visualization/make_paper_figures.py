"""Draw all figures of the paper from the exported CSV files.

    python src/visualization/make_paper_figures.py --run fast_final

Every plotted value is read from results/<run>/csv.  Nothing is typed in here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, GRID = "#191919", "#666666", "#E4E4E4"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
CATEGORY_STYLE = {"numerical": (BLUE, "o"), "exception": (ORANGE, "s"), "prohibition": (AQUA, "^"),
                  "ordering": (YELLOW, "D"), "background": (MAGENTA, "v")}
PROTOCOL_NAMES = {"free_form": "Free-form", "compression": "Compression", "structured": "Structured",
                  "structured_ledger": "Structured + ledger", "structured_confirm": "Structured + confirmation",
                  "structured_verify": "Structured + verifier", "structured_full": "Full protocol"}
MODEL_NAMES = {"qwen3b": "Qwen2.5-3B", "phi4mini": "Phi-4-mini", "qwen": "Qwen2.5-7B", "phi": "Phi-4-mini",
               "mistral": "Mistral-7B", "tiny": "Qwen2.5-0.5B (smoke test)", "all": "All models"}
COLUMN, PAGE = 3.4, 7.0          # widths in inches: one column, two columns

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "figure.constrained_layout.use": True})


class Data:
    def __init__(self, folder: Path):
        self.folder = folder

    def __call__(self, name: str) -> pd.DataFrame:
        path = self.folder / f"{name}.csv"
        return pd.read_csv(path) if path.exists() else pd.DataFrame()


def models_of(df: pd.DataFrame) -> list[str]:
    return [m for m in df["model"].unique() if m != "all"]


def percent(ax, axis: str = "y") -> None:
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(1.0, decimals=0))
    getattr(ax, f"set_{axis}lim")(0, 1.03)


def interval(ax, x, y, low, high, color, marker="o", label=None, vertical=True, line=False) -> None:
    err = [(y - low).clip(lower=0), (high - y).clip(lower=0)] if vertical else \
        [(x - low).clip(lower=0), (high - x).clip(lower=0)]
    ax.errorbar(x, y, **{"yerr" if vertical else "xerr": err}, color=color, marker=marker, label=label,
                linestyle="-" if line else "none", elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.5)


def retention_by_category(data: Data):
    df = data("retention_by_category")
    df = df[(df["protocol"] == "free_form") & (df["split"] != "heldout")]
    models = models_of(df)
    fig, axes = plt.subplots(1, len(models), figsize=(COLUMN if len(models) == 1 else PAGE, 2.5), sharey=True,
                             squeeze=False)
    for ax, model in zip(axes[0], models):
        for i, (category, (color, marker)) in enumerate(CATEGORY_STYLE.items()):
            d = df[(df["model"] == model) & (df["category"] == category)].sort_values("k")
            interval(ax, d["k"] + (i - 2) * 0.06, d["estimate"], d["ci_low"], d["ci_high"], color, marker,
                     category.capitalize(), line=True)
        ax.set(title=MODEL_NAMES.get(model, model), xlabel="Handoffs k", xticks=sorted(df["k"].unique()))
        percent(ax)
    axes[0][0].set_ylabel("Requirements retained")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    return fig


def retention_by_position(data: Data):
    df = data("retention_by_position")
    df = df[(df["protocol"] == "free_form") & (df["split"] != "heldout") & (df["k"] == df["k"].min())]
    models = models_of(df)
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    order = ["start", "middle", "end"]
    for i, (model, color, marker) in enumerate(zip(models, (BLUE, ORANGE, AQUA), "os^")):
        d = df[df["model"] == model].set_index("position_bin").reindex(order).reset_index()
        interval(ax, pd.Series(range(3)) + (i - (len(models) - 1) / 2) * 0.16, d["estimate"], d["ci_low"], d["ci_high"],
                 color, marker, MODEL_NAMES.get(model, model))
    ax.set_xticks(range(3), [o.capitalize() for o in order])
    ax.set(xlabel="Position in the specification", ylabel="Retained after one handoff", xlim=(-0.5, 2.5))
    percent(ax)
    if len(models) > 1:
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def failure_modes(data: Data):
    df = data("failure_taxonomy")
    df = df[(df["protocol"] == "free_form") & (df["split"] != "heldout")]
    df = df[df["model"] == ("all" if "all" in set(df["model"]) else df["model"].iloc[0])]
    table = df.pivot_table(index="category", columns="class", values="share", aggfunc="sum", fill_value=0)
    rows = [c for c in (*CATEGORY_STYLE, "all") if c in table.index][::-1]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.4))
    left = pd.Series(0.0, index=rows)
    for name, color in (("omission", BLUE), ("generalisation", ORANGE), ("distortion", AQUA)):
        values = table[name].reindex(rows) if name in table else left * 0
        ax.barh(rows, values, left=left, height=0.62, color=color, label=name.capitalize().replace("isation", "ization"), edgecolor="white",
                linewidth=1.2)
        left = left + values
    ax.set_yticks(range(len(rows)), [r.capitalize() if r != "all" else "All categories" for r in rows])
    ax.set_xlabel("Share of lost requirements")
    ax.grid(axis="y", visible=False)
    percent(ax, "x")
    ax.set_xlim(0, 1)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def longest_common_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the largest k at which all protocols were run; pooled over models where that is possible."""
    protocols = df.groupby(["split", "k"])["protocol"].nunique().unstack("split").min(axis=1)
    df = df[df["k"] == protocols[protocols == protocols.max()].index.max()]
    return df[df["model"] == ("all" if "all" in set(df["model"]) else df["model"].iloc[0])]


def protocol_comparison(data: Data):
    """Retention and task success at the longest chain, on main and held-out tasks."""
    df = longest_common_chain(data("protocol_tradeoff"))
    names = [p for p in PROTOCOL_NAMES if p in set(df["protocol"])][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 0.75 + 0.3 * len(names)), sharey=True)
    for ax, column, title in ((axes[0], "R", "Requirements retained"), (axes[1], "success", "Correct final decisions")):
        for i, (split, color, marker, label) in enumerate((("main", BLUE, "o", "Main tasks"),
                                                           ("heldout", ORANGE, "s", "Held-out tasks"))):
            d = df[df["split"] == split].set_index("protocol").reindex(names).reset_index()
            if d[column].notna().any():
                interval(ax, d[column], pd.Series(range(len(names))) + (0.13 - 0.26 * i), d[f"{column}_low"],
                         d[f"{column}_high"], color, marker, label, vertical=False)
        ax.set_xlabel(f"{title} (k = {df['k'].iloc[0]})")
        percent(ax, "x")
    axes[0].set_yticks(range(len(names)), [PROTOCOL_NAMES[n] for n in names])
    axes[0].set_ylim(-0.5, len(names) - 0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


def protocol_tradeoff(data: Data):
    df = data("protocol_tradeoff")
    df = longest_common_chain(df[df["split"] != "heldout"]).sort_values("tokens_per_handoff")
    fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
    front = df[df["pareto"]]
    ax.plot(front["tokens_per_handoff"], front["R"], color=MUTED, linewidth=1, linestyle="--", zorder=1)
    interval(ax, df["tokens_per_handoff"], df["R"], df["R_low"], df["R_high"], BLUE)
    right = df["tokens_per_handoff"].max()
    for r in df.itertuples():
        flip = r.tokens_per_handoff > 0.6 * right
        ax.annotate(PROTOCOL_NAMES[r.protocol], (r.tokens_per_handoff, r.R), xytext=(-5 if flip else 5, 4 if flip else -9),
                    textcoords="offset points", fontsize=7, ha="right" if flip else "left")
    ax.set(xlabel=f"Tokens processed per handoff (k = {df['k'].iloc[0]})", ylabel="Requirements retained",
           xlim=(0, right * 1.08))
    percent(ax)
    return fig


def decay_curves(data: Data):
    df = data("decay_curves")
    df = df[(df["topology"] == "linear") & (df["protocol"] == "free_form") & (df["split"] != "heldout")
            & (df["category"] == "all") & (df["outcome"] == "requirement")]
    models = models_of(df)
    fig, axes = plt.subplots(1, len(models), figsize=(COLUMN if len(models) == 1 else PAGE, 2.4), sharey=True,
                             squeeze=False)
    for ax, model in zip(axes[0], models):
        d = df[df["model"] == model]
        for name, color, label in (("geometric", BLUE, "Geometric $p^k$"), ("weibull", ORANGE, "Weibull")):
            g = d[d["decay_model"] == name].sort_values("k")
            ax.fill_between(g["k"], g["ci_low"], g["ci_high"], color=color, alpha=0.15, linewidth=0)
            ax.plot(g["k"], g["fitted"], color=color, label=label)
        seen = d[(d["decay_model"] == "geometric") & d["observed"].notna()]
        ax.plot(seen["k"], seen["observed"], "o", color=INK, label="Observed", markeredgecolor="white", markersize=5.5)
        ax.axvline(seen["k"].max() + 0.5, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(seen["k"].max() + 0.6, 0.97, "extrapolated", fontsize=7, color=MUTED, va="top")
        ax.set(title=MODEL_NAMES.get(model, model), xlabel="Handoffs k")
        percent(ax)
    axes[0][0].set_ylabel("Requirements retained")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def topologies(data: Data):
    df = data("topology_summary")
    if df.empty:
        return None
    df = df[(df["protocol"] == "free_form") & (df["outcome"] == "R")]
    df = df[df["model"] == ("all" if "all" in set(df["model"]) else df["model"].iloc[0])]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    ks = sorted(df["k"].unique())
    for i, (name, color, marker, label) in enumerate((("linear", BLUE, "o", "Linear"), ("hub", ORANGE, "s", "Hub-and-spoke"),
                                                      ("hierarchical", AQUA, "^", "Hierarchical"))):
        d = df[df["topology"] == name].set_index("k").reindex(ks).reset_index()
        interval(ax, pd.Series(range(len(ks))) + (i - 1) * 0.14, d["estimate"], d["ci_low"], d["ci_high"], color, marker,
                 label)
    ax.set_xticks(range(len(ks)), ks)
    ax.set(xlabel="Agent stages k", ylabel="Requirements retained", xlim=(-0.5, len(ks) - 0.5))
    percent(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


FIGURES = (retention_by_category, retention_by_position, failure_modes, protocol_comparison, protocol_tradeoff,
           decay_curves, topologies)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="full")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--figures", help="target folder (default: <out>/<run>/figures)")
    args = p.parse_args()
    run_dir = Path(args.out) / args.run
    target = Path(args.figures) if args.figures else run_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    data = Data(run_dir / "csv")
    for draw in FIGURES:
        fig = draw(data)
        if fig is None:
            print(f"  {draw.__name__}: no data, skipped")
            continue
        for suffix in ("pdf", "png"):
            fig.savefig(target / f"{draw.__name__}.{suffix}", dpi=200)
        plt.close(fig)
        print(f"  {draw.__name__}")


if __name__ == "__main__":
    main()
