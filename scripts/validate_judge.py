"""Validate the rules and the LLM judge against human labels.

    python scripts/validate_judge.py sample     draws the items and writes one sheet per annotator
    (both authors fill in the column `label` of their own sheet without talking to each other)
    python scripts/validate_judge.py judge      labels the same items with the LLM judge (GPU)
    python scripts/validate_judge.py score      Cohen's kappa; decides whether the judge may be used
    python scripts/validate_judge.py apply      only after acceptance: labels all undecided cases (GPU)

The sheets do not show the verdict of the rules, the model, the protocol or the chain position.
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
sys.path.insert(0, str(ROOT / "scripts"))

from export_results_csv import CONFIGS, load_traces  # noqa: E402
from src.benchmark.generator import build_benchmark  # noqa: E402
from src.benchmark.schema import CATEGORIES  # noqa: E402
from src.evaluation.llm_judge import DEFINITIONS, LABELS, binary, judge_items, judge_key  # noqa: E402
from src.evaluation.metrics import cohens_kappa, kappa_ci  # noqa: E402
from src.evaluation.verifiers import extract_numbers, verify  # noqa: E402
from src.models.llm_backend import ResponseCache, build_backend  # noqa: E402

ANNOTATORS = ("annotator_1", "annotator_2")


def all_items(run_dir: Path) -> pd.DataFrame:
    """Every (requirement, message) pair of the run with the verdict of the rules."""
    tasks, rows = build_benchmark(), []
    for t in load_traces(run_dir):
        numbers = frozenset(extract_numbers(t["spec"]))
        for m in t["messages"]:
            if m["kind"] == "final":
                for r in tasks[t["task_id"]].requirements:
                    v = verify(r, m["body"], numbers)
                    rows.append((judge_key(r.text, m["body"]), t["task_id"], r.category, r.text, m["body"], v.mode,
                                 "preserved" if v.preserved else "undecided" if v.needs_judge else "lost"))
    df = pd.DataFrame(rows, columns=["item", "task_id", "category", "requirement", "message", "mode", "rules"])
    return df.drop_duplicates("item", ignore_index=True)


def sample(run_dir: Path, folder: Path, size: int) -> None:
    if (folder / "items.csv").exists():
        sys.exit(f"{folder / 'items.csv'} exists already. Delete the folder to draw a new sample.")
    items, rng = all_items(run_dir), np.random.default_rng(0)
    # Equal numbers per category and verdict: preserved, lost and undecided cases are all checked.
    quota, parts = size // (len(CATEGORIES) * 3), []
    for (_, _), g in items.groupby(["category", "rules"]):
        parts.append(g.sample(min(len(g), quota), random_state=int(rng.integers(2 ** 31))))
    chosen = pd.concat(parts)
    rest = items[~items["item"].isin(chosen["item"])]
    chosen = pd.concat([chosen, rest.sample(min(len(rest), size - len(chosen)), random_state=1)])
    folder.mkdir(parents=True, exist_ok=True)
    weights = items.groupby(["category", "rules"]).size() / len(items)
    drawn = chosen.groupby(["category", "rules"]).size() / len(chosen)
    chosen = chosen.assign(weight=[weights[c, r] / drawn[c, r] for c, r in zip(chosen["category"], chosen["rules"])])
    chosen.to_csv(folder / "items.csv", index=False)
    for i, name in enumerate(ANNOTATORS):
        sheet = chosen[["item", "requirement", "message"]].sample(frac=1, random_state=100 + i)
        sheet.insert(1, "label", "")
        sheet.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    (folder / "instructions.txt").write_text(
        "Read the requirement and then the message. Write one of three words into the column 'label':\n\n"
        f"{DEFINITIONS}\n\nWork alone. Do not discuss single items before both sheets are finished.\n", encoding="utf-8")
    print(f"{len(chosen)} items written to {folder}. Fill in the column 'label' in "
          + " and ".join(f"{a}.csv" for a in ANNOTATORS))


def read_labels(path: Path) -> pd.Series:
    sheet = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python").set_index("item")["label"]
    sheet = sheet.astype("string").str.strip().str.upper()
    missing = sheet.isna() | (sheet == "")
    if missing.any():
        sys.exit(f"{path.name}: {int(missing.sum())} items have no label yet")
    wrong = sorted(set(sheet) - set(LABELS))
    if wrong:
        sys.exit(f"{path.name}: unknown labels {wrong}; allowed are {', '.join(LABELS)}")
    return sheet


def agreement_row(name: str, a: pd.Series, b: pd.Series, group: str = "all") -> dict:
    a, b = a.map(binary), b.map(binary)
    kappa, low, high = kappa_ci(a, b)
    return {"comparison": name, "group": group, "n": len(a), "agreement": float((a.to_numpy() == b.to_numpy()).mean()),
            "kappa": kappa, "ci_low": low, "ci_high": high}


def score(folder: Path, min_kappa: float) -> None:
    items = pd.read_csv(folder / "items.csv").set_index("item")
    h1, h2 = (read_labels(folder / f"{a}.csv").reindex(items.index) for a in ANNOTATORS)
    rows = [agreement_row("annotator_1 vs annotator_2", h1, h2)]
    three_way = cohens_kappa(h1, h2)
    agreed = h1.map(binary) == h2.map(binary)
    human, sub = h1[agreed], items[agreed]
    rules = sub["rules"].map({"preserved": "PRESERVED", "lost": "LOST", "undecided": "LOST"})
    rows.append(agreement_row("rules vs humans", rules, human))
    rows += [agreement_row("rules vs humans", rules[sub["category"] == c], human[sub["category"] == c], c)
             for c in CATEGORIES if (sub["category"] == c).any()]
    correct = (rules.map(binary) == human.map(binary)).astype(float)
    result = {"judge_accepted": False, "min_kappa": min_kappa, "items": len(items), "human_agreement_items": int(agreed.sum()),
              "kappa_three_labels": three_way,
              "rules_accuracy_weighted": float(np.average(correct, weights=sub["weight"]))}
    judge_file = folder / "judge_sample.json"
    if judge_file.exists():
        judge = pd.Series(json.loads(judge_file.read_text(encoding="utf-8"))).reindex(sub.index)
        valid = judge.notna()
        result["judge_contradictions"] = int((~valid).sum())
        if valid.any():
            rows.append(agreement_row("judge vs humans", judge[valid], human[valid]))
            undecided = valid & (sub["rules"] == "undecided")
            if undecided.any():
                rows.append(agreement_row("judge vs humans", judge[undecided], human[undecided], "undecided"))
            result["judge_accepted"] = bool(cohens_kappa(judge[valid].map(binary), human[valid].map(binary)) >= min_kappa)
    table = pd.DataFrame(rows)
    csv = folder.parent / "csv"
    csv.mkdir(exist_ok=True)
    table.to_csv(csv / "judge_agreement.csv", index=False, float_format="%.6g")
    (folder / "agreement.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(result, indent=1))


def run_judge(run_dir: Path, folder: Path, judge_cfg: dict, everything: bool) -> None:
    if everything:
        agreement = folder / "agreement.json"
        if not agreement.exists() or not json.loads(agreement.read_text(encoding="utf-8"))["judge_accepted"]:
            sys.exit("The judge has not passed the validation (step `score`). The rules are used alone.")
        items = all_items(run_dir)
        items, target = items[items["rules"] == "undecided"], folder / "labels.json"
    else:
        items, target = pd.read_csv(folder / "items.csv"), folder / "judge_sample.json"
    backend = build_backend(judge_cfg["model"])
    labels = judge_items(zip(items["requirement"], items["message"]), backend, ResponseCache(run_dir / "cache" / "judge"))
    target.write_text(json.dumps(labels), encoding="utf-8")
    print(f"{len(labels)} labels, {sum(v is None for v in labels.values())} contradictory. Saved to {target}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("sample", "judge", "score", "apply"))
    p.add_argument("--run", default="full")
    p.add_argument("--config", default="full_experiment.yaml", help="config file with the `judge` section")
    p.add_argument("--out", default=str(ROOT / "results"))
    args = p.parse_args()
    judge_cfg = yaml.safe_load((ROOT / "configs" / args.config).read_text(encoding="utf-8"))["judge"]
    run_dir = Path(args.out) / args.run
    folder = run_dir / "judge"
    if args.step == "sample":
        sample(run_dir, folder, judge_cfg["sample_size"])
    elif args.step == "score":
        score(folder, judge_cfg["min_kappa"])
    else:
        run_judge(run_dir, folder, judge_cfg, everything=args.step == "apply")


if __name__ == "__main__":
    main()
