# Measuring Knowledge Loss Across Handoffs in Multi-Agent LLM Systems

Elbay Mammadov and Riad Dadashov, UFAZ. Supervisor: Dr. Yusif Ibrahimov.

When LLM agents pass work to each other in messages, requirements get lost. This repository measures
**what** is lost, **where**, **how fast**, and which **handoff protocol** prevents it.

| Research task | Where |
|---|---|
| 1. Benchmark and retention metrics | `src/benchmark/`, `src/evaluation/verifiers.py`, `src/evaluation/metrics.py` |
| 2. Which information is lost: type, position, length, role, unusual content | `scripts/export_results_csv.py` |
| 3. Handoff protocols, ablation, held-out tasks | `src/agents/handoff_protocols.py` |
| 4. Topologies and decay models in PyTorch | `src/agents/topologies.py`, `src/modeling/decay_models.py` |

## Reproduce the results of the paper

**Google Colab (free T4):** open `notebooks/colab_run_all.ipynb`, choose *Runtime > Change runtime type > T4 GPU*,
then *Runtime > Run all*. The notebook ends with the download of `results_bundle.zip`.

**Own GPU (about 12 GB):**

```bash
git clone https://github.com/Elbey533/handoff-knowledge-loss.git
cd handoff-knowledge-loss
pip install -r requirements.txt
python -m pytest
python scripts/run_experiments.py --config configs/fast_final.yaml
python scripts/export_results_csv.py --run fast_final
python scripts/fit_decay_models.py --run fast_final
python src/visualization/make_paper_figures.py --run fast_final
```

**Tables and figures without a GPU.** The messages of the final run are part of the repository, so the analysis can
be repeated on any computer:

```bash
python scripts/export_results_csv.py --run fast_final
python scripts/fit_decay_models.py --run fast_final
python src/visualization/make_paper_figures.py --run fast_final
```

An interrupted run continues when the same command is started again. `--dry-run` prints the number of calls.

| Config | Purpose |
|---|---|
| `fast_final.yaml` | final run of the paper: Qwen2.5-3B and Phi-4-mini, one Colab session |
| `pilot.yaml`, `full_experiment.yaml` | larger design from the proposal (7B models, 80 tasks, 3 seeds); **not run** |
| `smoke.yaml` | technical check with a 0.5B model; its numbers must not be reported |

## Method

**Benchmark.** 112 tasks in four domains (report writing, data analysis, software, customer support). Each task has
ten atomic requirements, two per category: numerical constraint, exception, prohibition, ordering, background. One of
the two is standard, the other unusual. 80 tasks come from templates and 32 are handcrafted; 24 tasks are held out.

**Chain.** k is the number of handoffs, so a linear chain has k + 1 agents. Every agent sees only the message of its
predecessor, and every message has the same token budget under all protocols.

**Metrics.** R_k is the share of requirements that can be recovered from the k-th message (or the ledger);
R_k^(w) weights them by severity. The information-theoretic estimate treats a handoff as a symmetric channel with
erasures. The final executor fills in a ten-question decision sheet, which measures task success.

**Verdicts** come from deterministic rules. The tests check them on every task: a complete specification gives 100 %
retention, and removing one requirement is detected for exactly that requirement. This validates the rules on the
wording of the benchmark, not on every paraphrase a model may produce. `verifier_validity.csv` compares the verdicts
with the decisions of the executor. After the final run the rules were
corrected on the stored messages (see `AUDIT` in `src/evaluation/verifiers.py`); `rule_correction_effect.csv` shows
retention before and after. No message was generated again. An LLM judge with human validation is implemented (`src/evaluation/llm_judge.py`,
`scripts/validate_judge.py`) but was not used in the final run.

**Protocols.** Free-form; compression (token classification in the style of LLMLingua-2); structured JSON with the
fields `hard_constraints`, `numerical_values`, `exceptions`, `prohibitions`, `open_questions`, `current_state`; and
ablations with a constraint ledger, receiver confirmation and a lightweight verifier. Ledger and verifier use only the
text of the specification, never the annotations of the benchmark.

**Frameworks.** The final run uses the Python runner of this repository. An adapter for AutoGen is included
(`src/agents/autogen_adapter.py`) but was not used in the final run.

**Decay models.** Geometric p^k, Weibull, beta-geometric and a two-phase model, compared by cross-validation over
tasks; a Weibull survival regression on features; `estimate_max_safe_chain_length(risk_threshold, fit)`.

**Statistics.** Confidence intervals resample whole tasks. Contrasts are paired, with sign-flip permutation tests and
Holm correction.

## Structure

```
configs/        experiment definitions with pinned model revisions
src/            benchmark, models, agents, evaluation, modeling, visualization
scripts/        run, export, fit, validate the judge, build the notebook
tests/          unit tests; fake models and simulated data exist only here
notebooks/      Colab notebook, generated by scripts/build_colab_notebook.py
results/        output of real runs (see results/README.md)
```

## Models and licences

Code: MIT. Qwen2.5-3B-Instruct: Qwen Research License (non-commercial research). Phi-4-mini-instruct: MIT.
