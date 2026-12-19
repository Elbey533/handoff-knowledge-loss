# Results

Each run has its own folder `results/<run>/`. The files are written by the scripts and never edited by hand.

| Path | Content |
|---|---|
| `manifest.json` | config, model revisions, package versions, GPU, duration |
| `traces/` | specifications, messages and decision sheets; in Git only for `fast_final` |
| `csv/` | tables below |
| `verdicts_before_rule_correction.csv.gz` | verdicts of the original export, before the rules were corrected after the run |
| `figures/` | figures drawn from the tables |

Common columns: `estimate`, `ci_low`, `ci_high` (95 % task bootstrap), `n_tasks`; `p_holm` is corrected inside the
family of tests; `model = all` pools the models and exists only for conditions that were run with every model.

| Table | Content |
|---|---|
| `survival_long.csv.gz` | one row per chain, k and requirement; source of most other tables |
| `chain_metrics` | one row per chain and k: R, R weighted, cost, decision sheet |
| `retention_by_*` | retention by hop, category, position, severity, domain, unusual content, source |
| `loss_per_handoff`, `loss_by_*` | loss among requirements the sender still had; restoration of lost ones |
| `category_contrasts` | each category against the others, unusual against standard, positions |
| `protocol_tradeoff`, `protocol_contrasts` | retention, tokens, success per protocol; paired differences |
| `topology_*`, `length_*` | matched comparison of topologies and specification lengths |
| `failure_taxonomy` | failure mode at the handoff at which a requirement is lost |
| `information_retention`, `information_between_hops` | retained bits; mutual information between hops |
| `regression_loss` | logistic regression of loss per handoff, standard errors clustered by task |
| `task_success`, `decision_sheet_controls` | decisions; references with full specification and empty message |
| `verifier_validity` | correct decisions given the verdict of the rules |
| `undecided_verdicts` | share of verdicts in modes where the rules are least certain |
| `decay_model_comparison`, `decay_model_parameters`, `decay_curves` | decay models |
| `max_safe_chain_length` | longest chain per accepted risk; `extrapolated` marks values beyond the data |
| `message_copying` | share of messages identical to the previous one |
| `rule_correction_effect` | retention before and after the rule correction |
| `feature_model_*` | survival regression: coefficients, cross-validation, calibration |
