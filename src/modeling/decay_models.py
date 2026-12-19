"""Decay models of requirement retention over a chain (Task 4), written in PyTorch.

Population models describe R(k), the probability that a requirement is still available after k
handoffs.  They are fitted by maximum likelihood to Bernoulli observations at k = 1, 2, ...

    geometric       R(k) = p^k                        constant loss per handoff
    weibull         R(k) = exp(-(lambda k)^beta)      beta > 1: loss accelerates, beta < 1: it slows down
    beta_geometric  p differs between requirements and follows a Beta distribution
    two_phase       R(k) = q p^(k-1)                  the first handoff differs from the later ones
    saturated       one free value per observed k     reference for the goodness of fit, no extrapolation

Observations of one task are dependent (same chain, same text).  Confidence intervals therefore
resample whole tasks, and models are compared on held-out tasks.

FeatureSurvivalModel is a Weibull regression with interval-censored observations: it explains
the loss rate by requirement, protocol, model and topology features.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.func import grad, jacfwd, jacrev, vmap

DTYPE = torch.float64
RIDGE = 1e-5          # keeps parameters finite if nothing (or everything) was lost; relative to the mean NLL


def log1mexp(x: Tensor) -> Tensor:
    """log(1 - exp(x)) for x < 0, accurate for small and large |x|."""
    x = x.clamp(max=-1e-12)
    small = x > -math.log(2)
    a = torch.where(small, x, torch.full_like(x, -1.0))       # where() alone would leak nan gradients
    b = torch.where(small, torch.full_like(x, -1.0), x)
    return torch.where(small, torch.log(-torch.expm1(a)), torch.log1p(-torch.exp(b)))


# ---------------------------------------------------------------------------- optimiser
def hessian(f: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """Reverse-over-reverse; several times faster here than torch.func.hessian on a CPU."""
    return jacrev(jacrev(f))


def minimise(loss: Callable[..., Tensor], theta: Tensor, *data: Tensor, max_iter: int = 200,
             tol: float = 1e-9) -> Tensor:
    """Damped Newton method for many independent problems at once.

    theta has shape (B, P) and every data tensor has B as its first dimension, so all bootstrap
    replicates are solved in one go.
    """
    f, g, h = vmap(loss), vmap(grad(loss)), vmap(hessian(loss))
    theta = theta.clone()
    damping = torch.full((theta.shape[0],), 1e-4, dtype=DTYPE)
    value, eye = f(theta, *data), torch.eye(theta.shape[1], dtype=DTYPE)
    gradient, curvature = g(theta, *data), h(theta, *data)
    for _ in range(max_iter):
        if gradient.abs().max() < tol:
            break
        step = torch.linalg.solve(curvature + damping[:, None, None] * eye, gradient.unsqueeze(-1)).squeeze(-1)
        step = step * (2.0 / step.norm(dim=1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0)
        candidate = theta - step
        new = f(candidate, *data)
        better = new <= value + 1e-15
        if not better.any() and damping.min() > 1e8:
            break
        theta = torch.where(better[:, None], candidate, theta)
        value = torch.where(better, new, value)
        damping = torch.where(better, damping / 5, damping * 10).clamp(1e-10, 1e10)
        gradient, curvature = g(theta, *data), h(theta, *data)
    return theta


# --------------------------------------------------------------------- population models
@dataclass(frozen=True)
class DecayModel:
    name: str
    start: tuple[float, ...]                                   # also the centre of the weak ridge penalty
    log_survival: Callable[[Tensor, Tensor], Tensor]           # (theta, k) -> log R(k)
    parameters: Callable[[Tensor], dict[str, Tensor]]          # interpretable parameters


def _geometric(t: Tensor, k: Tensor) -> Tensor:
    return k * torch.nn.functional.logsigmoid(t[0])


def _weibull(t: Tensor, k: Tensor) -> Tensor:
    return -torch.exp(torch.exp(t[1]) * (t[0] + torch.log(k)))


def _beta_geometric(t: Tensor, k: Tensor) -> Tensor:
    total = torch.exp(t[1])
    b = total * torch.sigmoid(t[0])
    return torch.lgamma(b + k) - torch.lgamma(b) + torch.lgamma(total) - torch.lgamma(total + k)


def _two_phase(t: Tensor, k: Tensor) -> Tensor:
    logsig = torch.nn.functional.logsigmoid
    return logsig(t[0]) + (k - 1) * logsig(t[1])


POPULATION_MODELS = {m.name: m for m in (
    DecayModel("geometric", (2.0,), _geometric, lambda t: {"p": torch.sigmoid(t[..., 0])}),
    DecayModel("weibull", (-2.0, 0.0), _weibull,
               lambda t: {"lambda": torch.exp(t[..., 0]), "beta": torch.exp(t[..., 1])}),
    DecayModel("beta_geometric", (2.0, 2.0), _beta_geometric,
               lambda t: {"mean_p": torch.sigmoid(t[..., 0]), "concentration": torch.exp(t[..., 1])}),
    DecayModel("two_phase", (1.5, 2.5), _two_phase,
               lambda t: {"q_first": torch.sigmoid(t[..., 0]), "p_later": torch.sigmoid(t[..., 1])}),
)}


def saturated_model(ks: Sequence[int]) -> DecayModel:
    """One free parameter for every observed k."""
    grid = torch.tensor([float(k) for k in ks], dtype=DTYPE)

    def log_survival(t: Tensor, k: Tensor) -> Tensor:
        return torch.nn.functional.logsigmoid(t[torch.searchsorted(grid, k)])
    return DecayModel("saturated", (1.0,) * len(grid), log_survival,
                      lambda t: {f"R{int(k)}": torch.sigmoid(t[..., i]) for i, k in enumerate(grid)})


def bernoulli_nll(log_r: Tensor, kept: Tensor, total: Tensor) -> Tensor:
    """Negative log-likelihood of `kept` out of `total` observations per k, per observation."""
    return -(kept * log_r.clamp(max=-1e-12) + (total - kept) * log1mexp(log_r)).sum() / total.sum().clamp(min=1.0)


@dataclass
class RetentionCounts:
    """Number of kept and observed requirements per task (rows) and k (columns)."""
    ks: Tensor
    kept: Tensor
    total: Tensor

    @classmethod
    def from_frame(cls, df: pd.DataFrame, outcome: str = "retained") -> "RetentionCounts":
        table = df.groupby(["task_id", "k"])[outcome].agg(["sum", "count"])
        kept, total = table["sum"].unstack(fill_value=0), table["count"].unstack(fill_value=0)
        return cls(torch.tensor(kept.columns.to_numpy(dtype=float), dtype=DTYPE),
                   torch.tensor(kept.to_numpy(dtype=float), dtype=DTYPE),
                   torch.tensor(total.to_numpy(dtype=float), dtype=DTYPE))

    def weighted(self, weights: Tensor) -> tuple[Tensor, Tensor]:
        """Totals per k for every row of task weights, shape (B, K)."""
        return weights @ self.kept, weights @ self.total


def bootstrap_weights(n_tasks: int, n_boot: int, seed: int) -> Tensor:
    """How often each task is drawn in each bootstrap replicate, shape (B, tasks)."""
    draws = np.random.default_rng(seed).multinomial(n_tasks, np.full(n_tasks, 1 / n_tasks), size=n_boot)
    return torch.tensor(draws, dtype=DTYPE)


def _fit(model: DecayModel, ks: Tensor, kept: Tensor, total: Tensor) -> Tensor:
    centre = torch.tensor(model.start, dtype=DTYPE)

    def loss(theta: Tensor, kept_: Tensor, total_: Tensor) -> Tensor:
        return bernoulli_nll(model.log_survival(theta, ks), kept_, total_) + RIDGE * ((theta - centre) ** 2).sum()
    start = minimise(loss, centre.unsqueeze(0), kept.mean(0, keepdim=True), total.mean(0, keepdim=True))
    return minimise(loss, start.expand(kept.shape[0], -1), kept, total)        # replicates start at the joint optimum


@dataclass
class DecayFit:
    model: DecayModel
    theta: Tensor            # (P,)
    boot: Tensor             # (B, P)
    k_observed: int          # longest chain in the data

    def survival(self, ks: Sequence[float]) -> np.ndarray:
        k = torch.tensor([float(x) for x in ks], dtype=DTYPE)
        return torch.exp(self.model.log_survival(self.theta, k)).numpy()

    def survival_boot(self, ks: Sequence[float]) -> np.ndarray:
        k = torch.tensor([float(x) for x in ks], dtype=DTYPE)
        return torch.exp(vmap(lambda t: self.model.log_survival(t, k))(self.boot)).numpy()

    def parameter_table(self, level: float = 0.95) -> list[dict]:
        point, boot, a = self.model.parameters(self.theta), self.model.parameters(self.boot), (1 - level) / 2
        return [{"parameter": name, "estimate": float(point[name]),
                 "ci_low": float(torch.quantile(boot[name], a)), "ci_high": float(torch.quantile(boot[name], 1 - a))}
                for name in point]


def fit_decay(df: pd.DataFrame, model: str | DecayModel, outcome: str = "retained", n_boot: int = 1000,
              seed: int = 0) -> DecayFit:
    """Fit a population model; df needs the columns task_id, k and the 0/1 outcome."""
    model = POPULATION_MODELS[model] if isinstance(model, str) else model
    counts = RetentionCounts.from_frame(df, outcome)
    if len(counts.ks) < len(model.start):
        raise ValueError(f"{model.name} needs at least {len(model.start)} different chain lengths")
    weights = torch.cat([torch.ones(1, len(counts.kept), dtype=DTYPE),
                         bootstrap_weights(len(counts.kept), n_boot, seed)])
    theta = _fit(model, counts.ks, *counts.weighted(weights))
    return DecayFit(model, theta[0], theta[1:], int(counts.ks.max()))


def compare_models(df: pd.DataFrame, outcome: str = "retained", folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Cross-validated negative log-likelihood on held-out tasks, relative to the geometric model."""
    counts = RetentionCounts.from_frame(df, outcome)
    n = len(counts.kept)
    folds = min(folds, n)
    fold = torch.tensor(np.random.default_rng(seed).permutation(n) % folds)
    train = torch.stack([(fold != f).to(DTYPE) for f in range(folds)])
    models = [m for m in POPULATION_MODELS.values() if len(m.start) <= len(counts.ks)]
    per_task = {}
    for model in models + [saturated_model(counts.ks.tolist())]:
        theta = _fit(model, counts.ks, *counts.weighted(train))
        log_r = torch.stack([model.log_survival(theta[f], counts.ks) for f in fold])
        nll = -(counts.kept * log_r.clamp(max=-1e-12) + (counts.total - counts.kept) * log1mexp(log_r)).sum(1)
        per_task[model.name] = (nll / counts.total.sum(1)).numpy()
    rows = []
    for name, values in per_task.items():
        diff = values - per_task["geometric"]
        rows.append({"decay_model": name, "cv_nll": values.mean(), "delta_vs_geometric": diff.mean(),
                     "delta_se": diff.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan"), "n_tasks": n})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ safe chain length
def estimate_max_safe_chain_length(risk_threshold: float, fit: DecayFit, confidence: float = 0.95,
                                   horizon: int = 30) -> dict:
    """Longest chain whose loss probability 1 - R(k) stays within the accepted risk.

    k_point         uses the fitted curve
    k_conservative  uses the one-sided lower confidence bound of the curve
    A value of 0 means that a single handoff already exceeds the risk.  `extrapolated` marks
    values beyond the longest observed chain; they rest on the model, not on data.
    """
    if not 0 < risk_threshold < 1:
        raise ValueError("risk_threshold must lie between 0 and 1")
    ks = range(1, horizon + 1)
    lower = np.quantile(fit.survival_boot(ks), 1 - confidence, axis=0)

    def longest(curve: np.ndarray) -> int:
        unsafe = np.flatnonzero(1 - curve > risk_threshold + 1e-12)
        return int(unsafe[0]) if len(unsafe) else horizon
    point, conservative = longest(fit.survival(ks)), longest(lower)
    return {"risk_threshold": risk_threshold, "k_point": point, "k_conservative": conservative,
            "confidence": confidence, "extrapolated": point > fit.k_observed,
            "conservative_extrapolated": conservative > fit.k_observed, "at_horizon": point >= horizon}


# ------------------------------------------------------------ cluster-robust estimation
@dataclass
class ClusteredFit:
    theta: Tensor
    cov: Tensor

    def table(self, names: Sequence[str]) -> pd.DataFrame:
        est, se = self.theta.numpy(), self.cov.diagonal().clamp(min=0).sqrt().numpy()
        z = np.divide(est, se, out=np.full_like(est, np.nan), where=se > 0)
        p = [math.erfc(abs(v) / math.sqrt(2)) if v == v else float("nan") for v in z]
        return pd.DataFrame({"term": list(names), "estimate": est, "se": se, "ci_low": est - 1.96 * se,
                             "ci_high": est + 1.96 * se, "p": p})


def fit_clustered(row_nll: Callable[[Tensor], Tensor], cluster: Tensor, theta0: Tensor) -> ClusteredFit:
    """Maximum likelihood with a sandwich covariance that allows dependence within clusters."""
    n_rows, n_clusters = len(cluster), int(cluster.max()) + 1

    def per_cluster(theta: Tensor) -> Tensor:
        return torch.zeros(n_clusters, dtype=DTYPE).index_add(0, cluster, row_nll(theta))

    def loss(theta: Tensor) -> Tensor:
        return row_nll(theta).sum() / n_rows + RIDGE * ((theta - theta0) ** 2).sum()
    theta = minimise(loss, theta0.unsqueeze(0))[0]
    bread = torch.linalg.pinv(hessian(loss)(theta) * n_rows)
    scores = jacfwd(per_cluster)(theta)
    meat = scores.T @ scores * n_clusters / max(n_clusters - 1, 1)
    return ClusteredFit(theta.detach(), (bread @ meat @ bread).detach())


class Design:
    """Dummy coding with an explicit reference level for every categorical feature."""

    def __init__(self, df: pd.DataFrame, categorical: dict[str, str], numeric: Sequence[str] = ()):
        self.levels: list[tuple[str, str]] = []
        for column, reference in categorical.items():
            present = sorted(df[column].astype(str).unique())
            if len(present) < 2:
                continue
            base = reference if reference in present else present[0]
            self.levels += [(column, v) for v in present if v != base]
        self.numeric = [c for c in numeric if df[c].nunique() > 1]
        self.names = ["intercept"] + [f"{c}={v}" for c, v in self.levels] + self.numeric

    def matrix(self, df: pd.DataFrame) -> Tensor:
        columns = [np.ones(len(df))] + [(df[c].astype(str) == v).to_numpy(float) for c, v in self.levels]
        columns += [df[c].to_numpy(float) for c in self.numeric]
        return torch.tensor(np.stack(columns, axis=1), dtype=DTYPE)


def cluster_index(values: pd.Series) -> Tensor:
    return torch.tensor(pd.factorize(values)[0], dtype=torch.long)


def fit_logistic(df: pd.DataFrame, outcome: str, categorical: dict[str, str], numeric: Sequence[str] = (),
                 cluster: str = "task_id") -> pd.DataFrame:
    """Logistic regression with cluster-robust standard errors; estimates are log odds ratios."""
    design = Design(df, categorical, numeric)
    x, y = design.matrix(df), torch.tensor(df[outcome].to_numpy(float), dtype=DTYPE)
    fit = fit_clustered(lambda w: torch.nn.functional.softplus(x @ w) - y * (x @ w), cluster_index(df[cluster]),
                        torch.zeros(x.shape[1], dtype=DTYPE))
    table = fit.table(design.names)
    for column in ("estimate", "ci_low", "ci_high"):
        table[f"odds_ratio_{column}" if column != "estimate" else "odds_ratio"] = np.exp(table[column])
    return table.assign(n_rows=len(df), n_clusters=df[cluster].nunique())


# --------------------------------------------------------- feature-conditioned survival
def to_intervals(df: pd.DataFrame, outcome: str = "retained") -> pd.DataFrame:
    """Turn observations into intervals (lower, upper] that contain the time of loss.

    Linear chains are observed after every handoff: the interval is (T-1, T] for a first loss at
    handoff T and (k_max, inf) without loss.  In the other topologies the message after k stages
    is a separate message: if the requirement is missing, it was lost somewhere in (0, k].
    """
    key, linear = ["chain_id", "req_id"], df[df["topology"] == "linear"].sort_values("k")
    parts = []
    if len(linear):
        lost = linear[linear[outcome] == 0].groupby(key)["k"].min()
        rows = linear.drop_duplicates(key, keep="last").set_index(key).copy()
        first = lost.reindex(rows.index)
        rows["lower"] = np.where(first.notna(), first - 1, rows["k"]).astype(float)
        rows["upper"] = np.where(first.notna(), first, np.inf)
        parts.append(rows.reset_index())
    other = df[df["topology"] != "linear"].copy()
    if len(other):
        kept = other[outcome] == 1
        other["lower"] = np.where(kept, other["k"], 0).astype(float)
        other["upper"] = np.where(kept, np.inf, other["k"]).astype(float)
        parts.append(other)
    return pd.concat(parts, ignore_index=True)


class FeatureSurvivalModel:
    """Weibull regression: R(k | x) = exp(-(lambda(x) k)^beta(x)), log lambda = w·x, log beta = v·z.

    w·x contains all features; the shape beta may differ between topologies.
    """
    SCALE = {"category": "background", "protocol": "free_form", "topology": "linear", "model": "",
             "position_bin": "middle", "domain": "", "spec_length": "short"}
    NUMERIC = ("severity_centred", "unusual")

    def __init__(self, scale: dict[str, str] | None = None, numeric: Sequence[str] | None = None,
                 shape: dict[str, str] | None = None):
        self.scale = self.SCALE if scale is None else scale
        self.numeric = self.NUMERIC if numeric is None else tuple(numeric)
        self.shape = {"topology": "linear"} if shape is None else shape

    @staticmethod
    def _cumulative_hazard(eta: Tensor, log_beta: Tensor, k: Tensor) -> Tensor:
        positive = k > 0
        log_k = torch.log(torch.where(positive, k, torch.ones_like(k)))
        return torch.where(positive, torch.exp((torch.exp(log_beta) * (eta + log_k)).clamp(max=50.0)),
                           torch.zeros_like(k))

    def _row_nll(self, theta: Tensor, x: Tensor, z: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
        eta, log_beta = x @ theta[:x.shape[1]], z @ theta[x.shape[1]:]
        finite = torch.isfinite(upper)
        h_low = self._cumulative_hazard(eta, log_beta, lower)
        h_up = self._cumulative_hazard(eta, log_beta, torch.where(finite, upper, lower + 1))
        return h_low - torch.where(finite, log1mexp(h_low - h_up), torch.zeros_like(h_low))

    def fit(self, intervals: pd.DataFrame) -> "FeatureSurvivalModel":
        self.x_design = Design(intervals, self.scale, self.numeric)
        self.z_design = Design(intervals, self.shape)
        x, z = self.x_design.matrix(intervals), self.z_design.matrix(intervals)
        lower, upper = (torch.tensor(intervals[c].to_numpy(float), dtype=DTYPE) for c in ("lower", "upper"))
        start = torch.zeros(x.shape[1] + z.shape[1], dtype=DTYPE)
        start[0] = -2.0
        self.result = fit_clustered(lambda t: self._row_nll(t, x, z, lower, upper),
                                    cluster_index(intervals["task_id"]), start)
        return self

    def coefficients(self) -> pd.DataFrame:
        names = [f"log_lambda:{n}" for n in self.x_design.names] + [f"log_beta:{n}" for n in self.z_design.names]
        table = self.result.table(names)
        for column, name in (("estimate", "ratio"), ("ci_low", "ratio_ci_low"), ("ci_high", "ratio_ci_high")):
            table[name] = np.exp(table[column])
        return table

    def survival(self, df: pd.DataFrame, k: np.ndarray | float) -> np.ndarray:
        x, z, p = self.x_design.matrix(df), self.z_design.matrix(df), self.x_design.matrix(df).shape[1]
        ks = torch.as_tensor(np.broadcast_to(np.asarray(k, dtype=float), (len(df),)).copy(), dtype=DTYPE)
        return torch.exp(-self._cumulative_hazard(x @ self.result.theta[:p], z @ self.result.theta[p:], ks)).numpy()

    def nll(self, intervals: pd.DataFrame) -> np.ndarray:
        lower, upper = (torch.tensor(intervals[c].to_numpy(float), dtype=DTYPE) for c in ("lower", "upper"))
        return self._row_nll(self.result.theta, self.x_design.matrix(intervals), self.z_design.matrix(intervals),
                             lower, upper).numpy()


def cross_validate_features(df: pd.DataFrame, outcome: str = "retained", folds: int = 5,
                            seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-task predictions: NLL against a model without features, and a calibration table."""
    tasks = np.array(sorted(df["task_id"].unique()))
    folds = min(folds, len(tasks))
    fold = dict(zip(tasks, np.random.default_rng(seed).permutation(len(tasks)) % folds))
    intervals, scores, predictions = to_intervals(df, outcome), [], []
    which, which_long = intervals["task_id"].map(fold), df["task_id"].map(fold)
    for f in range(folds):
        train, test, long = intervals[which != f], intervals[which == f], df[which_long == f]
        full = FeatureSurvivalModel().fit(train)
        null = FeatureSurvivalModel(scale={}, numeric=(), shape={}).fit(train)
        scores.append(pd.DataFrame({"task_id": test["task_id"], "features": full.nll(test), "no_features": null.nll(test)}))
        predictions.append(pd.DataFrame({"task_id": long["task_id"], "k": long["k"], "observed": long[outcome],
                                         "predicted": full.survival(long, long["k"].to_numpy())}))
    per_task = pd.concat(scores).groupby("task_id").mean()
    diff = per_task["features"] - per_task["no_features"]
    score = pd.DataFrame([{"cv_nll_features": per_task["features"].mean(),
                           "cv_nll_no_features": per_task["no_features"].mean(), "delta": diff.mean(),
                           "delta_se": diff.std(ddof=1) / math.sqrt(len(diff)), "n_tasks": len(diff)}])
    pred = pd.concat(predictions)
    pred["bin"] = pd.qcut(pred["predicted"], 10, labels=False, duplicates="drop")
    calibration = pred.groupby("bin").agg(predicted=("predicted", "mean"), observed=("observed", "mean"),
                                          n=("observed", "size")).reset_index()
    return score, calibration
