"""Parameter recovery on simulated data.  Simulated data exist only in this test file."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.modeling.decay_models import (POPULATION_MODELS, FeatureSurvivalModel, RetentionCounts, compare_models,
                                       cross_validate_features, estimate_max_safe_chain_length, fit_decay,
                                       fit_logistic, log1mexp, to_intervals)


def simulate(survival, n_tasks=60, chains=4, reqs=10, k_max=6, seed=0, **columns) -> pd.DataFrame:
    """Nested chains: one uniform number per requirement decides at which handoff it is lost."""
    rng, ks = np.random.default_rng(seed), np.arange(1, k_max + 1)
    curve = np.array([survival(k) for k in ks])
    rows = []
    for t in range(n_tasks):
        for c in range(chains):
            for r in range(reqs):
                kept = rng.random() < curve
                rows += [(f"t{t}", f"t{t}c{c}", f"r{r}", k, int(s)) for k, s in zip(ks, kept)]
    return pd.DataFrame(rows, columns=["task_id", "chain_id", "req_id", "k", "retained"]).assign(**columns)


def test_log1mexp():
    x = torch.tensor([-1e-9, -0.1, -1.0, -50.0], dtype=torch.float64, requires_grad=True)
    y = log1mexp(x)
    assert torch.allclose(y, torch.tensor([math.log(-math.expm1(v)) for v in x.tolist()], dtype=torch.float64))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("name,curve,truth", [
    ("geometric", lambda k: 0.85 ** k, {"p": 0.85}),
    ("weibull", lambda k: math.exp(-(0.15 * k) ** 1.6), {"lambda": 0.15, "beta": 1.6}),
    ("weibull", lambda k: math.exp(-(0.05 * k) ** 0.5), {"lambda": 0.05, "beta": 0.5}),
    ("two_phase", lambda k: 0.7 * 0.95 ** (k - 1), {"q_first": 0.7, "p_later": 0.95}),
])
def test_parameters_are_recovered(name, curve, truth):
    fit = fit_decay(simulate(curve), name, n_boot=300)
    for row in fit.parameter_table():
        assert row["estimate"] == pytest.approx(truth[row["parameter"]], rel=0.15)
        assert row["ci_low"] < row["estimate"] < row["ci_high"]
    ks = [1, 3, 6]
    assert np.allclose(fit.survival(ks), [curve(k) for k in ks], atol=0.03)


def test_beta_geometric_recovers_the_curve():
    a, b = 0.6, 3.4
    curve = lambda k: math.prod((b + i) / (a + b + i) for i in range(k))
    fit = fit_decay(simulate(curve, n_tasks=100), "beta_geometric", n_boot=50)
    assert np.allclose(fit.survival(range(1, 7)), [curve(k) for k in range(1, 7)], atol=0.03)


def test_fit_agrees_with_scipy():
    optimize = pytest.importorskip("scipy.optimize")
    df = simulate(lambda k: math.exp(-(0.2 * k) ** 1.3), n_tasks=20)
    counts = RetentionCounts.from_frame(df)
    ks, kept, total = counts.ks.numpy(), counts.kept.sum(0).numpy(), counts.total.sum(0).numpy()

    def nll(t):
        h = np.exp(np.exp(t[1]) * (t[0] + np.log(ks)))
        return -(kept * -h + (total - kept) * np.log(-np.expm1(-h))).sum() / total.sum()
    best = optimize.minimize(nll, [-2.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12}).x
    assert np.allclose(fit_decay(df, "weibull", n_boot=2).theta.numpy(), best, atol=5e-3)


def test_interval_coverage():
    """The 95 % task bootstrap covers the true value about 95 % of the time."""
    hits = 0
    for seed in range(60):
        row = fit_decay(simulate(lambda k: 0.8 ** k, n_tasks=40, chains=1, reqs=5, seed=seed), "geometric",
                        n_boot=200, seed=seed).parameter_table()[0]
        hits += row["ci_low"] <= 0.8 <= row["ci_high"]
    assert hits >= 51


def test_model_comparison_prefers_the_true_shape():
    table = compare_models(simulate(lambda k: math.exp(-(0.15 * k) ** 2.0))).set_index("decay_model")
    assert table.loc["weibull", "delta_vs_geometric"] < -2 * table.loc["weibull", "delta_se"]
    flat = compare_models(simulate(lambda k: 0.85 ** k)).set_index("decay_model")
    assert abs(flat.loc["weibull", "delta_vs_geometric"]) < 0.005


@pytest.mark.parametrize("level", [0, 1])
def test_degenerate_data(level):
    df = simulate(lambda k: float(level), n_tasks=10)
    for name in POPULATION_MODELS:
        curve = fit_decay(df, name, n_boot=20).survival(range(1, 7))
        assert np.isfinite(curve).all() and np.allclose(curve, level, atol=0.1), (name, curve)


def test_max_safe_chain_length():
    fit = fit_decay(simulate(lambda k: 0.95 ** k, n_tasks=200), "geometric", n_boot=200)
    expected = {0.01: 0, 0.12: 2, 0.20: 4, 0.50: 13}          # largest k with 0.95^k >= 1 - risk
    for risk, k in expected.items():
        r = estimate_max_safe_chain_length(risk, fit)
        assert abs(r["k_point"] - k) <= (1 if k > 6 else 0)
        assert r["k_conservative"] <= r["k_point"]
        assert r["extrapolated"] is (r["k_point"] > 6)
    with pytest.raises(ValueError):
        estimate_max_safe_chain_length(1.5, fit)


FEATURES = dict(topology="linear", position_bin="middle", domain="a", spec_length="short", severity_centred=0.0,
                unusual=0)


def test_feature_model_recovers_effects():
    beta = 1.4
    rates = {("numerical", "free_form"): 0.30, ("numerical", "structured"): 0.15,
             ("background", "free_form"): 0.10, ("background", "structured"): 0.05}
    parts = [simulate(lambda k, r=r: math.exp(-(r * k) ** beta), n_tasks=60, reqs=5, seed=i, category=c, protocol=p,
                      model="m", **FEATURES).assign(chain_id=lambda d, i=i: d["chain_id"] + f"-{i}")
             for i, ((c, p), r) in enumerate(rates.items())]
    hub = simulate(lambda k: math.exp(-(0.1 * k) ** 1.0), n_tasks=60, reqs=10, seed=9, category="background",
                   protocol="free_form", model="m", **{**FEATURES, "topology": "hub"})
    df = pd.concat(parts + [hub[hub["k"] % 2 == 0].assign(chain_id=lambda d: d["chain_id"] + "-hub")])
    table = FeatureSurvivalModel().fit(to_intervals(df)).coefficients().set_index("term")["ratio"]
    assert table["log_lambda:category=numerical"] == pytest.approx(3.0, rel=0.15)
    assert table["log_lambda:protocol=structured"] == pytest.approx(0.5, rel=0.15)
    assert table["log_beta:intercept"] == pytest.approx(beta, rel=0.1)
    assert table["log_beta:topology=hub"] == pytest.approx(1 / beta, rel=0.2)
    score, calibration = cross_validate_features(df)
    assert score["delta"][0] < -2 * score["delta_se"][0]
    assert (calibration["predicted"] - calibration["observed"]).abs().max() < 0.08


def test_intervals():
    df = pd.DataFrame({"chain_id": ["c"] * 6 + ["h"] * 2, "req_id": ["a"] * 3 + ["b"] * 3 + ["a"] * 2,
                       "topology": ["linear"] * 6 + ["hub"] * 2, "k": [1, 2, 3, 1, 2, 3, 2, 4],
                       "retained": [1, 0, 1, 1, 1, 1, 1, 0], "task_id": "t"})
    got = to_intervals(df).set_index(["chain_id", "req_id", "k"])[["lower", "upper"]]
    assert got.loc[("c", "a")].values.tolist() == [[1.0, 2.0]]          # re-emergence at k=3 does not undo the loss
    assert got.loc[("c", "b")].values.tolist() == [[3.0, np.inf]]
    assert got.loc[("h", "a")].values.tolist() == [[2.0, np.inf], [0.0, 4.0]]


def test_logistic_regression():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"task_id": rng.integers(0, 80, 8000), "g": rng.choice(["a", "b"], 8000),
                       "x": rng.normal(size=8000)})
    eta = -1 + 0.8 * (df["g"] == "b") + 0.5 * df["x"]
    df["y"] = (rng.random(8000) < 1 / (1 + np.exp(-eta))).astype(int)
    t = fit_logistic(df, "y", {"g": "a"}, ["x"]).set_index("term")
    assert t["estimate"]["g=b"] == pytest.approx(0.8, abs=0.15) and t["estimate"]["x"] == pytest.approx(0.5, abs=0.1)
    assert 0.02 < t["se"]["g=b"] < 0.09
