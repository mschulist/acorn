import itertools
import os
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density

from occubed.cs_calibrated import occu_cs_calibrated
from occubed.cs_comb import (
    CombFit,
    comb_prob_positive_draws,
    comb_reviewable_mask,
    fit_comb,
    occu_comb_calibrated,
    select_comb_samples,
    simulate_comb_calibrated,
)

BETA = np.array([[0.3, 0.8]])
ALPHA_PC = np.array([[-0.2, 0.5]])
ALPHA_ARU = np.array([[-0.7, 0.4]])
PARAMS = dict(
    beta=jnp.asarray(BETA),
    alpha_PC=jnp.asarray(ALPHA_PC),
    alpha_ARU=jnp.asarray(ALPHA_ARU),
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _probability(coefs, covs):
    return _sigmoid(coefs[0, 0] + covs @ coefs[0, 1:])


def _small_problem(n_periods=2):
    """Sites with a PC detection, a reviewed positive, and missing values."""

    rng = np.random.default_rng(1)
    PC_obs = np.zeros((1, 4, n_periods, 2))
    PC_obs[0, 0, 0, 1] = 1.0
    PC_obs[0, 2, 0, 0] = np.nan
    verified = np.full((1, 4, n_periods, 3), np.nan)
    verified[0, 1, 0, 0] = 1.0
    verified[0, 1, 0, 1] = 0.0
    verified[0, 3, 0, 2] = 0.0
    log_bf = rng.normal(size=verified.shape) * 2
    log_bf[0, 2, 0, 1] = np.nan
    ARU_obs_covs = rng.normal(size=(4, n_periods, 3, 1))
    ARU_obs_covs[3, 0, 0, 0] = np.nan
    return dict(
        site_covs=rng.normal(size=(4, 1)),
        PC_obs_covs=rng.normal(size=(4, n_periods, 2, 1)),
        ARU_obs_covs=ARU_obs_covs,
        score_log_bf=log_bf,
        PC_obs=PC_obs,
        verified_f=verified,
    )


def _enumerate(problem):
    """Brute-force evidence and P(f=1) by summing over every (z, f)."""

    p_pc = _probability(ALPHA_PC, problem["PC_obs_covs"])
    p_aru = _probability(ALPHA_ARU, problem["ARU_obs_covs"])
    psi = _probability(BETA, problem["site_covs"])
    n_sites, n_periods, n_rep = p_aru.shape
    evidence = np.zeros((n_sites, n_periods))
    positive = np.zeros(p_aru.shape)
    for i, t in np.ndindex(n_sites, n_periods):
        used = np.isfinite(p_aru[i, t])
        for z, *f in itertools.product((0, 1), repeat=1 + n_rep):
            weight = psi[i] if z else 1 - psi[i]
            for y, p in zip(problem["PC_obs"][0, i, t], p_pc[i, t]):
                if np.isfinite(y):
                    weight *= z * p if y else 1 - z * p
            for j in range(n_rep):
                p = p_aru[i, t, j] if used[j] else 0.5
                weight *= z * p if f[j] else 1 - z * p
                if not used[j]:
                    continue
                label = problem["verified_f"][0, i, t, j]
                log_bf = problem["score_log_bf"][0, i, t, j]
                if np.isfinite(label):
                    weight *= f[j] == label
                elif np.isfinite(log_bf) and f[j]:
                    weight *= np.exp(log_bf)
            evidence[i, t] += weight
            positive[i, t] += weight * np.asarray(f)
    return evidence, positive / evidence[..., None]


def _model_log_likelihood(model, params, problem):
    problem = {k: None if v is None else jnp.asarray(v) for k, v in problem.items()}
    joint, trace = log_density(model, (), problem, params)
    prior = sum(
        site["fn"].log_prob(site["value"]).sum()
        for name, site in trace.items()
        if name in params
    )
    return float(joint - prior)


def _comb_fit(problem, params=PARAMS):
    """Wrap a single known parameter draw as if it had been fitted."""

    kwargs = {k: jnp.asarray(v) for k, v in problem.items()}
    _, trace = log_density(occu_comb_calibrated, (), kwargs, params)
    names = ("psi", "PC_prob_detection", "ARU_prob_detection")
    return CombFit(
        results=SimpleNamespace(samples={n: trace[n]["value"][None] for n in names}),
        calibration=None,
        score_log_bf=problem["score_log_bf"],
        score_log_bf_draws=problem["score_log_bf"][None],
        scores_obs=kwargs["score_log_bf"],
        **{k: v for k, v in kwargs.items() if k != "score_log_bf"},
    )


def test_likelihood_matches_enumeration():
    problem = _small_problem()
    evidence, _ = _enumerate(problem)
    actual = _model_log_likelihood(occu_comb_calibrated, PARAMS, problem)
    assert actual == pytest.approx(np.log(evidence).sum(), abs=1e-4)


def test_without_point_counts_matches_occu_cs_calibrated():
    problem = _small_problem()
    problem["PC_obs"] = None
    comb = _model_log_likelihood(occu_comb_calibrated, PARAMS, problem)
    acorn = _model_log_likelihood(
        occu_cs_calibrated,
        dict(beta=PARAMS["beta"], alpha=PARAMS["alpha_ARU"]),
        dict(
            site_covs=problem["site_covs"],
            obs_covs=problem["ARU_obs_covs"],
            score_log_bf=problem["score_log_bf"],
            verified_f=problem["verified_f"],
        ),
    )
    assert comb == pytest.approx(acorn, abs=1e-4)


def test_gradient_is_finite_with_confirmed_occupancy():
    problem = {k: jnp.asarray(v) for k, v in _small_problem().items()}
    gradient = jax.grad(
        lambda params: log_density(occu_comb_calibrated, (), problem, params)[0]
    )(PARAMS)
    assert all(jnp.isfinite(value).all() for value in gradient.values())


def test_prob_positive_matches_enumeration():
    problem = _small_problem()
    _, expected = _enumerate(problem)
    comb_fit = _comb_fit(problem)
    reviewable = np.asarray(comb_reviewable_mask(comb_fit))
    actual = np.asarray(comb_prob_positive_draws(comb_fit))[0]
    np.testing.assert_allclose(actual[reviewable], expected[reviewable], atol=1e-5)
    assert not reviewable[1, 0, 0]  # reviewed
    assert not reviewable[2, 0, 1]  # no score
    assert not reviewable[3, 0, 0]  # missing covariate


def test_point_count_detection_raises_prob_positive():
    problem = _small_problem(n_periods=1)
    with_detection = np.asarray(comb_prob_positive_draws(_comb_fit(problem)))[0]
    problem["PC_obs"][0, 0] = 0.0
    without_detection = np.asarray(comb_prob_positive_draws(_comb_fit(problem)))[0]
    assert (with_detection[0] > without_detection[0]).all()
    np.testing.assert_allclose(with_detection[1:], without_detection[1:])


def test_max_score_ranks_negative_scores():
    problem = _small_problem(n_periods=1)
    problem["verified_f"][:] = np.nan
    problem["ARU_obs_covs"][:] = 0.0
    problem["score_log_bf"] = -1.0 - np.arange(12.0).reshape(1, 4, 1, 3)
    comb_fit = _comb_fit(problem)
    for method in ("max_score", "target_eig"):  # target_eig seeds with max_score
        selected, _ = select_comb_samples(comb_fit, 2, method=method)
        assert np.flatnonzero(np.asarray(selected)).tolist() == [0, 1]


def test_mismatched_scores_are_rejected():
    data, _ = simulate_comb_calibrated(n_sites=5)
    data["scores_obs"] = data["scores_obs"][..., :-1]
    with pytest.raises(ValueError, match="score_log_bf must have shape"):
        fit_comb(**data)


def test_review_round_end_to_end():
    data, true_params = simulate_comb_calibrated(n_sites=40, n_periods=2)
    verified_f = np.full(true_params["f"].shape, np.nan)
    verified_f[:, :10] = true_params["f"][:, :10]
    comb_fit = fit_comb(
        **data,
        verified_f=verified_f,
        num_chains=1,
        num_warmup=200,
        num_samples=200,
        site_random_effects=True,
    )
    assert float(comb_fit.results.samples["psi"].mean()) == pytest.approx(
        true_params["z"].mean(), abs=0.15
    )
    selected, diagnostics = select_comb_samples(comb_fit, 5)
    selected = np.asarray(selected)
    assert selected.shape == true_params["f"].shape[1:]
    assert selected.sum() == 5
    assert not selected[:10].any()
    assert np.nanmax(np.asarray(diagnostics["target_eig"])) > 0
