"""Targeted review for occupancy models combining point counts and ARU scores.

This is the recording-level counterpart of biolith's ``occu_comb``. There, a score
depends on the occupancy state ``z`` of the site. Here, as in ``occu_cs_calibrated``,
it depends on ``f``, whether the species is present in that recording, which is what
a reviewer can verify::

    z            ~ Bernoulli(psi)
    y_PC | z     ~ Bernoulli(z * p_PC)
    f | z        ~ Bernoulli(z * p_ARU)
    score | f    ~ Normal(mu_f, sigma_f)      (calibrated outside the occupancy model)

Binary ARU detections are deliberately not an input: when they are thresholded
scores, using both would count the same evidence twice.

Typical review round::

    comb_fit = fit_comb(**data, verified_f=verified_f, num_chains=1)
    selected, diagnostics = select_comb_samples(comb_fit, n_reviews=5)
    # review `selected`, write 0/1 into verified_f[0][selected], and repeat

The model supports several species, but calibration and selection need exactly one.
"""

from dataclasses import dataclass
from typing import Any, Optional, Type

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist

from biolith.regression import AbstractRegression, LinearRegression
from biolith.utils import fit
from biolith.utils.modeling import flatten_covariates, reshape_predictions
from biolith.utils.spatial import sample_spatial_effects
from occubed.priors import DEFAULT_LOGIT_COEF_PRIOR
from occubed.review_policies import (
    DEFAULT_CUT_NORMAL_SCORE_CALIBRATION_KWARGS,
    count_reviewed_positives,
    fit_cut_normal_score_calibration,
    score_candidates_target_eig,
    select_random_reviewable_samples,
    select_top_acquisition_samples,
)
from occubed.score_calibration import ScoreMixtureCalibration

PROB_EPS = 1e-12
SELECTION_METHODS = ("target_eig", "max_score", "random")


def _check_shapes(site_covs, PC_obs_covs, ARU_obs_covs, PC_obs, score_log_bf, labels):
    if site_covs.ndim != 2:
        raise ValueError("site_covs must have shape (n_sites, n_site_covs).")
    for name, covs in (("PC_obs_covs", PC_obs_covs), ("ARU_obs_covs", ARU_obs_covs)):
        if covs.ndim != 4 or covs.shape[0] != site_covs.shape[0]:
            raise ValueError(
                f"{name} must have shape (n_sites, n_periods, n_replicates, n_covs)."
            )
    if PC_obs_covs.shape[1] != ARU_obs_covs.shape[1]:
        raise ValueError("PC_obs_covs and ARU_obs_covs must have the same n_periods.")

    n_species = None
    for name, values, covs in (
        ("score_log_bf", score_log_bf, ARU_obs_covs),
        ("verified_f", labels, ARU_obs_covs),
        ("PC_obs", PC_obs, PC_obs_covs),
    ):
        if values is None:
            continue
        if values.ndim != 4 or values.shape[1:] != covs.shape[:3]:
            raise ValueError(
                f"{name} must have shape (n_species, n_sites, n_periods, n_replicates) "
                f"matching its covariates {covs.shape[:3]}, got {values.shape}."
            )
        if n_species is not None and values.shape[0] != n_species:
            raise ValueError("All observations must have the same number of species.")
        n_species = values.shape[0]
    if n_species is None:
        raise ValueError("Provide at least one of score_log_bf, verified_f or PC_obs.")
    return n_species


def _missing_covariates(site_covs, obs_covs):
    return (
        jnp.isnan(obs_covs).any(axis=-1)
        | jnp.isnan(site_covs).any(axis=-1)[:, None, None]
    )


def _mask_observations(values, missing):
    return None if values is None else jnp.where(missing, jnp.nan, values)


def _log_probabilities(prob):
    prob = jnp.clip(prob, PROB_EPS, 1.0 - PROB_EPS)
    return jnp.log(prob), jnp.log1p(-prob)


def _label_log_likelihoods(prob_detection, labels):
    """Log-likelihood of false-positive-free labels given z=1 and z=0."""

    if labels is None:
        return jnp.zeros_like(prob_detection), jnp.zeros_like(prob_detection)
    log_p, log_1mp = _log_probabilities(prob_detection)
    present = jnp.isfinite(labels)
    positive = present & (labels > 0.5)
    occupied = jnp.where(positive, log_p, jnp.where(present, log_1mp, 0.0))
    unoccupied = jnp.where(positive, -jnp.inf, 0.0)
    return occupied, unoccupied


def _aru_log_likelihoods(prob_detection, score_log_bf, verified_f):
    """ARU log-likelihood given z=1 and z=0, up to log p(score | f=0).

    A reviewed label replaces the score of that recording.
    """

    occupied, unoccupied = _label_log_likelihoods(prob_detection, verified_f)
    if score_log_bf is not None:
        use_score = jnp.isfinite(score_log_bf)
        if verified_f is not None:
            use_score = use_score & ~jnp.isfinite(verified_f)
        log_bf = jnp.where(use_score, score_log_bf, 0.0)
        log_p, log_1mp = _log_probabilities(prob_detection)
        occupied = jnp.where(
            use_score, jnp.logaddexp(log_1mp, log_p + log_bf), occupied
        )
    return occupied, unoccupied


def occu_comb_calibrated(
    site_covs: jnp.ndarray,
    PC_obs_covs: jnp.ndarray,
    ARU_obs_covs: jnp.ndarray,
    score_log_bf: Optional[jnp.ndarray] = None,
    PC_obs: Optional[jnp.ndarray] = None,
    verified_f: Optional[jnp.ndarray] = None,
    coords: Optional[jnp.ndarray] = None,
    ell: float = 1.0,
    prior_beta: dist.Distribution = DEFAULT_LOGIT_COEF_PRIOR,
    prior_alpha: dist.Distribution = DEFAULT_LOGIT_COEF_PRIOR,
    regressor_occ: Type[AbstractRegression] = LinearRegression,
    regressor_PC_det: Type[AbstractRegression] = LinearRegression,
    regressor_ARU_det: Type[AbstractRegression] = LinearRegression,
    prior_gp_sd: dist.Distribution = dist.HalfNormal(1.0),
    prior_gp_length: dist.Distribution = dist.HalfNormal(1.0),
    site_random_effects: bool = False,
    PC_obs_random_effects: bool = False,
    ARU_obs_random_effects: bool = False,
    prior_site_re_sd: dist.Distribution = dist.HalfNormal(1.0),
    prior_obs_re_sd: dist.Distribution = dist.HalfNormal(1.0),
) -> None:
    """Combined point count and calibrated continuous-score occupancy model.

    Parameters
    ----------
    site_covs
        Site covariates (n_sites, n_site_covs).
    PC_obs_covs, ARU_obs_covs
        Detection covariates (n_sites, n_periods, n_replicates, n_covs). The two
        surveys may have different numbers of replicates and covariates.
    score_log_bf
        ``log p(score | f=1) - log p(score | f=0)`` for each recording, of shape
        (n_species, n_sites, n_periods, ARU_replicates). ``NaN`` means no score.
    PC_obs
        Binary point count detections (n_species, n_sites, n_periods,
        PC_replicates), assumed free of false positives. ``NaN`` means no survey.
    verified_f
        Reviewed recording labels, shaped like ``score_log_bf``. ``NaN`` means
        unreviewed.

    The remaining arguments match biolith's ``occu_comb``.
    """

    n_species = _check_shapes(
        site_covs, PC_obs_covs, ARU_obs_covs, PC_obs, score_log_bf, verified_f
    )
    n_sites, n_site_covs = site_covs.shape
    n_periods = PC_obs_covs.shape[1]

    PC_missing = _missing_covariates(site_covs, PC_obs_covs)
    ARU_missing = _missing_covariates(site_covs, ARU_obs_covs)
    PC_obs = _mask_observations(PC_obs, PC_missing)
    score_log_bf = _mask_observations(score_log_bf, ARU_missing)
    verified_f = _mask_observations(verified_f, ARU_missing)

    # Reverse axes to match the plates: (replicates, periods, sites, species).
    def _to_plates(values):
        return None if values is None else jnp.asarray(values).transpose((3, 2, 1, 0))

    PC_obs, score_log_bf, verified_f = map(
        _to_plates, (PC_obs, score_log_bf, verified_f)
    )
    site_covs_flat, site_shape = flatten_covariates(jnp.nan_to_num(site_covs).T)
    PC_covs_flat, PC_shape = flatten_covariates(_to_plates(jnp.nan_to_num(PC_obs_covs)))
    ARU_covs_flat, ARU_shape = flatten_covariates(
        _to_plates(jnp.nan_to_num(ARU_obs_covs))
    )

    if coords is not None:
        w = sample_spatial_effects(
            coords, ell=ell, prior_gp_sd=prior_gp_sd, prior_gp_length=prior_gp_length
        )
    else:
        w = jnp.zeros(n_sites)

    if site_random_effects:
        site_re_sd = numpyro.sample("site_re_sd", prior_site_re_sd)
    if PC_obs_random_effects:
        PC_obs_re_sd = numpyro.sample("PC_obs_re_sd", prior_obs_re_sd)
    if ARU_obs_random_effects:
        ARU_obs_re_sd = numpyro.sample("ARU_obs_re_sd", prior_obs_re_sd)

    with numpyro.plate("species", n_species, dim=-1):
        reg_occ = regressor_occ("beta", n_site_covs, prior=prior_beta)
        reg_PC_det = regressor_PC_det(
            "alpha_PC", PC_obs_covs.shape[-1], prior=prior_alpha
        )
        reg_ARU_det = regressor_ARU_det(
            "alpha_ARU", ARU_obs_covs.shape[-1], prior=prior_alpha
        )

        with numpyro.plate("site", n_sites, dim=-2):
            site_re_occ = site_re_det = 0.0
            if site_random_effects:
                site_re_occ = numpyro.sample("site_re_occ", dist.Normal(0, site_re_sd))
                site_re_det = numpyro.sample("site_re_det", dist.Normal(0, site_re_sd))
            occ_linear = (
                reshape_predictions(reg_occ(site_covs_flat), site_shape)
                + w[:, None]
                + site_re_occ
            )

            with numpyro.plate("period", n_periods, dim=-3):
                psi = numpyro.deterministic("psi", jax.nn.sigmoid(occ_linear))

                with numpyro.plate("PC_replicate", PC_shape[0], dim=-4):
                    PC_obs_re = 0.0
                    if PC_obs_random_effects:
                        PC_obs_re = numpyro.sample(
                            "PC_obs_re", dist.Normal(0, PC_obs_re_sd)
                        )
                    PC_prob_detection = numpyro.deterministic(
                        "PC_prob_detection",
                        jax.nn.sigmoid(
                            reshape_predictions(reg_PC_det(PC_covs_flat), PC_shape)
                            + site_re_det
                            + PC_obs_re
                        ),
                    )

                with numpyro.plate("ARU_replicate", ARU_shape[0], dim=-4):
                    ARU_obs_re = 0.0
                    if ARU_obs_random_effects:
                        ARU_obs_re = numpyro.sample(
                            "ARU_obs_re", dist.Normal(0, ARU_obs_re_sd)
                        )
                    ARU_prob_detection = numpyro.deterministic(
                        "ARU_prob_detection",
                        jax.nn.sigmoid(
                            reshape_predictions(reg_ARU_det(ARU_covs_flat), ARU_shape)
                            + site_re_det
                            + ARU_obs_re
                        ),
                    )

                # Marginalize z over both surveys jointly.
                PC_occ, PC_unocc = _label_log_likelihoods(PC_prob_detection, PC_obs)
                ARU_occ, ARU_unocc = _aru_log_likelihoods(
                    ARU_prob_detection, score_log_bf, verified_f
                )
                log_psi, log_1mpsi = _log_probabilities(psi)
                numpyro.factor(
                    "PC_ARU_obs",
                    jnp.logaddexp(
                        log_1mpsi + PC_unocc.sum(axis=0) + ARU_unocc.sum(axis=0),
                        log_psi + PC_occ.sum(axis=0) + ARU_occ.sum(axis=0),
                    ),
                )


@dataclass(frozen=True)
class CombFit:
    """A fitted model with the inputs needed to choose the next reviews."""

    results: Any
    calibration: ScoreMixtureCalibration
    score_log_bf: np.ndarray
    score_log_bf_draws: np.ndarray
    site_covs: jnp.ndarray
    PC_obs_covs: jnp.ndarray
    ARU_obs_covs: jnp.ndarray
    scores_obs: jnp.ndarray
    PC_obs: Optional[jnp.ndarray]
    verified_f: jnp.ndarray


def fit_comb(
    site_covs,
    PC_obs_covs,
    ARU_obs_covs,
    scores_obs,
    PC_obs=None,
    verified_f=None,
    calibration_kwargs=None,
    **fit_kwargs,
) -> CombFit:
    """Calibrate the scores, then fit :func:`occu_comb_calibrated`.

    ``scores_obs`` holds one score per ARU replicate. ``calibration_kwargs`` override
    ``DEFAULT_CUT_NORMAL_SCORE_CALIBRATION_KWARGS``; note its prior expects about 1%
    of recordings to be positive (``score_calibration_prevalence_mean``).
    ``fit_kwargs`` go to biolith's ``fit`` (e.g. ``num_chains``) and to the model
    (e.g. ``coords``).
    """

    site_covs, PC_obs_covs, ARU_obs_covs, scores_obs = (
        jnp.asarray(values, dtype=float)
        for values in (site_covs, PC_obs_covs, ARU_obs_covs, scores_obs)
    )
    PC_obs = None if PC_obs is None else jnp.asarray(PC_obs, dtype=float)
    verified_f = (
        jnp.full(scores_obs.shape, jnp.nan)
        if verified_f is None
        else jnp.asarray(verified_f, dtype=float)
    )
    n_species = _check_shapes(
        site_covs, PC_obs_covs, ARU_obs_covs, PC_obs, scores_obs, verified_f
    )
    if n_species != 1:
        raise ValueError("Score calibration and review support one species at a time.")

    calibration, score_log_bf, score_log_bf_draws = fit_cut_normal_score_calibration(
        scores_obs,
        verified_f,
        {**DEFAULT_CUT_NORMAL_SCORE_CALIBRATION_KWARGS, **(calibration_kwargs or {})},
    )
    results = fit(
        occu_comb_calibrated,
        site_covs=site_covs,
        PC_obs_covs=PC_obs_covs,
        ARU_obs_covs=ARU_obs_covs,
        score_log_bf=jnp.asarray(score_log_bf),
        PC_obs=PC_obs,
        verified_f=verified_f,
        **fit_kwargs,
    )
    return CombFit(
        results=results,
        calibration=calibration,
        score_log_bf=score_log_bf,
        score_log_bf_draws=score_log_bf_draws,
        site_covs=site_covs,
        PC_obs_covs=PC_obs_covs,
        ARU_obs_covs=ARU_obs_covs,
        scores_obs=scores_obs,
        PC_obs=PC_obs,
        verified_f=verified_f,
    )


def comb_reviewable_mask(comb_fit: CombFit) -> jnp.ndarray:
    """Unreviewed recordings with a score and covariates: (site, period, replicate)."""

    return (
        jnp.isfinite(comb_fit.scores_obs[0])
        & ~_missing_covariates(comb_fit.site_covs, comb_fit.ARU_obs_covs)
        & ~jnp.isfinite(comb_fit.verified_f[0])
    )


def comb_prob_positive_draws(comb_fit: CombFit) -> jnp.ndarray:
    """Draws of P(f=1) for each unreviewed recording, given all current evidence.

    Point counts enter through the posterior of ``z``. The result has shape
    (n_calibration_draws * n_posterior_draws, n_sites, n_periods, ARU_replicates),
    with posterior draws varying fastest. Entries that are not reviewable (see
    :func:`comb_reviewable_mask`) are not meaningful.
    """

    samples = comb_fit.results.samples

    # Use the sampled probabilities, so random and spatial effects are included.
    # (draws, replicates, periods, sites, species) -> (draws, sites, periods, replicates)
    def _detection_draws(name):
        return jnp.asarray(samples[name])[..., 0].transpose((0, 3, 2, 1))

    PC_missing = _missing_covariates(comb_fit.site_covs, comb_fit.PC_obs_covs)
    ARU_missing = _missing_covariates(comb_fit.site_covs, comb_fit.ARU_obs_covs)
    PC_obs = (
        None
        if comb_fit.PC_obs is None
        else _mask_observations(comb_fit.PC_obs[0], PC_missing)
    )
    verified = _mask_observations(comb_fit.verified_f[0], ARU_missing)
    PC_occ, PC_unocc = _label_log_likelihoods(
        _detection_draws("PC_prob_detection"), PC_obs
    )
    ARU_prob_detection = _detection_draws("ARU_prob_detection")
    log_p, log_1mp = _log_probabilities(ARU_prob_detection)
    # psi is constant across periods: (draws, sites, species) -> (draws, sites, 1)
    log_psi, log_1mpsi = _log_probabilities(jnp.asarray(samples["psi"])[..., :1])

    draws = []
    for draw_log_bf in jnp.asarray(comb_fit.score_log_bf_draws)[:, 0]:
        log_bf = _mask_observations(draw_log_bf, ARU_missing)
        ARU_occ, ARU_unocc = _aru_log_likelihoods(ARU_prob_detection, log_bf, verified)
        prob_occupied = jax.nn.sigmoid(
            (log_psi + PC_occ.sum(axis=-1) + ARU_occ.sum(axis=-1))
            - (log_1mpsi + PC_unocc.sum(axis=-1) + ARU_unocc.sum(axis=-1))
        )
        prob_positive_given_occupied = jax.nn.sigmoid(
            log_p - log_1mp + jnp.nan_to_num(log_bf)
        )
        draws.append(prob_occupied[..., None] * prob_positive_given_occupied)
    return jnp.concatenate(draws, axis=0)


def select_comb_samples(
    comb_fit: CombFit,
    n_reviews: int,
    method: str = "target_eig",
    target_config=None,
    acquisition_config=None,
    random_key=None,
    seed_with_max_score: bool = True,
):
    """Choose the next recordings to review.

    Returns a boolean mask of shape (n_sites, n_periods, ARU_replicates) and the
    target EIG diagnostics (``None`` when EIG was not used).

    As in the ACORN experiments, ``target_eig`` picks the highest scores until one
    positive recording has been reviewed; disable with ``seed_with_max_score=False``.
    ``target_config`` overrides ``TARGET_EIG_TARGET_CONFIG``, where ``include_alpha``
    covers the detection coefficients of both surveys.
    """

    if method not in SELECTION_METHODS:
        raise ValueError(f"method must be one of {SELECTION_METHODS}, got {method!r}.")
    reviewable = comb_reviewable_mask(comb_fit)

    if method == "random":
        if random_key is None:
            raise ValueError("random_key is required for random selection.")
        return select_random_reviewable_samples(reviewable, n_reviews, random_key), None

    seeding = seed_with_max_score and count_reviewed_positives(comb_fit.verified_f) == 0
    if method == "max_score" or seeding:
        # The selector clips at zero, so shift scores to keep negative ones ranked.
        scores = comb_fit.scores_obs[0]
        scores = scores - jnp.nanmin(jnp.where(jnp.isfinite(scores), scores, jnp.nan))
        return select_top_acquisition_samples(scores, reviewable, n_reviews), None

    # The scorer expects a single "alpha" when it is not given obs_covs.
    samples = dict(comb_fit.results.samples)
    samples["alpha"] = jnp.concatenate(
        [samples["alpha_PC"], samples["alpha_ARU"]], axis=-1
    )
    scores, diagnostics = score_candidates_target_eig(
        samples,
        comb_prob_positive_draws(comb_fit),
        reviewable,
        site_covs=comb_fit.site_covs,
        target_config=target_config,
        acquisition_config=acquisition_config,
    )
    return select_top_acquisition_samples(scores, reviewable, n_reviews), diagnostics


def simulate_comb_calibrated(
    n_sites: int = 60,
    n_periods: int = 1,
    PC_replicates: int = 3,
    ARU_replicates: int = 12,
    beta=(0.0, 1.0),
    alpha_PC=(-0.5, 0.5),
    alpha_ARU=(-1.5, 0.5),
    mu0: float = -3.0,
    sigma0: float = 1.5,
    mu1: float = 1.0,
    sigma1: float = 1.5,
    random_seed: int = 0,
):
    """Simulate one species. Returns ``(data, true_params)`` for :func:`fit_comb`.

    ``true_params["f"]`` holds the labels a perfect reviewer would give.
    """

    rng = np.random.default_rng(random_seed)

    def _probability(coefs, covs):
        return 1.0 / (1.0 + np.exp(-(coefs[0] + covs @ np.asarray(coefs[1:]))))

    site_covs = rng.normal(size=(n_sites, len(beta) - 1))
    PC_obs_covs = rng.normal(
        size=(n_sites, n_periods, PC_replicates, len(alpha_PC) - 1)
    )
    ARU_obs_covs = rng.normal(
        size=(n_sites, n_periods, ARU_replicates, len(alpha_ARU) - 1)
    )
    psi = _probability(beta, site_covs)
    z = rng.binomial(1, psi[:, None], size=(n_sites, n_periods))
    PC_obs = rng.binomial(1, z[..., None] * _probability(alpha_PC, PC_obs_covs))
    f = rng.binomial(1, z[..., None] * _probability(alpha_ARU, ARU_obs_covs))
    scores = rng.normal(np.where(f, mu1, mu0), np.where(f, sigma1, sigma0))
    data = dict(
        site_covs=site_covs,
        PC_obs_covs=PC_obs_covs,
        ARU_obs_covs=ARU_obs_covs,
        scores_obs=scores[None],
        PC_obs=PC_obs[None].astype(float),
    )
    true_params = dict(
        psi=psi,
        z=z,
        f=f[None].astype(float),
        beta=np.asarray(beta),
        alpha_PC=np.asarray(alpha_PC),
        alpha_ARU=np.asarray(alpha_ARU),
        mu0=mu0,
        sigma0=sigma0,
        mu1=mu1,
        sigma1=sigma1,
    )
    return data, true_params
