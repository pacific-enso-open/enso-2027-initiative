from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm, logm
from scipy.stats import multivariate_normal

from enso_ro.io import expanding_anomalies, load_observations
from enso_ro.models import (
    _design_matrices,
    _eigen_diagnostics,
    _gaussian_loglik,
    finite_difference,
    fit_model,
    propagate_deterministic,
    propagate_ensemble,
    propagate_ensemble_step,
    transition_matrix,
)


ROOT = Path(__file__).resolve().parents[1]


def _real_states() -> tuple[np.ndarray, pd.DatetimeIndex]:
    frame = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    temperature, _ = expanding_anomalies(frame["nino34_C"], frame["time"], frame["time"].max())
    depth, _ = expanding_anomalies(frame["d20_m"], frame["time"], frame["time"].max())
    return np.column_stack([temperature, depth]), pd.DatetimeIndex(frame["time"])


def test_forward_finite_difference_matches_real_monthly_values() -> None:
    states, times = _real_states()
    tendency, tendency_times, predictors = finite_difference(states, times, "forward")
    np.testing.assert_allclose(tendency[:20], states[1:21] - states[:20])
    assert tendency_times[0] == times[0]
    np.testing.assert_allclose(predictors[:20], states[:20])


def test_centered_finite_difference_matches_real_monthly_values() -> None:
    states, times = _real_states()
    tendency, tendency_times, predictors = finite_difference(states, times, "centered")
    np.testing.assert_allclose(tendency[:20], 0.5 * (states[2:22] - states[:20]))
    assert tendency_times[0] == times[1]
    np.testing.assert_allclose(predictors[:20], states[1:21])


def test_fitted_covariances_are_positive_definite() -> None:
    records = json.loads((ROOT / "results" / "phase2_fits.json").read_text(encoding="utf-8"))
    for record in records["fits"]:
        covariance = np.asarray(record["covariance"])
        likelihood_covariance = np.asarray(record["likelihood_covariance"])
        np.linalg.cholesky(covariance)
        np.linalg.cholesky(likelihood_covariance)
        assert np.linalg.eigvalsh(covariance).min() > 0
        np.testing.assert_allclose(
            covariance,
            likelihood_covariance * record["n_observations"]
            / record["covariance_dof"],
            rtol=1e-10,
            atol=1e-10,
        )


def test_continuous_ode_parameter_recovery_through_euler_transition() -> None:
    generator = np.array([[-0.04, 0.02], [-1.2, -0.03]])
    transition = expm(generator)
    rng = np.random.default_rng(4815)
    states = np.empty((600, 2))
    states[0] = [1.0, 5.0]
    process_covariance = np.diag([1e-5, 1e-3])
    for index in range(1, len(states)):
        states[index] = transition @ states[index - 1] + rng.multivariate_normal(
            np.zeros(2), process_covariance
        )
    times = pd.date_range("1980-01-01", periods=len(states), freq="MS")
    fit = fit_model(states, times, model="M1", scheme="forward", estimator="ols")
    recovered = np.real_if_close(logm(transition_matrix(fit.params, "M1")))
    np.testing.assert_allclose(recovered, generator, atol=2e-3, rtol=2e-2)


def test_m1_ols_and_unconstrained_mle_are_equivalent() -> None:
    states, times = _real_states()
    ols = fit_model(states, times, model="M1", scheme="forward", estimator="ols")
    mle = fit_model(states, times, model="M1", scheme="forward", estimator="mle")
    np.testing.assert_allclose(
        [ols.params[name] for name in ols.parameter_names],
        [mle.params[name] for name in mle.parameter_names],
        rtol=1e-8,
        atol=1e-10,
    )
    np.testing.assert_allclose(ols.log_likelihood, mle.log_likelihood, rtol=1e-10)


def test_m2_transition_uses_r_not_r0() -> None:
    params = {"R": -0.05, "F1": 0.02, "F2": 1.2, "epsilon": 0.03, "b": 0.01, "c": 0.02}
    matrix = transition_matrix(params, "M2")
    expected = np.eye(2) + np.array(
        [[params["R"], params["F1"]], [-params["F2"], -params["epsilon"]]]
    )
    np.testing.assert_allclose(matrix, expected, atol=1e-12)


def test_m3_forward_design_uses_interval_midpoint_phase() -> None:
    times = pd.DatetimeIndex(["2000-01-01"])
    states = np.array([[1.0, 0.0]])
    forward, _ = _design_matrices(states, times, "M3", "forward")
    centered, _ = _design_matrices(states, times, "M3", "centered")
    midpoint = 2.0 * np.pi * 0.5 / 12.0
    np.testing.assert_allclose(forward[0, 1], np.cos(midpoint))
    np.testing.assert_allclose(forward[0, 2], np.sin(midpoint))
    np.testing.assert_allclose(centered[0, 1], 1.0)
    np.testing.assert_allclose(centered[0, 2], 0.0)


def test_propagate_ensemble_accumulates_noise_every_month() -> None:
    params = {"R": -0.08, "F1": 0.02, "F2": 1.1, "epsilon": 0.04}
    transition = transition_matrix(params, "M1")
    covariance = np.diag([0.02, 0.2])
    lead = 6
    expected = np.zeros((2, 2))
    for month in range(lead):
        step = np.linalg.matrix_power(transition, month)
        expected += step @ covariance @ step.T
    ensemble = np.zeros((12000, 2))
    result = propagate_ensemble(
        ensemble,
        params,
        "M1",
        pd.Timestamp("2000-01-01"),
        lead,
        covariance,
        np.random.default_rng(20261211),
    )
    np.testing.assert_allclose(np.cov(result, rowvar=False, ddof=1), expected, rtol=0.08, atol=1e-5)


def test_gaussian_loglik_includes_normalization_constant() -> None:
    residuals = np.array([[0.2, -0.1], [-0.3, 0.4], [0.1, 0.2]])
    covariance = np.array([[0.5, 0.1], [0.1, 0.3]])
    expected = multivariate_normal.logpdf(residuals, mean=np.zeros(2), cov=covariance).sum()
    np.testing.assert_allclose(_gaussian_loglik(residuals, covariance), expected, rtol=1e-12)


def test_m1_transition_is_finite_on_real_fit() -> None:
    states, times = _real_states()
    fit = fit_model(states, times, model="M1", scheme="forward", estimator="ols")
    assert np.isfinite(fit.covariance).all()
    assert fit.eigen_diagnostics["natural_period_months"] > 0
    expected = np.linalg.eigvals(np.real_if_close(logm(transition_matrix(fit.params)))).real.max()
    np.testing.assert_allclose(fit.eigen_diagnostics["eigenvalue_real_max"], expected, rtol=1e-10, atol=1e-12)


def test_m3_floquet_diagnostics_use_continuous_exponents() -> None:
    states, times = _real_states()
    fit = fit_model(states, times, model="M3", scheme="forward", estimator="ols")
    diagnostics = fit.eigen_diagnostics
    assert diagnostics["floquet_max_multiplier"] > 0
    assert np.isfinite(diagnostics["growth_rate_per_month"])
    np.testing.assert_allclose(
        diagnostics["eigenvalue_real_max"],
        np.log(diagnostics["floquet_max_multiplier"]) / 12.0,
        rtol=1e-10,
        atol=1e-12,
    )
    assert "floquet_multiplier_real_max" in diagnostics


def test_m3_negative_real_dominant_multiplier_marks_subharmonic_flip() -> None:
    params = {
        "R0": 0.042654310306871945,
        "Rc": 0.3671944975743975,
        "Rs": 0.06979998634467655,
        "F1": 0.047078259070449574,
        "F2": 1.7237803311822981,
        "epsilon": 0.0052601575161640695,
    }
    diagnostics = _eigen_diagnostics(params, "M3")
    assert diagnostics["subharmonic_flip"] is True
    assert diagnostics["natural_period_months"] is None
    assert diagnostics["floquet_multiplier_real_max"] < 0


def test_vectorized_ensemble_step_matches_deterministic_real_states() -> None:
    states, times = _real_states()
    fit = fit_model(states, times, model="M3", scheme="forward", estimator="ols")
    members = states[100:110]
    vectorized = propagate_ensemble_step(members, fit.params, "M3", times[100])
    deterministic = np.vstack(
        [propagate_deterministic(member, fit.params, "M3", times[100], 1) for member in members]
    )
    np.testing.assert_allclose(vectorized, deterministic)
