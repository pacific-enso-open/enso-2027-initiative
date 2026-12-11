from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from enso_ro.assimilation import (
    FilterResult,
    ensemble_kalman_filter,
    filter_training,
    forecast_filtered_state,
    monthly_transitions,
)
from enso_ro.io import expanding_anomalies, load_observations
from enso_ro.models import fit_model, propagate_deterministic


ROOT = Path(__file__).resolve().parents[1]


def _training() -> tuple[np.ndarray, pd.DatetimeIndex]:
    frame = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    frame = frame[frame["time"] <= pd.Timestamp("2000-01-01")]
    temperature, _ = expanding_anomalies(frame["nino34_C"], frame["time"], pd.Timestamp("2000-01-01"))
    depth, _ = expanding_anomalies(frame["d20_m"], frame["time"], pd.Timestamp("2000-01-01"))
    return np.column_stack([temperature, depth]), pd.DatetimeIndex(frame["time"])


def _fit(states: np.ndarray, times: pd.DatetimeIndex, model: str):
    return fit_model(states, times, model=model, scheme="forward", estimator="ols")


def test_kalman_filter_modes_are_finite_and_covariance_is_stable() -> None:
    states, times = _training()
    fit = _fit(states, times, "M1")
    for mode in ["sst", "joint"]:
        filtered = filter_training(
            states,
            times,
            fit.params,
            "M1",
            fit.covariance,
            np.diag(np.diag(fit.covariance)),
            mode=mode,
            ensemble_size=20,
            seed=20261211,
        )
        assert np.isfinite(filtered.mean).all()
        assert np.linalg.eigvalsh(filtered.covariance).min() > 0
        assert filtered.ensemble is None


def test_exact_kf_and_large_ensemble_enkf_converge_for_linear_models() -> None:
    states, times = _training()
    states = states[:90]
    times = times[:90]
    for model in ["M1", "M3"]:
        fit = _fit(states, times, model)
        observation_covariance = np.diag(np.diag(fit.covariance)) * 0.2
        for inflation in [1.0, 1.5]:
            exact = filter_training(
                states,
                times,
                fit.params,
                model,
                fit.covariance,
                observation_covariance,
                mode="joint",
                ensemble_size=10,
                seed=101,
                covariance_inflation=inflation,
            )
            ensemble = ensemble_kalman_filter(
                states,
                times,
                fit.params,
                model,
                fit.covariance,
                observation_covariance,
                mode="joint",
                ensemble_size=6000,
                rng=np.random.default_rng(202),
                covariance_inflation=inflation,
            )
            np.testing.assert_allclose(ensemble.mean, exact.mean, atol=0.08, rtol=0.05)
            np.testing.assert_allclose(ensemble.covariance, exact.covariance, atol=0.15, rtol=0.15)


def test_joseph_update_preserves_positive_definite_covariance() -> None:
    states, times = _training()
    fit = _fit(states, times, "M3")
    filtered = filter_training(
        states,
        times,
        fit.params,
        "M3",
        fit.covariance,
        np.diag(np.diag(fit.covariance)) * 0.05,
        mode="sst",
        ensemble_size=10,
        seed=7,
    )
    np.linalg.cholesky(filtered.covariance)
    assert np.linalg.eigvalsh(filtered.covariance).min() > 0


def test_sst_mode_is_invariant_to_depth_state_perturbation() -> None:
    states, times = _training()
    perturbed = states.copy()
    perturbed[:, 1] += 1e6
    for model in ["M1", "M3"]:
        fit = _fit(states, times, model)
        kwargs = dict(
            mode="sst",
            ensemble_size=10,
            seed=19,
            covariance_inflation=1.0,
        )
        first = filter_training(
            states, times, fit.params, model, fit.covariance, np.diag(np.diag(fit.covariance)), **kwargs
        )
        second = filter_training(
            perturbed, times, fit.params, model, fit.covariance, np.diag(np.diag(fit.covariance)), **kwargs
        )
        np.testing.assert_array_equal(first.mean, second.mean)
        np.testing.assert_array_equal(first.covariance, second.covariance)
        np.testing.assert_array_equal(first.innovations, second.innovations)


def test_m2_enkf_sst_prior_remains_finite_on_early_real_window() -> None:
    states, times = _training()
    states = states[:180]
    times = times[:180]
    fit = _fit(states, times, "M2")
    filtered = filter_training(
        states,
        times,
        fit.params,
        "M2",
        fit.covariance,
        np.diag(np.diag(fit.covariance)) * 0.1,
        mode="sst",
        ensemble_size=200,
        seed=23,
    )
    assert filtered.ensemble is not None
    assert np.isfinite(filtered.ensemble).all()
    assert np.isfinite(filtered.mean).all()


def test_m3_monthly_transitions_are_periodic() -> None:
    states, times = _training()
    fit = _fit(states, times, "M3")
    first = monthly_transitions(fit.params, "M3", pd.DatetimeIndex(["2000-01-01"]))[0]
    repeated = monthly_transitions(fit.params, "M3", pd.DatetimeIndex(["2001-01-01"]))[0]
    np.testing.assert_allclose(first, repeated, atol=1e-12)
    expected = np.column_stack(
        [
            propagate_deterministic(np.eye(2)[:, index], fit.params, "M3", pd.Timestamp("2000-01-01"), 1)
            for index in range(2)
        ]
    )
    np.testing.assert_allclose(first, expected, atol=1e-12)


def test_open_loop_forecast_ignores_analysis_covariance_inflation() -> None:
    params = {"R": -0.05, "F1": 0.02, "F2": 1.2, "epsilon": 0.03}
    process_covariance = np.diag([0.02, 0.2])
    base = FilterResult(
        mean=np.array([0.4, 5.0]),
        covariance=np.diag([0.3, 2.0]),
        ensemble=None,
        innovations=np.empty((0, 1)),
        observation_covariance=np.diag([0.1]),
        covariance_inflation=1.0,
    )
    inflated = replace(base, covariance_inflation=1.5)
    leads = [1, 2, 3, 6, 12]
    first = forecast_filtered_state(
        base,
        params,
        "M1",
        pd.Timestamp("2000-01-01"),
        leads,
        process_covariance,
        ensemble_size=200,
        seed=41,
    )
    second = forecast_filtered_state(
        inflated,
        params,
        "M1",
        pd.Timestamp("2000-01-01"),
        leads,
        process_covariance,
        ensemble_size=200,
        seed=41,
    )
    for lead in leads:
        np.testing.assert_array_equal(first[lead][0], second[lead][0])
        np.testing.assert_array_equal(first[lead][1], second[lead][1])

    ensemble_base = replace(
        base,
        ensemble=np.array([[0.4, 5.0], [0.5, 4.8], [0.3, 5.2]]),
    )
    ensemble_inflated = replace(ensemble_base, covariance_inflation=1.5)
    first_ensemble = forecast_filtered_state(
        ensemble_base,
        params,
        "M1",
        pd.Timestamp("2000-01-01"),
        leads,
        process_covariance,
        ensemble_size=3,
        seed=42,
    )
    second_ensemble = forecast_filtered_state(
        ensemble_inflated,
        params,
        "M1",
        pd.Timestamp("2000-01-01"),
        leads,
        process_covariance,
        ensemble_size=3,
        seed=42,
    )
    for lead in leads:
        np.testing.assert_array_equal(first_ensemble[lead][0], second_ensemble[lead][0])
        np.testing.assert_array_equal(first_ensemble[lead][1], second_ensemble[lead][1])
