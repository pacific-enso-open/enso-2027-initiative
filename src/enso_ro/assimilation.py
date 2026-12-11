"""Real-observation Kalman and ensemble Kalman filtering for RO states.

Observation units: T_E in degree_C, h_W in m. Process and observation
covariances are expressed in the corresponding squared state units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from scipy.linalg import solve_discrete_lyapunov

from .models import propagate_ensemble_step, transition_matrix


ObservationMode = Literal["sst", "joint"]


@dataclass(frozen=True)
class FilterResult:
    mean: np.ndarray
    covariance: np.ndarray
    ensemble: np.ndarray | None
    innovations: np.ndarray
    observation_covariance: np.ndarray
    covariance_inflation: float = 1.0


def _observation_matrices(mode: ObservationMode, dimension: int = 2) -> tuple[np.ndarray, np.ndarray]:
    if mode == "sst":
        return np.array([[1.0, 0.0]]), np.array([0])
    if mode == "joint":
        return np.eye(dimension), np.array([0, 1])
    raise ValueError(f"Unknown observation mode: {mode}")


def _initial_state(
    states: np.ndarray,
    mode: ObservationMode,
    observation_covariance: np.ndarray,
    *,
    model: str = "M1",
    params: dict[str, float] | None = None,
    process_covariance: np.ndarray | None = None,
    initial_state_covariance: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize without using any sample variance of the observed depth series."""
    if initial_state_covariance is not None:
        covariance = np.asarray(initial_state_covariance, dtype=float).copy()
    elif mode == "joint":
        covariance = observation_covariance.copy()
    else:
        if model == "M1":
            if params is None or process_covariance is None:
                raise ValueError("M1 stationary initialization requires params and Q")
            transition = transition_matrix(params, "M1")
            # Discrete Lyapunov solution is independent of the realized states.
            covariance = solve_discrete_lyapunov(transition, process_covariance)
        else:
            # Fixed anomaly prior: T std=1 degree_C, h std=10 m, with no
            # assumed cross-correlation. No states[:, 1] variance is read.
            covariance = np.diag([1.0, 100.0])
    covariance = 0.5 * (covariance + covariance.T)
    mean = states[0].copy() if mode == "joint" else np.array([states[0, 0], 0.0])
    return mean, covariance


def _euler_monthly_transitions(params: dict[str, float], model: str) -> np.ndarray:
    """Return the 12 identified Euler transitions for the linear seasonal model."""
    if model != "M3":
        raise ValueError("Seasonal transition table is only available for M3")
    return np.stack(
        [transition_matrix(params, model, month) for month in range(1, 13)], axis=0
    )


def monthly_transitions(
    params: dict[str, float],
    model: str,
    times: pd.DatetimeIndex,
) -> np.ndarray:
    """Select one-month Euler transitions by predictor calendar month."""
    if model == "M1":
        return np.repeat(transition_matrix(params, "M1")[None, :, :], len(times), axis=0)
    if model == "M3":
        table = _euler_monthly_transitions(params, "M3")
        return table[np.asarray(times.month) - 1]
    raise ValueError(f"Exact KF transitions are unavailable for {model}")


def _solve_spd(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a positive-definite system with Cholesky, without a pseudo-inverse."""
    try:
        factor = np.linalg.cholesky(matrix)
        return np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    except np.linalg.LinAlgError as error:
        raise ValueError("Filter innovation covariance is not positive definite") from error


def kalman_filter(
    states: np.ndarray,
    params: dict[str, float],
    process_covariance: np.ndarray,
    observation_covariance: np.ndarray,
    *,
    mode: ObservationMode,
    times: pd.DatetimeIndex | None = None,
    model: str = "M1",
    covariance_inflation: float = 1.0,
    initial_state_covariance: np.ndarray | None = None,
) -> FilterResult:
    """Run an exact KF for the identified discrete Euler models.

    M1/M3 are linear conditional on their fitted parameters, so the Gaussian
    moments propagated here are exact up to floating-point arithmetic. Covariance
    inflation scales the propagated prior covariance before process noise Q is added.
    """
    if covariance_inflation < 1.0:
        raise ValueError("covariance_inflation must be at least 1")
    states = np.asarray(states, dtype=float)
    if times is None:
        times = pd.date_range("2000-01-01", periods=len(states), freq="MS")
    times = pd.DatetimeIndex(times)
    if len(times) != len(states):
        raise ValueError("states and times lengths differ")
    transitions = monthly_transitions(params, model, times)
    observation, observed_indices = _observation_matrices(mode)
    observation_covariance = observation_covariance[
        np.ix_(observed_indices, observed_indices)
    ]
    mean, covariance = _initial_state(
        states,
        mode,
        observation_covariance,
        model=model,
        params=params,
        process_covariance=process_covariance,
        initial_state_covariance=initial_state_covariance,
    )
    innovations = []
    identity = np.eye(2)
    for index in range(1, len(states)):
        transition = transitions[index - 1]
        mean = transition @ mean
        covariance = covariance_inflation * (transition @ covariance @ transition.T) + process_covariance
        observation_value = states[index, observed_indices]
        innovation_covariance = observation @ covariance @ observation.T + observation_covariance
        innovation = observation_value - observation @ mean
        gain = _solve_spd(innovation_covariance, observation @ covariance).T
        mean = mean + gain @ innovation
        # Joseph form preserves symmetry and positive semidefiniteness.
        residual = identity - gain @ observation
        covariance = residual @ covariance @ residual.T + gain @ observation_covariance @ gain.T
        covariance = 0.5 * (covariance + covariance.T)
        innovations.append(innovation)
    return FilterResult(
        mean=mean,
        covariance=covariance,
        ensemble=None,
        innovations=np.asarray(innovations),
        observation_covariance=observation_covariance,
        covariance_inflation=float(covariance_inflation),
    )


def ensemble_kalman_filter(
    states: np.ndarray,
    times: pd.DatetimeIndex,
    params: dict[str, float],
    model: str,
    process_covariance: np.ndarray,
    observation_covariance: np.ndarray,
    *,
    mode: ObservationMode,
    ensemble_size: int,
    rng: np.random.Generator,
    covariance_inflation: float = 1.0,
    initial_state_covariance: np.ndarray | None = None,
) -> FilterResult:
    """Run a stochastic EnKF using only real observations supplied to the filter."""
    if covariance_inflation < 1.0:
        raise ValueError("covariance_inflation must be at least 1")
    if ensemble_size < 2:
        raise ValueError("EnKF ensemble_size must be at least 2")
    observation, observed_indices = _observation_matrices(mode)
    observation_covariance = observation_covariance[
        np.ix_(observed_indices, observed_indices)
    ]
    mean, covariance = _initial_state(
        states,
        mode,
        observation_covariance,
        model=model,
        params=params,
        process_covariance=process_covariance,
        initial_state_covariance=initial_state_covariance,
    )
    ensemble = rng.multivariate_normal(mean, covariance, size=ensemble_size)
    innovations = []
    for index in range(1, len(states)):
        ensemble = propagate_ensemble_step(
            ensemble, params, model, times[index - 1]
        )
        ensemble_mean = ensemble.mean(axis=0)
        ensemble = ensemble_mean + np.sqrt(covariance_inflation) * (ensemble - ensemble_mean)
        ensemble += rng.multivariate_normal(
            np.zeros(2), process_covariance, size=ensemble_size
        )
        predicted_observations = ensemble[:, observed_indices]
        observation_value = states[index, observed_indices]
        observation_noise = rng.multivariate_normal(
            np.zeros(len(observed_indices)), observation_covariance, size=ensemble_size
        )
        # Stochastic EnKF observation perturbations must have zero ensemble mean.
        observation_noise -= observation_noise.mean(axis=0)
        perturbed = predicted_observations + observation_noise
        mean_ensemble = ensemble.mean(axis=0)
        anomaly_ensemble = ensemble - mean_ensemble
        anomaly_predicted = predicted_observations - predicted_observations.mean(axis=0)
        covariance_observed = anomaly_predicted.T @ anomaly_predicted / (ensemble_size - 1)
        cross_covariance = anomaly_ensemble.T @ anomaly_predicted / (ensemble_size - 1)
        gain = _solve_spd(
            covariance_observed + observation_covariance, cross_covariance.T
        ).T
        ensemble = ensemble + (observation_value - perturbed) @ gain.T
        innovations.append(observation_value - predicted_observations.mean(axis=0))
    mean = ensemble.mean(axis=0)
    covariance = np.atleast_2d(np.cov(ensemble, rowvar=False, ddof=1))
    return FilterResult(
        mean=mean,
        covariance=covariance,
        ensemble=ensemble,
        innovations=np.asarray(innovations),
        observation_covariance=observation_covariance,
        covariance_inflation=float(covariance_inflation),
    )


def filter_training(
    states: np.ndarray,
    times: pd.DatetimeIndex,
    params: dict[str, float],
    model: str,
    process_covariance: np.ndarray,
    observation_covariance: np.ndarray,
    *,
    mode: ObservationMode,
    ensemble_size: int,
    seed: int | np.random.SeedSequence,
    covariance_inflation: float = 1.0,
) -> FilterResult:
    """Use exact KF for M1/M3 and EnKF for nonlinear M2.

    Calling ensemble_kalman_filter directly remains available for M3 EnKF
    comparison experiments.
    """
    if model in {"M1", "M3"}:
        return kalman_filter(
            states,
            params,
            process_covariance,
            observation_covariance,
            mode=mode,
            times=times,
            model=model,
            covariance_inflation=covariance_inflation,
        )
    return ensemble_kalman_filter(
        states,
        times,
        params,
        model,
        process_covariance,
        observation_covariance,
        mode=mode,
        ensemble_size=ensemble_size,
        rng=np.random.default_rng(seed),
        covariance_inflation=covariance_inflation,
    )


def forecast_filtered_state(
    filtered: FilterResult,
    params: dict[str, float],
    model: str,
    start_time: pd.Timestamp,
    leads: list[int],
    process_covariance: np.ndarray,
    *,
    ensemble_size: int,
    seed: int | np.random.SeedSequence,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return open-loop forecast means and ensembles without future observations."""
    rng = np.random.default_rng(seed)
    output: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if filtered.ensemble is None:
        if model not in {"M1", "M3"}:
            raise ValueError("Ensemble-free forecasts require exact KF model M1 or M3")
        mean = filtered.mean.copy()
        covariance = filtered.covariance.copy()
        time = pd.Timestamp(start_time)
        transitions = monthly_transitions(
            params, model, pd.date_range(time, periods=max(leads), freq="MS")
        )
        for lead in range(1, max(leads) + 1):
            transition = transitions[lead - 1]
            mean = transition @ mean
            covariance = transition @ covariance @ transition.T + process_covariance
            covariance = 0.5 * (covariance + covariance.T)
            if lead in leads:
                ensemble = rng.multivariate_normal(mean, covariance, size=ensemble_size)
                output[lead] = (mean.copy(), ensemble)
            time += pd.DateOffset(months=1)
        return output

    ensemble = filtered.ensemble.copy()
    time = pd.Timestamp(start_time)
    for lead in range(1, max(leads) + 1):
        ensemble = propagate_ensemble_step(ensemble, params, model, time)
        ensemble += rng.multivariate_normal(
            np.zeros(2), process_covariance, size=len(ensemble)
        )
        if lead in leads:
            output[lead] = (ensemble.mean(axis=0), ensemble.copy())
        time += pd.DateOffset(months=1)
    return output
