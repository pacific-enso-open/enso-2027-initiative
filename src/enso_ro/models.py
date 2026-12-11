"""Recharge-Oscillator model estimation and monthly propagation.

State units
-----------
T_E: degree_C anomaly.
h_W: metre anomaly of the GODAS 20 degC isotherm depth.
Tendencies: degree_C/month and m/month.
Coefficients carry the corresponding inverse units; no hidden rescaling is used.
R, R0, Rc, Rs and epsilon: month^-1.
F1: degree_C month^-1 m^-1; F2: m month^-1 degree_C^-1.
b: degree_C^-2 month^-1; c: degree_C^-1 month^-1.

All forward fits identify discrete monthly Euler maps, not continuous-time
generators. The one-month transition is M = I + A_Euler; continuous-equivalent
diagnostics use A_c = logm(M). A_Euler is never exponentiated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, logm


@dataclass(frozen=True)
class FitResult:
    model: str
    scheme: str
    estimator: str
    params: dict[str, float]
    parameter_names: tuple[str, ...]
    covariance: np.ndarray
    residuals: np.ndarray
    sample_times: pd.DatetimeIndex
    n_parameters: int
    n_observations: int
    log_likelihood: float | None
    aic: float | None
    bic: float | None
    converged: bool
    message: str
    eigen_diagnostics: dict[str, float | None]
    # Filter process noise Q is the unbiased E'E/(N-k) covariance above.
    # Likelihood/AIC/BIC instead use the profiled Gaussian E'E/N covariance.
    likelihood_covariance: np.ndarray | None = None


def _month_number(times: pd.DatetimeIndex) -> np.ndarray:
    return times.year.to_numpy() * 12 + times.month.to_numpy()


def finite_difference(
    states: np.ndarray,
    times: pd.DatetimeIndex,
    scheme: str,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Compute monthly tendencies and return predictor states at valid times.

    Centered differences are (states[2:] - states[:-2]) / delta_months.
    For a stationary stochastic linear system, OLS on these overlapping
    differences has asymptotically inconsistent diagonal damping estimates
    and MA(1) residuals. Centered fits are historical sensitivity checks
    only: they are not used for main estimation or white-noise tests.
    """
    states = np.asarray(states, dtype=float)
    times = pd.DatetimeIndex(times)
    if states.shape != (len(times), 2):
        raise ValueError("states must have shape (n_months, 2)")
    month_number = _month_number(times)
    if np.any(np.diff(month_number) != 1):
        raise ValueError("Finite differences require consecutive monthly timestamps")
    if scheme == "forward":
        delta_months = np.diff(month_number).astype(float)
        tendency = (states[1:] - states[:-1]) / delta_months[:, None]
        return tendency, times[:-1], states[:-1]
    if scheme == "centered":
        if len(times) < 3:
            raise ValueError("Centered differences require at least three months")
        delta_months = (month_number[2:] - month_number[:-2]).astype(float)
        tendency = (states[2:] - states[:-2]) / delta_months[:, None]
        return tendency, times[1:-1], states[1:-1]
    raise ValueError(f"Unknown finite-difference scheme: {scheme}")


def _parameter_names(model: str) -> tuple[str, ...]:
    if model == "M1":
        return ("R", "F1", "F2", "epsilon")
    if model == "M2":
        return ("R", "F1", "b", "c", "F2", "epsilon")
    if model == "M3":
        return ("R0", "Rc", "Rs", "F1", "F2", "epsilon")
    raise ValueError(f"Unknown model: {model}")


def _design_matrices(
    states: np.ndarray,
    times: pd.DatetimeIndex,
    model: str,
    scheme: str = "forward",
) -> tuple[np.ndarray, np.ndarray]:
    """Return the common temperature/depth regression design matrices.

    Forward differences evaluate seasonal forcing at the interval midpoint
    (month - 0.5); centered differences retain the time-point phase.
    """
    temperature = states[:, 0]
    depth = states[:, 1]
    if model in {"M1", "M2"}:
        x_temperature = np.column_stack([temperature, depth])
    elif model == "M3":
        if scheme not in {"forward", "centered"}:
            raise ValueError(f"Unknown finite-difference scheme: {scheme}")
        midpoint_offset = 0.5 if scheme == "forward" else 0.0
        phase = 2.0 * np.pi * (times.month.to_numpy() - 1 + midpoint_offset) / 12.0
        x_temperature = np.column_stack(
            [temperature, temperature * np.cos(phase), temperature * np.sin(phase), depth]
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    x_depth = np.column_stack([temperature, depth])
    return x_temperature, x_depth


def predict_tendencies(
    params: dict[str, float],
    states: np.ndarray,
    times: pd.DatetimeIndex,
    model: str,
    scheme: str = "forward",
) -> np.ndarray:
    """Predict [dT/dt, dh/dt] in degree_C/month and m/month."""
    states = np.asarray(states, dtype=float)
    times = pd.DatetimeIndex(times)
    x_temperature, x_depth = _design_matrices(states, times, model, scheme)
    if model == "M1":
        beta_temperature = np.array([params["R"], params["F1"]])
    elif model == "M2":
        x_temperature = np.column_stack(
            [x_temperature, states[:, 0] ** 3, states[:, 0] ** 2]
        )
        beta_temperature = np.array(
            [params["R"], params["F1"], -params["b"], params["c"]]
        )
    elif model == "M3":
        beta_temperature = np.array(
            [params["R0"], params["Rc"], params["Rs"], params["F1"]]
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    beta_depth = np.array([-params["F2"], -params["epsilon"]])
    return np.column_stack([x_temperature @ beta_temperature, x_depth @ beta_depth])


def _params_from_coefficients(
    beta_temperature: np.ndarray,
    beta_depth: np.ndarray,
    model: str,
) -> dict[str, float]:
    """Convert temperature/depth equation coefficients to named parameters."""
    names = _parameter_names(model)
    if model == "M1":
        values = [*beta_temperature, -beta_depth[0], -beta_depth[1]]
    elif model == "M2":
        values = [
            beta_temperature[0],
            beta_temperature[1],
            -beta_temperature[2],
            beta_temperature[3],
            -beta_depth[0],
            -beta_depth[1],
        ]
    else:
        values = [*beta_temperature, -beta_depth[0], -beta_depth[1]]
    return {name: float(value) for name, value in zip(names, values)}


def _ols_from_arrays(
    tendency: np.ndarray,
    states: np.ndarray,
    times: pd.DatetimeIndex,
    model: str,
    scheme: str = "forward",
) -> dict[str, float]:
    x_temperature, x_depth = _design_matrices(states, times, model, scheme)
    if model == "M2":
        x_temperature = np.column_stack(
            [x_temperature, states[:, 0] ** 3, states[:, 0] ** 2]
        )
    beta_temperature = np.linalg.lstsq(x_temperature, tendency[:, 0], rcond=None)[0]
    beta_depth = np.linalg.lstsq(x_depth, tendency[:, 1], rcond=None)[0]
    return _params_from_coefficients(beta_temperature, beta_depth, model)


def _residual_covariance(residuals: np.ndarray, denominator: int | None = None) -> np.ndarray:
    if denominator is None:
        denominator = len(residuals)
    if denominator <= 0:
        raise ValueError("Residual covariance requires a positive denominator")
    return residuals.T @ residuals / denominator


def _gaussian_loglik(residuals: np.ndarray, covariance: np.ndarray) -> float:
    factor = cho_factor(covariance, lower=True, check_finite=False)
    solved = cho_solve(factor, residuals.T, check_finite=False).T
    logdet = 2.0 * np.log(np.diag(factor[0])).sum()
    quadratic = np.sum(residuals * solved)
    n_observations, dimension = residuals.shape
    return float(
        -0.5 * (n_observations * dimension * np.log(2.0 * np.pi)
                + n_observations * logdet + quadratic)
    )


def _seasonal_phase(month: int, scheme: str = "forward") -> float:
    if scheme not in {"forward", "centered"}:
        raise ValueError(f"Unknown finite-difference scheme: {scheme}")
    offset = 0.5 if scheme == "forward" else 0.0
    return 2.0 * np.pi * (int(month) - 1 + offset) / 12.0


def _local_euler_jacobian(
    params: dict[str, float],
    model: str,
    month: int | None = None,
    scheme: str = "forward",
) -> np.ndarray:
    """Euler Jacobian at the origin; nonlinear M2 terms vanish there."""
    if model in {"M1", "M2"}:
        growth = params["R"]
    elif model == "M3":
        if month is None:
            raise ValueError("M3 Euler Jacobian requires a calendar month")
        growth = (
            params["R0"]
            + params["Rc"] * np.cos(_seasonal_phase(month, scheme))
            + params["Rs"] * np.sin(_seasonal_phase(month, scheme))
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    return np.array([[growth, params["F1"]], [-params["F2"], -params["epsilon"]]])


def _eigen_diagnostics(
    params: dict[str, float],
    model: str,
    scheme: str = "forward",
) -> dict[str, float | None]:
    if model == "M3":
        monodromy = np.eye(2)
        for month in range(1, 13):
            monodromy = transition_matrix(params, model, month, scheme) @ monodromy
        multipliers = np.linalg.eigvals(monodromy)
        dominant = multipliers[np.argmax(np.abs(multipliers))]
        # Floquet diagnostics use continuous-equivalent exponents, not discrete real parts.
        exponents = np.log(np.abs(multipliers)) / 12.0
        damping = float(np.max(exponents.real))
        oscillation = float(abs(np.angle(dominant)) / 12.0)
        subharmonic_flip = bool(
            dominant.real < 0.0
            and abs(dominant.imag) <= 1e-10 * max(abs(dominant), 1.0)
        )
        period = (
            float(2.0 * np.pi / oscillation)
            if oscillation > 1e-12 and not subharmonic_flip
            else None
        )
        return {
            "growth_rate_per_month": damping,
            "angular_frequency_rad_per_month": oscillation,
            "natural_period_months": period,
            "subharmonic_flip": subharmonic_flip,
            "eigenvalue_real_max": float(exponents.real.max()),
            "eigenvalue_real_min": float(exponents.real.min()),
            "floquet_multiplier_real_max": float(multipliers.real.max()),
            "floquet_multiplier_real_min": float(multipliers.real.min()),
            "floquet_max_multiplier": float(np.abs(multipliers).max()),
            "floquet_min_multiplier": float(np.abs(multipliers).min()),
        }
    if model in {"M1", "M2"}:
        continuous = np.real_if_close(logm(transition_matrix(params, model)))
    else:
        raise ValueError(f"Unknown model: {model}")
    eigenvalues = np.linalg.eigvals(continuous)
    damping = float(np.max(eigenvalues.real))
    oscillation = float(np.max(np.abs(eigenvalues.imag)))
    period = float(2.0 * np.pi / oscillation) if oscillation > 1e-12 else None
    return {
        "growth_rate_per_month": damping,
        "angular_frequency_rad_per_month": oscillation,
        "natural_period_months": period,
        "eigenvalue_real_max": float(eigenvalues.real.max()),
        "eigenvalue_real_min": float(eigenvalues.real.min()),
    }


def _fit_mle(
    tendency: np.ndarray,
    states: np.ndarray,
    times: pd.DatetimeIndex,
    model: str,
    scheme: str,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, float, bool, str]:
    """Unconstrained iterative SUR with a profiled full Gaussian covariance.

    The SUR normal equations are solved without coefficient bounds and the
    covariance is profiled as E'E/N rather than optimized in p+3 dimensions.
    When both equations share a design matrix (M1), SUR reduces to OLS at
    every iteration, so M1 MLE is exactly OLS. There are no hard lower bounds.
    """
    x_temperature, x_depth = _design_matrices(states, times, model, scheme)
    if model == "M2":
        x_temperature = np.column_stack(
            [x_temperature, states[:, 0] ** 3, states[:, 0] ** 2]
        )
    n_temperature = x_temperature.shape[1]
    n_depth = x_depth.shape[1]
    xtx = x_temperature.T @ x_temperature
    xhx = x_depth.T @ x_depth
    xtxh = x_temperature.T @ x_depth
    xt_y = x_temperature.T @ tendency
    xh_y = x_depth.T @ tendency
    coefficients = np.zeros((n_temperature, 2))
    coefficients[:, 0] = np.linalg.lstsq(x_temperature, tendency[:, 0], rcond=None)[0]
    coefficients[:n_depth, 1] = np.linalg.lstsq(x_depth, tendency[:, 1], rcond=None)[0]
    params = _params_from_coefficients(coefficients[:, 0], coefficients[:n_depth, 1], model)
    residuals = tendency - predict_tendencies(params, states, times, model, scheme)
    covariance = _residual_covariance(residuals)

    converged = False
    message = "Iterative SUR did not converge"
    for iteration in range(1, 101):
        precision = cho_solve(
            cho_factor(covariance, lower=True, check_finite=False),
            np.eye(2),
            check_finite=False,
        )
        # Solve the full SUR normal equations for equation-specific designs.
        # With identical X this algebraically reduces to OLS for any precision.
        normal = np.block(
            [
                [precision[0, 0] * xtx, precision[0, 1] * xtxh],
                [precision[1, 0] * xtxh.T, precision[1, 1] * xhx],
            ]
        )
        right_hand_side = np.concatenate(
            [
                precision[0, 0] * xt_y[:, 0] + precision[0, 1] * xt_y[:, 1],
                precision[1, 0] * xh_y[:, 0] + precision[1, 1] * xh_y[:, 1],
            ]
        )
        updated = np.linalg.solve(normal, right_hand_side)
        updated_coefficients = np.zeros_like(coefficients)
        updated_coefficients[:, 0] = updated[:n_temperature]
        updated_coefficients[:n_depth, 1] = updated[n_temperature:]
        updated_params = _params_from_coefficients(
            updated_coefficients[:, 0], updated_coefficients[:n_depth, 1], model
        )
        updated_residuals = tendency - predict_tendencies(
            updated_params, states, times, model, scheme
        )
        updated_covariance = _residual_covariance(updated_residuals)
        covariance_change = np.max(np.abs(updated_covariance - covariance))
        coefficient_change = np.max(np.abs(updated_coefficients - coefficients))
        coefficients = updated_coefficients
        params = updated_params
        residuals = updated_residuals
        covariance = updated_covariance
        if covariance_change <= 1e-12 and coefficient_change <= 1e-12:
            converged = True
            message = f"Unconstrained iterative SUR converged after {iteration} iterations"
            break

    loglik = _gaussian_loglik(residuals, covariance)
    return params, covariance, residuals, loglik, converged, message


def _fit_linear_parameters(
    tendency: np.ndarray,
    states: np.ndarray,
    times: pd.DatetimeIndex,
    model: str,
    scheme: str,
    estimator: str,
) -> tuple[
    dict[str, float], np.ndarray, np.ndarray, np.ndarray, float, bool, str
]:
    """Fit parameters without eigen diagnostics (also used by bootstrap)."""
    if estimator not in {"ols", "mle"}:
        raise ValueError(f"Unknown estimator: {estimator}")
    n_observations = len(tendency)
    n_coefficients = len(_parameter_names(model))
    if n_observations <= n_coefficients:
        raise ValueError("Fitting requires more observations than regression coefficients")
    ols_params = _ols_from_arrays(tendency, states, times, model, scheme)
    ols_residuals = tendency - predict_tendencies(
        ols_params, states, times, model, scheme
    )
    likelihood_covariance = _residual_covariance(ols_residuals)
    loglik = _gaussian_loglik(ols_residuals, likelihood_covariance)

    if estimator == "ols":
        params = ols_params
        residuals = ols_residuals
        converged = True
        message = "OLS completed without coefficient bounds"
    else:
        params, likelihood_covariance, residuals, loglik, converged, message = _fit_mle(
            tendency, states, times, model, scheme
        )

    # k is the number of regression coefficients: M1=4, M2=6, M3=6.
    covariance = _residual_covariance(
        residuals, denominator=n_observations - n_coefficients
    )
    return params, covariance, likelihood_covariance, residuals, loglik, converged, message


def fit_model(
    states: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    model: str,
    scheme: str,
    estimator: str = "ols",
) -> FitResult:
    """Estimate RO coefficients by unconstrained OLS or Gaussian MLE (SUR).

    covariance is the filter process-noise Q = E'E/(N-k). Likelihood, AIC and
    BIC use the profiled Gaussian covariance E'E/N, never the filter Q.
    Centered fits are historical sensitivity checks only (see finite_difference).
    """
    tendency, tendency_times, predictor_states = finite_difference(states, times, scheme)
    names = _parameter_names(model)
    params, covariance, likelihood_covariance, residuals, loglik, converged, message = (
        _fit_linear_parameters(
            tendency, predictor_states, tendency_times, model, scheme, estimator
        )
    )
    # Full bivariate Gaussian MLE has k regression coefficients plus 3
    # covariance parameters; this count is retained for AIC/BIC compatibility.
    n_parameters = len(names) + 3
    n_observations = len(tendency)
    aic = float(2.0 * n_parameters - 2.0 * loglik)
    bic = float(n_parameters * np.log(n_observations) - 2.0 * loglik)
    return FitResult(
        model=model,
        scheme=scheme,
        estimator=estimator,
        params=params,
        parameter_names=names,
        covariance=covariance,
        residuals=residuals,
        sample_times=tendency_times,
        n_parameters=n_parameters,
        n_observations=n_observations,
        log_likelihood=float(loglik),
        aic=aic,
        bic=bic,
        converged=converged,
        message=message,
        eigen_diagnostics=_eigen_diagnostics(params, model, scheme),
        likelihood_covariance=likelihood_covariance,
    )


def moving_block_bootstrap(
    states: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    model: str,
    scheme: str,
    block_length: int,
    replicates: int,
    seed: int | np.random.SeedSequence,
    estimator: str = "ols",
) -> pd.DataFrame:
    """Non-circular moving-block bootstrap for parameters and diagnostics.

    Blocks retain consecutive observed rows, including full 12-month seasonal
    blocks when requested. No wraparound modulo is used. Either OLS or the
    unconstrained SUR Gaussian MLE can be selected as the bootstrap estimator.
    """
    if estimator not in {"ols", "mle"}:
        raise ValueError(f"Unknown estimator: {estimator}")
    if replicates < 2:
        raise ValueError("Bootstrap requires at least two replicates")
    tendency, tendency_times, predictor_states = finite_difference(states, times, scheme)
    n_rows = len(tendency)
    block_length = int(block_length)
    if block_length < 1 or block_length > n_rows:
        raise ValueError("Invalid bootstrap block length")
    rng = np.random.default_rng(seed)
    names = _parameter_names(model)
    quantities = [("parameter", name) for name in names]
    quantities.extend(("eigen_diagnostic", name) for name in _eigen_diagnostics(
        _ols_from_arrays(tendency, predictor_states, tendency_times, model, scheme),
        model,
        scheme,
    ))
    estimates = np.full((replicates, len(quantities)), np.nan, dtype=float)
    n_blocks = int(np.ceil(n_rows / block_length))
    block_offsets = np.arange(block_length)
    for replicate in range(replicates):
        starts = rng.integers(0, n_rows - block_length + 1, size=n_blocks)
        indices = (starts[:, None] + block_offsets[None, :]).ravel()[:n_rows]
        params, _, _, _, _, _, _ = _fit_linear_parameters(
            tendency[indices], predictor_states[indices], tendency_times[indices],
            model, scheme, estimator,
        )
        diagnostics = _eigen_diagnostics(params, model, scheme)
        estimates[replicate] = [
            params[name] if quantity_type == "parameter" else diagnostics[name]
            for quantity_type, name in quantities
        ]

    point_params, _, _, _, _, _, _ = _fit_linear_parameters(
        tendency, predictor_states, tendency_times, model, scheme, estimator
    )
    point_diagnostics = _eigen_diagnostics(point_params, model, scheme)
    rows = []
    for index, (quantity_type, name) in enumerate(quantities):
        point = point_params[name] if quantity_type == "parameter" else point_diagnostics[name]
        values = estimates[:, index]
        finite = np.isfinite(values)
        mean = float(values[finite].mean()) if finite.any() else np.nan
        std = float(values[finite].std(ddof=1)) if finite.sum() > 1 else np.nan
        if finite.any():
            lower, upper = np.quantile(values[finite], [0.025, 0.975])
        else:
            lower, upper = np.nan, np.nan
        rows.append(
            {
                "model": model,
                "scheme": scheme,
                "estimator": estimator,
                "quantity_type": quantity_type,
                "quantity": name,
                # Retain the legacy parameter column for downstream compatibility.
                "parameter": name if quantity_type == "parameter" else "",
                "estimate": point,
                "bootstrap_mean": mean,
                "bootstrap_std": std,
                "ci95_lower": float(lower),
                "ci95_upper": float(upper),
            }
        )
    return pd.DataFrame(rows)


def transition_matrix(
    params: dict[str, float],
    model: str = "M1",
    month: int | None = None,
    scheme: str = "forward",
) -> np.ndarray:
    """Return the identified one-month Euler transition.

    M2 uses the local linearization at the origin. M3 requires the predictor
    calendar month and uses the same seasonal phase as the forward fit.
    """
    _parameter_names(model)
    return np.eye(2) + _local_euler_jacobian(params, model, month, scheme)


def _rhs(state: np.ndarray, phase: float, params: dict[str, float], model: str) -> np.ndarray:
    temperature = state[..., 0]
    depth = state[..., 1]
    if model == "M1":
        growth = params["R"]
        nonlinear = np.zeros_like(temperature)
    elif model == "M2":
        growth = params["R"]
        nonlinear = -params["b"] * temperature**3 + params["c"] * temperature**2
    elif model == "M3":
        growth = params["R0"] + params["Rc"] * np.cos(phase) + params["Rs"] * np.sin(phase)
        nonlinear = np.zeros_like(temperature)
    else:
        raise ValueError(f"Unknown model: {model}")
    return np.stack(
        [growth * temperature + params["F1"] * depth + nonlinear, -params["F2"] * temperature - params["epsilon"] * depth],
        axis=-1,
    )


def propagate_deterministic(
    state: np.ndarray,
    params: dict[str, float],
    model: str,
    start_time: pd.Timestamp,
    lead: int,
) -> np.ndarray:
    """Propagate one state with the same monthly Euler map used for estimation."""
    if lead < 0:
        raise ValueError("lead must be nonnegative")
    state = np.asarray(state, dtype=float)
    if model == "M1":
        return np.linalg.matrix_power(transition_matrix(params, model), lead) @ state
    time = pd.Timestamp(start_time)
    for _ in range(lead):
        state = state + _rhs(state, _seasonal_phase(time.month), params, model)
        time += pd.DateOffset(months=1)
    return state


def propagate_ensemble_step(
    ensemble: np.ndarray,
    params: dict[str, float],
    model: str,
    start_time: pd.Timestamp,
) -> np.ndarray:
    """Propagate all ensemble members through the identified Euler month step."""
    ensemble = np.asarray(ensemble, dtype=float)
    if model == "M1":
        return ensemble @ transition_matrix(params, model).T
    time = pd.Timestamp(start_time)
    return ensemble + _rhs(ensemble, _seasonal_phase(time.month), params, model)


def propagate_ensemble(
    ensemble: np.ndarray,
    params: dict[str, float],
    model: str,
    start_time: pd.Timestamp,
    lead: int,
    covariance: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Step monthly, adding independent process noise after every month."""
    if lead < 0:
        raise ValueError("lead must be nonnegative")
    propagated = np.asarray(ensemble, dtype=float)
    time = pd.Timestamp(start_time)
    for _ in range(lead):
        propagated = propagate_ensemble_step(propagated, params, model, time)
        propagated = propagated + rng.multivariate_normal(
            np.zeros(2), covariance, size=len(propagated)
        )
        time += pd.DateOffset(months=1)
    return propagated
