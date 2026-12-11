"""Forecast verification metrics for real-valued anomaly forecasts.

ACC is dimensionless; RMSE and CRPS are in degree_C. CRPS uses the fair
finite-ensemble estimator with denominator n * (n - 1); a singleton ensemble
falls back to absolute error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _paired_arrays(observed: np.ndarray, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(observed, dtype=float).reshape(-1)
    forecast = np.asarray(forecast, dtype=float).reshape(-1)
    if len(observed) != len(forecast):
        raise ValueError("Observed and forecast lengths differ")
    mask = np.isfinite(observed) & np.isfinite(forecast)
    return observed[mask], forecast[mask]


def anomaly_correlation(
    observed: np.ndarray,
    forecast: np.ndarray,
    *,
    centered: bool = True,
) -> float:
    """Return Pearson ACC (default) or the WMO non-centred ACC.

    Non-centred ACC is sum(f * o) / sqrt(sum(f**2) * sum(o**2)); it is not
    Pearson correlation. Degenerate or fewer than two finite pairs give NaN.
    """
    observed, forecast = _paired_arrays(observed, forecast)
    if len(observed) < 2:
        return float("nan")
    if centered:
        observed = observed - observed.mean()
        forecast = forecast - forecast.mean()
    denominator = np.sqrt(np.sum(observed**2) * np.sum(forecast**2))
    if denominator <= 0.0 or not np.isfinite(denominator):
        return float("nan")
    return float(np.sum(observed * forecast) / denominator)


def root_mean_squared_error(observed: np.ndarray, forecast: np.ndarray) -> float:
    observed, forecast = _paired_arrays(observed, forecast)
    if len(observed) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((observed - forecast) ** 2)))


def crps_ensemble(observed: float, ensemble: np.ndarray) -> float:
    """Fair CRPS using the weighted ordered-ensemble formula.

    The pairwise denominator is n * (n - 1). For n == 1 this reduces to the
    absolute error; empty or non-finite-only ensembles return NaN.
    """
    ensemble = np.sort(np.asarray(ensemble, dtype=float).reshape(-1))
    ensemble = ensemble[np.isfinite(ensemble)]
    if len(ensemble) == 0 or not np.isfinite(observed):
        return float("nan")
    n = len(ensemble)
    if n == 1:
        return float(abs(ensemble[0] - observed))
    weights = (2.0 * np.arange(1, n + 1) - n - 1.0) / (n * (n - 1))
    return float(np.abs(ensemble - observed).mean() - np.sum(weights * ensemble))


def _row_metrics(group: pd.DataFrame) -> dict:
    observed = group["observed_T_C"].to_numpy(dtype=float)
    mean = group["forecast_T_C"].to_numpy(dtype=float)
    rmse = root_mean_squared_error(observed, mean)
    if "crps_C" in group.columns:
        crps_values = group["crps_C"].to_numpy(dtype=float)
    else:
        crps_values = np.array([
            crps_ensemble(value, ensemble)
            for value, ensemble in zip(group["observed_T_C"], group["ensemble_T_C"])
        ], dtype=float)
    spread_values = group.get(
        "ensemble_std_T_C", pd.Series(np.nan, index=group.index, dtype=float)
    ).to_numpy(dtype=float)
    spread_mask = np.isfinite(spread_values)
    deterministic = not np.any(spread_values[spread_mask] > 0.0)
    spread = (
        float(np.sqrt(np.mean(spread_values[spread_mask] ** 2)))
        if spread_mask.any() and not deterministic
        else float("nan")
    )
    if {"ensemble_q05_T_C", "ensemble_q95_T_C"}.issubset(group.columns):
        lower = group["ensemble_q05_T_C"].to_numpy(dtype=float)
        upper = group["ensemble_q95_T_C"].to_numpy(dtype=float)
        interval_mask = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(observed)
        covered = (observed[interval_mask] >= lower[interval_mask]) & (
            observed[interval_mask] <= upper[interval_mask]
        )
        widths = upper[interval_mask] - lower[interval_mask]
    else:
        interval_mask = np.array([], dtype=bool)
        covered = np.array([], dtype=float)
        widths = np.array([], dtype=float)
    coverage = float(covered.mean()) if len(covered) and not deterministic else float("nan")
    width = float(widths.mean()) if len(widths) else float("nan")
    ratio = spread / rmse if np.isfinite(spread) and np.isfinite(rmse) and rmse > 0 else float("nan")
    error_mask = np.isfinite(observed) & np.isfinite(mean) & np.isfinite(spread_values)
    if error_mask.sum() >= 3 and np.std(spread_values[error_mask]) > 0:
        spread_skill_correlation = float(
            np.corrcoef(
                spread_values[error_mask],
                np.abs(mean[error_mask] - observed[error_mask]),
            )[0, 1]
        )
    else:
        spread_skill_correlation = float("nan")
    return {
        "n": int(len(group)),
        "acc": anomaly_correlation(observed, mean, centered=True),
        "acc_centered": anomaly_correlation(observed, mean, centered=True),
        "acc_wmo": anomaly_correlation(observed, mean, centered=False),
        "rmse_C": rmse,
        "crps_C": float(np.nanmean(crps_values)) if np.isfinite(crps_values).any() else float("nan"),
        "spread_skill_ratio": ratio,
        "spread_skill_correlation": spread_skill_correlation,
        "coverage_90": coverage,
        "interval_width_90": width,
    }


def verify_forecasts(
    forecasts: pd.DataFrame,
    group_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute finite-pair ACC/RMSE and fair-ensemble calibration diagnostics."""
    if group_columns is None:
        group_columns = ["model", "observation_mode", "lead", "start_month"]
    records = []
    for keys, group in forecasts.groupby(group_columns, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_columns, keys))
        record.update(_row_metrics(group))
        records.append(record)
    return pd.DataFrame(records)


def _model_key(value) -> tuple[str, str]:
    if isinstance(value, str) and "/" in value:
        model, mode = value.split("/", 1)
        return model, mode
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("Model keys must be (model, observation_mode)")
        return str(value[0]), str(value[1])
    return str(value), "none"


def paired_block_bootstrap(
    forecasts: pd.DataFrame,
    comparisons: list,
    leads: list[int],
    block_length: int = 12,
    replicates: int = 2000,
    seed: int = 20261211,
    *,
    candidate=("M3", "joint"),
) -> pd.DataFrame:
    """Compare candidate minus baseline skill with a paired non-circular MBB.

    Delta RMSE is RMSE_candidate - RMSE_baseline, not the square root of a
    difference in MSE. Delta CRPS is the mean paired per-origin difference.
    Negative values favour the candidate. Chronological moving blocks are
    resampled without wraparound and shared across all paired comparisons.
    """
    if block_length < 1 or replicates < 1:
        raise ValueError("block_length and replicates must be positive")
    if isinstance(comparisons, str) or isinstance(comparisons, tuple):
        comparisons = [comparisons]
    if not comparisons or not leads:
        return pd.DataFrame(
            columns=[
                "candidate_model", "candidate_observation_mode", "baseline",
                "baseline_observation_mode", "lead", "metric", "n",
                "candidate_rmse_C", "baseline_rmse_C", "delta",
                "ci95_lower", "ci95_upper", "p_value", "sign_probability",
            ]
        )
    leads = [int(lead) for lead in leads]
    candidate_key = _model_key(candidate)
    all_origins = pd.DatetimeIndex(pd.to_datetime(forecasts["origin"])).unique().sort_values()
    n_origins = len(all_origins)
    if n_origins < 2:
        raise ValueError("At least two distinct origins are required")
    block_length = min(int(block_length), n_origins)
    aligned: dict[tuple[int, tuple[str, str]], pd.DataFrame] = {}
    for lead in leads:
        subset = forecasts.loc[forecasts["lead"].to_numpy() == lead]
        for key in [candidate_key, *(_model_key(value) for value in comparisons)]:
            group = subset.loc[
                (subset["model"].to_numpy() == key[0])
                & (subset["observation_mode"].to_numpy() == key[1])
            ]
            if group.empty:
                raise ValueError(f"No forecasts for {key} at lead {lead}")
            if group.duplicated(["origin", "target"]).any():
                raise ValueError(f"Duplicate origin/target forecasts for {key} at lead {lead}")
            aligned[(lead, key)] = group.set_index(["origin", "target"]).sort_index()

    series: dict[tuple[int, tuple[str, str], str, str], np.ndarray] = {}
    point_values: dict[tuple[int, tuple[str, str], str], float] = {}
    for lead in leads:
        candidate_rows = aligned[(lead, candidate_key)]
        for baseline in comparisons:
            baseline_key = _model_key(baseline)
            baseline_rows = aligned[(lead, baseline_key)]
            common = candidate_rows.index.intersection(baseline_rows.index)
            if len(common) == 0:
                raise ValueError(f"No aligned pairs for {baseline_key} at lead {lead}")
            candidate_observed = candidate_rows.loc[common, "observed_T_C"].to_numpy(dtype=float)
            baseline_observed = baseline_rows.loc[common, "observed_T_C"].to_numpy(dtype=float)
            if not np.allclose(candidate_observed, baseline_observed, equal_nan=True):
                raise ValueError("Candidate and baseline observations differ")
            valid = np.isfinite(candidate_observed) & np.isfinite(baseline_observed)
            common = common[valid]
            candidate_error = (
                candidate_rows.loc[common, "forecast_T_C"].to_numpy(dtype=float)
                - candidate_observed[valid]
            )
            baseline_error = (
                baseline_rows.loc[common, "forecast_T_C"].to_numpy(dtype=float)
                - baseline_observed[valid]
            )
            candidate_mse = candidate_error**2
            baseline_mse = baseline_error**2
            crps_delta = (
                candidate_rows.loc[common, "crps_C"].to_numpy(dtype=float)
                - baseline_rows.loc[common, "crps_C"].to_numpy(dtype=float)
            )
            positions = all_origins.get_indexer(
                pd.DatetimeIndex(common.get_level_values("origin"))
            )
            if np.any(positions < 0):
                raise ValueError("Aligned origin is absent from origin universe")
            for metric, candidate_values, baseline_values in [
                ("delta_rmse_C", candidate_mse, baseline_mse),
                ("delta_crps_C", crps_delta, None),
            ]:
                candidate_series = np.full(n_origins, np.nan)
                baseline_series = np.full(n_origins, np.nan)
                metric_valid = np.isfinite(candidate_values)
                if baseline_values is not None:
                    metric_valid &= np.isfinite(baseline_values)
                candidate_series[positions[metric_valid]] = candidate_values[metric_valid]
                if baseline_values is not None:
                    baseline_series[positions[metric_valid]] = baseline_values[metric_valid]
                key = (lead, baseline_key, metric)
                series[(lead, baseline_key, metric, "candidate")] = candidate_series
                if baseline_values is not None:
                    series[(lead, baseline_key, metric, "baseline")] = baseline_series
                if metric == "delta_rmse_C":
                    point_values[key] = float(
                        np.sqrt(candidate_values[metric_valid].mean())
                        - np.sqrt(baseline_values[metric_valid].mean())
                    )
                else:
                    point_values[key] = float(candidate_values[metric_valid].mean())

    rng = np.random.default_rng(np.random.SeedSequence([int(seed)]))
    bootstrap = {key: np.full(replicates, np.nan) for key in point_values}
    n_blocks = int(np.ceil(n_origins / block_length))
    for replicate in range(replicates):
        starts = rng.integers(0, n_origins - block_length + 1, size=n_blocks)
        indices = np.concatenate([start + np.arange(block_length) for start in starts])[:n_origins]
        for lead in leads:
            for baseline in comparisons:
                baseline_key = _model_key(baseline)
                candidate_values = series[(lead, baseline_key, "delta_rmse_C", "candidate")][indices]
                baseline_values = series[(lead, baseline_key, "delta_rmse_C", "baseline")][indices]
                valid = np.isfinite(candidate_values) & np.isfinite(baseline_values)
                bootstrap[(lead, baseline_key, "delta_rmse_C")][replicate] = (
                    np.sqrt(candidate_values[valid].mean())
                    - np.sqrt(baseline_values[valid].mean())
                    if valid.any() else np.nan
                )
                crps_values = series[(lead, baseline_key, "delta_crps_C", "candidate")][indices]
                valid_crps = np.isfinite(crps_values)
                bootstrap[(lead, baseline_key, "delta_crps_C")][replicate] = (
                    crps_values[valid_crps].mean() if valid_crps.any() else np.nan
                )

    records = []
    for lead in leads:
        for baseline in comparisons:
            baseline_key = _model_key(baseline)
            for metric in ["delta_rmse_C", "delta_crps_C"]:
                key = (lead, baseline_key, metric)
                candidate_values = series[(lead, baseline_key, metric, "candidate")]
                finite = np.isfinite(candidate_values)
                if metric == "delta_rmse_C":
                    baseline_values = series[(lead, baseline_key, metric, "baseline")]
                    finite &= np.isfinite(baseline_values)
                    candidate_rmse = float(np.sqrt(candidate_values[finite].mean()))
                    baseline_rmse = float(np.sqrt(baseline_values[finite].mean()))
                else:
                    candidate_rmse = baseline_rmse = float("nan")
                draws = bootstrap[key]
                draws = draws[np.isfinite(draws)]
                lower, upper = np.quantile(draws, [0.025, 0.975]) if len(draws) else (np.nan, np.nan)
                if len(draws):
                    p_value = min(
                        1.0,
                        2.0 * min(
                            (1 + int(np.sum(draws <= 0))) / (len(draws) + 1),
                            (1 + int(np.sum(draws >= 0))) / (len(draws) + 1),
                        ),
                    )
                else:
                    p_value = float("nan")
                records.append({
                    "candidate_model": candidate_key[0],
                    "candidate_observation_mode": candidate_key[1],
                    "baseline": baseline_key[0],
                    "baseline_observation_mode": baseline_key[1],
                    "lead": lead,
                    "metric": metric,
                    "n": int(finite.sum()),
                    "candidate_rmse_C": candidate_rmse,
                    "baseline_rmse_C": baseline_rmse,
                    "delta": point_values[key],
                    "ci95_lower": float(lower),
                    "ci95_upper": float(upper),
                    "p_value": float(p_value),
                    "sign_probability": float(np.mean(draws < 0)) if len(draws) else float("nan"),
                })
    return pd.DataFrame(records)

def calibration_audit(
    forecasts: pd.DataFrame,
    group_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Summarize 90% coverage, spread-skill ratio and interval width by group."""
    if group_columns is None:
        group_columns = ["model", "observation_mode", "lead"]
    skill = verify_forecasts(forecasts, group_columns)
    columns = [
        *group_columns, "n", "coverage_90", "spread_skill_ratio",
        "spread_skill_correlation", "interval_width_90",
    ]
    return skill[columns].copy()
