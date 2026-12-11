"""Residual, event and failure-mode diagnostics for real-data RO hindcasts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import jarque_bera, kurtosis, levene, pearsonr, shapiro, skew
from statsmodels.stats.diagnostic import acorr_ljungbox

from .io import expanding_anomalies
from .metrics import anomaly_correlation, calibration_audit, paired_block_bootstrap, root_mean_squared_error


def _event_window(spec: object) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp | None]:
    """Return diagnostic start/end and optional plotting origin for an event spec."""
    plot_origin = None
    window = spec
    if isinstance(spec, Mapping):
        plot_origin = spec.get("plot_origin")
        if "start" in spec and "end" in spec:
            window = [spec["start"], spec["end"]]
        else:
            for key in ("window", "event_window", "diagnostic_window"):
                if key in spec:
                    window = spec[key]
                    break
    if isinstance(window, Mapping):
        window = [window["start"], window["end"]]
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        raise ValueError("Each event must provide a two-element window or start/end keys")
    start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    if start > end:
        raise ValueError(f"Event window starts after it ends: {start} to {end}")
    origin = pd.Timestamp(plot_origin) if plot_origin is not None else None
    return start, end, origin


def classify_event(
    nino34_anomaly_C: float,
    nino3_anomaly_C: float,
    nino4_anomaly_C: float,
) -> str:
    """Classify an observed event or target month using the fixed Niño-3.4 thresholds."""
    values = np.asarray([nino34_anomaly_C, nino3_anomaly_C, nino4_anomaly_C], dtype=float)
    if not np.all(np.isfinite(values)):
        return "neutral"
    nino34, nino3, nino4 = values
    if nino34 <= -0.5:
        return "LaNina"
    if nino34 >= 0.5:
        return "CP" if nino4 > nino3 else "EP"
    return "neutral"


def residual_diagnostics(
    residuals: pd.DataFrame,
    observations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test residual whiteness, normality and state-dependent variance.

    Ljung-Box is applied to regression residuals with model_df=0 because no
    ARMA orders are being subtracted. A model_df=1 AR(1) reference is also
    reported for the univariate VAR(1) residual equations. Centered differences
    overlap in time, so their Ljung-Box and Brown-Forsythe fields are left NaN
    and marked inapplicable.
    """
    temperature_anomaly, _ = expanding_anomalies(
        observations["nino34_C"], observations["time"], observations["time"].max()
    )
    depth_anomaly, _ = expanding_anomalies(
        observations["d20_m"], observations["time"], observations["time"].max()
    )
    state_lookup = pd.DataFrame(
        {
            "time": observations["time"],
            "T_C": temperature_anomaly,
            "h_m": depth_anomaly,
        }
    )
    summary_rows = []
    variance_rows = []
    for keys, group in residuals.groupby(["model", "scheme", "estimator"]):
        model, scheme, estimator = keys
        merged = group.merge(state_lookup, on="time", how="left")
        for variable, column in [
            ("T", "residual_T_C_per_month"),
            ("h", "residual_h_m_per_month"),
        ]:
            values = merged[column].dropna().to_numpy(dtype=float)
            model_df = 0
            ljung_box_applicable = bool(
                scheme != "centered" and len(values) > 24 + model_df
            )
            if ljung_box_applicable:
                ljung_box = acorr_ljungbox(
                    values, lags=[12, 24], model_df=model_df, return_df=True
                )
                lb12_stat = float(ljung_box.loc[12, "lb_stat"])
                lb12_p = float(ljung_box.loc[12, "lb_pvalue"])
                lb24_stat = float(ljung_box.loc[24, "lb_stat"])
                lb24_p = float(ljung_box.loc[24, "lb_pvalue"])
                ar1_reference = acorr_ljungbox(
                    values, lags=[12, 24], model_df=1, return_df=True
                )
                ar1_lb12_stat = float(ar1_reference.loc[12, "lb_stat"])
                ar1_lb12_p = float(ar1_reference.loc[12, "lb_pvalue"])
                ar1_lb24_stat = float(ar1_reference.loc[24, "lb_stat"])
                ar1_lb24_p = float(ar1_reference.loc[24, "lb_pvalue"])
            else:
                lb12_stat = lb12_p = lb24_stat = lb24_p = float("nan")
                ar1_lb12_stat = ar1_lb12_p = ar1_lb24_stat = ar1_lb24_p = float("nan")
            shapiro_result = shapiro(values)
            jarque_bera_result = jarque_bera(values)
            summary_rows.append(
                {
                    "model": model,
                    "scheme": scheme,
                    "estimator": estimator,
                    "variable": variable,
                    "n": int(len(values)),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "skewness": float(skew(values, bias=False)),
                    "excess_kurtosis": float(kurtosis(values, bias=False)),
                    "shapiro_W": float(shapiro_result.statistic),
                    "shapiro_p": float(shapiro_result.pvalue),
                    "jarque_bera_stat": float(jarque_bera_result.statistic),
                    "jarque_bera_p": float(jarque_bera_result.pvalue),
                    "ljung_box_applicable": ljung_box_applicable,
                    "ljung_box_model_df": int(model_df),
                    "ljung_box_lag12_stat": lb12_stat,
                    "ljung_box_lag12_p": lb12_p,
                    "ljung_box_lag24_stat": lb24_stat,
                    "ljung_box_lag24_p": lb24_p,
                    "ljung_box_ar1_reference_applicable": ljung_box_applicable,
                    "ljung_box_ar1_reference_model_df": 1,
                    "ljung_box_ar1_reference_lag12_stat": ar1_lb12_stat,
                    "ljung_box_ar1_reference_lag12_p": ar1_lb12_p,
                    "ljung_box_ar1_reference_lag24_stat": ar1_lb24_stat,
                    "ljung_box_ar1_reference_lag24_p": ar1_lb24_p,
                }
            )

        merged["temperature_bin"] = pd.qcut(
            merged["T_C"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
        )
        bin_groups = list(merged.groupby("temperature_bin", observed=True))
        for bin_name, bin_group in bin_groups:
            variance_rows.append(
                {
                    "model": model,
                    "scheme": scheme,
                    "estimator": estimator,
                    "temperature_bin": str(bin_name),
                    "variable": "both",
                    "n": int(len(bin_group)),
                    "T_min_C": float(bin_group["T_C"].min()),
                    "T_max_C": float(bin_group["T_C"].max()),
                    "residual_T_variance": float(
                        np.var(bin_group["residual_T_C_per_month"], ddof=1)
                    ),
                    "residual_h_variance": float(
                        np.var(bin_group["residual_h_m_per_month"], ddof=1)
                    ),
                    "residual_variance": float("nan"),
                    "variance_test_applicable": False,
                    "levene_center": "median",
                    "levene_stat": float("nan"),
                    "levene_p": float("nan"),
                    "brown_forsythe_stat": float("nan"),
                    "brown_forsythe_p": float("nan"),
                }
            )

        for variable, column in [
            ("T", "residual_T_C_per_month"),
            ("h", "residual_h_m_per_month"),
        ]:
            samples = [
                bin_group[column].dropna().to_numpy(dtype=float)
                for _, bin_group in bin_groups
            ]
            samples = [sample for sample in samples if len(sample) >= 2]
            applicable = scheme != "centered" and len(samples) >= 2
            if applicable:
                # Levene with center='median' is the Brown-Forsythe test.
                result = levene(*samples, center="median")
                stat, p_value = float(result.statistic), float(result.pvalue)
            else:
                stat = p_value = float("nan")
            variance_rows.append(
                {
                    "model": model,
                    "scheme": scheme,
                    "estimator": estimator,
                    "temperature_bin": "all",
                    "variable": variable,
                    "n": int(merged[column].notna().sum()),
                    "T_min_C": float(merged["T_C"].min()),
                    "T_max_C": float(merged["T_C"].max()),
                    "residual_T_variance": float(
                        np.var(merged["residual_T_C_per_month"], ddof=1)
                    ),
                    "residual_h_variance": float(
                        np.var(merged["residual_h_m_per_month"], ddof=1)
                    ),
                    "residual_variance": float(np.var(merged[column], ddof=1)),
                    "variance_test_applicable": applicable,
                    "levene_center": "median",
                    "levene_stat": stat,
                    "levene_p": p_value,
                    "brown_forsythe_stat": stat,
                    "brown_forsythe_p": p_value,
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(variance_rows)


def _block_bootstrap_correlation(
    x: np.ndarray,
    y: np.ndarray,
    *,
    block_length: int,
    replicates: int,
    seed: int | np.random.SeedSequence,
) -> tuple[float, float, float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n_rows = len(x)
    if n_rows < 3 or replicates < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    block_length = min(int(block_length), n_rows)
    if block_length < 1:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_rows / block_length))
    offsets = np.arange(block_length)
    estimates = np.full(replicates, np.nan)
    for replicate in range(replicates):
        starts = rng.integers(0, n_rows - block_length + 1, size=n_blocks)
        indices = (starts[:, None] + offsets[None, :]).ravel()[:n_rows]
        if np.std(x[indices]) == 0.0 or np.std(y[indices]) == 0.0:
            continue
        estimates[replicate] = np.corrcoef(x[indices], y[indices])[0, 1]
    finite = estimates[np.isfinite(estimates)]
    if not len(finite):
        return float("nan"), float("nan"), float("nan"), float("nan")
    lower, upper = np.quantile(finite, [0.025, 0.975])
    p_value = 2.0 * min(
        (np.count_nonzero(finite <= 0.0) + 1.0) / (len(finite) + 1.0),
        (np.count_nonzero(finite >= 0.0) + 1.0) / (len(finite) + 1.0),
    )
    return float(lower), float(upper), float(min(p_value, 1.0)), int(len(finite))


def wind_burst_diagnostics(
    wind_path: str | Path,
    residuals: pd.DataFrame,
    *,
    bootstrap_replicates: int = 2000,
    block_length: int = 12,
    seed: int | np.random.SeedSequence = 20261211,
) -> pd.DataFrame:
    """Compare SST-tendency residuals during observed westerly wind bursts.

    NCEP ``uflx`` is converted to the eastward atmospheric-to-ocean stress with
    ``tau_x = -uflx``. The equatorial-Pacific climatological stress must be
    negative. Spatial averaging is cosine-latitude weighted with explicit
    finite-data masks, and WWB months are positive wind-stress anomalies.
    """
    with xr.open_dataset(wind_path, decode_times=True, mask_and_scale=True) as dataset:
        tau_x = -dataset["uflx"]
        times = pd.DatetimeIndex(dataset.indexes["time"]).to_period("M").to_timestamp()
        lat = dataset["lat"].to_numpy().astype(float)
        lon = np.mod(dataset["lon"].to_numpy().astype(float), 360.0)
        lat_mask = (lat >= -5.0) & (lat <= 5.0)
        lon_mask = (lon >= 160.0) & (lon <= 220.0)
        if not lat_mask.any() or not lon_mask.any():
            raise ValueError("Wind domain 5S-5N, 160E-220E contains no grid cells")
        selected = tau_x.values[:, lat_mask, :][:, :, lon_mask].astype(float)
        valid = np.isfinite(selected)
        weights = np.cos(np.deg2rad(lat[lat_mask]))[None, :, None]
        weight_sum = np.sum(valid * weights, axis=(1, 2))
        wind_stress = np.divide(
            np.sum(np.where(valid, selected * weights, 0.0), axis=(1, 2)),
            weight_sum,
            out=np.full(len(times), np.nan),
            where=weight_sum > 0,
        )
        frame = pd.DataFrame({"time": times, "wind_stress_N_m2": wind_stress})
    frame = frame.groupby("time", as_index=False)["wind_stress_N_m2"].mean().sort_values("time")
    raw = frame.set_index("time")["wind_stress_N_m2"].dropna()
    baseline = raw.loc["1991-01-01":"2020-12-01"]
    climatology = baseline.groupby(baseline.index.month).mean()
    climatology_tau_x = float(climatology.mean())
    if not np.isfinite(climatology_tau_x) or climatology_tau_x >= 0:
        raise AssertionError(
            "Equatorial-Pacific climatological tau_x must be negative after tau_x=-uflx; "
            f"got {climatology_tau_x}"
        )
    if not np.all(climatology.to_numpy(dtype=float) < 0):
        raise AssertionError("Every equatorial-Pacific monthly tau_x climatology must be negative")

    frame["wind_anomaly_N_m2"] = (
        frame["wind_stress_N_m2"]
        - frame["time"].dt.month.map(climatology)
    ).to_numpy(dtype=float)
    target = residuals[
        (residuals["model"] == "M1")
        & (residuals["scheme"] == "forward")
        & (residuals["estimator"] == "ols")
    ][["time", "residual_T_C_per_month"]]
    merged = target.merge(
        frame[["time", "wind_anomaly_N_m2"]], on="time", how="inner"
    ).dropna(subset=["residual_T_C_per_month", "wind_anomaly_N_m2"])
    if merged.empty:
        raise ValueError("No valid overlap between M1 forward residuals and wind data")
    merged = merged.sort_values("time").reset_index(drop=True)
    merged["wwb"] = merged["wind_anomaly_N_m2"] > 0.01
    if len(merged) >= 3:
        correlation = pearsonr(
            merged["wind_anomaly_N_m2"], merged["residual_T_C_per_month"]
        )
        correlation_value = float(correlation.statistic)
        correlation_ci_lower, correlation_ci_upper, correlation_p, correlation_bootstrap_n = (
            _block_bootstrap_correlation(
                merged["wind_anomaly_N_m2"].to_numpy(),
                merged["residual_T_C_per_month"].to_numpy(),
                block_length=block_length,
                replicates=bootstrap_replicates,
                seed=seed,
            )
        )
    else:
        correlation_value = correlation_p = float("nan")
        correlation_ci_lower = correlation_ci_upper = float("nan")
        correlation_bootstrap_n = 0
    metadata = {
        "overlap_start": merged["time"].min().strftime("%Y-%m-%d"),
        "overlap_end": merged["time"].max().strftime("%Y-%m-%d"),
        "wind_coverage_start": raw.index.min().strftime("%Y-%m-%d"),
        "wind_coverage_end": raw.index.max().strftime("%Y-%m-%d"),
        "wind_climatology_tau_x_mean_N_m2": climatology_tau_x,
    }
    rows = []
    for flag, group in merged.groupby("wwb"):
        values = group["residual_T_C_per_month"]
        rows.append(
            {
                "regime": "wwb" if flag else "non_wwb",
                **metadata,
                "n": int(len(group)),
                "wind_anomaly_mean_N_m2": float(group["wind_anomaly_N_m2"].mean()),
                "residual_mean_C_per_month": float(values.mean()),
                "residual_std_C_per_month": float(values.std(ddof=1)),
                "residual_abs_mean_C_per_month": float(values.abs().mean()),
                "residual_excess_kurtosis": float(kurtosis(values, bias=False)),
                "wind_residual_correlation": float("nan"),
                "wind_residual_correlation_ci95_lower": float("nan"),
                "wind_residual_correlation_ci95_upper": float("nan"),
                "wind_residual_p_value": float("nan"),
                "wind_residual_p_method": "non-circular moving-block bootstrap",
                "wind_residual_bootstrap_n": 0,
            }
        )
    rows.append(
        {
            "regime": "correlation",
            **metadata,
            "n": int(len(merged)),
            "wind_anomaly_mean_N_m2": float(merged["wind_anomaly_N_m2"].mean()),
            "residual_mean_C_per_month": float("nan"),
            "residual_std_C_per_month": float("nan"),
            "residual_abs_mean_C_per_month": float("nan"),
            "residual_excess_kurtosis": float("nan"),
            "wind_residual_correlation": correlation_value,
            "wind_residual_correlation_ci95_lower": correlation_ci_lower,
            "wind_residual_correlation_ci95_upper": correlation_ci_upper,
            "wind_residual_p_value": correlation_p,
            "wind_residual_p_method": "non-circular moving-block bootstrap",
            "wind_residual_bootstrap_n": correlation_bootstrap_n,
        }
    )
    return pd.DataFrame(rows)


def event_diagnostics(
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    events: Mapping[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify skill and CP/EP character inside pre-specified event windows."""
    skill_rows = []
    event_rows = []
    for name, spec in events.items():
        start, end, plot_origin = _event_window(spec)
        subset = forecasts[(forecasts["target"] >= start) & (forecasts["target"] <= end)]
        for keys, group in subset.groupby(["model", "observation_mode", "lead"]):
            model, mode, lead = keys
            skill_rows.append(
                {
                    "event": name,
                    "model": model,
                    "observation_mode": mode,
                    "lead": int(lead),
                    "n": int(len(group)),
                    "acc": anomaly_correlation(
                        group["observed_T_C"].to_numpy(), group["forecast_T_C"].to_numpy()
                    ),
                    "rmse_C": root_mean_squared_error(
                        group["observed_T_C"].to_numpy(), group["forecast_T_C"].to_numpy()
                    ),
                }
            )
        window_obs = observations[
            (observations["time"] >= start) & (observations["time"] <= end)
        ].copy()
        if window_obs.empty:
            raise ValueError(f"Event {name} has no observations in {start} to {end}")
        peak = window_obs.loc[window_obs["nino34_anomaly_C"].abs().idxmax()]
        event_rows.append(
            {
                "event": name,
                "start": start.strftime("%Y-%m-%d"),
                "end": end.strftime("%Y-%m-%d"),
                "plot_origin": plot_origin.strftime("%Y-%m-%d") if plot_origin is not None else "",
                "peak_month": peak["time"].strftime("%Y-%m-%d"),
                "peak_nino34_anomaly_C": float(peak["nino34_anomaly_C"]),
                "peak_abs_nino34_anomaly_C": float(abs(peak["nino34_anomaly_C"])),
                "peak_nino3_anomaly_C": float(peak["nino3_anomaly_C"]),
                "peak_nino4_anomaly_C": float(peak["nino4_anomaly_C"]),
                "character": classify_event(
                    peak["nino34_anomaly_C"],
                    peak["nino3_anomaly_C"],
                    peak["nino4_anomaly_C"],
                ),
            }
        )
    return pd.DataFrame(skill_rows), pd.DataFrame(event_rows)


def cp_ep_regime_diagnostics(
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
) -> pd.DataFrame:
    """Compare hindcast skill for CP, EP and La Nina target regimes."""
    merged = forecasts.merge(
        observations[["time", "nino34_anomaly_C", "nino3_anomaly_C", "nino4_anomaly_C"]],
        left_on="target",
        right_on="time",
        how="left",
    )
    merged["regime"] = [
        classify_event(nino34, nino3, nino4)
        for nino34, nino3, nino4 in zip(
            merged["nino34_anomaly_C"],
            merged["nino3_anomaly_C"],
            merged["nino4_anomaly_C"],
        )
    ]
    rows = []
    for keys, group in merged.groupby(["model", "observation_mode", "lead", "regime"]):
        model, mode, lead, regime = keys
        rows.append(
            {
                "model": model,
                "observation_mode": mode,
                "lead": int(lead),
                "regime": regime,
                "n": int(len(group)),
                "acc": anomaly_correlation(
                    group["observed_T_C"].to_numpy(), group["forecast_T_C"].to_numpy()
                ),
                "rmse_C": root_mean_squared_error(
                    group["observed_T_C"].to_numpy(), group["forecast_T_C"].to_numpy()
                ),
            }
        )
    return pd.DataFrame(rows)



def spb_summary(skill_interaction: pd.DataFrame) -> pd.DataFrame:
    """Rank start months by mean ACC over leads 3-12 months."""
    subset = skill_interaction[skill_interaction["lead"].between(3, 12)]
    summary = (
        subset.groupby(["model", "observation_mode", "start_month"], as_index=False)
        .agg(mean_acc=("acc", "mean"), mean_rmse_C=("rmse_C", "mean"), n=("n", "sum"))
        .sort_values(["model", "observation_mode", "mean_acc"])
    )
    summary["acc_rank"] = summary.groupby(["model", "observation_mode"])["mean_acc"].rank(method="min")
    return summary
