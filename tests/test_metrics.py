from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from enso_ro.metrics import (
    anomaly_correlation,
    calibration_audit,
    crps_ensemble,
    paired_block_bootstrap,
    root_mean_squared_error,
)


ROOT = Path(__file__).resolve().parents[1]


def test_skill_table_matches_real_forecast_recomputation() -> None:
    forecasts = pd.read_csv(
        ROOT / "results" / "processed" / "hindcast_forecasts.csv",
        parse_dates=["origin", "target"],
    )
    skill = pd.read_csv(ROOT / "results" / "tables" / "skill_by_lead.csv")
    subset = forecasts[
        (forecasts["model"] == "M1")
        & (forecasts["observation_mode"] == "joint")
        & (forecasts["lead"] == 6)
    ]
    row = skill[
        (skill["model"] == "M1")
        & (skill["observation_mode"] == "joint")
        & (skill["lead"] == 6)
    ].iloc[0]
    np.testing.assert_allclose(
        anomaly_correlation(subset["observed_T_C"], subset["forecast_T_C"]),
        row["acc"],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        root_mean_squared_error(subset["observed_T_C"], subset["forecast_T_C"]),
        row["rmse_C"],
    )
    np.testing.assert_allclose(subset["crps_C"].mean(), row["crps_C"])


def test_degenerate_ensemble_crps_equals_absolute_error_on_real_baseline() -> None:
    forecasts = pd.read_csv(ROOT / "results" / "processed" / "hindcast_forecasts.csv")
    row = forecasts[forecasts["model"] == "Climatology"].iloc[0]
    expected = abs(row["observed_T_C"] - row["forecast_T_C"])
    actual = crps_ensemble(row["observed_T_C"], np.array([row["forecast_T_C"]]))
    np.testing.assert_allclose(actual, expected)


def test_fair_crps_converges_to_analytic_gaussian_crps() -> None:
    observed = -0.4
    mean = 0.2
    std = 1.3
    n = 20000
    probabilities = (np.arange(n) + 0.5) / n
    ensemble = mean + std * norm.ppf(probabilities)
    z = (observed - mean) / std
    expected = std * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    np.testing.assert_allclose(crps_ensemble(observed, ensemble), expected, rtol=2e-3, atol=2e-3)


def test_fair_crps_pair_term_uses_n_over_n_minus_one_scaling() -> None:
    ensemble = np.array([-1.2, -0.3, 0.4, 1.1])
    observed = 0.2
    n = len(ensemble)
    mae = np.abs(ensemble - observed).mean()
    pair_sum = np.abs(ensemble[:, None] - ensemble[None, :]).sum()
    fair = mae - pair_sum / (2.0 * n * (n - 1.0))
    unfair = mae - pair_sum / (2.0 * n * n)
    np.testing.assert_allclose(crps_ensemble(observed, ensemble), fair)
    np.testing.assert_allclose((mae - unfair) / (mae - fair), (n - 1.0) / n)


def test_metrics_use_paired_finite_masks() -> None:
    observed = np.array([1.0, np.nan, 3.0, 4.0])
    forecast = np.array([1.2, 2.0, np.nan, 3.5])
    np.testing.assert_allclose(root_mean_squared_error(observed, forecast), np.sqrt(0.145))
    np.testing.assert_allclose(anomaly_correlation(observed, forecast), 1.0)


def test_wmo_noncentered_acc_is_distinct_from_pearson() -> None:
    observed = np.array([1.0, 2.0, 3.0])
    forecast = np.array([2.0, 1.0, 4.0])
    expected = np.dot(observed, forecast) / np.sqrt(np.dot(observed, observed) * np.dot(forecast, forecast))
    np.testing.assert_allclose(anomaly_correlation(observed, forecast, centered=False), expected)
    assert not np.isclose(anomaly_correlation(observed, forecast, centered=False), anomaly_correlation(observed, forecast))


def test_paired_block_bootstrap_detects_negative_delta() -> None:
    origins = pd.date_range("2000-01-01", periods=36, freq="MS")
    rows = []
    for origin in origins:
        target = origin + pd.DateOffset(months=3)
        rows.extend(
            [
                {"origin": origin, "target": target, "lead": 3, "model": "M3", "observation_mode": "joint", "observed_T_C": 0.0, "forecast_T_C": 0.0, "crps_C": 0.0},
                {"origin": origin, "target": target, "lead": 3, "model": "AR1", "observation_mode": "none", "observed_T_C": 0.0, "forecast_T_C": 1.0, "crps_C": 1.0},
            ]
        )
    result = paired_block_bootstrap(
        pd.DataFrame(rows),
        comparisons=["AR1"],
        leads=[3],
        block_length=6,
        replicates=300,
        seed=17,
    )
    rmse_row = result[result["metric"] == "delta_rmse_C"].iloc[0]
    crps_row = result[result["metric"] == "delta_crps_C"].iloc[0]
    np.testing.assert_allclose(rmse_row["delta"], -1.0)
    np.testing.assert_allclose(crps_row["delta"], -1.0)
    assert rmse_row["ci95_upper"] < 0
    assert crps_row["ci95_upper"] < 0
    assert rmse_row["p_value"] < 0.05


def test_calibration_audit_reports_spread_and_coverage() -> None:
    frame = pd.DataFrame(
        {
            "model": ["M1"] * 4,
            "observation_mode": ["joint"] * 4,
            "lead": [1] * 4,
            "observed_T_C": [0.0, 1.0, -1.0, 0.5],
            "forecast_T_C": [0.0, 1.0, -1.0, 0.5],
            "ensemble_std_T_C": [0.5] * 4,
            "ensemble_q05_T_C": [-1.0, 0.0, -2.0, -0.5],
            "ensemble_q95_T_C": [1.0, 2.0, 0.0, 1.5],
            "crps_C": [0.1, 0.1, 0.1, 0.1],
        }
    )
    row = calibration_audit(frame).iloc[0]
    assert row["coverage_90"] == 1.0
    assert np.isnan(row["spread_skill_ratio"])


def test_spread_skill_uses_rms_spread_and_deterministic_baselines_are_nan() -> None:
    frame = pd.DataFrame(
        {
            "model": ["M3", "M3", "AR1", "AR1"],
            "observation_mode": ["joint", "joint", "none", "none"],
            "lead": [6, 6, 6, 6],
            "observed_T_C": [0.0, 1.0, 0.0, 1.0],
            "forecast_T_C": [0.2, 0.7, 0.0, 1.0],
            "ensemble_std_T_C": [1.0, 2.0, 0.0, 0.0],
            "ensemble_q05_T_C": [-1.0, -0.5, 0.0, 1.0],
            "ensemble_q95_T_C": [1.5, 2.5, 0.0, 1.0],
            "crps_C": [0.2, 0.2, 0.0, 0.0],
        }
    )
    result = calibration_audit(frame)
    m3 = result[result["model"] == "M3"].iloc[0]
    ar1 = result[result["model"] == "AR1"].iloc[0]
    expected_rmse = np.sqrt(np.mean([0.2**2, 0.3**2]))
    np.testing.assert_allclose(m3["spread_skill_ratio"], np.sqrt(2.5) / expected_rmse)
    assert np.isnan(ar1["spread_skill_ratio"])
    assert np.isnan(ar1["coverage_90"])
