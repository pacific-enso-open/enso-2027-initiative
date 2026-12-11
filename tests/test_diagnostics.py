from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from enso_ro.diagnostics import (
    classify_event,
    cp_ep_regime_diagnostics,
    event_diagnostics,
    residual_diagnostics,
    wind_burst_diagnostics,
)
from enso_ro.io import load_observations
from enso_ro.plotting import (
    _align_dual_axis_zeros,
    plot_event_cases,
    plot_lag_quadrature,
    plot_skill_by_lead,
    plot_spb_heatmap,
    setup_plot_style,
)


ROOT = Path(__file__).resolve().parents[1]


def test_cp_ep_regimes_partition_real_lead12_targets() -> None:
    forecasts = pd.read_csv(
        ROOT / "results" / "processed" / "hindcast_forecasts.csv",
        parse_dates=["origin", "target"],
    )
    observations = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    skill = cp_ep_regime_diagnostics(forecasts, observations)
    lead12 = forecasts[forecasts["lead"] == 12]
    for model, mode in [("M1", "joint"), ("M3", "sst"), ("Persistence", "none")]:
        subset = skill[
            (skill["lead"] == 12)
            & (skill["model"] == model)
            & (skill["observation_mode"] == mode)
        ]
        expected = len(lead12[(lead12["model"] == model) & (lead12["observation_mode"] == mode)])
        assert int(subset["n"].sum()) == expected
        assert {"CP", "EP", "LaNina", "neutral"}.issubset(set(subset["regime"]))


def test_event_classification_respects_cold_and_warm_polarity() -> None:
    assert classify_event(-1.2, -1.5, -0.8) == "LaNina"
    assert classify_event(1.2, 1.5, 0.8) == "EP"
    assert classify_event(1.2, 0.8, 1.5) == "CP"
    assert classify_event(0.2, 0.4, -0.1) == "neutral"


def test_event_peak_uses_largest_absolute_anomaly() -> None:
    observations = pd.DataFrame(
        {
            "time": pd.date_range("2000-01-01", periods=3, freq="MS"),
            "nino34_anomaly_C": [-1.0, 0.2, 0.8],
            "nino3_anomaly_C": [-1.2, 0.1, 0.9],
            "nino4_anomaly_C": [-0.8, 0.3, 0.7],
        }
    )
    forecasts = pd.DataFrame(
        columns=["target", "model", "observation_mode", "lead", "observed_T_C", "forecast_T_C"]
    )
    _, events = event_diagnostics(
        forecasts,
        observations,
        {"cold": ["2000-01-01", "2000-03-01"]},
    )
    row = events.iloc[0]
    assert row["peak_month"] == "2000-01-01"
    assert row["character"] == "LaNina"


def test_wind_uflx_sign_and_separate_correlation_fields(tmp_path: Path) -> None:
    times = pd.date_range("1991-01-01", periods=24, freq="MS")
    lat = np.array([-4.0, 0.0, 4.0])
    lon = np.array([170.0, 200.0])
    raw = np.where((times.year == 1991)[:, None, None], 0.1, 0.2)
    values = np.broadcast_to(raw, (len(times), len(lat), len(lon))).copy()
    dataset = xr.Dataset(
        {"uflx": (("time", "lat", "lon"), values, {"units": "N/m^2"})},
        coords={"time": times, "lat": lat, "lon": lon},
    )
    path = tmp_path / "wind.nc"
    dataset.to_netcdf(path)
    residuals = pd.DataFrame(
        {
            "time": times,
            "model": "M1",
            "scheme": "forward",
            "estimator": "ols",
            "residual_T_C_per_month": np.linspace(-0.2, 0.2, len(times)),
        }
    )
    result = wind_burst_diagnostics(path, residuals)
    non_wwb = result[result["regime"] == "non_wwb"].iloc[0]
    correlation = result[result["regime"] == "correlation"].iloc[0]
    assert non_wwb["wind_anomaly_mean_N_m2"] < 0
    assert np.isfinite(correlation["wind_residual_correlation"])
    assert np.isfinite(correlation["wind_residual_p_value"])
    assert 0.0 <= correlation["wind_residual_p_value"] <= 1.0
    assert correlation["wind_residual_p_method"] == "non-circular moving-block bootstrap"
    assert np.isfinite(correlation["wind_residual_correlation_ci95_lower"])
    assert np.isfinite(correlation["wind_residual_correlation_ci95_upper"])
    np.testing.assert_allclose(correlation["wind_anomaly_mean_N_m2"], 0.0, atol=1e-14)
    assert correlation["n"] == 24


def test_ljung_box_model_df_and_centered_inapplicability() -> None:
    times = pd.date_range("1980-01-01", periods=120, freq="MS")
    observations = pd.DataFrame(
        {
            "time": times,
            "nino34_C": 27.0 + np.sin(np.arange(len(times)) / 8.0),
            "d20_m": 120.0 + 5.0 * np.cos(np.arange(len(times)) / 9.0),
        }
    )
    rng = np.random.default_rng(4)
    rows = []
    for model in ["M1", "M2", "M3"]:
        for scheme in ["forward", "centered"]:
            rows.append(
                pd.DataFrame(
                    {
                        "time": times,
                        "model": model,
                        "scheme": scheme,
                        "estimator": "ols",
                        "residual_T_C_per_month": rng.normal(size=len(times)),
                        "residual_h_m_per_month": rng.normal(size=len(times)),
                    }
                )
            )
    summary, variance = residual_diagnostics(pd.concat(rows), observations)
    m1_t = summary[(summary["model"] == "M1") & (summary["scheme"] == "forward") & (summary["variable"] == "T")].iloc[0]
    m3_t = summary[(summary["model"] == "M3") & (summary["scheme"] == "forward") & (summary["variable"] == "T")].iloc[0]
    m3_h = summary[(summary["model"] == "M3") & (summary["scheme"] == "forward") & (summary["variable"] == "h")].iloc[0]
    centered = summary[summary["scheme"] == "centered"]
    assert m1_t["ljung_box_model_df"] == 0
    assert m3_t["ljung_box_model_df"] == 0
    assert m3_h["ljung_box_model_df"] == 0
    assert m1_t["ljung_box_ar1_reference_model_df"] == 1
    assert np.isfinite(m1_t["ljung_box_ar1_reference_lag12_p"])
    assert not centered["ljung_box_applicable"].any()
    assert centered["ljung_box_ar1_reference_lag12_p"].isna().all()
    assert centered["ljung_box_lag12_p"].isna().all()
    centered_variance = variance[variance["scheme"] == "centered"]
    assert not centered_variance["variance_test_applicable"].any()
    assert centered_variance["brown_forsythe_p"].isna().all()
    assert {"levene_p", "brown_forsythe_p"}.issubset(variance.columns)


def test_dual_axis_zero_alignment_only_expands_limits() -> None:
    fig, left = plt.subplots()
    right = left.twinx()
    left.set_ylim(-2.0, 1.0)
    right.set_ylim(-30.0, 5.0)
    _align_dual_axis_zeros(left, right)
    left_low, left_high = left.get_ylim()
    right_low, right_high = right.get_ylim()
    assert left_low <= -2.0 and left_high >= 1.0
    assert right_low <= -30.0 and right_high >= 5.0
    left_fraction = -left_low / (left_high - left_low)
    right_fraction = -right_low / (right_high - right_low)
    np.testing.assert_allclose(left_fraction, right_fraction, atol=1e-12)
    plt.close(fig)


def test_plotting_smoke_creates_png_and_pdf(tmp_path: Path) -> None:
    config = {
        "plot": {"dpi": 60, "colormap": "coolwarm", "font_family": "DejaVu Sans"},
        "events": {
            "1997_98": {"window": ["1997-01-01", "1998-12-01"], "plot_origin": "1997-01-01"}
        },
    }
    setup_plot_style(config)
    observations = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    from enso_ro.io import expanding_anomalies

    observations["d20_anomaly_m"], _ = expanding_anomalies(
        observations["d20_m"], observations["time"], observations["time"].max()
    )
    tables = ROOT / "results" / "tables"
    lag_d20 = pd.read_csv(tables / "lag_cross_correlation_d20.csv")
    lag_wwv = pd.read_csv(tables / "lag_cross_correlation_wwv.csv")
    skill = pd.read_csv(tables / "skill_by_lead.csv")
    interaction = pd.read_csv(tables / "skill_by_lead_start_month.csv")
    residuals = pd.read_csv(ROOT / "results" / "processed" / "phase2_residuals.csv", parse_dates=["time"])
    calls = [
        (plot_lag_quadrature, (observations, lag_d20, lag_wwv)),
        (plot_skill_by_lead, (skill,)),
        (plot_spb_heatmap, (interaction,)),
        (plot_event_cases, (observations, ROOT / "results" / "processed" / "forecast_ensembles.npz", config["events"], residuals)),
    ]
    for index, (function, arguments) in enumerate(calls):
        path = tmp_path / f"figure_{index}"
        if function is plot_spb_heatmap:
            function(*arguments, path, 60, "coolwarm")
        else:
            function(*arguments, path, 60)
        assert path.with_suffix(".png").exists()
        assert path.with_suffix(".pdf").exists()
