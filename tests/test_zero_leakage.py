from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import enso_ro.hindcast as hindcast_module
from enso_ro.hindcast import run_hindcasts, tune_observation_multiplier
from enso_ro.io import expanding_anomalies, load_config, load_observations
from enso_ro.models import fit_model


ROOT = Path(__file__).resolve().parents[1]


def test_future_values_do_not_change_past_climatology() -> None:
    frame = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    origin = pd.Timestamp("2000-01-01")
    perturbed = frame.copy()
    future = perturbed["time"] > origin
    perturbed.loc[future, "nino34_C"] += 100.0
    first, first_climatology = expanding_anomalies(
        perturbed["nino34_C"], perturbed["time"], origin
    )
    past_mask = perturbed["time"] <= origin
    second, second_climatology = expanding_anomalies(
        frame.loc[past_mask, "nino34_C"], frame.loc[past_mask, "time"], origin
    )
    np.testing.assert_array_equal(first[past_mask.to_numpy()], second)
    assert first_climatology == second_climatology


def test_model_fit_never_uses_post_origin_tendency() -> None:
    frame = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    origin = pd.Timestamp("2000-01-01")
    past = frame[frame["time"] <= origin].copy()
    temperature, _ = expanding_anomalies(past["nino34_C"], past["time"], origin)
    depth, _ = expanding_anomalies(past["d20_m"], past["time"], origin)
    states = np.column_stack([temperature, depth])
    fit = fit_model(states, pd.DatetimeIndex(past["time"]), model="M1", scheme="forward", estimator="ols")
    assert fit.sample_times.max() <= origin
    assert len(fit.residuals) == len(past) - 1


def test_future_target_perturbations_do_not_change_forecasts(monkeypatch) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config["forecast"]["origins_start"] = "1997-01-01"
    config["forecast"]["origins_end"] = "1997-01-01"
    config["model"]["ensemble_size"] = 10
    config["model"]["observation_noise_multipliers"] = [0.1]
    config["model"]["leads"] = [1, 2, 3]

    def fixed_tuning(*args, **kwargs):
        return 0.1, {"multiplier": 0.1, "n_origins": 36}

    monkeypatch.setattr(hindcast_module, "tune_observation_multiplier", fixed_tuning)
    monkeypatch.setattr(
        hindcast_module,
        "paired_block_bootstrap",
        lambda *args, **kwargs: pd.DataFrame(),
    )
    frame = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv")
    origin = pd.Timestamp("1997-01-01")
    max_target = origin + pd.DateOffset(months=3)
    perturbed = frame.copy()
    future = (perturbed["time"] > origin) & (perturbed["time"] <= max_target)
    perturbed.loc[future, "nino34_C"] += 50.0
    perturbed.loc[future, "d20_m"] += 500.0
    first = run_hindcasts(config, frame)
    second = run_hindcasts(config, perturbed)
    columns = [
        "origin",
        "target",
        "lead",
        "model",
        "observation_mode",
        "forecast_T_C",
        "forecast_h_m",
        "ensemble_mean_T_C",
        "ensemble_std_T_C",
        "ensemble_q05_T_C",
        "ensemble_q95_T_C",
    ]
    pd.testing.assert_frame_equal(
        first.forecasts[columns].reset_index(drop=True),
        second.forecasts[columns].reset_index(drop=True),
        check_exact=True,
    )
    np.testing.assert_array_equal(first.ensemble_array, second.ensemble_array)
    for first_ensemble, second_ensemble in zip(
        first.forecasts["ensemble_T_C"], second.forecasts["ensemble_T_C"]
    ):
        np.testing.assert_array_equal(first_ensemble, second_ensemble)


def test_tuning_evaluates_exactly_36_multi_step_origins(monkeypatch) -> None:
    frame = load_observations(ROOT / "results" / "processed" / "observations_monthly.csv").iloc[:180]
    calls = []

    def fake_fit(*args, **kwargs):
        return SimpleNamespace(params={"R": -0.05}, covariance=np.eye(2))

    def fake_filter(*args, **kwargs):
        return SimpleNamespace()

    def fake_forecast(*args, **kwargs):
        leads = args[4]
        return {lead: (np.zeros(2), np.zeros((5, 2))) for lead in leads}

    monkeypatch.setattr(hindcast_module, "fit_model", fake_fit)
    monkeypatch.setattr(hindcast_module, "filter_training", fake_filter)
    monkeypatch.setattr(hindcast_module, "forecast_filtered_state", fake_forecast)
    best, metadata = tune_observation_multiplier(
        frame,
        model="M1",
        mode="sst",
        multipliers=[0.02],
        tuning_months=36,
        tuning_leads=[1, 2, 3, 4, 5, 6],
        ensemble_size=5,
        seed=3,
        estimator="ols",
    )
    assert best == 0.02
    assert metadata["n_origins"] == 36
    assert metadata["objective"] == "mean Fair CRPS over tuning leads"
    assert np.isfinite(metadata["joint_crps_C"][0.02])
    assert metadata["boundary_hit"] is True
    assert metadata["boundary_side"] == "lower"


def test_stage_seed_sequences_do_not_collide() -> None:
    first = hindcast_module._stage_rng(20261211, "filter", 7, 1, 0)
    second = hindcast_module._stage_rng(20261211, "filter", 7, 1, 1)
    third = hindcast_module._stage_rng(20261211, "forecast", 7, 1, 0)
    assert not np.array_equal(first.integers(0, 2**32, size=8), second.integers(0, 2**32, size=8))
    assert not np.array_equal(first.integers(0, 2**32, size=8), third.integers(0, 2**32, size=8))
