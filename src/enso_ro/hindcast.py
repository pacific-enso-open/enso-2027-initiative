"""Strict expanding-window, real-data rolling-origin hindcasts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import sys
from typing import Iterable

import numpy as np
import pandas as pd

from .assimilation import filter_training, forecast_filtered_state
from .io import expanding_anomalies
from .metrics import calibration_audit, crps_ensemble, paired_block_bootstrap, verify_forecasts
from .models import fit_model


@dataclass(frozen=True)
class HindcastResult:
    forecasts: pd.DataFrame
    skill_interaction: pd.DataFrame
    skill_by_lead: pd.DataFrame
    skill_by_start_month: pd.DataFrame
    metadata: dict
    ensemble_array: np.ndarray
    origins: pd.DatetimeIndex
    targets: np.ndarray
    models: list[str]
    modes: list[str]
    leads: list[int]
    paired_comparisons: pd.DataFrame | None = None
    calibration: pd.DataFrame | None = None


_STAGE_IDS = {"tuning": 0, "filter": 1, "forecast": 2}


def _stage_seed(base_seed: int, stage: str, origin_index: int, model_index: int, mode_index: int) -> np.random.SeedSequence:
    """Derive an independent stream from the explicit five-component seed tree."""
    return np.random.SeedSequence(
        [int(base_seed), _STAGE_IDS[stage], int(origin_index), int(model_index), int(mode_index)]
    )


def _stage_rng(base_seed: int, stage: str, origin_index: int, model_index: int, mode_index: int) -> np.random.Generator:
    return np.random.default_rng(
        _stage_seed(base_seed, stage, origin_index, model_index, mode_index)
    )


def _training_anomalies(frame: pd.DataFrame, origin: pd.Timestamp) -> tuple[np.ndarray, dict[int, float]]:
    training = frame.loc[frame["time"] <= origin]
    temperature, climatology = expanding_anomalies(
        training["nino34_C"], training["time"], origin
    )
    depth, _ = expanding_anomalies(training["d20_m"], training["time"], origin)
    return np.column_stack([temperature, depth]), climatology


def _observation_covariance(process_covariance: np.ndarray, multiplier: float) -> np.ndarray:
    diagonal = np.maximum(np.diag(process_covariance) * multiplier, [1e-6, 1e-4])
    return np.diag(diagonal)


def _ar1_forecast(temperature_anomaly: np.ndarray, lead: int) -> float:
    response = temperature_anomaly[1:]
    predictor = temperature_anomaly[:-1]
    design = np.column_stack([np.ones(len(predictor)), predictor])
    intercept, phi = np.linalg.lstsq(design, response, rcond=None)[0]
    phi = float(np.clip(phi, -0.99, 0.99))
    value = float(temperature_anomaly[-1])
    for _ in range(lead):
        value = float(intercept + phi * value)
    return value


def tune_observation_multiplier(
    initial_frame: pd.DataFrame,
    *,
    model: str,
    mode: str,
    multipliers: list[float],
    tuning_months: int,
    tuning_leads: list[int],
    ensemble_size: int,
    seed: int,
    estimator: str = "ols",
    covariance_inflation: float = 1.0,
) -> tuple[float, dict]:
    """Tune R on mean lead-1..6 Fair CRPS using only initial-period inner origins.

    There are exactly tuning_months valid origins when enough history exists.
    start_index reserves max(tuning_leads) future months, and the final inner
    target remains inside initial_frame. Fair CRPS jointly scores accuracy and
    ensemble dispersion; RMSE is retained in metadata as a diagnostic.
    """
    initial_frame = initial_frame.sort_values("time").reset_index(drop=True)
    tuning_leads = sorted(set(int(lead) for lead in tuning_leads))
    if not tuning_leads or min(tuning_leads) < 1:
        raise ValueError("tuning_leads must contain positive leads")
    max_lead = max(tuning_leads)
    minimum_start = max(60, 13 + max_lead)
    start_index = max(minimum_start, len(initial_frame) - tuning_months - max_lead)
    stop_index = len(initial_frame) - max_lead
    origin_indices = list(range(start_index, stop_index))
    if len(origin_indices) > tuning_months:
        origin_indices = origin_indices[-tuning_months:]
    if not origin_indices:
        raise ValueError("No valid inner origins for covariance tuning")
    crps_scores: dict[float, dict[int, list[float]]] = {
        multiplier: {lead: [] for lead in tuning_leads} for multiplier in multipliers
    }
    squared_errors: dict[float, dict[int, list[float]]] = {
        multiplier: {lead: [] for lead in tuning_leads} for multiplier in multipliers
    }
    model_index = {"M1": 0, "M2": 1, "M3": 2}[model]
    mode_index = {"sst": 0, "joint": 1}[mode]
    # Common random numbers across candidates; spawned children separate filter
    # and forecast streams while retaining the specified five-component root.
    for origin_index in origin_indices:
        origin = initial_frame.loc[origin_index, "time"]
        training = initial_frame.iloc[: origin_index + 1]
        states, climatology = _training_anomalies(training, origin)
        fit = fit_model(
            states,
            pd.DatetimeIndex(training["time"]),
            model=model,
            scheme="forward",
            estimator=estimator,
        )
        seed_root = np.random.SeedSequence([
            int(seed), _STAGE_IDS["tuning"], int(origin_index), model_index, mode_index,
        ])
        filter_seed, forecast_seed = seed_root.spawn(2)
        for multiplier in multipliers:
            observation_covariance = _observation_covariance(fit.covariance, multiplier)
            filtered = filter_training(
                states,
                pd.DatetimeIndex(training["time"]),
                fit.params,
                model,
                fit.covariance,
                observation_covariance,
                mode=mode,
                ensemble_size=ensemble_size,
                seed=filter_seed,
                covariance_inflation=covariance_inflation,
            )
            forecast = forecast_filtered_state(
                filtered,
                fit.params,
                model,
                origin,
                tuning_leads,
                fit.covariance,
                ensemble_size=ensemble_size,
                seed=forecast_seed,
            )
            for lead in tuning_leads:
                target_time = initial_frame.loc[origin_index + lead, "time"]
                observed = float(
                    initial_frame.loc[origin_index + lead, "nino34_C"]
                    - climatology[int(target_time.month)]
                )
                mean_state, ensemble = forecast[lead]
                crps_scores[multiplier][lead].append(
                    crps_ensemble(observed, ensemble[:, 0])
                )
                squared_errors[multiplier][lead].append(
                    (float(mean_state[0]) - observed) ** 2
                )
    per_lead_crps = {
        multiplier: {
            lead: float(np.mean(values)) if values else float("nan")
            for lead, values in lead_values.items()
        }
        for multiplier, lead_values in crps_scores.items()
    }
    per_lead_rmse = {
        multiplier: {
            lead: float(np.sqrt(np.mean(values))) if values else float("nan")
            for lead, values in lead_values.items()
        }
        for multiplier, lead_values in squared_errors.items()
    }
    joint_crps = {
        multiplier: float(np.mean([
            value for lead_values in lead_values_by_lead.values() for value in lead_values
        ]))
        for multiplier, lead_values_by_lead in crps_scores.items()
        if any(lead_values_by_lead.values())
    }
    joint_rmse = {
        multiplier: float(np.sqrt(np.mean([
            value for lead_values in lead_values_by_lead.values() for value in lead_values
        ])))
        for multiplier, lead_values_by_lead in squared_errors.items()
        if any(lead_values_by_lead.values())
    }
    if not joint_crps or not np.isfinite(list(joint_crps.values())).any():
        raise ValueError("No valid inner origins for covariance tuning")
    best = min(joint_crps, key=joint_crps.get)
    lower_bound, upper_bound = min(multipliers), max(multipliers)
    boundary_side = "lower" if best == lower_bound else "upper" if best == upper_bound else None
    boundary_note = None
    if boundary_side == "lower":
        boundary_note = (
            "Selected multiplier is the configured lower bound; the searched grid cannot "
            "reduce observation noise further, which is not evidence that zero noise is physical."
        )
    elif boundary_side == "upper":
        boundary_note = (
            "Selected multiplier is the configured upper bound; the searched grid cannot "
            "increase observation noise further."
        )
    metadata = {
        "multiplier": best,
        "objective": "mean Fair CRPS over tuning leads",
        "tuning_leads": tuning_leads,
        "n_origins": len(origin_indices),
        "joint_crps_C": joint_crps,
        "crps_by_lead_C": per_lead_crps,
        "joint_rmse_C": joint_rmse,
        "rmse_by_lead_C": per_lead_rmse,
        "boundary_hit": boundary_side is not None,
        "boundary_side": boundary_side,
        "boundary_note": boundary_note,
    }
    return best, metadata


def run_hindcasts(config: dict, frame: pd.DataFrame) -> HindcastResult:
    """Run expanding-window hindcasts with no future data in any fitted quantity."""
    frame = frame.sort_values("time").reset_index(drop=True)
    leads = [int(value) for value in config["model"]["leads"]]
    initial_months = int(config["model"]["initial_train_months"])
    ensemble_size = int(config["model"]["ensemble_size"])
    seed = int(config["model"]["random_seed"])
    covariance_inflation = float(
        config["model"].get("enkf_covariance_inflation", 1.0)
    )
    tuning_leads = [int(value) for value in config["model"].get("covariance_tuning_leads", [1, 2, 3, 4, 5, 6])]
    origins = pd.date_range(
        pd.Timestamp(config["forecast"]["origins_start"]),
        pd.Timestamp(config["forecast"]["origins_end"]),
        freq="MS",
    )
    origins = origins[origins >= frame["time"].iloc[initial_months - 1]]
    origins = origins[origins + pd.DateOffset(months=1) <= frame["time"].max()]

    initial_frame = frame.iloc[:initial_months]
    tuning: dict[tuple[str, str], dict] = {}
    for model in ["M1", "M2", "M3"]:
        for mode in ["sst", "joint"]:
            best, scores = tune_observation_multiplier(
                initial_frame,
                model=model,
                mode=mode,
                multipliers=config["model"]["observation_noise_multipliers"],
                tuning_months=config["model"]["covariance_tuning_months"],
                tuning_leads=tuning_leads,
                ensemble_size=min(50, ensemble_size),
                seed=seed,
                estimator=config["model"].get("hindcast_estimator", "ols"),
                covariance_inflation=covariance_inflation,
            )
            tuning[(model, mode)] = scores

    models = ["M1", "M2", "M3"]
    modes = ["sst", "joint"]
    ensemble_array = np.full(
        (len(origins), len(models), len(modes), len(leads), ensemble_size),
        np.nan,
        dtype=np.float32,
    )
    target_array = np.full((len(origins), len(leads)), "NaT", dtype="datetime64[ns]")
    records: list[dict] = []
    raw_lookup = frame.set_index("time")

    for origin_index, origin in enumerate(origins):
        training = frame.loc[frame["time"] <= origin].reset_index(drop=True)
        if len(training) < initial_months:
            continue
        states, climatology = _training_anomalies(training, origin)
        training_times = pd.DatetimeIndex(training["time"])
        initial_temperature = float(states[-1, 0])

        for model_index, model in enumerate(models):
            fit = fit_model(
                states,
                training_times,
                model=model,
                scheme="forward",
                estimator=config["model"]["hindcast_estimator"],
            )
            for mode_index, mode in enumerate(modes):
                multiplier = tuning[(model, mode)]["multiplier"]
                observation_covariance = _observation_covariance(fit.covariance, multiplier)
                filtered = filter_training(
                    states,
                    training_times,
                    fit.params,
                    model,
                    fit.covariance,
                    observation_covariance,
                    mode=mode,
                    ensemble_size=ensemble_size,
                    seed=_stage_seed(seed, "filter", origin_index, model_index, mode_index),
                    covariance_inflation=covariance_inflation,
                )
                model_forecasts = forecast_filtered_state(
                    filtered,
                    fit.params,
                    model,
                    origin,
                    leads,
                    fit.covariance,
                    ensemble_size=ensemble_size,
                    seed=_stage_seed(seed, "forecast", origin_index, model_index, mode_index),
                )
                for lead_index, lead in enumerate(leads):
                    target = origin + pd.DateOffset(months=lead)
                    if target not in raw_lookup.index:
                        continue
                    target_array[origin_index, lead_index] = np.datetime64(target)
                    mean_state, ensemble = model_forecasts[lead]
                    ensemble_array[origin_index, model_index, mode_index, lead_index] = ensemble[:, 0]
                    observed = float(
                        raw_lookup.loc[target, "nino34_C"]
                        - climatology[int(target.month)]
                    )
                    records.append(
                        {
                            "origin": origin,
                            "target": target,
                            "lead": lead,
                            "start_month": int(origin.month),
                            "model": model,
                            "observation_mode": mode,
                            "observed_T_C": observed,
                            "forecast_T_C": float(mean_state[0]),
                            "forecast_h_m": float(mean_state[1]),
                            "crps_C": crps_ensemble(observed, ensemble[:, 0]),
                            "ensemble_mean_T_C": float(np.mean(ensemble[:, 0])),
                            "ensemble_std_T_C": float(np.std(ensemble[:, 0], ddof=1)),
                            "ensemble_q05_T_C": float(np.quantile(ensemble[:, 0], 0.05)),
                            "ensemble_q95_T_C": float(np.quantile(ensemble[:, 0], 0.95)),
                            "ensemble_T_C": ensemble[:, 0].copy(),
                        }
                    )

        ar_predictions = {lead: _ar1_forecast(states[:, 0], lead) for lead in leads}
        for lead in leads:
            target = origin + pd.DateOffset(months=lead)
            if target not in raw_lookup.index:
                continue
            observed = float(
                raw_lookup.loc[target, "nino34_C"] - climatology[int(target.month)]
            )
            baseline_values = {
                "Persistence": initial_temperature,
                "AR1": ar_predictions[lead],
                "Climatology": 0.0,
            }
            for baseline, prediction in baseline_values.items():
                records.append(
                    {
                        "origin": origin,
                        "target": target,
                        "lead": lead,
                        "start_month": int(origin.month),
                        "model": baseline,
                        "observation_mode": "none",
                        "observed_T_C": observed,
                        "forecast_T_C": float(prediction),
                        "forecast_h_m": float("nan"),
                        "crps_C": crps_ensemble(observed, np.array([prediction])),
                        "ensemble_mean_T_C": float(prediction),
                        "ensemble_std_T_C": 0.0,
                        "ensemble_q05_T_C": float(prediction),
                        "ensemble_q95_T_C": float(prediction),
                        "ensemble_T_C": np.array([prediction]),
                    }
                )

    forecasts = pd.DataFrame(records)
    if forecasts.empty:
        raise ValueError("No hindcast forecasts were produced")
    skill_interaction = verify_forecasts(forecasts)
    skill_by_lead = verify_forecasts(
        forecasts, ["model", "observation_mode", "lead"]
    )
    skill_by_start_month = verify_forecasts(
        forecasts, ["model", "observation_mode", "start_month"]
    )
    comparison_leads = [int(value) for value in config["model"].get("comparison_leads", [3, 6, 9, 12])]
    paired_comparisons = paired_block_bootstrap(
        forecasts,
        config["model"].get("paired_comparison_baselines", ["M3/sst", "AR1", "Persistence"]),
        comparison_leads,
        block_length=int(config["model"].get("bootstrap_block_months", 12)),
        replicates=int(config["model"].get("bootstrap_replicates", 2000)),
        seed=seed,
    )
    calibration = calibration_audit(forecasts)

    metadata = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "origins": int(len(origins)),
        "first_origin": str(origins.min().date()),
        "last_origin": str(origins.max().date()),
        "initial_train_months": initial_months,
        "forecast_rows": int(len(forecasts)),
        "scheme": "forward",
        "estimator": config["model"]["hindcast_estimator"],
        "ensemble_size": ensemble_size,
        "covariance_inflation": covariance_inflation,
        "random_seed": seed,
        "tuning_leads": tuning_leads,
        "comparison_leads": comparison_leads,
        "data_vintage": (
            "retrospective revised CPC and GODAS data; real-time release-vintage "
            "availability is not modeled, so this is not an operational vintage test"
        ),
        "covariance_tuning": {
            f"{model}_{mode}": value for (model, mode), value in tuning.items()
        },
        "leakage_control": (
            "At every origin, climatology, RO coefficients, process covariance, observation "
            "covariance multiplier and filter state use only observations with time <= origin. "
            "Forecast targets are never passed to the filter."
        ),
    }
    return HindcastResult(
        forecasts=forecasts,
        skill_interaction=skill_interaction,
        skill_by_lead=skill_by_lead,
        skill_by_start_month=skill_by_start_month,
        metadata=metadata,
        ensemble_array=ensemble_array,
        origins=origins,
        targets=target_array,
        models=models,
        modes=modes,
        leads=leads,
        paired_comparisons=paired_comparisons,
        calibration=calibration,
    )


def save_hindcast_result(result: HindcastResult, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    processed_dir = output_dir / "processed"
    tables_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    result.forecasts.drop(columns=["ensemble_T_C"]).to_csv(
        processed_dir / "hindcast_forecasts.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    result.skill_interaction.to_csv(
        tables_dir / "skill_by_lead_start_month.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    result.skill_by_lead.to_csv(tables_dir / "skill_by_lead.csv", index=False, encoding="utf-8", lineterminator="\n")
    result.skill_by_start_month.to_csv(
        tables_dir / "skill_by_start_month.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    if result.paired_comparisons is not None:
        result.paired_comparisons.to_csv(
            tables_dir / "paired_block_bootstrap.csv", index=False, encoding="utf-8", lineterminator="\n"
        )
    if result.calibration is not None:
        result.calibration.to_csv(tables_dir / "calibration_audit.csv", index=False, encoding="utf-8", lineterminator="\n")
    np.savez_compressed(
        processed_dir / "forecast_ensembles.npz",
        ensembles=result.ensemble_array,
        origins=result.origins.values,
        targets=result.targets,
        models=np.array(result.models),
        modes=np.array(result.modes),
        leads=np.array(result.leads),
    )
    import json

    with (output_dir / "hindcast_metadata.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(result.metadata, handle, ensure_ascii=False, indent=2)
