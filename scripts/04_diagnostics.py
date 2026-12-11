"""Phase 4: residual, failure-mode, event and publication-figure diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enso_ro.diagnostics import (  # noqa: E402
    cp_ep_regime_diagnostics,
    event_diagnostics,
    residual_diagnostics,
    spb_summary,
    wind_burst_diagnostics,
)
from enso_ro.io import expanding_anomalies, load_config, load_observations  # noqa: E402
from enso_ro.metrics import calibration_audit, paired_block_bootstrap  # noqa: E402
from enso_ro.plotting import (  # noqa: E402
    plot_event_cases,
    plot_lag_quadrature,
    plot_skill_by_lead,
    plot_spb_heatmap,
    setup_plot_style,
)


def _relative_posix(path: str | Path, output_dir: str | Path) -> str:
    """Return a repository-output-relative path with POSIX separators."""
    return Path(path).resolve().relative_to(Path(output_dir).resolve()).as_posix()


def _json_safe(value):
    """Recursively convert non-finite numeric values to RFC 8259 nulls."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    return value


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    config = load_config(args.config, data_dir=args.data_dir)
    output_dir = Path(config["output_dir"])
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    observations = load_observations(output_dir / "processed" / "observations_monthly.csv")
    d20_anomaly, _ = expanding_anomalies(
        observations["d20_m"], observations["time"], observations["time"].max()
    )
    observations["d20_anomaly_m"] = d20_anomaly
    residuals = pd.read_csv(output_dir / "processed" / "phase2_residuals.csv", parse_dates=["time"])
    forecasts = pd.read_csv(
        output_dir / "processed" / "hindcast_forecasts.csv",
        parse_dates=["origin", "target"],
    )
    skill_by_lead = pd.read_csv(tables_dir / "skill_by_lead.csv")
    skill_interaction = pd.read_csv(tables_dir / "skill_by_lead_start_month.csv")
    lag_d20 = pd.read_csv(tables_dir / "lag_cross_correlation_d20.csv")
    lag_wwv = pd.read_csv(tables_dir / "lag_cross_correlation_wwv.csv")

    residual_summary, state_variance = residual_diagnostics(residuals, observations)
    residual_summary.to_csv(tables_dir / "residual_diagnostics.csv", index=False, encoding="utf-8", lineterminator="\n")
    state_variance.to_csv(
        tables_dir / "state_dependent_variance.csv", index=False, encoding="utf-8", lineterminator="\n"
    )

    wind = wind_burst_diagnostics(
        Path(config["data_dir"]) / config["paths"]["wind_monthly"],
        residuals,
        bootstrap_replicates=int(config["model"]["diagnostic_bootstrap_replicates"]),
        block_length=int(config["model"]["bootstrap_block_months"]),
        seed=int(config["model"]["random_seed"]) + 17,
    )
    wind.to_csv(tables_dir / "wind_burst_diagnostics.csv", index=False, encoding="utf-8", lineterminator="\n")

    plot_origins = config.get("plot_origins", config.get("plot_origin", {}))
    events = {
        name: {
            "window": window,
            "plot_origin": plot_origins.get(name),
        }
        for name, window in config["events"].items()
    }
    event_skill, event_summary = event_diagnostics(forecasts, observations, events)
    event_skill.to_csv(tables_dir / "event_skill.csv", index=False, encoding="utf-8", lineterminator="\n")
    event_summary.to_csv(tables_dir / "event_summary.csv", index=False, encoding="utf-8", lineterminator="\n")
    cp_ep_skill = cp_ep_regime_diagnostics(forecasts, observations)
    cp_ep_skill.to_csv(tables_dir / "cp_ep_skill.csv", index=False, encoding="utf-8", lineterminator="\n")
    spb = spb_summary(skill_interaction)
    spb.to_csv(tables_dir / "spring_predictability_barrier.csv", index=False, encoding="utf-8", lineterminator="\n")

    bootstrap_replicates = int(
        config["model"].get(
            "diagnostic_bootstrap_replicates", config["model"]["bootstrap_replicates"]
        )
    )
    paired_bootstrap = paired_block_bootstrap(
        forecasts,
        comparisons=config["model"].get(
            "paired_comparison_baselines", ["M3/sst", "AR1", "Persistence"]
        ),
        leads=config["model"].get("comparison_leads", [3, 6, 9, 12]),
        block_length=int(config["model"]["bootstrap_block_months"]),
        replicates=bootstrap_replicates,
        seed=int(config["model"]["random_seed"]),
    )
    calibration = calibration_audit(forecasts)
    paired_bootstrap.to_csv(
        tables_dir / "paired_block_bootstrap.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    calibration.to_csv(tables_dir / "calibration_audit.csv", index=False, encoding="utf-8", lineterminator="\n")

    setup_plot_style(config)
    plot_lag_quadrature(
        observations,
        lag_d20,
        lag_wwv,
        figures_dir / "fig1_lag_quadrature",
        config["plot"]["dpi"],
    )
    plot_skill_by_lead(skill_by_lead, figures_dir / "fig2_skill_by_lead", config["plot"]["dpi"])
    plot_spb_heatmap(
        skill_interaction,
        figures_dir / "fig3_spb_heatmap",
        config["plot"]["dpi"],
        config["plot"]["colormap"],
    )
    plot_event_cases(
        observations,
        output_dir / "processed" / "forecast_ensembles.npz",
        events,
        residuals,
        figures_dir / "fig4_event_cases_residuals",
        config["plot"]["dpi"],
    )

    m1_residual = residual_summary[
        (residual_summary["model"] == "M1")
        & (residual_summary["scheme"] == "forward")
        & (residual_summary["estimator"] == "ols")
        & (residual_summary["variable"] == "T")
    ].iloc[0]
    figure_names = [
        "fig1_lag_quadrature.png",
        "fig2_skill_by_lead.png",
        "fig3_spb_heatmap.png",
        "fig4_event_cases_residuals.png",
    ]
    summary = {
        "m1_forward_T_residual": m1_residual.to_dict(),
        "wind_burst": wind.to_dict(orient="records"),
        "events": event_summary.to_dict(orient="records"),
        "cp_ep_lead12": cp_ep_skill[cp_ep_skill["lead"] == 12].to_dict(orient="records"),
        "spb_worst_start_months": {
            f"{row.model}_{row.observation_mode}": {
                "start_month": int(row.start_month),
                "mean_acc": float(row.mean_acc),
            }
            for row in spb[spb["acc_rank"] == 1].itertuples(index=False)
        },
        "state_dependent_variance_tests": state_variance[
            state_variance["temperature_bin"] == "all"
        ].to_dict(orient="records"),
        "paired_block_bootstrap": paired_bootstrap.to_dict(orient="records"),
        "calibration_audit": calibration.to_dict(orient="records"),
        "artifacts": {
            "paired_block_bootstrap": _relative_posix(
                tables_dir / "paired_block_bootstrap.csv", output_dir
            ),
            "calibration_audit": _relative_posix(
                tables_dir / "calibration_audit.csv", output_dir
            ),
        },
        "figures": [_relative_posix(figures_dir / name, output_dir) for name in figure_names],
    }
    with (output_dir / "diagnostics.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            _json_safe(summary),
            handle,
            ensure_ascii=False,
            indent=2,
            default=str,
            allow_nan=False,
        )

    print("PHASE4_DIAGNOSTICS")
    print("M1_FORWARD_T_RESIDUAL")
    print(m1_residual.to_string())
    print("WIND_BURST")
    print(wind.to_string(index=False))
    print("EVENT_SUMMARY")
    print(event_summary.to_string(index=False))
    print("CP_EP_LEAD_12")
    print(cp_ep_skill[cp_ep_skill["lead"] == 12].to_string(index=False))
    print("SPB_WORST_START_MONTHS")
    print(spb[spb["acc_rank"] == 1].to_string(index=False))
    print("PAIRED_BLOCK_BOOTSTRAP_LEAD_12")
    print(paired_bootstrap[paired_bootstrap["lead"] == 12].to_string(index=False))
    print("CALIBRATION_JOINT_SELECTED_LEADS")
    print(
        calibration[
            (calibration["observation_mode"] == "joint")
            & calibration["lead"].isin([1, 3, 6, 9, 12])
        ].to_string(index=False)
    )
    print("FIGURES")
    for path in summary["figures"]:
        print(path)
    print("ARTIFACTS")
    for path in summary["artifacts"].values():
        print(path)


if __name__ == "__main__":
    main()
