"""Publication-grade figures for the real-data ENSO RO pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import norm

from .io import expanding_anomalies


OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}


def setup_plot_style(config: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": config["plot"]["font_family"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": config["plot"]["dpi"],
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 300) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _align_dual_axis_zeros(left: plt.Axes, right: plt.Axes) -> None:
    """Align y=0 by expanding axis halves while preserving every original limit."""
    left_low, left_high = left.get_ylim()
    right_low, right_high = right.get_ylim()
    left_low, left_high = min(left_low, 0.0), max(left_high, 0.0)
    right_low, right_high = min(right_low, 0.0), max(right_high, 0.0)
    left_span = left_high - left_low
    right_span = right_high - right_low
    if left_span <= 0 or right_span <= 0:
        return
    left_zero_fraction = -left_low / left_span
    right_zero_fraction = -right_low / right_span
    if np.isclose(left_zero_fraction, right_zero_fraction):
        return
    target = 0.5 * (left_zero_fraction + right_zero_fraction)
    if target <= 0.0 or target >= 1.0:
        return

    def expanded_limits(low: float, high: float) -> tuple[float, float]:
        span = high - low
        required = max(span, -low / target, high / (1.0 - target))
        return -target * required, (1.0 - target) * required

    left.set_ylim(*expanded_limits(left_low, left_high))
    right.set_ylim(*expanded_limits(right_low, right_high))


def _event_window_and_origin(spec: object) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp | None]:
    """Parse list-style or mapping-style event configuration."""
    window = spec
    plot_origin = None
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
    origin = pd.Timestamp(plot_origin) if plot_origin is not None else None
    return start, end, origin


def plot_lag_quadrature(
    observations: pd.DataFrame,
    lag_d20: pd.DataFrame,
    lag_wwv: pd.DataFrame,
    output_path: str | Path,
    dpi: int,
) -> None:
    time = pd.DatetimeIndex(observations["time"])
    temperature = observations["nino34_anomaly_C"]
    depth = observations["d20_anomaly_m"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(time, temperature, color=OKABE_ITO["blue"], lw=1.0, label="Niño-3.4 SST anomaly")
    ax0b = axes[0].twinx()
    ax0b.plot(time, depth, color=OKABE_ITO["orange"], lw=0.9, alpha=0.85, label="D20 anomaly")
    ax0b.set_ylabel("D20 anomaly (m)", color=OKABE_ITO["orange"])
    ax0b.tick_params(axis="y", labelcolor=OKABE_ITO["orange"])
    axes[0].set_ylabel("SST anomaly (°C)", color=OKABE_ITO["blue"])
    axes[0].tick_params(axis="y", labelcolor=OKABE_ITO["blue"])
    axes[0].set_title("Real equatorial Pacific thermocline–SST variability")
    axes[0].grid(alpha=0.2)
    axes[0].axhline(0, color="0.6", lw=0.6)
    ax0b.axhline(0, color="0.6", lw=0.6)
    _align_dual_axis_zeros(axes[0], ax0b)
    lines = axes[0].get_lines() + ax0b.get_lines()
    lines = [line for line in lines if line.get_label() and not line.get_label().startswith("_")]
    axes[0].legend(lines, [line.get_label() for line in lines], loc="upper left")

    axes[1].axhline(0, color="0.6", lw=0.8)
    axes[1].plot(lag_d20["lag_months"], lag_d20["correlation"], marker="o", ms=3, color=OKABE_ITO["orange"], label="D20")
    axes[1].plot(lag_wwv["lag_months"], lag_wwv["correlation"], marker="s", ms=3, color=OKABE_ITO["green"], label="WWV (audit only)")
    observed_peak_lag = int(lag_d20.loc[lag_d20["correlation"].idxmax(), "lag_months"])
    axes[1].axvline(
        observed_peak_lag,
        color=OKABE_ITO["red"],
        lw=1.0,
        label=f"Observed D20 peak ({observed_peak_lag:+d} months)",
    )
    axes[1].axvline(-6, color="0.4", ls="--", lw=0.8, label="Nominal -6 months")
    axes[1].set_xlabel("τ (months); corr[T(t), h(t+τ)]")
    axes[1].set_ylabel("Lag correlation")
    axes[1].set_title("Negative τ indicates subsurface lead")
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=2)
    save_figure(fig, output_path, dpi)


def plot_skill_by_lead(skill: pd.DataFrame, output_path: str | Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    model_colors = {
        "M1": OKABE_ITO["blue"],
        "M2": OKABE_ITO["orange"],
        "M3": OKABE_ITO["green"],
        "Persistence": "0.45",
        "AR1": OKABE_ITO["red"],
        "Climatology": "0.7",
    }
    for model in ["M1", "M2", "M3"]:
        subset = skill[(skill["model"] == model) & (skill["observation_mode"] == "joint")].sort_values("lead")
        axes[0].plot(subset["lead"], subset["acc"], marker="o", ms=3, lw=1.4, color=model_colors[model], label=f"{model} joint")
        axes[1].plot(subset["lead"], subset["rmse_C"], marker="o", ms=3, lw=1.4, color=model_colors[model], label=f"{model} joint")
        subset_sst = skill[(skill["model"] == model) & (skill["observation_mode"] == "sst")].sort_values("lead")
        axes[0].plot(subset_sst["lead"], subset_sst["acc"], ls="--", lw=0.9, color=model_colors[model], alpha=0.7, label=f"{model} SST")
        axes[1].plot(subset_sst["lead"], subset_sst["rmse_C"], ls="--", lw=0.9, color=model_colors[model], alpha=0.7, label=f"{model} SST")
    for baseline in ["Persistence", "AR1", "Climatology"]:
        subset = skill[skill["model"] == baseline].sort_values("lead")
        if baseline != "Climatology":
            axes[0].plot(subset["lead"], subset["acc"], color=model_colors[baseline], lw=1.0, label=baseline)
        axes[1].plot(subset["lead"], subset["rmse_C"], color=model_colors[baseline], lw=1.0, label=baseline)
    axes[0].set_title("Out-of-sample anomaly correlation")
    axes[0].set_ylabel("ACC")
    axes[1].set_title("Out-of-sample RMSE")
    axes[1].set_ylabel("RMSE (°C)")
    for axis in axes:
        axis.set_xlabel("Lead (months)")
        axis.set_xticks(range(1, 13))
        axis.grid(alpha=0.2)
    axes[0].legend(ncol=2, fontsize=7)
    axes[1].legend(ncol=2, fontsize=7)
    save_figure(fig, output_path, dpi)


def plot_spb_heatmap(skill: pd.DataFrame, output_path: str | Path, dpi: int, colormap: str) -> None:
    panels = [("M1", "joint"), ("M2", "joint"), ("M3", "joint"), ("Persistence", "none")]
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for axis, (model, mode) in zip(axes.flat, panels):
        subset = skill[(skill["model"] == model) & (skill["observation_mode"] == mode)]
        matrix = subset.pivot(index="start_month", columns="lead", values="acc").reindex(index=range(1, 13), columns=range(1, 13))
        image = axis.imshow(matrix.values, origin="lower", aspect="auto", cmap=colormap, norm=norm)
        axis.set_title(model if mode == "none" else f"{model} {mode}")
        axis.set_xlabel("Lead (months)")
        axis.set_ylabel("Start calendar month")
        axis.set_xticks(range(12))
        axis.set_xticklabels(range(1, 13))
        axis.set_yticks(range(12))
        axis.set_yticklabels(range(1, 13))
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.85, label="ACC")
    save_figure(fig, output_path, dpi)


def plot_event_cases(
    observations: pd.DataFrame,
    ensemble_path: str | Path,
    events: Mapping[str, object],
    residuals: pd.DataFrame,
    output_path: str | Path,
    dpi: int,
) -> None:
    archive = np.load(ensemble_path)
    origins = pd.DatetimeIndex(archive["origins"])
    ensembles = archive["ensembles"]
    models = archive["models"].tolist()
    modes = archive["modes"].tolist()
    leads = archive["leads"].tolist()
    obs = observations.set_index("time")
    event_items = list(events.items())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    model_colors = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"]]
    if len(event_items) > len(axes.flat) - 1:
        raise ValueError("Event-case figure supports at most five events plus the residual panel")
    for axis, (name, spec) in zip(axes.flat, event_items):
        start, _, configured_origin = _event_window_and_origin(spec)
        target = configured_origin if configured_origin is not None else start
        nearest_index = origins.get_indexer([target], method="nearest")[0]
        if nearest_index < 0:
            raise ValueError("No forecast origins are available for event plotting")
        origin = origins[nearest_index]
        origin_index = nearest_index
        target_times = pd.date_range(origin + pd.DateOffset(months=1), periods=len(leads), freq="MS")
        training = observations[observations["time"] <= origin]
        _, climatology = expanding_anomalies(
            training["nino34_C"], training["time"], origin
        )
        observed = np.array(
            [
                obs.loc[target, "nino34_C"] - climatology[int(target.month)]
                if target in obs.index
                else np.nan
                for target in target_times
            ]
        )
        axis.plot(target_times, observed, color="black", lw=1.6, marker="o", ms=2, label="Observed")
        for model_index, model in enumerate(models):
            mode_index = modes.index("joint")
            members = ensembles[origin_index, model_index, mode_index, :, :]
            quantiles = np.quantile(members, [0.05, 0.25, 0.75, 0.95], axis=1)
            axis.fill_between(
                target_times,
                quantiles[0],
                quantiles[3],
                color=model_colors[model_index],
                alpha=0.12,
                label="5-95% ensemble band" if model_index == 0 else None,
            )
            axis.fill_between(
                target_times,
                quantiles[1],
                quantiles[2],
                color=model_colors[model_index],
                alpha=0.22,
                label="25-75% ensemble band" if model_index == 0 else None,
            )
            axis.plot(target_times, members.mean(axis=1), color=model_colors[model_index], lw=1.1, label=model)
        axis.axhline(0, color="0.6", lw=0.6)
        axis.set_title(f"{name}: origin {origin:%Y-%m}")
        axis.set_xlabel("Target month")
        axis.set_ylabel("Niño-3.4 anomaly (°C)")
        axis.set_xticks(target_times)
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axis.tick_params(axis="x", rotation=45)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
        axis.grid(alpha=0.2)
    axes.flat[0].legend(ncol=2, fontsize=7, loc="upper left")
    diagnostic_axis = axes.flat[len(event_items)]
    residual_values = residuals[
        (residuals["model"] == "M1")
        & (residuals["scheme"] == "forward")
        & (residuals["estimator"] == "ols")
    ]["residual_T_C_per_month"].dropna().to_numpy()
    diagnostic_axis.hist(
        residual_values,
        bins=30,
        density=True,
        color=OKABE_ITO["blue"],
        alpha=0.65,
        label="M1 residual",
    )
    grid = np.linspace(residual_values.min(), residual_values.max(), 300)
    diagnostic_axis.plot(
        grid,
        norm.pdf(grid, loc=residual_values.mean(), scale=residual_values.std(ddof=1)),
        color=OKABE_ITO["red"],
        lw=1.2,
        label="Gaussian match",
    )
    diagnostic_axis.axvline(0, color="black", lw=0.8)
    diagnostic_axis.set_title("M1 SST-tendency residual non-Gaussianity")
    diagnostic_axis.set_xlabel("Residual (°C/month)")
    diagnostic_axis.set_ylabel("Density")
    diagnostic_axis.legend(fontsize=7)
    diagnostic_axis.grid(alpha=0.2)
    fig.text(
        0.5,
        -0.02,
        "Anomalies use an expanding calendar-month climatology estimated only through each selected origin; "
        "future target observations never enter the climatology or filter.",
        ha="center",
        va="top",
        fontsize=8,
    )
    save_figure(fig, output_path, dpi)
