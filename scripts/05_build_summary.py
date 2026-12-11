"""Build results/SUMMARY.md directly from executed pipeline outputs.

No verification statistic is substituted with a historical value. Missing
Phase-2/3/4 fields are reported as unavailable.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enso_ro.io import load_config  # noqa: E402

COMPARISON_LEADS = (3, 6, 9, 12)
PAIRED_BASELINES = (("M3", "sst"), ("AR1", "none"), ("Persistence", "none"))
REGIMES = ("CP", "EP", "LaNina", "neutral")


def _relative_posix(path: str | Path, root: str | Path = ROOT) -> str:
    """Return a portable repository-relative path with POSIX separators."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(root) / candidate
    try:
        return candidate.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(candidate.resolve(), Path(root).resolve())).as_posix()
        except ValueError:  # Different Windows drives cannot be made relative.
            return f"external/{candidate.name or 'output'}"


def _fmt(value: object, digits: int = 4) -> str:
    """Format a finite number, explicitly marking missing/non-finite values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.{digits}f}" if math.isfinite(number) else "NA"


def _fmt_p(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.3g}" if math.isfinite(number) else "NA"


def _int(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return str(int(number)) if math.isfinite(number) else "NA"


def _get(row: pd.Series, column: str, default: object = float("nan")) -> object:
    return row[column] if column in row.index else default


def _require_columns(frame: pd.DataFrame, columns: set[str], source: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} lacks required columns: {sorted(missing)}")


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_table(
    tables_dir: Path,
    diagnostics: dict,
    filename: str,
    diagnostics_key: str,
    required: set[str],
) -> pd.DataFrame:
    """Prefer the executed CSV; support Phase-4 JSON records as a fallback."""
    path = tables_dir / filename
    if path.is_file():
        frame = pd.read_csv(path, encoding="utf-8")
        source = _relative_posix(path)
    elif diagnostics.get(diagnostics_key) is not None:
        frame = pd.DataFrame(diagnostics[diagnostics_key])
        source = f"diagnostics.json:{diagnostics_key}"
    else:
        raise FileNotFoundError(
            f"Missing {_relative_posix(path)} and diagnostics.json:{diagnostics_key}; "
            "run scripts/02_fit_ro.py, scripts/03_run_hindcast.py and "
            "scripts/04_diagnostics.py before building the summary."
        )
    _require_columns(frame, required, source)
    return frame


def _one_row(frame: pd.DataFrame, source: str) -> pd.Series:
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one row in {source}, found {len(frame)}")
    return frame.iloc[0]


def _normalise_parameter_bootstrap(bootstrap: pd.DataFrame) -> pd.DataFrame:
    """Accept both the quantity-aware schema and the legacy parameter schema."""
    frame = bootstrap.copy()
    if "quantity_type" not in frame:
        frame["quantity_type"] = "parameter"
    if "quantity" not in frame:
        if "parameter" not in frame:
            raise ValueError("Parameter bootstrap lacks both quantity and parameter columns")
        frame["quantity"] = frame["parameter"]
    if "estimator" not in frame:
        frame["estimator"] = "ols"
    frame["quantity_type"] = frame["quantity_type"].fillna("parameter")
    if "parameter" in frame:
        frame["quantity"] = frame["quantity"].fillna(frame["parameter"])
    return frame


def _normalise_paired_bootstrap(paired: pd.DataFrame) -> pd.DataFrame:
    """Normalise Phase-3/4 comparisons without inventing absent CRPS results."""
    frame = paired.copy()
    frame["candidate_model"] = frame.get("candidate_model", frame.get("model", "M3"))
    frame["candidate_observation_mode"] = frame.get(
        "candidate_observation_mode", frame.get("observation_mode", "joint")
    )
    baseline_model = frame.get("baseline", frame.get("reference_model"))
    if baseline_model is None:
        raise ValueError("Paired bootstrap lacks baseline/reference_model")
    frame["baseline"] = baseline_model
    frame["baseline_observation_mode"] = frame.get(
        "baseline_observation_mode", frame.get("reference_observation_mode", "none")
    )
    if "metric" not in frame:
        # The older diagnostics fallback contains RMSE but no CRPS comparison.
        rmse = frame.get("mean_rmse_difference_C", frame.get("delta"))
        rows = []
        for metric in ("delta_rmse_C", "delta_crps_C"):
            part = frame.copy()
            part["metric"] = metric
            part["delta"] = rmse if metric == "delta_rmse_C" else float("nan")
            if metric == "delta_crps_C":
                for column in ("ci95_lower", "ci95_upper", "p_value", "sign_probability"):
                    if column in part:
                        part[column] = float("nan")
            rows.append(part)
        frame = pd.concat(rows, ignore_index=True)
    elif "delta" not in frame:
        frame["delta"] = frame.get("mean_rmse_difference_C")
    return frame


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _parameter_table(parameters: pd.DataFrame) -> str:
    header = [
        "Model", "Estimator", "R/R0", "F1", "F2", "epsilon", "b", "c",
        "Rc", "Rs", "Continuous damping (month^-1)", "Period (months)",
        "Max Floquet multiplier", "Subharmonic flip", "BIC",
    ]
    rows = []
    for _, row in parameters.iterrows():
        growth = _get(row, "R0" if row["model"] == "M3" else "R")
        flip = _get(row, "subharmonic_flip", None)
        flip_text = "NA" if flip is None or pd.isna(flip) else str(bool(flip))
        rows.append([
            str(row["model"]), str(row["estimator"]), _fmt(growth), _fmt(_get(row, "F1")),
            _fmt(_get(row, "F2")), _fmt(_get(row, "epsilon")), _fmt(_get(row, "b")),
            _fmt(_get(row, "c")), _fmt(_get(row, "Rc")), _fmt(_get(row, "Rs")),
            _fmt(_get(row, "growth_rate_per_month")),
            _fmt(_get(row, "natural_period_months")),
            _fmt(_get(row, "floquet_max_multiplier")),
            flip_text, _fmt(_get(row, "bic"), 3),
        ])
    return _markdown_table(header, rows)


def _parameter_ci_table(bootstrap: pd.DataFrame) -> str:
    header = ["Model", "Estimator", "Quantity type", "Quantity", "Estimate", "Bootstrap 95% CI"]
    rows = []
    for _, row in bootstrap.iterrows():
        rows.append([
            str(row["model"]), str(row["estimator"]), str(row["quantity_type"]),
            str(row["quantity"]), _fmt(row["estimate"], 6),
            f"[{_fmt(row['ci95_lower'], 6)}, {_fmt(row['ci95_upper'], 6)}]",
        ])
    return _markdown_table(header, rows)


def _skill_table(skill: pd.DataFrame) -> str:
    models = ("M1", "M2", "M3")
    header = [
        "Lead", "M1 joint RMSE", "M2 joint RMSE", "M3 joint RMSE",
        "M1 SST RMSE", "M2 SST RMSE", "M3 SST RMSE", "Persistence", "AR(1)",
        "Climatology", "M3 joint CRPS", "M3 joint ACC",
    ]
    rows = []
    leads = sorted(int(value) for value in skill["lead"].dropna().unique())
    for lead in leads:
        values = [str(lead)]
        for mode in ("joint", "sst"):
            for model in models:
                selected = skill[
                    (skill["lead"] == lead) & (skill["model"] == model)
                    & (skill["observation_mode"] == mode)
                ]
                values.append(_fmt(selected.iloc[0]["rmse_C"]) if len(selected) else "NA")
        for model in ("Persistence", "AR1", "Climatology"):
            selected = skill[(skill["lead"] == lead) & (skill["model"] == model)]
            values.append(_fmt(selected.iloc[0]["rmse_C"]) if len(selected) else "NA")
        selected = skill[
            (skill["lead"] == lead) & (skill["model"] == "M3")
            & (skill["observation_mode"] == "joint")
        ]
        if len(selected):
            values.extend([_fmt(selected.iloc[0].get("crps_C")), _fmt(selected.iloc[0].get("acc"))])
        else:
            values.extend(["NA", "NA"])
        rows.append(values)
    return _markdown_table(header, rows)


def _paired_table(paired: pd.DataFrame) -> str:
    header = [
        "Lead", "Baseline", "n", "ΔRMSE (°C)", "ΔRMSE 95% CI", "p",
        "ΔCRPS (°C)", "ΔCRPS 95% CI", "p",
    ]
    rows = []
    for lead in COMPARISON_LEADS:
        for baseline, mode in PAIRED_BASELINES:
            selected = paired[
                (paired["lead"] == lead)
                & (paired["candidate_model"] == "M3")
                & (paired["candidate_observation_mode"] == "joint")
                & (paired["baseline"] == baseline)
                & (paired["baseline_observation_mode"] == mode)
            ]
            values = [str(lead), f"{baseline}/{mode}"]
            metric_cells = []
            for metric in ("delta_rmse_C", "delta_crps_C"):
                metric_rows = selected[selected["metric"] == metric]
                if len(metric_rows):
                    row = metric_rows.iloc[0]
                    metric_cells.extend([
                        _fmt(row.get("delta")),
                        f"[{_fmt(row.get('ci95_lower'))}, {_fmt(row.get('ci95_upper'))}]",
                        _fmt_p(row.get("p_value")),
                    ])
                else:
                    metric_cells.extend(["NA", "[NA, NA]", "NA"])
            if len(selected):
                values.append(_int(selected.iloc[0].get("n", selected.iloc[0].get("n_origins"))))
            else:
                values.append("NA")
            rows.append([*values, *metric_cells])
    return _markdown_table(header, rows)


def _calibration_table(calibration: pd.DataFrame) -> str:
    header = [
        "Model/mode", "Lead", "n", "Spread-skill ratio", "Spread-error correlation",
        "90% coverage", "Mean 90% width (°C)",
    ]
    rows = []
    for model in ("M1", "M2", "M3"):
        for mode in ("joint", "sst"):
            for lead in (1, *COMPARISON_LEADS):
                selected = calibration[
                    (calibration["model"] == model)
                    & (calibration["observation_mode"] == mode)
                    & (calibration["lead"] == lead)
                ]
                if not len(selected):
                    continue
                row = selected.iloc[0]
                rows.append([
                    f"{model}/{mode}", str(lead), _int(row.get("n")),
                    _fmt(row.get("spread_skill_ratio"), 3),
                    _fmt(row.get("spread_skill_correlation"), 3),
                    _fmt(row.get("coverage_90"), 3),
                    _fmt(row.get("mean_interval_width_90_C", row.get("interval_width_90")), 3),
                ])
    return _markdown_table(header, rows)


def _event_table(events: pd.DataFrame) -> str:
    header = [
        "Event", "Peak month", "Peak Niño-3.4 (°C)", "Niño-3 (°C)",
        "Niño-4 (°C)", "Character",
    ]
    rows = []
    for _, row in events.iterrows():
        rows.append([
            str(row["event"]), str(row["peak_month"]),
            _fmt(_get(row, "peak_nino34_anomaly_C"), 3),
            _fmt(_get(row, "peak_nino3_anomaly_C"), 3),
            _fmt(_get(row, "peak_nino4_anomaly_C"), 3), str(row["character"]),
        ])
    return _markdown_table(header, rows)


def _event_polarity_text(events: pd.DataFrame) -> str:
    counts = Counter(str(value) for value in events["character"].dropna())
    if not counts:
        return "No executed pre-specified event peaks are recorded."
    labels = {"LaNina": "La Niña", "EP": "EP", "CP": "CP", "neutral": "neutral"}
    parts = [f"{labels.get(key, key)} = {count}" for key, count in sorted(counts.items())]
    return (
        f"Across {len(events)} executed pre-specified event peaks, the observed polarity "
        f"counts are {', '.join(parts)}. The CP/EP/La Niña comparison therefore uses "
        "the full target-month regime table rather than the event list alone."
    )


def _regime_table(cp_ep: pd.DataFrame) -> tuple[str, str]:
    header = [
        "Model/mode", "CP n", "CP ACC", "CP RMSE (°C)", "EP n", "EP ACC",
        "EP RMSE (°C)", "La Niña n", "La Niña ACC", "La Niña RMSE (°C)",
        "Neutral n", "Neutral ACC", "Neutral RMSE (°C)",
    ]
    rows = []
    conditional_acc = []
    model_modes = [
        (model, mode) for mode in ("joint", "sst") for model in ("M1", "M2", "M3")
    ] + [(model, "none") for model in ("Persistence", "AR1", "Climatology")]
    subset = cp_ep[cp_ep["lead"] == 12]
    for model, mode in model_modes:
        if not ((subset["model"] == model) & (subset["observation_mode"] == mode)).any():
            continue
        values = [f"{model}/{mode}"]
        for regime in REGIMES:
            selected = subset[
                (subset["model"] == model) & (subset["observation_mode"] == mode)
                & (subset["regime"] == regime)
            ]
            if len(selected):
                row = selected.iloc[0]
                acc = float(row["acc"])
                if regime != "neutral" and math.isfinite(acc):
                    conditional_acc.append(acc)
                values.extend([_int(row["n"]), _fmt(acc), _fmt(row["rmse_C"])])
            else:
                values.extend(["NA", "NA", "NA"])
        rows.append(values)
    if conditional_acc:
        span = (
            f"The finite lead-12 conditional ACC values for CP, EP and La Niña in this "
            f"table span [{min(conditional_acc):.3f}, {max(conditional_acc):.3f}]."
        )
    else:
        span = "No finite lead-12 CP/EP/La Niña conditional ACC values are available."
    return _markdown_table(header, rows), span


def _variance_tables(variance: pd.DataFrame) -> tuple[str, str]:
    forward_ols = variance[
        (variance["scheme"] == "forward") & (variance["estimator"] == "ols")
        & variance["model"].isin(["M1", "M2", "M3"])
    ]
    tests = forward_ols[forward_ols["temperature_bin"] == "all"]
    header = [
        "Model", "Variable", "n", "Residual variance", "Levene/Brown-Forsythe statistic",
        "Levene/Brown-Forsythe p",
    ]
    rows = []
    for _, row in tests.iterrows():
        statistic = _get(row, "brown_forsythe_stat", _get(row, "levene_stat"))
        p_value = _get(row, "brown_forsythe_p", _get(row, "levene_p"))
        rows.append([
            str(row["model"]), str(row["variable"]), _int(row["n"]),
            _fmt(_get(row, "residual_variance")), _fmt(statistic), _fmt_p(p_value),
        ])
    quartiles = forward_ols[forward_ols["temperature_bin"].isin(["Q1", "Q2", "Q3", "Q4"])]
    q_header = ["Model", "Q1 Var(T)", "Q2 Var(T)", "Q3 Var(T)", "Q4 Var(T)"]
    q_rows = []
    for model in ("M1", "M2", "M3"):
        values = [model]
        for quartile in ("Q1", "Q2", "Q3", "Q4"):
            selected = quartiles[
                (quartiles["model"] == model) & (quartiles["temperature_bin"] == quartile)
            ]
            values.append(_fmt(selected.iloc[0]["residual_T_variance"]) if len(selected) else "NA")
        q_rows.append(values)
    return _markdown_table(header, rows), _markdown_table(q_header, q_rows)


def _event_sample_text(events: pd.DataFrame, event_skill: pd.DataFrame) -> str:
    selected_event = events[events["event"].astype(str) == "1997_98"]
    if selected_event.empty:
        return "The 1997_98 event is not present in the executed event table."
    event = selected_event.iloc[0]
    selected_skill = event_skill[
        (event_skill["event"].astype(str) == "1997_98") & (event_skill["model"] == "M3")
        & (event_skill["observation_mode"] == "joint") & (event_skill["lead"] == 12)
    ]
    n_text = _int(selected_skill.iloc[0]["n"]) if len(selected_skill) else "NA"
    try:
        start = pd.Period(str(event["start"]), freq="M")
        end = pd.Period(str(event["end"]), freq="M")
        months = end.ordinal - start.ordinal + 1
        window = f"{start} to {end} ({months} months)"
    except (TypeError, ValueError):
        window = f"{event['start']} to {event['end']}"
    return (
        f"For 1997_98, the lead-12 M3/joint event entry has n = {n_text} over {window}. "
        "This n counts monthly target cases, not independent event realizations or years. "
        "Neighbouring monthly forecasts have overlapping information and serially dependent "
        "errors, so the event ACC is descriptive; the aggregate paired block bootstrap above "
        "resamples chronological blocks rather than treating these rows as independent."
    )


def _lag_text(audit: dict) -> str:
    parts = []
    drain_parts = []
    recharge_parts = []
    for key, label in (("d20", "D20"), ("wwv", "WWV")):
        lag = float(audit["lag_peak_months"][key])
        correlation = _fmt(audit["lag_peak_correlation"][key], 6)
        if lag < 0:
            relation = f"{label} leads SST by {-lag:.0f} months"
        elif lag > 0:
            relation = f"{label} lags SST by {lag:.0f} months"
        else:
            relation = f"{label} and SST peak simultaneously"
        parts.append(f"{label}: tau = {lag:+.0f} months, r = {correlation} ({relation})")
        drain = audit["lag_drain_peak"][key]
        recharge = audit["lag_recharge_peak"][key]
        drain_parts.append(
            f"{label}: tau = {int(drain['lag_months']):+d} months, r = {_fmt(drain['correlation'], 6)}"
        )
        recharge_parts.append(
            f"{label}: tau = {int(recharge['lag_months']):+d} months, r = {_fmt(recharge['correlation'], 6)}"
        )
    return (
        "Under corr[T(t), X(t+tau)], the observed positive-correlation peaks are "
        + "; ".join(parts)
        + ". The positive-lag drainage minima are "
        + "; ".join(drain_parts)
        + ". The negative-lag recharge maxima are "
        + "; ".join(recharge_parts)
        + ". These basin-mean lead times are reported as estimated; they are not imposed to match the canonical recharge-oscillator lead."
    )


def render_summary(
    config: dict,
    output_dir: Path,
    audit: dict,
    phase2: dict,
    hindcast: dict,
    diagnostics: dict,
    tables: dict[str, pd.DataFrame],
) -> str:
    """Render the report exclusively from supplied execution artifacts."""
    parameters = tables["phase2_parameters"]
    bootstrap = _normalise_parameter_bootstrap(tables["phase2_bootstrap_ci"])
    skill = tables["skill_by_lead"]
    residual = tables["residual_diagnostics"]
    wind = tables["wind_burst_diagnostics"]
    events = tables["event_summary"]
    event_skill = tables["event_skill"]
    cp_ep = tables["cp_ep_skill"]
    spb = tables["spring_predictability_barrier"]
    variance = tables["state_dependent_variance"]
    paired = _normalise_paired_bootstrap(tables["paired_block_bootstrap"])
    calibration = tables["calibration_audit"]

    _require_columns(parameters, {"model", "scheme", "estimator", "bic"}, "phase2_parameters")
    forward = parameters[parameters["scheme"] == "forward"].copy()
    if forward.empty:
        raise ValueError("No forward-scheme parameter rows are available")
    best_bic = forward.loc[forward["bic"].idxmin()]
    ci_subset = bootstrap[
        (bootstrap["scheme"] == "forward")
        & bootstrap["model"].isin(["M1", "M2", "M3"])
        & (bootstrap["quantity_type"] == "parameter")
    ]
    lead12 = skill[skill["lead"] == 12].sort_values("rmse_C")
    if lead12.empty:
        raise ValueError("No lead-12 verification rows are available")
    persistence_rows = lead12[lead12["model"] == "Persistence"]
    persistence12 = _one_row(persistence_rows, "lead-12 Persistence")
    best12 = lead12.iloc[0]
    m1_residual = _one_row(
        residual[
            (residual["model"] == "M1") & (residual["scheme"] == "forward")
            & (residual["estimator"] == "ols") & (residual["variable"] == "T")
        ],
        "M1 forward OLS temperature residual",
    )
    wwb = _one_row(wind[wind["regime"] == "wwb"], "WWB diagnostics")
    non_wwb = _one_row(wind[wind["regime"] == "non_wwb"], "non-WWB diagnostics")
    wind_corr = _one_row(wind[wind["regime"] == "correlation"], "wind/residual correlation")
    worst_spb = spb[spb["acc_rank"] == 1]
    spb_text = "; ".join(
        f"{row['model']}/{row['observation_mode']}: month {_int(row['start_month'])} "
        f"(mean ACC {_fmt(row['mean_acc'], 3)})"
        for _, row in worst_spb.iterrows()
    ) or "Not recorded."
    polarity_text = _event_polarity_text(events)
    regime_table, acc_span = _regime_table(cp_ep)
    variance_tests, variance_quartiles = _variance_tables(variance)
    event_sample_text = _event_sample_text(events, event_skill)

    wind_correlation = _get(
        wind_corr, "wind_residual_correlation", _get(wind_corr, "wind_anomaly_mean_N_m2")
    )
    wind_p_value = _get(wind_corr, "wind_residual_p_value")
    wind_ci_lower = _get(wind_corr, "wind_residual_correlation_ci95_lower")
    wind_ci_upper = _get(wind_corr, "wind_residual_correlation_ci95_upper")
    overlap_start = _get(wind_corr, "overlap_start", "NA")
    overlap_end = _get(wind_corr, "overlap_end", "NA")
    wind_tau_mean = _get(wind_corr, "wind_climatology_tau_x_mean_N_m2")
    wind_coverage_end = _get(wind_corr, "wind_coverage_end", "NA")
    wind_block_length = int(config["model"]["bootstrap_block_months"])

    pytest_log = output_dir / "pytest_terminal.log"
    test_text = "Not recorded."
    if pytest_log.is_file():
        lines = pytest_log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if lines:
            test_text = lines[-1]

    estimation = phase2.get("estimation_sample", {})
    estimation_text = ""
    if estimation:
        estimation_text = (
            f"- Descriptive full-period estimation sample: {estimation.get('start', 'NA')} to "
            f"{estimation.get('end', 'NA')} ({estimation.get('months', 'NA')} months). "
            "This full-period fit is not used as a hindcast training sample.\n"
        )

    root = Path(config.get("_root", ROOT))
    config_path = _relative_posix(config.get("_config_path", "configs/default.yaml"), root)
    d20_config = config.get("d20", {})
    d20_domain = (
        f"{_fmt(d20_config.get('lat_min'))} to {_fmt(d20_config.get('lat_max'))} latitude and "
        f"{_fmt(d20_config.get('lon_min'))} to {_fmt(d20_config.get('lon_max'))} longitude"
    )
    initial_months = hindcast.get("initial_train_months", config["model"].get("initial_train_months"))
    if initial_months is not None:
        try:
            tuning_end = pd.Period(str(audit["coverage"]["start"]), freq="M") + int(initial_months) - 1
            tuning_text = (
                f"Observation-noise multipliers are tuned only inside the initial training "
                f"period {audit['coverage']['start']} to {tuning_end}, using mean Fair CRPS "
                "over leads 1-6."
            )
        except (TypeError, ValueError):
            tuning_text = (
                "Observation-noise multipliers are tuned only inside the initial training "
                "period using mean Fair CRPS over leads 1-6."
            )
    else:
        tuning_text = (
            "Observation-noise multipliers are tuned only inside the initial training "
            "period using mean Fair CRPS over leads 1-6."
        )
    boundary_hits = [
        (name, value)
        for name, value in hindcast.get("covariance_tuning", {}).items()
        if isinstance(value, dict) and value.get("boundary_hit")
    ]
    if boundary_hits:
        boundary_text = "; ".join(
            f"{name}={value.get('multiplier')} ({value.get('boundary_side', 'boundary')})"
            for name, value in boundary_hits
        )
        tuning_text += (
            f" Search-grid boundary hits: {boundary_text}. A lower-bound hit means the "
            "configured grid cannot reduce observation noise further; it is not evidence "
            "that zero observation noise is physically valid."
        )
    else:
        tuning_text += " No selected multiplier lies on the search-grid boundary."
    summary = f"""# ENSO Recharge–Oscillator Real-Data Summary

## 1. Data, state definition and leakage controls

- Aligned real observations: {audit['coverage']['start']} to {audit['coverage']['end']}, {audit['coverage']['months']} months, {audit['coverage']['missing_primary_months']} missing primary months.
{estimation_text}- (T_E): CPC Niño-3.4 monthly SST anomaly, degree_C.
- (h_W): GODAS 20 degC **potential-temperature** depth (D20), m, cosine-latitude-weighted over the **full equatorial Pacific basin** (configured domain: {d20_domain}). This basin-mean D20 is **not** the western-Pacific warm-water-volume depth h_W used by Jin (1997); its anomalies and coefficients must not be interpreted as a direct replication of that western-domain quantity.
- Sign correspondence: positive D20 anomaly means a deeper 20 degC depth (a thicker upper warm-water layer in the RO interpretation); negative D20 means shallower. The implemented equations use dT/dt = R T + F1 h + ... and dh/dt = -F2 T - epsilon h (with the corresponding M2/M3 terms), so positive F1 makes deeper D20 promote warming and positive T discharges D20. Jin (1997) h_W is a western-Pacific warm-water-volume/thermocline state; its sign must be checked against that paper's specific equation and cannot be transferred automatically to this basin-mean D20.
- D20 valid-grid fraction: min {_fmt(audit['d20_valid_fraction']['min'])}, median {_fmt(audit['d20_valid_fraction']['median'])}; ocean fraction: min {_fmt(audit['ocean_valid_fraction']['min'])}, median {_fmt(audit['ocean_valid_fraction']['median'])}; surfacing fraction: min {_fmt(audit['surfacing_fraction']['min'])}, median {_fmt(audit['surfacing_fraction']['median'])}, max {_fmt(audit['surfacing_fraction']['max'])}; deep-truncation fraction: median {_fmt(audit['deep_truncation_fraction']['median'])}; interior-interpolation fraction: median {_fmt(audit['interpolated_fraction']['median'])}; trailing-missing fraction: median {_fmt(audit['trailing_missing_fraction']['median'])}.
- CPC anomaly validation against ERSSTv5: r = {_fmt(audit['cpc_ersst_validation']['correlation'], 6)}, RMSE = {_fmt(audit['cpc_ersst_validation']['rmse_C'], 6)} degree_C.
- WWV is retained only as an audit variable, not as h_W or as a substitute for basin-mean D20.
- Hindcast origins: {hindcast['first_origin']} to {hindcast['last_origin']}; {hindcast['origins']} origins and {hindcast['forecast_rows']} forecast rows.
- Every origin refits climatology, RO coefficients, process covariance and filter state using only t <= t0. {tuning_text}
- No detrending is applied; anomaly construction uses calendar-month climatology removal only.
- SST-only filtering initializes h_W from a zero-anomaly prior; joint filtering initializes both states from real CPC SST and GODAS D20.
- These are retrospective revised-data hindcasts. Real-time CPC/GODAS release vintages are not available locally, so operational vintage leakage cannot be excluded.

No synthetic observations or temporal imputation were used. The only vertical gap treatment is linear interpolation between valid GODAS levels for interior NaNs before D20 crossing detection; trailing NaNs are not extrapolated and missing months are never filled. Ensemble members are model-uncertainty realizations and are always verified against real observations.

## 2. Audit and physical phase relationship

{_lag_text(audit)}

## 3. Empirical model estimation

Forward-difference OLS and unconstrained Gaussian MLE (iterative SUR with profiled covariance) are shown together. All forward fits identify discrete monthly Euler maps, and propagation/filtering use those same maps. Continuous-equivalent damping and period come from the matrix logarithm of the one-month map (M1/M2) or the 12-month Euler monodromy/Floquet calculation (M3); they are not read off the forward-Euler diagonal.

{_parameter_table(forward)}

**Centered-difference limitation.** For a stationary stochastic linear system, centered-difference OLS diagonal damping is asymptotically inconsistent and its residuals are MA(1), not white noise. Centered fits are retained only as a discretization sensitivity check in `tables/phase2_parameters.csv`; their likelihoods and intervals are not compared with forward fits and are not used for the main white-noise tests.

The lowest BIC **among forward-scheme fits only** is {best_bic['model']} / {best_bic['estimator']} (BIC = {_fmt(best_bic['bic'], 3)}). This is an in-sample descriptive result, not evidence of out-of-sample superiority.

### Moving-block bootstrap 95% intervals

Block length = {config['model']['bootstrap_block_months']} months; replicates = {config['model']['bootstrap_replicates']}. Parameter intervals below are shown separately for OLS and MLE. Non-circular chronological blocks are used. Eigen-diagnostic intervals are retained in `tables/phase2_bootstrap_ci.csv`; centered-fit intervals remain sensitivity-only.

{_parameter_ci_table(ci_subset)}

## 4. Strict out-of-sample hindcast skill

RMSE and Fair CRPS are in degree_C. Joint = SST+D20 assimilation; SST = SST-only assimilation. ACC is the centred Pearson anomaly correlation computed by the verification code; the WMO non-centred ACC is retained as `acc_wmo` in the skill tables.

{_skill_table(skill)}

At lead 12, the best RMSE is {best12['model']}/{best12['observation_mode']} = {_fmt(best12['rmse_C'])} degree_C, compared with persistence = {_fmt(persistence12['rmse_C'])} degree_C. Full ACC, RMSE, CRPS and calibration fields by lead and calendar month are in `tables/skill_by_lead.csv`, `tables/skill_by_start_month.csv` and `tables/skill_by_lead_start_month.csv`.

### Paired moving-block bootstrap: M3/joint versus alternatives

Differences are candidate (M3/joint) minus baseline; **negative ΔRMSE or ΔCRPS favours M3/joint**. Comparisons are paired on origin/target and resampled in chronological blocks, preserving temporal dependence. Percentile 95% intervals and two-sided p-values are the executed Phase-3/4 outputs; NA means that metric was not recorded, not zero.

{_paired_table(paired)}

### Ensemble calibration audit

Spread-skill ratio is the root-mean-square ensemble standard deviation divided by RMSE (Fortin et al., 2014); a value near one indicates nominal spread, not proof of calibration. The spread-error correlation is reported when available. Coverage is for the central 90% ensemble interval (5th–95th percentiles), so its nominal target is 0.90. Deterministic baselines have undefined spread-skill ratio and coverage and are excluded from this model-ensemble table.

{_calibration_table(calibration)}

## 5. Failure modes and event diagnostics

- M1 forward SST-tendency residual: Shapiro–Wilk p = {_fmt_p(m1_residual['shapiro_p'])}, excess kurtosis = {_fmt(m1_residual['excess_kurtosis'])}, Ljung–Box lag-12 p = {_fmt_p(m1_residual['ljung_box_lag12_p'])}.
- WWB months (wind-stress anomaly > 0.01 N/m² in the diagnostic's sign convention): n = {_int(wwb['n'])}, absolute residual mean = {_fmt(wwb['residual_abs_mean_C_per_month'])} degree_C/month, excess kurtosis = {_fmt(wwb['residual_excess_kurtosis'])}.
- Non-WWB months: n = {_int(non_wwb['n'])}, absolute residual mean = {_fmt(non_wwb['residual_abs_mean_C_per_month'])} degree_C/month, excess kurtosis = {_fmt(non_wwb['residual_excess_kurtosis'])}.
- Wind-anomaly/SST-tendency-residual Pearson correlation = {_fmt(wind_correlation)}, non-circular {wind_block_length}-month block-bootstrap 95% CI = [{_fmt(wind_ci_lower)}, {_fmt(wind_ci_upper)}], p = {_fmt_p(wind_p_value)}, using the executed overlap {overlap_start} to {overlap_end} (n = {_int(wind_corr['n'])}).
- Wind sign convention: NCEP `uflx` is converted to the eastward atmospheric-to-ocean stress tau_x = -uflx. The climatological tau_x is negative (westward trade winds); a positive tau_x anomaly is an eastward/westerly wind burst and defines WWB. Executed climatological tau_x mean = {_fmt(wind_tau_mean, 6)} N/m².
- NCEP wind-field coverage ends at {wind_coverage_end}; 2026-03 through 2026-10 are outside the wind archive and are not used for WWB or wind-correlation diagnostics.
- Worst mean-ACC start months over leads 3–12: {spb_text}.

{_event_table(events)}

### State-dependent residual variance

Forward OLS residual variance is compared across observed temperature quartiles. Levene with `center='median'` is the Brown–Forsythe test; its statistic and p-value test equality of residual variance, not equality of means. Centered fits are excluded because their MA(1) overlap violates this white-noise interpretation.

{variance_tests}

Temperature-quartile residual T variances (degree_C/month squared):

{variance_quartiles}

### CP/EP/La Niña target-regime skill at lead 12

Regimes use the observed target-month published Niño-3/4 anomalies: CP when Niño-4 > Niño-3 and Niño-3.4 >= 0.5 degree_C; EP when Niño-3 >= Niño-4 and Niño-3.4 >= 0.5 degree_C; La Niña when Niño-3.4 <= -0.5 degree_C; otherwise neutral.

{regime_table}

**Conditional-ACC range restriction.** Each ACC above is Pearson correlation after selecting a target-month regime and subtracting that subset's own observed and forecast means. Conditioning on observed warm/cold extremes restricts the ranges and changes the covariance/variance denominators relative to the full sample; with the displayed finite n this can attenuate or destabilize magnitudes and even change signs. These conditional ACCs are therefore descriptive, are not directly comparable with unconditional ACC, and no range-restriction correction has been applied. {acc_span}

{polarity_text}

{event_sample_text}

Event-specific ACC/RMSE by lead are in `tables/event_skill.csv`; no event is removed from aggregate verification.

## 6. Model limitations and next physical hypotheses

1. The two-variable RO state does not explicitly represent zonal advection, thermocline slope or off-equatorial wave activity. Basin-mean D20 is not Jin (1997)'s western-Pacific h_W, so these estimates test a related but distinct state formulation.
2. The observed D20 phase lead is reported from the executed lag audit rather than imposed from theory; basin-domain and reanalysis sensitivity should be tested.
3. Gaussian constant-Q noise remains a working assumption. The executed M1 residual excess kurtosis and the forward-fit Brown–Forsythe p-values above quantify departures from normality and constant variance; state-dependent or jump-process noise is the next hypothesis if those diagnostics support it.
4. A single cubic/quadratic nonlinearity cannot fully distinguish Central-Pacific and Eastern-Pacific events; the lead-12 conditional ACCs above and the observed event polarity counts should be interpreted with the range-restriction and small-n caveats. A two-regime or zonal-mode model is needed.
5. Seasonal modulation may improve in-sample information criteria but must be judged by the rolling hindcast and paired-bootstrap tables; phase-locking does not guarantee useful long-lead skill.
6. GODAS D20 is a 20 degC potential-temperature depth from reanalysis potential temperature, not an in-situ-temperature 20 degC isotherm; valid coverage also varies spatially. In-situ temperature/salinity or observational TAO D20 should be tested in the next assimilation study.
7. Ensemble spread-skill and 90% coverage are audited above, but a small ensemble and model-uncertainty-only members do not represent observation error, structural uncertainty or real-time data vintages.

## 7. Reproducibility

Configuration: `{config_path}`. Run from the repository root:

```bash
python scripts/01_audit_data.py --config {config_path} --data-dir /path/to/raw/data
python scripts/02_fit_ro.py --config {config_path}
python scripts/03_run_hindcast.py --config {config_path}
python scripts/04_diagnostics.py --config {config_path} --data-dir /path/to/raw/data
python scripts/05_build_summary.py --config {config_path}
python -m pytest -q
```

Latest recorded pytest result: {test_text}
"""
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    output_dir = Path(config["output_dir"])
    tables_dir = output_dir / "tables"
    root = Path(config.get("_root", ROOT))

    audit = _read_json(output_dir / "audit_metrics.json")
    phase2 = _read_json(output_dir / "phase2_fits.json")
    hindcast = _read_json(output_dir / "hindcast_metadata.json")
    diagnostics = _read_json(output_dir / "diagnostics.json")
    tables = {
        "phase2_parameters": pd.read_csv(
            tables_dir / "phase2_parameters.csv", encoding="utf-8"
        ),
        "phase2_bootstrap_ci": pd.read_csv(
            tables_dir / "phase2_bootstrap_ci.csv", encoding="utf-8"
        ),
        "skill_by_lead": pd.read_csv(tables_dir / "skill_by_lead.csv", encoding="utf-8"),
        "residual_diagnostics": pd.read_csv(
            tables_dir / "residual_diagnostics.csv", encoding="utf-8"
        ),
        "wind_burst_diagnostics": pd.read_csv(
            tables_dir / "wind_burst_diagnostics.csv", encoding="utf-8"
        ),
        "event_summary": pd.read_csv(tables_dir / "event_summary.csv", encoding="utf-8"),
        "event_skill": pd.read_csv(tables_dir / "event_skill.csv", encoding="utf-8"),
        "cp_ep_skill": pd.read_csv(tables_dir / "cp_ep_skill.csv", encoding="utf-8"),
        "spring_predictability_barrier": pd.read_csv(
            tables_dir / "spring_predictability_barrier.csv", encoding="utf-8"
        ),
        "state_dependent_variance": _read_table(
            tables_dir, diagnostics, "state_dependent_variance.csv",
            "state_dependent_variance_tests",
            {"model", "scheme", "estimator", "temperature_bin", "variable"},
        ),
        "paired_block_bootstrap": _read_table(
            tables_dir, diagnostics, "paired_block_bootstrap.csv",
            "paired_block_bootstrap", {"lead"},
        ),
        "calibration_audit": _read_table(
            tables_dir, diagnostics, "calibration_audit.csv",
            "calibration_audit", {"model", "observation_mode", "lead"},
        ),
    }
    summary = render_summary(
        config, output_dir, audit, phase2, hindcast, diagnostics, tables
    )
    summary_path = output_dir / "SUMMARY.md"
    summary_path.write_text(summary, encoding="utf-8", newline="\n")

    forward = tables["phase2_parameters"]
    forward = forward[forward["scheme"] == "forward"]
    best_bic = forward.loc[forward["bic"].idxmin()]
    lead12 = tables["skill_by_lead"]
    lead12 = lead12[lead12["lead"] == 12].sort_values("rmse_C")
    best12 = lead12.iloc[0]
    persistence12 = lead12[lead12["model"] == "Persistence"].iloc[0]
    print("PHASE5_SUMMARY")
    print(f"config={_relative_posix(config_path, root)}")
    print(f"wrote={_relative_posix(summary_path, root)}")
    print(
        f"best_forward_bic={best_bic['model']}/{best_bic['estimator']} "
        f"bic={best_bic['bic']:.6f}"
    )
    print(
        f"best_lead12={best12['model']}/{best12['observation_mode']} "
        f"rmse_C={best12['rmse_C']:.6f}"
    )
    print(f"persistence_lead12_rmse_C={persistence12['rmse_C']:.6f}")
    for name in (
        "phase2_parameters", "phase2_bootstrap_ci", "paired_block_bootstrap",
        "calibration_audit", "state_dependent_variance",
    ):
        print(f"source={_relative_posix(tables_dir / f'{name}.csv', root)}")


if __name__ == "__main__":
    main()
