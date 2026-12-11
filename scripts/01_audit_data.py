"""Phase 1: audit real observations and write the aligned analysis table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enso_ro.io import (  # noqa: E402
    build_observations,
    expanding_anomalies,
    lag_cross_correlation,
    load_config,
    load_ersst_nino34,
    save_observations,
    summary_statistics,
    validate_cpc_against_ersst,
    validate_wwv_baseline,
)


def _markdown_table(rows: list[dict]) -> str:
    columns = list(rows[0])
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def _relative_output(path: Path, root: Path) -> str:
    """Format output paths relative to the repository with POSIX separators."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"external/{path.name}"


def _signed_lag_peak(table: pd.DataFrame, *, positive: bool) -> dict:
    """Select the drain (positive lag) or recharge (negative lag) extremum."""
    selected = table.loc[table["lag_months"] > 0] if positive else table.loc[table["lag_months"] < 0]
    if selected.empty:
        raise ValueError("Audit lag range must include both positive and negative lags")
    row = selected.loc[selected["correlation"].idxmin() if positive else selected["correlation"].idxmax()]
    return {"lag_months": int(row["lag_months"]), "correlation": float(row["correlation"])}


def _fraction_summary(frame: pd.DataFrame, column: str) -> dict:
    return {
        "min": float(frame[column].min()),
        "median": float(frame[column].median()),
        "max": float(frame[column].max()),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", help="Override the configured observation directory")
    args = parser.parse_args()

    config = load_config(args.config, data_dir=args.data_dir)
    data_dir = Path(config["data_dir"])
    root = Path(config["_root"])
    output_dir = Path(config["output_dir"])
    tables_dir = output_dir / "tables"
    processed_dir = output_dir / "processed"
    tables_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_observations(config)
    frame = bundle.frame
    save_observations(bundle, processed_dir / "observations_monthly.csv")

    ersst = load_ersst_nino34(data_dir / config["paths"]["ersst"])

    d20_anomaly, _ = expanding_anomalies(
        frame["d20_m"], frame["time"], frame["time"].max()
    )
    audit_frame = frame.copy()
    audit_frame["d20_anomaly_m"] = d20_anomaly

    statistics = {
        "nino34_raw_C": summary_statistics(frame["nino34_C"]),
        "nino34_published_anomaly_C": summary_statistics(frame["nino34_anomaly_C"]),
        "d20_raw_m": summary_statistics(frame["d20_m"]),
        "d20_full_period_anomaly_m": summary_statistics(audit_frame["d20_anomaly_m"]),
        "wwv_raw_1e14m3": summary_statistics(frame["wwv_1e14m3"]),
        "wwv_published_anomaly_1e14m3": summary_statistics(frame["wwv_anomaly_1e14m3"]),
    }

    lags = range(config["audit"]["lag_months"][0], config["audit"]["lag_months"][1] + 1)
    lag_tables = {
        "d20": lag_cross_correlation(
            frame["time"], frame["nino34_anomaly_C"], audit_frame["d20_anomaly_m"], lags
        ),
        "wwv": lag_cross_correlation(
            frame["time"], frame["nino34_anomaly_C"], frame["wwv_anomaly_1e14m3"], lags
        ),
    }
    lag_domains = {
        "d20": "D20: 5S-5N, 120E-280E (full equatorial Pacific basin mean)",
        "wwv": "PMEL total WWV: 5N-5S, 120E-280E (full equatorial Pacific basin total)",
    }
    for name, table in lag_tables.items():
        table = table.assign(
            lag_definition="corr[x(t), y(t+tau)]",
            domain=lag_domains[name],
        )
        lag_tables[name] = table
        table.to_csv(
            tables_dir / f"lag_cross_correlation_{name}.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )

    cpc_validation = validate_cpc_against_ersst(
        frame[["time", "nino34_anomaly_C"]],
        ersst,
        tuple(config["audit"]["cpc_validation_baseline"]),
    )
    wwv_validation = validate_wwv_baseline(
        bundle.wwv_frame,
        tuple(config["audit"]["wwv_validation_baseline"]),
    )

    peak_lags = {
        name: float(table.loc[table["correlation"].idxmax(), "lag_months"])
        for name, table in lag_tables.items()
    }
    peak_correlations = {
        name: float(table["correlation"].max()) for name, table in lag_tables.items()
    }
    drain_peaks = {
        name: _signed_lag_peak(table, positive=True) for name, table in lag_tables.items()
    }
    recharge_peaks = {
        name: _signed_lag_peak(table, positive=False) for name, table in lag_tables.items()
    }

    metrics = {
        "coverage": {
            "start": frame["time"].min().strftime("%Y-%m-%d"),
            "end": frame["time"].max().strftime("%Y-%m-%d"),
            "months": int(len(frame)),
            "missing_primary_months": int(frame[["nino34_C", "d20_m"]].isna().any(axis=1).sum()),
        },
        "statistics": statistics,
        "cpc_ersst_validation": cpc_validation,
        "wwv_baseline_validation": wwv_validation,
        "lag_peak_months": peak_lags,
        "lag_peak_correlation": peak_correlations,
        "lag_drain_peak": drain_peaks,
        "lag_recharge_peak": recharge_peaks,
        "d20_valid_fraction": _fraction_summary(frame, "d20_valid_fraction"),
        "surfacing_fraction": _fraction_summary(frame, "surfacing_fraction"),
        "deep_truncation_fraction": _fraction_summary(frame, "deep_truncation_fraction"),
        "interpolated_fraction": _fraction_summary(frame, "interpolated_fraction"),
        "trailing_missing_fraction": _fraction_summary(frame, "trailing_missing_fraction"),
        "ocean_valid_fraction": _fraction_summary(frame, "ocean_valid_fraction"),
        "metadata": bundle.metadata,
    }
    with (output_dir / "audit_metrics.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    stat_rows = []
    labels = {
        "nino34_raw_C": "Niño-3.4 raw SST (degree_C)",
        "nino34_published_anomaly_C": "Niño-3.4 published anomaly (degree_C)",
        "d20_raw_m": "D20 raw depth (m)",
        "d20_full_period_anomaly_m": "D20 full-period anomaly (m)",
        "wwv_raw_1e14m3": "WWV raw (1e14 m3)",
        "wwv_published_anomaly_1e14m3": "WWV published anomaly (1e14 m3)",
    }
    for key, row in statistics.items():
        stat_rows.append({"variable": labels[key], **{name: f"{value:.6f}" for name, value in row.items()}})

    lag_rows = []
    for name, table in lag_tables.items():
        for row in table.itertuples(index=False):
            lag_rows.append(
                {
                    "series": name,
                    "tau_months": row.lag_months,
                    "correlation": f"{row.correlation:.6f}",
                    "n_pairs": row.n_pairs,
                }
            )

    fraction_labels = {
        "d20_valid_fraction": "Finite D20 / all grid columns",
        "ocean_valid_fraction": "Ocean (finite surface) / all grid columns",
        "surfacing_fraction": "Surface below 20 degC / ocean columns",
        "deep_truncation_fraction": "Deepest-valid truncation / ocean columns",
        "interpolated_fraction": "Interior-NaN interpolation / ocean columns",
        "trailing_missing_fraction": "Trailing-NaN columns / ocean columns",
    }
    fraction_rows = [
        {
            "fraction": fraction_labels[name],
            "min": f"{metrics[name]['min']:.6f}",
            "median": f"{metrics[name]['median']:.6f}",
            "max": f"{metrics[name]['max']:.6f}",
        }
        for name in fraction_labels
    ]

    report = f"""# Phase 1 Real-Data Audit

## Scope and provenance

- Configuration: `{config['_config_path']}`
- Data directory: `{bundle.metadata['data_dir']}` (repository-relative, or `external/<logical_name>`)
- Aligned period: {metrics['coverage']['start']} to {metrics['coverage']['end']} ({metrics['coverage']['months']} months)
- Missing primary months: {metrics['coverage']['missing_primary_months']}
- CPC SHA256: `{bundle.metadata['cpc_sha256']}`
- WWV SHA256: `{bundle.metadata['wwv_sha256']}`
- GODAS files: {bundle.metadata['godas_files']}

No synthetic data, mock arrays, temporal imputation, or forward-filling were used. The only vertical gap treatment is linear interpolation between valid GODAS levels for interior NaNs before D20 crossing detection; trailing NaNs are not extrapolated and are reported separately.

## Variables and units

| Variable | Source | Units | Treatment |
| --- | --- | --- | --- |
| T_E | CPC Niño-3.4 raw monthly SST | degree_C | Raw values retained; hindcast climatology is expanding and past-only |
| h_W | GODAS 20 degC potential-temperature depth | m | Full equatorial Pacific basin mean (120E-280E); cosine-latitude weights; finite ocean columns including D20 = 0 |
| WWV audit | PMEL total WWV, 5N-5S, 120E-80W | 1e14 m3 | Raw m3 divided by 1e14; not used as h_W |
| ERSSTv5 check | NOAA ERSSTv5 Niño-3.4 | degree_C | Independent validation of CPC anomaly units/baseline |

D20 domain: {config['d20']['lat_min']} to {config['d20']['lat_max']} latitude, {config['d20']['lon_min']} to {config['d20']['lon_max']} longitude (both longitude endpoints included), isotherm {config['d20']['isotherm_c']} degree_C. This 120E-280E domain is the full equatorial Pacific basin mean, not a western-Pacific-only h_W.
D20 is derived from GODAS potential temperature (`pottmp`, K converted to degree_C), so it is a 20 degC potential-temperature depth rather than an in-situ-temperature isotherm depth. Entirely NaN water columns are land and remain missing; finite-surface columns are ocean. A surface at or below the isotherm is assigned D20 = 0 and included in the weighted mean. Interior NaNs are linearly interpolated between valid levels; trailing NaNs are held at the deepest valid temperature only for crossing detection and are not extrapolated. If no crossing exists and the deepest valid level remains at or above the isotherm, D20 is truncated to that depth. Input temperatures outside 200-400 K are treated as missing.

{_markdown_table(fraction_rows)}

## Descriptive statistics

{_markdown_table(stat_rows)}

## Baseline validation

CPC published Niño-3.4 anomalies versus ERSSTv5 rebuilt with {config['audit']['cpc_validation_baseline'][0][:4]}-{config['audit']['cpc_validation_baseline'][1][:4]} climatology:

- n = {cpc_validation['n']}
- correlation = {cpc_validation['correlation']:.8f}
- bias = {cpc_validation['bias_C']:.8f} degree_C
- RMSE = {cpc_validation['rmse_C']:.8f} degree_C
- maximum absolute difference = {cpc_validation['max_abs_C']:.8f} degree_C

PMEL published WWV anomalies versus raw WWV rebuilt with {config['audit']['wwv_validation_baseline'][0][:4]}-{config['audit']['wwv_validation_baseline'][1][:4]} climatology:

- RMSE = {wwv_validation['rmse_1e14m3']:.10g} (1e14 m3)
- bias = {wwv_validation['bias_1e14m3']:.10g} (1e14 m3)

The published anomaly columns use fixed historical baselines and are retained only for audit. Phase 3 recomputes climatology separately at every hindcast origin using t <= t0.

## Lag cross-correlation

Definition: corr[T_E(t), h_W(t+tau)]. A negative tau therefore means h_W leads T_E; a positive tau means T_E leads h_W. The D20 series is the 120E-280E full equatorial Pacific basin mean, and the CSV files repeat this domain explicitly.

{_markdown_table(lag_rows)}

- Positive-lag drain peak (minimum correlation): D20 tau = {drain_peaks['d20']['lag_months']} months, r = {drain_peaks['d20']['correlation']:.6f}; WWV tau = {drain_peaks['wwv']['lag_months']} months, r = {drain_peaks['wwv']['correlation']:.6f}.
- Negative-lag recharge peak (maximum correlation): D20 tau = {recharge_peaks['d20']['lag_months']} months, r = {recharge_peaks['d20']['correlation']:.6f}; WWV tau = {recharge_peaks['wwv']['lag_months']} months, r = {recharge_peaks['wwv']['correlation']:.6f}.
- Overall positive-correlation peak retained for downstream summaries: D20 tau = {peak_lags['d20']:.0f} months, r = {peak_correlations['d20']:.6f}; WWV tau = {peak_lags['wwv']:.0f} months, r = {peak_correlations['wwv']:.6f}.

A basin-D20 lead over SST is consistent with upper-ocean warm-water-volume recharge. Jin (1997) h_W instead denotes western-Pacific warm-water volume/thermocline depth in the recharge-oscillator feedback. Its sign cannot be transferred automatically to this basin D20 or to PMEL total WWV: the western-Pacific thermocline/thermocline-feedback term must be checked against the sign convention in the specific h_W equation. A lead alone is not evidence that the western-Pacific h_W feedback has the same sign.

## Outputs

- `processed/observations_monthly.csv`: aligned real observations.
- `audit_metrics.json`: machine-readable audit results and hashes.
- `tables/lag_cross_correlation_d20.csv` and `tables/lag_cross_correlation_wwv.csv`.
"""
    (output_dir / "audit_report.md").write_text(report, encoding="utf-8", newline="\n")

    print("PHASE1_AUDIT")
    print(f"data_dir={bundle.metadata['data_dir']}")
    print(f"coverage={metrics['coverage']['start']}..{metrics['coverage']['end']} months={metrics['coverage']['months']}")
    print(f"missing_primary_months={metrics['coverage']['missing_primary_months']}")
    print(f"d20_valid_fraction_min={metrics['d20_valid_fraction']['min']:.8f}")
    print(f"d20_valid_fraction_median={metrics['d20_valid_fraction']['median']:.8f}")
    print(f"ocean_valid_fraction_min={metrics['ocean_valid_fraction']['min']:.8f}")
    print(f"ocean_valid_fraction_median={metrics['ocean_valid_fraction']['median']:.8f}")
    print(f"surfacing_fraction_median={metrics['surfacing_fraction']['median']:.8f}")
    print(f"deep_truncation_fraction_median={metrics['deep_truncation_fraction']['median']:.8f}")
    print(f"interpolated_fraction_median={metrics['interpolated_fraction']['median']:.8f}")
    print(f"trailing_missing_fraction_median={metrics['trailing_missing_fraction']['median']:.8f}")
    print(f"cpc_ersst_r={cpc_validation['correlation']:.8f}")
    print(f"cpc_ersst_rmse_C={cpc_validation['rmse_C']:.8f}")
    print(f"wwv_baseline_rmse_1e14m3={wwv_validation['rmse_1e14m3']:.10g}")
    print(f"d20_drain_peak_lag_months={drain_peaks['d20']['lag_months']}")
    print(f"d20_drain_peak_correlation={drain_peaks['d20']['correlation']:.8f}")
    print(f"d20_recharge_peak_lag_months={recharge_peaks['d20']['lag_months']}")
    print(f"d20_recharge_peak_correlation={recharge_peaks['d20']['correlation']:.8f}")
    print(f"wwv_drain_peak_lag_months={drain_peaks['wwv']['lag_months']}")
    print(f"wwv_drain_peak_correlation={drain_peaks['wwv']['correlation']:.8f}")
    print(f"wwv_recharge_peak_lag_months={recharge_peaks['wwv']['lag_months']}")
    print(f"wwv_recharge_peak_correlation={recharge_peaks['wwv']['correlation']:.8f}")
    print(f"wrote={_relative_output(output_dir / 'audit_report.md', root)}")


if __name__ == "__main__":
    main()
