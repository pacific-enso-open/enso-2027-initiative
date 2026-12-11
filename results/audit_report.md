# Phase 1 Real-Data Audit

## Scope and provenance

- Configuration: `configs/default.yaml`
- Data directory: `external/qoder_step1_data` (repository-relative, or `external/<logical_name>`)
- Aligned period: 1982-01-01 to 2026-10-01 (538 months)
- Missing primary months: 0
- CPC SHA256: `c7993d1e051d182d1f55f7f937e5b74b3bbd20e08da5cbfc74bc5351a050a6c0`
- WWV SHA256: `f24d9e2af02475a25ead49bbd70a20bf3bee1f3434a9ea7f42d583dc0cb9e3c2`
- GODAS files: 47

No synthetic data, mock arrays, temporal imputation, or forward-filling were used. The only vertical gap treatment is linear interpolation between valid GODAS levels for interior NaNs before D20 crossing detection; trailing NaNs are not extrapolated and are reported separately.

## Variables and units

| Variable | Source | Units | Treatment |
| --- | --- | --- | --- |
| T_E | CPC Niño-3.4 raw monthly SST | degree_C | Raw values retained; hindcast climatology is expanding and past-only |
| h_W | GODAS 20 degC potential-temperature depth | m | Full equatorial Pacific basin mean (120E-280E); cosine-latitude weights; finite ocean columns including D20 = 0 |
| WWV audit | PMEL total WWV, 5N-5S, 120E-80W | 1e14 m3 | Raw m3 divided by 1e14; not used as h_W |
| ERSSTv5 check | NOAA ERSSTv5 Niño-3.4 | degree_C | Independent validation of CPC anomaly units/baseline |

D20 domain: -5.0 to 5.0 latitude, 120.0 to 280.0 longitude (both longitude endpoints included), isotherm 20.0 degree_C. This 120E-280E domain is the full equatorial Pacific basin mean, not a western-Pacific-only h_W.
D20 is derived from GODAS potential temperature (`pottmp`, K converted to degree_C), so it is a 20 degC potential-temperature depth rather than an in-situ-temperature isotherm depth. Entirely NaN water columns are land and remain missing; finite-surface columns are ocean. A surface at or below the isotherm is assigned D20 = 0 and included in the weighted mean. Interior NaNs are linearly interpolated between valid levels; trailing NaNs are held at the deepest valid temperature only for crossing detection and are not extrapolated. If no crossing exists and the deepest valid level remains at or above the isotherm, D20 is truncated to that depth. Input temperatures outside 200-400 K are treated as missing.

| fraction | min | median | max |
| --- | --- | --- | --- |
| Finite D20 / all grid columns | 0.969375 | 0.969375 | 0.969375 |
| Ocean (finite surface) / all grid columns | 0.969375 | 0.969375 | 0.969375 |
| Surface below 20 degC / ocean columns | 0.000000 | 0.000000 | 0.062325 |
| Deepest-valid truncation / ocean columns | 0.000000 | 0.000000 | 0.000000 |
| Interior-NaN interpolation / ocean columns | 0.000000 | 0.000000 | 0.001289 |
| Trailing-NaN columns / ocean columns | 0.000000 | 0.000000 | 0.000860 |

## Descriptive statistics

| variable | n | missing | mean | std | skewness | excess_kurtosis | lag1_autocorrelation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Niño-3.4 raw SST (degree_C) | 538.000000 | 0.000000 | 27.064387 | 0.975870 | 0.011653 | -0.421510 | 0.916938 |
| Niño-3.4 published anomaly (degree_C) | 538.000000 | 0.000000 | -0.030409 | 0.866930 | 0.580015 | 0.582851 | 0.947075 |
| D20 raw depth (m) | 538.000000 | 0.000000 | 124.592993 | 7.899833 | -0.681424 | 0.666150 | 0.930030 |
| D20 full-period anomaly (m) | 538.000000 | 0.000000 | 0.000000 | 7.277777 | -0.666262 | 0.840351 | 0.947790 |
| WWV raw (1e14 m3) | 538.000000 | 0.000000 | 24.696085 | 1.514525 | -0.702288 | 0.612162 | 0.930700 |
| WWV published anomaly (1e14 m3) | 538.000000 | 0.000000 | 0.142575 | 1.404159 | -0.663992 | 0.754250 | 0.948359 |

## Baseline validation

CPC published Niño-3.4 anomalies versus ERSSTv5 rebuilt with 1991-2020 climatology:

- n = 538
- correlation = 0.98851793
- bias = 0.01628622 degree_C
- RMSE = 0.14732754 degree_C
- maximum absolute difference = 0.46056092 degree_C

PMEL published WWV anomalies versus raw WWV rebuilt with 1981-2010 climatology:

- RMSE = 3.055157015e-06 (1e14 m3)
- bias = 2.09830634e-07 (1e14 m3)

The published anomaly columns use fixed historical baselines and are retained only for audit. Phase 3 recomputes climatology separately at every hindcast origin using t <= t0.

## Lag cross-correlation

Definition: corr[T_E(t), h_W(t+tau)]. A negative tau therefore means h_W leads T_E; a positive tau means T_E leads h_W. The D20 series is the 120E-280E full equatorial Pacific basin mean, and the CSV files repeat this domain explicitly.

| series | tau_months | correlation | n_pairs |
| --- | --- | --- | --- |
| d20 | -18 | 0.272761 | 520 |
| d20 | -17 | 0.295681 | 521 |
| d20 | -16 | 0.311248 | 522 |
| d20 | -15 | 0.321299 | 523 |
| d20 | -14 | 0.328674 | 524 |
| d20 | -13 | 0.345199 | 525 |
| d20 | -12 | 0.365041 | 526 |
| d20 | -11 | 0.391693 | 527 |
| d20 | -10 | 0.422274 | 528 |
| d20 | -9 | 0.454595 | 529 |
| d20 | -8 | 0.488951 | 530 |
| d20 | -7 | 0.520961 | 531 |
| d20 | -6 | 0.547351 | 532 |
| d20 | -5 | 0.559641 | 533 |
| d20 | -4 | 0.553303 | 534 |
| d20 | -3 | 0.526137 | 535 |
| d20 | -2 | 0.466759 | 536 |
| d20 | -1 | 0.370947 | 537 |
| d20 | 0 | 0.235948 | 538 |
| d20 | 1 | 0.062280 | 537 |
| d20 | 2 | -0.099000 | 536 |
| d20 | 3 | -0.244510 | 535 |
| d20 | 4 | -0.368594 | 534 |
| d20 | 5 | -0.465560 | 533 |
| d20 | 6 | -0.532490 | 532 |
| d20 | 7 | -0.570678 | 531 |
| d20 | 8 | -0.586080 | 530 |
| d20 | 9 | -0.578503 | 529 |
| d20 | 10 | -0.546217 | 528 |
| d20 | 11 | -0.503475 | 527 |
| d20 | 12 | -0.458819 | 526 |
| d20 | 13 | -0.415808 | 525 |
| d20 | 14 | -0.376129 | 524 |
| d20 | 15 | -0.339475 | 523 |
| d20 | 16 | -0.304976 | 522 |
| d20 | 17 | -0.281070 | 521 |
| d20 | 18 | -0.266113 | 520 |
| wwv | -18 | 0.284424 | 520 |
| wwv | -17 | 0.306096 | 521 |
| wwv | -16 | 0.320538 | 522 |
| wwv | -15 | 0.329359 | 523 |
| wwv | -14 | 0.335583 | 524 |
| wwv | -13 | 0.350757 | 525 |
| wwv | -12 | 0.368364 | 526 |
| wwv | -11 | 0.392072 | 527 |
| wwv | -10 | 0.419557 | 528 |
| wwv | -9 | 0.447916 | 529 |
| wwv | -8 | 0.478267 | 530 |
| wwv | -7 | 0.505605 | 531 |
| wwv | -6 | 0.526139 | 532 |
| wwv | -5 | 0.532594 | 533 |
| wwv | -4 | 0.520799 | 534 |
| wwv | -3 | 0.487590 | 535 |
| wwv | -2 | 0.422512 | 536 |
| wwv | -1 | 0.322276 | 537 |
| wwv | 0 | 0.184995 | 538 |
| wwv | 1 | 0.011063 | 537 |
| wwv | 2 | -0.148277 | 536 |
| wwv | 3 | -0.289875 | 535 |
| wwv | 4 | -0.408016 | 534 |
| wwv | 5 | -0.498040 | 533 |
| wwv | 6 | -0.558566 | 532 |
| wwv | 7 | -0.590998 | 531 |
| wwv | 8 | -0.600989 | 530 |
| wwv | 9 | -0.588848 | 529 |
| wwv | 10 | -0.553149 | 528 |
| wwv | 11 | -0.507854 | 527 |
| wwv | 12 | -0.461458 | 526 |
| wwv | 13 | -0.417670 | 525 |
| wwv | 14 | -0.377385 | 524 |
| wwv | 15 | -0.340330 | 523 |
| wwv | 16 | -0.305029 | 522 |
| wwv | 17 | -0.279157 | 521 |
| wwv | 18 | -0.262370 | 520 |

- Positive-lag drain peak (minimum correlation): D20 tau = 8 months, r = -0.586080; WWV tau = 8 months, r = -0.600989.
- Negative-lag recharge peak (maximum correlation): D20 tau = -5 months, r = 0.559641; WWV tau = -5 months, r = 0.532594.
- Overall positive-correlation peak retained for downstream summaries: D20 tau = -5 months, r = 0.559641; WWV tau = -5 months, r = 0.532594.

A basin-D20 lead over SST is consistent with upper-ocean warm-water-volume recharge. Jin (1997) h_W instead denotes western-Pacific warm-water volume/thermocline depth in the recharge-oscillator feedback. Its sign cannot be transferred automatically to this basin D20 or to PMEL total WWV: the western-Pacific thermocline/thermocline-feedback term must be checked against the sign convention in the specific h_W equation. A lead alone is not evidence that the western-Pacific h_W feedback has the same sign.

## Outputs

- `processed/observations_monthly.csv`: aligned real observations.
- `audit_metrics.json`: machine-readable audit results and hashes.
- `tables/lag_cross_correlation_d20.csv` and `tables/lag_cross_correlation_wwv.csv`.
