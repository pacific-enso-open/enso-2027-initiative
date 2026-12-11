# ENSO Recharge–Oscillator Real-Data Summary

## 1. Data, state definition and leakage controls

- Aligned real observations: 1982-01-01 to 2026-10-01, 538 months, 0 missing primary months.
- Descriptive full-period estimation sample: 1982-01-01 to 2026-10-01 (538 months). This full-period fit is not used as a hindcast training sample.
- (T_E): CPC Niño-3.4 monthly SST anomaly, degree_C.
- (h_W): GODAS 20 degC **potential-temperature** depth (D20), m, cosine-latitude-weighted over the **full equatorial Pacific basin** (configured domain: -5.0000 to 5.0000 latitude and 120.0000 to 280.0000 longitude). This basin-mean D20 is **not** the western-Pacific warm-water-volume depth h_W used by Jin (1997); its anomalies and coefficients must not be interpreted as a direct replication of that western-domain quantity.
- Sign correspondence: positive D20 anomaly means a deeper 20 degC depth (a thicker upper warm-water layer in the RO interpretation); negative D20 means shallower. The implemented equations use dT/dt = R T + F1 h + ... and dh/dt = -F2 T - epsilon h (with the corresponding M2/M3 terms), so positive F1 makes deeper D20 promote warming and positive T discharges D20. Jin (1997) h_W is a western-Pacific warm-water-volume/thermocline state; its sign must be checked against that paper's specific equation and cannot be transferred automatically to this basin-mean D20.
- D20 valid-grid fraction: min 0.9694, median 0.9694; ocean fraction: min 0.9694, median 0.9694; surfacing fraction: min 0.0000, median 0.0000, max 0.0623; deep-truncation fraction: median 0.0000; interior-interpolation fraction: median 0.0000; trailing-missing fraction: median 0.0000.
- CPC anomaly validation against ERSSTv5: r = 0.988518, RMSE = 0.147328 degree_C.
- WWV is retained only as an audit variable, not as h_W or as a substitute for basin-mean D20.
- Hindcast origins: 1997-01-01 to 2026-09-01; 357 origins and 37962 forecast rows.
- Every origin refits climatology, RO coefficients, process covariance and filter state using only t <= t0. Observation-noise multipliers are tuned only inside the initial training period 1982-01-01 to 1996-12, using mean Fair CRPS over leads 1-6. Search-grid boundary hits: M1_sst=0.02 (lower); M1_joint=0.02 (lower); M2_sst=0.02 (lower); M2_joint=0.02 (lower); M3_sst=0.02 (lower); M3_joint=0.02 (lower). A lower-bound hit means the configured grid cannot reduce observation noise further; it is not evidence that zero observation noise is physically valid.
- No detrending is applied; anomaly construction uses calendar-month climatology removal only.
- SST-only filtering initializes h_W from a zero-anomaly prior; joint filtering initializes both states from real CPC SST and GODAS D20.
- These are retrospective revised-data hindcasts. Real-time CPC/GODAS release vintages are not available locally, so operational vintage leakage cannot be excluded.

No synthetic observations or temporal imputation were used. The only vertical gap treatment is linear interpolation between valid GODAS levels for interior NaNs before D20 crossing detection; trailing NaNs are not extrapolated and missing months are never filled. Ensemble members are model-uncertainty realizations and are always verified against real observations.

## 2. Audit and physical phase relationship

Under corr[T(t), X(t+tau)], the observed positive-correlation peaks are D20: tau = -5 months, r = 0.559641 (D20 leads SST by 5 months); WWV: tau = -5 months, r = 0.532594 (WWV leads SST by 5 months). The positive-lag drainage minima are D20: tau = +8 months, r = -0.586080; WWV: tau = +8 months, r = -0.600989. The negative-lag recharge maxima are D20: tau = -5 months, r = 0.559641; WWV: tau = -5 months, r = 0.532594. These basin-mean lead times are reported as estimated; they are not imposed to match the canonical recharge-oscillator lead.

## 3. Empirical model estimation

Forward-difference OLS and unconstrained Gaussian MLE (iterative SUR with profiled covariance) are shown together. All forward fits identify discrete monthly Euler maps, and propagation/filtering use those same maps. Continuous-equivalent damping and period come from the matrix logarithm of the one-month map (M1/M2) or the 12-month Euler monodromy/Floquet calculation (M3); they are not read off the forward-Euler diagonal.

| Model | Estimator | R/R0 | F1 | F2 | epsilon | b | c | Rc | Rs | Continuous damping (month^-1) | Period (months) | Max Floquet multiplier | Subharmonic flip | BIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | ols | -0.0783 | 0.0198 | 1.3637 | 0.0128 | NA | NA | NA | NA | -0.0326 | 37.6335 | NA | NA | 2267.516 |
| M1 | mle | -0.0783 | 0.0198 | 1.3637 | 0.0128 | NA | NA | NA | NA | -0.0326 | 37.6335 | NA | NA | 2267.516 |
| M2 | ols | -0.0758 | 0.0201 | 1.3637 | 0.0128 | 0.0060 | 0.0258 | NA | NA | -0.0310 | 37.2667 | NA | NA | 2271.433 |
| M2 | mle | -0.0834 | 0.0201 | 1.3637 | 0.0128 | 0.0026 | 0.0249 | NA | NA | -0.0350 | 37.3199 | NA | NA | 2271.171 |
| M3 | ols | -0.0708 | 0.0157 | 1.3637 | 0.0128 | NA | NA | -0.0588 | -0.1089 | -0.0337 | 41.3236 | 0.6673 | False | 2255.419 |
| M3 | mle | -0.0792 | 0.0165 | 1.3637 | 0.0128 | NA | NA | -0.0265 | -0.0966 | -0.0368 | 40.6439 | 0.6427 | False | 2251.646 |

**Centered-difference limitation.** For a stationary stochastic linear system, centered-difference OLS diagonal damping is asymptotically inconsistent and its residuals are MA(1), not white noise. Centered fits are retained only as a discretization sensitivity check in `tables/phase2_parameters.csv`; their likelihoods and intervals are not compared with forward fits and are not used for the main white-noise tests.

The lowest BIC **among forward-scheme fits only** is M3 / mle (BIC = 2251.646). This is an in-sample descriptive result, not evidence of out-of-sample superiority.

### Moving-block bootstrap 95% intervals

Block length = 12 months; replicates = 2000. Parameter intervals below are shown separately for OLS and MLE. Non-circular chronological blocks are used. Eigen-diagnostic intervals are retained in `tables/phase2_bootstrap_ci.csv`; centered-fit intervals remain sensitivity-only.

| Model | Estimator | Quantity type | Quantity | Estimate | Bootstrap 95% CI |
| --- | --- | --- | --- | --- | --- |
| M1 | ols | parameter | R | -0.078333 | [-0.114772, -0.054542] |
| M1 | ols | parameter | F1 | 0.019761 | [0.015215, 0.023967] |
| M1 | ols | parameter | F2 | 1.363685 | [1.200659, 1.658929] |
| M1 | ols | parameter | epsilon | 0.012772 | [-0.008374, 0.056972] |
| M1 | mle | parameter | R | -0.078333 | [-0.115155, -0.053893] |
| M1 | mle | parameter | F1 | 0.019761 | [0.015263, 0.023818] |
| M1 | mle | parameter | F2 | 1.363685 | [1.191645, 1.657215] |
| M1 | mle | parameter | epsilon | 0.012772 | [-0.006134, 0.056098] |
| M2 | ols | parameter | R | -0.075755 | [-0.121577, -0.019589] |
| M2 | ols | parameter | F1 | 0.020135 | [0.015792, 0.023977] |
| M2 | ols | parameter | b | 0.005963 | [-0.004146, 0.028766] |
| M2 | ols | parameter | c | 0.025810 | [0.000365, 0.050826] |
| M2 | ols | parameter | F2 | 1.363685 | [1.187068, 1.652701] |
| M2 | ols | parameter | epsilon | 0.012772 | [-0.006238, 0.056999] |
| M2 | mle | parameter | R | -0.083404 | [-0.133756, -0.036286] |
| M2 | mle | parameter | F1 | 0.020111 | [0.015882, 0.024282] |
| M2 | mle | parameter | b | 0.002647 | [-0.009536, 0.020413] |
| M2 | mle | parameter | c | 0.024875 | [0.004095, 0.048804] |
| M2 | mle | parameter | F2 | 1.363685 | [1.202250, 1.664441] |
| M2 | mle | parameter | epsilon | 0.012772 | [-0.007457, 0.058065] |
| M3 | ols | parameter | R0 | -0.070753 | [-0.106915, -0.046047] |
| M3 | ols | parameter | Rc | -0.058837 | [-0.087133, -0.017145] |
| M3 | ols | parameter | Rs | -0.108934 | [-0.149796, -0.076949] |
| M3 | ols | parameter | F1 | 0.015713 | [0.011659, 0.019574] |
| M3 | ols | parameter | F2 | 1.363685 | [1.205484, 1.657166] |
| M3 | ols | parameter | epsilon | 0.012772 | [-0.006527, 0.055991] |
| M3 | mle | parameter | R0 | -0.079174 | [-0.118832, -0.053558] |
| M3 | mle | parameter | Rc | -0.026488 | [-0.057985, 0.016368] |
| M3 | mle | parameter | Rs | -0.096615 | [-0.136215, -0.061667] |
| M3 | mle | parameter | F1 | 0.016520 | [0.012217, 0.020662] |
| M3 | mle | parameter | F2 | 1.363685 | [1.194193, 1.663386] |
| M3 | mle | parameter | epsilon | 0.012772 | [-0.006252, 0.058327] |

## 4. Strict out-of-sample hindcast skill

RMSE and Fair CRPS are in degree_C. Joint = SST+D20 assimilation; SST = SST-only assimilation. ACC is the centred Pearson anomaly correlation computed by the verification code; the WMO non-centred ACC is retained as `acc_wmo` in the skill tables.

| Lead | M1 joint RMSE | M2 joint RMSE | M3 joint RMSE | M1 SST RMSE | M2 SST RMSE | M3 SST RMSE | Persistence | AR(1) | Climatology | M3 joint CRPS | M3 joint ACC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.2498 | 0.2492 | 0.2381 | 0.2701 | 0.2702 | 0.2550 | 0.2877 | 0.2910 | 0.9049 | 0.1333 | 0.9658 |
| 2 | 0.3791 | 0.3769 | 0.3482 | 0.4238 | 0.4220 | 0.3851 | 0.4688 | 0.4656 | 0.9058 | 0.1967 | 0.9245 |
| 3 | 0.4882 | 0.4856 | 0.4376 | 0.5530 | 0.5497 | 0.4917 | 0.6272 | 0.6111 | 0.9070 | 0.2479 | 0.8781 |
| 4 | 0.5894 | 0.5878 | 0.5274 | 0.6691 | 0.6668 | 0.5938 | 0.7728 | 0.7379 | 0.9082 | 0.3002 | 0.8162 |
| 5 | 0.6736 | 0.6732 | 0.6072 | 0.7612 | 0.7567 | 0.6791 | 0.8965 | 0.8396 | 0.9091 | 0.3460 | 0.7451 |
| 6 | 0.7439 | 0.7452 | 0.6799 | 0.8346 | 0.8271 | 0.7524 | 1.0033 | 0.9210 | 0.9088 | 0.3849 | 0.6617 |
| 7 | 0.7982 | 0.8020 | 0.7413 | 0.8864 | 0.8787 | 0.8098 | 1.0894 | 0.9805 | 0.9068 | 0.4164 | 0.5724 |
| 8 | 0.8325 | 0.8374 | 0.7824 | 0.9170 | 0.9085 | 0.8479 | 1.1537 | 1.0192 | 0.9031 | 0.4393 | 0.4979 |
| 9 | 0.8531 | 0.8575 | 0.8091 | 0.9353 | 0.9262 | 0.8763 | 1.2039 | 1.0444 | 0.8989 | 0.4518 | 0.4391 |
| 10 | 0.8648 | 0.8672 | 0.8230 | 0.9377 | 0.9305 | 0.8881 | 1.2320 | 1.0511 | 0.8930 | 0.4595 | 0.3974 |
| 11 | 0.8708 | 0.8714 | 0.8257 | 0.9323 | 0.9277 | 0.8897 | 1.2442 | 1.0456 | 0.8858 | 0.4561 | 0.3739 |
| 12 | 0.8797 | 0.8790 | 0.8289 | 0.9259 | 0.9222 | 0.8881 | 1.2466 | 1.0336 | 0.8799 | 0.4602 | 0.3506 |

At lead 12, the best RMSE is M3/joint = 0.8289 degree_C, compared with persistence = 1.2466 degree_C. Full ACC, RMSE, CRPS and calibration fields by lead and calendar month are in `tables/skill_by_lead.csv`, `tables/skill_by_start_month.csv` and `tables/skill_by_lead_start_month.csv`.

### Paired moving-block bootstrap: M3/joint versus alternatives

Differences are candidate (M3/joint) minus baseline; **negative ΔRMSE or ΔCRPS favours M3/joint**. Comparisons are paired on origin/target and resampled in chronological blocks, preserving temporal dependence. Percentile 95% intervals and two-sided p-values are the executed Phase-3/4 outputs; NA means that metric was not recorded, not zero.

| Lead | Baseline | n | ΔRMSE (°C) | ΔRMSE 95% CI | p | ΔCRPS (°C) | ΔCRPS 95% CI | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | M3/sst | 355 | -0.0542 | [-0.0750, -0.0206] | 0.001 | -0.0312 | [-0.0436, -0.0125] | 0.001 |
| 3 | AR1/none | 355 | -0.1735 | [-0.2227, -0.0924] | 0.001 | -0.2456 | [-0.2912, -0.1808] | 0.001 |
| 3 | Persistence/none | 355 | -0.1896 | [-0.2473, -0.1099] | 0.001 | -0.2599 | [-0.3100, -0.1954] | 0.001 |
| 6 | M3/sst | 352 | -0.0725 | [-0.1149, -0.0024] | 0.043 | -0.0346 | [-0.0642, 0.0061] | 0.104 |
| 6 | AR1/none | 352 | -0.2411 | [-0.3488, -0.0928] | 0.001 | -0.3365 | [-0.4305, -0.2205] | 0.001 |
| 6 | Persistence/none | 352 | -0.3234 | [-0.4572, -0.1576] | 0.001 | -0.4015 | [-0.5087, -0.2767] | 0.001 |
| 9 | M3/sst | 349 | -0.0672 | [-0.1256, 0.0143] | 0.108 | -0.0302 | [-0.0705, 0.0191] | 0.278 |
| 9 | AR1/none | 349 | -0.2353 | [-0.3805, -0.0559] | 0.008 | -0.3312 | [-0.4484, -0.1937] | 0.001 |
| 9 | Persistence/none | 349 | -0.3948 | [-0.5796, -0.1836] | 0.001 | -0.4544 | [-0.6076, -0.2858] | 0.001 |
| 12 | M3/sst | 346 | -0.0592 | [-0.1175, 0.0061] | 0.076 | -0.0304 | [-0.0697, 0.0114] | 0.161 |
| 12 | AR1/none | 346 | -0.2047 | [-0.3654, -0.0286] | 0.024 | -0.3061 | [-0.4346, -0.1588] | 0.002 |
| 12 | Persistence/none | 346 | -0.4177 | [-0.6284, -0.1752] | 0.002 | -0.4848 | [-0.6492, -0.3029] | 0.001 |

### Ensemble calibration audit

Spread-skill ratio is the root-mean-square ensemble standard deviation divided by RMSE (Fortin et al., 2014); a value near one indicates nominal spread, not proof of calibration. The spread-error correlation is reported when available. Coverage is for the central 90% ensemble interval (5th–95th percentiles), so its nominal target is 0.90. Deterministic baselines have undefined spread-skill ratio and coverage and are excluded from this model-ensemble table.

| Model/mode | Lead | n | Spread-skill ratio | Spread-error correlation | 90% coverage | Mean 90% width (°C) |
| --- | --- | --- | --- | --- | --- | --- |
| M1/joint | 1 | 357 | 0.967 | -0.118 | 0.877 | 0.781 |
| M1/joint | 3 | 355 | 0.822 | 0.004 | 0.820 | 1.300 |
| M1/joint | 6 | 352 | 0.716 | -0.077 | 0.753 | 1.722 |
| M1/joint | 9 | 349 | 0.723 | -0.011 | 0.777 | 2.002 |
| M1/joint | 12 | 346 | 0.773 | -0.043 | 0.806 | 2.208 |
| M1/sst | 1 | 357 | 0.951 | -0.019 | 0.880 | 0.834 |
| M1/sst | 3 | 355 | 0.831 | 0.007 | 0.825 | 1.492 |
| M1/sst | 6 | 352 | 0.767 | -0.053 | 0.804 | 2.064 |
| M1/sst | 9 | 349 | 0.772 | 0.032 | 0.805 | 2.334 |
| M1/sst | 12 | 346 | 0.803 | -0.034 | 0.827 | 2.409 |
| M2/joint | 1 | 357 | 0.969 | -0.041 | 0.882 | 0.781 |
| M2/joint | 3 | 355 | 0.829 | -0.034 | 0.806 | 1.303 |
| M2/joint | 6 | 352 | 0.722 | 0.109 | 0.761 | 1.737 |
| M2/joint | 9 | 349 | 0.735 | 0.015 | 0.782 | 2.046 |
| M2/joint | 12 | 346 | 0.787 | -0.022 | 0.798 | 2.239 |
| M2/sst | 1 | 357 | 0.952 | -0.024 | 0.880 | 0.835 |
| M2/sst | 3 | 355 | 0.838 | 0.062 | 0.814 | 1.497 |
| M2/sst | 6 | 352 | 0.780 | 0.101 | 0.821 | 2.089 |
| M2/sst | 9 | 349 | 0.783 | 0.002 | 0.834 | 2.340 |
| M2/sst | 12 | 346 | 0.805 | -0.009 | 0.827 | 2.397 |
| M3/joint | 1 | 357 | 0.977 | 0.038 | 0.880 | 0.752 |
| M3/joint | 3 | 355 | 0.883 | 0.091 | 0.828 | 1.249 |
| M3/joint | 6 | 352 | 0.764 | 0.279 | 0.784 | 1.672 |
| M3/joint | 9 | 349 | 0.742 | 0.324 | 0.797 | 1.929 |
| M3/joint | 12 | 346 | 0.799 | 0.270 | 0.827 | 2.114 |
| M3/sst | 1 | 357 | 0.961 | 0.022 | 0.860 | 0.794 |
| M3/sst | 3 | 355 | 0.887 | 0.112 | 0.834 | 1.409 |
| M3/sst | 6 | 352 | 0.823 | 0.252 | 0.821 | 1.989 |
| M3/sst | 9 | 349 | 0.814 | 0.323 | 0.848 | 2.271 |
| M3/sst | 12 | 346 | 0.839 | 0.301 | 0.876 | 2.367 |

## 5. Failure modes and event diagnostics

- M1 forward SST-tendency residual: Shapiro–Wilk p = 0.00953, excess kurtosis = 0.9351, Ljung–Box lag-12 p = 2.62e-05.
- WWB months (wind-stress anomaly > 0.01 N/m² in the diagnostic's sign convention): n = 82, absolute residual mean = 0.2047 degree_C/month, excess kurtosis = -0.0919.
- Non-WWB months: n = 448, absolute residual mean = 0.1832 degree_C/month, excess kurtosis = 1.2671.
- Wind-anomaly/SST-tendency-residual Pearson correlation = 0.2301, non-circular 12-month block-bootstrap 95% CI = [0.1383, 0.3272], p = 0.001, using the executed overlap 1982-01-01 to 2026-02-01 (n = 530).
- Wind sign convention: NCEP `uflx` is converted to the eastward atmospheric-to-ocean stress tau_x = -uflx. The climatological tau_x is negative (westward trade winds); a positive tau_x anomaly is an eastward/westerly wind burst and defines WWB. Executed climatological tau_x mean = -0.032494 N/m².
- NCEP wind-field coverage ends at 2026-02-01; 2026-03 through 2026-10 are outside the wind archive and are not used for WWB or wind-correlation diagnostics.
- Worst mean-ACC start months over leads 3–12: AR1/none: month 3 (mean ACC -0.044); M1/joint: month 3 (mean ACC 0.464); M1/sst: month 3 (mean ACC 0.227); M2/joint: month 1 (mean ACC 0.437); M2/sst: month 1 (mean ACC 0.229); M3/joint: month 12 (mean ACC 0.492); M3/sst: month 3 (mean ACC 0.248); Persistence/none: month 3 (mean ACC -0.037).

| Event | Peak month | Peak Niño-3.4 (°C) | Niño-3 (°C) | Niño-4 (°C) | Character |
| --- | --- | --- | --- | --- | --- |
| 1997_98 | 1997-11-01 | 2.110 | 3.040 | 0.610 | EP |
| 2015_16 | 2015-11-01 | 2.720 | 2.700 | 1.550 | EP |
| 2020_23 | 2020-11-01 | -1.230 | -1.030 | -0.700 | LaNina |
| 2023_24 | 2023-12-01 | 1.990 | 2.060 | 1.390 | EP |
| 2025_26 | 2026-10-01 | 3.250 | 4.160 | 1.200 | EP |

### State-dependent residual variance

Forward OLS residual variance is compared across observed temperature quartiles. Levene with `center='median'` is the Brown–Forsythe test; its statistic and p-value test equality of residual variance, not equality of means. Centered fits are excluded because their MA(1) overlap violates this white-noise interpretation.

| Model | Variable | n | Residual variance | Levene/Brown-Forsythe statistic | Levene/Brown-Forsythe p |
| --- | --- | --- | --- | --- | --- |
| M1 | T | 537 | 0.0577 | 2.0044 | 0.112 |
| M1 | h | 537 | 4.0999 | 6.9691 | 0.000132 |
| M2 | T | 537 | 0.0568 | 1.7618 | 0.153 |
| M2 | h | 537 | 4.0999 | 6.9691 | 0.000132 |
| M3 | T | 537 | 0.0532 | 0.3338 | 0.801 |
| M3 | h | 537 | 4.0999 | 6.9691 | 0.000132 |

Temperature-quartile residual T variances (degree_C/month squared):

| Model | Q1 Var(T) | Q2 Var(T) | Q3 Var(T) | Q4 Var(T) |
| --- | --- | --- | --- | --- |
| M1 | 0.0616 | 0.0517 | 0.0450 | 0.0733 |
| M2 | 0.0594 | 0.0518 | 0.0449 | 0.0713 |
| M3 | 0.0567 | 0.0493 | 0.0466 | 0.0611 |

### CP/EP/La Niña target-regime skill at lead 12

Regimes use the observed target-month published Niño-3/4 anomalies: CP when Niño-4 > Niño-3 and Niño-3.4 >= 0.5 degree_C; EP when Niño-3 >= Niño-4 and Niño-3.4 >= 0.5 degree_C; La Niña when Niño-3.4 <= -0.5 degree_C; otherwise neutral.

| Model/mode | CP n | CP ACC | CP RMSE (°C) | EP n | EP ACC | EP RMSE (°C) | La Niña n | La Niña ACC | La Niña RMSE (°C) | Neutral n | Neutral ACC | Neutral RMSE (°C) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1/joint | 32 | -0.1206 | 0.7201 | 50 | -0.2433 | 1.4104 | 112 | 0.3694 | 0.9589 | 152 | 0.0781 | 0.5662 |
| M2/joint | 32 | -0.1004 | 0.6789 | 50 | -0.2280 | 1.3703 | 112 | 0.3926 | 0.9972 | 152 | 0.0887 | 0.5578 |
| M3/joint | 32 | -0.3240 | 0.7488 | 50 | -0.0972 | 1.3795 | 112 | 0.4269 | 0.9114 | 152 | 0.1238 | 0.4559 |
| M1/sst | 32 | 0.3208 | 0.8197 | 50 | -0.2140 | 1.5494 | 112 | 0.2354 | 0.9557 | 152 | 0.0109 | 0.5894 |
| M2/sst | 32 | 0.2515 | 0.7892 | 50 | -0.2055 | 1.5318 | 112 | 0.2388 | 0.9689 | 152 | 0.0290 | 0.5842 |
| M3/sst | 32 | 0.3335 | 0.8742 | 50 | -0.0163 | 1.5489 | 112 | 0.2633 | 0.9022 | 152 | 0.0488 | 0.4957 |
| Persistence/none | 32 | -0.3356 | 1.0973 | 50 | 0.2118 | 1.8145 | 112 | -0.2581 | 1.4621 | 152 | 0.0733 | 0.7910 |
| AR1/none | 32 | -0.3516 | 0.9889 | 50 | 0.2109 | 1.7205 | 112 | -0.2680 | 1.1679 | 152 | 0.0758 | 0.4974 |
| Climatology/none | 32 | NA | 0.9118 | 50 | NA | 1.6275 | 112 | NA | 0.9205 | 152 | NA | 0.3026 |

**Conditional-ACC range restriction.** Each ACC above is Pearson correlation after selecting a target-month regime and subtracting that subset's own observed and forecast means. Conditioning on observed warm/cold extremes restricts the ranges and changes the covariance/variance denominators relative to the full sample; with the displayed finite n this can attenuate or destabilize magnitudes and even change signs. These conditional ACCs are therefore descriptive, are not directly comparable with unconditional ACC, and no range-restriction correction has been applied. The finite lead-12 conditional ACC values for CP, EP and La Niña in this table span [-0.352, 0.427].

Across 5 executed pre-specified event peaks, the observed polarity counts are EP = 4, La Niña = 1. The CP/EP/La Niña comparison therefore uses the full target-month regime table rather than the event list alone.

For 1997_98, the lead-12 M3/joint event entry has n = 12 over 1997-01 to 1998-12 (24 months). This n counts monthly target cases, not independent event realizations or years. Neighbouring monthly forecasts have overlapping information and serially dependent errors, so the event ACC is descriptive; the aggregate paired block bootstrap above resamples chronological blocks rather than treating these rows as independent.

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

Configuration: `configs/default.yaml`. Run from the repository root:

```bash
python scripts/01_audit_data.py --config configs/default.yaml --data-dir /path/to/raw/data
python scripts/02_fit_ro.py --config configs/default.yaml
python scripts/03_run_hindcast.py --config configs/default.yaml
python scripts/04_diagnostics.py --config configs/default.yaml --data-dir /path/to/raw/data
python scripts/05_build_summary.py --config configs/default.yaml
python -m pytest -q
```

Latest recorded pytest result: ============================= 50 passed in 28.78s =============================
