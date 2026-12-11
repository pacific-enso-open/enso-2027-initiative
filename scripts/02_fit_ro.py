"""Phase 2: estimate nested RO models on the real aligned observations.

Centered differences are historical sensitivity checks only: for a stationary
stochastic linear system their OLS diagonal damping is asymptotically
inconsistent and residuals are MA(1). They are not used for main estimation
or white-noise tests. All forward fits identify discrete Euler maps and use
M = I + A_Euler; continuous-equivalent diagnostics use logm(M), never expm(A_Euler).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enso_ro.io import expanding_anomalies, load_config, load_observations  # noqa: E402
from enso_ro.models import fit_model, moving_block_bootstrap  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("M1", "M2", "M3")
ESTIMATORS = ("ols", "mle")


def _relative_posix(path: str | Path) -> str:
    """Return a repository-relative POSIX path for portable reports."""
    return Path(os.path.relpath(Path(path).resolve(), ROOT)).as_posix()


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
    tables_dir.mkdir(parents=True, exist_ok=True)

    observation_path = output_dir / "processed" / "observations_monthly.csv"
    frame = load_observations(observation_path)
    temperature_anomaly, _ = expanding_anomalies(
        frame["nino34_C"], frame["time"], frame["time"].max()
    )
    depth_anomaly, _ = expanding_anomalies(frame["d20_m"], frame["time"], frame["time"].max())
    states = np.column_stack([temperature_anomaly, depth_anomaly])
    times = pd.DatetimeIndex(frame["time"])

    parameter_rows = []
    fit_records = []
    residual_rows = []
    bootstrap_tables = []
    schemes = list(config["model"]["finite_difference_schemes"])
    base_seed = int(config["model"]["random_seed"])
    for scheme_index, scheme in enumerate(schemes):
        for model_index, model in enumerate(MODELS):
            for estimator_index, estimator in enumerate(ESTIMATORS):
                fit = fit_model(states, times, model=model, scheme=scheme, estimator=estimator)
                likelihood_covariance = np.asarray(fit.likelihood_covariance)
                regression_coefficients = len(fit.parameter_names)
                row = {
                    "model": model,
                    "scheme": scheme,
                    "estimator": estimator,
                    **fit.params,
                    # Filter process noise Q: unbiased covariance E'E/(N-k).
                    "q_TT": float(fit.covariance[0, 0]),
                    "q_Th": float(fit.covariance[0, 1]),
                    "q_hh": float(fit.covariance[1, 1]),
                    "covariance_dof": fit.n_observations - regression_coefficients,
                    "regression_coefficients": regression_coefficients,
                    # Likelihood/AIC/BIC use the profile covariance E'E/N.
                    "likelihood_q_TT": float(likelihood_covariance[0, 0]),
                    "likelihood_q_Th": float(likelihood_covariance[0, 1]),
                    "likelihood_q_hh": float(likelihood_covariance[1, 1]),
                    "log_likelihood": fit.log_likelihood,
                    "aic": fit.aic,
                    "bic": fit.bic,
                    "n_observations": fit.n_observations,
                    "n_parameters": fit.n_parameters,
                    "converged": fit.converged,
                    "message": fit.message,
                    **{
                        key: value
                        for key, value in fit.eigen_diagnostics.items()
                        if value is not None
                    },
                }
                parameter_rows.append(row)
                fit_records.append(
                    {
                        "model": model,
                        "scheme": scheme,
                        "estimator": estimator,
                        "params": fit.params,
                        "parameter_names": list(fit.parameter_names),
                        "covariance": fit.covariance.tolist(),
                        "covariance_dof": fit.n_observations - regression_coefficients,
                        "likelihood_covariance": likelihood_covariance.tolist(),
                        "log_likelihood": fit.log_likelihood,
                        "aic": fit.aic,
                        "bic": fit.bic,
                        "n_parameters": fit.n_parameters,
                        "n_observations": fit.n_observations,
                        "converged": fit.converged,
                        "message": fit.message,
                        "eigen_diagnostics": fit.eigen_diagnostics,
                    }
                )
                residual_frame = pd.DataFrame(
                    {
                        "time": fit.sample_times,
                        "model": model,
                        "scheme": scheme,
                        "estimator": estimator,
                        "residual_T_C_per_month": fit.residuals[:, 0],
                        "residual_h_m_per_month": fit.residuals[:, 1],
                    }
                )
                residual_rows.append(residual_frame)

                # Independent streams for every model/scheme/estimator fit.
                child_seed = np.random.SeedSequence(
                    [base_seed, model_index, scheme_index, estimator_index]
                )
                bootstrap = moving_block_bootstrap(
                    states,
                    times,
                    model=model,
                    scheme=scheme,
                    block_length=config["model"]["bootstrap_block_months"],
                    replicates=config["model"]["bootstrap_replicates"],
                    seed=child_seed,
                    estimator=estimator,
                )
                bootstrap_tables.append(bootstrap)

    parameters = pd.DataFrame(parameter_rows)
    parameter_path = tables_dir / "phase2_parameters.csv"
    bootstrap_path = tables_dir / "phase2_bootstrap_ci.csv"
    residual_path = output_dir / "processed" / "phase2_residuals.csv"
    fits_path = output_dir / "phase2_fits.json"
    parameters.to_csv(parameter_path, index=False, encoding="utf-8", lineterminator="\n")
    bootstrap_table = pd.concat(bootstrap_tables, ignore_index=True)
    bootstrap_table.to_csv(bootstrap_path, index=False, encoding="utf-8", lineterminator="\n")
    pd.concat(residual_rows, ignore_index=True).to_csv(
        residual_path, index=False, encoding="utf-8", lineterminator="\n"
    )
    with fits_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {
                "estimation_sample": {
                    "start": str(times.min().date()),
                    "end": str(times.max().date()),
                    "months": int(len(times)),
                    "climatology": "full-period calendar-month mean; descriptive only, not used in hindcast",
                    "observations_path": _relative_posix(observation_path),
                    "data_dir": _relative_posix(config["data_dir"]),
                    "synthetic_data": False,
                },
                "methodology": {
                    "main_scheme": "forward",
                    "centered_difference": "(states[2:] - states[:-2]) / delta_months",
                    "centered_limitation": (
                        "For a stationary stochastic linear system, centered-difference OLS "
                        "diagonal damping is asymptotically inconsistent and residuals are "
                        "MA(1); centered fits are historical sensitivity checks only, not "
                        "main estimation or white-noise tests."
                    ),
                    "forward_identification": "all models identify discrete monthly Euler maps; transition_matrix = I + A_Euler",
                    "continuous_equivalent_diagnostics": "A_c = logm(I + A_Euler) for M1/M2; fitted Euler matrices are never exponentiated",
                    "M2_forward_transition": "local Euler linearization at the origin; nonlinear ensemble propagation uses the full Euler step",
                    "M3_forward_phase": "2*pi*(month-0.5)/12, identical in estimation, Euler propagation and KF transitions",
                    "M3_floquet_exponents": "ln(abs(multiplier))/12 from the 12-month Euler monodromy in month^-1; multiplier real parts reported separately",
                    "MLE": "unconstrained iterative SUR with profiled Gaussian covariance E'E/N; no hard coefficient bounds",
                    "filter_covariance": "Q = E'E/(N-k), k=4 for M1 and k=6 for M2/M3",
                    "likelihood_covariance": "E'E/N, used for likelihood/AIC/BIC and never replaced by filter Q",
                    "bootstrap": (
                        "non-circular moving blocks with starts in [0, n_rows-block_length]; "
                        "full 12-month blocks supported for M3; independent SeedSequence streams "
                        "for OLS and MLE"
                    ),
                    "bootstrap_seed_entropy": [base_seed, "model_index", "scheme_index", "estimator_index"],
                },
                "output_paths": {
                    "parameters": _relative_posix(parameter_path),
                    "bootstrap_ci": _relative_posix(bootstrap_path),
                    "residuals": _relative_posix(residual_path),
                    "fits": _relative_posix(fits_path),
                },
                "fits": fit_records,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print("PHASE2_FIT")
    print(f"months={len(times)} start={times.min().date()} end={times.max().date()}")
    print(f"observations={_relative_posix(observation_path)} synthetic_data=False")
    print(
        "CENTERED_LIMITATION: asymptotically inconsistent diagonal damping and MA(1) "
        "residuals for stationary stochastic linear systems; historical sensitivity only, "
        "not main estimation or white-noise tests."
    )
    print("FORWARD_DIAGNOSTICS: all models identify Euler maps M=I+A_Euler; continuous-equivalent diagnostics use logm(M), never expm(A_Euler).")
    print(parameters[["model", "scheme", "estimator", "aic", "bic", "converged"]].to_string(index=False))
    print("M1_FORWARD_OLS")
    print(parameters.query("model == 'M1' and scheme == 'forward' and estimator == 'ols'").iloc[0].to_string())
    print("M1_FORWARD_MLE")
    print(parameters.query("model == 'M1' and scheme == 'forward' and estimator == 'mle'").iloc[0].to_string())
    print(f"wrote={_relative_posix(parameter_path)}")
    print(f"wrote={_relative_posix(bootstrap_path)}")
    print(f"wrote={_relative_posix(residual_path)}")
    print(f"wrote={_relative_posix(fits_path)}")


if __name__ == "__main__":
    main()
