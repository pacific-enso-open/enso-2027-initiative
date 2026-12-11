"""Phase 3: run strict out-of-sample rolling hindcasts and verification."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def _display_path(path: str | Path) -> str:
    """Render paths relative to the working directory using POSIX separators."""
    return Path(os.path.relpath(Path(path).resolve(), Path.cwd().resolve())).as_posix()

from enso_ro.hindcast import run_hindcasts, save_hindcast_result  # noqa: E402
from enso_ro.io import load_config, load_observations, sha256_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", default=None, help="Override the raw observation directory")
    args = parser.parse_args()
    config = load_config(args.config, data_dir=args.data_dir)
    output_dir = Path(config["output_dir"])
    observations_path = output_dir / "processed" / "observations_monthly.csv"
    frame = load_observations(observations_path)

    result = run_hindcasts(config, frame)
    result.metadata["observations_path"] = _display_path(observations_path)
    result.metadata["observations_sha256"] = sha256_file(observations_path)
    result.metadata["config_path"] = config["_config_path"]
    result.metadata["config_sha256"] = sha256_file(
        Path(config["_root"]) / config["_config_path"]
    )
    package_versions = {}
    for package in ("numpy", "pandas", "scipy", "statsmodels", "xarray", "netCDF4", "matplotlib"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = "not-installed"
    result.metadata["package_versions"] = package_versions
    save_hindcast_result(result, output_dir)

    print("PHASE3_HINDCAST")
    print(f"origins={result.metadata['origins']} first={result.metadata['first_origin']} last={result.metadata['last_origin']}")
    print(f"forecast_rows={result.metadata['forecast_rows']} ensemble_size={result.metadata['ensemble_size']}")
    print("COVARIANCE_TUNING")
    for key, value in result.metadata["covariance_tuning"].items():
        print(key, value)
    print("SKILL_LEAD_6")
    print(result.skill_by_lead.query("lead == 6").to_string(index=False))
    print("SKILL_LEAD_12")
    print(result.skill_by_lead.query("lead == 12").to_string(index=False))
    for relative in [
        "tables/skill_by_lead.csv",
        "tables/paired_block_bootstrap.csv",
        "tables/calibration_audit.csv",
        "processed/hindcast_forecasts.csv",
        "processed/forecast_ensembles.npz",
        "hindcast_metadata.json",
    ]:
        print(f"wrote={_display_path(output_dir / relative)}")


if __name__ == "__main__":
    main()
