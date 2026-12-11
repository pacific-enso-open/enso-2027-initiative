from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from enso_ro.io import _d20_from_temperature, _portable_path, load_config, load_ersst_nino34, load_observations


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_real_observations_are_monthly_and_complete() -> None:
    frame = load_observations(RESULTS / "processed" / "observations_monthly.csv")
    expected = pd.date_range(frame["time"].min(), frame["time"].max(), freq="MS")
    assert pd.DatetimeIndex(frame["time"]).equals(expected)
    assert not frame[["nino34_C", "d20_m"]].isna().any().any()


def test_audit_units_and_d20_domain() -> None:
    metrics = json.loads((RESULTS / "audit_metrics.json").read_text(encoding="utf-8"))
    assert metrics["metadata"]["units"]["nino34_C"] == "degree_C"
    assert metrics["metadata"]["units"]["d20_m"] == "m"
    assert metrics["metadata"]["d20_domain"]["isotherm_c"] == 20.0
    assert metrics["metadata"]["d20_domain"]["lon_bounds"] == "closed"
    assert metrics["d20_valid_fraction"]["min"] >= 0.8
    assert metrics["surfacing_fraction"]["max"] > 0


def test_d20_physical_range() -> None:
    frame = load_observations(RESULTS / "processed" / "observations_monthly.csv")
    assert frame["d20_m"].between(0.0, 303.0).all()
    assert frame["nino34_C"].between(15.0, 35.0).all()


def test_d20_surfacing_land_deep_truncation_and_interpolation() -> None:
    levels = np.array([0.0, 50.0, 100.0, 200.0])
    temperature = np.array(
        [
            [
                [[np.nan, 19.0, 21.0, 25.0]],
                [[np.nan, 18.0, 22.0, np.nan]],
                [[np.nan, 17.0, 23.0, 15.0]],
                [[np.nan, 16.0, 24.0, 14.0]],
            ]
        ],
        dtype=float,
    )
    depth, stats = _d20_from_temperature(temperature, levels, 20.0, return_stats=True)
    assert np.isnan(depth[0, 0, 0])
    assert depth[0, 0, 1] == 0.0
    assert depth[0, 0, 2] == 200.0
    np.testing.assert_allclose(depth[0, 0, 3], 50.0)
    np.testing.assert_allclose(stats["surfacing_fraction"], [1.0 / 3.0])
    np.testing.assert_allclose(stats["deep_truncation_fraction"], [1.0 / 3.0])
    np.testing.assert_allclose(stats["interpolated_fraction"], [1.0 / 3.0])
    np.testing.assert_allclose(stats["ocean_valid_fraction"], [0.75])


def test_d20_exact_isotherm_and_trailing_missing_boundaries() -> None:
    levels = np.array([0.0, 50.0, 100.0, 200.0])
    temperature = np.array(
        [
            [
                [[21.0, 20.0, 25.0, 21.0]],
                [[20.0, 21.0, 22.0, 21.0]],
                [[21.0, 22.0, np.nan, 20.0]],
                [[22.0, 23.0, np.nan, 18.0]],
            ]
        ],
        dtype=float,
    )
    depth, stats = _d20_from_temperature(temperature, levels, 20.0, return_stats=True)
    np.testing.assert_allclose(depth[0, 0, :], [50.0, 0.0, 50.0, 100.0])
    np.testing.assert_allclose(stats["interpolated_fraction"], [0.0])
    np.testing.assert_allclose(stats["trailing_missing_fraction"], [0.25])


def test_d20_rejects_non_increasing_levels() -> None:
    temperature = np.ones((1, 2, 1, 1), dtype=float) * 290.0
    with np.testing.assert_raises(ValueError):
        _d20_from_temperature(temperature, np.array([10.0, 5.0]), 20.0)


def test_ersst_descending_latitude_axis_is_area_weighted(tmp_path: Path) -> None:
    lat = np.array([5.0, 0.0, -5.0])
    lon = np.array([240.0, 220.0, 190.0])
    times = pd.date_range("2000-01-01", periods=2, freq="MS")
    values = np.broadcast_to(np.array([10.0, 20.0, 30.0])[None, :, None], (2, 3, 3)).copy()
    dataset = xr.Dataset(
        {"sst": (("time", "lat", "lon"), values, {"units": "degree_C"})},
        coords={"time": times, "lat": lat, "lon": lon},
    )
    path = tmp_path / "ersst.nc"
    dataset.to_netcdf(path)
    frame = load_ersst_nino34(path)
    weights = np.cos(np.deg2rad(lat))
    expected = np.average([10.0, 20.0, 30.0], weights=weights)
    np.testing.assert_allclose(frame["ersst_nino34_C"], expected)


def test_config_data_dir_default_and_override(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    assert Path(config["data_dir"]) == ROOT / "data" / "raw"
    overridden = load_config(ROOT / "configs" / "default.yaml", data_dir=tmp_path)
    assert Path(overridden["data_dir"]) == tmp_path.resolve()


def test_portable_path_never_emits_parent_traversal() -> None:
    assert _portable_path(ROOT / "results" / "SUMMARY.md", ROOT) == "results/SUMMARY.md"
    assert _portable_path(ROOT.parent / "qoder_step1_data", ROOT) == "external/qoder_step1_data"
