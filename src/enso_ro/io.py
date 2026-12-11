"""Ingestion and alignment of real NOAA/PMEL/GODAS observations.

Units
-----
CPC and ERSSTv5 SST: degrees Celsius (degree_C).
GODAS potential temperature: kelvin (K) on input, converted to degree_C for D20.
20 degC potential-temperature depth: metres (m).
PMEL warm water volume: cubic metres (m3) on input, scaled by 1e14 for audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
import hashlib
import os
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.stats import kurtosis, pearsonr, skew


@dataclass(frozen=True)
class ObservationBundle:
    frame: pd.DataFrame
    metadata: dict
    wwv_frame: pd.DataFrame | None = None


def _stringify_dates(value):
    if isinstance(value, dict):
        return {key: _stringify_dates(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stringify_dates(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _portable_path(path: str | Path, root: str | Path) -> str:
    """Return a repository-relative POSIX path, or a logical name if external."""
    root = Path(root).resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        return candidate.resolve().relative_to(root).as_posix()
    except ValueError:
        return f"external/{candidate.name or 'data'}"


def load_config(path: str | Path, *, data_dir: str | Path | None = None) -> dict:
    """Load configuration, resolving paths internally against the repository root.

    An explicit data_dir overrides ENSO_DATA_DIR, which overrides the YAML value.
    Only the portable metadata/report representation is suitable for serialization.
    """
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = _stringify_dates(yaml.safe_load(handle))
    root = path.parent.parent
    configured_data_dir = (
        data_dir
        if data_dir is not None
        else os.environ.get("ENSO_DATA_DIR", config["data_dir"])
    )
    resolved_data_dir = Path(configured_data_dir).expanduser()
    if not resolved_data_dir.is_absolute():
        resolved_data_dir = root / resolved_data_dir
    config["_root"] = str(root)
    config["_config_path"] = _portable_path(path, root)
    config["data_dir"] = str(resolved_data_dir.resolve())
    config["output_dir"] = str((root / config["output_dir"]).resolve())
    return config


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _monthly_index(frame: pd.DataFrame, name: str) -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(frame["time"]).sort_values()
    if times.has_duplicates:
        duplicates = times[times.duplicated()].strftime("%Y-%m-%d").tolist()
        raise ValueError(f"{name} contains duplicate months: {duplicates[:10]}")
    expected = pd.date_range(times.min(), times.max(), freq="MS")
    missing = expected.difference(times)
    if len(missing):
        raise ValueError(f"{name} is missing {len(missing)} months: {missing[:10]}")
    return times


def load_cpc_sst(path: str | Path) -> pd.DataFrame:
    """Load CPC monthly SST indices; all temperature columns are degree_C."""
    path = Path(path)
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        na_values=["-99.9", "9999", "-9999"],
    )
    expected = [
        "YR",
        "MON",
        "NINO1+2",
        "ANOM",
        "NINO3",
        "ANOM.1",
        "NINO4",
        "ANOM.2",
        "NINO3.4",
        "ANOM.3",
    ]
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected CPC columns: {list(frame.columns)}")
    frame.columns = [
        "year",
        "month",
        "nino12_C",
        "nino12_anomaly_C",
        "nino3_C",
        "nino3_anomaly_C",
        "nino4_C",
        "nino4_anomaly_C",
        "nino34_C",
        "nino34_anomaly_C",
    ]
    frame["time"] = pd.to_datetime(dict(year=frame["year"], month=frame["month"], day=1))
    frame = frame.drop(columns=["year", "month"]).sort_values("time").reset_index(drop=True)
    _monthly_index(frame, path.name)
    return frame


def load_wwv(path: str | Path) -> pd.DataFrame:
    """Load PMEL WWV in m3 and scale volume and anomaly to 1e14 m3."""
    path = Path(path)
    header = path.read_text(encoding="ascii").splitlines()[:6]
    if not header or "m**3" not in header[0]:
        raise ValueError(f"WWV header does not declare m**3: {header[:1]}")
    frame = pd.read_csv(
        path,
        skiprows=6,
        sep=r"\s+",
        names=["date", "volume_m3", "anomaly_m3"],
        na_values=["-99.9", "9999", "-9999"],
    )
    frame["time"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m")
    frame["wwv_1e14m3"] = frame["volume_m3"] / 1e14
    frame["wwv_anomaly_1e14m3"] = frame["anomaly_m3"] / 1e14
    frame = frame.drop(columns=["date"]).sort_values("time").reset_index(drop=True)
    _monthly_index(frame, path.name)
    return frame


def load_ersst_nino34(path: str | Path) -> pd.DataFrame:
    """Cosine-latitude-area-average ERSSTv5 over 5S-5N, 190E-240E.

    Boolean masks include both endpoints and work with ascending or descending axes.
    """
    with xr.open_dataset(path, decode_times=True, mask_and_scale=True) as dataset:
        if "sst" not in dataset:
            raise ValueError("ERSSTv5 file has no sst variable")
        units = dataset["sst"].attrs.get("units", "")
        if units not in {"degree_C", "degC", "degrees_Celsius"}:
            raise ValueError(f"Unexpected ERSSTv5 SST units: {units}")
        sst = dataset["sst"]
        sst["time"] = sst.indexes["time"].to_period("M").to_timestamp()
        lat = dataset["lat"].values.astype(float)
        lon = dataset["lon"].values.astype(float)
        lat_mask = (lat >= -5.0) & (lat <= 5.0)
        lon_mask = (lon >= 190.0) & (lon <= 240.0)
        if not lat_mask.any() or not lon_mask.any():
            raise ValueError("ERSSTv5 domain selection is empty")
        selected = sst.sel(lat=lat[lat_mask], lon=lon[lon_mask])
        weights = np.cos(np.deg2rad(lat[lat_mask]))
        weight_array = xr.DataArray(weights, dims=("lat",), coords={"lat": lat[lat_mask]})
        series = selected.weighted(weight_array).mean(("lat", "lon"), skipna=True)
        frame = series.to_dataframe(name="ersst_nino34_C").reset_index()
    _monthly_index(frame, Path(path).name)
    return frame


def _d20_from_temperature(
    temperature_c: np.ndarray,
    levels_m: np.ndarray,
    isotherm_c: float,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the first shallow-to-deep isotherm depth in metres.

    A column with a finite surface is ocean; an entirely NaN column is land and
    remains NaN. For ocean, a surface at or below the isotherm has D20 = 0.
    Missing interior levels are linearly interpolated between valid levels before
    the crossing search. Trailing missing levels are held at the deepest valid
    temperature only for the crossing search and are reported separately. If the
    deepest valid level is still warmer than the isotherm and no crossing exists,
    D20 is truncated to that deepest depth; no extrapolation below it is supported.
    """
    temperature_c = np.asarray(temperature_c, dtype=np.float32)
    levels_m = np.asarray(levels_m, dtype=float)
    if temperature_c.ndim != 4:
        raise ValueError("Temperature must have dimensions (time, level, lat, lon)")
    n_time, n_level, n_lat, n_lon = temperature_c.shape
    if levels_m.shape != (n_level,) or n_level == 0:
        raise ValueError("Levels must match the temperature level dimension")
    if not np.all(np.isfinite(levels_m)) or not np.all(np.diff(levels_m) > 0):
        raise ValueError("Depth levels must be finite and strictly increasing")
    if not np.isfinite(isotherm_c):
        raise ValueError("Isotherm must be finite")

    valid = np.isfinite(temperature_c)
    ocean = valid[:, 0, :, :]
    level_index = np.arange(n_level, dtype=np.intp)[None, :, None, None]
    previous_index = np.maximum.accumulate(np.where(valid, level_index, -1), axis=1)
    next_index = np.minimum.accumulate(
        np.where(valid, level_index, n_level)[:, ::-1, :, :], axis=1
    )[:, ::-1, :, :]
    missing = ~valid
    lower_index = np.clip(previous_index, 0, n_level - 1)
    upper_index = np.clip(next_index, 0, n_level - 1)
    lower_temperature = np.take_along_axis(temperature_c, lower_index, axis=1)
    upper_temperature = np.take_along_axis(temperature_c, upper_index, axis=1)
    lower_depth = levels_m[lower_index]
    upper_depth = levels_m[upper_index]
    fraction = np.divide(
        levels_m[None, :, None, None] - lower_depth,
        upper_depth - lower_depth,
        out=np.zeros_like(lower_depth),
        where=upper_depth > lower_depth,
    )
    interpolated = lower_temperature + fraction * (upper_temperature - lower_temperature)
    filled = np.where(missing, interpolated, temperature_c)

    depth = np.full((n_time, n_lat, n_lon), np.nan, dtype=np.float32)
    for index in range(n_level - 1):
        upper = filled[:, index, :, :]
        lower = filled[:, index + 1, :, :]
        denominator = upper - lower
        crossing = (
            ocean
            & (upper >= isotherm_c)
            & (lower <= isotherm_c)
            & (denominator > 1e-6)
            & np.isnan(depth)
        )
        crossing_fraction = np.divide(
            upper - isotherm_c,
            denominator,
            out=np.zeros_like(upper),
            where=denominator > 1e-6,
        )
        estimate = levels_m[index] + crossing_fraction * (
            levels_m[index + 1] - levels_m[index]
        )
        depth[crossing] = estimate[crossing]
        exact = (
            ocean
            & (upper == isotherm_c)
            & (lower == isotherm_c)
            & np.isnan(depth)
        )
        depth[exact] = levels_m[index]

    depth[ocean & (temperature_c[:, 0, :, :] <= isotherm_c)] = 0.0
    deepest_index = np.maximum(previous_index[:, -1, :, :], 0)
    deepest_temperature = np.take_along_axis(
        temperature_c, deepest_index[:, None, :, :], axis=1
    )[:, 0, :, :]
    deep_truncation = (
        ocean & (deepest_temperature >= isotherm_c) & np.isnan(depth)
    )
    depth[deep_truncation] = levels_m[deepest_index[deep_truncation]]

    if not return_stats:
        return depth

    ocean_count = ocean.sum(axis=(1, 2))
    total_count = ocean.shape[1] * ocean.shape[2]

    def ocean_fraction(mask: np.ndarray) -> np.ndarray:
        return np.divide(
            mask.sum(axis=(1, 2)),
            ocean_count,
            out=np.full(n_time, np.nan),
            where=ocean_count > 0,
        )

    interior_missing = missing & (previous_index >= 0) & (next_index < n_level)
    trailing_missing = missing & (next_index >= n_level)
    stats = {
        "surfacing_fraction": ocean_fraction(
            ocean & (temperature_c[:, 0, :, :] <= isotherm_c)
        ),
        "deep_truncation_fraction": ocean_fraction(deep_truncation),
        "interpolated_fraction": ocean_fraction(
            ocean & interior_missing[:, 1:, :, :].any(axis=1)
        ),
        "trailing_missing_fraction": ocean_fraction(
            ocean & trailing_missing[:, 1:, :, :].any(axis=1)
        ),
        "ocean_valid_fraction": ocean_count / total_count,
    }
    return depth, stats


def derive_d20_from_godas(
    pattern: str | Path,
    *,
    isotherm_c: float = 20.0,
    lat_min: float = -5.0,
    lat_max: float = 5.0,
    lon_min: float = 120.0,
    lon_max: float = 280.0,
) -> pd.DataFrame:
    """Derive cosine-latitude-weighted D20 from GODAS potential temperature.

    The closed latitude/longitude domain is averaged with finite ocean columns
    only; D20 = 0 values remain in both numerator and denominator. Diagnostic
    fractions use ocean columns as denominator, while d20_valid_fraction and
    ocean_valid_fraction use all selected grid columns and therefore include
    the all-NaN land mask in their coverage denominator.
    """
    pattern_path = Path(pattern)
    files = (
        sorted(pattern_path.parent.glob(pattern_path.name))
        if pattern_path.is_absolute()
        else sorted(Path().glob(pattern))
    )
    if not files:
        raise FileNotFoundError(f"No GODAS files match {pattern}")
    records: list[dict] = []
    for path in files:
        with xr.open_dataset(path, decode_times=True, mask_and_scale=True) as dataset:
            if "pottmp" not in dataset:
                raise ValueError(f"{path.name} has no pottmp variable")
            units = dataset["pottmp"].attrs.get("units", "")
            if units != "K":
                raise ValueError(f"{path.name} pottmp units must be K, got {units}")
            times = pd.DatetimeIndex(dataset.indexes["time"]).to_period("M").to_timestamp()
            levels = dataset["level"].values.astype(float)
            temperature_k = dataset["pottmp"].values.astype(np.float32, copy=True)
            temperature_k[
                ~np.isfinite(temperature_k) | (temperature_k < 200.0) | (temperature_k > 400.0)
            ] = np.nan
            temperature_c = temperature_k - 273.15
            lat = dataset["lat"].values.astype(float)
            lon = dataset["lon"].values.astype(float)
            lat_mask = (lat >= lat_min) & (lat <= lat_max)
            lon_mask = (lon >= lon_min) & (lon <= lon_max)
            domain_count = int(lat_mask.sum()) * int(lon_mask.sum())
            if domain_count == 0:
                raise ValueError(f"{path.name} has an empty D20 domain selection")
            selected_temperature = temperature_c[:, :, lat_mask, :][:, :, :, lon_mask]
            depth, diagnostics = _d20_from_temperature(
                selected_temperature, levels, isotherm_c, return_stats=True
            )
            valid = np.isfinite(depth)
            weights = np.cos(np.deg2rad(lat[lat_mask]))[None, :, None]
            weighted = np.where(valid, depth * weights, 0.0)
            weight_sum = np.sum(valid * weights, axis=(1, 2))
            mean_depth = np.divide(
                np.sum(weighted, axis=(1, 2)),
                weight_sum,
                out=np.full(len(times), np.nan),
                where=weight_sum > 0,
            )
            ocean_count = diagnostics["ocean_valid_fraction"] * domain_count
            valid_fraction = valid.mean(axis=(1, 2))
            for index, time in enumerate(times):
                record = {
                    "time": time,
                    "d20_m": float(mean_depth[index]),
                    "d20_valid_fraction": float(valid_fraction[index]),
                }
                for name, values in diagnostics.items():
                    if name == "ocean_valid_fraction":
                        record[name] = float(ocean_count[index] / domain_count)
                    else:
                        record[name] = float(values[index])
                records.append(record)
    frame = pd.DataFrame(records).sort_values("time").reset_index(drop=True)
    _monthly_index(frame, "GODAS D20")
    return frame


def build_observations(config: dict) -> ObservationBundle:
    """Build the aligned real-data analysis table without temporal imputation."""
    data_dir = Path(config["data_dir"])
    paths = config["paths"]
    cpc = load_cpc_sst(data_dir / paths["cpc_sst"])
    wwv = load_wwv(data_dir / paths["wwv"])
    d20 = derive_d20_from_godas(
        str(data_dir / paths["godas_glob"]),
        isotherm_c=config["d20"]["isotherm_c"],
        lat_min=config["d20"]["lat_min"],
        lat_max=config["d20"]["lat_max"],
        lon_min=config["d20"]["lon_min"],
        lon_max=config["d20"]["lon_max"],
    )
    start = pd.Timestamp(config["audit"]["start"])
    end = pd.Timestamp(config["audit"]["end"])
    index = pd.date_range(start, end, freq="MS")
    frame = (
        cpc.set_index("time")
        .join(wwv.set_index("time"), how="inner")
        .join(d20.set_index("time"), how="inner")
        .reindex(index)
        .rename_axis("time")
        .reset_index()
    )
    primary = ["nino34_C", "d20_m"]
    if frame[primary].isna().any().any():
        bad = frame.loc[frame[primary].isna().any(axis=1), "time"].dt.strftime("%Y-%m")
        raise ValueError(f"Primary observations contain missing months: {bad.tolist()}")
    minimum_fraction = config["d20"]["min_valid_fraction"]
    if (frame["d20_valid_fraction"] < minimum_fraction).any():
        bad = frame.loc[frame["d20_valid_fraction"] < minimum_fraction, "time"]
        raise ValueError(f"D20 valid fraction below {minimum_fraction}: {bad.tolist()[:10]}")
    root = Path(config.get("_root", Path.cwd())).resolve()
    metadata = {
        "data_dir": _portable_path(data_dir, root),
        "cpc_sha256": sha256_file(data_dir / paths["cpc_sst"]),
        "wwv_sha256": sha256_file(data_dir / paths["wwv"]),
        "godas_files": len(list(data_dir.glob(paths["godas_glob"]))),
        "godas_sha256": {
            path.relative_to(data_dir).as_posix(): sha256_file(path)
            for path in sorted(data_dir.glob(paths["godas_glob"]))
        },
        "d20_domain": {
            "definition": config["d20"]["definition"],
            "source_variable": config["d20"]["source_variable"],
            "source_units": config["d20"]["source_units"],
            "depth_units": config["d20"]["depth_units"],
            "lat_min": config["d20"]["lat_min"],
            "lat_max": config["d20"]["lat_max"],
            "lon_min": config["d20"]["lon_min"],
            "lon_max": config["d20"]["lon_max"],
            "lon_bounds": "closed",
            "spatial_mean": "full equatorial Pacific basin (120E-280E)",
            "isotherm_c": config["d20"]["isotherm_c"],
            "ocean_definition": "finite surface temperature; all-NaN columns are land",
        },
        "d20_fraction_denominators": {
            "surfacing_fraction": "ocean columns",
            "deep_truncation_fraction": "ocean columns",
            "interpolated_fraction": "ocean columns",
            "trailing_missing_fraction": "ocean columns",
            "ocean_valid_fraction": "all selected grid columns",
            "d20_valid_fraction": "all selected grid columns",
        },
        "units": {
            "nino34_C": "degree_C",
            "d20_m": "m",
            "wwv_1e14m3": "1e14 m3",
        },
    }
    return ObservationBundle(frame=frame, metadata=metadata, wwv_frame=wwv)


def save_observations(bundle: ObservationBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle.frame.to_csv(
        path,
        index=False,
        float_format="%.10g",
        encoding="utf-8",
        lineterminator="\n",
    )


def load_observations(path: str | Path) -> pd.DataFrame:
    """Load the Phase-1 aligned table and reject gaps in primary state variables."""
    frame = pd.read_csv(path, parse_dates=["time"], encoding="utf-8")
    frame = frame.sort_values("time").reset_index(drop=True)
    _monthly_index(frame, Path(path).name)
    if frame[["nino34_C", "d20_m"]].isna().any().any():
        raise ValueError("Processed observations contain missing primary values")
    return frame


def expanding_anomalies(
    values: Iterable[float],
    times: Iterable[pd.Timestamp],
    end_time: pd.Timestamp,
) -> tuple[np.ndarray, dict[int, float]]:
    """Remove a calendar-month climatology estimated only from t <= end_time."""
    values_array = np.asarray(list(values), dtype=float)
    time_index = pd.DatetimeIndex(times)
    end_time = pd.Timestamp(end_time)
    training = time_index <= end_time
    if training.sum() < 12:
        raise ValueError("At least 12 past months are required for climatology")
    months = time_index[training].month
    climatology = (
        pd.Series(values_array[training])
        .groupby(months)
        .mean()
        .to_dict()
    )
    if set(climatology) != set(range(1, 13)):
        raise ValueError("Past-only climatology does not contain all calendar months")
    anomalies = values_array - time_index.month.map(climatology).to_numpy()
    return anomalies, {int(key): float(value) for key, value in climatology.items()}


def lag_cross_correlation(
    times: Iterable[pd.Timestamp],
    x: Iterable[float],
    y: Iterable[float],
    lags: Iterable[int],
) -> pd.DataFrame:
    """Compute corr[x(t), y(t+tau)] on a gap-free monthly index."""
    time_index = pd.DatetimeIndex(times)
    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    if not (len(time_index) == len(x_array) == len(y_array)):
        raise ValueError("Time and series lengths differ")
    if time_index.has_duplicates or not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("Lag correlation requires unique times and finite values")
    records = []
    for lag in lags:
        if lag >= 0:
            left = x_array[: len(x_array) - lag if lag else None]
            right = y_array[lag:]
        else:
            left = x_array[-lag:]
            right = y_array[: len(y_array) + lag]
        records.append(
            {
                "lag_months": int(lag),
                "correlation": float(pearsonr(left, right).statistic),
                "n_pairs": int(len(left)),
            }
        )
    return pd.DataFrame(records)


def summary_statistics(values: Iterable[float]) -> dict:
    """Return sample statistics with Fisher excess kurtosis."""
    array = np.asarray(list(values), dtype=float)
    finite = array[np.isfinite(array)]
    return {
        "n": int(len(finite)),
        "missing": int(len(array) - len(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)),
        "skewness": float(skew(finite, bias=False)),
        "excess_kurtosis": float(kurtosis(finite, bias=False)),
        "lag1_autocorrelation": float(pd.Series(finite).autocorr(1)),
    }


def validate_cpc_against_ersst(
    cpc: pd.DataFrame,
    ersst: pd.DataFrame,
    baseline: tuple[str, str],
) -> dict:
    """Validate published CPC anomalies against an independent ERSSTv5 rebuild."""
    start, end = baseline
    raw = ersst.set_index("time")["ersst_nino34_C"]
    climatology = raw.loc[start:end].groupby(raw.loc[start:end].index.month).mean()
    anomaly = raw - raw.index.month.map(climatology)
    comparison = pd.DataFrame(
        {"time": raw.index, "ersst_anomaly_C": anomaly.to_numpy()}
    ).merge(cpc[["time", "nino34_anomaly_C"]], on="time")
    difference = comparison["ersst_anomaly_C"] - comparison["nino34_anomaly_C"]
    return {
        "n": int(len(comparison)),
        "correlation": float(pearsonr(comparison["ersst_anomaly_C"], comparison["nino34_anomaly_C"]).statistic),
        "bias_C": float(difference.mean()),
        "rmse_C": float(np.sqrt(np.mean(difference**2))),
        "max_abs_C": float(difference.abs().max()),
    }


def validate_wwv_baseline(
    wwv: pd.DataFrame,
    baseline: tuple[str, str],
) -> dict:
    """Identify the fixed climatology used by the published WWV anomaly column."""
    start, end = baseline
    raw = wwv.set_index("time")["wwv_1e14m3"]
    climatology = raw.loc[start:end].groupby(raw.loc[start:end].index.month).mean()
    anomaly = raw - raw.index.month.map(climatology)
    difference = anomaly - wwv.set_index("time")["wwv_anomaly_1e14m3"]
    return {
        "n": int(len(difference)),
        "bias_1e14m3": float(difference.mean()),
        "rmse_1e14m3": float(np.sqrt(np.mean(difference**2))),
        "max_abs_1e14m3": float(difference.abs().max()),
    }
