"""Report polar wind issues for every year in the prepared ERA5 archive."""

import sys
from argparse import ArgumentParser
from calendar import isleap
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from simcast_s2s.common.configs import MetaData, parse_config_args
from simcast_s2s.datapipeline.preprocessing import Detrender, FunctionalTransform, SeasonalCycle, Standardization, TrendLine


WIND_VARIABLES = ("u200", "v200", "u500", "v500", "u850", "v850")
POLE_ROWS = [0, -1]
RAW_THRESHOLD = 0.1  # m/s
STANDARDIZED_THRESHOLD = 100.0


def read_polar_wind(path: Path, year: int, resolution: tuple[int, int]) -> tuple[np.ndarray, torch.Tensor]:
    expected_dates = np.datetime64(f"{year:04d}-01-01", "D") + np.arange(365 + isleap(year))
    if isleap(year):
        expected_dates = np.delete(expected_dates, 59)  # February 29

    with xr.open_dataarray(path, engine="netcdf4") as data:
        data = data.transpose("valid_time", "latitude", "longitude")
        dates = data.valid_time.values.astype("datetime64[D]")
        if not np.array_equal(dates, expected_dates):
            raise ValueError(f"Expected the 365 no-leap days of {year} in calendar order in {path}")
        if data.shape[1:] != resolution or tuple(data.latitude.values[POLE_ROWS]) != (-90, 90):
            raise ValueError(f"Expected the configured ERA5 grid with latitude rows from -90 to 90 in {path}")
        polar_wind = data.isel(latitude=POLE_ROWS).values.astype(np.float32, copy=False)
    return dates, torch.from_numpy(polar_wind)


def load_polar_preprocessing(
    metadata: MetaData, variable: str,
) -> tuple[dict[int, TrendLine], torch.Tensor, torch.Tensor]:
    sim_id = metadata.sim_ids[0]
    trend_path = Detrender.state_path(metadata, variable, sim_id)
    seasonal_path = SeasonalCycle.state_path(metadata, variable, sim_id)
    std_path = Standardization.state_path(metadata, variable, sim_id)

    trend_by_year = torch.load(trend_path, mmap=True, map_location="cpu", weights_only=True)
    seasonality = torch.load(seasonal_path, mmap=True, map_location="cpu", weights_only=True)[:, POLE_ROWS]
    std = torch.load(std_path, mmap=True, map_location="cpu", weights_only=True)[:, POLE_ROWS]
    scale = torch.where(std == 0, 1.0, std)
    return trend_by_year, seasonality, scale


def format_ranges(dates: np.ndarray, selected: np.ndarray) -> str:
    indices = np.flatnonzero(selected)
    intervals = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return ", ".join(
        str(dates[interval[0]]) if len(interval) == 1 else f"{dates[interval[0]]} to {dates[interval[-1]]}"
        for interval in intervals
    )


def report_issues(label: str, dates: np.ndarray, wind: torch.Tensor, threshold: float, unit: str = "") -> bool:
    values = wind.numpy()
    finite = np.isfinite(values)
    daily_max = np.where(finite, np.abs(values), -np.inf).max(axis=1)
    above = daily_max > threshold
    has_extremes = bool(above.any())
    if has_extremes:
        peak = daily_max.argmax()
        print(
            f"{label}: |value| > {threshold:g}{unit} on {format_ranges(dates, above)} "
            f"({above.sum()}/{len(dates)} days), peak {daily_max[peak]:.5g}{unit} on {dates[peak]}"
        )
    nonfinite = np.asarray(~finite.all(axis=1))
    has_nonfinite = bool(nonfinite.any())
    if has_nonfinite:
        print(f"{label}: nonfinite values on {format_ranges(dates, nonfinite)}")
    return has_extremes or has_nonfinite


def check_variable(metadata: MetaData, variable: str, years: list[int]) -> tuple[bool, bool]:
    transform = FunctionalTransform(metadata)
    complete = True
    found_issues = False
    try:
        preprocessing = load_polar_preprocessing(metadata, variable)
    except (OSError, ValueError) as error:
        print(f"{variable}: standardized values unavailable ({error})", file=sys.stderr)
        preprocessing = None
        complete = False

    for year in years:
        label = f"{year} {variable}"
        path = metadata.array_root / variable / f"{variable}_{year:04d}.nc"
        try:
            dates, raw = read_polar_wind(path, year, metadata.resolution)
        except (OSError, ValueError) as error:
            print(f"{label}: ERA5 data unavailable ({error})", file=sys.stderr)
            complete = False
            continue

        standardized = None
        if preprocessing is not None:
            trend_by_year, seasonality, scale = preprocessing
            line = trend_by_year.get(year)
            if line is None:
                print(f"{label}: standardized values unavailable (missing fitted trend)", file=sys.stderr)
                complete = False
            else:
                # Match the exporter's order: transform, detrend, deseasonalize, standardize.
                trend = (line["a"][POLE_ROWS] + year * line["b"][POLE_ROWS]).to(raw.dtype)
                transformed = transform.transform(raw, var_name=variable)
                standardized = ((transformed - trend) - seasonality) / scale

        for pole_index, pole in enumerate(("90°S", "90°N")):
            found_issues |= report_issues(
                f"{label} {pole} raw", dates, raw[:, pole_index], RAW_THRESHOLD, unit=" m/s",
            )
            if standardized is not None:
                found_issues |= report_issues(
                    f"{label} {pole} standardized", dates, standardized[:, pole_index], STANDARDIZED_THRESHOLD,
                )
    return complete, found_issues


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parse_config_args(parser)

    metadata = MetaData(dataset_name="era5", split="train")
    years = sorted({
        int(path.stem.rsplit("_", 1)[1])
        for variable in WIND_VARIABLES
        for path in (metadata.array_root / variable).glob(f"{variable}_[0-9][0-9][0-9][0-9].nc")
        if path.is_file()
    })
    if not years:
        parser.exit(1, f"No prepared ERA5 wind files found in {metadata.array_root}\n")

    results = [check_variable(metadata, variable, years) for variable in WIND_VARIABLES]
    if not all(complete for complete, _ in results):
        raise SystemExit(1)
    if not any(found_issues for _, found_issues in results):
        print("Done. No polar wind issues found.")


if __name__ == "__main__":
    main()
