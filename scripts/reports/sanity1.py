"""
Fit and plot the preprocessing stages at one grid point.

For precipitation, the standardized panels include zeroing at dry cells
identified from the training period. Reconstruction starts from those anomalies.

Run from the repository root with `python -m reports.sanity1 --help`.

Example:
python -m scripts.reports.sanity1 --dataset era5 --sim-id reanalysis --variable tp --lat-index 100 --lon-index 150 --output /scratch/zgp2ps/s2s_results/sanity_checks
"""

from argparse import ArgumentParser
from copy import copy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num

from simcast_s2s.common.configs import MetaData, parse_config_args
from simcast_s2s.datapipeline.container import VariableContainer
from simcast_s2s.datapipeline.preprocessing import Detrender, FunctionalTransform, PrecipitationMask, SeasonalCycle, Standardization, TrendLine
from simcast_s2s.datapipeline.readers.cesm2 import CESM2Utilities, DataReader as CESM2Reader


ROW_LABELS = (
    "Raw",
    "Functional transform",
    "Estimated trend",
    "Detrended",
    "Seasonal cycle",
    "Deseasonalized",
    "Standard\ndeviation",
    "Standardized\nanomalies",
    "Reconstructed\nraw",
)


def calendar_days(start: date, end: date) -> pd.DatetimeIndex:
    days = pd.date_range(start, end, freq="D")
    return cast(pd.DatetimeIndex, days[days.strftime("%m-%d") != "02-29"])


def read_point(
    metadata: MetaData, var_name: str, sim_id: str, year: int, ilat: int, ilon: int,
) -> torch.Tensor:
    """Read one year at one point in the same units and calendar as the exporter."""
    if metadata.dataset_name == "cesm2":
        reader = CESM2Reader(var_name=var_name, sim_id=sim_id, year=year)
        with xr.open_dataset(reader.filepath, engine="netcdf4") as dataset:
            series = dataset[var_name].isel(lat=ilat, lon=ilon)
            series = series.sel(time=series.time.dt.year == year).sortby("time").load()
        series = CESM2Utilities.convert_to_era5_definition(var_name, series.astype(np.float32))
        time_dim = "time"
    else:
        path = metadata.array_root / var_name / f"{var_name}_{year}.nc"
        with xr.open_dataarray(path, engine="netcdf4") as data:
            series = data.isel(latitude=ilat, longitude=ilon).load()
        time_dim = "valid_time"

    expected_dates = calendar_days(date(year, 1, 1), date(year, 12, 31))
    actual_dates = series[time_dim].dt.strftime("%Y-%m-%d").values
    if not np.array_equal(actual_dates, expected_dates.strftime("%Y-%m-%d").to_numpy()):
        raise ValueError(f"Expected 365 ordered calendar days for {var_name}, {sim_id}, {year}")
    values = torch.from_numpy(series.to_numpy().astype(np.float32, copy=False))
    return values.reshape(365, 1, 1)


def point_metadata(metadata: MetaData, sim_id: str, years: list[int], directory: Path) -> MetaData:
    point = copy(metadata)
    point.resolution = (1, 1)
    point.sim_ids = [sim_id]
    point.years = years
    point.n_years = len(years)
    point.start_year, point.end_year = years[0], years[-1]
    point.combinations = [(sim_id, year) for year in years]
    point.detrender_state_directory = directory
    point.seasonal_state_directory = directory
    point.standardization_state_directory = directory
    return point


def make_container(
    metadata: MetaData, var_name: str, yearly_data: dict[int, torch.Tensor],
) -> VariableContainer:
    container = VariableContainer(var_name, metadata)
    for sim_id, year in metadata.combinations:
        container.set(sim_id, year, yearly_data[year])
    return container


def point_series(container: VariableContainer) -> torch.Tensor:
    return torch.cat([
        cast(torch.Tensor, container.get(sim_id, year)).flatten()
        for sim_id, year in container.metadata.combinations
    ])


def collect_rows(
    metadata: MetaData, var_name: str, sim_id: str, ilat: int, ilon: int,
    years: list[int], directory: Path,
) -> tuple[list[torch.Tensor], bool | None]:
    """Fit the point and run the forward and inverse transforms over the configured years."""
    full = point_metadata(metadata, sim_id, years, directory)
    functional = FunctionalTransform(metadata)
    trend = Detrender(full)
    seasonal = SeasonalCycle(full)
    standardization = Standardization(full)

    raw: dict[int, torch.Tensor] = {
        year: read_point(metadata, var_name, sim_id, year, ilat, ilon)
        for year in years
    }
    train: MetaData = point_metadata(metadata, sim_id, metadata.years, directory)
    precipitation_mask: PrecipitationMask = PrecipitationMask(train)
    if var_name == precipitation_mask.var_name:
        mask_path = PrecipitationMask.state_path(metadata, sim_id)
        if mask_path.is_file():
            mask = PrecipitationMask.load_mask(mask_path, metadata.resolution)
            precipitation_mask.masks[sim_id] = mask[ilat:ilat + 1, ilon:ilon + 1]
        else:
            precipitation_mask.fit(lambda _sim_id, year: raw[year])
    transformed = {year: functional.transform(data, var_name=var_name) for year, data in raw.items()}

    annual = {year: data.mean(dim=0, keepdim=True) for year, data in transformed.items()}
    trend.fit(make_container(full, var_name, annual))
    training = make_container(train, var_name, transformed)
    trend.transform(training)
    seasonal.fit(training, train_metadata=train)
    seasonal.transform(training)
    standardization.fit(training, train_metadata=train)

    trend_lines: dict[int, TrendLine] = torch.load(
        Detrender.state_path(full, var_name, sim_id), weights_only=True, map_location="cpu"
    )
    trend_series = torch.cat([
        (trend_lines[year]["a"] + year * trend_lines[year]["b"]).to(raw[year].dtype).reshape(1).repeat(365)
        for year in years
    ])
    cycle = seasonal.seasonal_cycles[var_name][sim_id].flatten().repeat(len(years))
    std = standardization.standard_deviations[var_name][sim_id].flatten().repeat(len(years))

    container = make_container(full, var_name, transformed)
    raw_series = torch.cat([raw[year].flatten() for year in years])
    transformed_series = point_series(container)
    trend.transform(container)
    detrended = point_series(container)
    seasonal.transform(container)
    anomalies = point_series(container)
    standardization.transform(container)
    point_masked: bool | None = None
    if var_name == precipitation_mask.var_name:
        precipitation_mask.transform(container)
        point_masked = bool(precipitation_mask.masks[sim_id].item())
    standardized = point_series(container)

    standardization.inverse_transform(container)
    seasonal.inverse_transform(container)
    trend.inverse_transform(container)
    reconstructed = functional.inverse_transform(point_series(container), var_name=var_name)
    return [
        raw_series, transformed_series, trend_series, detrended, cycle,
        anomalies, std, standardized, reconstructed,
    ], point_masked


def report_error(label: str, actual: torch.Tensor, expected: torch.Tensor) -> str:
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    if finite.any():
        difference = (actual[finite].double() - expected[finite].double()).abs()
        max_error = f"max |error|={difference.max().item():.6g}"
        rmse = f"RMSE={difference.square().mean().sqrt().item():.6g}"
        print(f"{label}: {max_error}, {rmse}")
    else:
        max_error = "max |error|=N/A"
        rmse = "RMSE=N/A"
    if not finite.all():
        print(f"{label}: {(~finite).sum().item()} of {finite.numel()} values are non-finite")
    return f"{max_error}\n{rmse}"


def annotate_split_statistics(
    axis: Axes, dates: pd.DatetimeIndex, values: torch.Tensor, splits: tuple[MetaData, ...],
) -> None:
    date_years = dates.year.to_numpy()
    for split in splits:
        left = date_years.searchsorted(split.start_year)
        right = date_years.searchsorted(split.end_year, side="right")
        segment = values[left:right]
        finite = segment[torch.isfinite(segment)].double()
        mean = f"{finite.mean().item():.6g}" if finite.numel() else "N/A"
        std = f"{finite.std(correction=1).item():.6g}" if finite.numel() > 1 else "N/A"

        start = date(split.start_year, 1, 1)
        end = date(split.end_year, 12, 31)
        midpoint = (date2num(start) + date2num(end)) / 2
        axis.text(
            midpoint, 0.95, f"{split.split.title()}\nMean={mean}\nStd={std}",
            transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=11,
            bbox={"facecolor": "none", "edgecolor": "0.8"},
        )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cesm2", "era5"), required=True)
    parser.add_argument("--sim-id", help="Simulation ID. Defaults to the first configured simulation.")
    parser.add_argument("--variable", required=True, help="Name of the dataset variable to plot")
    parser.add_argument("--lat-index", type=int, required=True, help="Zero-based latitude index")
    parser.add_argument("--lon-index", type=int, required=True, help="Zero-based longitude index")
    parser.add_argument("--output", type=Path, required=True, metavar="DIRECTORY", help="Directory for the report image")
    args = parse_config_args(parser)

    metadata = MetaData(dataset_name=args.dataset, split="train")
    sim_id = args.sim_id or metadata.sim_ids[0]
    var_name: str = args.variable
    if sim_id not in metadata.sim_ids:
        parser.error(f"Unknown simulation {sim_id!r}; choose one of {metadata.sim_ids}")
    if var_name not in metadata.var_names:
        parser.error(f"Unknown variable {var_name!r}; choose one of {metadata.var_names}")
    height, width = metadata.resolution
    if not (0 <= args.lat_index < height and 0 <= args.lon_index < width):
        parser.error(f"Grid indices must be within the configured {height} × {width} grid")
    years = list(range(metadata.detrend_start_year, metadata.detrend_end_year + 1))
    dates = calendar_days(date(years[0], 1, 1), date(years[-1], 12, 31))
    splits = (
        metadata,
        MetaData(dataset_name=args.dataset, split="val"),
        MetaData(dataset_name=args.dataset, split="test"),
    )
    split_dates = [date(split.start_year, 1, 1) for split in splits[1:]]

    figure, grid = plt.subplots(
        len(ROW_LABELS), 1, sharex=True, squeeze=False,
        figsize=(30, 18), layout="constrained",
    )
    axes = grid[:, 0]
    bottom_axis = axes[-1]
    # Detrender saves and reloads its fitted lines while collecting the plot data.
    with TemporaryDirectory(prefix="simcast-sanity1-") as directory:
        row_values, point_masked = collect_rows(
            metadata, var_name, sim_id, args.lat_index, args.lon_index, years, Path(directory),
        )

    bottom_axis.plot(dates, row_values[0].numpy(), color="0.65", linewidth=1.25)
    for axis, label, values in zip(axes, ROW_LABELS, row_values):
        axis.plot(dates, values.numpy(), linewidth=0.7, color="tab:blue")
        for split_date in split_dates:
            axis.axvline(date2num(split_date), color="red", linestyle="--", linewidth=1)
        axis.set_ylabel(label, fontsize=14)
        axis.tick_params(labelsize=12)
        axis.grid(alpha=0.2)
    annotate_split_statistics(axes[-2], dates, row_values[-2], splits)
    function = metadata.functional_transforms.get(var_name, "identity")
    error_text = report_error(f"{var_name} reconstruction", row_values[-1], row_values[0])
    bottom_axis.text(
        0.01, 0.95, error_text, transform=bottom_axis.transAxes, va="top", fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )

    locator = AutoDateLocator()
    bottom_axis.xaxis.set_major_locator(locator)
    bottom_axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    bottom_axis.set_xlim(date2num(dates[0]), date2num(dates[-1]))
    title = f"{args.dataset.upper()} · {sim_id} · {var_name} · {function} · grid ({args.lat_index}, {args.lon_index})"
    if point_masked is not None:
        title += " · Dry cell zeroed" if point_masked else " · Cell retained by precipitation mask"
    figure.suptitle(title, fontsize=22)
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / (
        f"{metadata.dataset_name}_{sim_id}_{var_name}_{function}_{args.lat_index}_{args.lon_index}.png"
    )
    figure.savefig(output_file, dpi=150)
    plt.close(figure)
    print(f"Saved {output_file}")


if __name__ == "__main__":
    main()
