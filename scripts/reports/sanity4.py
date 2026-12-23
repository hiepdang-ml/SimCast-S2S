"""Compare ERA5 weekly precipitation totals and the frequency of dry weeks.

Run from the repository root:
python -m scripts.reports.sanity4 --output /scratch/zgp2ps/s2s_results/sanity_checks

Consecutive 7-day windows span the configured ERA5 training years on the
prepared no-leap calendar. An incomplete window at the end is discarded.
The fitted pipeline mask is overlaid on the frequency map closest to the
configured precipitation threshold.
"""

from argparse import ArgumentParser
from collections.abc import Iterable
from pathlib import Path
from typing import cast

import cartopy.crs as ccrs
import numpy as np
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports.sanity2 import DAYS_PER_YEAR, MONTH_DAYS, MapGrid, load_or_fit_precipitation_mask


WEEK_DAYS = 7
THRESHOLDS = tuple(quarter / 4 for quarter in range(9))
MASK_COLOR = "red"
PIPELINE_OVERLAY_COLOR = (1.0, 0.5, 0.1, 0.55)


def read_daily_precipitation(metadata: MetaData, year: int) -> NDArray[np.float64]:
    """Read ERA5 daily precipitation depth in millimetres from a prepared year."""
    path = metadata.array_root / "tp" / f"tp_{year}.nc"
    with xr.open_dataarray(path, engine="netcdf4") as data:
        if data.name != "tp" or data.attrs.get("units") != "m":
            raise ValueError(f"Expected ERA5 tp in metres in {path}")
        series = data.transpose("valid_time", "latitude", "longitude").sortby("valid_time")
        dates = series["valid_time"]
        if tuple(dates.dt.strftime("%m/%d").values) != MONTH_DAYS or not (dates.dt.year.values == year).all():
            raise ValueError(f"Expected an ordered no-leap calendar for {year} in {path}")
        if series.shape != (DAYS_PER_YEAR, *metadata.resolution):
            raise ValueError(f"Unexpected precipitation grid {series.shape} in {path}")
        metres = series.to_numpy().astype(np.float64, copy=False)

    # The prepared product averages 24 hourly depths in metres.
    return metres * (24 * 1_000)


def summarize_weeks(
    daily_chunks: Iterable[NDArray[np.float64]], resolution: tuple[int, int],
    *, thresholds: tuple[float, ...] = THRESHOLDS,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Calculate the mean weekly total and inclusive threshold frequencies."""
    total = np.zeros(resolution, dtype=np.float64)
    at_or_below = np.zeros((len(thresholds), *resolution), dtype=np.int64)
    complete = np.ones(resolution, dtype=bool)
    pending = np.empty((0, *resolution), dtype=np.float64)
    count = 0
    for days in daily_chunks:
        if len(pending):
            days = np.concatenate((pending, days), axis=0)
        weeks = len(days) // WEEK_DAYS
        end = weeks * WEEK_DAYS
        pending = days[end:].copy()
        weekly = days[:end].reshape(weeks, WEEK_DAYS, *resolution).sum(axis=1)
        finite = np.isfinite(weekly)
        complete &= finite.all(axis=0)
        # Negative precipitation from numerical roundoff has zero physical depth.
        np.maximum(weekly, 0, out=weekly)
        total += weekly.sum(axis=0, where=finite)
        for index, threshold in enumerate(thresholds):
            at_or_below[index] += np.count_nonzero(finite & (weekly <= threshold), axis=0)
        count += weeks

    if count == 0:
        raise ValueError("At least one complete 7-day window is required")
    # A cell needs all weeks to use the same denominator as the other cells.
    mean = np.where(complete, total / count, np.nan)
    percentages = np.where(complete, at_or_below * (100.0 / count), np.nan)
    return mean, percentages, count


def overlay_pipeline_mask(
    axis: GeoAxes, lon_edges: NDArray[np.float64], lat_edges: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> None:
    axis.pcolormesh(
        lon_edges, lat_edges, np.ma.masked_where(~mask, mask),
        transform=ccrs.PlateCarree(), shading="flat",
        cmap=ListedColormap([PIPELINE_OVERLAY_COLOR]), norm=Normalize(0, 1), zorder=1.5,
    )


def plot(
    grid: MapGrid, mean: NDArray[np.float64], percentages: NDArray[np.float64], title: str,
    *, pipeline_mask: NDArray[np.bool_], weekly_cutoff: float, dry_week_percent: float,
) -> Figure:
    longitude = grid.longitude
    latitude = grid.latitude
    center = int((longitude.min() + longitude.max()) / 2)
    projection = ccrs.Robinson(central_longitude=center)
    coordinates = ccrs.PlateCarree()
    figure = Figure(figsize=(11, 2.6 * len(THRESHOLDS) + 1.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(THRESHOLDS), 2, subplot_kw={"projection": projection})
    figure.suptitle(
        f"{title}\nPipeline mask (mean ≤ {weekly_cutoff:g} mm/week or > {dry_week_percent:g}% dry weeks)",
        fontsize=15,
    )

    first_lon_edge = (longitude[-1] - 360 + longitude[0]) / 2
    lon_edges = np.r_[first_lon_edge, (longitude[:-1] + longitude[1:]) / 2, first_lon_edge + 360]
    lat_edges = np.r_[-90, (latitude[:-1] + latitude[1:]) / 2, 90]
    cyclic_lon = np.append(longitude, longitude[0] + 360)
    cyclic_mask = np.concatenate((grid.landmask, grid.landmask[:, :1]), axis=1)
    if not np.isfinite(mean).any():
        raise ValueError("No grid cell has precipitation for every complete week")
    percentage_edges = np.arange(0, 101, 5)
    percentage_cmap = colormaps["viridis"].resampled(len(percentage_edges) - 1)
    styles = (
        ("Blues", Normalize(0, 5 * WEEK_DAYS, clip=True)),
        (percentage_cmap, BoundaryNorm(percentage_edges, percentage_cmap.N, clip=True)),
    )
    reference_threshold = min(THRESHOLDS, key=lambda threshold: abs(threshold - weekly_cutoff))

    for row, threshold in enumerate(THRESHOLDS):
        mean_above_threshold = np.ma.masked_less_equal(np.ma.masked_invalid(mean), threshold)
        for column, field in enumerate((mean_above_threshold, percentages[row])):
            axis = cast(GeoAxes, axes[row, column])
            cmap, norm = styles[column]
            axis.set_global()
            axis.set_facecolor(MASK_COLOR if column == 0 else "0.75")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.pcolormesh(
                lon_edges, lat_edges, field, transform=coordinates, shading="flat", cmap=cmap, norm=norm,
            )
            if column == 1 and threshold == reference_threshold:
                overlay_pipeline_mask(axis, lon_edges, lat_edges, pipeline_mask)
            axis.contour(
                cyclic_lon, latitude, cyclic_mask, levels=[0.5], colors="0.35",
                linewidths=0.35, transform=coordinates,
            )
        left = cast(GeoAxes, axes[row, 0])
        left.text(-0.025, 0.5, f"≤ {threshold:.2f} mm", transform=left.transAxes, ha="right", va="center", fontsize=11)

    headings = ("Mean weekly accumulation", "Weeks at or below threshold")
    labels = ("Weekly precipitation (mm)", "Weeks (%)")
    for column, ((cmap, norm), heading, label) in enumerate(zip(styles, headings, labels, strict=True)):
        axes[0, column].set_title(heading, fontsize=12)
        figure.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, column],
            orientation="horizontal", label=label, fraction=0.03, pad=0.018,
            ticks=percentage_edges if column == 1 else None, drawedges=column == 1,
        )
    figure.legend(
        handles=[
            Patch(facecolor=MASK_COLOR, edgecolor="none", label="Masked by the row threshold"),
            Patch(
                facecolor=PIPELINE_OVERLAY_COLOR, edgecolor="none",
                label=f"Pipeline mask on the ≤ {reference_threshold:.2f} mm frequency map",
            ),
        ],
        loc="outside upper left", frameon=False,
    )
    return figure


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, metavar="DIR", help="Output directory")
    args = parse_config_args(parser)

    metadata = MetaData(dataset_name="era5", split="train")
    years = metadata.years
    daily = (read_daily_precipitation(metadata, year) for year in years)
    mean, percentages, count = summarize_weeks(daily, metadata.resolution)
    pipeline_mask = load_or_fit_precipitation_mask(metadata, metadata.sim_ids[0])
    title = f"ERA5 total precipitation · Training {years[0]}–{years[-1]} · {count:,} weeks"
    figure = plot(
        MapGrid.read(metadata), mean, percentages, title,
        pipeline_mask=pipeline_mask.numpy(),
        weekly_cutoff=metadata.precipitation_threshold_weekly_mm,
        dry_week_percent=metadata.precipitation_threshold_dry_week_percent,
    )
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "era5_tp_weekly_thresholds.png"
    figure.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
