"""Map ERA5 training precipitation masked by either of two dry conditions.

Run from the repository root:
python -m scripts.reports.sanity5 --output /scratch/zgp2ps/s2s_results/sanity_checks

A pixel is masked when its mean weekly accumulation is at or below the row
threshold, or when the share of dry weeks exceeds the column threshold. Dry
weeks use the configured precipitation cutoff. The fitted pipeline mask is
shown in the highlighted panel.
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import cast

import cartopy.crs as ccrs
import numpy as np
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from numpy.typing import NDArray

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports.sanity2 import MapGrid, load_or_fit_precipitation_mask
from scripts.reports.sanity4 import (
    MASK_COLOR, PIPELINE_OVERLAY_COLOR, THRESHOLDS, WEEK_DAYS, overlay_pipeline_mask,
    read_daily_precipitation, summarize_weeks,
)


PERCENTAGE_THRESHOLDS = (90, 92.5, 95, 97.5, 100)


def plot(
    grid: MapGrid, mean: NDArray[np.float64], dry_weeks: NDArray[np.float64], week_count: int, title: str,
    *, pipeline_mask: NDArray[np.bool_], weekly_cutoff: float, dry_week_percent: float,
) -> Figure:
    if not np.isfinite(mean).any():
        raise ValueError("No grid cell has precipitation for every complete week")

    longitude = grid.longitude
    latitude = grid.latitude
    center = int((longitude.min() + longitude.max()) / 2)
    projection = ccrs.Robinson(central_longitude=center)
    coordinates = ccrs.PlateCarree()
    figure = Figure(figsize=(5 * len(PERCENTAGE_THRESHOLDS), 2.6 * len(THRESHOLDS) + 1.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(THRESHOLDS), len(PERCENTAGE_THRESHOLDS), subplot_kw={"projection": projection})
    figure.suptitle(
        f"{title}\nDry weeks have ≤ {weekly_cutoff:g} mm of precipitation"
        f" · Pipeline mask (mean ≤ {weekly_cutoff:g} mm/week or > {dry_week_percent:g}% dry weeks)",
        fontsize=15,
    )

    first_lon_edge = (longitude[-1] - 360 + longitude[0]) / 2
    lon_edges = np.r_[first_lon_edge, (longitude[:-1] + longitude[1:]) / 2, first_lon_edge + 360]
    lat_edges = np.r_[-90, (latitude[:-1] + latitude[1:]) / 2, 90]
    cyclic_lon = np.append(longitude, longitude[0] + 360)
    cyclic_mask = np.concatenate((grid.landmask, grid.landmask[:, :1]), axis=1)
    norm = Normalize(0, 5 * WEEK_DAYS, clip=True)
    mean = np.ma.masked_invalid(mean)
    dry_masks = [100 * dry_weeks > cutoff * week_count for cutoff in PERCENTAGE_THRESHOLDS]
    reference_threshold = min(THRESHOLDS, key=lambda threshold: abs(threshold - weekly_cutoff))
    reference_percent = min(PERCENTAGE_THRESHOLDS, key=lambda cutoff: abs(cutoff - dry_week_percent))
    exact_match = reference_threshold == weekly_cutoff and reference_percent == dry_week_percent

    for row, threshold in enumerate(THRESHOLDS):
        mean_mask = mean <= threshold
        for column, (cutoff, dry_mask) in enumerate(zip(PERCENTAGE_THRESHOLDS, dry_masks, strict=True)):
            axis = cast(GeoAxes, axes[row, column])
            highlight = threshold == reference_threshold and cutoff == reference_percent
            mask = pipeline_mask if highlight and exact_match else mean_mask | dry_mask
            field = np.ma.masked_where(mask, mean)
            axis.set_global()
            axis.set_facecolor(MASK_COLOR)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.pcolormesh(
                lon_edges, lat_edges, field, transform=coordinates, shading="flat", cmap="Blues", norm=norm,
            )
            axis.contour(
                cyclic_lon, latitude, cyclic_mask, levels=[0.5], colors="0.35",
                linewidths=0.35, transform=coordinates,
            )
            if highlight:
                if not exact_match:
                    overlay_pipeline_mask(axis, lon_edges, lat_edges, pipeline_mask)
                axis.add_patch(Rectangle(
                    (-0.015, -0.03), 1.03, 1.06, transform=axis.transAxes,
                    fill=False, edgecolor="red", linewidth=2, clip_on=False, zorder=10,
                ))
        left = cast(GeoAxes, axes[row, 0])
        left.text(-0.025, 0.5, f"≤ {threshold:.2f} mm", transform=left.transAxes, ha="right", va="center", fontsize=11)

    for column, cutoff in enumerate(PERCENTAGE_THRESHOLDS):
        axes[0, column].set_title(f"> {cutoff}% dry weeks", fontsize=12)
    figure.colorbar(
        ScalarMappable(norm=norm, cmap="Blues"), ax=axes.ravel(),
        orientation="horizontal", label="Mean weekly accumulation (mm)", fraction=0.02, pad=0.018,
    )
    handles = [Patch(facecolor=MASK_COLOR, edgecolor="none", label="Masked by either cutoff")]
    if exact_match:
        handles.append(Patch(facecolor="none", edgecolor="red", label="Configured pipeline mask"))
    else:
        handles.append(Patch(facecolor=PIPELINE_OVERLAY_COLOR, edgecolor="none", label="Pipeline mask overlay"))
    figure.legend(handles=handles, loc="outside upper left", frameon=False)
    return figure


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, metavar="DIR", help="Output directory")
    args = parse_config_args(parser)

    metadata = MetaData(dataset_name="era5", split="train")
    years = metadata.years
    daily = (read_daily_precipitation(metadata, year) for year in years)
    weekly_cutoff = metadata.precipitation_threshold_weekly_mm
    mean, percentages, count = summarize_weeks(daily, metadata.resolution, thresholds=(weekly_cutoff,))
    # Compare integer week counts so a rounded percentage cannot exceed an equal cutoff.
    dry_weeks = np.rint(percentages[0] * count / 100)
    pipeline_mask = load_or_fit_precipitation_mask(metadata, metadata.sim_ids[0])
    title = f"ERA5 total precipitation · Training {years[0]}–{years[-1]} · {count:,} weeks"
    figure = plot(
        MapGrid.read(metadata), mean, dry_weeks, count, title,
        pipeline_mask=pipeline_mask.numpy(),
        weekly_cutoff=weekly_cutoff,
        dry_week_percent=metadata.precipitation_threshold_dry_week_percent,
    )
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "era5_tp_weekly_union_masks.png"
    figure.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
