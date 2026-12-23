"""Plot training-period mean weekly precipitation for ERA5 and all ten CESM2 members.

Run from the repository root:
python -m reports.sanity6 --output /scratch/zgp2ps/s2s_results/sanity_checks

Each map shows the mean of complete 7-day accumulations on its native grid.
Red marks pixels masked by the training preprocessing for that member.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cartopy.crs as ccrs
import numpy as np
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray

from simcast_s2s.common.configs import MetaData, parse_config_args
from simcast_s2s.datapipeline.preprocessing import PrecipitationMask
from simcast_s2s.datapipeline.units import ERA5_TP_TO_DAILY_MM
from scripts.reports.sanity2 import MapGrid, read_year
from scripts.reports.sanity4 import MASK_COLOR


@dataclass(frozen=True)
class MemberMap:
    label: str
    grid: MapGrid
    mean: NDArray[np.float32]
    mask: NDArray[np.bool_]


def summarize_member(metadata: MetaData, sim_id: str, grid: MapGrid) -> MemberMap:
    label = f"{metadata.dataset_name.upper()} {sim_id}"
    print(f"Reading {label} training precipitation ({metadata.start_year}–{metadata.end_year})", flush=True)
    precipitation_mask = PrecipitationMask(metadata)
    daily_mm = (
        read_year(metadata, precipitation_mask.var_name, sim_id, year).numpy() * ERA5_TP_TO_DAILY_MM
        for year in metadata.years
    )
    mean, dry_weeks, total_weeks = precipitation_mask.summarize_weekly_precipitation(daily_mm)
    state = precipitation_mask.state_path(metadata, sim_id)
    if state.is_file():
        mask = precipitation_mask.load_mask(state, metadata.resolution).numpy()
    else:
        mask = precipitation_mask.mask_from_weekly_summary(mean, dry_weeks, total_weeks)
    return MemberMap(label, grid, mean, mask)


def plot(members: list[MemberMap], training_periods: str) -> Figure:
    upper = max(
        float(np.max(member.mean, where=~member.mask, initial=1))
        for member in members
    )
    norm = Normalize(0, upper)
    coordinates = ccrs.PlateCarree()
    figure = Figure(figsize=(15, 11), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(4, 3, subplot_kw={"projection": ccrs.Robinson(central_longitude=180)})
    figure.suptitle(f"Mean weekly precipitation\n{training_periods}")

    mask_cmap = ListedColormap([MASK_COLOR])
    for panel, member in zip(axes.ravel()[:-1], members, strict=True):
        axis = cast(GeoAxes, panel)
        lon, lat = member.grid.longitude, member.grid.latitude
        west_edge = (lon[-1] - 360 + lon[0]) / 2
        lon_edges = np.r_[west_edge, (lon[:-1] + lon[1:]) / 2, west_edge + 360]
        lat_edges = np.r_[-90, (lat[:-1] + lat[1:]) / 2, 90]
        axis.set_global()
        axis.set_title(member.label)
        axis.pcolormesh(
            lon_edges, lat_edges, np.ma.masked_where(member.mask, member.mean),
            transform=coordinates, shading="flat", cmap="Blues", norm=norm,
        )
        axis.pcolormesh(
            lon_edges, lat_edges, np.ma.masked_where(~member.mask, member.mask),
            transform=coordinates, shading="flat", cmap=mask_cmap, vmin=0, vmax=1,
        )
        landmask = member.grid.landmask
        axis.contour(
            np.r_[lon, lon[0] + 360], lat, np.c_[landmask, landmask[:, 0]], levels=[0.5],
            transform=coordinates, colors="0.35", linewidths=0.35,
        )

    legend = axes[-1, -1]
    legend.set_axis_off()
    legend.legend(
        handles=[Patch(facecolor=MASK_COLOR, label="Masked dry pixels")],
        loc="center", frameon=False,
    )
    figure.colorbar(
        ScalarMappable(norm=norm, cmap="Blues"), ax=axes.ravel(),
        orientation="horizontal", fraction=0.035, pad=0.025, label="Mean weekly accumulation (mm/week)",
    )
    return figure


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, metavar="DIR", help="Output directory")
    args = parse_config_args(parser)

    era5 = MetaData("era5", "train")
    cesm2 = MetaData("cesm2", "train")
    if len(era5.sim_ids) != 1 or len(cesm2.sim_ids) != 10:
        parser.error("Expected one ERA5 simulation and ten CESM2 members in the selected configuration")

    members = []
    for metadata in (era5, cesm2):
        grid = MapGrid.read(metadata)
        members.extend(summarize_member(metadata, sim_id, grid) for sim_id in metadata.sim_ids)
    periods = f"Training periods · ERA5 {era5.start_year}–{era5.end_year} · CESM2 {cesm2.start_year}–{cesm2.end_year}"
    figure = plot(members, periods)
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "era5_cesm2_mean_weekly_precipitation.png"
    figure.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
