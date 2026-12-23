"""Render one MP4 for a variable with daily ERA5 and CESM2 raw and standardized maps.

Run from the repository root:
python -m scripts.reports.sanity2 --variable tp --fps 30 --output /scratch/zgp2ps/s2s_results/sanity_checks

Variable names from either dataset are accepted. A working FFmpeg with libx264
is required. Use --ffmpeg to select an executable.

Each timeline starts at its configured first year, skips February 29, and
holds its final day until the other timeline ends. The report uses saved
preprocessing state when available and fits missing state one member at a time.
Precipitation anomalies at dry cells identified from training are set to zero.
"""

from argparse import ArgumentParser
from contextlib import suppress
from copy import copy
from dataclasses import dataclass, replace
from datetime import date, timedelta
from importlib import import_module, util
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen, run
from tempfile import TemporaryDirectory
from typing import cast

import cartopy.crs as ccrs
import numpy as np
import torch
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.text import Text
from numpy.typing import NDArray

from simcast_s2s.common.configs import MetaData, parse_config_args
from simcast_s2s.datapipeline.container import VariableContainer
from simcast_s2s.datapipeline.preprocessing import Detrender, FunctionalTransform, PrecipitationMask, SeasonalCycle, Standardization, TrendLine
from simcast_s2s.datapipeline.readers import cesm2, era5
from simcast_s2s.datapipeline.units import SECONDS_PER_HOUR


DAYS_PER_YEAR = 365
MONTH_DAYS = tuple(
    (date(2001, 1, 1) + timedelta(days=day)).strftime("%m/%d")
    for day in range(DAYS_PER_YEAR)
)
CESM2_NAMES = {
    "w500": "OMEGA500",
    "msl": "PSL",
    "skt": "TS",
    "avgtnlwrf": "FLUT",
    "tcwv": "TMQ",
    "tp": "PRECT",
}


def read_year(metadata: MetaData, var_name: str, sim_id: str, year: int) -> torch.Tensor:
    """Read a complete no-leap year using the exporter's grid and unit conversions."""
    if metadata.dataset_name == "era5":
        path = metadata.array_root / var_name / f"{var_name}_{year}.nc"
        time_dim = "valid_time"
        with xr.open_dataarray(path, engine="netcdf4") as data:
            series = data.sortby(time_dim).transpose(time_dim, "latitude", "longitude").load()
    else:
        path = cesm2.DataReader(var_name=var_name, sim_id=sim_id, year=year).filepath
        time_dim = "time"
        with xr.open_dataset(path, engine="netcdf4") as data:
            series = data[var_name].sel(time=data.time.dt.year == year)
            series = series.sortby(time_dim).transpose(time_dim, "lat", "lon").load()
        series = cesm2.CESM2Utilities.convert_to_era5_definition(var_name, series.astype(np.float32))

    time = series[time_dim]
    if tuple(time.dt.strftime("%m/%d").values) != MONTH_DAYS or not (time.dt.year.values == year).all():
        raise ValueError(f"Expected 365 ordered days for {metadata.dataset_name}/{sim_id}/{var_name}/{year}")
    if series.shape != (DAYS_PER_YEAR, *metadata.resolution):
        raise ValueError(f"Unexpected grid {series.shape} in {path}")
    return torch.from_numpy(series.to_numpy().astype(np.float32, copy=False))


def load_or_fit_precipitation_mask(
    metadata: MetaData, sim_id: str, path: Path | None = None,
) -> torch.Tensor:
    """Load this member's saved training mask or fit it in memory."""
    if path is None:
        path = PrecipitationMask.state_path(metadata, sim_id)
    if path.is_file():
        return PrecipitationMask.load_mask(path, metadata.resolution)

    print(f"Fitting the precipitation mask for {metadata.dataset_name}/{sim_id}", flush=True)
    member = copy(metadata)
    member.sim_ids = [sim_id]
    precipitation_mask = PrecipitationMask(member)
    precipitation_mask.fit(
        lambda member_id, year: read_year(member, precipitation_mask.var_name, member_id, year),
    )
    return precipitation_mask.masks[sim_id]


@dataclass(frozen=True)
class StateFiles:
    trend: Path
    seasonal: Path
    standardization: Path
    precipitation_mask: Path | None = None

    @classmethod
    def for_member(cls, metadata: MetaData, var_name: str, sim_id: str) -> "StateFiles":
        return cls(
            Detrender.state_path(metadata, var_name, sim_id),
            SeasonalCycle.state_path(metadata, var_name, sim_id),
            Standardization.state_path(metadata, var_name, sim_id),
            PrecipitationMask.state_path(metadata, sim_id)
            if var_name in metadata.var_table["precip"] else None,
        )

    def has_trend_and_statistics(self) -> bool:
        return all(path.is_file() for path in (self.trend, self.seasonal, self.standardization))


def member_metadata(metadata: MetaData, sim_id: str, years: list[int], directory: Path) -> MetaData:
    member = copy(metadata)
    member.sim_ids = [sim_id]
    member.years = years
    member.start_year, member.end_year = years[0], years[-1]
    member.n_years = len(years)
    member.combinations = [(sim_id, year) for year in years]
    member.detrender_state_directory = directory
    member.seasonal_state_directory = directory
    member.standardization_state_directory = directory
    member.precipitation_mask_state_directory = directory
    return member


def fit_member(
    metadata: MetaData, var_name: str, sim_id: str, directory: Path,
) -> StateFiles:
    """Fit full-period trends and training-only normalization for one simulation."""
    print(f"Fitting {metadata.dataset_name}/{sim_id}/{var_name}", flush=True)
    years = list(range(metadata.detrend_start_year, metadata.detrend_end_year + 1))
    train = member_metadata(metadata, sim_id, metadata.years, directory)
    full = member_metadata(metadata, sim_id, years, directory)
    functional = FunctionalTransform(metadata)
    detrend = Detrender(full)

    means = VariableContainer(var_name, full)
    training = VariableContainer(var_name, train)
    train_years: set[int] = set(train.years)

    def read_and_record(year: int) -> torch.Tensor:
        raw: torch.Tensor = read_year(metadata, var_name, sim_id, year)
        transformed: torch.Tensor = functional.transform(raw, var_name=var_name)
        means.set(sim_id, year, transformed.mean(dim=0, keepdim=True))
        if year in train_years:
            training.set(sim_id, year, transformed)
        return raw

    files = StateFiles.for_member(train, var_name, sim_id)
    recorded_years: set[int] = set()
    if files.precipitation_mask is not None:
        saved_mask_path = PrecipitationMask.state_path(metadata, sim_id)
        if saved_mask_path.is_file():
            files = replace(files, precipitation_mask=saved_mask_path)
        else:
            precipitation_mask = PrecipitationMask(train)
            precipitation_mask.fit(lambda _sim_id, year: read_and_record(year))
            precipitation_mask.save_state()
            recorded_years.update(train.years)
    for year in full.years:
        if year not in recorded_years:
            read_and_record(year)
    detrend.fit(means)
    del means

    detrend.transform(training)
    seasonal = SeasonalCycle(train)
    seasonal.fit(training, train_metadata=train)
    seasonal.save_state(train)
    cycle = seasonal.seasonal_cycles[var_name][sim_id]
    for year in train.years:
        cast(torch.Tensor, training.get(sim_id, year)).sub_(cycle)
    standardization = Standardization(train)
    standardization.fit(training, train_metadata=train)
    standardization.save_state(train)
    return files


class MemberFrames:
    def __init__(self, metadata: MetaData, var_name: str, sim_id: str, files: StateFiles) -> None:
        self.metadata = metadata
        self.var_name = var_name
        self.sim_id = sim_id
        self.functional = FunctionalTransform(metadata)
        self.trend = cast(dict[int, TrendLine], torch.load(files.trend, weights_only=True, mmap=True))
        self.seasonal = cast(torch.Tensor, torch.load(files.seasonal, weights_only=True, mmap=True))
        std = cast(torch.Tensor, torch.load(files.standardization, weights_only=True, mmap=True))
        expected_years = set(range(metadata.detrend_start_year, metadata.detrend_end_year + 1))
        if self.trend.keys() != expected_years or self.seasonal.shape != std.shape or std.shape != (
            DAYS_PER_YEAR, *metadata.resolution,
        ):
            raise ValueError(f"Unexpected fitted state for {metadata.dataset_name}/{sim_id}/{var_name}")
        self.scale = torch.where(std == 0, 1.0, std)
        self.precipitation_mask: torch.Tensor | None = (
            load_or_fit_precipitation_mask(metadata, sim_id, files.precipitation_mask)
            if files.precipitation_mask is not None else None
        )

    def read(self, year: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw = read_year(self.metadata, self.var_name, self.sim_id, year)
        line = self.trend[year]
        trend = (line["a"] + year * line["b"]).to(raw.dtype)
        standardized = self.functional.transform(raw, var_name=self.var_name) - trend
        standardized.sub_(self.seasonal).div_(self.scale)
        if self.precipitation_mask is not None:
            standardized.masked_fill_(self.precipitation_mask, 0)
        return raw, standardized


class DatasetFrames:
    def __init__(self, metadata: MetaData, members: list[MemberFrames]) -> None:
        self.metadata = metadata
        self.members = members
        self.count = (metadata.detrend_end_year - metadata.detrend_start_year + 1) * DAYS_PER_YEAR
        self.year = metadata.detrend_start_year
        self.fields = [member.read(self.year) for member in members]

    def frame(self, index: int) -> tuple[str, list[tuple[torch.Tensor, torch.Tensor]]]:
        year_offset, day = divmod(index, DAYS_PER_YEAR)
        year = self.metadata.detrend_start_year + year_offset
        if year != self.year:
            self.fields = [member.read(year) for member in self.members]
            self.year = year
        return f"{MONTH_DAYS[day]}/{year:04d}", [
            (raw[day], standardized[day]) for raw, standardized in self.fields
        ]


@dataclass(frozen=True)
class MapGrid:
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    landmask: NDArray[np.float32]

    @classmethod
    def read(cls, metadata: MetaData) -> "MapGrid":
        if metadata.dataset_name == "era5":
            latitude, longitude = era5.CoordinatesReader(metadata.resolution).tensors
            landmask = era5.LandmaskReader(metadata.resolution).tensor
        else:
            latitude, longitude = cesm2.CoordinatesReader().tensors
            landmask = cesm2.LandmaskReader().tensor
        return cls(latitude.double().numpy(), longitude.double().numpy(), landmask.float().numpy())


def nearest_indices(coordinates: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.intp]:
    upper = coordinates.searchsorted(values).clip(1, len(coordinates) - 1)
    lower = upper - 1
    return np.where(values - coordinates[lower] <= coordinates[upper] - values, lower, upper)


class ProjectedGrid:
    """Cache the native-cell lookup for the fixed Robinson map pixels."""

    def __init__(self, grid: MapGrid, projection: ccrs.Robinson, data_crs: ccrs.PlateCarree) -> None:
        self.grid = grid
        lon, lat = grid.longitude, grid.latitude
        if np.any(np.diff(lon) <= 0) or np.any(np.diff(lat) <= 0):
            raise ValueError("Expected increasing latitude and longitude coordinates")
        x_min, x_max = projection.x_limits
        y_min, y_max = projection.y_limits
        self.extent = (x_min, x_max, y_min, y_max)
        width = 320
        height = round(width * (y_max - y_min) / (x_max - x_min))
        x = x_min + (np.arange(width) + 0.5) * (x_max - x_min) / width
        y = y_min + (np.arange(height) + 0.5) * (y_max - y_min) / height
        xx, yy = np.meshgrid(x, y)
        positions = data_crs.transform_points(projection, xx, yy)
        self.outside = ~np.isfinite(positions[..., :2]).all(axis=-1)
        source_lon = np.where(self.outside, lon[0], positions[..., 0])
        source_lat = np.where(self.outside, lat[0], positions[..., 1])
        wrapped_lon = (source_lon - lon[0]) % 360 + lon[0]
        self.columns = nearest_indices(np.append(lon, lon[0] + 360), wrapped_lon) % len(lon)
        self.rows = nearest_indices(lat, source_lat)

    def project(self, field: torch.Tensor) -> np.ma.MaskedArray:
        return np.ma.array(field.numpy()[self.rows, self.columns], mask=self.outside)


@dataclass
class MapPanel:
    axis: GeoAxes
    image: AxesImage
    coast: Artist
    date_label: Text
    projected: ProjectedGrid

    def update(self, field: torch.Tensor, frame_date: str) -> None:
        self.image.set_data(self.projected.project(field))
        self.date_label.set_text(frame_date)

    def draw(self) -> None:
        for artist in (self.image, self.coast, self.date_label):
            self.axis.draw_artist(artist)


class VideoFigure:
    def __init__(
        self, title: str, groups: list[tuple[MapGrid, list[str]]], raw_range: tuple[float, float],
    ) -> None:
        self.figure = Figure(figsize=(19.2, 10.8), dpi=100)
        self.canvas = FigureCanvasAgg(self.figure)
        lon = groups[0][0].longitude
        data_crs = ccrs.PlateCarree()
        projection = ccrs.Robinson(central_longitude=int((lon.min() + lon.max()) / 2))
        datasets = sum(len(labels) for _, labels in groups)
        nrows = (datasets + 2) // 3
        layout = self.figure.add_gridspec(
            nrows, 6, left=0.025, right=0.975, bottom=0.11, top=0.91, hspace=0.32, wspace=0.065,
        )
        styles = (
            ("Raw", "viridis", Normalize(*raw_range)),
            ("Standardized anomaly", "RdBu", Normalize(-3, 3)),
        )
        self.groups: list[list[MapPanel]] = []
        member_index = 0
        for grid, labels in groups:
            projected = ProjectedGrid(grid, projection, data_crs)
            cyclic_lon = np.append(grid.longitude, grid.longitude[0] + 360)
            cyclic_mask = np.concatenate((grid.landmask, grid.landmask[:, :1]), axis=1)
            group: list[MapPanel] = []
            for label in labels:
                row, pair = divmod(member_index, 3)
                for column, (kind, cmap, norm) in enumerate(styles, start=2 * pair):
                    axis = cast(GeoAxes, self.figure.add_subplot(layout[row, column], projection=projection))
                    axis.set_global()
                    axis.set_xticks([])
                    axis.set_yticks([])
                    axis.set_title(f"{label} · {kind}", fontsize=10, pad=14)
                    image = axis.imshow(
                        np.ma.masked_all(projected.outside.shape), origin="lower", extent=projected.extent,
                        interpolation="nearest", cmap=cmap, norm=norm, animated=True,
                    )
                    coast = axis.contour(
                        cyclic_lon, grid.latitude, cyclic_mask, levels=[0.5],
                        colors="black", linewidths=0.45, transform=data_crs,
                    )
                    coast.set_animated(True)
                    date_label = axis.text(
                        0.5, 1.015, "", transform=axis.transAxes, ha="center", va="bottom",
                        fontsize=9, animated=True,
                    )
                    group.append(MapPanel(axis, image, coast, date_label, projected))
                member_index += 1
            self.groups.append(group)

        for left, (kind, cmap, norm) in zip((0.13, 0.56), styles, strict=True):
            cax = self.figure.add_axes((left, 0.055, 0.31, 0.015))
            self.figure.colorbar(
                ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                orientation="horizontal", label=kind, extend="max" if kind == "Raw" else "both",
            )
        self.figure.suptitle(title, fontsize=20, y=0.985)
        self.canvas.draw()
        self.background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.frozen: set[int] = set()

    def update(self, group: int, frame_date: str, fields: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        layers = (field for pair in fields for field in pair)
        for panel, field in zip(self.groups[group], layers, strict=True):
            panel.update(field, frame_date)

    def freeze(self, group: int) -> None:
        self.canvas.restore_region(self.background)
        for panel in self.groups[group]:
            panel.draw()
        self.background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.frozen.add(group)

    def draw(self) -> memoryview:
        self.canvas.restore_region(self.background)
        for index, group in enumerate(self.groups):
            if index not in self.frozen:
                for panel in group:
                    panel.draw()
        return self.canvas.buffer_rgba()


def find_encoder(explicit: str | None) -> str:
    candidates = [explicit] if explicit else [which("ffmpeg")]
    if explicit is None and util.find_spec("imageio_ffmpeg") is not None:
        with suppress(OSError, RuntimeError):
            candidates.append(import_module("imageio_ffmpeg").get_ffmpeg_exe())
    for candidate in candidates:
        if candidate:
            try:
                encoders = run([candidate, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
            except OSError:
                continue
            if encoders.returncode == 0 and "libx264 " in encoders.stdout:
                return candidate
    raise RuntimeError("A working FFmpeg with libx264 is required. Pass its executable with --ffmpeg.")


def encode(
    path: Path, encoder: str, fps: int, scene: VideoFigure, datasets: list[DatasetFrames],
) -> None:
    width, height = scene.canvas.get_width_height()
    command = [
        encoder, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    total = max(dataset.count for dataset in datasets)
    frame_dates = [""] * len(datasets)
    with Popen(command, stdin=PIPE) as process:
        assert process.stdin is not None
        try:
            for index in range(total):
                for group, dataset in enumerate(datasets):
                    if index < dataset.count:
                        frame_date, fields = dataset.frame(index)
                        scene.update(group, frame_date, fields)
                        frame_dates[group] = frame_date
                    elif index == dataset.count:
                        scene.freeze(group)
                process.stdin.write(scene.draw())
                if index % DAYS_PER_YEAR == 0:
                    print(f"Frame {index + 1:,}/{total:,} · ERA5 {frame_dates[0]} · CESM2 {frame_dates[1]}", flush=True)
            process.stdin.close()
        except BaseException:
            process.kill()
            with suppress(BrokenPipeError):
                process.stdin.close()
            process.wait()
            raise
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg failed to encode {path.name}")


def make_video(
    names: tuple[str, str], metadata: tuple[MetaData, MetaData], grids: list[MapGrid],
    output: Path, fps: int, encoder: str,
) -> None:
    era_name, cesm_name = names
    filename = f"{era_name}_{cesm_name}_raw_anomalies.mp4"
    with TemporaryDirectory(prefix=".sanity2-", dir=output) as directory:
        work = Path(directory)
        member_files: list[list[StateFiles]] = []
        for config, var_name in zip(metadata, names, strict=True):
            files_for_dataset: list[StateFiles] = []
            for sim_id in config.sim_ids:
                files = StateFiles.for_member(config, var_name, sim_id)
                if not files.has_trend_and_statistics():
                    files = fit_member(config, var_name, sim_id, work / config.dataset_name)
                files_for_dataset.append(files)
            member_files.append(files_for_dataset)

        datasets = [
            DatasetFrames(config, [
                MemberFrames(config, var_name, sim_id, files)
                for sim_id, files in zip(config.sim_ids, files_for_dataset, strict=True)
            ])
            for config, var_name, files_for_dataset in zip(metadata, names, member_files, strict=True)
        ]
        groups = [
            (grids[0], ["ERA5 reanalysis"]),
            (grids[1], [f"CESM2 {sim_id}" for sim_id in metadata[1].sim_ids]),
        ]
        raw_max: float = 3e-7 * SECONDS_PER_HOUR if era_name == "tp" else 3e-7
        title = f"{era_name} / {cesm_name}"
        if era_name in metadata[0].var_table["precip"]:
            title += " · Dry cells zeroed in standardized anomalies"
        scene = VideoFigure(title, groups, (0, raw_max))
        path = work / filename
        encode(path, encoder, fps, scene, datasets)
        path.replace(output / filename)
    print(f"Saved {output / filename}", flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variable", action="append", required=True, metavar="VAR", help="ERA5 or CESM2 variable name")
    parser.add_argument("--fps", type=int, default=30, help="Days shown per second (default: 30)")
    parser.add_argument("--output", type=Path, required=True, metavar="DIR", help="Directory for MP4 files")
    parser.add_argument("--ffmpeg", help="Path to an FFmpeg executable with libx264")
    args = parse_config_args(parser)
    if len(args.variable) != 1:
        parser.error("Specify --variable exactly once")
    variable: str = args.variable[0]
    if args.fps < 1:
        parser.error("--fps must be positive")

    metadata = (MetaData("era5", "train"), MetaData("cesm2", "train"))
    era_config, cesm_config = metadata
    aliases: dict[str, tuple[str, str]] = {}
    for era_name in era_config.var_names:
        cesm_name = CESM2_NAMES.get(era_name, era_name.upper())
        if cesm_name in cesm_config.var_names:
            aliases[era_name.casefold()] = aliases[cesm_name.casefold()] = (era_name, cesm_name)
    names = aliases.get(variable.casefold())
    if names is None:
        parser.error(f"Unknown variable {variable!r}. Choose from {', '.join(sorted(aliases))}.")

    try:
        encoder = find_encoder(args.ffmpeg)
    except RuntimeError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    grids = [MapGrid.read(config) for config in metadata]
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    make_video(names, metadata, grids, args.output, args.fps, encoder)


if __name__ == "__main__":
    main()
