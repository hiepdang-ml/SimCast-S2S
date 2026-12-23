"""Render 365 calendar-day maps of the mean and sample standard deviation.

Run from the repository root:
python -m scripts.reports.sanity3 --variable tp --fps 10 --output /scratch/zgp2ps/s2s_results/sanity_checks

Each statistic summarizes standardized anomalies over the available years for
one dataset and simulation. Both datasets advance together on a no-leap
calendar, with their own date range shown on every map.
Dry-cell precipitation anomalies are zeroed before computing both statistics.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports.sanity2 import (
    CESM2_NAMES, DAYS_PER_YEAR, MONTH_DAYS, DatasetFrames, MapGrid, MemberFrames,
    StateFiles, VideoFigure, encode, find_encoder, fit_member,
)


def calendar_statistics(member: MemberFrames) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate finite observations by calendar day, one source year at a time."""
    metadata = member.metadata
    shape = (DAYS_PER_YEAR, *metadata.resolution)
    mean = torch.zeros(shape, dtype=torch.float64)
    squared_deviations = torch.zeros_like(mean)
    count = torch.zeros(shape, dtype=torch.int32)
    for year in range(metadata.detrend_start_year, metadata.detrend_end_year + 1):
        anomalies = member.read(year)[1]
        for start in range(0, DAYS_PER_YEAR, 32):
            days = slice(start, start + 32)
            values = anomalies[days].double()
            valid = torch.isfinite(values)
            count[days].add_(valid)
            delta = torch.where(valid, values - mean[days], 0.0)
            mean[days].add_(delta / count[days].clamp_min(1))
            residual = torch.where(valid, values - mean[days], 0.0)
            squared_deviations[days].addcmul_(delta, residual)

    std = squared_deviations.div_((count - 1).clamp_min_(1)).clamp_min_(0).sqrt_()
    mean.masked_fill_(count == 0, float("nan"))
    std.masked_fill_(count < 2, float("nan"))
    return mean.float(), std.float()


class CalendarFrames:
    count = DAYS_PER_YEAR

    def __init__(self, metadata: MetaData, fields: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.metadata = metadata
        self.fields = fields

    def frame(self, index: int) -> tuple[str, list[tuple[torch.Tensor, torch.Tensor]]]:
        day = MONTH_DAYS[index]
        first = f"{day}/{self.metadata.detrend_start_year:04d}"
        last = f"{day}/{self.metadata.detrend_end_year:04d}"
        label = first if first == last else f"{first} – {last}"
        return label, [(mean[index], std[index]) for mean, std in self.fields]


def calendar_figure(title: str, groups: list[tuple[MapGrid, list[str]]]) -> VideoFigure:
    mean_range = (-0.5, 0.5)
    scene = VideoFigure(title, groups, mean_range)
    styles = (
        ("Mean", "RdBu_r", Normalize(*mean_range)),
        ("Std", "RdBu_r", TwoSlopeNorm(vmin=0, vcenter=1, vmax=2)),
    )
    map_axes = set()
    for panels, (_, labels) in zip(scene.groups, groups, strict=True):
        for index, panel in enumerate(panels):
            kind, cmap, norm = styles[index % 2]
            panel.axis.set_title(f"{labels[index // 2]} · {kind}", fontsize=10, pad=14)
            panel.image.set_cmap(cmap)
            panel.image.set_norm(norm)
            map_axes.add(panel.axis)

    colorbar_axes = [axis for axis in scene.figure.axes if axis not in map_axes]
    for axis, (kind, cmap, norm) in zip(colorbar_axes, styles, strict=True):
        axis.clear()
        colorbar = scene.figure.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=axis,
            orientation="horizontal", label=kind, extend="neither",
        )
        if kind == "Mean":
            ticks = (-0.5, -0.25, 0, 0.25, 0.5)
            colorbar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    scene.canvas.draw()
    scene.background = scene.canvas.copy_from_bbox(scene.figure.bbox)
    return scene


def make_video(
    names: tuple[str, str], metadata: tuple[MetaData, MetaData], output: Path, fps: int, encoder: str,
) -> None:
    era_name, cesm_name = names
    filename = f"{era_name}_{cesm_name}_mean_std.mp4"
    with TemporaryDirectory(prefix=".sanity3-", dir=output) as directory:
        work = Path(directory)
        datasets: list[CalendarFrames] = []
        for config, var_name in zip(metadata, names, strict=True):
            fields: list[tuple[torch.Tensor, torch.Tensor]] = []
            for sim_id in config.sim_ids:
                files = StateFiles.for_member(config, var_name, sim_id)
                if not files.has_trend_and_statistics():
                    files = fit_member(config, var_name, sim_id, work / config.dataset_name)
                print(f"Aggregating calendar days for {config.dataset_name}/{sim_id}/{var_name}", flush=True)
                fields.append(calendar_statistics(MemberFrames(config, var_name, sim_id, files)))
            datasets.append(CalendarFrames(config, fields))

        groups = [
            (MapGrid.read(metadata[0]), ["ERA5 reanalysis"]),
            (MapGrid.read(metadata[1]), [f"CESM2 {sim_id}" for sim_id in metadata[1].sim_ids]),
        ]
        title = f"{era_name} / {cesm_name} · Standardized anomalies by calendar day"
        if era_name in metadata[0].var_table["precip"]:
            title += " · Dry cells zeroed"
        scene = calendar_figure(title, groups)
        path = work / filename
        # The shared encoder only uses the count and frame interface of each dataset.
        encode(path, encoder, fps, scene, cast(list[DatasetFrames], datasets))
        path.replace(output / filename)
    print(f"Saved {output / filename}", flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variable", action="append", required=True, metavar="VAR", help="ERA5 or CESM2 variable name")
    parser.add_argument("--fps", type=int, default=30, help="Calendar days shown per second (default: 30)")
    parser.add_argument("--output", type=Path, required=True, metavar="DIR", help="Directory for the MP4")
    parser.add_argument("--ffmpeg", help="Path to an FFmpeg executable with libx264")
    args = parse_config_args(parser)
    if len(args.variable) != 1:
        parser.error("Specify --variable exactly once")
    if args.fps < 1:
        parser.error("--fps must be positive")

    metadata = (MetaData("era5", "train"), MetaData("cesm2", "train"))
    era_config, cesm_config = metadata
    variable: str = args.variable[0]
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
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    make_video(names, metadata, args.output, args.fps, encoder)


if __name__ == "__main__":
    main()
