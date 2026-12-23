"""Plot four diffusion noise levels for the same ERA5 precipitation anomaly map."""

from argparse import ArgumentParser
from datetime import date, timedelta
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import CenteredNorm
from matplotlib.collections import QuadMesh

from simcast_s2s.common.configs import MetaData, parse_config_args
from simcast_s2s.datapipeline.dataset import ERA5
from simcast_s2s.datapipeline.readers import ERA5_CoordinatesReader


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sample-index", type=int, default=0, help="ERA5 test sample index")
    parser.add_argument(
        "--noise-levels", type=float, nargs=4, default=(1, 0.9, 0.65, 0),
        metavar=("FIRST", "SECOND", "THIRD", "FOURTH"),
        help="Four decreasing noise weights from left to right (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=7341, help="Seed for the shared Gaussian noise")
    parser.add_argument("--output", type=Path, default=Path("diffusion_demo.png"))
    args = parse_config_args(parser)
    first, second, third, fourth = args.noise_levels
    if not 1 >= first > second > third > fourth >= 0:
        parser.error("--noise-levels must be strictly decreasing and between 0 and 1")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    metadata = MetaData(dataset_name="era5", split="test")
    dataset = ERA5(metadata=metadata)
    if not 0 <= args.sample_index < len(dataset):
        parser.error(f"--sample-index must be between 0 and {len(dataset) - 1}")
    if metadata.n_output_days < 7:
        parser.error("the ERA5 export must contain at least seven target days per sample")

    sample, _, _, _, target = dataset[args.sample_index]
    precipitation = target[:7, ..., metadata.output_vars.index("tp")].mean(dim=0).numpy()
    latitudes, longitudes = ERA5_CoordinatesReader(resolution=metadata.resolution).tensors
    latitudes = latitudes.numpy()
    longitudes = longitudes.numpy()

    spread = float(np.std(precipitation[np.isfinite(precipitation)], dtype=np.float64))
    if not np.isfinite(spread) or spread == 0:
        parser.error("the selected precipitation field must have finite, nonconstant values")
    gaussian = np.random.default_rng(args.seed).standard_normal(precipitation.shape) * spread

    projection = ccrs.Robinson(central_longitude=180)
    data_crs = ccrs.PlateCarree()
    norm = CenteredNorm(vcenter=0, halfrange=2.5 * spread)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), subplot_kw={"projection": projection})
    fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.23, wspace=0.07)

    mesh: QuadMesh | None = None
    for ax, noise_weight in zip(axes, args.noise_levels):
        # noise_weight = sqrt(1 - alpha_bar) in the forward diffusion equation.
        noisy = np.sqrt(1 - noise_weight**2) * precipitation + noise_weight * gaussian
        mesh = ax.pcolormesh(
            longitudes, latitudes, noisy, transform=data_crs, shading="auto",
            cmap="RdBu", norm=norm, rasterized=True,
        )
        ax.set_global()
        ax.coastlines(resolution="110m", color="#303539", linewidth=0.45)
        ax.spines["geo"].set_linewidth(0.55)
        ax.set_title(f"Noise weight {noise_weight:g}", fontsize=13, pad=9)

    start = date.fromisoformat(sample.out_startdate.replace("/", "-"))
    end = start + timedelta(days=6)
    fig.suptitle("Diffusion of precipitation anomalies", fontsize=19, fontweight="semibold", y=0.975)
    fig.text(0.5, 0.86, f"ERA5 weekly mean · {start:%d %b %Y} to {end:%d %b %Y}", ha="center", fontsize=11)
    colorbar_ax = fig.add_axes((0.34, 0.145, 0.32, 0.035))
    assert mesh is not None
    fig.colorbar(
        mesh, cax=colorbar_ax, orientation="horizontal", extend="both",
        label="Standardized precipitation anomaly",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=250)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
