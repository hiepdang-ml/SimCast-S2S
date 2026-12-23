"""Mark a dataset grid point on a Robinson map.

Run from the repository root:
python -m scripts.reports.location --dataset era5 --lat-index 80 --lon-index 15 --output /scratch/zgp2ps/s2s_results/sanity_checks
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import cast

import cartopy.crs as ccrs
import numpy as np
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from simcast_s2s.common.configs import MetaData, parse_config_args
from scripts.reports.sanity2 import MapGrid


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lat-index", type=int, required=True, help="Zero-based latitude index")
    parser.add_argument("--lon-index", type=int, required=True, help="Zero-based longitude index")
    parser.add_argument("--dataset", choices=("era5", "cesm2"), required=True, help="Grid to use")
    parser.add_argument("--output", type=Path, default=Path("."), metavar="DIR", help="Output directory (default: current directory)")
    args = parse_config_args(parser)

    metadata = MetaData(dataset_name=args.dataset, split="train")
    height, width = metadata.resolution
    if not 0 <= args.lat_index < height:
        parser.error(f"--lat-index must be between 0 and {height - 1}")
    if not 0 <= args.lon_index < width:
        parser.error(f"--lon-index must be between 0 and {width - 1}")

    grid = MapGrid.read(metadata)
    latitude = float(grid.latitude[args.lat_index])
    longitude = float(grid.longitude[args.lon_index])
    center = int((grid.longitude.min() + grid.longitude.max()) / 2)
    projection = ccrs.Robinson(central_longitude=center)
    coordinates = ccrs.PlateCarree()

    figure = Figure(figsize=(10, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = cast(GeoAxes, figure.add_subplot(projection=projection))
    axis.set_global()
    axis.set_xticks([])
    axis.set_yticks([])
    cyclic_lon = np.append(grid.longitude, grid.longitude[0] + 360)
    cyclic_mask = np.concatenate((grid.landmask, grid.landmask[:, :1]), axis=1)
    axis.contour(
        cyclic_lon, grid.latitude, cyclic_mask, levels=[0.5],
        colors="0.4", linewidths=0.55, transform=coordinates,
    )
    axis.scatter(
        [longitude], [latitude], s=48, color="red", edgecolors="white", linewidths=0.7,
        transform=coordinates, zorder=3, clip_on=False,
    )
    signed_longitude = (longitude + 180) % 360 - 180
    latitude_label = f"{abs(latitude):.2f}°{'N' if latitude >= 0 else 'S'}"
    longitude_label = f"{abs(signed_longitude):.2f}°{'E' if signed_longitude >= 0 else 'W'}"
    x, y = projection.transform_point(longitude, latitude, coordinates)
    dx = -8 if x > 0 else 8
    dy = -8 if y > 0 else 8
    axis.annotate(
        f"Grid ({args.lat_index}, {args.lon_index})\n{latitude_label}, {longitude_label}",
        xy=(x, y), xytext=(dx, dy), textcoords="offset points",
        ha="right" if dx < 0 else "left", va="top" if dy < 0 else "bottom",
        fontsize=10, zorder=4, annotation_clip=False,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )

    output_directory: Path = args.output
    output_directory.mkdir(parents=True, exist_ok=True)
    output = output_directory / f"location_{args.dataset}_{args.lat_index}_{args.lon_index}.png"
    figure.savefig(output, dpi=180)
    print(f"Saved {output} ({args.dataset.upper()}, latitude {latitude:.5f}°, longitude {longitude:.5f}°)")


if __name__ == "__main__":
    main()
