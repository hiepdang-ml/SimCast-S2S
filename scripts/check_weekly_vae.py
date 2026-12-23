"""Check how a precipitation VAE reconstructs weekly means."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from simcast_s2s.common.configs import DiffusionConfig, MetaData, parse_config_args
from simcast_s2s.common.plotting import PredictionPlotter
from simcast_s2s.common.utils import CheckpointLoader
from simcast_s2s.datapipeline.dataset import CESM2, ERA5
from simcast_s2s.datapipeline.utils import WeeklyAveraging
from simcast_s2s.datapipeline.readers import (
    CESM2_CoordinatesReader, CESM2_LandmaskReader,
    ERA5_CoordinatesReader, ERA5_LandmaskReader,
)
from simcast_s2s.models.simcasts2s import VAE_Precip, VAE_Target


@torch.inference_mode()
def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cesm2", "era5"), required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--samples", type=int, default=8, help="Forecast windows spread across the split")
    parser.add_argument("--plots", type=int, default=2, help="Number of first-week comparison plots")
    parser.add_argument("--output", type=Path, default=Path("weekly_vae_check"), help="Directory for PNGs")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to diffusion.vae_target_checkpoint in the selected configuration")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parse_config_args(parser)
    if args.samples < 1 or args.plots < 0:
        parser.error("--samples must be positive and --plots must be nonnegative")

    metadata = MetaData(args.dataset, args.split).with_var_subset("precip")
    if metadata.output_vars != metadata.input_vars or len(metadata.output_vars) != 1:
        parser.error("Expected a single precipitation variable in the exported forecast targets")
    n_weeks, extra_days = divmod(metadata.n_output_days, 7)
    if n_weeks == 0 or extra_days:
        parser.error("The forecast window must contain a whole number of weeks")

    dataset = CESM2(metadata) if args.dataset == "cesm2" else ERA5(metadata)
    if len(dataset) == 0:
        parser.error(f"No {args.split} forecasts found in {metadata.write_directory}")
    indices = torch.linspace(0, len(dataset) - 1, min(args.samples, len(dataset))).long().tolist()

    checkpoint: Path = args.checkpoint or DiffusionConfig().vae_target_checkpoint
    vae = CheckpointLoader(str(checkpoint)).load_as(VAE_Precip, scope=globals())
    if vae.n_days != 1 or vae.n_features != 1:
        parser.error("The checkpoint must encode one precipitation field at a time")
    vae.to(args.device).eval()
    print(f"Evaluating {checkpoint} on {len(indices)} {args.dataset} {args.split} forecast windows")

    plotter: PredictionPlotter | None = None
    landmask: torch.Tensor | None = None
    coordinates: tuple[torch.Tensor, torch.Tensor] | None = None
    if args.plots:
        plotter = PredictionPlotter(str(args.output))
        if args.dataset == "cesm2":
            landmask = CESM2_LandmaskReader().tensor
            coordinates = CESM2_CoordinatesReader().tensors
        else:
            landmask = ERA5_LandmaskReader(resolution=metadata.resolution).tensor
            coordinates = ERA5_CoordinatesReader(resolution=metadata.resolution).tensors

    statistics: list[torch.Tensor] = []
    for sample_number, index in enumerate(indices):
        info, _, _, _, daily = dataset[index]
        # Average the exported standardized anomalies before encoding.
        weekly: torch.Tensor = WeeklyAveraging.mean(daily)
        mu, _ = vae.encoder(weekly.unsqueeze(1).to(args.device))
        reconstruction = vae.decoder(mu)[:, 0, ..., 0].cpu()
        reference = weekly[..., 0]
        error = reference - reconstruction
        statistics.append(torch.stack((
            error.square().mean(dim=(-2, -1)),
            reference.var(dim=(-2, -1), correction=0),
            reconstruction.var(dim=(-2, -1), correction=0),
        )))

        if plotter is not None and sample_number < args.plots:
            assert landmask is not None and coordinates is not None
            rmse = error[0].square().mean().sqrt().item()
            plotter.plot(
                groundtruth_frame=reference[0],
                prediction_frame=reconstruction[0],
                error_frame=error[0],
                uncertainty_frame=None,
                landmask=landmask,
                coordinates=coordinates,
                tropical_lats=(-25.0, 25.0),
                title=(
                    f"{args.dataset.upper()} {info.sim_id} | {info.out_dates[0]}–{info.out_dates[6]}\n"
                    f"Weekly precipitation VAE reconstruction (standardized anomalies, RMSE {rmse:.4f})"
                ),
                filename=f"{args.dataset}_{args.split}_{index:06d}.png",
                vlim=max(reference[0].abs().quantile(0.99).item(), 1e-6),
            )

    # Pool error and within-field spatial variance across all weeks and samples.
    rmse, reference_std, reconstruction_std = torch.cat(statistics, dim=1).mean(dim=1).sqrt().tolist()
    print(f"{len(indices) * n_weeks} weekly fields | RMSE {rmse:.4f} | reference spatial std {reference_std:.4f}")
    if reference_std > 0:
        print(f"RMSE / reference spatial std {rmse / reference_std:.4f}")
        print(f"Reconstruction / reference spatial std {reconstruction_std / reference_std:.4f}")
    else:
        print("Relative metrics are undefined for spatially constant reference fields.")
    if plotter is not None:
        print(f"Saved {min(args.plots, len(indices))} comparison plots to {args.output}")


if __name__ == "__main__":
    main()
