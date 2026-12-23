from typing import Literal
from simcast_s2s.common.configs import (
    parse_config_args,
    MetaData, CNNConfig, UnetConfig, ClimatologyConfig, ECMWFS2SConfig, VAEConfig, DiffusionConfig,
)
from scripts.reports.helpers import forecast_tensor_source
from simcast_s2s.workers.predictors import Visualizer


def main(
    model: Literal[
        "cnn", "unet", "climatology", "ecmwf-s2s",
        "vae-wind", "vae-mass", "vae-thermal", "vae-hydro", "vae-precip", "vae-target",
        "simcast-s2s",
    ],
    dataset: Literal["cesm2", "era5"],
) -> None:

    if model.lower() == "cnn":
        model_config = CNNConfig()
    elif model.lower() == "unet":
        model_config = UnetConfig()
    elif model.lower() == "climatology":
        model_config = ClimatologyConfig()
    elif model.lower() == "ecmwf-s2s":
        model_config = ECMWFS2SConfig()
    elif model.lower() == "vae-wind":
        model_config = VAEConfig(context_group="wind")
    elif model.lower() == "vae-mass":
        model_config = VAEConfig(context_group="mass")
    elif model.lower() == "vae-thermal":
        model_config = VAEConfig(context_group="thermal")
    elif model.lower() == "vae-hydro":
        model_config = VAEConfig(context_group="hydro")
    elif model.lower() == "vae-precip":
        model_config = VAEConfig(context_group="precip")
    elif model.lower() == "vae-target":
        model_config = VAEConfig(context_group="target")
    elif model.lower() == "simcast-s2s":
        model_config = DiffusionConfig()
    else:
        raise ValueError(f"Invalid model_name: {model}")

    metadata = MetaData(dataset_name=dataset, split="test")
    dataset_dir = model_config.target_path / dataset
    if model.startswith("vae-"):
        resolution = "weekly" if model == "vae-target" else "daily"
        source = dataset_dir / resolution / "tensors"
        legacy_source = dataset_dir / "tensors"
        if legacy_source.is_dir() and not any(source.glob("*.pt")):
            source = legacy_source
        directories = [(source, dataset_dir / resolution / "plots")]
    elif model == "simcast-s2s":
        directories = [(forecast_tensor_source(dataset_dir), dataset_dir / "weekly" / "plots")]
    else:
        directories = [
            (forecast_tensor_source(dataset_dir, resolution), dataset_dir / resolution / "plots")
            for resolution in ("weekly", "daily")
            # for resolution in ("daily",)
        ]

    for source, target in directories:
        if not source.is_dir():
            continue
        visualizer = Visualizer(metadata=metadata, source_dir=source.as_posix(), target_dir=target.as_posix())
        if model in ["cnn", "unet", "climatology"]:
            plot = visualizer.plot_baseline_prediction
        elif model.startswith("vae"):
            plot = visualizer.plot_vae_prediction
        else:
            plot = visualizer.plot_simcasts2s_prediction
        for tensor_path in sorted(source.glob("*.pt")):
            try:
                print(tensor_path)
                plot(tensor_path.name)
            except RuntimeError:
                # An interrupted prediction may leave a partially written tensor.
                print(f"{tensor_path} (Skipped)")


if __name__ == "__main__":
    from argparse import ArgumentParser, Namespace
    parser = ArgumentParser()
    parser.add_argument(
        "--model",
        type=str, choices=[
            "cnn", "unet", "climatology", "ecmwf-s2s",
            "vae-wind", "vae-mass", "vae-thermal", "vae-hydro", "vae-precip", "vae-target",
            "simcast-s2s"
        ],
        required=True,
    )
    parser.add_argument("--dataset", type=str, choices=["cesm2", "era5"], required=True)
    args: Namespace = parse_config_args(parser)
    main(model=args.model, dataset=args.dataset)
