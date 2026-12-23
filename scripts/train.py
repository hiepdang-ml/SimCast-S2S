from typing import Literal
import torch

from simcast_s2s.datapipeline.dataset import CESM2, ERA5
from simcast_s2s.common.utils import CheckpointLoader
from simcast_s2s.common.distributed import DistributedRuntime
from simcast_s2s.workers import BaselineTrainer, VAETrainer, DiffusionTrainer
from simcast_s2s.common.configs import DatasetName, MetaData, CNNConfig, UnetConfig, VAEConfig, DiffusionConfig, parse_config_args
from simcast_s2s.models.baselines import CNN, UNet
from simcast_s2s.models.simcasts2s import (
    VAE_Wind, VAE_Mass, VAE_Thermal, VAE_Hydro, VAE_Precip, VAE_Target, VAEEncoder, Denoiser,
    CosineNoiseScheduler,
)


def main(
    model: Literal[
        "cnn", "unet",
        "vae-wind", "vae-mass", "vae-thermal", "vae-hydro", "vae-precip", "vae-target",
        "diffusion",
    ],
    dataset: DatasetName,
    is_finetuning: bool, lora_rank: int,
    local_rank: int,
) -> None:

    train_metadata: MetaData
    val_metadata: MetaData
    train_dataset: CESM2 | ERA5
    val_dataset: CESM2 | ERA5
    net: torch.nn.Module
    vae_config: VAEConfig
    if is_finetuning and lora_rank <= 0:
        raise ValueError(f"lora_rank must be > 0, got {lora_rank}")

    # Dataset
    train_metadata = MetaData(dataset_name=dataset, split="train")
    val_metadata = MetaData(dataset_name=dataset, split="val")
    if dataset == "cesm2":
        train_dataset = CESM2(metadata=train_metadata)
        val_dataset = CESM2(metadata=val_metadata)
    else:
        train_dataset = ERA5(metadata=train_metadata)
        val_dataset = ERA5(metadata=val_metadata)

    # Model
    if model.lower() == "cnn":
        print("Training CNN")
        cnn_config: CNNConfig = CNNConfig()
        if (checkpoint_path := cnn_config.from_checkpoint) is not None:
            print(f"Training CNN from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(CNN,
                scope=globals(),
                is_finetuning=is_finetuning,
                lora_rank=lora_rank,
            )
            assert isinstance(net, CNN)
            assert net.n_input_days == train_metadata.n_input_days
        else:
            assert not is_finetuning
            print(f"Training CNN from scratch with: {cnn_config.to_dict()}")
            net = CNN(
                n_input_days=train_metadata.n_input_days,
                n_output_days=train_metadata.n_output_days,
                in_features=cnn_config.in_features,
                out_features=cnn_config.out_features,
                embedding_dim=cnn_config.embedding_dim,
                n_hidden_layers=cnn_config.n_hidden_layers,
                is_finetuning=False,
                lora_rank=0,
            )
            assert isinstance(net, CNN)    # for type checking only

        if is_finetuning:
            net.freeze_backbone()
            assert net.is_backbone_frozen()

        trainer = BaselineTrainer(
            net=net,
            lr=cnn_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=cnn_config.train_batch_size,
            val_batch_size=cnn_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=cnn_config.n_epochs,
            patience=cnn_config.patience,
            tolerance=cnn_config.tolerance,
            checkpoint_directory=cnn_config.saved_checkpoint_directory.as_posix(),
            save_frequency=cnn_config.save_frequency,
        )

    elif model.lower() == "unet":
        print("Training UNet")
        unet_config: UnetConfig = UnetConfig()
        if (checkpoint_path := unet_config.from_checkpoint) is not None:
            print(f"Training UNet from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(UNet,
                scope=globals(),
                is_finetuning=is_finetuning,
                lora_rank=lora_rank,
            )
            assert isinstance(net, UNet)
            assert net.n_input_days == train_metadata.n_input_days
        else:
            assert not is_finetuning
            print(f"Training UNet from scratch with: {unet_config.to_dict()}")
            net = UNet(
                n_input_days=train_metadata.n_input_days,
                n_output_days=train_metadata.n_output_days,
                in_features=unet_config.in_features,
                out_features=unet_config.out_features,
                embedding_dim=unet_config.embedding_dim,
                is_finetuning=False,
                lora_rank=0,
            )
            assert isinstance(net, UNet)    # for type checking only

        if is_finetuning:
            net.freeze_backbone()
            assert net.is_backbone_frozen()

        trainer = BaselineTrainer(
            net=net,
            lr=unet_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=unet_config.train_batch_size,
            val_batch_size=unet_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=unet_config.n_epochs,
            patience=unet_config.patience,
            tolerance=unet_config.tolerance,
            checkpoint_directory=unet_config.saved_checkpoint_directory.as_posix(),
            save_frequency=unet_config.save_frequency,
        )

    elif model.lower() == "vae-wind":
        vae_config = VAEConfig(context_group="wind")
        assert vae_config.context_group == "wind"
        train_metadata = MetaData(dataset_name=dataset, split="train")
        val_metadata = MetaData(dataset_name=dataset, split="val")
        if dataset == "cesm2":
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = CESM2(metadata=train_metadata)
            val_dataset = CESM2(metadata=val_metadata)
        else:
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = ERA5(metadata=train_metadata)
            val_dataset = ERA5(metadata=val_metadata)

        if (checkpoint_path := vae_config.from_checkpoint) is not None:
            print(f"Training VAE_Wind from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(VAE_Wind, scope=globals())
            assert net.pixel_dim == len(train_metadata.input_vars)
        else:
            print(f"Training VAE_Wind from scratch with: {vae_config.to_dict()}")
            net = VAE_Wind(
                n_days=1,
                n_features=len(train_metadata.input_vars),
                latent_dim=vae_config.latent_dim,
                hidden_dim=vae_config.hidden_dim,
                n_scaling_blocks=vae_config.n_scaling_blocks,
                n_convstack_layers=vae_config.n_convstack_layers,
                n_convhead_layers=vae_config.n_convhead_layers,
            )

        assert isinstance(net, VAE_Wind)
        trainer = VAETrainer(
            net=net,
            lambda_=vae_config.lambda_,
            lr=vae_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=vae_config.train_batch_size,
            val_batch_size=vae_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=vae_config.n_epochs,
            patience=vae_config.patience,
            tolerance=vae_config.tolerance,
            checkpoint_directory=vae_config.saved_checkpoint_directory.as_posix(),
            save_frequency=vae_config.save_frequency,
        )

    elif model.lower() == "vae-mass":
        vae_config = VAEConfig(context_group="mass")
        assert vae_config.context_group == "mass"
        train_metadata = MetaData(dataset_name=dataset, split="train")
        val_metadata = MetaData(dataset_name=dataset, split="val")
        if dataset == "cesm2":
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = CESM2(metadata=train_metadata)
            val_dataset = CESM2(metadata=val_metadata)
        else:
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = ERA5(metadata=train_metadata)
            val_dataset = ERA5(metadata=val_metadata)

        if (checkpoint_path := vae_config.from_checkpoint) is not None:
            print(f"Training VAE_Mass from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(VAE_Mass, scope=globals())
            assert net.pixel_dim == len(train_metadata.input_vars)
        else:
            print(f"Training VAE_Mass from scratch with: {vae_config.to_dict()}")
            net = VAE_Mass(
                n_days=1,
                n_features=len(train_metadata.input_vars),
                latent_dim=vae_config.latent_dim,
                hidden_dim=vae_config.hidden_dim,
                n_scaling_blocks=vae_config.n_scaling_blocks,
                n_convstack_layers=vae_config.n_convstack_layers,
                n_convhead_layers=vae_config.n_convhead_layers,
            )

        assert isinstance(net, VAE_Mass)
        trainer = VAETrainer(
            net=net,
            lambda_=vae_config.lambda_,
            lr=vae_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=vae_config.train_batch_size,
            val_batch_size=vae_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=vae_config.n_epochs,
            patience=vae_config.patience,
            tolerance=vae_config.tolerance,
            checkpoint_directory=vae_config.saved_checkpoint_directory.as_posix(),
            save_frequency=vae_config.save_frequency,
        )

    elif model.lower() == "vae-thermal":
        vae_config = VAEConfig(context_group="thermal")
        assert vae_config.context_group == "thermal"
        train_metadata = MetaData(dataset_name=dataset, split="train")
        val_metadata = MetaData(dataset_name=dataset, split="val")
        if dataset == "cesm2":
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = CESM2(metadata=train_metadata)
            val_dataset = CESM2(metadata=val_metadata)
        else:
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = ERA5(metadata=train_metadata)
            val_dataset = ERA5(metadata=val_metadata)

        if (checkpoint_path := vae_config.from_checkpoint) is not None:
            print(f"Training VAE_Thermal from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(VAE_Thermal, scope=globals())
            assert net.pixel_dim == len(train_metadata.input_vars)
        else:
            print(f"Training VAE_Thermal from scratch with: {vae_config.to_dict()}")
            net = VAE_Thermal(
                n_days=1,
                n_features=len(train_metadata.input_vars),
                latent_dim=vae_config.latent_dim,
                hidden_dim=vae_config.hidden_dim,
                n_scaling_blocks=vae_config.n_scaling_blocks,
                n_convstack_layers=vae_config.n_convstack_layers,
                n_convhead_layers=vae_config.n_convhead_layers,
            )

        assert isinstance(net, VAE_Thermal)
        trainer = VAETrainer(
            net=net,
            lambda_=vae_config.lambda_,
            lr=vae_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=vae_config.train_batch_size,
            val_batch_size=vae_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=vae_config.n_epochs,
            patience=vae_config.patience,
            tolerance=vae_config.tolerance,
            checkpoint_directory=vae_config.saved_checkpoint_directory.as_posix(),
            save_frequency=vae_config.save_frequency,
        )

    elif model.lower() == "vae-hydro":
        vae_config = VAEConfig(context_group="hydro")
        assert vae_config.context_group == "hydro"
        train_metadata = MetaData(dataset_name=dataset, split="train")
        val_metadata = MetaData(dataset_name=dataset, split="val")
        if dataset == "cesm2":
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = CESM2(metadata=train_metadata)
            val_dataset = CESM2(metadata=val_metadata)
        else:
            print(f"Training {model} on {dataset}")
            train_metadata = train_metadata.with_var_subset(context_group=vae_config.context_group)
            val_metadata = val_metadata.with_var_subset(context_group=vae_config.context_group)
            train_dataset = ERA5(metadata=train_metadata)
            val_dataset = ERA5(metadata=val_metadata)

        if (checkpoint_path := vae_config.from_checkpoint) is not None:
            print(f"Training VAE_Hydro from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(VAE_Hydro, scope=globals())
            assert net.pixel_dim == len(train_metadata.input_vars)
        else:
            print(f"Training VAE_Hydro from scratch with: {vae_config.to_dict()}")
            net = VAE_Hydro(
                n_days=1,
                n_features=len(train_metadata.input_vars),
                latent_dim=vae_config.latent_dim,
                hidden_dim=vae_config.hidden_dim,
                n_scaling_blocks=vae_config.n_scaling_blocks,
                n_convstack_layers=vae_config.n_convstack_layers,
                n_convhead_layers=vae_config.n_convhead_layers,
            )

        assert isinstance(net, VAE_Hydro)
        trainer = VAETrainer(
            net=net,
            lambda_=vae_config.lambda_,
            lr=vae_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=vae_config.train_batch_size,
            val_batch_size=vae_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=vae_config.n_epochs,
            patience=vae_config.patience,
            tolerance=vae_config.tolerance,
            checkpoint_directory=vae_config.saved_checkpoint_directory.as_posix(),
            save_frequency=vae_config.save_frequency,
        )

    elif model.lower() in ("vae-precip", "vae-target"):
        weekly_target = model.lower() == "vae-target"
        vae_config = VAEConfig(context_group="target" if weekly_target else "precip")
        vae_type = VAE_Target if weekly_target else VAE_Precip
        train_metadata = MetaData(dataset_name=dataset, split="train").with_var_subset("precip")
        val_metadata = MetaData(dataset_name=dataset, split="val").with_var_subset("precip")
        n_features = len(train_metadata.output_vars if weekly_target else train_metadata.input_vars)
        if dataset == "cesm2":
            print(f"Training {model} on {dataset}")
            train_dataset = CESM2(metadata=train_metadata)
            val_dataset = CESM2(metadata=val_metadata)
        else:
            print(f"Training {model} on {dataset}")
            train_dataset = ERA5(metadata=train_metadata)
            val_dataset = ERA5(metadata=val_metadata)

        if (checkpoint_path := vae_config.from_checkpoint) is not None:
            print(f"Training {vae_type.__name__} from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(vae_type,
                scope=globals(),
                is_finetuning=is_finetuning,
                lora_rank=lora_rank,
            )
            assert type(net) is vae_type and net.n_days == 1 and net.n_features == n_features
        else:
            print(f"Training {vae_type.__name__} from scratch with: {vae_config.to_dict()}")
            assert not is_finetuning
            net = vae_type(
                n_days=1,
                n_features=n_features,
                latent_dim=vae_config.latent_dim,
                hidden_dim=vae_config.hidden_dim,
                n_scaling_blocks=vae_config.n_scaling_blocks,
                n_convstack_layers=vae_config.n_convstack_layers,
                n_convhead_layers=vae_config.n_convhead_layers,
                is_finetuning=False,
                lora_rank=0,
            )

        assert isinstance(net, VAE_Precip)
        if is_finetuning:
            net.freeze_backbone()
            assert net.is_backbone_frozen()

        trainer = VAETrainer(
            net=net,
            lambda_=vae_config.lambda_,
            lr=vae_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=vae_config.train_batch_size,
            val_batch_size=vae_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=vae_config.n_epochs,
            patience=vae_config.patience,
            tolerance=vae_config.tolerance,
            checkpoint_directory=vae_config.saved_checkpoint_directory.as_posix(),
            save_frequency=vae_config.save_frequency,
        )

    elif model.lower() == "diffusion":
        print("Training Diffusion")
        diffusion_config: DiffusionConfig = DiffusionConfig()

        # Wind encoder
        print(f"Loading wind_encoder from {diffusion_config.vae_wind_checkpoint}")
        checkpoint_loader = CheckpointLoader(checkpoint_path=diffusion_config.vae_wind_checkpoint.as_posix())
        wind_encoder: VAEEncoder = checkpoint_loader.load_as(VAE_Wind, scope=globals()).encoder
        # Mass encoder
        print(f"Loading mass_encoder from {diffusion_config.vae_mass_checkpoint}")
        checkpoint_loader = CheckpointLoader(checkpoint_path=diffusion_config.vae_mass_checkpoint.as_posix())
        mass_encoder: VAEEncoder = checkpoint_loader.load_as(VAE_Mass, scope=globals()).encoder
        # Thermodynamic encoder
        print(f"Loading thermal_encoder from {diffusion_config.vae_thermal_checkpoint}")
        checkpoint_loader = CheckpointLoader(checkpoint_path=diffusion_config.vae_thermal_checkpoint.as_posix())
        thermal_encoder: VAEEncoder = checkpoint_loader.load_as(VAE_Thermal, scope=globals()).encoder
        # Hydro encoder
        print(f"Loading hydro_encoder from {diffusion_config.vae_hydro_checkpoint}")
        checkpoint_loader = CheckpointLoader(checkpoint_path=diffusion_config.vae_hydro_checkpoint.as_posix())
        hydro_encoder: VAEEncoder = checkpoint_loader.load_as(VAE_Hydro, scope=globals()).encoder
        # Precipitation encoder
        print(f"Loading precip_encoder from {diffusion_config.vae_precip_checkpoint}")
        checkpoint_loader = CheckpointLoader(checkpoint_path=diffusion_config.vae_precip_checkpoint.as_posix())
        precip_encoder: VAEEncoder = checkpoint_loader.load_as(VAE_Precip, scope=globals()).encoder
        # Weekly target encoder
        print(f"Loading target_encoder from {diffusion_config.vae_target_checkpoint}")
        checkpoint_loader = CheckpointLoader(checkpoint_path=diffusion_config.vae_target_checkpoint.as_posix())
        target_encoder: VAEEncoder = checkpoint_loader.load_as(VAE_Target, scope=globals()).encoder

        condition_encoders = (wind_encoder, mass_encoder, thermal_encoder, hydro_encoder, precip_encoder)
        expected_condition_dim = 2 * sum(encoder.latent_dim for encoder in condition_encoders)
        if diffusion_config.condition_dim != expected_condition_dim:
            raise ValueError(
                f"Diffusion condition_dim must contain concatenated posterior "
                f"mu and std channels: expected {expected_condition_dim}, "
                f"got {diffusion_config.condition_dim}"
            )
        if diffusion_config.target_dim != target_encoder.latent_dim:
            raise ValueError("diffusion.target_dim must equal vae-target.latent_dim")
        if target_encoder.n_days != 1 or target_encoder.n_features != len(train_metadata.output_vars):
            raise ValueError("vae-target must encode one weekly map of the output variables")
        if any((encoder.expected_H, encoder.expected_W) != (target_encoder.expected_H, target_encoder.expected_W)
               for encoder in condition_encoders):
            raise ValueError("The input and weekly target VAEs must share the latent spatial resolution")

        # Denoiser
        if (checkpoint_path := diffusion_config.from_checkpoint) is not None:
            print(f"Training Denoiser from {checkpoint_path}")
            checkpoint_loader = CheckpointLoader(checkpoint_path=str(checkpoint_path))
            net = checkpoint_loader.load_as(
                model_type=Denoiser,
                scope=globals(),
                is_finetuning=is_finetuning,
                lora_rank=lora_rank,
            )
            assert isinstance(net, Denoiser)
            schedule = checkpoint_loader.scheduler_configs["diffusion_schedule"]
            noise_scheduler = CosineNoiseScheduler(
                n_steps=schedule["train_steps"], cosine_offset=schedule["cosine_offset"],
            )
        else:
            print(f"Training Denoiser from scratch with: {diffusion_config.to_dict()}")
            assert not is_finetuning
            net = Denoiser(
                target_dim=diffusion_config.target_dim,
                condition_dim=diffusion_config.condition_dim,
                in_H=target_encoder.expected_H, in_W=target_encoder.expected_W,
                down_out_dims=diffusion_config.down_out_dims,
                mid_out_dims=diffusion_config.mid_out_dims,
                up_out_dims=diffusion_config.up_out_dims,
                down_transformer_model_dims=diffusion_config.down_transformer_model_dims,
                mid_transformer_model_dims=diffusion_config.mid_transformer_model_dims,
                up_transformer_model_dims=diffusion_config.up_transformer_model_dims,
                n_conv_layers_per_scaling_block=diffusion_config.n_conv_layers_per_scaling_block,
                n_transformer_encoder_layers_per_scaling_block=diffusion_config.n_transformer_encoder_layers_per_scaling_block,
                n_transformer_decoder_layers_per_scaling_block=diffusion_config.n_transformer_decoder_layers_per_scaling_block,
                n_conv_layers_per_mid_block=diffusion_config.n_conv_layers_per_mid_block,
                n_transformer_encoder_layers_per_mid_block=diffusion_config.n_transformer_encoder_layers_per_mid_block,
                n_transformer_decoder_layers_per_mid_block=diffusion_config.n_transformer_decoder_layers_per_mid_block,
                transformer_feedforward_dim=diffusion_config.transformer_feedforward_dim,
                n_attention_heads=diffusion_config.n_attention_heads,
                transformer_maxlength=diffusion_config.transformer_maxlength,
                is_finetuning=False,
                lora_rank=0,
            )
            noise_scheduler = CosineNoiseScheduler(
                n_steps=diffusion_config.train_steps, cosine_offset=diffusion_config.cosine_offset,
            )
        print(f"Training Diffusion with schedule: {noise_scheduler.to_config()}")

        if is_finetuning:
            net.freeze_backbone()
            assert net.is_backbone_frozen()

        trainer = DiffusionTrainer(
            denoiser=net,
            wind_encoder=wind_encoder, mass_encoder=mass_encoder, thermal_encoder=thermal_encoder,
            hydro_encoder=hydro_encoder, precip_encoder=precip_encoder, target_encoder=target_encoder,
            noise_scheduler=noise_scheduler,
            lr=diffusion_config.learning_rate,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_batch_size=diffusion_config.train_batch_size,
            val_batch_size=diffusion_config.val_batch_size,
            local_rank=local_rank,
        )
        trainer.train(
            n_epochs=diffusion_config.n_epochs,
            patience=diffusion_config.patience,
            tolerance=diffusion_config.tolerance,
            checkpoint_directory=diffusion_config.saved_checkpoint_directory.as_posix(),
            save_frequency=diffusion_config.save_frequency,
        )

    else:
        raise NotImplementedError(f"Unknown model: {model}")


if __name__ == "__main__":
    import argparse
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, choices=[
            "cnn", "unet",
            "vae-wind", "vae-mass", "vae-thermal", "vae-hydro", "vae-precip", "vae-target", "diffusion",
        ],
        required=True,
    )
    parser.add_argument(
        "--dataset", type=str, choices=["cesm2", "era5"],
        required=True,
    )
    parser.add_argument(
        "--finetune", action="store_true", dest="is_finetuning", required=False,
    )
    parser.add_argument("--lora-rank", dest="lora_rank", type=int, default=0, required=False)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto",
        help="Training device; auto selects CUDA when available, otherwise CPU",
    )
    args: argparse.Namespace = parse_config_args(parser)

    local_rank: int = DistributedRuntime.setup(args.device)
    try:
        main(
            model=args.model, dataset=args.dataset,
            is_finetuning=args.is_finetuning,
            lora_rank=args.lora_rank,
            local_rank=local_rank,
        )
    finally:
        DistributedRuntime.cleanup()

# torchrun --nproc_per_node=${SLURM_GPUS_ON_NODE} scripts/train.py --model=diffusion --dataset=era5 --finetune --lora-rank=16
