# SimCast-S2S

## Setup

Activate the existing Conda environment and install the source package in editable mode
from the repository root.

```bash
conda activate SimCast-S2S
pip install -e .
```

The original environment specification is in `env.yaml`. For a fresh environment,
create it using `conda env create -f env.yaml` before installing the package.

## Configuration

`configs/production.yaml` contains the experiment settings and existing data paths.
`configs/debug.yaml` uses the same exported datasets, preprocessing state, and input
checkpoints. It limits dataset iteration to four samples per split, runs one training
epoch with batch sizes of one, and uses five inference steps and two ensemble members.
Debug checkpoints and predictions are written under `/scratch/zgp2ps/s2s_debug/`.

The data export script uses the optional `export_root` in the debug configuration
to write independent tensor and preprocessing exports. The configured
`*_write_directory` and preprocessing state paths remain the inputs for training and
prediction. To consume a newly exported dataset, set those paths to its directories.

Pass `--config` to select a YAML file. The default is `configs/production.yaml`.
You can also set `SIMCAST_S2S_CONFIG` to a configuration's absolute path, including
when launching SLURM jobs. Dataset readers and model configuration classes use the
same selected file.

## Running workflows

Run the following commands from the repository root in the activated environment.

```bash
# Export ERA5 from scratch using the production configuration.
python scripts/exportdata.py --dataset era5 --fresh --config configs/production.yaml

# Download CESM2 data.
python -m scripts.dataapi.cesm2.download --config configs/production.yaml

# One-GPU debug training and prediction.
torchrun --standalone --nproc_per_node=1 scripts/train.py --model diffusion --dataset cesm2 --config configs/debug.yaml
torchrun --standalone --nproc_per_node=1 scripts/predict.py --model simcast-s2s --dataset era5 --batch-size 1 --config configs/debug.yaml

# Export ECMWF-S2S forecasts.
python scripts/export_ecmwf.py --fromyear 2021 --toyear 2025 --config configs/production.yaml

# Generate a report or run a diagnostic.
python -m scripts.reports.fig5 --help
python scripts/check_weekly_vae.py --help
```

Training and prediction require the configured data, checkpoints, and CUDA hardware.
The detailed report workflows live under `scripts/reports/`.

## SLURM

Submit jobs from the repository root after installing the package in the selected
Conda environment.

```bash
mkdir -p .slurmlogs
sbatch slurm/train.slurm
sbatch slurm/inference.slurm
```

SLURM jobs default to the `SimCast-S2S` Conda environment and the production
configuration. Set `SIMCAST_S2S_ENV` or `SIMCAST_S2S_CONFIG` to override those
defaults.

## Tests

```bash
python -m unittest discover -s tests -v
```
