#!/bin/bash

#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=512GB
#SBATCH --gres=gpu:rtx_pro_6000:2
#SBATCH --partition=gpu
#SBATCH --mail-user=zgp2ps@virginia.edu
#SBATCH --mail-type=ALL
#SBATCH --account=mamalakislab
#SBATCH --output=./.slurmlogs/%j.out
#SBATCH --job-name="r32-00-10-100"

set -e
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "$HOME/.bashrc"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${SIMCAST_S2S_ENV:-SimCast-S2S}"

export NCCL_IB_DISABLE=1
export NCCL_COLLNET_ENABLE=0
export NCCL_NET_GDR_LEVEL=0
export NCCL_P2P_LEVEL=SYS
export NCCL_ALGO=Ring
export NCCL_PROTO=Simple

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Force IPv4 localhost for single-node runs to avoid AF errors
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29501
torchrun --standalone --nproc_per_node=${SLURM_GPUS_ON_NODE} scripts/predict.py --model=simcast-s2s --dataset=era5 --batch-size=4 --config "${SIMCAST_S2S_CONFIG:-configs/production.yaml}"
