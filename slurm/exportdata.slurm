#!/bin/bash

#SBATCH --time=18:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --partition=standard
#SBATCH --mail-user=zgp2ps@virginia.edu
#SBATCH --mail-type=ALL
#SBATCH --account=mamalakislab
#SBATCH --output=./.slurmlogs/%j.out
#SBATCH --job-name="era5"

set -e
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "$HOME/.bashrc"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${SIMCAST_S2S_ENV:-SimCast-S2S}"

python scripts/exportdata.py --dataset=era5 --fresh --config "${SIMCAST_S2S_CONFIG:-configs/production.yaml}"
