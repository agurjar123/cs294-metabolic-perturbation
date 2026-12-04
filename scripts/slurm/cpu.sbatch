#!/bin/bash
# CPU job on Savio for preprocessing (e.g. encoding cells with MeRN, building splits):
#   sbatch scripts/slurm/cpu.sbatch python scripts/preprocess.py ...
#
# Set your account once per shell:  export SBATCH_ACCOUNT=fc_yourproject
# savio4_htc gives 4 GB per core, so 16 cores = 64 GB. For more memory, raise
# --cpus-per-task, or add `-C savio4_m512` for the 512 GB nodes (8 GB per core).
#
#SBATCH --job-name=metpert-prep
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
uv run --frozen "$@"
