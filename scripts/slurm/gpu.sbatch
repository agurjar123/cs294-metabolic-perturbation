#!/bin/bash
# GPU job on Savio. Runs whatever command you pass, inside the project environment:
#   sbatch scripts/slurm/gpu.sbatch python scripts/train.py --config configs/foo.yaml
#
# Set your account once per shell:  export SBATCH_ACCOUNT=fc_yourproject
# Defaults to one A5000 (24 GB). Savio rejects jobs whose CPU count does not match
# the GPU type, so change these three together when overriding:
#   A5000      savio4_gpu  --cpus-per-task=4  --qos=a5k_gpu4_normal
#   A40        savio3_gpu  --cpus-per-task=8  --qos=a40_gpu3_normal
#   GTX2080TI  savio3_gpu  --cpus-per-task=2  --qos=gtx2080_gpu3_normal
#   L40        savio4_gpu  --cpus-per-task=8  --qos=savio_lowprio (preemptible)
# e.g. sbatch -p savio3_gpu --gres=gpu:A40:1 -c 8 -q a40_gpu3_normal scripts/slurm/gpu.sbatch ...
#
#SBATCH --job-name=metpert
#SBATCH --partition=savio4_gpu
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run --frozen "$@"
