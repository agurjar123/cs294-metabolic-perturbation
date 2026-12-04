# Sourced by the sbatch scripts (and useful on the login node: `source scripts/slurm/env.sh`).
# Keeps the virtualenv and uv's cache on scratch, since Savio home is capped at 50 GB.
export METPERT_SCRATCH="${METPERT_SCRATCH:-/global/scratch/users/$USER/metpert}"
export UV_PROJECT_ENVIRONMENT="$METPERT_SCRATCH/venv"
export UV_CACHE_DIR="$METPERT_SCRATCH/uv-cache"
export METPERT_DATA="${METPERT_DATA:-$METPERT_SCRATCH/data}"
mkdir -p "$METPERT_SCRATCH" "$METPERT_DATA"
