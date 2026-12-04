# Metabolic Perturbation Prediction via Conditional Flow Matching in a Graph-Guided Latent Space

CS 294-302 project — Adelina Chau, Arjun Gurjar, Krish Raval, Shaurya Bhartia

We learn a conditional generative model of post-perturbation cell states in the
latent space of [MeRN](https://www.biorxiv.org/content/10.64898/2026.09.17.751504v1).
Given an unperturbed cell's metabolic latent `m` and background latent `b`, plus an
embedding of the targeted gene, a conditional flow matching model generates the
perturbed metabolic latent, which the frozen MeRN decoder turns into reaction
activities.

Data: genome-scale CRISPRi Perturb-seq in primary human CD4+ T cells
(Zhu et al., 2026) across Rest, Stim8hr, and Stim48hr conditions.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and pinned in `uv.lock`.

Local:

```bash
uv sync --extra dev
uv run pytest
```

On Savio (once, from a login node):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone git@github.com:agurjar123/cs294-metabolic-perturbation.git && cd cs294-metabolic-perturbation
source scripts/slurm/env.sh   # puts the venv, uv cache and data under /global/scratch/users/$USER/metpert
uv sync
```

Submitting jobs:

```bash
export SBATCH_ACCOUNT=fc_yourproject
sbatch scripts/slurm/cpu.sbatch python scripts/preprocess.py ...
sbatch scripts/slurm/gpu.sbatch python scripts/train.py ...
```

The job scripts run any command inside the locked environment. GPU type, partition
and QoS options are documented at the top of `scripts/slurm/gpu.sbatch`. Logs go to `logs/`.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.

## Flow matching model

The current model is the simplest conditional flow matching setup: an MLP over
`concat[x_t, t_emb, m_ctrl, b_ctrl, proj(gene_emb)]` that predicts velocity
(`src/metpert/models/velocity_mlp.py`), with the loss and Euler sampler in
`src/metpert/models/flow.py`. Convention: `t=0` noise, `t=1` data,
`x_t = (1-t)*noise + t*m_pert`, target `m_pert - noise`.

Training reads a torch file of precomputed latents (format in the docstring of
`scripts/train.py`):

```bash
uv run python scripts/train.py --data data/processed/train.pt
```

## Layout

```
src/metpert/
  data/       loading Perturb-seq, MeRN latents, gene embeddings, held-out-gene splits
  models/     linear / MLP baselines, flow matching velocity network
  training/   training loops and the flow matching objective
  eval/       reaction-activity delta metrics (MSE, Pearson, top-k overlap)
configs/      experiment configs
scripts/      entry points (preprocess, train, evaluate)
  slurm/      Savio job scripts
notebooks/    exploration
tests/
data/         local data and weights (git-ignored)
```

## Planned experiments

- **Representation:** MeRN latent vs. PCA / generic encoder passed through MeRN
- **Model class:** linear vs. MLP vs. conditional flow matching, all on the same latents
- **Conditioning:** `m` only vs. `m` + `b`; ESM-C vs. GenePT gene embeddings
- **Target:** metabolic latent only vs. metabolic + background

Evaluation is on held-out gene perturbations: MSE and Pearson correlation of
predicted vs. observed reaction-activity changes relative to control, plus overlap
of the top changed reactions.
