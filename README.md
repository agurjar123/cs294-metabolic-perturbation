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

```bash
conda create -n metpert python=3.11 -y
conda activate metpert
pip install -e ".[dev]"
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
