# TC-GEM

**TC-GEM: A Temperature–Concentration Conditioned Generative Model for Electrolyte Formulation Design** · AAAI 2027

TC-GEM generates electrolyte formulations for five target properties, temperature and salt molality. A 128-dimensional formulation representation is divided into 96 solvent dimensions and 32 salt dimensions. The model combines a condition-modulated residual velocity network, mixed timestep sampling and endpoint property consistency loss. A shared sparse decoder produces up to six solvents and one lithium salt.

## Installation and checkpoints

From the repository root:

```bash
python -m pip install -e ./inverse
python scripts/download_checkpoints.py --group inverse-support --group inverse-tc-ood
```

Use `--all` to also obtain Dense-ID and every ablation. The [checkpoint manifest](../docs/CHECKPOINTS.md) lists the exact files and hashes. No training corpus or MD data is needed for inference with released weights.

## Main experiment implementations

| Paper experiment | Implementation | Released weights |
|:---|:---|:---|
| Table 1: TC-GEM | `src/tc_gem/models/tc_gem.py` | `checkpoints/models/{dense_id,tc_ood}/tc_gem_seed{1,2,42}.pt` |
| Table 1: FM-TC | `src/tc_gem/models/baselines.py` | `…/fm_tc_seed{1,2,42}.pt` |
| Table 1: DDPM-TC | `src/tc_gem/models/diffusion.py` | `…/ddpm_tc_seed{1,2,42}.pt` |
| Table 1: CVAE-TC | `src/tc_gem/models/baselines.py` | `…/cvae_tc_seed{1,2,42}.pt` |
| Table 2: w/o Cond-ResMLP | `src/tc_gem/models/ablations.py` | `checkpoints/ablations/{dense_id,tc_ood}/no_backbone_seed{1,2,42}.pt` |
| Table 2: w/o Mixed Timestep Sampling | Uniform-time switch in `scripts/train_generator.py` and `src/tc_gem/training.py` | `…/no_timestep_seed{1,2,42}.pt` |
| Table 2: w/o Endpoint Property Consistency Loss | Disables the endpoint term in the same trainer | `…/no_endpoint_seed{1,2,42}.pt` |

The Table 2 full model reuses the Table 1 TC-GEM weights. The backbone ablation retains separate solvent/salt tokens; the Table 1 FM-TC baseline uses one whole-formulation token. They are separate architectures and checkpoints.

Other components include the representation encoder/decoder (`representation/`), latent property surrogate (`models/surrogate.py`), fixed forward evaluator (`forward.py`), Heun integration (`generation.py`), and benchmark/metric definitions (`data/`, `evaluation/`). `configs/experiments/table2.json` records the 18 ablation training protocols. `results/` contains only aggregate main-table metrics, with the current three-seed Table 2 results.

## Generate candidates

Run commands below from `inverse/`:

```bash
python scripts/generate_tc_gem.py data/toy/queries.json \
  --model checkpoints/models/tc_ood/tc_gem_seed2.pt \
  --decoder checkpoints/decoder.pt \
  --candidates 50 --steps 100 --seed 0 --device cuda \
  --output candidates.json
```

The query array has shape `[number_of_queries, 7]`, ordered as density, dielectric constant, viscosity, diffusion coefficient, conductivity, temperature and molality. All seven values must use the appropriate normalization in `configs/data/{dense_id,tc_ood}_norm.yaml`; do not feed physical values directly. `data/toy/queries.json` contains one all-zero normalized format example.

Generate with any main baseline or ablation using the common entry point:

```bash
python scripts/generate_candidates.py data/toy/queries.json \
  --model checkpoints/models/dense_id/fm_tc_seed2.pt \
  --candidates 50 --seed 0 --device cuda --output fm_candidates.json
python scripts/generate_candidates.py data/toy/queries.json \
  --model checkpoints/ablations/tc_ood/no_backbone_seed2.pt \
  --candidates 50 --seed 0 --device cuda --output ablation_candidates.json
```

The checkpoint selects the architecture automatically. Flow methods use Heun-100 (200 velocity evaluations), DDPM uses 1,000 denoising steps, and CVAE samples its conditional prior. `bow` is ordered according to `vocab/solvents.json` then `vocab/salts.json`.

## Property prediction and evaluation

```bash
python scripts/predict_forward.py data/toy/formulations.json \
  --checkpoint checkpoints/forward_evaluator.pt --output predictions.json
python scripts/evaluate_candidates.py data/toy/evaluation.json --output metrics.json
```

Examples demonstrate the input schema, not the official test queries. Scores average normalized absolute errors over five properties, then summarize Best@50, Top-10@50 and Mean@50. The benchmark inputs are not distributed; the aggregate CSVs cannot replace a fresh evaluation.

## Train Table 1 models

Provide your latent dataset as a PyTorch mapping with `latent` (`N × 128`) and normalized `condition` (`N × 7`) tensors. Endpoint training additionally requires `raw_tc` (`N × 2`, Celsius and molality) and `raw_properties` (`N × 5`) in the fixed predictor's property units. The split is a deterministic 90/10 partition with split seed 42. Repeat training with seeds 1, 2 and 42.

```bash
python scripts/train_generator.py --method tc_gem --benchmark tc_ood \
  --dataset private/tc_ood_latents.pt \
  --surrogate checkpoints/surrogate_tc_ood.pt --seed 2 --output runs/tc_gem
python scripts/train_generator.py --method fm_tc \
  --dataset private/tc_ood_latents.pt --seed 2 --output runs/fm_tc
python scripts/train_generator.py --method ddpm_tc \
  --dataset private/tc_ood_latents.pt --seed 2 --output runs/ddpm_tc
python scripts/train_generator.py --method cvae_tc \
  --dataset private/tc_ood_latents.pt --seed 2 --output runs/cvae_tc
```

For Dense-ID, use its latent dataset, `--benchmark dense_id` and `surrogate_dense_id.pt`. The endpoint weights are 0.02260723045784652 for Dense-ID and 0.02040313479745104 for T/C-OOD. T/C-OOD training uses the 29,737 center records only; Dense-ID uses 70,000 records. The corpus is not bundled.

## Train Table 2 ablations

```bash
python scripts/train_generator.py --method tc_gem --benchmark tc_ood \
  --ablation no_backbone --dataset private/tc_ood_latents.pt \
  --surrogate checkpoints/surrogate_tc_ood.pt --seed 2 --output runs/no_backbone
python scripts/train_generator.py --method tc_gem --benchmark tc_ood \
  --ablation no_timestep --dataset private/tc_ood_latents.pt \
  --surrogate checkpoints/surrogate_tc_ood.pt --seed 2 --output runs/no_timestep
python scripts/train_generator.py --method tc_gem --benchmark tc_ood \
  --ablation no_endpoint --dataset private/tc_ood_latents.pt \
  --seed 2 --output runs/no_endpoint
```

Export a training checkpoint for the common inference entry point:

```bash
python scripts/export_generator_checkpoint.py runs/no_backbone/best_model.pt \
  runs/no_backbone.pt --method tc_gem --benchmark tc_ood --seed 2
```

The exporter retains the ablation identity and EMA weights. Original training optimizer states and runtime paths are excluded from released inference checkpoints. Training on newly supplied data is not a guarantee of reproducing the paper's aggregate values.

Representation training, surrogate training and corpus/benchmark construction code are also included. Their separate input prerequisites and commands are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Verification

```bash
python -m pip install pytest
pytest -q
python scripts/verify_checkpoints.py
```

The second command requires every inverse checkpoint group. It verifies sizes and SHA-256 hashes and strictly loads each state into its declared architecture.
