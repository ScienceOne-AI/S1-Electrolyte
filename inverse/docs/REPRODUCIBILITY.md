# Reproducibility Workflows

Run commands from `inverse/` after installing the package.

## T/C-OOD Inference

`queries.json` is a JSON array of normalized seven-field vectors ordered as five
properties, temperature, and molality.

```bash
python scripts/generate_tc_gem.py queries.json \
  --model checkpoints/models/tc_ood/tc_gem_seed2.pt \
  --decoder checkpoints/decoder.pt \
  --candidates 50 --steps 100 --seed 0 \
  --output candidates.json
python scripts/predict_forward.py formulations.json \
  --checkpoint checkpoints/forward_evaluator.pt \
  --output predictions.json
python scripts/evaluate_candidates.py evaluation.json --output metrics.json
```

The released generator already consumes normalized queries. Raw-property and
temperature/molality normalization constants are in `configs/data/`.

## Corpus and Representation

Exact corpus construction requires the withheld anchor input. The final seed is
`20260610`.

```bash
python scripts/generate_corpus.py \
  --anchors private/anchors.json --output private/corpus_unlabelled.json
python scripts/label_records.py \
  private/corpus_unlabelled.json private/corpus_labelled.json
python scripts/train_representation.py \
  --stage encoder --records private/corpus_labelled.json \
  --split-manifest private/representation_split.json --output runs/encoder
python scripts/train_representation.py \
  --stage decoder --records private/corpus_labelled.json \
  --split-manifest private/representation_split.json \
  --encoder runs/encoder/encoder.pt --output runs/decoder
```

## Endpoint Surrogates

Dense-ID uses all 70,000 latent records; T/C-OOD uses only the 29,737 center
records. The script creates its fixed 90/10 split, giving 63,000/7,000 and
26,763/2,974 respectively.

```bash
python scripts/train_surrogate.py \
  --dataset private/dense_id_latents.pt --output runs/surrogate_dense_id
python scripts/train_surrogate.py \
  --dataset private/tc_ood_center_latents.pt --output runs/surrogate_tc_ood
```

## Generators and Baselines

The same entry point trains all four reported families. Repeat each command with
`--seed 1`, `--seed 2`, and `--seed 42` for the three-run aggregates.

```bash
python scripts/train_generator.py --method tc_gem --benchmark tc_ood \
  --dataset private/tc_ood_center_latents.pt \
  --surrogate runs/surrogate_tc_ood/best_model.pt \
  --property-weight 0.02040313479745104 --seed 2 \
  --output runs/tc_gem_tc_ood_seed2
python scripts/train_generator.py --method fm_tc \
  --dataset private/tc_ood_center_latents.pt --seed 2 \
  --output runs/fm_tc_tc_ood_seed2
python scripts/train_generator.py --method ddpm_tc \
  --dataset private/tc_ood_center_latents.pt --seed 2 \
  --output runs/ddpm_tc_tc_ood_seed2
python scripts/train_generator.py --method cvae_tc \
  --dataset private/tc_ood_center_latents.pt --seed 2 \
  --output runs/cvae_tc_tc_ood_seed2
```

Export any completed training state and call the family-specific sampler:

```bash
python scripts/export_generator_checkpoint.py \
  runs/fm_tc_tc_ood_seed2/best_model.pt runs/fm_tc_seed2.pt \
  --method fm_tc --benchmark tc_ood --seed 2
python scripts/generate_candidates.py queries.json \
  --model runs/fm_tc_seed2.pt --decoder checkpoints/decoder.pt \
  --candidates 50 --seed 0 --device cuda --output fm_candidates.json
```

Replace `fm_tc` with `tc_gem`, `ddpm_tc`, or `cvae_tc` in both commands. FM-TC
and TC-GEM use 100 Heun steps (200 NFE), DDPM-TC uses 1,000 denoising steps, and
cVAE-TC draws once from its conditional prior.

For multi-GPU training, launch `scripts/train_generator.py` with `torchrun`; the
script reads `WORLD_SIZE`, `RANK`, and `LOCAL_RANK` and preserves the reported
global batch sizes.


## Verification

Download all inverse checkpoint groups from the repository root and run `python scripts/verify_checkpoints.py` from `inverse/`. Main Table 1 and the latest three-seed Table 2 aggregate CSVs are in `results/`; no MD results are redistributed.
