# TIDE

TIDE is a trajectory-informed distillation framework for predicting electrolyte density, dielectric constant, viscosity, diffusion coefficient, and ionic conductivity. It uses molecular-dynamics trajectories only during training and requires only composition and thermodynamic conditions at inference time. This repository provides the shared-representation TIDE method, the hierarchical TIDE-HMS method, no-pretraining controls, and leave-one-scale-out ablations under one experimental protocol.

Two checkpoints are provided through the repository release: `checkpoints/models.pt` is the GNN-SA TIDE-HMS model, and `checkpoints/tide/models.pt` is the GNN-SA TIDE model. Both load directly without development-workspace paths.

Download the weights from the repository root with `python scripts/download_checkpoints.py --group forward`; then follow the commands below from `forward/`. See [the shared repository README](../README.md) for installation and the two-work overview.

## Reproducibility Contract

All experiments use `configs/experiment_protocol.json`. The split unit is an electrolyte system defined only by its unordered canonical solvent and salt identities. Temperature, component ratios, and salt concentration are excluded, so every condition and composition variant of one chemical system remains in one split. Preprocessing creates `data/splits/formula_split_seed42.json`, and training refuses to run if this manifest is missing, uses a legacy grouping protocol, is incomplete, or contains system leakage.

The canonical schedule is 600 pretraining epochs followed by up to 600 fine-tuning epochs, batch size 32, and AdamW with learning rate and weight decay of `1e-4`. Stage I loads training trajectories only and runs for all 600 epochs. Stage II evaluates validation property loss every 10 epochs, uses patience 50, and restores its best checkpoint. The test split is not used for model selection.

Available method switches are:

```text
--method none       no trajectory pretraining
--method tide       four trajectory targets supervise the shared formula state
--method tide_hms   scale-aligned targets with hard-freeze gradient routing
```

Leave-one-scale-out variants add exactly one of `--exclude-target atom`, `functional_group`, `molecule`, or `formula`. The complete paper matrix is recorded in `configs/experiments.json` and can be inspected with `python scripts/list_experiments.py`.

Paper analysis is reproduced with `analysis/continuous_conditions.py` for temperature-concentration response surfaces and `analysis/embedding_similarity.py` for transport-sorted representation similarity matrices. Both scripts load released checkpoints without development-workspace paths.

Each external baseline is split into an unmodified source-only snapshot under `baselines/upstream/<name>/` and a TIDE five-property implementation under `baselines/adapters/`. Large upstream weights and datasets are intentionally excluded; see `baselines/THIRD_PARTY_MANIFEST.json` for provenance, license status, and snapshot checksums.

## Model Framework

### Overview

TIDE-HMS uses molecular trajectories only during pretraining. Given an electrolyte formula, the model first encodes each solvent and salt as a molecular graph, constructs hierarchical representations, and aggregates all components with composition and condition information. Four trajectory-derived physical signals supervise the corresponding representation levels. After pretraining, the trajectory heads are removed and the formula representation is fine-tuned for five-property regression.

The released TIDE GNN-SA encoder follows the original grouped architecture exactly. A three-layer molecular GNN embeds every component; independent four-head Transformer aggregators pool solvents and salts using normalized molar-ratio weights. Their two 128-dimensional outputs are concatenated with temperature and salt molar ratio, then projected by a 256-dimensional MLP. TIDE's four trajectory targets share this formula representation during Stage I.

```mermaid
flowchart LR
    A["Electrolyte formula<br/>SMILES, ratios, temperature, concentration"] --> B["Hierarchical molecular GNN"]
    B --> C1["Atom state"]
    B --> C2["Functional-group state"]
    B --> C3["Molecule state"]
    C3 --> D["Component type + ratio + condition encoding"]
    D --> E["Transformer mixture encoder<br/>and gated pooling"]
    E --> C4["Formula state"]

    T["MD trajectory: 100 sampled frames"] --> T1["Li-donor coordination"]
    T --> T2["Anion-donor fraction"]
    T --> T3["Molecular MSD"]
    T --> T4["Dynamic heterogeneity"]

    T1 -. aligned supervision .-> C1
    T2 -. aligned supervision .-> C2
    T3 -. aligned supervision .-> C3
    T4 -. aligned supervision .-> C4

    C4 --> P["Five-property regression head"]
```

### 1. Hierarchical Molecular Representation

Each electrolyte component is converted from SMILES into a molecular graph. Atom features describe element type, degree, formal charge, ring membership, aromaticity, and hybridization; bond features describe bond order, ring membership, and conjugation. A three-layer GINE-style message-passing network produces node embeddings that are summarized into three molecular representation levels:

- **Atom state:** mean readout over all graph nodes, representing local atomic environments.
- **Functional-group state:** readout over donor, charged, or ring-associated atoms, representing chemically active local environments.
- **Molecule state:** joint projection of the atom state, functional-group state, and global molecular node statistics.

This hierarchy provides explicit representation states to which trajectory quantities at different physical scales can be aligned.

### 2. Formula and Condition Encoder

For a multi-component electrolyte, TIDE-HMS combines each molecule state with a solvent/salt type embedding and a continuous molar-ratio encoding. Temperature and salt concentration are encoded as formula-level conditions and added to every component token. A Transformer encoder models interactions among components, after which condition-aware gated pooling produces a single formula representation. The pooled representation is fused with the mixture-level molecule state and concatenated with the thermodynamic conditions.

The released architecture uses a 128-dimensional hierarchical GNN, three graph layers, one four-head Transformer layer, and a 256-dimensional property backbone.

### 3. Four-Scale Trajectory Supervision

TIDE-HMS samples 100 frames from each molecular-dynamics trajectory and extracts four frame-wise scalar targets:

| Target | Aligned representation | Physical quantity | Current definition |
|---|---|---|---|
| `atom` | Atom state | Li-donor local coordination strength | Mean reciprocal-distance sum over the nearest donor atoms around Li |
| `functional_group` | Functional-group state | Anion participation in the Li coordination shell | Anion-donor count divided by total anion- and solvent-donor count within the cutoff |
| `molecule` | Molecule state | Translational motion of mobile molecules | Mean squared displacement of PBC-unwrapped mobile molecular centers of mass |
| `formula` | Formula state | Formula-level dynamic heterogeneity | Standard deviation of mobile-molecule squared displacements |

Each representation is connected to an independent trajectory prediction head that reconstructs its 100-frame target sequence. The four Huber losses are weighted equally by default.

### 4. Aligned Hard-Freeze Pretraining

During Stage I, TIDE-HMS optimizes one aligned scale at a time. When a trajectory target is processed, only its corresponding representation module and prediction head are trainable; all unrelated modules are temporarily frozen. For example, atom supervision updates the graph feature layers, message-passing layers, atom readout, atom projection, and atom trajectory head, whereas formula supervision updates the condition, ratio, type, Transformer, gated-pooling, formula projection, and formula trajectory head modules.

This hard-freeze routing prevents a trajectory target from being absorbed by an unrelated representation level and makes the target-to-state correspondence explicit. The four-scale pretrained backbone is subsequently transferred to property prediction.

### 5. Five-Property Fine-Tuning

During Stage II, the trajectory prediction heads are discarded and the complete pretrained backbone is connected to a multi-output regression head. The model jointly predicts:

1. density;
2. dielectric constant;
3. viscosity;
4. diffusion coefficient;
5. ionic conductivity.

The default training schedule uses 600 pretraining epochs and at most 600 fine-tuning epochs. Stage I uses training trajectories only. Stage II uses validation property loss for early stopping with a patience of 50 epochs and restores the best validation checkpoint.

## Prediction Performance

The released `checkpoints/models.pt` was evaluated on a test set containing 537 electrolyte records. It achieved a mean coefficient of determination of **R² = 0.9923** and a mean absolute percentage error of **3.12%** across the five target properties.

| Property | Unit | R² | RMSE | MAE | MAPE |
|---|---:|---:|---:|---:|---:|
| Density | g cm⁻³ | 0.9983 | 0.00419 | 0.00299 | 0.24% |
| Dielectric constant | dimensionless | 0.9882 | 1.1925 | 0.7320 | 3.50% |
| Viscosity | mPa s | 0.9843 | 0.6793 | 0.2468 | 5.46% |
| Diffusion coefficient | m² s⁻¹ | 0.9950 | 1.96 × 10⁻¹¹ | 1.28 × 10⁻¹¹ | 3.23% |
| Ionic conductivity | mS cm⁻¹ | 0.9959 | 0.4056 | 0.2485 | 3.16% |

The table reports rounded values from the release-checkpoint evaluation. Retraining the model with a different dataset version or a newly generated formula-level split may produce different metrics.

## Chemical-System Split

Records are grouped by a stable electrolyte-system identifier built from:

- unordered canonical solvent SMILES identities;
- unordered canonical salt SMILES identities;
- component-order-independent sorting.

Temperature, component ratios, and salt concentration are excluded from the identifier. Therefore, all conditions and compositions belonging to the same solvent/salt system are assigned to the same train, validation, or test split. The default split ratio is approximately 70/20/10 by chemical-system group, not by individual record.

The generated manifest is stored at `data/splits/formula_split_seed42.json`. Target transformation parameters and trajectory-target normalization statistics are calculated using training systems only. Manifests generated with the earlier ratio-and-concentration grouping are rejected and must be regenerated.

## Repository Layout

```text
forward/
├── configs/experiment_protocol.json
├── configs/experiments.json
├── data/raw/example_formula_data.json
├── baselines/
│   ├── protocol.py
│   ├── adapters/
│   └── upstream/
├── docs/REPRODUCIBILITY.md
├── scripts/preprocess.py
├── scripts/train.py
├── scripts/predict.py
├── tests/
└── tide_hms/
    ├── backbones.py
    ├── data.py
    ├── trajectory.py
    ├── model.py
    ├── training.py
    └── metrics.py
```

## Data Layout

Formula records use the JSON structure shown in `data/raw/example_formula_data.json`. Raw trajectories are expected at:

```text
data/traj/<case_name>/<case_name>.tpr
data/traj/<case_name>/<case_name>.xtc
```

Trajectory directory names follow the existing convention `case_<id>_<temperature>K_<replicate>`, for example `case_15_302.4K_1`.

The public source bundle includes only a one-record format example. It does not include the full formula-property dataset, raw `.tpr/.xtc` trajectories, or precomputed four-scale trajectory caches used for model training. Reproducing the released training metrics therefore requires obtaining those assets separately and documenting their license, checksum, and download location. The released checkpoint can still be used for formula-property inference without trajectory files.

## Installation

```bash
pip install -e .
```

The required environment uses Python with PyTorch, RDKit, NumPy, MDAnalysis, and tqdm. CUDA is required for full training, while preprocessing and prediction can run on CPU.

## Preprocessing

```bash
python scripts/preprocess.py \
  --source-json data/raw/formula_data.json \
  --traj-root data/traj \
  --cache-root data/cache \
  --split-manifest data/splits/formula_split_seed42.json \
  --n-frames 100 \
  --seed 42 \
  --target-device cuda:0
```

This command samples 100 frames, computes the four trajectory targets, writes `traj_cache_100f.npz`, and creates the formula-level split manifest.

## Training

```bash
python scripts/train.py \
  --source-json data/raw/formula_data.json \
  --traj-root data/traj \
  --cache-root data/cache \
  --output-dir outputs/tide_hms \
  --split-manifest data/splits/formula_split_seed42.json \
  --pretrain-epochs 600 \
  --finetune-epochs 600 \
  --finetune-early-stopping-patience 50 \
  --hidden-dim 256 \
  --gnn-hidden-dim 128 \
  --batch-size 32 \
  --lr 1e-4 \
    --device cuda:0 \
    --method tide_hms
```

Training produces `models.pt`, `metrics.json`, and `target_transform_params.json` under the run directory. `models.pt` contains the model weights and the minimum architecture configuration required for loading. Dataset paths, output paths, optimizer settings, epoch counts, early-stopping settings, and runtime metadata are kept out of the public checkpoint.

Stage I uses only training-split trajectory caches and runs for 600 epochs. Stage II validates every 10 epochs by default, so five consecutive checks without improvement trigger early stopping at patience 50. Its best validation-property checkpoint is restored before the final save.

## Prediction

```bash
python scripts/predict.py \
  --run-dir checkpoints/tide \
  --source-json data/raw/example_formula_data.json \
  --target-transform-params configs/target_transform_params.json \
  --device cpu
```

## Configuration

`configs/tide_hms.json` records the canonical TIDE-HMS hyperparameters. Command-line options are the executable source of configuration for preprocessing and training.

## Checkpoint

The TIDE-HMS release checkpoint is stored at `checkpoints/models.pt`; the TIDE release checkpoint is stored at `checkpoints/tide/models.pt`. Their checkpoint containers contain only architecture metadata and `model_state_dict`. Each model loads with `strict=True` and without key conversion. Target transformation parameters are stored separately at `configs/target_transform_params.json`; the TIDE source transform file is byte-for-byte identical to that public file.

Large trajectory files, caches, and training outputs remain excluded from version control.

Third-party components retain the licenses recorded in `baselines/THIRD_PARTY_MANIFEST.json` and their accompanying license files.
