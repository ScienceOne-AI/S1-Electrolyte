<div align="center">

# S1-Electrolyte

**Electrolyte Property Prediction and Formulation Design**

[TIDE / TIDE-HMS](forward/) · [TC-GEM](inverse/) · [Model Checkpoints](docs/CHECKPOINTS.md)

</div>

## 🌟 Introduction

S1-Electrolyte brings together two complementary approaches to electrolyte modeling:

| Work | Task | Approach | Implementation |
|:---|:---|:---|:---:|
| **TIDE / TIDE-HMS** | Predict properties from a formulation and its operating conditions | Distill trajectory information into a predictor; align supervision across atom, functional-group, molecule and formulation scales | [forward/](forward/) |
| **TC-GEM** | Generate formulations for target properties, temperature and salt concentration | Flow matching with a condition-modulated residual network, mixed timestep sampling and endpoint property alignment | [inverse/](inverse/) |

Both works model density, dielectric constant, viscosity, diffusion coefficient and ionic conductivity. TIDE uses trajectories during training and requires only formulation inputs at inference. TC-GEM generates candidate formulations from a seven-field property–condition query and evaluates their property matching with a fixed forward model.

The TIDE-HMS manuscript reports a mean **R² of 0.9923** and **MAPE of 3.12%** over the five properties. TC-GEM is accepted at **AAAI 2027**; its implementation includes the main comparison in Table 1 and all three controlled ablations in Table 2.

## 🔧 Installation

Use Python 3.11 and install a PyTorch build appropriate for your machine, then install both packages:

```bash
git clone https://github.com/ScienceOne-AI/S1-Electrolyte.git
cd S1-Electrolyte
python -m pip install -e ./forward -e ./inverse
```

The inverse model's reported software versions are listed in [inverse/docs/ENVIRONMENT.md](inverse/docs/ENVIRONMENT.md). CPU inference is supported; CUDA is recommended for full candidate budgets and required for the original multi-GPU training setup.

## 📦 Pretrained Models

Final inference weights are distributed as [GitHub Release assets](https://github.com/ScienceOne-AI/S1-Electrolyte/releases/tag/v1.0.0). Download the groups you need from the repository root:

```bash
python scripts/download_checkpoints.py --group forward
python scripts/download_checkpoints.py --group inverse-support --group inverse-tc-ood
# Include Dense-ID and all Table 2 variants:
python scripts/download_checkpoints.py --all
```

If your network cannot reach the GitHub download page, add `--via-api` to use GitHub's public asset API. Both routes work without a token and verify the same SHA-256 checksums.

The release contains **49 checkpoints**: two TIDE-family predictors, 24 inverse generators (four methods × two benchmarks × three seeds), 18 ablation generators, and five inverse support models. Downloads and extracted files are verified against SHA-256 manifests. See [checkpoint inventory and file locations](docs/CHECKPOINTS.md).

## 🚀 Quick Start

### Forward: predict electrolyte properties

```bash
cd forward
python scripts/predict.py \
  --run-dir checkpoints \
  --source-json data/raw/example_formula_data.json \
  --target-transform-params configs/target_transform_params.json \
  --device cpu \
  --predictions-csv /tmp/tide_predictions.csv \
  --metrics-json /tmp/tide_example_metrics.json
```

Use `--run-dir checkpoints/tide` for the shared-representation TIDE model. The single example illustrates the input format; it is not a test-set evaluation. [Forward training, preprocessing and baseline instructions →](forward/README.md)

### Inverse: generate electrolyte formulations

```bash
cd inverse
python scripts/generate_tc_gem.py data/toy/queries.json \
  --model checkpoints/models/tc_ood/tc_gem_seed2.pt \
  --decoder checkpoints/decoder.pt \
  --candidates 2 --steps 2 --device cpu \
  --output /tmp/tc_gem_candidates.json
```

The small command is a smoke test. The paper protocol uses 50 candidates and 100 Heun steps. Queries contain five normalized properties followed by normalized temperature and molality; benchmark-specific normalization is in `inverse/configs/data/`. The output contains a 67-solvent/9-salt composition vector and its active solvent count. [All model families, Table 2 ablations and training commands →](inverse/README.md)

## 📂 Repository Layout

```text
S1-Electrolyte/
├── forward/                    # TIDE, TIDE-HMS, trajectory preprocessing and baselines
│   ├── tide_hms/               # Model, training, trajectory targets and metrics
│   ├── baselines/              # Five-property baseline adaptations
│   ├── configs/                # Experiment protocol and target transformations
│   └── scripts/                # Preprocess, train and predict
├── inverse/                    # TC-GEM, Table 1 baselines and Table 2 ablations
│   ├── src/tc_gem/             # Representation, generators, samplers and evaluation
│   ├── configs/                # Model and benchmark protocols
│   ├── scripts/                # Representation/surrogate/generator training and inference
│   └── results/                # Aggregate Table 1 and Table 2 metrics
├── docs/                       # Checkpoint inventory and data availability
└── scripts/                    # Verified checkpoint download
```

## Data Availability

Training corpora, generated formulation collections, MD data, trajectories and caches are not distributed in this repository. Only minimal format examples, vocabularies, normalization parameters and aggregate main-table metrics are included. Training and benchmark reconstruction require separately supplied data; see [data formats and prerequisites](docs/DATA.md).

The forward TIDE-HMS release and TC-GEM's fixed forward evaluator have separate checkpoints and loading paths. Do not substitute one for the other when reproducing the inverse benchmarks.

## 🤝 Acknowledgements

We acknowledge the authors of F-GCN, MolSets, SMI-TED, GeoMix and Bamboo-Mixer. Source references, retained upstream license files and baseline-specific requirements are described in [forward/baselines/THIRD_PARTY.md](forward/baselines/THIRD_PARTY.md). Third-party components retain their original licenses.

## 🚩 Citation

```bibtex
@misc{qi2026tide,
  title={TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction},
  author={Shuwen Qi and Boxuan Zhang and Jiahui Shi and Zikang Wang and Yun-Pei Liu and Zilin Chen and Haichao Huang and Linjing Li and Daniel Dajun Zeng},
  year={2026}
}

@inproceedings{zhang2027tcgem,
  title={TC-GEM: A Temperature--Concentration Conditioned Generative Model for Electrolyte Formulation Design},
  author={Boxuan Zhang and Shuwen Qi and Jiahui Shi and Zhan'ao Yao and Yun-Pei Liu and Haichao Huang and Zilin Chen and Linjing Li and Daniel Dajun Zeng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
