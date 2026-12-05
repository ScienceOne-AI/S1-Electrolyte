# Reproducibility protocol

1. Place the formula JSON under `data/raw/` and trajectories under `data/traj/`.
2. Run `scripts/preprocess.py` once to generate trajectory caches and `data/splits/formula_split_seed42.json`.
3. Reuse that manifest for every method, ablation, and baseline. Training intentionally fails when the manifest is absent, uses a legacy grouping protocol, or does not cover the input systems.
4. Fit property transformations and trajectory normalization statistics using training systems only.
5. Run Stage I to its final configured epoch, select the Stage II checkpoint using validation property loss, and access the test split only for final reporting.

No executable TIDE or baseline adapter accepts a validation-R2 threshold, saves an R2-threshold checkpoint, or stops when validation R2 reaches a target. R2 is reporting-only. Stage I runs for the configured number of epochs using training trajectories only. Stage II checkpoint selection and early stopping use validation property loss; validation trajectories are never loaded.

The system identity includes only unordered canonical solvent and salt SMILES. It excludes temperature, component ratios, and salt concentration. Consequently, no condition or composition variant of the same chemical system can cross splits.

The current trajectory cache format averages the reciprocal distances of the nearest donor atoms, reconstructs molecules across periodic boundaries, and unwraps molecular centers of mass across frames before computing displacement targets. Regenerate legacy split manifests and trajectory caches with `scripts/preprocess.py --force` before training.

The canonical parameters are stored in `configs/experiment_protocol.json`. The executable defaults are tested against that file by `tests/test_experiment_protocol.py`.

Run the release checks with:

```bash
python -m unittest discover -s tests -v
python -m py_compile tide_hms/*.py scripts/*.py baselines/adapters/*.py
python scripts/list_experiments.py
```
