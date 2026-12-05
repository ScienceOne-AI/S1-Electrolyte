# Environment

The reported experiment environment is Python 3.11.15, PyTorch 2.1.0, NumPy
1.26.4, pandas 2.2.1, SciPy 1.16.3, PyYAML 6.0.1, Matplotlib 3.10.8, and RDKit
2023.9.6. These versions are pinned in `environment.yml` and `pyproject.toml`.
The original runs used this environment; use a CUDA-compatible PyTorch build for your hardware.

Create the exact public environment with:

```bash
conda env create -f environment.yml
conda activate tc-gem-repro
python -m pip install -e .
```

CPU execution is sufficient for tests, forward
prediction on small inputs, and small generation smoke tests. Full training and
the reported candidate budgets require CUDA; the original runs used eight A100
GPUs. Hardware changes can alter runtime and minute floating-point details, but
not the definitions of the reported metrics.
