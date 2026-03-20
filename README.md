# Buttock PINN Pipeline

This project turns the raw buttock adipose tissue Excel workbooks into a reproducible research pipeline for:

- experimental data ingestion and quality control
- classical nonlinear viscoelastic baseline fitting
- feature-conditioned classical baseline prediction for held-out curves
- physics-consistent synthetic data generation
- baseline-informed hybrid physics-informed neural network training on CUDA
- comparative evaluation and report plots

## Project layout

```text
configs/                YAML configuration
buttock_pinn/           Python package
outputs/
  processed/            Parsed and resampled datasets
  baseline/             Classical fit parameters, metrics, and plots
  synthetic/            Synthetic training curves and metadata
  models/               Trained PyTorch checkpoints and metrics
  reports/              Figures and summaries
```

## Quick start

Run the full pipeline:

```powershell
python -m buttock_pinn.cli run --config configs/default.yaml
```

Run a fast smoke test:

```powershell
python -m buttock_pinn.cli run --config configs/default.yaml --quick
```

Run each stage separately:

```powershell
python -m buttock_pinn.cli ingest --config configs/default.yaml
python -m buttock_pinn.cli fit-baseline --config configs/default.yaml
python -m buttock_pinn.cli generate-synthetic --config configs/default.yaml
python -m buttock_pinn.cli train --config configs/default.yaml
python -m buttock_pinn.cli evaluate --config configs/default.yaml
```

## Notes and assumptions

- The raw workbook headers report time as `Time of Contact [ms]`, but the thesis material suggests there may be a unit mismatch. The pipeline keeps raw units by default and exposes `data.time_scale` so you can correct this later without changing code.
- If specimen area is not available, the baseline and PINN are trained on force rather than stress. In that case the baseline reports `mu_effective` rather than a true stress-scale modulus.
- The training config defaults to CUDA and is intended to run on `NVIDIA GeForce RTX 5070 Ti Laptop GPU`.
