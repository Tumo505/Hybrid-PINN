from __future__ import annotations

from pathlib import Path

import pandas as pd

from buttock_pinn.utils import ensure_dir, read_json


def build_report(config: dict[str, object]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    baseline_dir = output_root / "baseline"
    conditioned_dir = baseline_dir / "conditioned"
    models_dir = output_root / "models"
    reports_dir = ensure_dir(output_root / "reports")

    baseline_summary = read_json(baseline_dir / "summary.json") if (baseline_dir / "summary.json").exists() else {}
    conditioned_summary = read_json(conditioned_dir / "summary.json") if (conditioned_dir / "summary.json").exists() else {}
    training_summary = read_json(models_dir / "training_summary.json") if (models_dir / "training_summary.json").exists() else {}

    rows = []
    if baseline_summary:
        rows.append(
            {
                "model": "classical_baseline_oracle",
                "evaluation_split": "all_curves",
                "rmse": baseline_summary.get("mean_rmse"),
                "mae": baseline_summary.get("mean_mae"),
                "r2": baseline_summary.get("mean_r2"),
            }
        )
    if conditioned_summary:
        for split_name, metrics in conditioned_summary.get("splits", {}).items():
            if split_name == "train":
                continue
            rows.append(
                {
                    "model": "classical_baseline_conditioned",
                    "evaluation_split": split_name,
                    "rmse": metrics.get("rmse"),
                    "mae": metrics.get("mae"),
                    "r2": metrics.get("r2"),
                }
            )
    if training_summary:
        for split_name in ["val_overall", "test_overall"]:
            metrics = training_summary.get(split_name, {})
            rows.append(
                {
                    "model": "hybrid_pinn",
                    "evaluation_split": split_name.replace("_overall", ""),
                    "rmse": metrics.get("rmse"),
                    "mae": metrics.get("mae"),
                    "r2": None,
                }
            )
    comparison_df = pd.DataFrame(rows)
    comparison_path = reports_dir / "comparison_summary.csv"
    comparison_df.to_csv(comparison_path, index=False)
    return {"comparison": comparison_path}
