from __future__ import annotations

from pathlib import Path

import pandas as pd

from buttock_pinn.utils import ensure_dir, read_json


def build_report(config: dict[str, object]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    baseline_dir = output_root / "baseline"
    models_dir = output_root / "models"
    reports_dir = ensure_dir(output_root / "reports")

    baseline_summary = read_json(baseline_dir / "summary.json") if (baseline_dir / "summary.json").exists() else {}
    training_summary = read_json(models_dir / "training_summary.json") if (models_dir / "training_summary.json").exists() else {}

    rows = []
    if baseline_summary:
        rows.append(
            {
                "model": "classical_baseline",
                "rmse": baseline_summary.get("mean_rmse"),
                "mae": baseline_summary.get("mean_mae"),
                "r2": baseline_summary.get("mean_r2"),
            }
        )
    if training_summary:
        test_overall = training_summary.get("test_overall", {})
        rows.append(
            {
                "model": "hybrid_pinn",
                "rmse": test_overall.get("rmse"),
                "mae": test_overall.get("mae"),
                "r2": None,
            }
        )
    comparison_df = pd.DataFrame(rows)
    comparison_path = reports_dir / "comparison_summary.csv"
    comparison_df.to_csv(comparison_path, index=False)
    return {"comparison": comparison_path}
