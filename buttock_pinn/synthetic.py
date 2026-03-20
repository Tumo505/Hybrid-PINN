from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from buttock_pinn.baseline import BaselineParams, simulate_generalized_maxwell
from buttock_pinn.data import load_processed_dataset
from buttock_pinn.utils import ensure_dir, write_json


def _sample_positive(rng: np.random.Generator, values: np.ndarray, jitter: float) -> np.ndarray:
    safe = np.clip(values.astype(float), 1e-6, None)
    return np.exp(rng.normal(np.log(safe), jitter))


def _sample_dirichlet_like(rng: np.random.Generator, mean_weights: np.ndarray, scale: float = 50.0) -> np.ndarray:
    alpha = np.clip(mean_weights, 1e-3, None) * scale
    weights = rng.gamma(alpha, 1.0)
    return weights / np.maximum(weights.sum(), 1e-8)


def _build_ramp_hold_history(
    rng: np.random.Generator,
    total_time: float,
    target_strain: float,
    points: int,
    ramp_fraction_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    time_grid = np.linspace(0.0, total_time, points, dtype=np.float32)
    min_frac, max_frac = ramp_fraction_range
    ramp_time = float(total_time * rng.uniform(min_frac, max_frac))
    ramp_time = max(ramp_time, total_time / points)
    strain = np.where(
        time_grid <= ramp_time,
        target_strain * (time_grid / ramp_time),
        target_strain,
    ).astype(np.float32)
    return time_grid, strain


def generate_synthetic_dataset(config: dict[str, Any]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    processed_dir = output_root / "processed"
    baseline_dir = output_root / "baseline"
    synthetic_dir = ensure_dir(output_root / "synthetic")

    _, metadata_df, manifest = load_processed_dataset(processed_dir)
    params_df = pd.read_csv(baseline_dir / "baseline_params.csv")
    merged = metadata_df.merge(params_df, on="curve_id", how="inner")

    seed = int(config["seed"])
    rng = np.random.default_rng(seed)
    n_curves = int(config["synthetic"]["num_curves"])
    points = int(manifest["resample_points"])
    noise_fraction = float(config["synthetic"]["noise_fraction"])
    target_jitter = float(config["synthetic"]["target_strain_jitter"])
    total_time_jitter = float(config["synthetic"]["total_time_jitter"])
    ramp_fraction_range = tuple(float(x) for x in config["synthetic"]["ramp_time_fraction_range"])
    n_branches = int(config["baseline"]["n_branches"])

    weight_columns = ["g_inf"] + [f"g_{idx + 1}" for idx in range(n_branches)]
    tau_columns = [f"tau_{idx + 1}" for idx in range(n_branches)]
    mean_weights = merged[weight_columns].mean().to_numpy(dtype=np.float64)

    feature_columns = list(config["data"]["feature_columns"])
    features = []
    curves = []
    metadata_rows = []

    for sample_index in range(n_curves):
        anchor = merged.sample(n=1, replace=True, random_state=int(rng.integers(1, 1_000_000))).iloc[0]
        total_time = float(anchor["total_time"]) * float(rng.uniform(1.0 - total_time_jitter, 1.0 + total_time_jitter))
        target_strain = float(anchor["peak_strain"]) * float(rng.uniform(1.0 - target_jitter, 1.0 + target_jitter))
        target_strain = float(np.clip(target_strain, 0.05, 0.95))

        mu_effective = float(_sample_positive(rng, np.array([anchor["mu_effective"]]), 0.25)[0])
        alpha = float(np.clip(_sample_positive(rng, np.array([anchor["alpha"]]), 0.12)[0], 1.01, 25.0))
        tau = np.clip(_sample_positive(rng, anchor[tau_columns].to_numpy(dtype=np.float64), 0.2), 1e-3, 1e4)
        weights = _sample_dirichlet_like(rng, mean_weights)

        params = BaselineParams(
            mu_effective=mu_effective,
            alpha=alpha,
            g_inf=float(weights[0]),
            g=weights[1:],
            tau=tau,
        )
        times, strain = _build_ramp_hold_history(
            rng=rng,
            total_time=total_time,
            target_strain=target_strain,
            points=points,
            ramp_fraction_range=ramp_fraction_range,
        )
        target = simulate_generalized_maxwell(times.astype(np.float64), strain.astype(np.float64), params).astype(np.float32)
        noise_scale = max(float(np.max(np.abs(target))), 1e-6) * noise_fraction
        noisy_target = target + rng.normal(0.0, noise_scale, size=target.shape).astype(np.float32)
        strain_rate = np.gradient(strain.astype(np.float64), times.astype(np.float64)).astype(np.float32)
        displacement = (strain * float(config["data"]["thickness_mm"])).astype(np.float32)
        features_row = {
            "curve_id": f"synthetic_{sample_index:04d}",
            "nominal_level": float(anchor["nominal_level"]),
            "rate_code": float(anchor["rate_code"]),
            "replicate": 0.0,
            "peak_strain": float(target_strain),
            "time_to_95_strain": float(times[np.where(strain >= 0.95 * target_strain)[0][0]]),
            "total_time": float(total_time),
            "split": "train",
            "source": "synthetic",
            "mu_effective": mu_effective,
            "alpha": alpha,
            "g_inf": float(weights[0]),
            **{f"g_{branch + 1}": float(value) for branch, value in enumerate(weights[1:])},
            **{f"tau_{branch + 1}": float(value) for branch, value in enumerate(tau)},
        }
        metadata_rows.append(features_row)
        features.append(np.asarray([features_row[column] for column in feature_columns], dtype=np.float32))
        curves.append(
            {
                "curve_id": features_row["curve_id"],
                "times": times.astype(np.float32),
                "normalized_time": (times / max(total_time, 1e-6)).astype(np.float32),
                "baseline_prediction": target.astype(np.float32),
                "force": noisy_target.astype(np.float32),
                "displacement": displacement,
                "strain": strain.astype(np.float32),
                "strain_rate": strain_rate,
                "target": noisy_target.astype(np.float32),
            }
        )

    dataset_path = synthetic_dir / "dataset.npz"
    metadata_path = synthetic_dir / "metadata.csv"
    manifest_path = synthetic_dir / "manifest.json"
    np.savez_compressed(
        dataset_path,
        curve_ids=np.asarray([row["curve_id"] for row in metadata_rows]),
        features=np.stack(features),
        times=np.stack([item["times"] for item in curves]),
        normalized_time=np.stack([item["normalized_time"] for item in curves]),
        baseline_prediction=np.stack([item["baseline_prediction"] for item in curves]),
        force=np.stack([item["force"] for item in curves]),
        displacement=np.stack([item["displacement"] for item in curves]),
        strain=np.stack([item["strain"] for item in curves]),
        strain_rate=np.stack([item["strain_rate"] for item in curves]),
        target=np.stack([item["target"] for item in curves]),
    )
    pd.DataFrame(metadata_rows).to_csv(metadata_path, index=False)
    write_json(
        manifest_path,
        {
            "source": "synthetic",
            "feature_columns": feature_columns,
            "target_field": manifest["target_field"],
            "num_curves": n_curves,
        },
    )
    return {"dataset": dataset_path, "metadata": metadata_path, "manifest": manifest_path}
