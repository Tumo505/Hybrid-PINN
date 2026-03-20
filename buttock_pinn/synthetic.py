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


def _blend_positive(a: np.ndarray, b: np.ndarray, mix: float) -> np.ndarray:
    safe_a = np.clip(np.asarray(a, dtype=np.float64), 1e-8, None)
    safe_b = np.clip(np.asarray(b, dtype=np.float64), 1e-8, None)
    return np.exp((1.0 - mix) * np.log(safe_a) + mix * np.log(safe_b))


def generate_synthetic_dataset(config: dict[str, Any]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    processed_dir = output_root / "processed"
    baseline_dir = output_root / "baseline"
    synthetic_dir = ensure_dir(output_root / "synthetic")

    _, metadata_df, manifest = load_processed_dataset(processed_dir)
    params_df = pd.read_csv(baseline_dir / "baseline_params.csv")
    merged = metadata_df.merge(params_df, on="curve_id", how="inner")
    if bool(config["synthetic"].get("use_train_split_only", True)):
        merged = merged[merged["split"] == "train"].reset_index(drop=True)
    if merged.empty:
        raise RuntimeError("Synthetic generation requires at least one training anchor curve.")

    seed = int(config["seed"])
    rng = np.random.default_rng(seed)
    n_curves = int(config["synthetic"]["num_curves"])
    points = int(manifest["resample_points"])
    noise_fraction = float(config["synthetic"]["noise_fraction"])
    target_jitter = float(config["synthetic"]["target_strain_jitter"])
    total_time_jitter = float(config["synthetic"]["total_time_jitter"])
    blend_probability = float(config["synthetic"].get("blend_probability", 0.0))
    high_strain_extra_jitter = float(config["synthetic"].get("high_strain_extra_jitter", 0.0))
    ramp_fraction_range = tuple(float(x) for x in config["synthetic"]["ramp_time_fraction_range"])
    n_branches = int(config["baseline"]["n_branches"])

    weight_columns = ["g_inf"] + [f"g_{idx + 1}" for idx in range(n_branches)]
    tau_columns = [f"tau_{idx + 1}" for idx in range(n_branches)]
    nominal_level_weights_cfg = config["synthetic"].get("nominal_level_weights", {})
    nominal_level_weights = (
        merged["nominal_level"]
        .map(lambda value: float(nominal_level_weights_cfg.get(int(value), 1.0)))
        .to_numpy(dtype=np.float64)
    )
    nominal_level_weights = nominal_level_weights / np.maximum(nominal_level_weights.sum(), 1e-8)

    feature_columns = list(config["data"]["feature_columns"])
    features = []
    curves = []
    metadata_rows = []

    for sample_index in range(n_curves):
        anchor_index = int(rng.choice(len(merged), p=nominal_level_weights))
        anchor = merged.iloc[anchor_index]

        use_blend = bool(len(merged) > 1 and rng.random() < blend_probability)
        if use_blend:
            secondary_index = int(rng.choice(len(merged), p=nominal_level_weights))
            secondary = merged.iloc[secondary_index]
            mix = float(rng.uniform(0.2, 0.8))
        else:
            secondary = anchor
            mix = 0.0

        base_total_time = float((1.0 - mix) * float(anchor["total_time"]) + mix * float(secondary["total_time"]))
        base_target_strain = float((1.0 - mix) * float(anchor["peak_strain"]) + mix * float(secondary["peak_strain"]))
        high_strain_flag = max(float(anchor["nominal_level"]), float(secondary["nominal_level"])) >= 70.0 or base_target_strain >= 0.55
        strain_jitter = target_jitter + (high_strain_extra_jitter if high_strain_flag else 0.0)

        total_time = base_total_time * float(rng.uniform(1.0 - total_time_jitter, 1.0 + total_time_jitter))
        target_strain = base_target_strain * float(rng.uniform(1.0 - strain_jitter, 1.0 + strain_jitter))
        target_strain = float(np.clip(target_strain, 0.05, 0.95))

        blended_mu = _blend_positive(np.array([anchor["mu_effective"]]), np.array([secondary["mu_effective"]]), mix)
        blended_alpha = _blend_positive(np.array([anchor["alpha"]]), np.array([secondary["alpha"]]), mix)
        blended_tau = _blend_positive(
            anchor[tau_columns].to_numpy(dtype=np.float64),
            secondary[tau_columns].to_numpy(dtype=np.float64),
            mix,
        )
        blended_weights = (1.0 - mix) * anchor[weight_columns].to_numpy(dtype=np.float64) + mix * secondary[weight_columns].to_numpy(dtype=np.float64)
        blended_weights = np.clip(blended_weights, 1e-4, None)
        blended_weights = blended_weights / np.maximum(blended_weights.sum(), 1e-8)

        prior_params = BaselineParams(
            mu_effective=float(blended_mu[0]),
            alpha=float(np.clip(blended_alpha[0], 1.01, 25.0)),
            g_inf=float(blended_weights[0]),
            g=blended_weights[1:],
            tau=np.clip(blended_tau, 1e-3, 1e4),
        )

        mu_effective = float(_sample_positive(rng, blended_mu, 0.22 if high_strain_flag else 0.18)[0])
        alpha = float(np.clip(_sample_positive(rng, blended_alpha, 0.14 if high_strain_flag else 0.1)[0], 1.01, 25.0))
        tau = np.clip(_sample_positive(rng, blended_tau, 0.25 if high_strain_flag else 0.18), 1e-3, 1e4)
        weights = _sample_dirichlet_like(rng, blended_weights, scale=35.0 if high_strain_flag else 50.0)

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
        baseline_prediction = simulate_generalized_maxwell(
            times.astype(np.float64),
            strain.astype(np.float64),
            prior_params,
        ).astype(np.float32)
        target = simulate_generalized_maxwell(times.astype(np.float64), strain.astype(np.float64), params).astype(np.float32)
        noise_scale = max(float(np.max(np.abs(target))), 1e-6) * noise_fraction
        noisy_target = target + rng.normal(0.0, noise_scale, size=target.shape).astype(np.float32)
        strain_rate = np.gradient(strain.astype(np.float64), times.astype(np.float64)).astype(np.float32)
        displacement = (strain * float(config["data"]["thickness_mm"])).astype(np.float32)
        features_row = {
            "curve_id": f"synthetic_{sample_index:04d}",
            "nominal_level": float((1.0 - mix) * float(anchor["nominal_level"]) + mix * float(secondary["nominal_level"])),
            "rate_code": float((1.0 - mix) * float(anchor["rate_code"]) + mix * float(secondary["rate_code"])),
            "replicate": 0.0,
            "peak_strain": float(target_strain),
            "time_to_95_strain": float(times[np.where(strain >= 0.95 * target_strain)[0][0]]),
            "total_time": float(total_time),
            "split": "train",
            "source": "synthetic",
            "source_primary": str(anchor["curve_id"]),
            "source_secondary": str(secondary["curve_id"]),
            "blend_mix": mix,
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
                "baseline_prediction": baseline_prediction,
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
