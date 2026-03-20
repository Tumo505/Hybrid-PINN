from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from buttock_pinn.data import load_processed_dataset
from buttock_pinn.utils import ensure_dir, write_json


@dataclass
class BaselineParams:
    mu_effective: float
    alpha: float
    g_inf: float
    g: np.ndarray
    tau: np.ndarray


def _param_columns(n_branches: int) -> list[str]:
    return ["mu_effective", "alpha", "g_inf"] + [f"g_{idx + 1}" for idx in range(n_branches)] + [
        f"tau_{idx + 1}" for idx in range(n_branches)
    ]


def _params_to_row(curve_id: str, params: BaselineParams) -> dict[str, float | str]:
    return {
        "curve_id": curve_id,
        "mu_effective": params.mu_effective,
        "alpha": params.alpha,
        "g_inf": params.g_inf,
        **{f"g_{branch + 1}": float(value) for branch, value in enumerate(params.g)},
        **{f"tau_{branch + 1}": float(value) for branch, value in enumerate(params.tau)},
    }


def ogden_nominal_response(strain: np.ndarray, mu_effective: float, alpha: float) -> np.ndarray:
    safe_strain = np.clip(strain, 0.0, 0.95)
    stretch = np.clip(1.0 - safe_strain, 0.05, None)
    alpha = float(np.clip(alpha, 1.01, 25.0))
    mu_effective = float(np.clip(mu_effective, 1e-8, 1e6))
    response = (2.0 * mu_effective / np.maximum(alpha, 1e-5)) * (
        np.power(stretch, alpha - 1.0) - np.power(stretch, -0.5 * alpha - 1.0)
    )
    return response.astype(np.float64)


def simulate_generalized_maxwell(
    times: np.ndarray,
    strain: np.ndarray,
    params: BaselineParams,
) -> np.ndarray:
    eq_force = ogden_nominal_response(strain, params.mu_effective, params.alpha)
    branches = len(params.g)
    states = np.zeros(branches, dtype=np.float64)
    total = np.zeros_like(eq_force, dtype=np.float64)
    for index in range(eq_force.shape[0]):
        if index == 0:
            dt = 0.0
        else:
            dt = max(float(times[index] - times[index - 1]), 1e-8)
        decay = np.exp(-dt / np.maximum(params.tau, 1e-6))
        states = decay * states + (1.0 - decay) * (params.g * eq_force[index])
        total[index] = params.g_inf * eq_force[index] + states.sum()
    return total


def _unpack_params(raw: np.ndarray, n_branches: int) -> BaselineParams:
    mu_effective = np.exp(raw[0])
    alpha = np.exp(raw[1]) + 1.0
    weight_logits = raw[2 : 3 + n_branches]
    tau_logs = raw[3 + n_branches :]
    weights = np.exp(weight_logits - np.max(weight_logits))
    weights = weights / np.maximum(weights.sum(), 1e-8)
    g_inf = float(weights[0])
    g = weights[1:]
    tau = np.exp(tau_logs)
    return BaselineParams(mu_effective=mu_effective, alpha=alpha, g_inf=g_inf, g=g, tau=tau)


def _curve_residuals(raw: np.ndarray, times: np.ndarray, strain: np.ndarray, target: np.ndarray, n_branches: int) -> np.ndarray:
    params = _unpack_params(raw, n_branches=n_branches)
    prediction = simulate_generalized_maxwell(times, strain, params)
    weights = np.ones_like(target)
    weights[: max(8, target.shape[0] // 12)] = 2.0
    return (prediction - target) * weights


def fit_curve(times: np.ndarray, strain: np.ndarray, target: np.ndarray, config: dict[str, Any]) -> tuple[BaselineParams, dict[str, float], np.ndarray]:
    n_branches = int(config["baseline"]["n_branches"])
    target_scale = max(float(np.max(np.abs(target))), 1e-6)
    initial = np.concatenate(
        [
            np.array([np.log(target_scale), np.log(float(config["baseline"]["initial_alpha"]) - 1.0)]),
            np.zeros(n_branches + 1, dtype=np.float64),
            np.log(np.asarray(config["baseline"]["initial_taus"], dtype=np.float64)),
        ]
    )
    lower_bounds = np.concatenate(
        [
            np.array([np.log(1e-8), np.log(1.01 - 1.0 + 1e-6)]),
            np.full(n_branches + 1, -6.0),
            np.log(np.full(n_branches, 1e-3)),
        ]
    )
    upper_bounds = np.concatenate(
        [
            np.array([np.log(1e6), np.log(25.0 - 1.0)]),
            np.full(n_branches + 1, 6.0),
            np.log(np.full(n_branches, 1e4)),
        ]
    )
    result = least_squares(
        _curve_residuals,
        x0=initial,
        args=(times.astype(np.float64), strain.astype(np.float64), target.astype(np.float64), n_branches),
        max_nfev=int(config["baseline"]["max_nfev"]),
        bounds=(lower_bounds, upper_bounds),
        verbose=0,
    )
    params = _unpack_params(result.x, n_branches=n_branches)
    prediction = simulate_generalized_maxwell(times, strain, params)
    residual = prediction - target
    metrics = {
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - (np.sum(residual**2) / np.maximum(np.sum((target - target.mean()) ** 2), 1e-8))),
        "success": float(result.success),
        "cost": float(result.cost),
    }
    return params, metrics, prediction


def _transform_param_frame(frame: pd.DataFrame, n_branches: int) -> pd.DataFrame:
    transformed = frame.copy()
    transformed["mu_effective"] = np.log(np.clip(transformed["mu_effective"].astype(float), 1e-8, None))
    transformed["alpha"] = np.clip(transformed["alpha"].astype(float), 1.01, 25.0)
    for idx in range(n_branches):
        tau_col = f"tau_{idx + 1}"
        transformed[tau_col] = np.log(np.clip(transformed[tau_col].astype(float), 1e-3, None))
    return transformed


def _params_from_series(row: pd.Series, n_branches: int) -> BaselineParams:
    weight_cols = ["g_inf"] + [f"g_{idx + 1}" for idx in range(n_branches)]
    weights = row[weight_cols].to_numpy(dtype=np.float64)
    weights = np.clip(weights, 1e-6, None)
    weights = weights / np.maximum(weights.sum(), 1e-8)
    tau = np.exp(row[[f"tau_{idx + 1}" for idx in range(n_branches)]].to_numpy(dtype=np.float64))
    return BaselineParams(
        mu_effective=float(np.exp(row["mu_effective"])),
        alpha=float(np.clip(row["alpha"], 1.01, 25.0)),
        g_inf=float(weights[0]),
        g=weights[1:],
        tau=tau,
    )


def _compute_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = prediction - target
    return {
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - (np.sum(residual**2) / np.maximum(np.sum((target - target.mean()) ** 2), 1e-8))),
    }


def _plot_curve_fit(path: Path, times: np.ndarray, target: np.ndarray, prediction: np.ndarray, curve_id: str, label: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(times, target, label="Observed", linewidth=1.2)
    ax.plot(times, prediction, label=label, linewidth=1.2)
    ax.set_xlabel("Time")
    ax.set_ylabel("Target")
    ax.set_title(curve_id)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _conditioned_baseline(
    metadata_df: pd.DataFrame,
    params_df: pd.DataFrame,
    bundle: dict[str, np.ndarray],
    config: dict[str, Any],
    conditioned_dir: Path,
) -> dict[str, Path]:
    n_branches = int(config["baseline"]["n_branches"])
    feature_columns = list(config["baseline"]["conditioning_feature_columns"])
    k_neighbors = int(config["baseline"]["conditioning_k"])
    power = float(config["baseline"]["conditioning_power"])

    merged = metadata_df.merge(params_df, on="curve_id", how="inner")
    transformed_params = _transform_param_frame(merged[["curve_id", *feature_columns, "split", *_param_columns(n_branches)]], n_branches)
    curve_ids = [str(item) for item in bundle["curve_ids"]]
    id_to_idx = {curve_id: idx for idx, curve_id in enumerate(curve_ids)}

    train_rows = transformed_params[transformed_params["split"] == "train"].reset_index(drop=True)
    if train_rows.empty:
        raise RuntimeError("Conditioned baseline requires at least one training curve.")

    train_features = train_rows[feature_columns].astype(float).to_numpy(dtype=np.float64)
    feature_mean = train_features.mean(axis=0)
    feature_std = train_features.std(axis=0)
    feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)
    train_features = (train_features - feature_mean) / feature_std
    train_param_matrix = train_rows[_param_columns(n_branches)].to_numpy(dtype=np.float64)

    metric_rows: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    plots_dir = ensure_dir(conditioned_dir / "plots")
    plotted = 0
    plot_limit = int(config["baseline"]["plot_examples"])

    for row in transformed_params.itertuples(index=False):
        curve_id = str(row.curve_id)
        query_feature = (np.asarray([getattr(row, column) for column in feature_columns], dtype=np.float64) - feature_mean) / feature_std
        candidate_rows = train_rows.copy()
        candidate_features = train_features
        candidate_params = train_param_matrix
        if row.split == "train" and len(train_rows) > 1:
            mask = candidate_rows["curve_id"] != curve_id
            candidate_rows = candidate_rows[mask].reset_index(drop=True)
            candidate_features = train_features[mask.to_numpy()]
            candidate_params = train_param_matrix[mask.to_numpy()]
        same_level_mask = candidate_rows["nominal_level"].to_numpy(dtype=float) == float(row.nominal_level)
        if np.any(same_level_mask):
            candidate_rows = candidate_rows[same_level_mask].reset_index(drop=True)
            candidate_features = candidate_features[same_level_mask]
            candidate_params = candidate_params[same_level_mask]
        distances = np.linalg.norm(candidate_features - query_feature[None, :], axis=1)
        order = np.argsort(distances)
        k = min(k_neighbors, len(order))
        chosen = order[:k]
        neighbor_distances = distances[chosen]
        if np.any(neighbor_distances < 1e-10):
            weights = np.zeros_like(neighbor_distances)
            weights[np.argmin(neighbor_distances)] = 1.0
        else:
            weights = 1.0 / np.power(np.maximum(neighbor_distances, 1e-6), power)
            weights = weights / np.maximum(weights.sum(), 1e-8)
        predicted_vector = np.average(candidate_params[chosen], axis=0, weights=weights)
        predicted_series = pd.Series(predicted_vector, index=_param_columns(n_branches))
        predicted_params = _params_from_series(predicted_series, n_branches)

        bundle_index = id_to_idx[curve_id]
        times = bundle["times"][bundle_index].astype(np.float64)
        strain = bundle["strain"][bundle_index].astype(np.float64)
        target = bundle["target"][bundle_index].astype(np.float64)
        prediction = simulate_generalized_maxwell(times, strain, predicted_params)
        metrics = _compute_metrics(target, prediction)
        metric_rows.append(
            {
                "curve_id": curve_id,
                "split": row.split,
                "neighbor_count": k,
                **metrics,
            }
        )
        param_rows.append(_params_to_row(curve_id, predicted_params))
        prediction_rows.append({"curve_id": curve_id, "prediction": prediction.astype(np.float32)})

        if row.split in {"val", "test"} and plotted < plot_limit:
            _plot_curve_fit(plots_dir / f"{curve_id}.png", times, target, prediction, curve_id, "Conditioned Baseline")
            plotted += 1

    metrics_df = pd.DataFrame(metric_rows)
    params_out_df = pd.DataFrame(param_rows)
    metrics_path = conditioned_dir / "conditioned_metrics.csv"
    params_path = conditioned_dir / "conditioned_params.csv"
    predictions_path = conditioned_dir / "conditioned_predictions.npz"
    metrics_df.to_csv(metrics_path, index=False)
    params_out_df.to_csv(params_path, index=False)
    np.savez_compressed(
        predictions_path,
        curve_ids=np.asarray([row["curve_id"] for row in prediction_rows]),
        prediction=np.stack([row["prediction"] for row in prediction_rows]),
    )

    split_summary = {}
    for split_name in ["train", "val", "test"]:
        split_df = metrics_df[metrics_df["split"] == split_name]
        if split_df.empty:
            continue
        split_summary[split_name] = {
            "rmse": float(split_df["rmse"].mean()),
            "mae": float(split_df["mae"].mean()),
            "r2": float(split_df["r2"].mean()),
            "n_curves": int(len(split_df)),
        }
    summary = {
        "feature_columns": feature_columns,
        "k_neighbors": k_neighbors,
        "distance_power": power,
        "splits": split_summary,
    }
    summary_path = conditioned_dir / "summary.json"
    write_json(summary_path, summary)

    return {
        "params": params_path,
        "metrics": metrics_path,
        "summary": summary_path,
        "predictions": predictions_path,
    }


def fit_baseline_models(config: dict[str, Any]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    processed_dir = output_root / "processed"
    baseline_dir = ensure_dir(output_root / "baseline")
    plots_dir = ensure_dir(baseline_dir / "plots")
    conditioned_dir = ensure_dir(baseline_dir / "conditioned")

    bundle, metadata_df, manifest = load_processed_dataset(processed_dir)
    curve_ids = [str(item) for item in bundle["curve_ids"]]
    target = bundle["target"].astype(np.float64)
    strain = bundle["strain"].astype(np.float64)
    times = bundle["times"].astype(np.float64)

    param_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    direct_predictions: list[np.ndarray] = []
    plot_limit = int(config["baseline"]["plot_examples"])

    for index, curve_id in enumerate(curve_ids):
        params, metrics, prediction = fit_curve(times[index], strain[index], target[index], config)
        param_rows.append(_params_to_row(curve_id, params))
        metric_rows.append({"curve_id": curve_id, **metrics})
        direct_predictions.append(prediction.astype(np.float32))
        if index < plot_limit:
            _plot_curve_fit(plots_dir / f"{curve_id}.png", times[index], target[index], prediction, curve_id, "Baseline Fit")

    params_df = pd.DataFrame(param_rows)
    metrics_df = pd.DataFrame(metric_rows)
    merged = metadata_df.merge(params_df, on="curve_id").merge(metrics_df, on="curve_id")

    params_path = baseline_dir / "baseline_params.csv"
    metrics_path = baseline_dir / "baseline_metrics.csv"
    merged_path = baseline_dir / "baseline_summary.csv"
    direct_predictions_path = baseline_dir / "baseline_predictions.npz"
    params_df.to_csv(params_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    merged.to_csv(merged_path, index=False)
    np.savez_compressed(
        direct_predictions_path,
        curve_ids=np.asarray(curve_ids),
        prediction=np.stack(direct_predictions),
    )

    direct_summary = {
        "target_field": manifest["target_field"],
        "mean_rmse": float(metrics_df["rmse"].mean()),
        "mean_mae": float(metrics_df["mae"].mean()),
        "mean_r2": float(metrics_df["r2"].mean()),
        "n_curves": int(len(metrics_df)),
    }
    direct_summary_path = baseline_dir / "summary.json"
    write_json(direct_summary_path, direct_summary)

    conditioned_paths = _conditioned_baseline(
        metadata_df=metadata_df,
        params_df=params_df,
        bundle=bundle,
        config=config,
        conditioned_dir=conditioned_dir,
    )

    return {
        "params": params_path,
        "metrics": metrics_path,
        "summary": direct_summary_path,
        "merged": merged_path,
        "predictions": direct_predictions_path,
        "conditioned_params": conditioned_paths["params"],
        "conditioned_metrics": conditioned_paths["metrics"],
        "conditioned_summary": conditioned_paths["summary"],
        "conditioned_predictions": conditioned_paths["predictions"],
    }
