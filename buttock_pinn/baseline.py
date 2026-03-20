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


def _plot_curve_fit(path: Path, times: np.ndarray, target: np.ndarray, prediction: np.ndarray, curve_id: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(times, target, label="Observed", linewidth=1.2)
    ax.plot(times, prediction, label="Baseline Fit", linewidth=1.2)
    ax.set_xlabel("Time")
    ax.set_ylabel("Target")
    ax.set_title(curve_id)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fit_baseline_models(config: dict[str, Any]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    processed_dir = output_root / "processed"
    baseline_dir = ensure_dir(output_root / "baseline")
    plots_dir = ensure_dir(baseline_dir / "plots")

    bundle, metadata_df, manifest = load_processed_dataset(processed_dir)
    curve_ids = [str(item) for item in bundle["curve_ids"]]
    target = bundle["target"].astype(np.float64)
    strain = bundle["strain"].astype(np.float64)
    times = bundle["times"].astype(np.float64)

    param_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    plot_limit = int(config["baseline"]["plot_examples"])

    for index, curve_id in enumerate(curve_ids):
        params, metrics, prediction = fit_curve(times[index], strain[index], target[index], config)
        param_rows.append(
            {
                "curve_id": curve_id,
                "mu_effective": params.mu_effective,
                "alpha": params.alpha,
                "g_inf": params.g_inf,
                **{f"g_{branch + 1}": float(value) for branch, value in enumerate(params.g)},
                **{f"tau_{branch + 1}": float(value) for branch, value in enumerate(params.tau)},
            }
        )
        metric_rows.append({"curve_id": curve_id, **metrics})
        if index < plot_limit:
            _plot_curve_fit(plots_dir / f"{curve_id}.png", times[index], target[index], prediction, curve_id)

    params_df = pd.DataFrame(param_rows)
    metrics_df = pd.DataFrame(metric_rows)
    merged = metadata_df.merge(params_df, on="curve_id").merge(metrics_df, on="curve_id")

    params_path = baseline_dir / "baseline_params.csv"
    metrics_path = baseline_dir / "baseline_metrics.csv"
    merged_path = baseline_dir / "baseline_summary.csv"
    params_df.to_csv(params_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    merged.to_csv(merged_path, index=False)

    summary = {
        "target_field": manifest["target_field"],
        "mean_rmse": float(metrics_df["rmse"].mean()),
        "mean_mae": float(metrics_df["mae"].mean()),
        "mean_r2": float(metrics_df["r2"].mean()),
        "n_curves": int(len(metrics_df)),
    }
    write_json(baseline_dir / "summary.json", summary)

    return {
        "params": params_path,
        "metrics": metrics_path,
        "summary": baseline_dir / "summary.json",
        "merged": merged_path,
    }
