from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from buttock_pinn.data import load_processed_dataset
from buttock_pinn.model import HybridPINN
from buttock_pinn.utils import ensure_dir, write_json


@dataclass
class SequenceBatch:
    times: torch.Tensor
    strain: torch.Tensor
    strain_rate: torch.Tensor
    baseline_prediction: torch.Tensor
    target: torch.Tensor
    features: torch.Tensor
    sample_scale: torch.Tensor
    loss_weight: torch.Tensor
    curve_ids: list[str]


class CurveDataset(Dataset):
    def __init__(self, payload: dict[str, np.ndarray], metadata: pd.DataFrame, split: str) -> None:
        self.payload = payload
        self.metadata = metadata[metadata["split"] == split].reset_index(drop=True)
        if self.metadata.empty:
            self.indices = np.asarray([], dtype=int)
            return
        curve_ids = [str(item) for item in payload["curve_ids"]]
        id_to_idx = {curve_id: idx for idx, curve_id in enumerate(curve_ids)}
        self.indices = np.asarray([id_to_idx[curve_id] for curve_id in self.metadata["curve_id"]], dtype=int)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> dict[str, Any]:
        payload_index = int(self.indices[index])
        return {
            "curve_id": str(self.payload["curve_ids"][payload_index]),
            "times": self.payload["times"][payload_index].astype(np.float32),
            "strain": self.payload["strain"][payload_index].astype(np.float32),
            "strain_rate": self.payload["strain_rate"][payload_index].astype(np.float32),
            "baseline_prediction": self.payload["baseline_prediction"][payload_index].astype(np.float32),
            "target": self.payload["target"][payload_index].astype(np.float32),
            "features": self.payload["features"][payload_index].astype(np.float32),
            "sample_scale": np.float32(self.payload["sample_scale"][payload_index]),
            "loss_weight": np.float32(self.payload["loss_weight"][payload_index]),
        }


class ArrayDataset(Dataset):
    def __init__(self, payload: dict[str, np.ndarray]) -> None:
        self.payload = payload

    def __len__(self) -> int:
        return int(len(self.payload["curve_ids"]))

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "curve_id": str(self.payload["curve_ids"][index]),
            "times": self.payload["times"][index].astype(np.float32),
            "strain": self.payload["strain"][index].astype(np.float32),
            "strain_rate": self.payload["strain_rate"][index].astype(np.float32),
            "baseline_prediction": self.payload["baseline_prediction"][index].astype(np.float32),
            "target": self.payload["target"][index].astype(np.float32),
            "features": self.payload["features"][index].astype(np.float32),
            "sample_scale": np.float32(self.payload["sample_scale"][index]),
            "loss_weight": np.float32(self.payload["loss_weight"][index]),
        }


def _collate(batch: list[dict[str, Any]]) -> SequenceBatch:
    return SequenceBatch(
        times=torch.tensor(np.stack([item["times"] for item in batch]), dtype=torch.float32),
        strain=torch.tensor(np.stack([item["strain"] for item in batch]), dtype=torch.float32),
        strain_rate=torch.tensor(np.stack([item["strain_rate"] for item in batch]), dtype=torch.float32),
        baseline_prediction=torch.tensor(np.stack([item["baseline_prediction"] for item in batch]), dtype=torch.float32),
        target=torch.tensor(np.stack([item["target"] for item in batch]), dtype=torch.float32),
        features=torch.tensor(np.stack([item["features"] for item in batch]), dtype=torch.float32),
        sample_scale=torch.tensor(np.asarray([item["sample_scale"] for item in batch]), dtype=torch.float32),
        loss_weight=torch.tensor(np.asarray([item["loss_weight"] for item in batch]), dtype=torch.float32),
        curve_ids=[str(item["curve_id"]) for item in batch],
    )


def _choose_device(config: dict[str, Any]) -> torch.device:
    requested = str(config["training"]["device"]).lower()
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto":
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            return torch.device("cuda")
        return torch.device("cpu")
    raise ValueError(f"Unsupported device mode: {requested}")


def _compute_scalers(payload: dict[str, np.ndarray], metadata: pd.DataFrame) -> dict[str, Any]:
    train_ids = set(metadata.loc[metadata["split"] == "train", "curve_id"].tolist())
    curve_ids = [str(item) for item in payload["curve_ids"]]
    train_indices = [idx for idx, curve_id in enumerate(curve_ids) if curve_id in train_ids]
    if not train_indices:
        train_indices = list(range(len(curve_ids)))
    target_scale = float(np.max(np.abs(payload["target"][train_indices])))
    feature_mean = payload["features"][train_indices].mean(axis=0)
    feature_std = payload["features"][train_indices].std(axis=0)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)
    return {
        "target_scale": max(target_scale, 1e-6),
        "feature_mean": feature_mean.astype(np.float32),
        "feature_std": feature_std.astype(np.float32),
    }


def _load_prediction_map(path: Path) -> dict[str, np.ndarray]:
    payload = np.load(path, allow_pickle=True)
    return {
        str(curve_id): prediction.astype(np.float32)
        for curve_id, prediction in zip(payload["curve_ids"], payload["prediction"], strict=False)
    }


def _attach_real_baseline_predictions(
    payload: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    baseline_dir: Path,
) -> dict[str, np.ndarray]:
    direct_map = _load_prediction_map(baseline_dir / "baseline_predictions.npz")
    conditioned_map = _load_prediction_map(baseline_dir / "conditioned" / "conditioned_predictions.npz")
    split_lookup = metadata.set_index("curve_id")["split"].to_dict()
    baseline_rows = []
    for curve_id in [str(item) for item in payload["curve_ids"]]:
        split = split_lookup.get(curve_id, "train")
        if split == "train":
            baseline_rows.append(direct_map.get(curve_id, conditioned_map[curve_id]))
        else:
            baseline_rows.append(conditioned_map.get(curve_id, direct_map[curve_id]))
    enriched = dict(payload)
    enriched["baseline_prediction"] = np.stack(baseline_rows).astype(np.float32)
    return enriched


def _scale_payload(payload: dict[str, np.ndarray], scalers: dict[str, Any]) -> dict[str, np.ndarray]:
    scaled = {key: value for key, value in payload.items()}
    target_scale = float(scalers["target_scale"])
    scaled["target"] = payload["target"] / target_scale
    scaled["baseline_prediction"] = payload["baseline_prediction"] / target_scale
    scaled["features"] = (payload["features"] - scalers["feature_mean"]) / scalers["feature_std"]
    scaled["sample_scale"] = np.clip(np.max(np.abs(scaled["target"]), axis=1), 0.05, None).astype(np.float32)
    return scaled


def _attach_loss_weights(payload: dict[str, np.ndarray], metadata: pd.DataFrame, config: dict[str, Any]) -> dict[str, np.ndarray]:
    power = float(config["training"]["high_strain_loss_power"])
    curve_ids = [str(item) for item in payload["curve_ids"]]
    lookup = metadata.set_index("curve_id")
    peak_strains = []
    for curve_id in curve_ids:
        if curve_id in lookup.index:
            peak_strains.append(float(lookup.loc[curve_id, "peak_strain"]))
        else:
            peak_strains.append(0.0)
    peak_strains_arr = np.asarray(peak_strains, dtype=np.float32)
    max_peak = max(float(np.max(peak_strains_arr)), 1e-6)
    normalized = np.clip(peak_strains_arr / max_peak, 0.0, 1.0)
    loss_weight = 1.0 + np.power(normalized, power)
    enriched = dict(payload)
    enriched["loss_weight"] = loss_weight.astype(np.float32)
    return enriched


def _run_epoch(
    model: HybridPINN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    config: dict[str, Any],
) -> dict[str, float]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total_data = 0.0
    total_phys = 0.0
    total_smooth = 0.0
    batches = 0
    correction_penalty = float(config["training"]["correction_penalty"])
    smoothness_penalty = float(config["training"]["smoothness_penalty"])

    for batch in loader:
        times = batch.times.to(device, non_blocking=True)
        strain = batch.strain.to(device, non_blocking=True)
        strain_rate = batch.strain_rate.to(device, non_blocking=True)
        baseline_prediction = batch.baseline_prediction.to(device, non_blocking=True)
        target = batch.target.to(device, non_blocking=True)
        features = batch.features.to(device, non_blocking=True)
        sample_scale = batch.sample_scale.to(device, non_blocking=True).unsqueeze(1)
        loss_weight = batch.loss_weight.to(device, non_blocking=True).unsqueeze(1)

        output = model(
            times=times,
            strain=strain,
            strain_rate=strain_rate,
            baseline_prediction=baseline_prediction,
            features=features,
        )
        prediction = output["prediction"]
        correction = output["correction"]
        residual = (prediction - target) / sample_scale
        ramp_weight = 1.0 + torch.abs(strain_rate) / (torch.amax(torch.abs(strain_rate), dim=1, keepdim=True) + 1e-6)
        weighted_ramp = ramp_weight * loss_weight
        data_term = (residual.pow(2) * weighted_ramp).mean()
        phys_term = ((correction / sample_scale).pow(2) * loss_weight).mean()
        smooth_term = (((correction[:, 1:] - correction[:, :-1]) / sample_scale).pow(2) * loss_weight).mean()
        loss = data_term + correction_penalty * phys_term + smoothness_penalty * smooth_term

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item())
        total_data += float(data_term.item())
        total_phys += float(phys_term.item())
        total_smooth += float(smooth_term.item())
        batches += 1

    if batches == 0:
        return {
            "loss": float("nan"),
            "data_loss": float("nan"),
            "phys_loss": float("nan"),
            "smooth_loss": float("nan"),
        }

    return {
        "loss": total_loss / batches,
        "data_loss": total_data / batches,
        "phys_loss": total_phys / batches,
        "smooth_loss": total_smooth / batches,
    }


def _evaluate_predictions(
    model: HybridPINN,
    loader: DataLoader,
    device: torch.device,
    target_scale: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    model.eval()
    rows = []
    all_targets = []
    all_predictions = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                times=batch.times.to(device, non_blocking=True),
                strain=batch.strain.to(device, non_blocking=True),
                strain_rate=batch.strain_rate.to(device, non_blocking=True),
                baseline_prediction=batch.baseline_prediction.to(device, non_blocking=True),
                features=batch.features.to(device, non_blocking=True),
            )
            prediction = output["prediction"].cpu().numpy()
            target = batch.target.cpu().numpy()
            for idx, curve_id in enumerate(batch.curve_ids):
                residual = (prediction[idx] - target[idx]) * target_scale
                rows.append(
                    {
                        "curve_id": curve_id,
                        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
                        "mae": float(np.mean(np.abs(residual))),
                    }
                )
                all_targets.append(target[idx] * target_scale)
                all_predictions.append(prediction[idx] * target_scale)
    if not rows:
        return pd.DataFrame(columns=["curve_id", "rmse", "mae"]), {"rmse": float("nan"), "mae": float("nan")}
    concatenated_target = np.concatenate(all_targets)
    concatenated_pred = np.concatenate(all_predictions)
    overall = {
        "rmse": float(np.sqrt(np.mean(np.square(concatenated_pred - concatenated_target)))),
        "mae": float(np.mean(np.abs(concatenated_pred - concatenated_target))),
    }
    return pd.DataFrame(rows), overall


def _plot_predictions(
    model: HybridPINN,
    loader: DataLoader,
    device: torch.device,
    path: Path,
    max_curves: int,
    target_scale: float,
) -> None:
    model.eval()
    plotted = 0
    fig, axes = plt.subplots(max_curves, 1, figsize=(8, 3 * max_curves), squeeze=False)
    with torch.no_grad():
        for batch in loader:
            output = model(
                times=batch.times.to(device, non_blocking=True),
                strain=batch.strain.to(device, non_blocking=True),
                strain_rate=batch.strain_rate.to(device, non_blocking=True),
                baseline_prediction=batch.baseline_prediction.to(device, non_blocking=True),
                features=batch.features.to(device, non_blocking=True),
            )
            prediction = output["prediction"].cpu().numpy() * target_scale
            target = batch.target.cpu().numpy() * target_scale
            baseline_prediction = batch.baseline_prediction.cpu().numpy() * target_scale
            time_axis = batch.times.cpu().numpy()
            for idx, curve_id in enumerate(batch.curve_ids):
                ax = axes[plotted][0]
                ax.plot(time_axis[idx], target[idx], label="Observed", linewidth=1.0)
                ax.plot(time_axis[idx], baseline_prediction[idx], label="Physics Prior", linewidth=1.0, alpha=0.9)
                ax.plot(time_axis[idx], prediction[idx], label="Hybrid Predicted", linewidth=1.0)
                ax.set_title(curve_id)
                if plotted == 0:
                    ax.legend()
                plotted += 1
                if plotted >= max_curves:
                    fig.tight_layout()
                    fig.savefig(path, dpi=180)
                    plt.close(fig)
                    return
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def train_hybrid_model(config: dict[str, Any]) -> dict[str, Path]:
    output_root = ensure_dir(config["paths"]["output_dir"])
    processed_dir = output_root / "processed"
    baseline_dir = output_root / "baseline"
    synthetic_dir = output_root / "synthetic"
    models_dir = ensure_dir(output_root / "models")
    reports_dir = ensure_dir(output_root / "reports")

    real_payload, metadata_df, manifest = load_processed_dataset(processed_dir)
    real_payload = _attach_real_baseline_predictions(real_payload, metadata_df, baseline_dir)
    real_payload = _attach_loss_weights(real_payload, metadata_df, config)
    scalers = _compute_scalers(real_payload, metadata_df)
    scaled_real_payload = _scale_payload(real_payload, scalers)

    synthetic_payload = None
    if (synthetic_dir / "dataset.npz").exists():
        synthetic_npz = np.load(synthetic_dir / "dataset.npz", allow_pickle=True)
        synthetic_payload = {key: synthetic_npz[key] for key in synthetic_npz.files}
        if "baseline_prediction" not in synthetic_payload:
            synthetic_payload["baseline_prediction"] = synthetic_payload["target"].copy()
        synthetic_metadata = pd.read_csv(synthetic_dir / "metadata.csv")
        synthetic_payload = _attach_loss_weights(synthetic_payload, synthetic_metadata, config)
        synthetic_payload = _scale_payload(synthetic_payload, scalers)

    feature_dim = scaled_real_payload["features"].shape[1]
    device = _choose_device(config)
    model = HybridPINN(
        feature_dim=feature_dim,
        hidden_size=int(config["training"]["hidden_size"]),
        correction_hidden=int(config["training"]["correction_hidden"]),
        n_branches=int(config["baseline"]["n_branches"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )

    real_train = CurveDataset(scaled_real_payload, metadata_df, split="train")
    real_val = CurveDataset(scaled_real_payload, metadata_df, split="val")
    real_test = CurveDataset(scaled_real_payload, metadata_df, split="test")
    batch_size = int(config["training"]["batch_size"])
    history: list[dict[str, Any]] = []
    best_state = None
    best_val_loss = float("inf")
    best_epoch = None
    patience = int(config["training"]["early_stopping_patience"])
    epochs_since_improvement = 0

    if synthetic_payload is not None:
        synthetic_train = ArrayDataset(synthetic_payload)
        synthetic_loader = DataLoader(
            synthetic_train,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_collate,
            pin_memory=device.type == "cuda",
        )
        for epoch in range(int(config["training"]["pretrain_epochs"])):
            metrics = _run_epoch(model, synthetic_loader, optimizer, device, config)
            history.append({"stage": "pretrain", "epoch": epoch + 1, **metrics})

    train_loader = DataLoader(
        real_train,
        batch_size=max(1, min(batch_size, len(real_train))),
        shuffle=True,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        real_val,
        batch_size=max(1, len(real_val)),
        shuffle=False,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    for epoch in range(int(config["training"]["finetune_epochs"])):
        train_metrics = _run_epoch(model, train_loader, optimizer, device, config)
        row = {"stage": "finetune", "epoch": epoch + 1, **train_metrics}
        interval = max(1, int(config["training"]["validation_interval"]))
        if (epoch + 1) % interval == 0 and len(real_val) > 0:
            val_metrics = _run_epoch(model, val_loader, None, device, config)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            current_val = float(val_metrics["loss"])
            if current_val < best_val_loss:
                best_val_loss = current_val
                best_epoch = epoch + 1
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                epochs_since_improvement = 0
            else:
                epochs_since_improvement += 1
        history.append(row)
        if len(real_val) > 0 and patience > 0 and epochs_since_improvement >= patience:
            break

    history_df = pd.DataFrame(history)
    history_path = models_dir / "training_history.csv"
    history_df.to_csv(history_path, index=False)

    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = models_dir / "hybrid_pinn.pt"
    torch.save(model.state_dict(), model_path)
    write_json(
        models_dir / "scalers.json",
        {
            "target_scale": float(scalers["target_scale"]),
            "feature_mean": scalers["feature_mean"].tolist(),
            "feature_std": scalers["feature_std"].tolist(),
            "feature_columns": manifest["feature_columns"],
        },
    )

    target_scale = float(scalers["target_scale"])
    val_metrics_df, val_overall = _evaluate_predictions(model, val_loader, device, target_scale) if len(real_val) > 0 else (pd.DataFrame(), {})
    test_loader = DataLoader(
        real_test,
        batch_size=max(1, len(real_test)),
        shuffle=False,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    test_metrics_df, test_overall = _evaluate_predictions(model, test_loader, device, target_scale) if len(real_test) > 0 else (pd.DataFrame(), {})
    if not val_metrics_df.empty:
        val_metrics_df.to_csv(models_dir / "val_metrics.csv", index=False)
    if not test_metrics_df.empty:
        test_metrics_df.to_csv(models_dir / "test_metrics.csv", index=False)

    if len(real_test) > 0:
        _plot_predictions(
            model=model,
            loader=test_loader,
            device=device,
            path=reports_dir / "test_predictions.png",
            max_curves=int(config["evaluation"]["plot_max_curves"]),
            target_scale=target_scale,
        )

    summary = {
        "device": str(device),
        "target_scale": target_scale,
        "val_overall": val_overall,
        "test_overall": test_overall,
        "pretrained_with_synthetic": synthetic_payload is not None,
        "best_val_loss": None if best_epoch is None else best_val_loss,
        "best_epoch": best_epoch,
    }
    write_json(models_dir / "training_summary.json", summary)

    return {
        "model": model_path,
        "history": history_path,
        "summary": models_dir / "training_summary.json",
    }
