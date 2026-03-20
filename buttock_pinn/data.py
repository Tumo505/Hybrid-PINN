from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from buttock_pinn.utils import ensure_dir, finite_difference, sanitize_column_name, write_json

EXPERIMENT_PATTERN = re.compile(
    r"(?P<thickness>[\d.]+)mm_Stress_(?P<nominal_level>\d+)_(?P<rate_code>\d+)_SP(?P<specimen>\d+)_(?P<replicate>\d+)"
)


@dataclass
class DatasetBundle:
    dataset_path: Path
    metadata_path: Path
    manifest_path: Path
    curves_path: Path


def discover_workbooks(raw_dir: str | Path) -> tuple[list[Path], Path | None]:
    root = Path(raw_dir)
    experiment_files = sorted(
        path
        for path in root.glob("*.xlsx")
        if path.is_file() and path.name.lower() != "fe_simulation.xlsx"
    )
    fe_file = root / "FE_Simulation.xlsx"
    return experiment_files, fe_file if fe_file.exists() else None


def parse_experiment_filename(path: Path) -> dict[str, Any]:
    match = EXPERIMENT_PATTERN.fullmatch(path.stem)
    if not match:
        raise ValueError(f"Unexpected workbook name: {path.name}")
    meta = match.groupdict()
    return {
        "curve_id": path.stem,
        "source_file": path.name,
        "thickness_mm": float(meta["thickness"]),
        "nominal_level": float(meta["nominal_level"]),
        "rate_code": float(meta["rate_code"]),
        "specimen": int(meta["specimen"]),
        "replicate": int(meta["replicate"]),
    }


def read_experimental_workbook(path: str | Path) -> pd.DataFrame:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    rows = []
    for row_index, row in enumerate(sheet.iter_rows(values_only=True), start=1):
        if row_index == 1:
            continue
        values = row[:3]
        if values[0] is None and values[1] is None and values[2] is None:
            continue
        time_value, force_value, disp_value = values
        if time_value is None or force_value is None or disp_value is None:
            continue
        rows.append(
            {
                "time_raw": float(time_value),
                "force": float(force_value),
                "displacement": float(disp_value),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No experimental rows found in {path}")
    return df


def read_fe_workbook(path: str | Path) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None)
    frames: list[pd.DataFrame] = []
    for sheet_name, frame in sheets.items():
        if frame.dropna(how="all").empty:
            continue
        clean = frame.copy()
        clean.columns = [sanitize_column_name(str(col)) for col in clean.columns]
        clean["sheet_name"] = sheet_name
        frames.append(clean)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _time_to_fraction(times: np.ndarray, values: np.ndarray, fraction: float) -> float:
    target = fraction * float(np.nanmax(values))
    reached = np.where(values >= target)[0]
    if reached.size == 0:
        return float(times[-1])
    return float(times[reached[0]])


def prepare_curve(
    curve_df: pd.DataFrame,
    metadata: dict[str, Any],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = curve_df.copy()
    thickness_mm = float(config["data"].get("thickness_mm") or metadata["thickness_mm"])
    area_mm2 = config["data"].get("area_mm2")
    time_scale = float(config["data"].get("time_scale", 1.0))

    df["time"] = df["time_raw"] * time_scale
    df["strain"] = df["displacement"] / thickness_mm
    df["strain_rate"] = finite_difference(df["strain"].to_numpy(), df["time"].to_numpy())
    df["normalized_time"] = df["time"] / max(float(df["time"].max()), 1e-6)
    if area_mm2:
        df["stress"] = df["force"] / float(area_mm2)

    peak_force_idx = int(df["force"].idxmin())
    peak_force = float(df.loc[peak_force_idx, "force"])
    end_force = float(df["force"].iloc[-1])
    peak_strain = float(df["strain"].max())
    total_time = float(df["time"].iloc[-1])
    time_to_95_strain = _time_to_fraction(df["time"].to_numpy(), df["strain"].to_numpy(), 0.95)
    relax_ratio = abs(end_force / peak_force) if peak_force != 0 else np.nan

    summary = {
        **metadata,
        "thickness_mm": thickness_mm,
        "area_mm2": area_mm2,
        "peak_force": peak_force,
        "end_force": end_force,
        "peak_strain": peak_strain,
        "total_time": total_time,
        "time_to_95_strain": time_to_95_strain,
        "relax_ratio": relax_ratio,
        "n_points_raw": int(len(df)),
    }
    return df, summary


def resample_curve(df: pd.DataFrame, resample_points: int, target_field: str) -> dict[str, np.ndarray]:
    grid = np.linspace(float(df["time"].iloc[0]), float(df["time"].iloc[-1]), resample_points)
    features = {}
    for column in ["time", "normalized_time", "force", "displacement", "strain", "strain_rate"]:
        features[column] = np.interp(grid, df["time"].to_numpy(), df[column].to_numpy()).astype(np.float32)
    if target_field == "stress" and "stress" in df.columns:
        target = np.interp(grid, df["time"].to_numpy(), df["stress"].to_numpy()).astype(np.float32)
    else:
        target = features["force"].copy()
        target_field = "force"
    features["times"] = features["time"]
    features["target"] = target
    features["target_name"] = np.array(target_field)
    return features


def assign_splits(metadata_df: pd.DataFrame) -> pd.DataFrame:
    metadata = metadata_df.sort_values(["nominal_level", "replicate"]).copy()
    metadata["split"] = "train"
    for _, group in metadata.groupby("nominal_level", sort=True):
        indices = list(group.index)
        if len(indices) >= 3:
            metadata.loc[indices[-1], "split"] = "test"
            metadata.loc[indices[-2], "split"] = "val"
        elif len(indices) == 2:
            metadata.loc[indices[-1], "split"] = "test"
    return metadata


def _build_feature_matrix(metadata_df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    return metadata_df[feature_columns].astype(float).to_numpy(dtype=np.float32)


def _save_qc_plots(curves_long: pd.DataFrame, metadata_df: pd.DataFrame, reports_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for _, curve in curves_long.groupby("curve_id"):
        axes[0].plot(curve["time"], curve["force"], alpha=0.75, linewidth=1.0)
        axes[1].plot(curve["time"], curve["strain"], alpha=0.75, linewidth=1.0)
    axes[0].set_title("Force vs Time")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Force")
    axes[1].set_title("Strain vs Time")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Engineering Strain")
    fig.tight_layout()
    fig.savefig(reports_dir / "qc_curves.png", dpi=180)
    plt.close(fig)

    summary_fig, summary_ax = plt.subplots(figsize=(7, 4.5))
    summary_ax.scatter(metadata_df["peak_strain"], metadata_df["peak_force"], c=metadata_df["nominal_level"])
    summary_ax.set_xlabel("Peak Strain")
    summary_ax.set_ylabel("Peak Force")
    summary_ax.set_title("Per-Curve Summary")
    summary_fig.tight_layout()
    summary_fig.savefig(reports_dir / "qc_summary.png", dpi=180)
    plt.close(summary_fig)


def ingest_dataset(config: dict[str, Any]) -> DatasetBundle:
    raw_dir = Path(config["paths"]["raw_dir"])
    output_root = ensure_dir(config["paths"]["output_dir"])
    processed_dir = ensure_dir(output_root / "processed")
    reports_dir = ensure_dir(output_root / "reports")
    experiment_files, fe_file = discover_workbooks(raw_dir)

    if not experiment_files:
        raise FileNotFoundError(f"No experimental workbooks found in {raw_dir}")

    long_frames: list[pd.DataFrame] = []
    metadata_rows: list[dict[str, Any]] = []
    resampled_payload: dict[str, list[np.ndarray]] = {
        "times": [],
        "normalized_time": [],
        "force": [],
        "displacement": [],
        "strain": [],
        "strain_rate": [],
        "target": [],
    }
    curve_ids: list[str] = []
    resample_points = int(config["data"]["resample_points"])
    target_field = str(config["data"]["target_field"])

    for workbook_path in experiment_files:
        metadata = parse_experiment_filename(workbook_path)
        raw_curve = read_experimental_workbook(workbook_path)
        curve_df, summary = prepare_curve(raw_curve, metadata, config)
        curve_df["curve_id"] = metadata["curve_id"]
        long_frames.append(curve_df)
        metadata_rows.append(summary)

        resampled = resample_curve(curve_df, resample_points=resample_points, target_field=target_field)
        curve_ids.append(metadata["curve_id"])
        for key in resampled_payload:
            resampled_payload[key].append(resampled[key])

    metadata_df = assign_splits(pd.DataFrame(metadata_rows))
    curves_long = pd.concat(long_frames, ignore_index=True)
    curves_path = processed_dir / "curves_long.csv"
    metadata_path = processed_dir / "metadata.csv"
    dataset_path = processed_dir / "dataset.npz"
    manifest_path = processed_dir / "manifest.json"

    curves_long.to_csv(curves_path, index=False)
    metadata_df.to_csv(metadata_path, index=False)

    feature_columns = list(config["data"]["feature_columns"])
    np.savez_compressed(
        dataset_path,
        curve_ids=np.asarray(curve_ids),
        features=_build_feature_matrix(metadata_df, feature_columns),
        times=np.stack(resampled_payload["times"]),
        normalized_time=np.stack(resampled_payload["normalized_time"]),
        force=np.stack(resampled_payload["force"]),
        displacement=np.stack(resampled_payload["displacement"]),
        strain=np.stack(resampled_payload["strain"]),
        strain_rate=np.stack(resampled_payload["strain_rate"]),
        target=np.stack(resampled_payload["target"]),
    )

    manifest = {
        "target_field": target_field,
        "feature_columns": feature_columns,
        "resample_points": resample_points,
        "time_scale": config["data"]["time_scale"],
        "thickness_mm": config["data"]["thickness_mm"],
        "area_mm2": config["data"]["area_mm2"],
    }
    write_json(manifest_path, manifest)

    if fe_file is not None:
        fe_df = read_fe_workbook(fe_file)
        if not fe_df.empty:
            fe_df.to_csv(processed_dir / "fe_simulation.csv", index=False)

    _save_qc_plots(curves_long, metadata_df, reports_dir)
    return DatasetBundle(
        dataset_path=dataset_path,
        metadata_path=metadata_path,
        manifest_path=manifest_path,
        curves_path=curves_path,
    )


def load_processed_dataset(processed_dir: str | Path) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    processed_root = Path(processed_dir)
    dataset = np.load(processed_root / "dataset.npz", allow_pickle=True)
    metadata = pd.read_csv(processed_root / "metadata.csv")
    manifest = pd.read_json(processed_root / "manifest.json", typ="series").to_dict()
    payload = {key: dataset[key] for key in dataset.files}
    return payload, metadata, manifest
