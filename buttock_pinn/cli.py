from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

from buttock_pinn.baseline import fit_baseline_models
from buttock_pinn.config import apply_quick_overrides, load_config
from buttock_pinn.data import ingest_dataset
from buttock_pinn.evaluation import build_report
from buttock_pinn.synthetic import generate_synthetic_dataset
from buttock_pinn.training import train_hybrid_model
from buttock_pinn.utils import set_seed


def _load_config(path: str, quick: bool) -> dict[str, Any]:
    config = load_config(path)
    if quick:
        config = apply_quick_overrides(config)
    return config


def _run_step(name: str, fn: Callable[[dict[str, Any]], Any], config: dict[str, Any]) -> None:
    print(f"[pipeline] {name} ...")
    result = fn(config)
    print(f"[pipeline] {name} complete: {result}")


def command_ingest(config: dict[str, Any]) -> Any:
    return ingest_dataset(config)


def command_fit_baseline(config: dict[str, Any]) -> Any:
    return fit_baseline_models(config)


def command_generate_synthetic(config: dict[str, Any]) -> Any:
    return generate_synthetic_dataset(config)


def command_train(config: dict[str, Any]) -> Any:
    return train_hybrid_model(config)


def command_evaluate(config: dict[str, Any]) -> Any:
    return build_report(config)


def command_run(config: dict[str, Any]) -> None:
    _run_step("ingest", command_ingest, config)
    _run_step("fit-baseline", command_fit_baseline, config)
    _run_step("generate-synthetic", command_generate_synthetic, config)
    _run_step("train", command_train, config)
    _run_step("evaluate", command_evaluate, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid viscoelastic modeling pipeline for buttock adipose tissue.")
    parser.add_argument("command", choices=["ingest", "fit-baseline", "generate-synthetic", "train", "evaluate", "run"])
    parser.add_argument("--config", default=str(Path("configs") / "default.yaml"))
    parser.add_argument("--quick", action="store_true", help="Use shorter smoke-test settings.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = _load_config(args.config, quick=args.quick)
    set_seed(int(config["seed"]))

    command_map = {
        "ingest": command_ingest,
        "fit-baseline": command_fit_baseline,
        "generate-synthetic": command_generate_synthetic,
        "train": command_train,
        "evaluate": command_evaluate,
        "run": command_run,
    }
    command_map[args.command](config)


if __name__ == "__main__":
    main()
