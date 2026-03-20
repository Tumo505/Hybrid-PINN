from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def apply_quick_overrides(config: dict[str, Any]) -> dict[str, Any]:
    quick_cfg = deepcopy(config)
    quick_cfg["synthetic"]["num_curves"] = min(48, quick_cfg["synthetic"]["num_curves"])
    quick_cfg["training"]["pretrain_epochs"] = min(6, quick_cfg["training"]["pretrain_epochs"])
    quick_cfg["training"]["finetune_epochs"] = min(12, quick_cfg["training"]["finetune_epochs"])
    quick_cfg["training"]["early_stopping_patience"] = min(6, quick_cfg["training"]["early_stopping_patience"])
    quick_cfg["baseline"]["max_nfev"] = min(120, quick_cfg["baseline"]["max_nfev"])
    quick_cfg["baseline"]["plot_examples"] = min(3, quick_cfg["baseline"]["plot_examples"])
    quick_cfg["evaluation"]["plot_max_curves"] = min(3, quick_cfg["evaluation"]["plot_max_curves"])
    return quick_cfg
