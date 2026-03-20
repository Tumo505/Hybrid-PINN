"""Hybrid viscoelastic modeling pipeline for buttock adipose tissue."""

from __future__ import annotations

import os

# Some Windows scientific Python stacks ship duplicate OpenMP runtimes.
# Setting this early keeps the CLI usable in mixed conda/pip environments.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
