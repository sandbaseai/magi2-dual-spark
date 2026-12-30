#!/usr/bin/env python3
"""CLI entrypoint for Dual-Spark 482B MAGI-2 NVFP4 Sub-10-Minute Engine."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from magi2_dual_spark.engine import main

if __name__ == "__main__":
    main()
