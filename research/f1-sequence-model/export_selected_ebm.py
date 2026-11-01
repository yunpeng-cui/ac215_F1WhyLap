"""Backward-compatible entry point: the fixed F0+F1 EBM export now lives in export_fixed_baseline."""

from __future__ import annotations

import sys

from export_fixed_baseline import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--preset", "ebm-f0f1"]
    main()
