"""Paths, protocol constants and the audited feature allowlist shared by every model.

Nothing in this package may read a season >= FIRST_SEALED_SEASON. The only file that touches the
full processed table is `data.build_dev_snapshot`, which reads it once with a Season <= 2024
predicate and writes a physically separate development copy; every experiment reads that copy.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent  # research/inrace-advanced
REPO = PROJECT.parents[1]
DATA_ROOT = Path(os.getenv("WLA_DATA_ROOT", REPO.parent / "whylap-data")).resolve()
PROCESSED = DATA_ROOT / "processed" / "v0.4" / "inrace.parquet"
RAW_V02 = DATA_ROOT / "raw" / "v0.2"
DEV_DIR = DATA_ROOT / "research" / "inrace-advanced" / "dev-v0.4"
DEV_TABLE = DEV_DIR / "inrace_le2024.parquet"
DEV_MANIFEST = DEV_DIR / "manifest.json"
RESULTS = PROJECT / "results"

FIRST_SEALED_SEASON = 2025
MAX_DEV_SEASON = FIRST_SEALED_SEASON - 1  # 2024 = validation (already viewed in earlier work)
SEEDS = (17, 42, 2026)

KEYS = ["Season", "Round", "DriverId", "LapNumber"]
RACE = ["Season", "Round"]

# ---- inputs (audited allowlist; every column is known at the end of lap t in lap-aligned semantics)
NUMERIC = [
    "Position", "GapToLeader", "GapToAhead", "GapToBehind",
    "PaceRel3", "LapTimeRel_ff", "CleanNow", "LapTimeSec_ff",
    "TyreLife", "Stops", "OwesStop", "PitThisLap", "OutLap",
    "LapsRemaining", "RaceProgress",
    "is_sc", "is_vsc", "is_red", "is_yellow",
    "TrackTemp", "Rainfall",
    "GridPosition", "PitLaneStart", "QualiGapPct", "TeamForm3",
    "FieldSize",
]  # fmt: skip
COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]  # anything else -> UNKNOWN column
CATEGORICAL = ["DriverId", "TeamId", "EventName"]  # embeddings; mapping fitted on training only

# ---- never inputs
FORBIDDEN = {
    "won", "podium", "top10", "FinishPosition", "Status", "ClassifiedPosition",
    "PitLaneTime",  # known only from the out-lap onwards
}  # fmt: skip

# ---- Track B continuous targets (delta = y[t+h] - y_now; each predicted separately, never summed)
DYN_TARGETS = {
    "LapTimeRel": {"units": "ratio to the field median clean lap time of that lap (1.0 = median)",
                   "note": "defined only for clean laps -> conditional on the target lap being clean"},
    "LapTimeSec": {"units": "seconds (raw FastF1 LapTime)",
                   "note": "all laps with a raw time; pit/SC laps included and reported by regime"},
    "PaceRel3": {"units": "ratio, rolling mean of last 3 clean LapTimeRel (carried forward)",
                 "note": "rolling causal mean; can stay constant across non-clean laps"},
    "GapToLeader": {"units": "seconds behind the leader at the line (capped at 180 in processing)",
                    "note": "target rows at the 180 s cap are excluded"},
    "GapPairFixed": {"units": "seconds to the car that is directly ahead at lap t, measured at t+h",
                     "note": "fixed pair; the car ahead at t+h may differ"},
    "GapToAhead": {"units": "seconds to whichever car is ahead at t+h",
                   "note": "diagnostic only: the car ahead can change between t and t+h"},
}  # fmt: skip
GAP_CAP = 180.0
