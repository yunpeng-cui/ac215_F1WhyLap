"""Single data contract for every model in both tracks.

* `build_dev_snapshot` is the only reader of the full processed table. It uses a Season <= 2024
  predicate and writes a physically separate development copy (plus raw-seconds lap times taken
  from per-race raw files whose season is parsed from the file name before opening).
* `load_dev` reads that copy and refuses any request that reaches a sealed season.
* Targets are exact `(Season, Round, DriverId, LapNumber + h)` joins. A missing lap is a missing
  target, never the next available row and never zero.
* History windows never cross a driver or a race and carry an explicit padding mask.
* `Preprocessor` is fitted on training rows only and is saved with every model artifact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# ---------------------------------------------------------------- guards


class SealedSeasonError(ValueError):
    pass


def assert_no_sealed(frame: pd.DataFrame) -> None:
    if len(frame) and int(frame["Season"].max()) >= C.FIRST_SEALED_SEASON:
        raise SealedSeasonError(f"frame contains sealed season {int(frame['Season'].max())}")


def _season_from_name(path: Path) -> int:
    return int(path.stem.split("_")[0])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- dev snapshot (run once)


def _raw_seconds(season: int, rnd: int, allow_season: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Raw lap seconds and official classification for one race; refuses sealed file names
    (except the single season unlocked by a confirmatory freeze record)."""
    name = f"{season}_{rnd:02d}.parquet"
    laps_p, res_p = C.RAW_V02 / "laps" / name, C.RAW_V02 / "results" / name
    for p in (laps_p, res_p):
        s = _season_from_name(p)
        if s >= C.FIRST_SEALED_SEASON and s != allow_season:
            raise SealedSeasonError(str(p))
    laps = pd.read_parquet(laps_p, columns=["DriverNumber", "LapNumber", "LapTime", "IsAccurate",
                                            "Deleted", "FastF1Generated", "Time"])  # fmt: skip
    laps = laps[~laps["FastF1Generated"].fillna(False).astype(bool)]
    laps = laps.dropna(subset=["LapNumber", "Time"])
    laps["DriverNumber"] = laps["DriverNumber"].astype("string").str.strip()
    laps = laps.drop_duplicates(["DriverNumber", "LapNumber"], keep="last")  # same rule as process_inrace
    res = pd.read_parquet(res_p, columns=["DriverNumber", "DriverId", "Position", "ClassifiedPosition",
                                          "Points", "Status"])  # fmt: skip
    res["DriverNumber"] = res["DriverNumber"].astype("string").str.strip()
    res = res.drop_duplicates("DriverNumber")
    out = laps.merge(res[["DriverNumber", "DriverId"]], on="DriverNumber", how="inner")
    out = out.assign(Season=season, Round=rnd, LapNumber=out["LapNumber"].astype(int))
    out = out.rename(columns={"LapTime": "LapTimeSec", "IsAccurate": "RawIsAccurate", "Deleted": "RawDeleted"})
    res = res.assign(Season=season, Round=rnd)
    files = [{"file": str(p.relative_to(C.DATA_ROOT)), "sha256": sha256(p)} for p in (laps_p, res_p)]
    return out[["Season", "Round", "DriverId", "LapNumber", "LapTimeSec", "RawIsAccurate", "RawDeleted"]], res, files


def build_dev_snapshot(force: bool = False) -> dict:
    if C.DEV_TABLE.exists() and not force:
        return json.loads(C.DEV_MANIFEST.read_text())
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(C.PROCESSED).metadata
    frame = pd.read_parquet(C.PROCESSED, filters=[("Season", "<=", C.MAX_DEV_SEASON)])
    assert_no_sealed(frame)
    if frame.duplicated(C.KEYS).any():
        raise ValueError("duplicate driver-lap keys in processed table")
    raw_parts, res_parts, files = [], [], []
    for (s, r) in frame[C.RACE].drop_duplicates().itertuples(index=False):
        laps, res, f = _raw_seconds(int(s), int(r))
        raw_parts.append(laps), res_parts.append(res), files.extend(f)
    raw = pd.concat(raw_parts, ignore_index=True)
    res = pd.concat(res_parts, ignore_index=True)
    before = len(frame)
    frame = frame.merge(raw, on=C.KEYS, how="left", validate="one_to_one")
    assert len(frame) == before
    # official top-10 label audit: FinishPosition is FastF1 results.Position (classified order incl. R/D)
    res["Position"] = pd.to_numeric(res["Position"], errors="coerce")
    res["classified"] = pd.to_numeric(res["ClassifiedPosition"], errors="coerce").notna()
    top10 = res[res["Position"] <= 10]
    label_audit = {
        "races": int(res[C.RACE].drop_duplicates().shape[0]),
        "top10_rows": int(len(top10)),
        "top10_not_classified": int((~top10["classified"]).sum()),
        "top10_zero_points": int((pd.to_numeric(top10["Points"], errors="coerce") <= 0).sum()),
        "top10_not_classified_examples": top10.loc[~top10["classified"], ["Season", "Round", "DriverId",
                                                   "Position", "ClassifiedPosition", "Status"]]
        .astype(str).to_dict("records")[:20],
    }  # fmt: skip
    cls = res[["Season", "Round", "DriverId", "ClassifiedPosition"]].astype({"ClassifiedPosition": "string"})
    frame = frame.merge(cls, on=["Season", "Round", "DriverId"], how="left", validate="many_to_one")
    frame["top10"] = (frame["FinishPosition"] <= 10).astype(int)
    C.DEV_DIR.mkdir(parents=True, exist_ok=True)
    frame.sort_values(C.KEYS).to_parquet(C.DEV_TABLE, index=False)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(C.PROCESSED.relative_to(C.DATA_ROOT)),
        "source_sha256": sha256(C.PROCESSED),
        "source_row_groups": meta.num_row_groups,
        "source_rows": meta.num_rows,
        "read_predicate": f"Season <= {C.MAX_DEV_SEASON}",
        "isolation_note": (
            "processed v0.4 is ONE parquet row group spanning 2018-2026, so the predicate cannot skip "
            "sealed rows at the I/O level: Arrow decodes the row group and drops Season >= 2025 rows "
            "before a pandas frame exists. No sealed row reaches Python objects, this file, or any model. "
            "Every experiment reads only this dev copy."
        ),
        "rows": len(frame),
        "seasons": sorted(int(s) for s in frame["Season"].unique()),
        "races": int(frame[C.RACE].drop_duplicates().shape[0]),
        "raw_laps_matched_share": round(float(frame["LapTimeSec"].notna().mean()), 4),
        "raw_files": files,
        "label_audit": label_audit,
        "dev_table": str(C.DEV_TABLE.relative_to(C.DATA_ROOT)),
    }
    manifest["dev_table_sha256"] = sha256(C.DEV_TABLE)
    C.DEV_MANIFEST.write_text(json.dumps(manifest, indent=2))
    return manifest


# ---------------------------------------------------------------- confirmatory test season (explicit unlock)

CONFIRM_SEASONS = {2025}  # 2026 stays sealed


def _check_freeze(season: int, freeze_path: Path) -> dict:
    if season not in CONFIRM_SEASONS:
        raise SealedSeasonError(f"season {season} is not unlockable")
    freeze_path = Path(freeze_path)
    if not freeze_path.exists():
        raise SealedSeasonError("a freeze record must exist before a test season is read")
    freeze = json.loads(freeze_path.read_text())
    if season not in freeze.get("opened_seasons", []):
        raise SealedSeasonError(f"freeze record does not open {season}")
    return freeze


def build_test_snapshot(season: int, freeze_path: Path) -> dict:
    """One-time copy of a single unlocked test season (+ raw seconds), logged with the freeze record hash."""
    _check_freeze(season, freeze_path)
    out_dir = C.DATA_ROOT / "research" / "inrace-advanced" / f"test-{season}-v0.4"
    table = out_dir / f"inrace_{season}.parquet"
    if table.exists():
        return json.loads((out_dir / "manifest.json").read_text())
    opened_at = datetime.now(timezone.utc).isoformat()
    frame = pd.read_parquet(C.PROCESSED, filters=[("Season", "==", season)])
    if set(frame["Season"].unique()) != {season}:
        raise SealedSeasonError("unexpected seasons in test read")
    if frame.duplicated(C.KEYS).any():
        raise ValueError("duplicate driver-lap keys in test season")
    raw_parts, files = [], []
    for (s, r) in frame[C.RACE].drop_duplicates().itertuples(index=False):
        laps, _, f = _raw_seconds(int(s), int(r), allow_season=season)
        raw_parts.append(laps), files.extend(f)
    frame = frame.merge(pd.concat(raw_parts, ignore_index=True), on=C.KEYS, how="left", validate="one_to_one")
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.sort_values(C.KEYS).to_parquet(table, index=False)
    manifest = {"season": season, "opened_at": opened_at, "freeze_record": str(freeze_path),
                "freeze_sha256": sha256(Path(freeze_path)), "source_sha256": sha256(C.PROCESSED),
                "read_predicate": f"Season == {season}", "rows": len(frame),
                "races": int(frame[C.RACE].drop_duplicates().shape[0]),
                "raw_laps_matched_share": round(float(frame["LapTimeSec"].notna().mean()), 4),
                "raw_files": files, "table_sha256": sha256(table)}  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_dev_and_test(season: int, freeze_path: Path) -> pd.DataFrame:
    """Dev copy (<= 2024) + the unlocked test season, prepared together (derived columns are per race)."""
    _check_freeze(season, freeze_path)
    dev = pd.read_parquet(C.DEV_TABLE, filters=[("Season", "<=", C.MAX_DEV_SEASON)])
    test = pd.read_parquet(C.DATA_ROOT / "research" / "inrace-advanced" / f"test-{season}-v0.4" / f"inrace_{season}.parquet")
    if set(test["Season"].unique()) != {season}:
        raise SealedSeasonError("test copy holds other seasons")
    cols = [c for c in dev.columns if c in test.columns]
    return prepare(pd.concat([dev[cols], test[cols]], ignore_index=True))


# ---------------------------------------------------------------- loading + derived columns


def load_dev(max_season: int = C.MAX_DEV_SEASON, path: Path | None = None) -> pd.DataFrame:
    if max_season >= C.FIRST_SEALED_SEASON:
        raise SealedSeasonError(f"seasons >= {C.FIRST_SEALED_SEASON} are sealed")
    frame = pd.read_parquet(path or C.DEV_TABLE, filters=[("Season", "<=", max_season)])
    assert_no_sealed(frame)
    return prepare(frame)


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Causal derived columns. Each uses only rows with LapNumber <= the current one."""
    if frame.duplicated(C.KEYS).any():
        raise ValueError("duplicate (Season, Round, DriverId, LapNumber) keys")
    f = frame.sort_values(C.KEYS).reset_index(drop=True).copy()
    for col in ["DriverId", "TeamId", "EventName", "Compound"]:
        f[col] = f[col].astype(object).where(f[col].notna(), "UNKNOWN").astype(str)
    g = f.groupby(["Season", "Round", "DriverId"], sort=False)
    f["CleanNow"] = f["LapTimeRel"].notna().astype(float)
    f["LapTimeRel_ff"] = g["LapTimeRel"].ffill()
    if "LapTimeSec" not in f:
        f["LapTimeSec"] = np.nan
    f["LapTimeSec_ff"] = g["LapTimeSec"].ffill()
    f["FieldSize"] = f.groupby(["Season", "Round", "LapNumber"])["DriverId"].transform("size").astype(float)
    f["race_id"] = (f["Season"] * 100 + f["Round"]).astype(int)
    f["snap_id"] = (f["race_id"].astype(np.int64) * 1000 + f["LapNumber"]).astype(np.int64)
    f["group_id"] = g.ngroup()
    return f


def race_list(frame: pd.DataFrame) -> list[int]:
    return sorted(int(x) for x in frame["race_id"].unique())


# ---------------------------------------------------------------- folds


@dataclass
class Fold:
    name: str
    test_races: list[int]
    train_races: list[int]
    inner_train: list[int]
    inner_val: list[int]

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def make_folds(frame: pd.DataFrame, scheme: str, inner_val_races: int = 8) -> list[Fold]:
    """Expanding-window blocks: each block is trained only on races strictly earlier than its first race."""
    races = race_list(frame)
    if scheme == "dev2023":
        # two development blocks: 2023 R1-R11 and R12-R22 (selection averages both and 3 seeds)
        blocks = [[r for r in races if 202301 <= r <= 202311], [r for r in races if 202312 <= r <= 202399]]
    elif scheme == "val2024":
        blocks = [[r for r in races if 202400 + a <= r <= 202400 + b] for a, b in [(1, 6), (7, 12), (13, 18), (19, 24)]]
    elif scheme == "val2024r":  # per-race expanding window: every 2024 race trained on all earlier races
        blocks = [[r] for r in races if 202401 <= r <= 202499]
    elif scheme == "smoke":
        blocks = [[r for r in races if 202320 <= r <= 202399]]
    else:
        raise ValueError(scheme)
    folds = []
    for block in blocks:
        if not block:
            continue
        train = [r for r in races if r < min(block)]
        folds.append(Fold(f"{scheme}-{block[0]}-{block[-1]}", block, train, train[:-inner_val_races], train[-inner_val_races:]))
    return folds


# ---------------------------------------------------------------- windows


def window_index(frame: pd.DataFrame, lookback: int) -> np.ndarray:
    """[N, L] row indices, oldest first, last column = the row itself, -1 = padding.

    A history slot is filled only by the same driver-race with exactly LapNumber - k.
    """
    n = len(frame)
    group = frame["group_id"].to_numpy()
    lap = frame["LapNumber"].to_numpy()
    idx = np.full((n, lookback), -1, dtype=np.int64)
    base = np.arange(n)
    for k in range(lookback):
        j = base - k
        ok = j >= 0
        jj = np.where(ok, j, 0)
        ok &= (group[jj] == group) & (lap[jj] == lap - k)
        idx[:, lookback - 1 - k] = np.where(ok, j, -1)
    return idx


# ---------------------------------------------------------------- targets


def _future(frame: pd.DataFrame, h: int, cols: list[str]) -> pd.DataFrame:
    fut = frame[C.KEYS + cols].copy()
    fut["LapNumber"] = fut["LapNumber"] - h
    merged = frame[C.KEYS].merge(fut, on=C.KEYS, how="left", validate="one_to_one")
    return merged[cols]


def now_series(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """The value each target is forecast FROM at lap t (persistence). Uses only laps <= t."""
    return {
        "LapTimeRel": frame["LapTimeRel_ff"], "LapTimeSec": frame["LapTimeSec_ff"], "PaceRel3": frame["PaceRel3"],
        "GapToLeader": frame["GapToLeader"], "GapPairFixed": frame["GapToAhead"], "GapToAhead": frame["GapToAhead"],
    }  # fmt: skip


def now_matrix(frame: pd.DataFrame) -> np.ndarray:
    cols = []
    for name, s in now_series(frame).items():
        v = s.to_numpy(dtype=float)
        cols.append(np.where(v >= C.GAP_CAP, np.nan, v) if name.startswith("Gap") else v)
    return np.stack(cols, 1)


def own_lag_deltas(frame: pd.DataFrame, now: np.ndarray, lags: int = 5) -> np.ndarray:
    """now[t] - now[t-k] for k = 1..lags from the same driver-race exact laps (NaN if missing)."""
    idx = window_index(frame, lags + 1)
    return np.stack([now - np.where(idx[:, -1 - k, None] >= 0, now[np.maximum(idx[:, -1 - k], 0)], np.nan)
                     for k in range(1, lags + 1)], -1)  # fmt: skip


def dynamics_targets(frame: pd.DataFrame, h: int) -> pd.DataFrame:
    """Per-row targets at horizon h, aligned with `frame` (same index order). NaN = no target."""
    out = pd.DataFrame(index=frame.index)
    fut = _future(frame, h, ["LapTimeRel", "LapTimeSec", "PaceRel3", "GapToLeader", "GapToAhead", "Position",
                             "PitThisLap", "OutLap", "RawIsAccurate"])  # fmt: skip
    now = now_series(frame)
    # fixed pair: the car directly ahead at t, its GapToLeader at t+h
    ahead = frame[["Season", "Round", "LapNumber", "Position", "DriverId"]].copy()
    ahead["Position"] = ahead["Position"] + 1  # this car is "ahead of" whoever has Position+1
    ahead = ahead.rename(columns={"DriverId": "AheadId"})
    pair = frame[["Season", "Round", "LapNumber", "Position"]].merge(
        ahead, on=["Season", "Round", "LapNumber", "Position"], how="left", validate="many_to_one")
    ahead_fut = frame[C.KEYS + ["GapToLeader"]].rename(columns={"DriverId": "AheadId", "GapToLeader": "AheadGapFut"})
    ahead_fut = ahead_fut.assign(LapNumber=ahead_fut["LapNumber"] - h)
    pair = pair.assign(Season=frame["Season"].values, Round=frame["Round"].values, LapNumber=frame["LapNumber"].values)
    pair = pair.merge(ahead_fut, on=["Season", "Round", "AheadId", "LapNumber"], how="left", validate="many_to_one")
    pair_fut = fut["GapToLeader"].to_numpy() - pair["AheadGapFut"].to_numpy()
    capped = (fut["GapToLeader"] >= C.GAP_CAP).to_numpy() | (pair["AheadGapFut"] >= C.GAP_CAP).to_numpy()
    future_vals = {
        "LapTimeRel": fut["LapTimeRel"], "LapTimeSec": fut["LapTimeSec"], "PaceRel3": fut["PaceRel3"],
        "GapToLeader": fut["GapToLeader"].where(fut["GapToLeader"] < C.GAP_CAP),
        "GapPairFixed": pd.Series(np.where(capped, np.nan, pair_fut), index=frame.index),
        "GapToAhead": fut["GapToAhead"].where(fut["GapToAhead"] < C.GAP_CAP),
    }  # fmt: skip
    now_m = now_matrix(frame)
    for j, name in enumerate(C.DYN_TARGETS):
        y_now = now_m[:, j]
        out[f"now_{name}"] = y_now
        out[f"y_{name}"] = future_vals[name].to_numpy(dtype=float)
        out[f"d_{name}"] = out[f"y_{name}"] - out[f"now_{name}"]
    # event / diagnostic targets
    has_next = fut["Position"].notna().to_numpy()
    pos_delta = frame["Position"].to_numpy() - fut["Position"].to_numpy()  # >0 = gained places
    out["pos_delta"] = np.where(has_next, pos_delta, np.nan)
    out["pos_class"] = np.where(has_next, np.sign(pos_delta) + 1, np.nan)  # 0 lose, 1 same, 2 gain
    if h == 1:
        eligible = has_next & (frame["PitThisLap"].to_numpy() == 0)
        out["pit_entry"] = np.where(eligible, fut["PitThisLap"].to_numpy(), np.nan)
    out["has_next"] = has_next
    # regime of the target window (reporting only; never an input, never a filter of the headline metric)
    neutral = np.zeros(len(frame), bool)
    pit = np.zeros(len(frame), bool)
    for k in range(1, h + 1):
        fk = _future(frame, k, ["is_sc", "is_vsc", "is_red", "PitThisLap", "OutLap"])
        neutral |= (fk[["is_sc", "is_vsc", "is_red"]].fillna(0).to_numpy().sum(1) > 0)
        pit |= (fk[["PitThisLap", "OutLap"]].fillna(0).to_numpy().sum(1) > 0)
    out["regime"] = np.where(neutral, "neutral", np.where(pit, "pit", "green"))
    out["phase"] = pd.cut(frame["RaceProgress"], [-1, 1 / 3, 2 / 3, 10], labels=["early", "middle", "late"]).astype(str)
    return out


# ---------------------------------------------------------------- preprocessing (fit on training rows only)


@dataclass
class Preprocessor:
    numeric: list[str] = field(default_factory=lambda: list(C.NUMERIC))
    medians: dict = field(default_factory=dict)
    means: dict = field(default_factory=dict)
    stds: dict = field(default_factory=dict)
    indicators: list[str] = field(default_factory=list)
    cat_maps: dict = field(default_factory=dict)
    fitted_on_races: list[int] = field(default_factory=list)

    def fit(self, frame: pd.DataFrame) -> "Preprocessor":
        bad = C.FORBIDDEN & set(self.numeric)
        if bad:
            raise ValueError(f"forbidden inputs {bad}")
        x = frame[self.numeric].astype(float)
        self.medians = {c: float(np.nan_to_num(x[c].median(), nan=0.0)) for c in self.numeric}
        self.indicators = [c for c in self.numeric if x[c].isna().any()]
        filled = x.fillna(self.medians)
        self.means = {c: float(filled[c].mean()) for c in self.numeric}
        self.stds = {c: float(filled[c].std() or 1.0) for c in self.numeric}
        self.cat_maps = {c: {v: i + 1 for i, v in enumerate(sorted(frame[c].unique()))} for c in C.CATEGORICAL}
        self.fitted_on_races = race_list(frame)
        return self

    @property
    def feature_names(self) -> list[str]:
        return self.numeric + [f"miss_{c}" for c in self.indicators] + [f"cmp_{c}" for c in C.COMPOUNDS + ["UNKNOWN"]]

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def cat_sizes(self) -> list[int]:
        return [len(self.cat_maps[c]) + 1 for c in C.CATEGORICAL]

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = frame[self.numeric].astype(float)
        miss = x[self.indicators].isna().to_numpy(dtype=np.float32)
        z = ((x.fillna(self.medians) - pd.Series(self.means)) / pd.Series(self.stds)).to_numpy(dtype=np.float32)
        comp = frame["Compound"].astype(str).to_numpy()
        onehot = np.stack([comp == c for c in C.COMPOUNDS] + [~np.isin(comp, C.COMPOUNDS)], 1).astype(np.float32)
        cats = np.stack([frame[c].astype(str).map(self.cat_maps[c]).fillna(0).to_numpy(dtype=np.int64)
                         for c in C.CATEGORICAL], 1)  # fmt: skip
        return np.concatenate([np.clip(z, -10, 10), miss, onehot], 1), cats

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        return cls(**d)


# ---------------------------------------------------------------- snapshots (Track A)


def snapshot_table(frame: pd.DataFrame, rows: np.ndarray, max_drivers: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Group the given row indices by snapshot. Returns snap ids [S] and padded row matrix [S, D] (-1 pad)."""
    sub = frame.loc[rows, ["snap_id", "Position"]].assign(row=rows).sort_values(["snap_id", "Position"])
    snaps, start = np.unique(sub["snap_id"].to_numpy(), return_index=True)
    counts = np.diff(np.append(start, len(sub)))
    if counts.max() > max_drivers:
        raise ValueError("snapshot larger than max_drivers")
    mat = np.full((len(snaps), int(counts.max())), -1, dtype=np.int64)
    r = sub["row"].to_numpy()
    for i, (s0, c) in enumerate(zip(start, counts)):
        mat[i, :c] = r[s0:s0 + c]
    return snaps, mat
