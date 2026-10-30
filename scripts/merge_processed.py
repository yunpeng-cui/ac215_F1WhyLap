"""Concatenate processed in-race tables from several data versions into one training table.

    uv run --project src/data-processor python scripts/merge_processed.py \
        --out <root>/processed/v0.4 \
        <root>/processed/v0.2 <root>/processed/v0.3

Every input must declare the same feature list in its `_meta_inrace.json`, because the whole
point is that a model can be trained across all of them. A `DataVersion` column records which
version each row came from, so a row can always be traced back to the collector that produced it
(FastF1 for v0.2, OpenF1 + Ergast for v0.3) and to that collector's known limitations.

The inputs are never modified. Merging is a derived artifact and gets its own version.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

TABLE = "inrace.parquet"
META = "_meta_inrace.json"
QUALITY = "race_quality.parquet"
KEYS = ["Season", "Round", "DriverId", "LapNumber"]


def load(folder: Path) -> tuple[pd.DataFrame, dict]:
    meta = json.loads((folder / META).read_text(encoding="utf-8"))
    frame = pd.read_parquet(folder / TABLE)
    frame["DataVersion"] = meta.get("version", folder.name)
    return frame, meta


def align_dtypes(frames: list[pd.DataFrame], must_be_numeric: set[str] | None = None) -> list[pd.DataFrame]:
    """Make shared columns share a dtype.

    The two collectors disagree on a few integer-vs-float columns (a version where every driver
    was classified yields int64 FinishPosition, one with a DNS yields float64). Concatenating
    those silently produces an object column, which breaks the model's numeric handling.
    """
    shared = set(frames[0].columns).intersection(*(set(f.columns) for f in frames[1:]))
    for column in sorted(shared):
        kinds = {str(frame[column].dtype) for frame in frames}
        if len(kinds) == 1:
            continue
        # Try to make it numeric before giving up on it. One version storing a flag as Python
        # bools in an object column must not quietly turn a model feature into the strings
        # "True" and "False" -- which is exactly what happened to Rainfall.
        coerced = []
        for frame in frames:
            series = frame[column]
            if series.dtype == object:
                series = series.replace({True: 1.0, False: 0.0})
            coerced.append(pd.to_numeric(series, errors="coerce"))
        numeric_ok = all(c.notna().sum() >= frames[i][column].notna().sum() * 0.99 for i, c in enumerate(coerced))
        if numeric_ok:
            for frame, series in zip(frames, coerced, strict=True):
                frame[column] = series.astype("float64")
        elif must_be_numeric and column in must_be_numeric:
            raise ValueError(
                f"column {column!r} is a declared model feature but cannot be made numeric in "
                f"every input: dtypes {sorted(kinds)}. Fix it in the processor rather than "
                f"letting it reach the model as text."
            )
        else:
            for frame in frames:
                frame[column] = frame[column].astype("string")
    return frames


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path, help="processed/<version> folders")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--version", default=None, help="name recorded in the merged metadata")
    args = parser.parse_args()

    frames, metas = [], []
    for folder in args.inputs:
        frame, meta = load(folder)
        races = frame.groupby(["Season", "Round"]).ngroups
        print(
            f"  {folder.name}: {len(frame):>7,} rows, {races:>3} races, seasons {min(frame.Season)}-{max(frame.Season)}"
        )
        frames.append(frame)
        metas.append(meta)

    features = metas[0]["features"]
    for folder, meta in zip(args.inputs, metas, strict=True):
        if meta["features"] != features:
            print(f"\nREFUSING: {folder} declares a different feature list.")
            print(f"  only here:  {sorted(set(meta['features']) - set(features))}")
            print(f"  only there: {sorted(set(features) - set(meta['features']))}")
            return 1

    merged = pd.concat(
        align_dtypes(frames, must_be_numeric=set(features) - set(metas[0]["categorical"])), ignore_index=True
    )
    merged = merged.sort_values(["Season", "Round", "LapNumber", "DriverId"]).reset_index(drop=True)

    duplicated = merged.duplicated(KEYS)
    if duplicated.any():
        print(f"\nREFUSING: {int(duplicated.sum())} duplicate rows on {KEYS}.")
        print(merged.loc[duplicated, ["Season", "Round", "DataVersion"]].drop_duplicates().to_string(index=False))
        return 1

    missing = [f for f in features if f not in merged.columns]
    if missing:
        print(f"\nREFUSING: merged table is missing features {missing}")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out / TABLE, index=False)

    quality = [pd.read_parquet(folder / QUALITY) for folder in args.inputs if (folder / QUALITY).exists()]
    if quality:
        pd.concat(quality, ignore_index=True).to_parquet(args.out / QUALITY, index=False)

    meta = {
        "version": args.version or args.out.name,
        "built_from": [
            {"version": m.get("version"), "rows": len(f), "source": m.get("source", "fastf1")}
            for m, f in zip(metas, frames, strict=True)
        ],
        "rows": len(merged),
        "races": int(merged.groupby(["Season", "Round"]).ngroups),
        "seasons": sorted(int(s) for s in merged.Season.unique()),
        "features": features,
        "categorical": metas[0]["categorical"],
        "labels": metas[0]["labels"],
        # Processed and carried but not part of the model contract; only columns every input
        # has are listed, so a downstream consumer never sees one that is missing for a season.
        "extra": sorted(set.intersection(*(set(m.get("extra", [])) for m in metas))) if metas else [],
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    (args.out / META).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nmerged: {len(merged):,} rows, {meta['races']} races, seasons {meta['seasons'][0]}-"
        f"{meta['seasons'][-1]} -> {args.out}"
    )
    per_version = merged.groupby("DataVersion").apply(
        lambda g: pd.Series(
            {
                "rows": len(g),
                "races": g.groupby(["Season", "Round"]).ngroups,
                "seasons": f"{g.Season.min()}-{g.Season.max()}",
            }
        ),
        include_groups=False,
    )
    print(per_version.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
