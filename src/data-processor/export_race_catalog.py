"""Export a lightweight race-name catalog from the processed in-race table.

Output: {"2025_01": "Australian Grand Prix", ...} (data/artifacts/race_catalog.json, read by the API).
Usage: python export_race_catalog.py inrace.parquet race_catalog.json [--add 2018_14=Name]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="YYYY_RR=EVENT_NAME",
        help="Add a race absent from the processed table (for example an excluded race).",
    )
    args = parser.parse_args()

    # One row per race; only the 3 columns needed are read
    frame = pd.read_parquet(args.input, columns=["Season", "Round", "EventName"])
    frame = frame.drop_duplicates(["Season", "Round"]).sort_values(["Season", "Round"])
    catalog = {f"{int(row.Season)}_{int(row.Round):02d}": str(row.EventName) for row in frame.itertuples(index=False)}
    # Manually added races (e.g. excluded from the in-race table but still in the pre-race data)
    for item in args.add:
        race_id, separator, name = item.partition("=")
        if not separator or not race_id or not name:
            parser.error(f"invalid --add value: {item!r}")
        catalog[race_id] = name

    # Sorted keys so the file diff stays small when it is regenerated
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dict(sorted(catalog.items())), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
