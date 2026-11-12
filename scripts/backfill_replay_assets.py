"""Backfill replay tracks and per-lap explanations for release-model races.

This is intentionally a batch job, not part of the web deployment.  A web deploy should be fast
and deterministic; downloading roughly 90 MB of OpenF1 positions and refitting three expanding-
window models for every race is neither.  Run this job once on Vertex AI (or locally), publish the
result with DVC, then let the ordinary Cloud Build deploy restore that frozen version.

Examples:
    python scripts/backfill_replay_assets.py --season 2024 --dry-run
    python scripts/backfill_replay_assets.py --season 2024 --rounds 1-24
    python scripts/backfill_replay_assets.py --season 2024 --rounds 20 --skip-tracks
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR = ROOT / "src" / "data-collector"
PROCESSOR = ROOT / "src" / "data-processor"
sys.path[:0] = [str(COLLECTOR), str(PROCESSOR)]

from build_replay_track import build as build_track  # noqa: E402
from collect_openf1 import round_for_start  # noqa: E402
from openf1_client import OpenF1Client  # noqa: E402

MODELS = ("condlogit", "lightgbm", "ebm")
ARTIFACTS = ROOT / "data" / "artifacts"


def parse_rounds(value: str) -> set[int] | None:
    if value.lower() == "all":
        return None
    result: set[int] = set()
    for part in value.split(","):
        if "-" in part:
            first, last = map(int, part.split("-", 1))
            result.update(range(first, last + 1))
        else:
            result.add(int(part))
    return result


def championship_sessions(client: OpenF1Client, season: int) -> list[tuple[int, int]]:
    """Return (round, session_key), joined by date rather than list position."""
    # Call the lightweight Jolpica/Ergast JSON endpoint directly rather than the collector's
    # `ergast_rounds`, which fits this batch job's shape badly: it goes through FastF1 and returns
    # the whole schedule as a DataFrame. `round_for_start` is imported from the same module
    # because the date join is subtler than a dict lookup and must not be written twice - see its
    # docstring for the race that proved it.
    url = f"https://api.jolpi.ca/ergast/f1/{season}/races.json?limit=100"
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 - fixed trusted host
        payload = json.load(response)
    races = payload["MRData"]["RaceTable"]["Races"]
    official = {row["date"]: int(row["round"]) for row in races}
    found = []
    for session in client.sessions(year=season, session_name="Race"):
        rnd = round_for_start(official, str(session.get("date_start", ""))[:10])
        if rnd is not None:
            found.append((rnd, int(session["session_key"])))
    return sorted(found)


def explanation_command(season: int, rnd: int, model: str, data: Path, out: Path) -> list[str]:
    artifact = ARTIFACTS / f"inrace-{model}-f0f1-v0.4"
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    params = json.dumps(manifest["config"].get("params", {}), separators=(",", ":"))
    return [
        sys.executable, str(ROOT / "scripts" / "explain_race.py"), str(data),
        "--season", str(season), "--round", str(rnd), "--model", model,
        "--features", "F1", "--params", params, "--out", str(out),
        "--verify-against", str(artifact),
    ]


def restore_dvc_inputs(data: Path) -> None:
    """Materialise frozen inputs when the batch image contains pointer files only."""
    pointers = [ROOT / "data" / "processed.dvc"] + [
        ARTIFACTS / f"inrace-{model}-f0f1-v0.4" / "predictions.parquet.dvc"
        for model in MODELS
    ]
    missing = [pointer for pointer in pointers if pointer.exists() and not pointer.with_suffix("").exists()]
    if missing:
        subprocess.run(["dvc", "pull", *map(str, missing)], cwd=ROOT, check=True)
    if not data.exists():
        raise FileNotFoundError(f"processed training data was not restored at {data}")


def publish(args) -> None:
    """Stage whatever has been generated so far to `--publish-uri`.

    Called from a `finally`, so it runs whether the job completed, failed a few races, or fell
    over entirely. A Vertex worker's disk goes with the worker, which makes "upload at the end if
    all went well" the same thing as "lose the run if anything went wrong" - twice now. On
    2026-11-01 a `return 1` sat above this code and discarded 24 tracks and 57 explanation packs
    because five races failed verification; on 2026-11-12 a `SystemExit` jumped over it and
    discarded 44 races across two runs.
    """
    if not args.publish_uri or args.dry_run:
        return
    import fsspec

    fs, prefix = fsspec.core.url_to_fs(args.publish_uri)
    for name in ("replay-tracks", "explanations"):
        source = args.artifacts / name
        if not source.exists():
            continue
        # File by file, to a path this code computes, rather than `fs.put(dir, dir,
        # recursive=True)`. That form decides where the source lands by looking at whether the
        # destination already exists: on an empty prefix it copies the contents in, and on a
        # prefix a previous run already wrote it nests the directory inside itself. The
        # 2026-11-11 rerun for 2024 round 22 landed in
        # `replay-backfill/2024/replay-tracks/replay-tracks/` for exactly that reason - published
        # somewhere a restore would not look.
        target = f"{prefix.rstrip('/')}/{name}"
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            fs.put_file(str(path), f"{target}/{path.relative_to(source).as_posix()}")
    print(f"Staged generated assets at {args.publish_uri}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--rounds", default="all")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "v0.4")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "openf1")
    parser.add_argument("--skip-tracks", action="store_true")
    parser.add_argument("--skip-explanations", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--publish-uri", default="",
        help="optional GCS staging prefix, e.g. gs://bucket/replay-backfill/2024",
    )
    args = parser.parse_args()

    wanted = parse_rounds(args.rounds)
    explanation_dir = args.artifacts / "explanations"
    track_root = args.artifacts
    failures: list[str] = []
    if not args.skip_explanations and not args.dry_run:
        restore_dvc_inputs(args.data)

    # `try`/`finally`, so that whatever happens in the loop the staging upload below still
    # runs. The per-race `except Exception` is the first line of defence and handles the
    # expected case; this is for the unexpected one. On 2026-11-12 a `SystemExit` from
    # `build_replay_track` sailed straight through that handler - BaseException does - and
    # killed the 2025 and 2026 runs where they stood, discarding 44 races of completed work
    # because the process never reached the publish. That raise is now an ordinary exception,
    # but the structural point stands: this job's output is worth keeping even when the job
    # itself is going down, and `finally` is the only construct that promises it.
    try:
        with OpenF1Client(verbose=True) as client:
            sessions = championship_sessions(client, args.season)
            sessions = [(rnd, key) for rnd, key in sessions if wanted is None or rnd in wanted]
            print(f"{args.season}: {len(sessions)} championship race sessions selected", flush=True)
            for rnd, session_key in sessions:
                race_id = f"{args.season}_{rnd:02d}"
                print(f"\n[{race_id}] OpenF1 session {session_key}", flush=True)
                try:
                    track_dir = track_root / "replay-tracks" / race_id
                    if not args.skip_tracks and not (track_dir / "manifest.json").exists():
                        if args.dry_run:
                            print("  would build track")
                        else:
                            build_track(session_key, args.season, rnd, str(track_root), str(args.cache))
                except Exception as exc:  # continue so one damaged session does not erase the inventory
                    failures.append(f"{race_id}: track: {type(exc).__name__}: {exc}")
                    print(f"  FAILED: {failures[-1]}", file=sys.stderr, flush=True)

                for model in MODELS:
                    # Either form counts as present. Packs are written gzipped now and the ones
                    # published before that are not; checking only one spelling would make this
                    # job regenerate a whole season it already has.
                    stem = f"{args.season}-{rnd:02d}-{model}"
                    done = any((explanation_dir / f"{stem}{ext}").exists()
                               for ext in (".json.gz", ".json"))
                    if args.skip_explanations or done:
                        continue
                    # One `try` per model, not per race. The reproduction check is a property of
                    # a (race, model) pair: six 2024 races have the published condlogit
                    # probabilities fail to reproduce while LightGBM and the EBM reproduce fine.
                    # Under a per-race handler those races got no packs at all, because condlogit
                    # is scored first and its failure skipped the other two - and somebody then
                    # generated the LightGBM packs for them by hand. Scoping the handler to the
                    # model means a race keeps whatever does reproduce.
                    command = explanation_command(args.season, rnd, model, args.data, explanation_dir)
                    if args.dry_run:
                        print("  would explain", model)
                        continue
                    try:
                        subprocess.run(command, cwd=ROOT, check=True)
                    except Exception as exc:
                        failures.append(f"{race_id} {model}: {type(exc).__name__}: {exc}")
                        print(f"  FAILED: {failures[-1]}", file=sys.stderr, flush=True)

    finally:
        publish(args)

    if failures:
        print("\nFailures:\n" + "\n".join(failures), file=sys.stderr)
        # Still non-zero: races without explanation packs are a real result that someone has to
        # look at. What changes is that the races that did work are now in the bucket first.
        return 1
    print("\nBackfill complete. Restore staged files locally, run DVC add, then DVC push.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
