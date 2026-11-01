# Superseded development run

This run was produced before the loader used Parquet predicate pushdown. The process read all of
processed v0.4 (including 2025-2026) and filtered to `Season <= 2024` afterwards. Sealed rows did
not enter any fit, scaler, window or metric, but they were materialised, so the
`"test_seasons_opened": []` field in `run.json` is not accurate under the strict definition.

Keep it as a development record only. The formal three-race screen is
`../screen-2024-r01-r12-r24-v2/`, re-run with pushdown and recorded in W&B.
