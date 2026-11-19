"""Writes the Cloud Monitoring configuration (metrics, alert policies, dashboard) as JSON files.

Called by scripts/setup_monitoring.sh:  python monitoring_config.py <out-dir> <service> <channel-name>
Kept in Python so the Logging filters (which contain quotes) are escaped correctly inside the JSON.
"""

import json
import sys
from pathlib import Path


def main(out: Path, service: str, channel: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # Our log lines come from the API on Cloud Run and the weekly retrain job on Vertex AI
    # api:  log lines of our Cloud Run service (Logging filter syntax)
    # ours: the API or any Vertex AI custom job (resource.type "ml_job" is how Vertex AI jobs are labelled)
    # run:  the same service in Monitoring filter syntax (used for Cloud Run's built-in metrics)
    api = f'resource.type="cloud_run_revision" AND resource.labels.service_name="{service}"'
    ours = f'(({api}) OR resource.type="ml_job")'
    run = f'resource.type="cloud_run_revision" resource.label.service_name="{service}"'

    # 1. log based metrics: three counters and one distribution (the recomputed win Brier per model)
    # A log based metric counts the log lines that match a filter, so it can be charted and alerted on.
    # name -> (description, Logging filter)
    metrics = {
        "whylap_errors": ("WhyLap: ERROR lines from the API and the training jobs", f"{ours} AND severity>=ERROR"),
        "whylap_data_check_failed": (
            "WhyLap: data checks that failed (artifact vs manifest, nulls, probabilities)",
            f'{ours} AND jsonPayload.event="data_check" AND jsonPayload.status="failed"',
        ),
        "whylap_model_check_failed": (
            "WhyLap: model checks that failed (prediction vs outcome, vs baseline, vs metrics.json)",
            f'{ours} AND jsonPayload.event="model_check" AND jsonPayload.status="failed"',
        ),
    }
    for name, (description, log_filter) in metrics.items():
        (out / f"metric-{name}.json").write_text(
            json.dumps({"name": name, "description": description, "filter": log_filter}, indent=2)
        )
    (out / "metric-whylap_model_win_brier.json").write_text(
        json.dumps(
            {
                "name": "whylap_model_win_brier",
                "description": "WhyLap: recomputed win Brier per model (lower is better), from model_check lines",
                "filter": f'{ours} AND jsonPayload.event="model_check" AND jsonPayload.win_brier>0',
                # instead of counting lines, take the number in jsonPayload.win_brier as the value,
                # and keep jsonPayload.model_id as a label so the chart has one line per model
                "valueExtractor": "EXTRACT(jsonPayload.win_brier)",
                "labelExtractors": {"model_id": "EXTRACT(jsonPayload.model_id)"},
                "metricDescriptor": {
                    "metricKind": "DELTA",
                    "valueType": "DISTRIBUTION",
                    "unit": "1",
                    "labels": [{"key": "model_id", "valueType": "STRING"}],
                },
                # values are stored in 100 buckets of width 0.001 (0 to 0.1), so the chart is exact to about 0.001
                "bucketOptions": {"linearBuckets": {"numFiniteBuckets": 100, "width": 0.001, "offset": 0}},
            },
            indent=2,
        )
    )

    # 2. alert policies: "more than 0 in 5 minutes" on each counter, plus Cloud Run latency
    def count_policy(display: str, metric: str, title: str, doc: str) -> dict:
        """An alert policy that fires when a counter metric is above 0 in a 5 minute window."""
        return {
            "displayName": display,
            "combiner": "OR",
            "conditions": [
                {
                    "displayName": title,
                    "conditionThreshold": {
                        "filter": f'metric.type="logging.googleapis.com/user/{metric}" '
                        'AND resource.type=one_of("cloud_run_revision", "ml_job")',
                        # fire when the value is greater than 0, immediately (duration 0s = no waiting period)
                        "comparison": "COMPARISON_GT",
                        "thresholdValue": 0,
                        "duration": "0s",
                        "aggregations": [
                            {
                                # add up the lines per 5 minutes, then add API and training jobs together
                                "alignmentPeriod": "300s",
                                "perSeriesAligner": "ALIGN_SUM",
                                "crossSeriesReducer": "REDUCE_SUM",
                            }
                        ],
                    },
                }
            ],
            # who is told: the email channel created by setup_monitoring.sh
            "notificationChannels": [channel],
            "documentation": {"mimeType": "text/markdown", "content": doc + " See docs/monitoring.md."},
        }

    policies = [
        count_policy(
            "WhyLap errors (api + training)",
            "whylap_errors",
            f"ERROR log lines on {service} or a Vertex AI job",
            "An ERROR line was logged by the API (http_error, 5xx) or the weekly training job (step_failed, gate). "
            "Logs Explorer: severity>=ERROR.",
        ),
        count_policy(
            "WhyLap data check failed",
            "whylap_data_check_failed",
            "data_check status=failed",
            "A served artifact failed its data check: rows/races differ from manifest.json, sha256 differs, "
            "a key column has more than 5% missing values, or probabilities are out of range. "
            'Logs Explorer: jsonPayload.event="data_check" AND jsonPayload.status="failed".',
        ),
        count_policy(
            "WhyLap model check failed",
            "whylap_model_check_failed",
            "model_check status=failed",
            "A served model failed its model check: its recomputed win Brier on the held-out races does not beat "
            "the naive baseline, or differs from metrics.json. "
            'Logs Explorer: jsonPayload.event="model_check" AND jsonPayload.status="failed".',
        ),
        {
            "displayName": "WhyLap API latency p95 > 10s",
            "combiner": "OR",
            "conditions": [
                {
                    "displayName": "Cloud Run request latency p95 over 10 s for 10 minutes",
                    "conditionThreshold": {
                        "filter": f'metric.type="run.googleapis.com/request_latencies" AND {api}',
                        # request_latencies is in milliseconds: above 10 000 ms, and it must stay there
                        # for 600 s before the alert fires (a single slow cold start does not count)
                        "comparison": "COMPARISON_GT",
                        "thresholdValue": 10000,
                        "duration": "600s",
                        "aggregations": [
                            {
                                # per minute, the latency that 95% of requests were faster than
                                "alignmentPeriod": "60s",
                                "perSeriesAligner": "ALIGN_PERCENTILE_95",
                                "crossSeriesReducer": "REDUCE_MEAN",
                            }
                        ],
                    },
                }
            ],
            "notificationChannels": [channel],
            "documentation": {
                "mimeType": "text/markdown",
                "content": "The API answered slowly for 10 minutes (p95 above 10 s; a cold start alone takes "
                "3 to 5 s and does not count). Check Cloud Run > Metrics for instance count and memory, "
                "and Logs Explorer "
                'jsonPayload.event="http_request" AND jsonPayload.duration_ms>10000. See docs/monitoring.md.',
            },
        },
    ]
    # one JSON file per policy, plus the display names in order (setup_monitoring.sh reads policies.txt)
    for i, policy in enumerate(policies, 1):
        (out / f"policy-{i}.json").write_text(json.dumps(policy, indent=2))
    (out / "policies.txt").write_text("\n".join(p["displayName"] for p in policies) + "\n")

    # 3. dashboard
    def chart(title: str, query: str, aligner: str, reducer: str = "REDUCE_SUM", group_by: list | None = None) -> dict:
        """One line chart: `query` picks the metric, `aligner` how to bucket it per 5 minutes,
        `reducer` how to combine series, `group_by` which label keeps separate lines."""
        return {
            "title": title,
            "xyChart": {
                "dataSets": [
                    {
                        "timeSeriesQuery": {
                            "timeSeriesFilter": {
                                "filter": query,
                                "aggregation": {
                                    "alignmentPeriod": "300s",
                                    "perSeriesAligner": aligner,
                                    "crossSeriesReducer": reducer,
                                    "groupByFields": group_by or [],
                                },
                            }
                        }
                    }
                ]
            },
        }

    user = "logging.googleapis.com/user/"  # prefix of every log based metric we defined above
    # Six charts in two columns: two from Cloud Run's built-in metrics, four from our log based metrics
    dashboard = {
        "displayName": "WhyLap monitoring",
        "gridLayout": {
            "columns": "2",
            "widgets": [
                chart(
                    "API requests per 5 min, by status class",
                    f'metric.type="run.googleapis.com/request_count" {run}',
                    "ALIGN_SUM",
                    "REDUCE_SUM",
                    ["metric.label.response_code_class"],
                ),
                chart(
                    "API latency p95 (ms)",
                    f'metric.type="run.googleapis.com/request_latencies" {run}',
                    "ALIGN_PERCENTILE_95",
                    "REDUCE_MEAN",
                ),
                chart("ERROR log lines (api + training)", f'metric.type="{user}whylap_errors"', "ALIGN_SUM"),
                chart("Data checks failed", f'metric.type="{user}whylap_data_check_failed"', "ALIGN_SUM"),
                chart("Model checks failed", f'metric.type="{user}whylap_model_check_failed"', "ALIGN_SUM"),
                chart(
                    "Win Brier per model (recomputed on held-out races, lower is better)",
                    f'metric.type="{user}whylap_model_win_brier"',
                    "ALIGN_DELTA",
                    "REDUCE_PERCENTILE_50",
                    ["metric.label.model_id"],
                ),
            ],
        },
    }
    (out / "dashboard.json").write_text(json.dumps(dashboard, indent=2))
    print(f"wrote {len(metrics) + 1} metrics, {len(policies)} policies, 1 dashboard to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
