"""Writes the Cloud Monitoring configuration (metrics, alert policies, dashboard) as JSON files.

Called by scripts/setup_monitoring.sh:  python monitoring_config.py <out-dir> <service> <channel-name>
Kept in Python so the Logging filters (which contain quotes) are escaped correctly inside the JSON.
"""

import json
import sys
from pathlib import Path


def main(out: Path, service: str, channel: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # Our log lines come from the API and the weekly retrain job on Vertex AI. The API runs on Cloud
    # Run and, while a cluster is up, on GKE as well (container "app" of the pods in namespace whylap,
    # k8s/deployment.yaml): the same image writes the same JSON lines in both places. Either platform
    # can be switched off (docs/guides/deployment.md), so both are watched; one that is off simply logs nothing.
    api = f'resource.type="cloud_run_revision" AND resource.labels.service_name="{service}"'
    # `jsonPayload.event:*` keeps to the JSON lines the app writes itself (monitoring.py: every one has
    # an `event`). GKE marks anything a container writes to stderr as ERROR, and uvicorn writes its
    # ordinary start-up lines there, so without this every new pod would look like an error.
    gke = (
        'resource.type="k8s_container" AND resource.labels.namespace_name="whylap" '
        'AND resource.labels.container_name="app" AND jsonPayload.event:*'
    )
    # The Gateway's load balancer (k8s/gateway.yaml); it is the only HTTPS load balancer in the project
    gke_lb = 'resource.type="https_lb_rule"'
    ours = f'(({api}) OR ({gke}) OR resource.type="ml_job")'
    run = f'resource.type="cloud_run_revision" resource.label.service_name="{service}"'

    # 1. log based metrics: three counters and one distribution (the recomputed win Brier per model)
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
                "valueExtractor": "EXTRACT(jsonPayload.win_brier)",
                "labelExtractors": {"model_id": "EXTRACT(jsonPayload.model_id)"},
                "metricDescriptor": {
                    "metricKind": "DELTA",
                    "valueType": "DISTRIBUTION",
                    "unit": "1",
                    "labels": [{"key": "model_id", "valueType": "STRING"}],
                },
                "bucketOptions": {"linearBuckets": {"numFiniteBuckets": 100, "width": 0.001, "offset": 0}},
            },
            indent=2,
        )
    )

    # 2. alert policies: "more than 0 in 5 minutes" on each counter, plus Cloud Run latency
    def count_policy(display: str, metric: str, title: str, doc: str) -> dict:
        return {
            "displayName": display,
            "combiner": "OR",
            "conditions": [
                {
                    "displayName": title,
                    "conditionThreshold": {
                        "filter": f'metric.type="logging.googleapis.com/user/{metric}" '
                        'AND resource.type=one_of("cloud_run_revision", "k8s_container", "ml_job")',
                        "comparison": "COMPARISON_GT",
                        "thresholdValue": 0,
                        "duration": "0s",
                        "aggregations": [
                            {
                                "alignmentPeriod": "300s",
                                "perSeriesAligner": "ALIGN_SUM",
                                "crossSeriesReducer": "REDUCE_SUM",
                            }
                        ],
                    },
                }
            ],
            "notificationChannels": [channel],
            "documentation": {"mimeType": "text/markdown", "content": doc + " See docs/guides/monitoring.md."},
        }

    def latency_policy(display: str, title: str, metric_filter: str, doc: str) -> dict:
        return {
            "displayName": display,
            "combiner": "OR",
            "conditions": [
                {
                    "displayName": title,
                    "conditionThreshold": {
                        "filter": metric_filter,
                        "comparison": "COMPARISON_GT",
                        "thresholdValue": 10000,
                        "duration": "600s",
                        "aggregations": [
                            {
                                "alignmentPeriod": "60s",
                                "perSeriesAligner": "ALIGN_PERCENTILE_95",
                                "crossSeriesReducer": "REDUCE_MEAN",
                            }
                        ],
                    },
                }
            ],
            "notificationChannels": [channel],
            "documentation": {"mimeType": "text/markdown", "content": doc},
        }

    policies = [
        count_policy(
            "WhyLap errors (api + training)",
            "whylap_errors",
            f"ERROR log lines on {service}, the GKE pods or a Vertex AI job",
            "An ERROR line was logged by the API on Cloud Run or GKE (http_error, 5xx) or the weekly training job "
            "(step_failed, gate). "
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
        latency_policy(
            "WhyLap API latency p95 > 10s",
            "Cloud Run request latency p95 over 10 s for 10 minutes",
            f'metric.type="run.googleapis.com/request_latencies" AND {api}',
            "The API on Cloud Run answered slowly for 10 minutes (p95 above 10 s; a cold start alone takes "
            "3 to 5 s and does not count). Check Cloud Run > Metrics for instance count and memory, "
            "and Logs Explorer "
            'jsonPayload.event="http_request" AND jsonPayload.duration_ms>10000. See docs/guides/monitoring.md.',
        ),
        latency_policy(
            "WhyLap GKE latency p95 > 10s",
            "GKE load balancer latency p95 over 10 s for 10 minutes",
            f'metric.type="loadbalancing.googleapis.com/https/total_latencies" AND {gke_lb}',
            "The site on GKE answered slowly for 10 minutes (p95 above 10 s, measured at the Gateway's load "
            "balancer). Check the pods (make k8s-status, kubectl top pods -n whylap) and Logs Explorer "
            'resource.type="k8s_container" AND jsonPayload.event="http_request" AND jsonPayload.duration_ms>10000. '
            "No data while the cluster is down. See docs/guides/monitoring.md.",
        ),
    ]
    for i, policy in enumerate(policies, 1):
        (out / f"policy-{i}.json").write_text(json.dumps(policy, indent=2))
    (out / "policies.txt").write_text("\n".join(p["displayName"] for p in policies) + "\n")

    # 3. dashboard
    def chart(title: str, query: str, aligner: str, reducer: str = "REDUCE_SUM", group_by: list | None = None) -> dict:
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

    user = "logging.googleapis.com/user/"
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
                chart(
                    "GKE: requests per 5 min at the load balancer, by status class (empty while the cluster is down)",
                    f'metric.type="loadbalancing.googleapis.com/https/request_count" {gke_lb}',
                    "ALIGN_SUM",
                    "REDUCE_SUM",
                    ["metric.label.response_code_class"],
                ),
                chart(
                    "GKE: latency p95 at the load balancer (ms)",
                    f'metric.type="loadbalancing.googleapis.com/https/total_latencies" {gke_lb}',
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
