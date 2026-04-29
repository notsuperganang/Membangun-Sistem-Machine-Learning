import json
import os
import time
from typing import Any, Dict

import requests
import psutil
from prometheus_client import Counter, Histogram, Gauge, start_http_server

MODEL_URL = os.getenv("MODEL_URL", "http://localhost:8080/invocations")
SAMPLE_PATH = os.getenv("SAMPLE_PATH", "./sample_input.json")
INTERVAL_SECONDS = int(os.getenv("INTERVAL_SECONDS", "5"))

REQUESTS_TOTAL = Counter(
    "inference_requests_total",
    "Total number of inference requests sent to the model",
)
# Alias to match common query name used in screenshots/dashboards
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total number of HTTP requests issued by exporter to model",
)
ERRORS_TOTAL = Counter(
    "inference_errors_total",
    "Total number of inference errors",
)
LATENCY_SECONDS = Histogram(
    "inference_latency_seconds",
    "Inference latency in seconds",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)
LAST_STATUS = Gauge(
    "inference_last_status_code",
    "HTTP status code of last inference",
)

# System metrics
CPU_USAGE = Gauge(
    "system_cpu_usage",
    "System-wide CPU usage percentage (0-100)",
)
RAM_USAGE = Gauge(
    "system_ram_usage",
    "System-wide RAM usage percentage (0-100)",
)

def load_payload() -> Dict[str, Any]:
    with open(SAMPLE_PATH, "r") as f:
        return json.load(f)


def loop() -> None:
    payload = load_payload()
    while True:
        start = time.perf_counter()
        REQUESTS_TOTAL.inc()
        HTTP_REQUESTS_TOTAL.inc()
        try:
            resp = requests.post(
                MODEL_URL,
                headers={"Content-Type": "application/json"},
                data=json.dumps(payload),
                timeout=10,
            )
            LATENCY_SECONDS.observe(time.perf_counter() - start)
            LAST_STATUS.set(resp.status_code)
            if resp.status_code >= 400:
                ERRORS_TOTAL.inc()
            # Optional: parse response for additional metrics if structure known
        except Exception:
            LATENCY_SECONDS.observe(time.perf_counter() - start)
            ERRORS_TOTAL.inc()
            LAST_STATUS.set(0)

        # Update system metrics
        try:
            # psutil.cpu_percent with interval=0.0 returns percentage since last call
            CPU_USAGE.set(psutil.cpu_percent(interval=0.0))
            RAM_USAGE.set(psutil.virtual_memory().percent)
        except Exception:
            # If psutil fails, keep previous values
            pass
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    # Expose metrics on port 8000
    start_http_server(8000)
    loop()
