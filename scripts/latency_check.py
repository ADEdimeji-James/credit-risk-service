"""p95 latency of /predict and /explain with the REAL model (Stage 1 target: p95 < 300 ms).

Run from the repo root, venv active, with models/ present:
    python scripts/latency_check.py
    python scripts/latency_check.py --url http://127.0.0.1:8000   # a running server/container

In-process mode (default) measures the app + model; --url adds real HTTP and, for a
container, Docker networking. Results go to the terminal only.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET_P95_MS = 300.0


def make_client(url: str | None):
    if url:
        import httpx

        return httpx.Client(base_url=url, timeout=10)
    from fastapi.testclient import TestClient

    from credit_risk.api.app import create_app

    return TestClient(create_app(ROOT / "models"))


def measure(client, path: str, body: dict, n: int) -> list[float]:
    client.post(path, json=body)  # warm-up (first call pays one-off costs)
    times = []
    for _ in range(n):
        start = time.perf_counter()
        r = client.post(path, json=body)
        times.append((time.perf_counter() - start) * 1000)
        r.raise_for_status()
    return times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="score a running server instead of in-process")
    parser.add_argument("-n", type=int, default=200)
    args = parser.parse_args()

    body = json.loads((ROOT / "examples" / "request.json").read_text())
    with make_client(args.url) as client:
        for path in ("/predict", "/explain"):
            t = measure(client, path, body, args.n)
            p95 = float(np.quantile(t, 0.95))
            verdict = "OK" if p95 < TARGET_P95_MS else "TOO SLOW"
            print(f"{path:9s} n={args.n}  median {statistics.median(t):6.1f} ms  "
                  f"p95 {p95:6.1f} ms  max {max(t):6.1f} ms  -> {verdict}")


if __name__ == "__main__":
    main()
