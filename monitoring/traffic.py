"""
AI-generated script used to simulate realistic prediction traffic
and evaluate the API's performance under load.

Usage (from the project root):

# Quick test: 2 requests per second for 10 seconds.
python3 -u monitoring/traffic.py --rate 2 --duration 10

# Load test: 5 requests per second for 1 minute.
python3 -u monitoring/traffic.py --rate 5 --duration 60

# Load test with results saved for diary evidence.
python3 -u monitoring/traffic.py --rate 5 --duration 60 2>&1 | tee dairy-things/traffic_results.txt
"""

import argparse
import json
import time

from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from credit_risk.config import load_config, get_data_paths
from credit_risk.data import load_accepted
from credit_risk.features import FEAT_NUM, FEAT_CAT


def send_prediction(payload):

    request = Request(
        "http://localhost:8888/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    try:
        with urlopen(request, timeout=30) as response:
            response.read()

        latency = time.perf_counter() - start
        return True, latency

    except Exception as e:
        print(f"Request failed: {e}")
        return False, None


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=5)
    parser.add_argument("--duration", type=int, default=300)
    args = parser.parse_args()

    config = load_config()

    # Load loan applications from the test vintage.
    raw, processed = get_data_paths(config["DATA_DIR"])

    book = load_accepted(
        raw, processed, config["KAGGLE_HANDLE"],
        columns=["term", "issue_d"]
    )

    mask = (
        (book.term == config["TERM"])
        & (book.issue_d >= pd.Timestamp(config["VALID_END"]))
        & (book.issue_d < pd.Timestamp(config["TEST_END"]))
    ).values

    loans = load_accepted(
        raw, processed, config["KAGGLE_HANDLE"], rows=mask
    )

    raw_features = FEAT_NUM + FEAT_CAT + [
        "fico_range_low",
        "fico_range_high",
        "issue_d",
        "earliest_cr_line"
    ]

    # Reproducibly sample applications for the traffic test.
    n_requests = int(args.rate * args.duration)

    sample = loans[raw_features].sample(
        n=n_requests,
        replace=True,
        random_state=config["SEED"]
    )

    payloads = json.loads(
        sample.to_json(orient="records", date_format="iso")
    )

    for payload in payloads:
        for c in ["issue_d", "earliest_cr_line"]:
            if payload[c] is not None:
                payload[c] = payload[c][:10]

    print(f"Sending {n_requests} requests")
    print(f"Target rate: {args.rate} requests/s")
    print(f"Duration: {args.duration} seconds")

    futures = []
    start = time.perf_counter()

    # Generate traffic at a steady rate.
    with ThreadPoolExecutor(max_workers=10) as executor:

        for i, payload in enumerate(payloads):

            target = start + i / args.rate
            time.sleep(max(0, target - time.perf_counter()))

            futures.append(
                executor.submit(send_prediction, payload)
            )

            if (i + 1) % 50 == 0:
                print(f"Submitted {i + 1}/{n_requests} requests")

    elapsed = time.perf_counter() - start

    # Collect successful request latencies.
    results = [future.result() for future in futures]

    latencies = [
        latency for success, latency in results if success
    ]

    successful = len(latencies)
    failed = n_requests - successful

    # Report the results for reflective diary evidence.
    print("\n--- Traffic test results ---")
    print(f"Total requests: {n_requests}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Throughput: {successful / elapsed:.2f} requests/s")

    if latencies:
        print(f"Mean latency: {np.mean(latencies) * 1000:.2f} ms")
        print(f"p50 latency: {np.percentile(latencies, 50) * 1000:.2f} ms")
        print(f"p95 latency: {np.percentile(latencies, 95) * 1000:.2f} ms")


if __name__ == "__main__":
    main()