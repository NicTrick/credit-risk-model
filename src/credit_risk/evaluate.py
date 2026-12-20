"""Session 5 quality gate. Exit 1 for low AUC, 2 for a changed holdout, 3 for missing data."""

import argparse
import mlflow
from credit_risk import tracking
import hashlib
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from credit_risk.calibrate import calibrate
from credit_risk.config import get_data_paths, init_directories, load_config
from credit_risk.data import add_outcomes, load_accepted
from credit_risk.features import build_features
from credit_risk.model import scores
from credit_risk.seed import set_seed


def fingerprint(X, y, test):
    holdout = X[test].reset_index(drop=True).assign(bad=y[test])
    hashes = pd.util.hash_pandas_object(holdout, index=False)
    return hashlib.sha256(hashes.values.tobytes()).hexdigest()


def splits(loans, config):
    start = pd.Timestamp(config["HOLDOUT_START"])
    if start != pd.Timestamp(config["VALID_END"]):
        raise ValueError("HOLDOUT_START must equal VALID_END")
    dates = loans.issue_d
    end = pd.Timestamp(config["TRAIN_END"])
    closed = ~loans.is_open
    train = (dates.between(pd.Timestamp(config["TRAIN_START"]), end, inclusive="left")).to_numpy()
    valid = (dates.between(end, start, inclusive="left")).to_numpy()
    test = (closed & dates.between(start, pd.Timestamp(config["TEST_END"]), inclusive="left")).to_numpy()

    _, indices = train_test_split(np.flatnonzero(train), test_size=0.2, random_state=config["SEED"])
    random_test = np.zeros(len(train), dtype=bool)
    random_test[indices] = True
    return {"random": (train & ~random_test, valid, random_test), "holdout": (train, valid, test)}


def load_loans(config):
    raw, processed = get_data_paths(os.getenv("DATASETS_TASKS_DATA", config["DATA_DIR"]))
    init_directories(raw, processed)
    source = raw, processed, config["KAGGLE_HANDLE"]
    book = load_accepted(*source, columns=["term", "issue_d"])
    scope = (book.term == config["TERM"]) & book.issue_d.between(
        pd.Timestamp(config["TRAIN_START"]), pd.Timestamp(config["STREAM_END"]), inclusive="left"
    )
    loans = add_outcomes(load_accepted(*source, rows=scope.values), epd_months=config["EPD_MONTHS"])
    return loans


def compare_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    majority_class = np.bincount(y_true.astype(int)).argmax()
    baseline = np.full_like(y_true, majority_class)

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "Baseline Accuracy": accuracy_score(y_true, baseline),
        "Baseline Recall": recall_score(y_true, baseline, zero_division=0),
        "Baseline AUC": roc_auc_score(y_true, baseline),
    }


def bootstrap_intervals(y_true, probabilities, seed, n_bootstrap=1000):
    rng = np.random.default_rng(seed)

    predictions = (probabilities >= 0.5).astype(int)
    n = len(y_true)

    accuracy = np.empty(n_bootstrap)
    recall = np.empty(n_bootstrap)
    auc = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)

        actual = y_true[indices]
        predicted = predictions[indices]
        probs = probabilities[indices]

        accuracy[i] = np.mean(actual == predicted)
        recall[i] = np.mean(predicted[actual == 1] == 1)
        auc[i] = roc_auc_score(actual, probs)

    return {
        "Accuracy": np.percentile(accuracy, [2.5, 97.5]),
        "Recall": np.nanpercentile(recall, [2.5, 97.5]),
        "AUC": np.percentile(auc, [2.5, 97.5]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["random", "holdout", "both"], default="holdout")
    args = parser.parse_args()
    load_dotenv()
    config = load_config()
    set_seed(config["SEED"])
    try:
        loans = load_loans(config)
    except FileNotFoundError as exc:
        print(f"Missing data: {exc}")
        raise SystemExit(3) from exc
    X, y = build_features(loans), loans.bad.values
    windows = splits(loans, config)
    actual = fingerprint(X, y, windows["holdout"][2])
    print("Holdout SHA-256", actual, flush=True)
    if actual != config["HOLDOUT_SHA256"]:
        print("Holdout fingerprint changed. Check the data and preprocessing before scoring.")
        raise SystemExit(2)

    failed = False
    for name, (train, valid, test) in windows.items():
        if args.split in ("both", name):
            with tracking.start(config, name, actual):
                tracking.parameters(config, (train, valid, test))
                _, _, raw, probabilities, seconds = calibrate(X, y, train, valid, config["SEED"], config["N_JOBS"])
                print(name, "train", train.sum(), "validation", valid.sum(), "test", test.sum(), flush=True)
                result = scores(y[test], probabilities[test])

                tracking.record(
                    name,
                    result,
                    scores(y[test], raw[test]),
                    compare_metrics(y[test], probabilities[test]),
                    config["GATE_MIN_AUC"],
                    seconds,
                )
                # Compare metrics and compute bootstrap intervals for the holdout split to be used in task 3 of RD2
                if name == "holdout":
                    comparison = compare_metrics(y[test], probabilities[test])

                    intervals = bootstrap_intervals(y[test], probabilities[test], config["SEED"])

                    for metric, value in comparison.items():
                        print(f"{metric}: {value:.6f}")

                    for metric, (lower, upper) in intervals.items():
                        mlflow.log_metrics({f"{metric}_low": lower, f"{metric}_high": upper})
                        print(f"{metric} 95% CI: [{lower:.6f}, {upper:.6f}]")

                for metric, value in result.items():
                    print(f"{metric}: {value:.6f}", flush=True)

                auc = result["AUC"]
                threshold = config["GATE_MIN_AUC"]
                if not np.isfinite(auc) or auc < threshold:
                    print(f"GATE FAIL: {name} AUC {auc:.6f}, minimum {threshold:.6f}")
                    failed = True
                else:
                    print(f"GATE PASS: {name} AUC {auc:.6f}, minimum {threshold:.6f}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
