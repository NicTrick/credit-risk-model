"""Session 5 quality gate. Exit 1 for low AUC, 2 for a changed holdout, 3 for missing data."""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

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
            _, _, _, probabilities, _ = calibrate(X, y, train, valid, config["SEED"], config["N_JOBS"])
            print(name, "train", train.sum(), "validation", valid.sum(), "test", test.sum(), flush=True)
            result = scores(y[test], probabilities[test])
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
