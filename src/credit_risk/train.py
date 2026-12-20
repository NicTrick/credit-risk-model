"""Train the existing calibrated model, evaluate the frozen holdout and track the run."""

import argparse
import logging
import os

import mlflow
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score

from credit_risk import tracking
from credit_risk.calibrate import calibrate
from credit_risk.config import load_config
from credit_risk.decide import decide
from credit_risk.evaluate import compare_metrics, fingerprint, load_loans, splits
from credit_risk.features import build_features, FEATURES, WHITELIST_SHA
from credit_risk.logging_setup import setup_logging
from credit_risk.model import scores, save_model
from credit_risk.seed import set_seed

logger = logging.getLogger(__name__)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-start", help="First training vintage (YYYY-MM-DD)")
    args = parser.parse_args(argv)
    load_dotenv()
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    config = load_config()
    loans = load_loans(config)
    if args.train_start:
        start = pd.Timestamp(args.train_start)
        if not pd.Timestamp(config["TRAIN_START"]) <= start < pd.Timestamp(config["TRAIN_END"]):
            parser.error("Choose a date in the original training period")
        config["TRAIN_START"] = args.train_start
    SEED = config["SEED"]
    set_seed(SEED)
    MODEL_PATH = os.getenv("MODEL_PATH", config["MODEL_PATH"])
    X, y = build_features(loans), loans.bad.values
    tr, va, te = splits(loans, config)["holdout"]
    digest = fingerprint(X, y, te)
    if digest != config["HOLDOUT_SHA256"]:
        raise SystemExit("Frozen holdout changed. Training stopped.")

    with tracking.start(config, "holdout", digest):
        tracking.parameters(config, (tr, va, te))
        model, calib, p_raw, pd_, fit_s = calibrate(X, y, tr, va, SEED, config["N_JOBS"])
        tracking.record(
            "holdout",
            scores(y[te], pd_[te]),
            scores(y[te], p_raw[te]),
            compare_metrics(y[te], pd_[te]),
            config["GATE_MIN_AUC"],
            fit_s,
        )
        mlflow.set_tag("whitelist_sha", WHITELIST_SHA)
        mlflow.log_metric("incumbent_AUC", roc_auc_score(y[te], loans.sub_grade.cat.codes.values[te]))
        # Determine the approval cut-off and calculate pricing
        # and profit statistics using the notebook's methodology.
        decisions = decide(
            pd_,
            y,
            loans,
            tr,
            va,
            te,
            chargeoff_lag_m=config["CHARGEOFF_LAG_M"],
            cost_of_funds=config["COST_OF_FUNDS"],
            servicing_fee=config["SERVICING_FEE"],
            seed=SEED,
        )

        logger.info("Operating point:\n%s", decisions["operating_point"].to_string())

        # Save the trained model together with the fitted calibrator.
        artifact = {"model": model, "calibrator": calib, "features": FEATURES, "pd_cutoff": decisions["pd_cutoff"]}

        save_model(artifact, MODEL_PATH)

        mlflow.log_metric("pd_cutoff", decisions["pd_cutoff"])
        tracking.log_bundle(artifact)


if __name__ == "__main__":
    main()
