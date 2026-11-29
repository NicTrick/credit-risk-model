
import logging
import os
import sys

import pandas as pd

from dotenv import load_dotenv

from credit_risk.config import load_config, get_data_paths, init_directories

from credit_risk.data import load_accepted, add_outcomes

from credit_risk.features import build_features, FEATURES, WHITELIST_SHA

from credit_risk.logging_setup import setup_logging
from credit_risk.model import scores, save_model
from credit_risk.calibrate import calibrate
from credit_risk.decide import decide
from credit_risk.seed import set_seed


logger = logging.getLogger(__name__)


def main():

    # Initialise environment variables and logging.
    load_dotenv()
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

    try:

        # Load configuration and initialise the random seed.
        config = load_config()

        SEED = config["SEED"]
        N_JOBS = config["N_JOBS"]

        set_seed(SEED)

        # Resolve machine-specific paths.
        DATA_DIR = os.environ.get("DATASETS_TASKS_DATA", config["DATA_DIR"])

        MODEL_PATH = os.environ.get("MODEL_PATH", config["MODEL_PATH"])

        RAW, PROCESSED = get_data_paths(DATA_DIR)
        init_directories(RAW, PROCESSED)

        # Retrieve dataset and vintage configuration.
        KAGGLE_HANDLE = config["KAGGLE_HANDLE"]
        TERM = config["TERM"]

        TRAIN_START = pd.Timestamp(config["TRAIN_START"])
        TRAIN_END = pd.Timestamp(config["TRAIN_END"])
        VALID_END = pd.Timestamp(config["VALID_END"])
        TEST_END = pd.Timestamp(config["TEST_END"])
        STREAM_END = pd.Timestamp(config["STREAM_END"])

        # Load only the columns required to identify
        # loans within the relevant product and time period.
        book = load_accepted(RAW, PROCESSED, KAGGLE_HANDLE, columns=["term", "issue_d"])

        # Select the 36-month loans issued during 2013–2018.
        in_scope = (
            (book.term == TERM)
            & (book.issue_d >= TRAIN_START)
            & (book.issue_d < STREAM_END)
        ).values

        # Load the retained columns and generate outcome labels.
        loans = add_outcomes(load_accepted(RAW, PROCESSED, KAGGLE_HANDLE, rows=in_scope ), epd_months=config["EPD_MONTHS"])
        del book

        # Generate the application-time features and labels.
        X = build_features(loans)
        y = loans.bad.values

        logger.info("%d features; whitelist hash: %s", len(FEATURES), WHITELIST_SHA)

        # Training vintages: 2013–2014.
        tr = (loans.issue_d < TRAIN_END).values

        # Validation vintages: January–June 2015.
        va = (
            (loans.issue_d >= TRAIN_END)
            & (loans.issue_d < VALID_END)
        ).values

        # Test vintages: July–December 2015.
        # Exclude unresolved loans, as in the notebook.
        te = (
            (loans.issue_d >= VALID_END)
            & (loans.issue_d < TEST_END)
            & ~loans.is_open
        ).values

        # Production stream: 2016–2018.
        st = (loans.issue_d >= TEST_END).values

        logger.info("Train: %d | Validation: %d | Test: %d | Stream: %d", tr.sum(), va.sum(), te.sum(), st.sum() )

        # Train on the training vintage and fit isotonic
        # calibration exclusively on the validation vintage.
        model, calib, p_raw, pd_, fit_s = calibrate( X, y, tr, va, seed=SEED, n_jobs=N_JOBS )

        # Evaluate raw and calibrated predictions
        # on the frozen test vintage.
        raw_scores = scores(y[te], p_raw[te])
        calibrated_scores = scores(y[te], pd_[te])

        logger.info("Raw test scores: %s", raw_scores)
        logger.info("Calibrated test scores: %s", calibrated_scores)

        # Evaluate the incumbent LendingClub sub-grade.
        sub = loans.sub_grade.cat.codes.values.astype(float)

        from sklearn.metrics import roc_auc_score

        logger.info( "Incumbent sub-grade AUC: %.3f", roc_auc_score(y[te], sub[te]) )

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
            seed=SEED
        )

        logger.info( "Operating point:\n%s", decisions["operating_point"].to_string() )

        # Save the trained model together with the fitted calibrator.
        artifact = {
            "model": model,
            "calibrator": calib,
            "features": FEATURES,
            "pd_cutoff": decisions["pd_cutoff"]
        }

        save_model(artifact, MODEL_PATH)

    except Exception:
        logger.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
