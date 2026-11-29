import logging
import os

from datetime import date

import joblib
import pandas as pd

from dotenv import load_dotenv
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict

from credit_risk.config import load_config
from credit_risk.features import build_features, FEATURES, FEAT_NUM, FEAT_CAT
from credit_risk.logging_setup import setup_logging
from credit_risk.db import save_prediction
from credit_risk.metrics import INPUTS, LATENCY, PREDICTIONS

load_dotenv()
setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

config = load_config()
MODEL_PATH = os.environ.get("MODEL_PATH", config["MODEL_PATH"])
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
calibrator = artifact["calibrator"]
pd_cutoff = artifact["pd_cutoff"]

if artifact["features"] != FEATURES:
    raise ValueError("Model feature whitelist does not match")

logger.info("Model loaded from %s", MODEL_PATH)

app = FastAPI(title="Credit Risk Model")


class LoanApplication(BaseModel):

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Application information
    loan_amnt: float
    annual_inc: float
    dti: float | None

    # Credit score and history
    fico_range_low: float
    fico_range_high: float
    issue_d: date
    earliest_cr_line: date | None

    # Bureau information
    inq_last_6mths: float | None
    delinq_2yrs: float | None
    mths_since_last_delinq: float | None
    mths_since_last_record: float | None
    open_acc: float | None
    pub_rec: float | None
    revol_bal: float | None
    revol_util: float | None
    total_acc: float | None
    acc_now_delinq: float | None
    tot_coll_amt: float | None
    tot_cur_bal: float | None
    total_rev_hi_lim: float | None
    acc_open_past_24mths: float | None
    avg_cur_bal: float | None
    bc_open_to_buy: float | None
    bc_util: float | None
    chargeoff_within_12_mths: float | None
    collections_12_mths_ex_med: float | None
    delinq_amnt: float | None
    mo_sin_old_il_acct: float | None
    mo_sin_old_rev_tl_op: float | None
    mo_sin_rcnt_rev_tl_op: float | None
    mo_sin_rcnt_tl: float | None
    mort_acc: float | None
    mths_since_recent_bc: float | None
    mths_since_recent_inq: float | None
    mths_since_last_major_derog: float | None
    num_accts_ever_120_pd: float | None
    num_actv_bc_tl: float | None
    num_actv_rev_tl: float | None
    num_bc_sats: float | None
    num_bc_tl: float | None
    num_il_tl: float | None
    num_op_rev_tl: float | None
    num_rev_accts: float | None
    num_rev_tl_bal_gt_0: float | None
    num_sats: float | None
    num_tl_90g_dpd_24m: float | None
    num_tl_op_past_12m: float | None
    pct_tl_nvr_dlq: float | None
    percent_bc_gt_75: float | None
    pub_rec_bankruptcies: float | None
    tax_liens: float | None
    tot_hi_cred_lim: float | None
    total_bal_ex_mort: float | None
    total_bc_limit: float | None
    total_il_high_credit_limit: float | None

    # Categorical information
    emp_length: str | None
    home_ownership: str | None
    purpose: str | None


@app.get("/health")
def health():

    return {"status": "ok"}


@app.get("/metrics")
def metrics():

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(application: LoanApplication):

    with LATENCY.time():

        # Convert the application into a DataFrame.
        df = pd.DataFrame([application.model_dump()])

        # Match the data types used during training.
        numeric_columns = FEAT_NUM + [
            "fico_range_low",
            "fico_range_high"
        ]

        df[numeric_columns] = df[numeric_columns].astype("float32")

        df["issue_d"] = pd.to_datetime(df["issue_d"])
        df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"])

        for c in FEAT_CAT:
            df[c] = df[c].str.strip().astype("category")

        # Apply the same feature transformations as training.
        X = build_features(df)

        # Generate the raw probability of default.
        p_raw = model.predict_proba(X)[:, 1]

        # Apply the fitted isotonic calibrator.
        pd_ = float(calibrator.predict(p_raw)[0])

        # Apply the approval cut-off determined during training.
        decision = "approve" if pd_ <= pd_cutoff else "decline"

        logger.info("PD=%.4f | Cut-off=%.4f | Decision=%s", pd_, pd_cutoff, decision)

        save_prediction(application.loan_amnt, pd_, pd_cutoff, decision, MODEL_VERSION)

    PREDICTIONS.inc()
    INPUTS.observe(application.loan_amnt)

    return {"probability_of_default": pd_, "pd_cutoff": float(pd_cutoff), "decision": decision}