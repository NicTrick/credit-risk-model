import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import date

import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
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
APP_VERSION = os.environ.get("APP_VERSION", "dev")
# Which model to serve: the registry alias by default, or a local file for working offline.
MODEL_URI = os.environ.get("MODEL_URI", f"models:/{config['mlflow']['model_name']}@champion")

state = {"model": None, "model_version": None}


def load_model(uri):
    """Load the model named by uri. A registry alias is resolved to a version, so we know what we serve."""
    if not uri.startswith("models:/"):
        return joblib.load(uri), f"file:{uri}"
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"]))
    name, alias = uri.removeprefix("models:/").split("@")
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    loaded = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    policy = loaded.metadata.metadata
    return {"predictor": loaded, "features": policy["features"], "pd_cutoff": policy["pd_cutoff"]}, f"{name}/{version}"


def load_until_ready(uri, wait=5):
    """Runs in the background, so /health answers at once. Keeps trying until the registry answers."""
    while state["model"] is None:
        try:
            artifact, version = load_model(uri)
            if artifact["features"] != FEATURES:
                raise ValueError("Model feature whitelist does not match")
            state["model_version"] = version
            state["model"] = artifact
            logger.info("Serving %s (from %s), app version %s", state["model_version"], uri, APP_VERSION)
        except Exception as err:
            logger.warning("No model loaded yet, retrying in %d s: %s", wait, err)
            time.sleep(wait)


@asynccontextmanager
async def lifespan(app):
    # Alive at once; ready only when a model is loaded. Until then /ready and /predict answer 503.
    threading.Thread(target=load_until_ready, args=(MODEL_URI,), daemon=True).start()
    yield


app = FastAPI(title="Credit risk model", lifespan=lifespan)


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


@app.get("/ready")
def ready(response: Response):
    """Readiness: can it do useful work? Only once a model is loaded."""
    if state["model"] is None:
        response.status_code = 503
        return {"ready": False, "model_version": None}
    return {"ready": True, "model_version": state["model_version"], "app_version": APP_VERSION}


@app.get("/metrics")
def metrics():

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(application: LoanApplication):

    artifact = state["model"]
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model is loading")
    pd_cutoff = artifact["pd_cutoff"]
    version = state["model_version"]
    with LATENCY.time():
        # Convert the application into a DataFrame.
        df = pd.DataFrame([application.model_dump()])

        # Match the data types used during training.
        numeric_columns = FEAT_NUM + ["fico_range_low", "fico_range_high"]

        df[numeric_columns] = df[numeric_columns].astype("float32")

        df["issue_d"] = pd.to_datetime(df["issue_d"])
        df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"])

        for c in FEAT_CAT:
            df[c] = df[c].str.strip().astype("category")

        # Apply the same feature transformations as training.
        X = build_features(df)

        if "predictor" in artifact:
            pd_ = float(artifact["predictor"].predict(X)[0])
        else:
            p_raw = artifact["model"].predict_proba(X)[:, 1]
            pd_ = float(artifact["calibrator"].predict(p_raw)[0])

        # Apply the approval cut-off determined during training.
        decision = "approve" if pd_ <= pd_cutoff else "decline"

        logger.info("PD=%.4f | Cut-off=%.4f | Decision=%s", pd_, pd_cutoff, decision)

        save_prediction(application.loan_amnt, pd_, pd_cutoff, decision, version)

    PREDICTIONS.inc()
    INPUTS.observe(application.loan_amnt)

    return {
        "probability_of_default": pd_,
        "pd_cutoff": float(pd_cutoff),
        "decision": decision,
        "model_version": version,
        "app_version": APP_VERSION,
    }
