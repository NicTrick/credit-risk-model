import logging

import numpy as np
import pandas as pd

import hashlib

from sklearn.metrics import roc_auc_score

FEAT_NUM = ["loan_amnt", "annual_inc", "dti", "inq_last_6mths", "delinq_2yrs", "mths_since_last_delinq",
            "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "acc_now_delinq",
            "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim", "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy",
            "bc_util", "chargeoff_within_12_mths", "collections_12_mths_ex_med", "delinq_amnt", "mo_sin_old_il_acct",
            "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc", "mths_since_recent_bc",
            "mths_since_recent_inq", "mths_since_last_major_derog", "num_accts_ever_120_pd", "num_actv_bc_tl",
            "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl", "num_rev_accts",
            "num_rev_tl_bal_gt_0", "num_sats", "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq",
            "percent_bc_gt_75", "pub_rec_bankruptcies", "tax_liens", "tot_hi_cred_lim", "total_bal_ex_mort",
            "total_bc_limit", "total_il_high_credit_limit"]
FEAT_CAT = ["emp_length", "home_ownership", "purpose"]
FEATURES = FEAT_NUM + ["fico", "credit_history_m", "loan_to_income"] + FEAT_CAT

WHITELIST_SHA = hashlib.sha256(
    ",".join(FEATURES).encode()
).hexdigest()[:12]

logger = logging.getLogger(__name__)

def build_features(d: pd.DataFrame) -> pd.DataFrame:
    logger.debug("Building features for %d loans", len(d))

    X = d[FEAT_NUM].copy()
    X["dti"] = d.dti.where((d.dti >= 0) & (d.dti < 999))                    # 999 and -1 are sentinels
    X["fico"] = (d.fico_range_low + d.fico_range_high) / 2
    X["credit_history_m"] = ((d.issue_d - d.earliest_cr_line).dt.days / 30.44).astype("float32")
    X["loan_to_income"] = (d.loan_amnt / d.annual_inc.where(d.annual_inc > 0)).astype("float32")
    for c in FEAT_CAT:
        X[c] = d[c].astype(str).replace({"": "missing"}).astype("category")

    logger.debug("Generated %d features for %d loans", len(FEATURES), len(X))
    return X[FEATURES]

def single_auc(x, yv):
    m = ~np.isnan(x)

    if m.sum() < 1000 or len(np.unique(yv[m])) < 2:
        return np.nan

    a = roc_auc_score(yv[m], x[m])

    return max(a, 1 - a)