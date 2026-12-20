
import time
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import duckdb

logger = logging.getLogger(__name__)

ACCEPTED, REJECTED = "accepted_2007_to_2018Q4.csv.gz", "rejected_2007_to_2018Q4.csv.gz"
# Columns read from the accepted file. Everything else is never read: the loan id, member id and listing URL
# (identifiers), the borrower's job title, loan title and description (free text written by real people), and the
# 3-digit zip code (a quasi-identifier).
APP_NUM = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
           "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal",
           "revol_util", "total_acc", "annual_inc_joint", "dti_joint", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
           "total_rev_hi_lim", "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy", "bc_util",
           "chargeoff_within_12_mths", "collections_12_mths_ex_med", "delinq_amnt", "mo_sin_old_il_acct",
           "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc", "mths_since_recent_bc",
           "mths_since_recent_inq", "mths_since_last_major_derog", "num_accts_ever_120_pd", "num_actv_bc_tl",
           "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl", "num_rev_accts",
           "num_rev_tl_bal_gt_0", "num_sats", "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq",
           "percent_bc_gt_75", "pub_rec_bankruptcies", "tax_liens", "tot_hi_cred_lim", "total_bal_ex_mort",
           "total_bc_limit", "total_il_high_credit_limit", "open_acc_6m", "il_util", "all_util", "inq_last_12m", "inq_fi",
           "policy_code"]
APP_CAT = ["term", "grade", "sub_grade", "emp_length", "home_ownership", "verification_status", "purpose", "addr_state",
           "initial_list_status", "application_type"]
POST_NUM = ["funded_amnt", "funded_amnt_inv", "out_prncp", "total_pymnt", "total_rec_prncp", "total_rec_int",
            "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_amnt", "last_fico_range_high",
            "last_fico_range_low"]
POST_CAT = ["loan_status", "pymnt_plan", "hardship_flag", "debt_settlement_flag"]
DATES = ["issue_d", "earliest_cr_line", "last_pymnt_d", "next_pymnt_d", "last_credit_pull_d"]
OPEN_STATUSES = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)"]

def get_raw(filename: str, raw: Path, kaggle_handle: str) -> Path:
    local = raw / filename

    if local.exists():
        logger.debug("Using local dataset: %s", local)
        return local
    
    import kagglehub

    logger.info("Retrieving dataset from Kaggle: %s", filename)

    return Path(kagglehub.dataset_download(kaggle_handle, path=filename))

def month(s: pd.Series) -> pd.Series:
    """'Dec-2015' → 2015-12-01, parsing each distinct string once."""
    u = pd.Series(s.unique())
    return s.map(dict(zip(u, pd.to_datetime(u, format="%b-%Y", errors="coerce"))))

def read_columns(path: Path, columns=None, rows=None) -> pd.DataFrame:
    """Read a Parquet file one column at a time (peak ≈ the result, not twice it); `rows` is an optional boolean mask."""
    pf, out = pq.ParquetFile(path), {}
    keep = None if rows is None else pa.array(rows)
    for c in columns or pf.schema_arrow.names:
        col = pf.read(columns=[c]).column(0)
        s = (col if keep is None else col.filter(keep)).to_pandas()
        out[c] = s.astype("category") if c in APP_CAT + POST_CAT else s
    return pd.DataFrame(out, copy=False)

def load_accepted(raw: Path, processed: Path, kaggle_handle: str, columns=None, rows=None) -> pd.DataFrame:
    cache = processed / "06_lending_club_accepted.parquet"

    if not cache.exists():          # stream the 1.7 GB CSV in 32 MB blocks; the whole text never sits in memory
        t = time.time()
        types = {c: pa.float32() for c in APP_NUM + POST_NUM} | {c: pa.string() for c in APP_CAT + POST_CAT + DATES}
        reader = pcsv.open_csv(get_raw(ACCEPTED, raw, kaggle_handle), read_options=pcsv.ReadOptions(block_size=1 << 25),
                               convert_options=pcsv.ConvertOptions(include_columns=list(types), column_types=types))
        tmp, writer = cache.with_suffix(".tmp"), None
        for batch in reader:
            d = batch.to_pandas()
            d = d[d.loan_amnt.notna()]                       # the 'Total amount funded in policy code …' footer rows
            for c in DATES:
                d[c] = month(d[c]).astype("datetime64[s]")
            for c in APP_CAT + POST_CAT:
                d[c] = d[c].str.strip()
            tbl = pa.Table.from_pandas(d, preserve_index=False)
            writer = writer or pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
            writer.write_table(tbl)
        writer.close()
        tmp.replace(cache)
        logger.info("accepted: streamed + cached in %.0fs", time.time()-t)
    return read_columns(cache, columns, rows)

def load_rejected(raw: Path, processed: Path, kaggle_handle: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact monthly counts of rejected applications plus a deterministic 1-in-50 sample, both via DuckDB."""
    cache = processed / "06_lending_club_rejected_sample.parquet"
    cache_m = processed / "06_lending_club_rejected_monthly.parquet"
    
    if not (cache.exists() and cache_m.exists()):
        t = time.time()
        con = duckdb.connect()
        con.execute("SET memory_limit='1GB'; SET threads=2; SET enable_progress_bar=false;")
        src = "read_csv('{}', header=true, all_varchar=true)".format(str(get_raw(REJECTED, raw, kaggle_handle)).replace("'", "''"))
        con.execute(f"""SELECT date_trunc('month', CAST("Application Date" AS DATE)) AS month, count(*) AS rejected
                        FROM {src} GROUP BY 1 ORDER BY 1""").df().to_parquet(cache_m)
        con.execute(f"""SELECT CAST("Application Date" AS DATE) AS app_date, CAST("Amount Requested" AS FLOAT) AS amount,
                               CAST("Risk_Score" AS FLOAT) AS risk_score,
                               TRY_CAST(REPLACE("Debt-To-Income Ratio", '%', '') AS FLOAT) AS dti,
                               "State" AS state, "Employment Length" AS emp_length
                        FROM {src}
                        WHERE hash("Application Date" || "Amount Requested" || coalesce("Zip Code", '')) % 50 = 0
                     """).df().to_parquet(cache)           # zip code is used only inside the hash, never stored
        logger.info("rejected: counted, sampled + cached in %.0fs", time.time()-t)
    return pd.read_parquet(cache), pd.read_parquet(cache_m)

def mi(s):
    return s.dt.year * 12 + s.dt.month - 1                # month index of a date column

def add_outcomes(d: pd.DataFrame, epd_months: int) -> pd.DataFrame:
    """The label, and the two clocks every loan carries. Outcome columns: never features."""
    d = d.copy()

    status = d.loan_status.astype(str)
    d["bad"] = (status.str.contains("Charged Off") | (status == "Default")).astype("int8")    # charged off or in default
    d["is_open"] = status.isin(OPEN_STATUSES)                                                   # outcome still unknown
    d["mob_last"] = (mi(d.last_pymnt_d) - mi(d.issue_d)).fillna(0).astype("int16")             # months on book at last payment
    d["epd"] = (((d.bad == 1) | (status == "Late (31-120 days)")) & (d.mob_last <= epd_months)).astype("int8")
    d["vintage"] = d.issue_d.dt.to_period("Q")

    logger.info("Generated outcome labels for %d loans", len(d))
    return d

def validate_columns(d: pd.DataFrame, required_columns):
    missing = set(required_columns) - set(d.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")