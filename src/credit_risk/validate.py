"""Session 5 data checks before fitting the model."""
import logging

import pandas as pd
import pandera.pandas as pa
from dotenv import load_dotenv

from credit_risk.config import load_config
from credit_risk.evaluate import load_loans, splits
from credit_risk.logging_setup import setup_logging

logger = logging.getLogger(__name__)

# Validate the selected fields from the wide accepted-loans table.
SCHEMA = pa.DataFrameSchema({
    "issue_d": pa.Column("datetime64[ns]", coerce=True),
    "loan_amnt": pa.Column("float32", pa.Check.gt(0)),
    "loan_status": pa.Column("category", pa.Check.isin([
        "Fully Paid", "Charged Off", "Default", "Current", "In Grace Period",
        "Late (16-30 days)", "Late (31-120 days)"
    ])),
    "bad": pa.Column("int8", pa.Check.isin([0, 1])),
    "is_open": pa.Column(bool),
}, strict=True)


def check_split(loans, config):
    train, valid, test = splits(loans, config)["holdout"]
    if not all(mask.any() for mask in (train, valid, test)):
        raise ValueError("Empty training, validation or holdout window")
    if (train & valid | train & test | valid & test).any():
        raise ValueError("Overlapping loan rows")
    holdout = loans.loc[test]
    if holdout.issue_d.min() < pd.Timestamp(config["HOLDOUT_START"]) or holdout.is_open.any():
        raise ValueError("Early or unresolved holdout loan")
    if loans.loc[train, "issue_d"].max() >= loans.loc[valid, "issue_d"].min():
        raise ValueError("Training must precede validation")
    if loans.loc[valid, "issue_d"].max() >= holdout.issue_d.min():
        raise ValueError("Validation must precede the holdout")
    logger.info("Train %d | validation %d | holdout %d", train.sum(), valid.sum(), test.sum())


def main():
    load_dotenv()
    setup_logging()
    config = load_config()
    try:
        loans = load_loans(config)
        scope = loans.issue_d < pd.Timestamp(config["TEST_END"])
        SCHEMA.validate(loans.loc[scope, list(SCHEMA.columns)], lazy=True)
        check_split(loans, config)
    except pa.errors.SchemaErrors as exc:
        logger.error("Validation failed: %s", exc.failure_cases.head(10))
        raise SystemExit(1) from exc
    except (ValueError, KeyError, FileNotFoundError) as exc:
        logger.error("Validation failed: %s", exc)
        raise SystemExit(1) from exc
    logger.info("Validation passed for %d loans", scope.sum())


if __name__ == "__main__":
    main()
