import numpy as np
import pandas as pd
import pytest

from credit_risk.features import (
    build_features,
    FEATURES,
    WHITELIST_SHA
)


def test_fico_calculation(sample_loans):

    X = build_features(sample_loans)

    assert X["fico"].iloc[0] == pytest.approx(682.0)


def test_loan_to_income(sample_loans):

    X = build_features(sample_loans)

    assert X["loan_to_income"].iloc[0] == pytest.approx(0.2)

    assert np.isnan(X["loan_to_income"].iloc[1])


def test_dti_sentinels(sample_loans):

    X = build_features(sample_loans)

    assert X["dti"].iloc[0] == pytest.approx(15.0)

    assert np.isnan(X["dti"].iloc[1])
    assert np.isnan(X["dti"].iloc[2])


def test_features_do_not_modify_input(sample_loans):

    original = sample_loans.copy(deep=True)

    build_features(sample_loans)

    pd.testing.assert_frame_equal(
        sample_loans,
        original
    )


def test_feature_whitelist(sample_loans):

    prohibited = [
        "recoveries",
        "total_pymnt",
        "total_rec_prncp",
        "total_rec_int",
        "last_pymnt_d",
        "last_credit_pull_d",
        "last_fico_range_high",
        "last_fico_range_low",
        "debt_settlement_flag",
        "loan_status",
        "int_rate",
        "grade"
    ]

    for column in prohibited:
        sample_loans[column] = 100.0

    X = build_features(sample_loans)

    assert list(X.columns) == FEATURES
    assert len(X.columns) == 57
    assert WHITELIST_SHA == "ca950881a399"

    assert not set(prohibited).intersection(X.columns)