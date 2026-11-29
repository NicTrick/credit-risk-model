import numpy as np
import pandas as pd
import pytest

from credit_risk.features import FEAT_NUM, FEAT_CAT


@pytest.fixture
def sample_loans():

    data = {
        c: [1.0, 2.0, 3.0]
        for c in FEAT_NUM
    }

    for c in FEAT_CAT:
        data[c] = ["example", "example", "example"]

    data.update({
        "loan_amnt": [10000.0, 20000.0, 5000.0],
        "annual_inc": [50000.0, 0.0, 25000.0],
        "dti": [15.0, 999.0, -1.0],

        "fico_range_low": [680, 700, 720],
        "fico_range_high": [684, 704, 724],

        "issue_d": pd.to_datetime([ "2014-01-01", "2014-01-01", "2014-01-01" ]),

        "earliest_cr_line": pd.to_datetime([ "2004-01-01", "2009-01-01", "2010-01-01" ])
    })

    return pd.DataFrame(data)


@pytest.fixture
def sample_training_data():

    rng = np.random.default_rng(0)

    X = pd.DataFrame({
        "loan_amnt": rng.uniform(1000, 30000, 1000),
        "annual_inc": rng.uniform(20000, 100000, 1000),
        "fico": rng.uniform(600, 800, 1000)
    })

    y = (X["fico"] < 700).astype(int).values

    return X, y