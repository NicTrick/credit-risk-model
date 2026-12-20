import numpy as np
import pandas as pd
import pytest

from credit_risk.config import load_config
from credit_risk.evaluate import fingerprint, splits


def test_windows():
    dates = ["2013-01-01"] * 10 + ["2015-01-01", "2015-06-01", "2015-07-01",
                                  "2015-12-01", "2015-12-01", "2016-01-01"]
    loans = pd.DataFrame({"issue_d": pd.to_datetime(dates), "is_open": False})
    loans.loc[14, "is_open"] = True
    config = load_config()
    windows = splits(loans, config)
    tr, va, te = windows["holdout"]
    rt, rv, re = windows["random"]
    assert np.flatnonzero(te).tolist() == [12, 13]
    assert np.flatnonzero(va).tolist() == [10, 11]
    assert np.array_equal(rv, va)
    assert re.sum() == 2 and not (rt & re).any()
    assert np.array_equal(rt | re, tr)
    assert np.array_equal(re, splits(loans, config)["random"][2])
    with pytest.raises(ValueError):
        splits(loans, dict(config, HOLDOUT_START="2015-06-01"))


def test_fingerprint_includes_only_held_out_features_and_labels():
    X = pd.DataFrame({"fico": [600, 700]})
    y = np.array([0, 1], dtype="int8")
    mask = np.array([False, True])
    digest = fingerprint(X, y, mask)
    assert len(digest) == 64
    X.loc[0, "fico"] += 1
    assert fingerprint(X, y, mask) == digest
    y[1] = 0
    assert fingerprint(X, y, mask) != digest
    y[1] = 1
    X.loc[1, "fico"] += 1
    assert fingerprint(X, y, mask) != digest
