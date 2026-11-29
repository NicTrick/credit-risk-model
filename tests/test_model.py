import numpy as np

from credit_risk.model import fit


def test_training_smoke_and_determinism(sample_training_data):

    X, y = sample_training_data

    a = fit(
        X, y,
        seed=3217,
        n_jobs=1
    ).predict_proba(X)[:, 1]

    b = fit(
        X, y,
        seed=3217,
        n_jobs=1
    ).predict_proba(X)[:, 1]

    assert len(a) == len(X)

    assert np.all((a >= 0) & (a <= 1))

    np.testing.assert_allclose(a, b)