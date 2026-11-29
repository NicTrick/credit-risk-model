
import time
import logging

import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression

from credit_risk.model import fit

logger = logging.getLogger(__name__)


def calibrate(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray, seed: int, n_jobs: int):
    # Train exclusively on the training vintages.
    t0 = time.time()

    model = fit(X[tr], y[tr], seed=seed, n_jobs=n_jobs)

    fit_s = time.time() - t0

    # Generate raw probabilities for every loan.
    p_raw = model.predict_proba(X)[:, 1]

    # Fit the calibrator exclusively on validation predictions.
    calib = IsotonicRegression( out_of_bounds="clip", y_min=1e-4, y_max=0.999 ).fit(p_raw[va], y[va])

    # Apply the fitted calibration to every probability.
    pd_ = calib.predict(p_raw)

    logger.info("Calibration completed using %d validation loans", int(va.sum()))

    logger.info("Model training took %.2fs", fit_s)

    return model, calib, p_raw, pd_, fit_s
