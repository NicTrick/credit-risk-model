import logging 
from pathlib import Path

import joblib
import lightgbm as lgb

from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

LGB_PARAMS = dict(n_estimators=150, learning_rate=0.08, num_leaves=31, max_bin=63, min_child_samples=300, subsample=0.7,
                  subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, verbose=-1)


def fit(Xf, yf, seed, n_jobs, params=None):
    model_params = {**LGB_PARAMS, "random_state": seed, "n_jobs": n_jobs}

    if params is not None:
        model_params.update(params)

    logger.info("Training LightGBM on %d samples with %d features", Xf.shape[0], Xf.shape[1])

    model = lgb.LGBMClassifier(**model_params).fit(Xf, yf)

    logger.info("LightGBM training completed")

    return model


def scores(yt, p):
    auc = roc_auc_score(yt, p)

    return {
        "AUC": auc,
        "Gini": 2 * auc - 1,
        "predicted ÷ realised": p.mean() / yt.mean()
    }


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    logger.info("Model saved in %s", path)