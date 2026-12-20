"""MLflow loader for the existing credit risk model and decision policy."""

import json
from pathlib import Path

import lightgbm as lgb
import skops.io as sio


class CreditRisk:
    def __init__(self, path):
        self.model = lgb.Booster(model_file=str(path / "booster.txt"))
        self.calibrator = sio.load(path / "calibrator.skops")
        policy = json.loads((path / "policy.json").read_text())
        self.features = policy["features"]
        self.pd_cutoff = policy["pd_cutoff"]

    def predict(self, X):
        return self.calibrator.predict(self.model.predict(X[self.features]))


def _load_pyfunc(data_path, **kwargs):
    return CreditRisk(Path(data_path))
