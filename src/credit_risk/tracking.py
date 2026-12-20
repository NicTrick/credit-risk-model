import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import mlflow
import skops.io as sio

from credit_risk.config import get_data_paths
from credit_risk.model import LGB_PARAMS


LAST_RUN = "models/last_run_id"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state():
    """The commit the code came from, and whether tracked files differ from it. A run from a dirty tree
    cannot be rebuilt from its commit, so it is recorded as such, and cr-registry refuses to register it."""
    try:
        return git("rev-parse", "HEAD"), str(bool(git("status", "--porcelain", "--untracked-files=no"))).lower()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"  # outside a git repository, for example inside an image


def start(config, split, digest):
    settings = config["mlflow"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", settings["tracking_uri"]))
    mlflow.set_experiment(settings["experiment"])
    commit, dirty = git_state()
    _, processed = get_data_paths(os.getenv("DATASETS_TASKS_DATA", config["DATA_DIR"]))
    data = processed / "06_lending_club_accepted.parquet"
    with data.open("rb") as f:
        data_sha = hashlib.file_digest(f, "sha256").hexdigest()
    return mlflow.start_run(
        run_name=f"{split}-{config['TRAIN_START']}",
        tags={
            "git_commit": commit,
            "git_dirty": dirty,
            "data_path": str(data),
            "data_sha256": data_sha,
            "holdout_sha256": digest,
            "split": split,
            "gate_metric": "AUC",
            "gate_threshold": str(config["GATE_MIN_AUC"]),
        },
    )


def parameters(config, masks):
    keys = (
        "SEED",
        "N_JOBS",
        "TERM",
        "TRAIN_START",
        "TRAIN_END",
        "VALID_END",
        "HOLDOUT_START",
        "TEST_END",
        "CHARGEOFF_LAG_M",
        "COST_OF_FUNDS",
        "SERVICING_FEE",
        "EPD_MONTHS",
    )
    mlflow.log_params(
        {
            **LGB_PARAMS,
            **{k.lower(): config[k] for k in keys},
            **{k: int(m.sum()) for k, m in zip(("fitted_rows", "validation_rows", "test_rows"), masks)},
        }
    )


def record(split, result, raw, comparison, threshold, seconds):
    metrics = {**result, **comparison, "raw_AUC": raw["AUC"]}
    mlflow.log_metrics(
        {f"{split}_{k.replace(' ÷ ', '_over_').replace(' ', '_')}": float(v) for k, v in metrics.items()}
        | {"fit_seconds": seconds}
    )
    passed = split == "holdout" and result["AUC"] >= threshold
    mlflow.set_tag("gate_passed", str(passed).lower())
    print("MLflow run", mlflow.active_run().info.run_id, split, result, flush=True)


def log_bundle(artifact):
    # Keep the booster, fitted calibration and decision policy in one registered version.
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        artifact["model"].booster_.save_model(str(path / "booster.txt"))
        sio.dump(artifact["calibrator"], path / "calibrator.skops")
        (path / "policy.json").write_text(json.dumps({k: artifact[k] for k in ("features", "pd_cutoff")}))
        logged = mlflow.pyfunc.log_model(
            name="model",
            metadata={k: artifact[k] for k in ("features", "pd_cutoff")},
            loader_module="bundle",
            data_path=tmp,
            code_paths=[str(Path(__file__).with_name("bundle.py"))],
            pip_requirements=["lightgbm", "skops==0.16.0", "pandas", "scikit-learn==1.9.1"],
        )
    mlflow.set_tag("model_uri", logged.model_uri)
    Path(LAST_RUN).parent.mkdir(exist_ok=True, parents=True)
    Path(LAST_RUN).write_text(mlflow.active_run().info.run_id)
