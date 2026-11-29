import os
import yaml
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

def load_config(path=None):
    path = path or os.environ.get("CONFIG_PATH", "config/config.yaml")
    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Config loaded from %s", path)
    return config

def get_data_paths(data_dir):
    data_dir = Path(data_dir)

    raw = data_dir / "raw" / "lending_club"
    processed = data_dir / "processed"

    return raw, processed


def init_directories(raw, processed):
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
