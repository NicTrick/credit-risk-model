# Credit risk model

Predicts the probability of default on 36-month LendingClub loans using application-time features and a calibrated LightGBM model.

## Requirements

Python 3.11 or later with the venv module. Use the same Python version as the environment used to generate `requirements.txt`. On Ubuntu:

```bash
sudo apt install python3 python3-venv
```

## Install

Run these from the project folder, the one containing `pyproject.toml`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev]"
cp env.example .env
```

## Test

```bash
pytest
```

## Train

```bash
cr-train
```

The LendingClub dataset is retrieved through KaggleHub when needed. The trained model is saved to `models/model.joblib` by default. Shared settings are in `config/config.yaml`; machine-specific settings go in `.env`.
