import json
import os

from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd

from dotenv import load_dotenv

from credit_risk.config import load_config, get_data_paths
from credit_risk.data import load_accepted, add_outcomes
from credit_risk.features import build_features, FEAT_NUM, FEAT_CAT


load_dotenv()
config = load_config()

# Load the locally trained model.
model_path = os.environ.get("MODEL_PATH", config["MODEL_PATH"])

artifact = joblib.load(model_path)

model = artifact["model"]
calibrator = artifact["calibrator"]
pd_cutoff = artifact["pd_cutoff"]

# Load the frozen test vintage.
data_dir = os.environ.get("DATASETS_TASKS_DATA", config["DATA_DIR"])

raw, processed = get_data_paths(data_dir)

book = load_accepted(
    raw, processed, config["KAGGLE_HANDLE"],
    columns=["term", "issue_d"]
)

mask = (
    (book.term == config["TERM"])
    & (book.issue_d >= pd.Timestamp(config["VALID_END"]))
    & (book.issue_d < pd.Timestamp(config["TEST_END"]))
).values

loans = load_accepted(
    raw, processed, config["KAGGLE_HANDLE"], rows=mask
)

loans = add_outcomes(loans, epd_months=config["EPD_MONTHS"])

# Select 10 resolved loans reproducibly.
sample = loans[~loans.is_open].sample(
    n=10, random_state=config["SEED"]
)

# Generate predictions using the original training pipeline.
X = build_features(sample)

p_raw = model.predict_proba(X)[:, 1]
local_pd = calibrator.predict(p_raw)

# Select the raw application fields expected by the API.
raw_features = FEAT_NUM + FEAT_CAT + [
    "fico_range_low",
    "fico_range_high",
    "issue_d",
    "earliest_cr_line"
]

# Send each unprocessed application to the containerised API.
for i in range(len(sample)):

    application = sample[raw_features].iloc[[i]]

    payload = json.loads(
        application.to_json(
            orient="records",
            date_format="iso"
        )
    )[0]

    for c in ["issue_d", "earliest_cr_line"]:
        if payload[c] is not None:
            payload[c] = payload[c][:10]

    request = Request(
        "http://localhost:8888/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urlopen(request) as response:
        result = json.load(response)

    api_pd = result["probability_of_default"]

    local_decision = (
        "approve" if local_pd[i] <= pd_cutoff else "decline"
    )

    # Compare local and served predictions.
    print(f"Loan {i + 1}")
    print(f"Local PD:   {local_pd[i]:.10f}")
    print(f"API PD:     {api_pd:.10f}")
    print(f"Difference: {abs(local_pd[i] - api_pd):.10f}")
    print(f"Decision:   {result['decision']}")

    assert np.isclose(local_pd[i], api_pd, rtol=0, atol=1e-8)
    assert np.isclose(pd_cutoff, result["pd_cutoff"], rtol=0, atol=1e-8)
    assert local_decision == result["decision"]

    print("PASS\n")

print("All training-serving consistency checks passed.")