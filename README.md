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


## Run the API locally

Start the API:

```bash
uvicorn credit_risk.api:app --port 8888
```

Check that the API is running:

```bash
curl localhost:8888/health
```

The interactive API documentation and `/predict` endpoint can be accessed at http://localhost:8888/docs.

### Request a prediction

Send an example loan application to the `/predict` endpoint:

```bash
curl -X POST http://localhost:8888/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 10000,
    "annual_inc": 60000,
    "dti": 15.0,
    "fico_range_low": 700,
    "fico_range_high": 704,
    "issue_d": "2015-08-01",
    "earliest_cr_line": "2005-01-01",
    "inq_last_6mths": 1,
    "delinq_2yrs": 0,
    "mths_since_last_delinq": null,
    "mths_since_last_record": null,
    "open_acc": 10,
    "pub_rec": 0,
    "revol_bal": 5000,
    "revol_util": 30.0,
    "total_acc": 20,
    "acc_now_delinq": 0,
    "tot_coll_amt": 0,
    "tot_cur_bal": 25000,
    "total_rev_hi_lim": 20000,
    "acc_open_past_24mths": 3,
    "avg_cur_bal": 2500,
    "bc_open_to_buy": 10000,
    "bc_util": 25.0,
    "chargeoff_within_12_mths": 0,
    "collections_12_mths_ex_med": 0,
    "delinq_amnt": 0,
    "mo_sin_old_il_acct": 100,
    "mo_sin_old_rev_tl_op": 120,
    "mo_sin_rcnt_rev_tl_op": 12,
    "mo_sin_rcnt_tl": 6,
    "mort_acc": 1,
    "mths_since_recent_bc": 12,
    "mths_since_recent_inq": 4,
    "mths_since_last_major_derog": null,
    "num_accts_ever_120_pd": 0,
    "num_actv_bc_tl": 3,
    "num_actv_rev_tl": 5,
    "num_bc_sats": 4,
    "num_bc_tl": 6,
    "num_il_tl": 4,
    "num_op_rev_tl": 7,
    "num_rev_accts": 12,
    "num_rev_tl_bal_gt_0": 5,
    "num_sats": 10,
    "num_tl_90g_dpd_24m": 0,
    "num_tl_op_past_12m": 2,
    "pct_tl_nvr_dlq": 100,
    "percent_bc_gt_75": 0,
    "pub_rec_bankruptcies": 0,
    "tax_liens": 0,
    "tot_hi_cred_lim": 50000,
    "total_bal_ex_mort": 15000,
    "total_bc_limit": 15000,
    "total_il_high_credit_limit": 20000,
    "emp_length": "10+ years",
    "home_ownership": "RENT",
    "purpose": "debt_consolidation"
  }'
```

The API returns the calibrated probability of default, the PD cut-off and the resulting approval or decline predict.

## Docker

### Build the image

```bash
docker build -t credit-risk:0.1 .
```

The image installs the pinned dependencies, copies the project and data, and trains the model during the build.

### Run the container

```bash
docker run -d --name credit-risk-api -p 8888:8888 credit-risk:0.1
```

### Check the API

```bash
docker ps
curl localhost:8888/health
```

Predictions can be requested through http://localhost:8888/docs.

### View logs

```bash
docker logs credit-risk-api
```

### Stop and remove the container

```bash
docker stop credit-risk-api
docker rm credit-risk-api
```

## Training-serving consistency

Both the training pipeline and the API use the same
`build_features()` function to prevent training-serving skew.

To verify this, a script is provided which reproducibly selects
10 loans from the test vintage and compares the predictions
generated locally with those returned by the containerised API.

### Run the verification

Ensure that the local virtual environment is activated,
the model has been trained locally, and the Docker container
is running on port 8888.

From the project root, run:

```bash
python3 -u dairy-things/verify_serving.py 2>&1 | tee dairy-things/serving_verification.txt
```

The script compares:

- Calibrated probability of default.
- Probability of default cut-off.
- Approval or decline decision.

Numerical comparisons use an absolute tolerance of 1e-8.

If all checks pass, the script outputs:

```text
All training-serving consistency checks passed.
```

The verification results are saved in
`dairy-things/serving_verification.txt` for reproducibility
and reflective diary evidence.

## Docker Compose

### Configuration

Ensure that the `.env` file contains a database password:

```dotenv
DB_PASSWORD=your_password_here
```

### Build and start the services

```bash
docker compose up -d --build
```

Check that all services are running:

```bash
docker compose ps
curl localhost:8888/health
```

### Check stored predictions

View the latest 10 predictions and their model versions:

```bash
docker compose exec db psql -U credit_risk -d credit_risk -c "SELECT * FROM predictions ORDER BY id DESC LIMIT 10;"
```

Check the total number of stored predictions:

```bash
docker compose exec db psql -U credit_risk -d credit_risk -c "SELECT count(*) FROM predictions;"
```

### Stop the services

```bash
docker compose down
```

Stored predictions persist between container restarts through
the named database volume.

## Monitoring

### Access the monitoring services

- Grafana: http://localhost:3000
- Prometheus: http://localhost:9090
- API metrics: http://localhost:8888/metrics

The dashboard monitors prediction throughput, latency and
the distribution of requested loan amounts.

### Generate realistic traffic

Ensure that the Compose services are running and the local
virtual environment is activated.

Run a quick traffic test:

```bash
python3 -u monitoring/traffic.py --rate 2 --duration 10
```

Run the realistic load test and save the results:

```bash
python3 -u monitoring/traffic.py --rate 5 --duration 60 2>&1 | tee dairy-things/traffic_results.txt
```

This submits 300 loan applications at a target rate of five
requests per second over one minute.

Applications are reproducibly sampled from the test vintage
using the configured random seed.

The script records successful and failed requests, throughput,
mean latency, p50 latency and p95 latency.

The Grafana dashboard displays server-side metrics, while the
traffic script measures end-to-end HTTP latency.

## Entry 2, objective 1 — Session 5 split comparison

From the repository root in the project environment, with the same accepted-loan
cache or Kaggle access used by cr-train, run

```bash
python -m pip install -e .
cr-gate --split both
```

Use `cr-gate --split random` or `cr-gate --split holdout` for one run.
The command leaves the serving model untouched. See `dairy-things/RD2/task1-splits.txt` for the recorded output.

- Random uses Session 5's seeded 20% draw from 2013–2014, fitting on the remaining 80%.
- Forward uses the full 2013–2014 training window and tests on closed 36-month loans issued from 2015-07-01 inclusive to 2016-01-01 exclusive.
- Both reuse Part B's January–June 2015 isotonic calibration, including the single January loan still marked Current in the source. Calibration therefore postdates the random test rows. The comparison also changes training size, so the gap cannot isolate time drift.
- The holdout is reconstructed from the accepted-loans data. Before either fit, the command verifies the full SHA-256 of the ordered pandas row hashes of the 57 features plus bad, excluding the index, as in the original notebook. A mismatch stops scoring. Check the source, row order, dtypes and preprocessing before considering any change to the stored digest.

## Entry 2, objective 2 — The pipeline

From the repository root with a Python 3.12 virtual environment activated,
run `make install`, then `make ci`. To initialise a missing local environment
file, use `cp -n env.example .env`. Keep your existing data path if configured.

| Target | Session 5 | Purpose |
| --- | --- | --- |
| make install | 3.2 | Install pinned dependencies and the editable package |
| make lint | 3.2 | Check src and tests with Ruff |
| make test | 3.2 | Run pytest |
| make validate | 4.1 | Check selected loan fields with Pandera and verify disjoint, ordered windows |
| make gate | 4.2 | Verify the fingerprint, fit and calibrate the given model and require AUC at least GATE_MIN_AUC |
| make ci | 3.2 | Run lint, test, validate and gate in order, stopping on failure |

Use `make gate GATE_SPLIT=random` for comparison only. The default is the frozen
holdout. Use --split both for the original comparison.
The gate exits with 1 for a failed metric, 2 for a digest mismatch and 3 for
a missing data file. Make reports recipe failures with its own exit code 2.

### GitHub Actions (Session 5, section 5.1)

The ci workflow runs on pushes and pull requests. The runner downloads and
checks the public accepted-loans archive because the raw data is excluded from
Git. Local runs can use the existing Parquet cache. No model is deployed.

To demonstrate a failed gate on a separate branch, temporarily change only
GATE_MIN_AUC from 0.68 to 0.99, commit and push. Check the Actions log for
GATE FAIL. Revert that commit and push again. Check for GATE PASS and save
both run URLs for the diary. The 0.99 value is a deliberate failure test.
