# Credit risk model | Version 2

**MLflow model** `credit_risk` · **Training run** `3b189e6280da49549719e067f62948e9`

## Intended use

This academic prototype estimates the probability of default or charge-off for 36-month Lending Club loans. Credit analysts can use it to compare historical lending decisions. The simulated policy approves loans with predicted risk up to approximately 24.9%. No real lending decision should rely on this prototype alone.

## Data

The model uses LightGBM with isotonic calibration and 57 application-time features. It was trained on 262,992 loans issued in 2013–2014 and calibrated on 120,791 loans issued in January–June 2015. The frozen holdout contains 162,236 resolved loans issued in July–December 2015. The data snapshot is 1 April 2019.

## Metrics

Holdout ROC-AUC was **0.6972**, above the **0.69** release threshold and the constant-score baseline of 0.50. The model ranked the defaulting loan as riskier in about 70% of randomly paired defaulting and non-defaulting loans, counting ties as half credit. Predicted defaults totalled 98.84% of observed defaults, a slight underestimate.

## Limitations

Only funded loans have observable repayment outcomes. Performance on rejected applicants and 60-month loans is unknown. A high score could exclude a borrower who would repay. A low score could still lead to a loss. Aggregate results do not establish fairness across borrower groups.

Incorrectly approving high-risk applicants may increase financial losses, while incorrectly rejecting creditworthy applicants may reduce revenue and customer acquisition. Management should therefore consider both risks when determining an acceptable lending threshold.

## Monitoring

Each quarter, compare FICO, debt-to-income ratio and loan purpose with the 2013–2014 training distributions. Investigate any population stability index (PSI) above 0.10. Check data quality and changes in lending policy. FICO PSI peaked at 0.182 in 2018 Q1, when too few outcomes were available to assess performance.

Calculate ROC-AUC on resolved loans only when over 99% of the quarter has resolved. Start a retraining comparison if two consecutive calendar quarters both qualify and score below 0.69. Only two quarters qualified in this snapshot, and both passed. The trigger remains unvalidated.

## Rollback

Only the project owner may move the `champion` alias. If version 2 produces faulty predictions or fails to load, confirm version 1 is the last working version. With the API and registry running, execute from the repository root:

```bash
cr-registry show
make champion V=1
curl -fsS http://localhost:8888/ready
```

The Makefile moves the alias and restarts the API. Retry the readiness check while the model loads. Confirm `ready` is true and `model_version` is `credit_risk/1` before resuming use. Record the reason and both version numbers.
