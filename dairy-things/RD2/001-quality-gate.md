# ADR 005: Quality Gate Metric and Threshold

## Status

Accepted

## Context

Three metrics were evaluated on the frozen holdout using a majority-class
baseline and 95% bootstrap confidence intervals from 1,000 resamples.

| Metric | Model | Baseline | 95% Bootstrap CI |
|---|---:|---:|---|
| Accuracy | 0.852856 | 0.852912 | [0.851026, 0.854638] |
| Recall | 0.004819 | 0.000000 | [0.004053, 0.005730] |
| ROC-AUC | 0.697190 | 0.500000 | [0.694214, 0.700541] |

## Decision

Use ROC-AUC with a minimum threshold of 0.69 as the quality gate.

## Rationale

Accuracy was rejected because the majority-class baseline achieved slightly
better accuracy than the model due to class imbalance.

Recall was rejected because the model identified fewer than 1% of bad loans
at the classification cutoff of 0.5.

ROC-AUC was chosen because it measures the model's ability to distinguish
between good and bad loans independently of a specific classification cutoff.

The threshold of 0.69 was selected slightly below the lower bootstrap
confidence bound of 0.694214, allowing a small tolerance for variation while
requiring subsequent models to maintain performance close to the current
model or better.

## Consequences

Models scoring below 0.69 will fail the CI quality gate. This prevents
substantial deterioration relative to the current model, although it does
not guarantee improvements over every previous model version.