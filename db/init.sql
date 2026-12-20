-- Runs once, when the database is first created.
CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    loan_amnt DOUBLE PRECISION NOT NULL,
    probability DOUBLE PRECISION NOT NULL,
    pd_cutoff DOUBLE PRECISION NOT NULL,
    decision TEXT NOT NULL,
    model_version TEXT NOT NULL
);

CREATE DATABASE mlflow;