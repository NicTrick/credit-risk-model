from prometheus_client import Counter, Histogram


PREDICTIONS = Counter(
    "predictions",
    "Number of predictions served",
)

LATENCY = Histogram(
    "prediction_latency_seconds",
    "Time taken to answer a prediction request",
)

INPUTS = Histogram(
    "prediction_input",
    "Input values received (loan amount in dollars)",
    buckets=[
        1000, 2500, 5000, 7500, 10000,
        12500, 15000, 17500, 20000,
        25000, 30000, 35000, 40000
    ],
)