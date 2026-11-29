import pandas as pd
import pytest

from credit_risk.decide import loan_profit


def test_loan_profit():

    d = pd.DataFrame({
        "bad": [0],
        "mob_last": [12],
        "funded_amnt": [10000.0],
        "total_pymnt": [11000.0]
    })

    result = loan_profit(
        d,
        chargeoff_lag_m=5,
        cost_of_funds=0.04,
        servicing_fee=0.01
    )

    assert result[0] == pytest.approx(690.0)