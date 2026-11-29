import pandas as pd
import pytest

from credit_risk.data import validate_columns


def test_missing_columns():

    d = pd.DataFrame({
        "loan_status": ["Fully Paid"]
    })

    with pytest.raises(ValueError, match="Missing columns"):

        validate_columns(
            d,
            ["loan_status", "issue_d"]
        )