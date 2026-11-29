import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def loan_profit(d: pd.DataFrame, chargeoff_lag_m: int, cost_of_funds: float, servicing_fee: float) -> np.ndarray:

    """Realised profit of a matured loan, in dollars."""

    months_out = np.where(d.bad == 1, d.mob_last + chargeoff_lag_m, d.mob_last).clip(1, 36)

    funding = (cost_of_funds * 0.5 * d.funded_amnt * months_out / 12)

    return (d.total_pymnt - d.funded_amnt - funding - servicing_fee * d.total_pymnt).values


def cutoff_curve(mask: np.ndarray, pd_: np.ndarray, profit: np.ndarray, y: np.ndarray) -> pd.DataFrame:

    o = np.argsort(pd_[mask])

    return pd.DataFrame({
        "pd": pd_[mask][o],
        "approved_share": (
            np.arange(1, mask.sum() + 1) / mask.sum()
        ),
        "profit": np.cumsum(profit[mask][o]),
        "defaults": np.cumsum(y[mask][o])
    })


def book_summary(mask: np.ndarray, approve: np.ndarray, pd_: np.ndarray, y: np.ndarray, loans: pd.DataFrame, profit: np.ndarray, lgd: float) -> dict:

    a = mask & approve
    amount = loans.funded_amnt.values

    return {
        "loans": int(a.sum()),
        "approved share": a.sum() / mask.sum(),
        "default rate": y[a].mean(),

        "expected loss $m (PD × LGD × amount)": (pd_[a] * lgd * amount[a]).sum() / 1e6,

        "realised principal loss $m": (
            (amount - loans.total_rec_prncp.values - loans.recoveries.values) * (y == 1)
        )[a].sum() / 1e6,

        "profit $m": profit[a].sum() / 1e6
    }


def band_table(mask: np.ndarray, pd_: np.ndarray, y: np.ndarray, loans: pd.DataFrame, profit: np.ndarray, chargeoff_lag_m: int) -> pd.DataFrame:

    bands = pd.cut(pd_, [0, 0.05, 0.10, 0.15, 0.20, 0.30, 1.0], labels=["below 5 %", "5–10 %", "10–15 %", "15–20 %", "20–30 %", "30 % or more"])

    amount = loans.funded_amnt.values

    months_out = np.where(y == 1, loans.mob_last + chargeoff_lag_m, loans.mob_last).clip(1, 36)

    return pd.DataFrame({
        "band": bands[mask],
        "pd": pd_[mask],
        "y": y[mask],
        "rate": loans.int_rate.values[mask] / 100,
        "profit": profit[mask],
        "amount": amount[mask],
        "balance_years": (
            0.5 * amount[mask] * months_out[mask] / 12
        )
    }).groupby("band", observed=True).agg(loans=("y", "size"), mean_pd=("pd", "mean"), realised_default=("y", "mean"), lc_rate=("rate", "mean"), profit=("profit", "sum"), amount=("amount", "sum"), balance_years=("balance_years", "sum"))


def decide(pd_: np.ndarray, y: np.ndarray, loans: pd.DataFrame, tr: np.ndarray, va: np.ndarray, te: np.ndarray, chargeoff_lag_m: int, cost_of_funds: float, servicing_fee: float, seed: int) -> dict:

    # Calculate realised profits for matured loans.
    profit = np.full(len(loans), np.nan)

    matured = tr | va | te

    profit[matured] = loan_profit(loans[matured], chargeoff_lag_m, cost_of_funds, servicing_fee)

    # Estimate loss given default from training defaults.
    bad_tr = tr & (y == 1)

    lgd = float(1 - ((loans.total_rec_prncp + loans.recoveries) / loans.funded_amnt)[bad_tr].mean())

    # Calculate average loan lifetime from training loans.
    life_y = float(np.where(y == 1, loans.mob_last + chargeoff_lag_m, loans.mob_last)[tr].clip(1, 36).mean() / 12)

    # Select the profit-maximising validation cut-off.
    cv = cutoff_curve(va, pd_, profit, y)

    best = cv.loc[cv.profit.idxmax()]
    pd_cutoff = float(best.pd)

    # Approve loans below the selected cut-off.
    approve_model = pd_ <= pd_cutoff

    # Compare against LendingClub's incumbent sub-grade
    # at the same approval volume.
    sub = loans.sub_grade.cat.codes.values.astype(float)

    rank = np.lexsort((np.random.default_rng(seed).random(te.sum()), sub[te]))

    approve_grade = np.zeros(len(loans), dtype=bool)

    approve_grade[np.flatnonzero(te)[rank[:(te & approve_model).sum()]]] = True

    # Compare the three approval strategies.
    operating_point = pd.DataFrame({
        "approve all (LC's book)": book_summary(te, np.ones(len(loans), dtype=bool), pd_, y, loans, profit, lgd),

        f"model: PD ≤ {pd_cutoff:.1%}": book_summary(te, approve_model, pd_, y, loans, profit, lgd),

        "LC sub-grade, same volume": book_summary(te, approve_grade, pd_, y, loans, profit, lgd)
    }).T

    # Calculate validation and test pricing bands.
    pv = band_table(va, pd_, y, loans, profit, chargeoff_lag_m)

    pt = band_table(te, pd_, y, loans, profit, chargeoff_lag_m)

    # Estimate break-even rates using validation data.
    price = pt[["loans", "mean_pd", "realised_default", "lc_rate"]].copy()

    price["break-even rate (from 2015 H1)"] = (
        pv.lc_rate - pv.profit / pv.balance_years
    )

    price["realised margin, % of amount"] = (
        pt.profit / pt.amount
    )

    logger.info("Loss given default: %.3f", lgd)
    logger.info("Average loan lifetime: %.2f years", life_y)
    logger.info("Selected PD cut-off: %.3f", pd_cutoff)

    logger.info( "Validation curve optimal approval share: %.1f%%", best.approved_share * 100)
    logger.info( "Actual validation approval share: %.1f%%", approve_model[va].mean() * 100)

    return {
        "profit": profit,
        "lgd": lgd,
        "life_y": life_y,
        "pd_cutoff": pd_cutoff,
        "approve_model": approve_model,
        "approve_grade": approve_grade,
        "operating_point": operating_point,
        "validation_curve": cv,
        "test_curve": cutoff_curve(te, pd_, profit, y),
        "validation_bands": pv,
        "test_bands": pt,
        "price_table": price
    }