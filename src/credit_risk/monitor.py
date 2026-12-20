import numpy as np
import pandas as pd

# Vintage table: three ways to read the default rate of a quarter's loans, by term
def vintage_table(d):
    g = d.groupby("vintage", observed=True)
    t = pd.DataFrame({"loans": g.size(), "open_at_snapshot": g["is_open"].mean(),
                      "bad_open_as_good": g.bad.mean()})                       # naive A: open loans count as good
    t["bad_resolved_only"] = d[~d.is_open].groupby("vintage", observed=True).bad.mean()   # naive B: drop open loans
    return t

def psi_ref(ref, bins=10):
    """Decile edges and shares of the reference (training vintages), computed once."""
    ref = ref[~np.isnan(ref)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges, np.histogram(ref, edges)[0] / len(ref) + 1e-6

def psi(ref, cur):
    edges, r = ref
    cur = cur[~np.isnan(cur)]
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))

def psi_cat(ref, cur):
    r = pd.Series(ref).value_counts(normalize=True)
    c = pd.Series(cur).value_counts(normalize=True)
    r, c = r.align(c, fill_value=0)
    r, c = r + 1e-6, c + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))

def slice_table(g):
    return pd.Series({"loans": len(g), "approved": g.approve.mean(), "default if approved": g.y[g.approve].mean(),
                      "good loans declined": (~g.approve[g.y == 0]).mean(), "predicted ÷ realised": g.pd.mean() / g.y.mean()})