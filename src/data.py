"""Synthetic subscription-service customers."""
import numpy as np
import pandas as pd


def make_customers(n=30_000, seed=11):
    rng = np.random.default_rng(seed)
    tenure = rng.exponential(18, n).round().clip(1, 72)
    plan = rng.choice(["basic", "standard", "premium"], n, p=[0.45, 0.35, 0.2])
    monthly = np.select([plan == "basic", plan == "standard"], [15, 25], 40) + rng.normal(0, 2, n)
    contract = rng.choice(["monthly", "annual"], n, p=[0.7, 0.3])
    tickets = rng.poisson(np.where(plan == "premium", 0.6, 1.0), n)
    logins = rng.gamma(2.0, 6, n)
    late_pay = rng.binomial(1, 0.12, n)

    z = (-0.6
         - 0.035 * tenure
         + np.where(contract == "monthly", 1.0, -0.8)
         + 0.28 * tickets
         - 0.05 * logins
         + 0.7 * late_pay
         + 0.012 * (monthly - 25)
         + 0.02 * np.maximum(0, 12 - logins) * (tickets > 1))   # interaction
    churn = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return pd.DataFrame(dict(tenure=tenure, plan=plan, monthly_fee=monthly.round(2),
                             contract=contract, tickets=tickets, logins=logins.round(1),
                             late_pay=late_pay, churn=churn))
