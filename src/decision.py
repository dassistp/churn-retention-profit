"""Turn churn probabilities into a retention-campaign decision."""
import numpy as np


def campaign_profit(y_true, p, threshold, fee, months_kept=12, offer_cost=20.0,
                    contact_cost=12.0, save_rate=0.25, margin=0.6):
    """Profit of contacting everyone with p >= threshold.

    A contacted churner is saved with probability `save_rate` and is then worth
    `margin * fee * months_kept`. Every contacted customer costs `contact_cost`,
    and every saved customer also costs the discount `offer_cost`. Contacting a
    customer who would not have churned is pure cost.
    """
    y_true, p, fee = map(np.asarray, (y_true, p, fee))
    sel = p >= threshold
    saved_value = (y_true[sel] * save_rate * (margin * fee[sel] * months_kept - offer_cost)).sum()
    return saved_value - contact_cost * sel.sum()


def profit_curve(y_true, p, fee, thresholds=None, **kw):
    thresholds = np.linspace(0.02, 0.95, 94) if thresholds is None else thresholds
    return thresholds, np.array([campaign_profit(y_true, p, t, fee, **kw) for t in thresholds])
