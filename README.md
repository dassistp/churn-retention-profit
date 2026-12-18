# Churn model and retention-campaign profit

Predicting which subscribers will cancel is the easy half. The harder question is who to contact, because every call costs money and contacting someone who was never going to leave is wasted. This project builds the churn model and then picks the contact threshold that maximizes campaign profit, instead of defaulting to 0.5.

## Data

Synthetic: 30,000 subscribers (plan, fee, contract type, tenure, support tickets, logins, late payments) with a 31.6% churn rate, generated from a known mechanism that includes one interaction (low usage matters mostly for customers with several tickets).

## Campaign economics (assumptions, all in `src/decision.py`)

- Contact cost: 12 per customer
- A contacted churner is saved with probability 25%
- A saved customer is worth 60% margin x monthly fee x 12 months, minus a 20 discount

With these numbers the break-even churn probability is roughly 30%: below that, a call costs more than it earns in expectation.

## Results

Models, on a 30% hold-out:

| Model               |   AUC | Brier |
|---------------------|------:|------:|
| Logistic regression | 0.758 | 0.178 |
| Gradient boosting   | 0.752 | 0.180 |

The linear model is slightly ahead. The generator is mostly linear, and the one interaction is too weak to repay the extra flexibility of boosting, so I kept both in to show the comparison instead of assuming the fancier model wins. Campaign decisions use the gradient boosting probabilities.

Campaign profit on the 9,000 held-out customers:

| Strategy                         | Contacts | Profit |
|----------------------------------|---------:|-------:|
| Contact nobody                   |        0 |      0 |
| Contact everybody                |    9,000 |    600 |
| Threshold 0.50                   |    1,878 |  19,993 |
| Profit-optimal threshold (0.34)  |    4,053 |  29,123 |

The 0.34 threshold was chosen on out-of-fold predictions from the training set and then evaluated on the test set, so the profit figure is not tuned on the data it is reported on. It lands close to the 30% break-even computed above. Using the naive 0.5 cut-off leaves about a third of the profit on the table.

![profit curve](figures/profit_curve.png)

## Layout

```
src/data.py       customer generator
src/decision.py   campaign profit function and profit curve
run.py            trains the models and compares strategies
tests/            profit arithmetic checks
```

## Run

```
pip install -r requirements.txt
python run.py
pytest
```

## Limitations

The save rate is assumed to be the same for everyone. In practice it varies by customer, and the correct target is uplift (who is persuadable), not churn probability. That would need data from a randomized pilot campaign.
