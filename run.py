import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import make_customers
from decision import campaign_profit, profit_curve

df = make_customers()
X, y = df.drop(columns="churn"), df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
cat, num = ["plan", "contract"], ["tenure", "monthly_fee", "tickets", "logins", "late_pay"]

logit = make_pipeline(ColumnTransformer([("c", OneHotEncoder(), cat), ("n", StandardScaler(), num)]),
                      LogisticRegression(max_iter=1000))
gbm = make_pipeline(ColumnTransformer([("c", OneHotEncoder(), cat), ("n", "passthrough", num)]),
                    HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=0))

print(f"churn rate {y.mean():.1%}\n")
probs = {}
for name, m in [("Logistic regression", logit), ("Gradient boosting", gbm)]:
    m.fit(X_tr, y_tr)
    probs[name] = m.predict_proba(X_te)[:, 1]
    print(f"{name:<20} AUC {roc_auc_score(y_te, probs[name]):.3f}  Brier {brier_score_loss(y_te, probs[name]):.4f}")

fee = X_te["monthly_fee"].values
p = probs["Gradient boosting"]
# pick the threshold on out-of-fold predictions from the training set, not on the test set
oof = cross_val_predict(gbm, X_tr, y_tr, cv=5, method="predict_proba")[:, 1]
th, pr = profit_curve(y_tr, oof, X_tr["monthly_fee"].values)
best = th[pr.argmax()]
n = len(y_te)

print("\nCampaign on the 9,000-customer test set (assumed economics, see decision.py):")
options = {"Contact nobody": 1.01, "Contact everybody": 0.0, "Threshold 0.50": 0.5,
           f"Profit-optimal ({best:.2f})": best}
for k, t in options.items():
    prof = campaign_profit(y_te, p, t, fee)
    print(f"  {k:<26} contacts {int((p >= t).sum()):>5}   profit {prof:>9,.0f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(th, pr)
ax.axvline(best, color="k", ls="--", lw=0.8)
ax.set_xlabel("contact customers with churn probability above"); ax.set_ylabel("campaign profit")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/profit_curve.png", dpi=130)
