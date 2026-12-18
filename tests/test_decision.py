import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from decision import campaign_profit


def test_no_contacts_zero_profit():
    y, p, fee = np.array([1, 0]), np.array([0.9, 0.1]), np.array([30.0, 30.0])
    assert campaign_profit(y, p, 1.01, fee) == 0


def test_contacting_non_churners_loses_money():
    y, p, fee = np.zeros(10), np.ones(10), np.full(10, 30.0)
    assert campaign_profit(y, p, 0.5, fee) == -120


def test_saved_churner_value():
    # margin*fee*months - offer = 0.6*30*12 - 20 = 196 ; * 0.25 = 49 ; minus 12 contact
    y, p, fee = np.array([1]), np.array([0.9]), np.array([30.0])
    assert abs(campaign_profit(y, p, 0.5, fee) - 37.0) < 1e-9
