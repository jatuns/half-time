"""python test_model.py  (also works with pytest)"""
import numpy as np
from model import *

G = GoalModel.load()

def test_odds_round_trip():
    for l in ([1.6, 1.1], [0.7, 2.0], [2.4, 0.5]):
        m = score_matrix(*l)[0]
        o = [1 / m[I > J].sum(), 1 / m[I == J].sum(), 1 / m[I < J].sum(), 1 / m[I + J > 2].sum(), 1 / m[I + J < 3].sum()]
        assert np.allclose(odds_to_lambdas(*o)[0], l, rtol=.02)

def test_probabilities_are_consistent():
    for t in (0, 20, 44, 45, 70, 89):
        for s in ((0, 0), (2, 1), (0, 3)):
            m = G.live(1.6, 1.1, t, *s); p = markets(m, *s)
            assert np.isclose(m.sum(), 1) and np.isclose(p["1"] + p["X"] + p["2"], 1)
            assert all(p[f"over_{a}"] >= p[f"over_{b}"] - 1e-12 for a, b in zip(LINES, LINES[1:]))

def test_decided_market():
    assert np.isclose(markets(G.live(1.6, 1.1, 60, 2, 1), 2, 1)["over_2.5"], 1)

def test_lead_grows_with_time():
    f = lambda t: markets(G.live(1.6, 1.1, t, 1, 0), 1, 0)["1"][0]
    assert f(50) < f(70) < f(89) and f(89) > .97

def test_continuous_at_half_time():
    a, b = (markets(G.live(1.6, 1.1, t, 1, 0), 1, 0)["1"][0] for t in (44, 45))
    assert abs(a - b) < .02

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
