"""python test_decision.py  (needs no network or key)"""
import decision, jev

P = {"1": .72, "X": .20, "2": .08, "over_2.5": .40, "btts": .35}

def test_picks_the_most_likely_open_call():
    assert decision.decide(P, 1, 0, .68) == {"pick": "home_win", "p": .72}

def test_passes_below_the_threshold():
    assert decision.decide(P, 1, 0, .75) is None

def test_near_certain_outcomes_are_skipped():
    p = P | {"1": .97, "X": .02, "2": .01}
    assert decision.decide(p, 1, 0, .60)["pick"] == "not_both_score"
    assert decision.decide(p | {"over_2.5": .01, "btts": .01}, 1, 0, .60) is None

def test_decided_markets_are_never_called():
    assert decision.open_picks(2, 1) == ["home_win", "draw", "away_win"]
    assert decision.decide(P | {"over_2.5": 1.0, "btts": 1.0, "1": .5}, 2, 1, .60) is None

def test_hits():
    want = {(2, 1): {"home_win", "over_2.5", "both_score"}, (0, 0): {"draw", "under_2.5", "not_both_score"}, (0, 3): {"away_win", "over_2.5", "not_both_score"}}
    for score, right in want.items():
        assert {k for k in decision.PICKS if decision.pick_hit(k, *score)} == right

def test_saved_threshold_and_jev_share_the_rule():
    assert .5 <= decision.threshold() < decision.CAP
    assert jev.PICKS is decision.PICKS and jev.model_pick(P, 1, 0) == "home_win"

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
