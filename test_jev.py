"""python test_jev.py  (needs no network or key)"""
import io, json, tempfile, urllib.error, urllib.request
from pathlib import Path
import jev, live
from model import GoalModel
from test_live import Fake

MODEL = {"1": .23, "X": .29, "2": .48, "over_2.5": .49, "btts": .68}
ODDS = [1.6, 4.0, 5.5, 1.8, 2.0]

class FakeJev:
    def __init__(self, fail=False): self.sent, self.fail = [], fail
    def ask(self, state, questions):
        if self.fail: raise jev.JevError("down")
        self.sent.append((state, questions))
        a = {"result": {"probabilities": {"home_win": .2, "draw": .3, "away_win": .5}}, "over": {"noul": .4}, "btts": {"noul": .6}, "pick": {"choice": "away_win"}}
        return {k: a[k] for k in questions}

def test_only_open_markets_are_asked():
    assert set(jev.build_questions(0, 1)) == {"result", "over", "btts"}
    q = jev.build_questions(2, 1, True)
    assert set(q) == {"result", "pick"} and set(q["pick"]["criteria"]) == {"home_win", "draw", "away_win", "pass"}
    out, _ = jev.read_answers(FakeJev().ask({}, q), 2, 1)
    assert out["over_2.5"] == 1 and out["btts"] == 1

def test_model_is_hidden_from_jev_alone():
    c = FakeJev(); d = jev.decide(c, ODDS, 45, 0, 1, MODEL, (0, 1))
    assert "statistical_model_probabilities" not in c.sent[0][0] and "statistical_model_probabilities" in c.sent[1][0]
    assert d["pick"] == "away_win" and d["alone"]["2"] == .5 and c.sent[0][0]["red_cards"] == {"home": 0, "away": 1}

def test_picks():
    assert jev.model_pick(MODEL, 0, 1) == "both_score"
    assert jev.pick_hit("under_2.5", 1, 1) and not jev.pick_hit("not_both_score", 1, 1) and jev.pick_hit("away_win", 0, 1)

def test_retry_and_errors():
    old, slept = (urllib.request.urlopen, jev.time.sleep), []
    def reply(codes):
        def f(*a, **k):
            c = codes.pop(0)
            if c != 200: raise urllib.error.HTTPError("", c, "", {}, io.BytesIO(b"{}"))
            return io.BytesIO(json.dumps({"answers": {"x": 1}, "usage": {"input_tokens": 7}}).encode())
        return f
    try:
        jev.time.sleep = slept.append
        urllib.request.urlopen = reply([429, 529, 200])
        c = jev.Jev("test"); assert c.ask({}, {}) == {"x": 1} and c.tokens == 7 and len(slept) == 2
        urllib.request.urlopen = reply([401])
        try: c.ask({}, {}); assert False
        except jev.JevError as e: assert "401" in str(e)
        try: jev.read_answers({"result": {}}, 0, 0); assert False
        except jev.JevError: pass
    finally:
        urllib.request.urlopen, jev.time.sleep = old

def test_live_pipeline():
    goal = GoalModel.load()
    with tempfile.TemporaryDirectory() as t:
        live.DATA = Path(t); api = Fake()
        rows, _ = live.tick(api, goal, decider=FakeJev())
        assert rows[1]["red_cards"] == 1 and all(r["jev"]["pick"] == "away_win" for r in rows)
        live.show(rows, 0, None)
        rows, _ = live.tick(api, goal, decider=FakeJev(fail=True))
        assert all(r["jev"] is None and r["prediction"] for r in rows)
        live.settle(api)

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
