"""python test_dashboard.py  (needs no network or key)"""
import json, tempfile, threading, urllib.error, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
import dashboard, live
from model import GoalModel

M = GoalModel.load()
KO = datetime(2026, 1, 1, 18, tzinfo=timezone.utc)

class Api:
    reserve = 5
    def __init__(self): self.left, self.calls, self.phase = 90, [], "live"
    def get(self, path, **p):
        self.calls.append((path, *p)); self.left = 90 - len(self.calls) if self.left is None else self.left - 1
        d = json.loads(Path("samples/demo.json").read_text(encoding="utf-8"))
        if path == "odds": return d["odds"].get(str(p["fixture"]), [])
        m = d["fixtures"][0]
        if self.phase == "done":
            if "live" in p: return []
            m["fixture"]["status"]["short"] = "FT"; m["score"]["fulltime"] = {"home": 1, "away": 1}
        elif "date" in p: m["fixture"]["status"]["short"] = "NS"
        return [m]

def row(**k):
    return {"match_id": 1, "league": "L", "home": "A", "away": "B", "status": "2H", "minute": 60, "score": [1, 1], "odds": [1.6, 4, 5.5, 1.8, 2.0], "red_cards": 0,
            "events": [{"minute": 20, "team": "B", "type": "Goal", "detail": "Normal Goal"}, {"minute": 50, "team": "A", "type": "Goal", "detail": "Penalty"}]} | k

def test_clock():
    at = lambda r, m: dashboard.clock(r, KO, KO + timedelta(minutes=m))
    assert at(row(), 3) == 63 and at(row(), 60) == 89 and at(row(status="1H", minute=44), 5) == 45 and at(row(status="HT", minute=45), 10) == 45

def test_goals():
    assert dashboard.goal_list(row()) == [(20, "away"), (50, "home")]
    missed = {"minute": 55, "team": "A", "type": "Goal", "detail": "Missed Penalty"}
    assert len(dashboard.goal_list(row(events=row()["events"] + [missed]))) == 2
    own = [{"minute": 10, "team": "A", "type": "Goal", "detail": "Own Goal"}]
    assert dashboard.goal_list(row(score=[0, 1], events=own)) == [(10, "away")] and dashboard.goal_list(row(score=[1, 0], events=own)) == [(10, "home")]
    assert dashboard.goal_list(row(score=[3, 1])) is None

def test_view_matches_model():
    v = dashboard.view(row(), 62, dashboard.History(M))
    assert v["series"][-1][1] == v["now"] and v["now"]["1"] == live.predict(M, row()["odds"], 62, 1, 1)["1"]
    assert len(v["series"]) == 63 + 2 and len(dashboard.view(row(score=[3, 1]), 62, dashboard.History(M))["series"]) == 1

def test_call_follows_the_shown_minute():
    h = dashboard.History(M); h.limit = .6
    v = dashboard.view(row(), 85, h)
    assert v["call"]["text"] == "The match ends in a draw" and v["call"]["p"] == v["now"]["X"]
    h.limit = .89; assert dashboard.view(row(), 62, h)["call"] is None

def test_tracker_uses_requests_only_when_needed():
    with tempfile.TemporaryDirectory() as t:
        live.DATA = Path(t); api = Api(); tr = dashboard.Tracker(api, M)
        early = KO - timedelta(hours=2)
        tr.step(early); tr.step(early + timedelta(minutes=10))
        assert len(api.calls) == 1 and len(tr.state(early)["upcoming"]) == 1  # schedule only
        assert tr.step(KO + timedelta(minutes=46)) == 180
        assert len(api.calls) == 3                                             # live + odds
        s = tr.state(KO + timedelta(minutes=48)); assert s["matches"][0]["score"] == [0, 1] and s["matches"][0]["minute"] == 45
        tr.step(KO + timedelta(minutes=49)); assert len(api.calls) == 4         # odds cached
        api.phase = "done"; tr.step(KO + timedelta(minutes=115))
        s = tr.state(KO + timedelta(minutes=116)); assert s["finished"][0]["final"] == [1, 1] and not s["matches"]
        n = len(api.calls); tr.step(KO + timedelta(minutes=125)); assert len(api.calls) == n
        json.dumps(s)

def test_slows_down_when_quota_is_low():
    tr = dashboard.Tracker(Api(), M)
    tr.fixtures = {1: {"final": None, "kickoff": KO}}
    tr.api.left = 90; assert tr.pick_interval(KO) == 3
    tr.api.left = 20; assert tr.pick_interval(KO) == 12

def test_quota_error_and_new_day():
    class Empty(Api):
        def get(self, *a, **k): raise live.ApiError("daily request quota almost used up")
    tr = dashboard.Tracker(Empty(), M); assert tr.step(KO) == 600 and "quota" in tr.state(KO)["error"]
    tr.api = Api(); tr.api.left = 3; tr.step(KO - timedelta(hours=1) + timedelta(days=1)); assert tr.error == "" and tr.api.left > 80

def test_server():
    srv = dashboard.serve(dashboard.Demo(M), 0); threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    assert b"half-time live" in urllib.request.urlopen(base + "/").read() and json.load(urllib.request.urlopen(base + "/state"))["demo"]
    try: urllib.request.urlopen(base + "/.env"); assert False
    except urllib.error.HTTPError as e: assert e.code == 404
    srv.shutdown()

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
