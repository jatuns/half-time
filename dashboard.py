"""Live match dashboard in the browser.

python dashboard.py             follow today's matches (needs an API-Football key)
python dashboard.py --demo      replay an invented match, one minute per second (no key)

The score is checked every few minutes, and only while a match is on. Between checks the
clock is advanced locally and the probabilities are recomputed, which costs no requests.
"""
import argparse, json, math, sys, threading, time, webbrowser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import decision, live
from config import ROOT
from model import GoalModel

MATCH_WINDOW = timedelta(minutes=170)  # stop looking for a match this long after kick-off
TYPICAL_MATCH = timedelta(minutes=115)
OFF = {"PST", "CANC", "ABD", "AWD", "WO", "TBD"}


def clock(row, polled, now):
    """Estimated current minute: the last reported one plus the time since then."""
    if row["status"] == "HT":
        return 45
    passed = max(0, int((now - polled).total_seconds() // 60))
    return min(row["minute"] + passed, 45 if row["status"] == "1H" else 89)


def goal_list(row):
    """[(minute, side)] from the events, or None if they do not add up to the score."""
    ev = [e for e in row["events"] if e["type"] == "Goal" and (e["detail"] or "").lower() != "missed penalty"]
    for flip in (False, True):  # sources differ on which team an own goal is listed under
        goals = []
        for e in ev:
            home = e["team"] == row["home"]
            if flip and (e["detail"] or "").lower() == "own goal":
                home = not home
            goals.append((min(e["minute"], 89), "home" if home else "away"))
        if [sum(s == side for _, s in goals) for side in ("home", "away")] == list(row["score"]):
            return sorted(goals, key=lambda g: g[0])
    return None


class History:
    """Win probability for every minute so far, rebuilt from the goal times."""

    def __init__(self, model):
        self.model, self.cache, self.limit = model, {}, decision.threshold()

    def point(self, odds, t, hh, ha):
        key = (tuple(odds), t, hh, ha)
        if key not in self.cache:
            p = live.predict(self.model, odds, t, hh, ha)
            self.cache[key] = p and {k: p[k] for k in ("1", "X", "2", "over_2.5", "btts", "another_goal")}
        return self.cache[key]

    def series(self, odds, goals, minute):
        out, hh, ha = [], 0, 0
        for t in range(minute + 1):
            out.append([t, self.point(odds, t, hh, ha)])
            here = [s for m, s in goals if m == t]
            if here:  # a second point at the same minute draws the jump
                hh += here.count("home"); ha += here.count("away")
                out.append([t, self.point(odds, t, hh, ha)])
        return out


def view(row, minute, history):
    goals = goal_list(row)
    now = history.point(row["odds"], minute, *row["score"])
    call = decision.decide(now, *row["score"], history.limit)
    marks, h, a = [], 0, 0
    for m, side in goals or []:
        h += side == "home"; a += side == "away"
        marks.append({"minute": m, "side": side, "score": [h, a]})
    return {"id": row["match_id"], "league": row["league"], "home": row["home"], "away": row["away"], "status": row["status"],
            "minute": minute, "score": row["score"], "now": now, "limit": history.limit,
            "call": call and {"text": decision.PICKS[call["pick"]], "p": call["p"]}, "goals": marks, "red_cards": row["red_cards"],
            "series": history.series(row["odds"], goals, minute) if goals is not None else [[minute, now]]}


class Tracker:
    def __init__(self, api, model, every=3, all_leagues=False):
        self.api, self.model, self.every, self.all_leagues = api, model, every, all_leagues
        self.history, self.lock = History(model), threading.Lock()
        self.fixtures, self.rows, self.day = {}, {}, None
        self.polled = self.refreshed = self.next = None
        self.error, self.interval = "", every

    def load_day(self, day, now):
        """One request: kick-off times, status and final scores of a day's matches."""
        found = {}
        for m in self.api.get("fixtures", date=day):
            f = m["fixture"]
            if f["status"]["short"] in OFF or not (self.all_leagues or m["league"]["id"] in live.LEAGUES):
                continue
            ft = m["score"]["fulltime"]
            found[f["id"]] = {"id": f["id"], "league": m["league"]["name"], "home": m["teams"]["home"]["name"], "away": m["teams"]["away"]["name"],
                              "kickoff": datetime.fromisoformat(f["date"]).astimezone(timezone.utc), "day": day,
                              "final": [ft["home"], ft["away"]] if f["status"]["short"] in live.DONE and ft["home"] is not None else None}
        with self.lock:
            self.fixtures.update(found)
            self.refreshed = now

    def active(self, now):
        return [f for f in self.fixtures.values() if not f["final"] and f["kickoff"] <= now < f["kickoff"] + MATCH_WINDOW]

    def pick_interval(self, now):
        """Slow down when the requests left today would not last until the final whistle."""
        if self.api.left is None:
            return self.every
        spans = sorted((max(now, f["kickoff"]), f["kickoff"] + TYPICAL_MATCH) for f in self.fixtures.values() if not f["final"])
        minutes, end = 0, now
        for a, b in spans:
            a = max(a, end)
            if b > a:
                minutes += (b - a).total_seconds() / 60
                end = b
        spare = self.api.left - self.api.reserve - len(spans) - 4  # keep some for odds and final scores
        return max(self.every, math.ceil(minutes / max(spare, 1))) if minutes else self.every

    def step(self, now):
        """Do whatever requests are due. Returns the seconds to wait."""
        try:
            day = now.date().isoformat()
            if day != self.day:
                self.api.left = None  # the daily quota resets at 00:00 UTC
                self.load_day(day, now)
                self.day = day
            active = self.active(now)
            if active:
                rows, _ = live.tick(self.api, self.model, self.all_leagues)
                seen = {r["match_id"]: r for r in rows}
                gone = set(self.rows) - set(seen)
                with self.lock:
                    self.rows, self.polled = seen, now
                if gone and now - self.refreshed > timedelta(minutes=5):  # a match has probably ended
                    for d in {self.fixtures[i]["day"] for i in gone if i in self.fixtures}:
                        self.load_day(d, now)
                self.interval = self.pick_interval(now)
                wait = self.interval * 60
            else:
                unfinished = [f for f in self.fixtures.values() if f["id"] in self.rows and not f["final"]]
                with self.lock:
                    self.rows = {}
                if unfinished:
                    for d in {f["day"] for f in unfinished}: self.load_day(d, now)
                ahead = [(f["kickoff"] - now).total_seconds() for f in self.fixtures.values() if f["kickoff"] > now]
                wait = min([600] + [s + 5 for s in ahead])
            self.error = ""
        except live.ApiError as e:
            self.error, wait = str(e), 600 if "quota" in str(e) else 120
        self.next = now + timedelta(seconds=wait)
        return wait

    def run(self):
        while True:
            try:
                wait = self.step(datetime.now(timezone.utc))
            except Exception as e:  # keep the page alive and say what went wrong
                self.error, wait = f"unexpected error: {type(e).__name__}: {e}", 120
            time.sleep(wait)

    def state(self, now):
        with self.lock:
            rows, fixtures = list(self.rows.values()), list(self.fixtures.values())
            polled = self.polled
        waiting = {f["id"] for f in self.active(now)} - {r["match_id"] for r in rows}
        brief = lambda f: {k: f[k] for k in ("id", "league", "home", "away", "final")} | {"kickoff": f["kickoff"].isoformat()}
        order = sorted(fixtures, key=lambda f: f["kickoff"])
        return {"demo": False, "error": self.error, "interval": self.interval, "requests_left": self.api.left,
                "checked": polled.isoformat() if polled else None,
                "matches": [view(r, clock(r, polled, now), self.history) for r in rows],
                "waiting": [brief(f) for f in order if f["id"] in waiting],
                "upcoming": [brief(f) for f in order if f["kickoff"] > now],
                "finished": [brief(f) for f in order if f["final"]]}


class Demo:
    """An invented match on a loop, one match minute per second."""
    GOALS = [(23, "away"), (58, "home"), (81, "home")]

    def __init__(self, model):
        self.history, self.start = History(model), time.monotonic()

    def state(self, now):
        s = (time.monotonic() - self.start) % 110
        t = int(min(s, 45) if s < 50 else min(s - 5, 89))
        goals = [g for g in self.GOALS if g[0] <= t]
        row = {"match_id": 0, "league": "Demo League", "home": "Harbour City", "away": "North Vale", "status": "HT" if 45 <= s < 50 else "1H" if s < 45 else "2H",
               "score": [sum(x == side for _, x in goals) for side in ("home", "away")], "odds": [1.6, 4.0, 5.5, 1.8, 2.0], "red_cards": 0,
               "events": [{"minute": m, "team": "Harbour City" if x == "home" else "North Vale", "type": "Goal", "detail": "Normal Goal"} for m, x in goals]}
        return {"demo": True, "error": "", "interval": None, "requests_left": None, "checked": now.isoformat(),
                "matches": [view(row, t, self.history)], "waiting": [], "upcoming": [], "finished": []}


def serve(source, port):
    page = (ROOT / "dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                code, kind, body = 200, "text/html; charset=utf-8", page
            elif self.path == "/state":
                code, kind, body = 200, "application/json", json.dumps(source.state(datetime.now(timezone.utc))).encode()
            else:
                code, kind, body = 404, "text/plain", b"not found"
            self.send_response(code)
            self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except ConnectionError:
                pass

        def log_message(self, *a): pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)  # this computer only


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--demo", action="store_true"); a.add_argument("--all-leagues", action="store_true")
    a.add_argument("--leagues", type=int, nargs="+", metavar="ID", help="follow these API-Football league ids instead")
    a.add_argument("--every", type=int, default=3, metavar="MIN", help="minutes between score checks (default 3)")
    a.add_argument("--port", type=int, default=8000); a.add_argument("--no-browser", action="store_true")
    v = a.parse_args()
    if v.every < 1: a.error("--every must be at least 1")
    if v.leagues: live.follow(v.leagues)
    model = GoalModel.load(ROOT / "models" / "goal_model.json")
    try:
        source = Demo(model) if v.demo else Tracker(live.Api(live.api_key()), model, v.every, v.all_leagues)
        server = serve(source, v.port)
    except live.ApiError as e:
        sys.exit(str(e))
    except OSError:
        sys.exit(f"Port {v.port} is already in use. Try --port {v.port + 1}.")
    if not v.demo:
        threading.Thread(target=source.run, daemon=True).start()
    url = f"http://localhost:{v.port}"
    print(f"Dashboard: {url}  (Ctrl+C to stop)", flush=True)
    if not v.no_browser: webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
