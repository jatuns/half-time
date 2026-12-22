"""Fetch live matches from API-Football, predict their outcome and log the predictions.

python live.py --check         verify the key, league ids and odds markets (3 requests)
python live.py --demo          try it without a key (invented matches from samples/)
python live.py                 matches in play (1 request + 1 per match without cached odds)
python live.py --watch 10      repeat every 10 minutes
python live.py --jev           also ask Jev for a decision (combine with --watch)
python live.py --settle        fetch final scores and grade the predictions
"""
import argparse, json, math, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
import numpy as np
import decision, jev
from config import ROOT, read_key
from model import GoalModel, markets, odds_to_lambdas

DATA = ROOT / "data" / "live"
BASE = "https://v3.football.api-sports.io"
# API-Football ids of the followed leagues. The training data covers all but the Champions League.
LEAGUES = {39: "England", 140: "Spain", 135: "Italy", 78: "Germany", 61: "France", 203: "Turkey", 2: "Champions League"}
MS, AU = "Match Winner", "Goals Over/Under"  # market names used by the API
DONE = {"FT", "AET", "PEN"}


class ApiError(RuntimeError):
    pass


def api_key():
    key = read_key("API_FOOTBALL_KEY")
    if not key:
        raise ApiError("No API key found. Copy .env.example to .env and add your key, or try --demo.")
    return key


class Api:
    def __init__(self, key, reserve=5):
        self.key, self.reserve, self.left, self.used, self.minute = key, reserve, None, 0, None

    def get(self, path, **params):
        if self.left is not None and self.left <= self.reserve:
            raise ApiError(f"daily request quota almost used up ({self.left} left), stopping")
        if self.left is None and self.used >= 90:  # count requests ourselves if the API does not report the quota
            raise ApiError("90 requests made in this run and the remaining quota is unknown, stopping")
        if self.minute is not None and self.minute <= 1:  # exceeding the per-minute limit can get an account blocked
            print("per-minute request limit reached, waiting 60 s")
            time.sleep(60)
        self.used += 1
        req = urllib.request.Request(f"{BASE}/{path}?{urllib.parse.urlencode(params)}", headers={"x-apisports-key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                left = r.headers.get("x-ratelimit-requests-remaining")
                self.left = int(left) if left and left.isdigit() else self.left
                per_min = r.headers.get("x-ratelimit-remaining")
                self.minute = int(per_min) if per_min and per_min.isdigit() else None
                body = json.load(r)
        except urllib.error.HTTPError as e:
            raise ApiError(f"API returned {e.code} ({path})") from None
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            raise ApiError(f"could not reach the API: {getattr(e, 'reason', e)}") from None
        if body.get("errors"):  # the API can report errors with status 200
            raise ApiError(f"API error: {body['errors']}")
        return body["response"]


class DemoApi:
    left = None

    def get(self, path, **params):
        d = json.loads((ROOT / "samples" / "demo.json").read_text(encoding="utf-8"))
        return d["odds"].get(str(params["fixture"]), []) if path == "odds" else d["fixtures"]


def parse_odds(response):
    """Bet365 if listed, otherwise the first bookmaker offering both markets.
    Returns [1, X, 2, over, under] or None."""
    books = [b for r in response for b in r.get("bookmakers", [])]
    for b in sorted(books, key=lambda b: b.get("name") != "Bet365"):
        v = {(bet.get("name"), x["value"]): float(x["odd"]) for bet in b.get("bets", []) if bet.get("name") in (MS, AU) for x in bet["values"]}
        out = [v.get(k) for k in ((MS, "Home"), (MS, "Draw"), (MS, "Away"), (AU, "Over 2.5"), (AU, "Under 2.5"))]
        if all(o and o > 1 for o in out):
            return out
    return None


def match_minute(status):
    """Minute as the model expects it, or None when no prediction is possible."""
    s, e = status.get("short"), status.get("elapsed")
    if s == "HT":
        return 45
    if e is None or s not in ("1H", "2H"):
        return None
    return min(e, 45) if s == "1H" else min(max(e, 45), 89)


def predict(model, odds, minute, hh, ha):
    lam = odds_to_lambdas(*odds)[0]
    if np.isnan(lam).any():
        return None
    return {k: round(float(v[0]), 4) for k, v in markets(model.live(*lam, minute, hh, ha), hh, ha).items()}


def load_odds():
    f = DATA / "odds.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def append(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read(name):
    f = DATA / name
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def tick(api, model, all_leagues=False, max_odds=8, save=True, decider=None):
    """One pass: live matches -> odds (fetched once, then cached) -> predictions."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cache, out, asked, waiting = load_odds() if save else {}, [], 0, 0
    limit = decision.threshold()
    try:
        for m in api.get("fixtures", live="all"):
            fx, lg = m["fixture"], m["league"]
            minute = match_minute(fx["status"])
            if minute is None or not (all_leagues or lg["id"] in LEAGUES):
                continue
            fid = str(fx["id"])
            if fid not in cache:
                if asked >= max_odds:
                    waiting += 1
                    continue
                asked += 1
                cache[fid] = parse_odds(api.get("odds", fixture=fx["id"]))
            hh, ha = m["goals"]["home"] or 0, m["goals"]["away"] or 0
            p = cache[fid] and predict(model, cache[fid], minute, hh, ha)
            if not p:
                continue
            ev = m.get("events") or []
            cards = [e for e in ev if (e.get("detail") or "").lower() in ("red card", "second yellow card")]
            jev_answer = None
            if decider:
                home = m["teams"]["home"]["name"]
                reds = (sum(e["team"]["name"] == home for e in cards), sum(e["team"]["name"] != home for e in cards))
                try:
                    jev_answer = jev.decide(decider, cache[fid], minute, hh, ha, p, reds)
                except jev.JevError as e:  # keep the model's prediction even if Jev fails
                    print(f"Jev skipped: {e}")
            out.append({"time": now, "match_id": fx["id"], "date": fx["date"][:10], "league": lg["name"],
                        "home": m["teams"]["home"]["name"], "away": m["teams"]["away"]["name"], "status": fx["status"]["short"],
                        "minute": minute, "score": [hh, ha], "odds": cache[fid], "prediction": p,
                        "decision": decision.decide(p, hh, ha, limit), "jev": jev_answer, "red_cards": len(cards),
                        "events": [{"minute": e["time"]["elapsed"], "extra": e["time"].get("extra"), "team": e["team"]["name"],
                                     "type": e["type"], "detail": e.get("detail")} for e in ev if e["type"] in ("Goal", "Card")]})
    finally:  # keep what was already fetched, even if interrupted
        if save:
            DATA.mkdir(parents=True, exist_ok=True)
            (DATA / "odds.json").write_text(json.dumps(cache), encoding="utf-8")
            append("predictions.jsonl", out)
    return out, waiting


def follow(ids):
    """Follow these league ids instead of the default ones."""
    LEAGUES.clear()
    LEAGUES.update({i: "" for i in ids})


def show(rows, waiting, left):
    if not rows:
        print("No live match to predict right now (no match in the selected leagues, or no odds available).")
    for r in rows:
        p = r["prediction"]
        print(f"\n{r['minute']:>2}'  {r['home']} {r['score'][0]}-{r['score'][1]} {r['away']}  ({r['league']})")
        print(f"     1 {100*p['1']:.0f}%  X {100*p['X']:.0f}%  2 {100*p['2']:.0f}%  |  over 2.5 {100*p['over_2.5']:.0f}%  |  both score {100*p['btts']:.0f}%  |  another goal {100*p['another_goal']:.0f}%")
        d = r["decision"]
        print(f"     Call: {decision.PICKS[d['pick']]} ({100*d['p']:.0f}%)" if d else "     Call: pass")
        if r["jev"]:
            j = r["jev"]["with_model"]
            print(f"     Jev: {r['jev']['pick'].replace('_', ' ')}  |  1 {100*j['1']:.0f}%  X {100*j['X']:.0f}%  2 {100*j['2']:.0f}%  |  over 2.5 {100*j['over_2.5']:.0f}%")
        if r["red_cards"]:
            print("     ! Red card shown; the model does not account for it.")
    if waiting: print(f"\nOdds not fetched for {waiting} matches this pass (--max-odds limit).")
    if left is not None: print(f"\nRequests left today: {left}")


def truth(h, a, hh, ha):
    return {"1": h > a, "X": h == a, "2": h < a, "over_2.5": h + a > 2.5, "btts": h > 0 and a > 0, "another_goal": h + a > hh + ha}


def settle(api):
    """Fetch the 90-minute score of finished matches, one request per date."""
    known = {r["match_id"] for r in read("results.jsonl")}
    todo = {}
    for r in read("predictions.jsonl"):
        if r["match_id"] not in known:
            todo.setdefault(r["date"], set()).add(r["match_id"])
    for day, ids in sorted(todo.items()):
        try:
            res = api.get("fixtures", date=day)
        except ApiError as e:
            print(f"{day}: {e}")
            continue
        append("results.jsonl", [{"match_id": m["fixture"]["id"], "score": [m["score"]["fulltime"]["home"], m["score"]["fulltime"]["away"]]}
                                  for m in res if m["fixture"]["id"] in ids and m["fixture"]["status"]["short"] in DONE
                                  and m["score"]["fulltime"]["home"] is not None])
    report()


def report():
    final = {r["match_id"]: r["score"] for r in read("results.jsonl")}
    rows = [r for r in read("predictions.jsonl") if r["match_id"] in final]
    if not rows:
        return print("No finished matches to grade yet.")
    print(f"{len({r['match_id'] for r in rows})} matches, {len(rows)} predictions (predictions from the same match are not independent)")
    grade([(r["prediction"], truth(*final[r["match_id"]], *r["score"])) for r in rows])
    graded = [r for r in rows if "decision" in r]
    calls = [r for r in graded if r["decision"]]
    if calls:
        right = lambda rs: np.mean([decision.pick_hit(r["decision"]["pick"], *final[r["match_id"]]) for r in rs])
        first = {}
        for r in calls: first.setdefault(r["match_id"], r)
        print(f"\nDecision rule: {len(calls)} calls in {len(graded)} predictions, {right(calls):.3f} right (expected {np.mean([r['decision']['p'] for r in calls]):.3f})")
        print(f"First call of each match: {len(first)} matches, {right(first.values()):.3f} right")
    rows = [r for r in rows if r.get("jev")]
    if not rows:
        return
    print(f"\nPredictions with a Jev decision: {len(rows)}")
    for name, get in (("Goal model", lambda r: r["prediction"]), ("Jev alone", lambda r: r["jev"]["alone"]), ("Jev + goal model", lambda r: r["jev"]["with_model"])):
        print(f"\n{name}")
        grade([(get(r), truth(*final[r["match_id"]], *r["score"])) for r in rows])
    made = [r for r in rows if r["jev"]["pick"] != "pass"]
    if made:
        hit = lambda f: np.mean([jev.pick_hit(f(r), *final[r["match_id"]]) for r in made])
        print(f"\nPicks: {len(made)} of {len(rows)}. Jev right {hit(lambda r: r['jev']['pick']):.3f}, model's top pick right {hit(lambda r: jev.model_pick(r['prediction'], *r['score'])):.3f}")


def grade(ys):
    ll = lambda q: -math.log(min(max(q, .01), .99))
    print(f"{'market':<14}{'accuracy':>10}{'log loss':>11}")
    top = [max("1X2", key=p.get) for p, _ in ys]
    print(f"{'match result':<14}{np.mean([y[t] for t, (_, y) in zip(top, ys)]):>10.3f}{np.mean([ll(sum(p[k] for k in '1X2' if y[k])) for p, y in ys]):>11.3f}")
    for k in ("over_2.5", "btts", "another_goal"):
        if k not in ys[0][0]: continue
        print(f"{k:<14}{np.mean([(p[k] > .5) == y[k] for p, y in ys]):>10.3f}{np.mean([ll(p[k] if y[k] else 1 - p[k]) for p, y in ys]):>11.3f}")


def check(api):
    """Check league ids, market names and the live response against the API itself."""
    got = {x["league"]["id"]: f"{x['league']['name']} ({x['country']['name']})" for x in api.get("leagues")}
    print("Leagues (the names on both sides should match):")
    for i, n in LEAGUES.items(): print(f"  {i:>4} {n:<14} -> {got.get(i, 'MISSING')}")
    names = {b["name"] for b in api.get("odds/bets")}
    for n in (MS, AU): print(f"Market {n!r}: {'found' if n in names else 'MISSING'}")
    live = api.get("fixtures", live="all")
    print(f"Live matches: {len(live)}, with events: {sum(bool(m.get('events')) for m in live)}")
    print(f"Requests left today: {api.left if api.left is not None else 'not reported by the API'}")


def main():
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--demo", action="store_true"); a.add_argument("--settle", action="store_true"); a.add_argument("--check", action="store_true"); a.add_argument("--jev", action="store_true", help="add a Jev decision to each prediction")
    a.add_argument("--watch", type=int, metavar="MIN", help="repeat every MIN minutes")
    a.add_argument("--all-leagues", action="store_true"); a.add_argument("--leagues", type=int, nargs="+", metavar="ID", help="follow these API-Football league ids instead"); a.add_argument("--max-odds", type=int, default=8, help="maximum odds requests per pass")
    v = a.parse_args()
    if v.watch is not None and v.watch < 1: a.error("--watch must be at least 1")
    if v.leagues: follow(v.leagues)
    try:
        api = DemoApi() if v.demo else Api(api_key())
        if v.check and not v.demo: return check(api)
        if v.settle and not v.demo: return settle(api)
        model = GoalModel.load(ROOT / "models" / "goal_model.json")
        decider = jev.Jev() if v.jev else None
        if v.demo: print("DEMO: the matches and odds are invented.")
        while True:
            try:
                show(*tick(api, model, v.all_leagues, v.max_odds, save=not v.demo, decider=decider), api.left)
            except ApiError as e:
                if not v.watch or "quota" in str(e): raise
                print(f"{e}; retrying on the next pass")
            if not v.watch or v.demo: break
            time.sleep(v.watch * 60)
    except (ApiError, jev.JevError) as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
