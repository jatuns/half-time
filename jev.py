"""Decision step: ask TypeSafe AI's Jev model about a match.

Jev answers the same questions twice, once from the match facts alone and once with
the goal model's probabilities added, so the value it adds can be measured.
"""
import json, random, time, urllib.error, urllib.request
from config import read_key

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.14.0"  # pinned: a new version can shift the probabilities
USD_PER_MTOK = 0.042
PICKS = {
    "home_win": "The home team wins the match",
    "draw": "The match ends in a draw",
    "away_win": "The away team wins the match",
    "over_2.5": "The match ends with three or more goals in total",
    "under_2.5": "The match ends with two or fewer goals in total",
    "both_score": "Both teams have scored by the end of the match",
    "not_both_score": "At least one team has not scored by the end of the match",
}


class JevError(RuntimeError):
    pass


class Jev:
    def __init__(self, key=None, model=MODEL, retries=4):
        self.key = key or read_key("TYPESAFE_API_KEY")
        if not self.key:
            raise JevError("No Jev key found. Add TYPESAFE_API_KEY to .env (get one at https://console.typesafe.ai/keys).")
        self.model, self.retries, self.tokens = model, retries, 0

    def ask(self, state, questions):
        body = json.dumps({"model": self.model, "state": state, "questions": questions}).encode()
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(URL, data=body, method="POST", headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": "half-time"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    out = json.load(r)
                self.tokens += out.get("usage", {}).get("input_tokens", 0)
                return out["answers"]
            except urllib.error.HTTPError as e:
                if e.code not in (429, 529) or attempt == self.retries:
                    raise JevError(f"Jev returned {e.code}: {e.read()[:200].decode(errors='replace')}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.retries:
                    raise JevError(f"could not reach Jev: {getattr(e, 'reason', e)}") from None
            except (ValueError, KeyError):
                raise JevError("Jev sent an unexpected response") from None
            time.sleep(2 ** attempt + random.random())


def open_picks(hh, ha):
    """Predictions whose outcome the current score has not already decided."""
    closed = {"over_2.5", "under_2.5"} if hh + ha > 2 else set()
    if hh and ha:
        closed |= {"both_score", "not_both_score"}
    return [k for k in PICKS if k not in closed]


def pick_probabilities(p):
    """The goal model's probability for each possible pick."""
    return {"home_win": p["1"], "draw": p["X"], "away_win": p["2"], "over_2.5": p["over_2.5"],
            "under_2.5": 1 - p["over_2.5"], "both_score": p["btts"], "not_both_score": 1 - p["btts"]}


def build_state(odds, minute, hh, ha, red_cards=None, model=None):
    """Match facts for Jev. Team names are left out so it cannot recall a known result."""
    s = {"sport": "football (soccer)", "minute": minute, "minutes_left": 90 - minute,
         "current_score": {"home": hh, "away": ha},
         "pre_match_decimal_odds": dict(zip(("home_win", "draw", "away_win", "over_2.5_goals", "under_2.5_goals"), odds))}
    if red_cards is not None:
        s["red_cards"] = {"home": red_cards[0], "away": red_cards[1]}
    if model:
        q = pick_probabilities(model)
        s["statistical_model_probabilities"] = {k: round(q[k], 3) for k in open_picks(hh, ha)}
    return s


def build_questions(hh, ha, with_pick=False):
    picks = open_picks(hh, ha)
    q = {"result": {"type": "choice", "instructions": "How will this match end after 90 minutes?",
                    "criteria": {k: PICKS[k] for k in ("home_win", "draw", "away_win")}}}
    if "over_2.5" in picks:
        q["over"] = {"type": "noul", "instructions": "Will the match end with three or more goals in total, counting those already scored?"}
    if "both_score" in picks:
        q["btts"] = {"type": "noul", "instructions": "Will both teams have scored by the end of the match, counting goals already scored?"}
    if with_pick:
        q["pick"] = {"type": "choice", "instructions": "Which single prediction is most likely to turn out right? Choose pass if none is clearly likely.",
                     "criteria": {k: PICKS[k] for k in picks} | {"pass": "No prediction is clearly likely; make none"}}
    return q


def read_answers(a, hh, ha):
    """Jev's answers under the goal model's market names; markets already decided are 1."""
    try:
        r = a["result"]["probabilities"]
        total = sum(r[k] for k in ("home_win", "draw", "away_win"))
        out = {"1": r["home_win"] / total, "X": r["draw"] / total, "2": r["away_win"] / total,
               "over_2.5": a["over"]["noul"] if "over" in a else float(hh + ha > 2),
               "btts": a["btts"]["noul"] if "btts" in a else float(hh > 0 and ha > 0)}
        return {k: round(float(v), 4) for k, v in out.items()}, a["pick"]["choice"] if "pick" in a else None
    except (KeyError, TypeError, ZeroDivisionError):
        raise JevError("Jev sent an unexpected response") from None


def decide(client, odds, minute, hh, ha, model, red_cards=None):
    alone, _ = read_answers(client.ask(build_state(odds, minute, hh, ha, red_cards), build_questions(hh, ha)), hh, ha)
    both, pick = read_answers(client.ask(build_state(odds, minute, hh, ha, red_cards, model), build_questions(hh, ha, True)), hh, ha)
    return {"alone": alone, "with_model": both, "pick": pick}


def pick_hit(pick, h, a):
    """Did a pick come true, given the final score?"""
    return {"home_win": h > a, "draw": h == a, "away_win": h < a, "over_2.5": h + a > 2, "under_2.5": h + a < 3,
            "both_score": h > 0 and a > 0, "not_both_score": not (h > 0 and a > 0)}[pick]


def model_pick(p, hh, ha):
    q = pick_probabilities(p)
    return max(open_picks(hh, ha), key=q.get)
