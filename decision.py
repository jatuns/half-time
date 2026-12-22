"""Decision rule: make the most likely call that is still open, or pass."""
import json
from config import ROOT

PICKS = {
    "home_win": "The home team wins the match",
    "draw": "The match ends in a draw",
    "away_win": "The away team wins the match",
    "over_2.5": "The match ends with three or more goals in total",
    "under_2.5": "The match ends with two or fewer goals in total",
    "both_score": "Both teams have scored by the end of the match",
    "not_both_score": "At least one team has not scored by the end of the match",
}
CAP = 0.90  # a more likely outcome is as good as settled, so calling it says nothing
RULE = ROOT / "models" / "decision.json"  # written by tune_decision.py


def open_picks(hh, ha):
    """Calls whose outcome the current score has not already decided."""
    closed = {"over_2.5", "under_2.5"} if hh + ha > 2 else set()
    if hh and ha:
        closed |= {"both_score", "not_both_score"}
    return [k for k in PICKS if k not in closed]


def pick_probabilities(p):
    """The goal model's probability for each possible call."""
    return {"home_win": p["1"], "draw": p["X"], "away_win": p["2"], "over_2.5": p["over_2.5"],
            "under_2.5": 1 - p["over_2.5"], "both_score": p["btts"], "not_both_score": 1 - p["btts"]}


def pick_hit(pick, h, a):
    """Did a call come true, given the final score?"""
    return {"home_win": h > a, "draw": h == a, "away_win": h < a, "over_2.5": h + a > 2, "under_2.5": h + a < 3,
            "both_score": h > 0 and a > 0, "not_both_score": not (h > 0 and a > 0)}[pick]


def top_pick(p, hh, ha, cap=1.0):
    """The most likely open call not above cap, as (pick, probability)."""
    q = pick_probabilities(p)
    return max(((k, q[k]) for k in open_picks(hh, ha) if q[k] <= cap), key=lambda x: x[1], default=(None, 0.0))


def threshold():
    return json.loads(RULE.read_text(encoding="utf-8"))["threshold"]


def decide(p, hh, ha, limit):
    """{"pick", "p"}, or None to pass."""
    pick, q = top_pick(p, hh, ha, CAP)
    return {"pick": pick, "p": round(float(q), 4)} if pick and q >= limit else None
