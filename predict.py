"""Example: python predict.py --odds 1.60 4.00 5.50 --over-under 1.80 2.00 --score 0-1 --minute 45"""
import argparse
import numpy as np
from model import GoalModel, K, LINES, markets, odds_to_lambdas


def main():
    a = argparse.ArgumentParser(description="Final-result probabilities from pre-match odds and the current score")
    a.add_argument("--odds", nargs=3, type=float, required=True, metavar=("1", "X", "2"), help="pre-match 1X2 odds")
    a.add_argument("--over-under", nargs=2, type=float, required=True, metavar=("OVER", "UNDER"), help="pre-match over/under 2.5 odds")
    a.add_argument("--score", default="0-0", help="current score, e.g. 1-0")
    a.add_argument("--minute", type=int, default=45, help="0-89; 45 = half-time (most reliable)")
    v = a.parse_args()
    try:
        hh, ha = map(int, v.score.split("-"))
    except ValueError:
        a.error("score must look like 1-0")
    if min(v.odds + v.over_under) <= 1 or not 0 <= v.minute < 90 or min(hh, ha) < 0:
        a.error("odds must be above 1, minute between 0 and 89, and scores non-negative")
    lam = odds_to_lambdas(*v.odds, *v.over_under)[0]
    if np.isnan(lam).any():
        a.error("these odds are inconsistent; expected goals could not be derived")
    m = GoalModel.load().live(*lam, v.minute, hh, ha)
    p = {k: x[0] for k, x in markets(m, hh, ha).items()}
    print(f"Minute {v.minute}, score {hh}-{ha} | pre-match expected goals {lam[0]:.2f} - {lam[1]:.2f}\n")
    row = lambda n, x: print(f"  {n:<24}{100 * x:5.1f}%")
    print("Match result"); [row(n, p[k]) for n, k in (("Home", "1"), ("Draw", "X"), ("Away", "2"))]
    print("Goals"); [row(f"Over {l}", p[f"over_{l}"]) for l in LINES]
    row("Both teams to score", p["btts"]); row("At least one more goal", p["another_goal"])
    print("Rest of the match"); [row(n, p["rest_" + k]) for n, k in (("Home", "1"), ("Draw", "X"), ("Away", "2"))]
    if hh != ha:
        print("Comeback"); row("Trailing team wins", p["1"] if hh < ha else p["2"])
    print("Most likely final scores")
    for i in np.argsort(-m[0].ravel())[:5]:
        row(f"{hh + i // K}-{ha + i % K}", m[0].flat[i])


if __name__ == "__main__":
    main()
