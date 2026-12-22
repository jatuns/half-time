"""Set the decision threshold on the validation season and measure it on the test seasons.

The threshold is the lowest one whose calls were right at least TARGET of the time in validation.
A rule that only knows the half-time score is tuned the same way, for comparison.
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import ROOT
from dataset import TEST, VALID, load_matches
from decision import CAP, PICKS, RULE, pick_hit, top_pick
from model import GoalModel, markets

TARGET, GRID = 0.80, np.round(np.arange(.50, .90, .01), 2)
KEYS = ("1", "X", "2", "over_2.5", "btts")
MAJOR = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1", "T1": "Super Lig"}


def calls(d, probs):
    """The best call for every match, before any threshold."""
    hh, ha, h, a = (d[c].to_numpy() for c in ("HTHome", "HTAway", "FTHome", "FTAway"))
    out = []
    for i in range(len(d)):
        pick, q = top_pick({k: probs[k][i] for k in KEYS}, hh[i], ha[i], CAP)
        out.append((pick, q, pick_hit(pick, h[i], a[i]) if pick else False))
    return pd.DataFrame(out, columns=["pick", "p", "hit"]).assign(league=d.Division.to_numpy())


def score_only(train, d):
    """Past frequency of each outcome for the same half-time score."""
    key = lambda x: x.HTHome.clip(upper=3) * 4 + x.HTAway.clip(upper=3)
    y = pd.DataFrame({"1": train.FTHome > train.FTAway, "X": train.FTHome == train.FTAway, "2": train.FTHome < train.FTAway,
                      "over_2.5": train.FTHome + train.FTAway > 2, "btts": (train.FTHome > 0) & (train.FTAway > 0)}).astype(float)
    t = y.groupby(key(train)).mean()
    return {k: key(d).map(t[k]).to_numpy() for k in KEYS}


def summary(c, limit):
    m = c[c.p >= limit]
    return {"threshold": limit, "coverage": len(m) / len(c), "calls": len(m), "hit_rate": m.hit.mean(), "expected": m.p.mean()}


def tune(c):
    ok = [t for t in GRID if (s := summary(c, t))["calls"] >= 200 and s["hit_rate"] >= TARGET]
    return float(min(ok))


def main():
    d, _ = load_matches()
    train, valid, test = d[d.MatchDate < VALID], d[(d.MatchDate >= VALID) & (d.MatchDate < TEST)], d[d.MatchDate >= TEST]
    goal = GoalModel.load(ROOT / "models" / "goal_model_train.json")
    model = lambda x: markets(goal.halftime(*(x[c].to_numpy() for c in ("lh", "la", "HTHome", "HTAway"))), x.HTHome.to_numpy(), x.HTAway.to_numpy())
    rows, curves, picked = [], {}, {}
    for name, probs in (("Goal model", model), ("Half-time score only", lambda x: score_only(train, x))):
        limit, c = tune(calls(valid, probs(valid))), calls(test, probs(test))
        curves[name], picked[name] = [summary(c, t) for t in GRID if (c.p >= t).sum() >= 200], limit
        s = summary(c, limit); m = c[c.p >= limit]
        half = 1.96 * np.sqrt(s["hit_rate"] * (1 - s["hit_rate"]) / s["calls"])
        rows.append({"rule": name, "group": "all"} | s | {"ci_low": s["hit_rate"] - half, "ci_high": s["hit_rate"] + half})
        if name == "Goal model":
            v = summary(calls(valid, probs(valid)), limit)
            print(f"threshold {limit:.2f}: validation hit rate {v['hit_rate']:.3f} on {v['coverage']:.1%} of matches")
            for k in PICKS:
                x = m[m["pick"] == k]
                if len(x): rows.append({"rule": name, "group": k, "threshold": limit, "coverage": len(x) / len(c), "calls": len(x), "hit_rate": x.hit.mean(), "expected": x.p.mean()})
            for k, n in MAJOR.items():
                rows.append({"rule": name, "group": n} | summary(c[c.league == k], limit))
            RULE.write_text(json.dumps({"threshold": limit, "cap": CAP, "target": TARGET, "tuned_on": "2022/23 season, at half-time"}, indent=1), encoding="utf-8")
    # the two rules side by side when they call about as many matches
    share = rows[0]["coverage"]
    s = min(curves["Half-time score only"], key=lambda s: abs(s["coverage"] - share))
    rows.append({"rule": "Half-time score only", "group": "similar coverage"} | s)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "reports" / "decision_rule.csv", index=False)
    print(t.round(3).to_string(index=False))

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": ink})
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for (name, cv), color in zip(curves.items(), ("#257de0", "#f47230")):
        x, y = [s["coverage"] for s in cv], [s["hit_rate"] for s in cv]
        ax.plot(x, y, color=color, lw=2, label=name)
        s = next(s for s in cv if s["threshold"] == picked[name])
        ax.plot(s["coverage"], s["hit_rate"], "o", ms=10, color=color, mec="white", mew=2)
        ax.annotate(f"{s['hit_rate']:.0%} right on\n{s['coverage']:.0%} of matches", (s["coverage"], s["hit_rate"]), color=ink, textcoords="offset points",
                    xytext=(10, 10) if name == "Goal model" else (-10, -34), ha="left" if name == "Goal model" else "right")
    pct = matplotlib.ticker.PercentFormatter(1, 0)
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct); ax.set_xlim(0, 1)
    ax.set_xlabel("Matches with a call", color=ink2); ax.set_ylabel("Calls that were right", color=ink2)
    ax.grid(color=grid, lw=1); ax.set_axisbelow(True); ax.tick_params(colors=ink2, length=0); ax.legend(frameon=False, loc="upper right")
    for k in ax.spines: ax.spines[k].set_visible(False)
    fig.suptitle("Fewer calls, more of them right", x=.08, y=.97, ha="left", fontsize=15, weight="bold")
    fig.text(.08, .885, "Test seasons, calls made at half-time. Dots mark the threshold chosen on the 2022/23 season.", color=ink2, fontsize=10)
    fig.subplots_adjust(top=.85, left=.08, right=.97, bottom=.11)
    fig.savefig(ROOT / "reports" / "decision_rule.png", dpi=150)


if __name__ == "__main__":
    main()
