"""Compare the goal model, Jev alone and Jev with the model on past matches at half-time.

python backtest_jev.py --n 300      two Jev calls per match; answers are saved, so a rerun only pays for new matches
python backtest_jev.py --dry-run    show one request and the estimated cost without calling Jev
"""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import jev
from config import ROOT
from dataset import ODDS, TEST, load_matches
from model import GoalModel, markets

SAVED = ROOT / "data" / "live" / "jev_backtest.jsonl"
METHODS = {"model": "Goal model", "alone": "Jev alone", "with_model": "Jev + goal model"}


def sample(n):
    d, _ = load_matches()
    d = d[d.MatchDate >= TEST].sample(frac=1, random_state=0).head(n)  # a larger n extends the same sample
    hh, ha = d.HTHome.to_numpy(), d.HTAway.to_numpy()
    # the version trained only on data from before the test period
    p = markets(GoalModel.load(ROOT / "models" / "goal_model_train.json").halftime(d.lh.to_numpy(), d.la.to_numpy(), hh, ha), hh, ha)
    return [{"id": int(i), "odds": [float(m[c]) for c in ODDS], "ht": [int(m.HTHome), int(m.HTAway)], "ft": [int(m.FTHome), int(m.FTAway)],
             "model": {k: float(p[k][j]) for k in ("1", "X", "2", "over_2.5", "btts")}} for j, (i, m) in enumerate(d.iterrows())]


def losses(p, ht, ft):
    """Log loss and hit per market; markets decided at half-time are skipped."""
    (hh, ha), (h, a) = ht, ft
    ll = lambda q: -np.log(np.clip(q, .01, .99))
    r = "1" if h > a else "X" if h == a else "2"
    out = {"Match result": (ll(p[r]), max("1X2", key=p.get) == r)}
    if hh + ha < 3: out["Over 2.5"] = (ll(p["over_2.5"] if h + a > 2 else 1 - p["over_2.5"]), (p["over_2.5"] > .5) == (h + a > 2))
    if not (hh and ha): out["Both teams to score"] = (ll(p["btts"] if h and a else 1 - p["btts"]), (p["btts"] > .5) == bool(h and a))
    return out


def report(rows):
    rng, table = np.random.default_rng(0), []
    scores = [{m: losses(r["model"] if m == "model" else r["jev"][m], r["ht"], r["ft"]) for m in METHODS} for r in rows]
    for market in ("Match result", "Over 2.5", "Both teams to score"):
        s = [x for x in scores if market in x["model"]]
        base = np.array([x["model"][market][0] for x in s])
        for m, name in METHODS.items():
            l = np.array([x[m][market][0] for x in s]); diff = l - base
            lo, hi = np.percentile(diff[rng.integers(0, len(s), (2000, len(s)))].mean(1), [2.5, 97.5])
            table.append({"market": market, "method": name, "matches": len(s), "accuracy": np.mean([x[m][market][1] for x in s]),
                          "log_loss": l.mean(), "vs_model": diff.mean(), "ci_low": lo, "ci_high": hi})
    t = pd.DataFrame(table)
    print("Log loss: lower is better. vs_model below 0 means better than the goal model; the 95% interval should exclude 0.")
    print(t.round(4).to_string(index=False))
    made = [r for r in rows if r["jev"]["pick"] != "pass"]
    print(f"\nPicks: Jev made one in {len(made)} of {len(rows)} matches")
    if made:
        print(f"  Jev's pick was right:                {np.mean([jev.pick_hit(r['jev']['pick'], *r['ft']) for r in made]):.3f}")
        print(f"  model's top pick, same matches:      {np.mean([jev.pick_hit(jev.model_pick(r['model'], *r['ht']), *r['ft']) for r in made]):.3f}")
    return t


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--n", type=int, default=300, help="number of matches"); a.add_argument("--dry-run", action="store_true")
    v = a.parse_args()
    if v.n < 1: a.error("--n must be at least 1")
    rows = sample(v.n)
    saved = {}
    if SAVED.exists():
        saved = {(r["id"], r["version"]): r["jev"] for r in map(json.loads, SAVED.read_text(encoding="utf-8").splitlines())}
    todo = [r for r in rows if (r["id"], jev.MODEL) not in saved]
    body = lambda r, m: json.dumps([jev.build_state(r["odds"], 45, *r["ht"], model=m), jev.build_questions(*r["ht"], bool(m))])
    tokens = sum(len(body(r, None)) + len(body(r, r["model"])) for r in todo) / 3
    print(f"{len(rows)} matches, {len(todo)} new: about {tokens:,.0f} tokens, roughly ${tokens / 1e6 * jev.USD_PER_MTOK:.3f}")
    if v.dry_run:
        r = rows[0]
        return print(json.dumps({"state": jev.build_state(r["odds"], 45, *r["ht"], model=r["model"]), "questions": jev.build_questions(*r["ht"], True)}, indent=1))
    try:
        if todo:
            client = jev.Jev()
            work = lambda r: (r["id"], jev.decide(client, r["odds"], 45, *r["ht"], r["model"]))
            SAVED.parent.mkdir(parents=True, exist_ok=True)
            first = work(todo[0])  # fail early on a bad key instead of once per match
            with open(SAVED, "a", encoding="utf-8") as f, ThreadPoolExecutor(6) as pool:
                def keep(res):
                    saved[(res[0], jev.MODEL)] = res[1]
                    f.write(json.dumps({"id": res[0], "version": jev.MODEL, "jev": res[1]}) + "\n"); f.flush()
                keep(first)
                for res in pool.map(work, todo[1:]): keep(res)
            print(f"Used {client.tokens:,} tokens, about ${client.tokens / 1e6 * jev.USD_PER_MTOK:.4f}\n")
    except jev.JevError as e:
        sys.exit(str(e))
    for r in rows: r["jev"] = saved[(r["id"], jev.MODEL)]
    report(rows).to_csv(ROOT / "reports" / "jev_backtest.csv", index=False)


if __name__ == "__main__":
    main()
