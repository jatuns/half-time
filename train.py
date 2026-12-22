"""Train, select the model on the validation season, evaluate on the test seasons."""
import json
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize_scalar
from sklearn.linear_model import PoissonRegressor
from model import *

VALID, TEST = "2022-07-01", "2023-07-01"
rng = np.random.default_rng(0)

d = pd.read_csv("data/raw/Matches.csv", low_memory=False, parse_dates=["MatchDate"])
n0 = len(d)
odd = ["OddHome", "OddDraw", "OddAway", "Over25", "Under25"]
d = d.dropna(subset=["HTHome", "HTAway", "FTHome", "FTAway"] + odd)
d = d[(d[odd] > 1).all(axis=1)]
d = d[(1 / d.OddHome + 1 / d.OddDraw + 1 / d.OddAway).between(1, 1.25) & (1 / d.Over25 + 1 / d.Under25).between(1, 1.25)]
L = odds_to_lambdas(*(d[c] for c in odd))
d["lh"], d["la"] = L[:, 0], L[:, 1]
d = d.dropna(subset=["lh", "la"]).sort_values("MatchDate", kind="stable").reset_index(drop=True)
for c in ("HTHome", "HTAway", "FTHome", "FTAway"):
    d[c] = d[c].astype(int)
d["h2"], d["a2"] = d.FTHome - d.HTHome, d.FTAway - d.HTAway
tr, va, te = d[d.MatchDate < VALID], d[(d.MatchDate >= VALID) & (d.MatchDate < TEST)], d[d.MatchDate >= TEST]
print(f"raw {n0} -> used {len(d)} | train {len(tr)} validation {len(va)} test {len(te)} ({te.MatchDate.min().date()}..{te.MatchDate.max().date()})")
A = lambda x, *c: [x[k].to_numpy() for k in c]


def fit_glm(x, y):
    r = PoissonRegressor(alpha=1e-6, max_iter=2000, tol=1e-7).fit(x, y)
    return {"b0": float(r.intercept_), "b": r.coef_.tolist()}


def nll(m, x):  # log loss of the second-half score
    h, a = A(x, "h2", "a2")
    return -np.log(m[np.arange(len(x)), h.clip(max=K - 1), a.clip(max=K - 1)])


def fit_all(x):
    lh, la, hh, ha = A(x, "lh", "la", "HTHome", "HTAway")
    l = np.column_stack([np.log(lh), np.log(la)])
    p = {"home2": fit_glm(features(lh, la, hh, ha), x.h2), "away2": fit_glm(features(la, lh, ha, hh), x.a2),
         "home1": fit_glm(l, hh), "away1": fit_glm(l[:, ::-1], ha), "rho": 0.0}
    a, b = GoalModel(p).second_half(lh, la, hh, ha)
    p["rho"] = float(minimize_scalar(lambda r: nll(score_matrix(a, b, r), x).mean(), bounds=(-.15, .15), method="bounded").x)
    return p


glm = GoalModel(fit_all(tr))
# Baseline 1: ignore the score; a fixed share of the odds-implied goals falls in the second half
sh, sa = tr.h2.sum() / tr.lh.sum(), tr.a2.sum() / tr.la.sum()

# Challenger: LightGBM with more features
def lx(x):
    f = x[["lh", "la", "HTHome", "HTAway", "HomeElo", "AwayElo", "Form5Home", "Form5Away"]].copy()
    f["ip_draw"] = 1 / x.OddDraw
    f["league"] = pd.Categorical(x.Division, categories=sorted(d.Division.unique())).codes
    return f
gb = []
for y in ("h2", "a2"):
    m = lgb.LGBMRegressor(objective="poisson", n_estimators=1500, learning_rate=.03, num_leaves=15, min_child_samples=300,
                          subsample=.8, subsample_freq=1, colsample_bytree=.8, n_jobs=4, random_state=0, verbose=-1)
    m.fit(lx(tr), tr[y], eval_set=[(lx(va), va[y])], callbacks=[lgb.early_stopping(60, verbose=False)], categorical_feature=["league"])
    gb.append(m)

def matrices(x):
    lh, la, hh, ha = A(x, "lh", "la", "HTHome", "HTAway")
    return {"fixed_share": score_matrix(lh * sh, la * sa), "glm": glm.halftime(lh, la, hh, ha),
            "lightgbm": score_matrix(gb[0].predict(lx(x)), gb[1].predict(lx(x)), glm.p["rho"])}

print("\nVALIDATION second-half score log loss:", {k: round(nll(m, va).mean(), 5) for k, m in matrices(va).items()}, "rho", round(glm.p["rho"], 4))
T = matrices(te)
print("TEST       second-half score log loss:", {k: round(nll(m, te).mean(), 5) for k, m in T.items()})

# --- test results by market ---
def truth(x):
    h, a, h2, a2 = A(x, "FTHome", "FTAway", "h2", "a2")
    y = {"1": h > a, "X": h == a, "2": h < a, "btts": (h > 0) & (a > 0), "another_goal": h2 + a2 > 0,
         "rest_1": h2 > a2, "rest_X": h2 == a2, "rest_2": h2 < a2}
    return y | {f"over_{l}": h + a > l for l in LINES}

yt, ytr = truth(te), truth(tr)
key = lambda x: x.HTHome.clip(upper=3) * 4 + x.HTAway.clip(upper=3)
def table(name):  # baseline 2: historical outcome frequencies for each half-time score
    g = pd.DataFrame({"k": key(tr), "y": ytr[name].astype(float)}).groupby("k").y
    return key(te).map((g.sum() + 1) / (g.count() + 3)).to_numpy()

P = {k: markets(m, *A(te, "HTHome", "HTAway")) for k, m in T.items()}
P["halftime_table"] = {k: table(k) for k in yt}
ht = (te.HTHome + te.HTAway).to_numpy()
open_ = {f"over_{l}": ht < l for l in LINES} | {"btts": ~((te.HTHome > 0) & (te.HTAway > 0)).to_numpy()}
order = ["halftime_table", "fixed_share", "glm", "lightgbm"]
rows = []
def ci(diff):
    b = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(400)])
    return np.percentile(b, [2.5, 97.5])
def add(label, names, mask):
    r, loss = {"market": label, "n": int(mask.sum())}, {}
    Y = np.column_stack([yt[n][mask] for n in names])
    if len(names) == 1: Y = np.c_[Y, ~Y]
    for k in order:
        q = np.column_stack([P[k][n][mask] for n in names])
        if len(names) == 1: q = np.c_[q, 1 - q]
        q = np.clip(q / q.sum(1, keepdims=True), 1e-9, 1)
        loss[k] = -np.log(q[Y.astype(bool)])
        r[k] = loss[k].mean()
        if k in ("halftime_table", "glm"): r["accuracy_" + k] = (q.argmax(1) == Y.argmax(1)).mean()
    r["majority_baseline"] = Y.mean(0).max()
    r["gain_lo"], r["gain_hi"] = ci(loss["halftime_table"] - loss["glm"])
    rows.append(r)
allm = np.ones(len(te), bool)
add("Match result", ["1", "X", "2"], allm)
for l in LINES: add(f"Over {l}*", [f"over_{l}"], open_[f"over_{l}"])
add("Both teams to score*", ["btts"], open_["btts"])
add("Goal in second half", ["another_goal"], allm)
add("Second-half result", ["rest_1", "rest_X", "rest_2"], allm)
R = pd.DataFrame(rows); R.to_csv("reports/test_markets.csv", index=False)
print("\nTEST (log loss, lower is better; * = only matches still undecided at half-time; majority_baseline = always pick the most frequent outcome)")
print(R.round(4).to_string(index=False))

# simple rule: over if there was a first-half goal, otherwise under
g = P["glm"]["over_2.5"]
o = open_["over_2.5"]
for nm, mk in (("all matches", allm), ("undecided at half-time", o)):
    print(f"over 2.5 accuracy [{nm}] 'first-half goal -> over': {((ht > 0) == yt['over_2.5'])[mk].mean():.3f}  model: {((g > .5) == yt['over_2.5'])[mk].mean():.3f}")
f = T["glm"].reshape(len(te), -1).argmax(1)
print("most likely score, exact hits:", round(((f // K == te.h2) & (f % K == te.a2)).mean(), 3), "| predicting no more goals:", round(((te.h2 == 0) & (te.a2 == 0)).mean(), 3))
bh = te.HTHome.to_numpy() < te.HTAway.to_numpy(); ba = te.HTHome.to_numpy() > te.HTAway.to_numpy()
cp = np.r_[P["glm"]["1"][bh], P["glm"]["2"][ba]]; cy = np.r_[yt["1"][bh], yt["2"][ba]]
print(f"comeback (team trailing at half-time wins): actual {cy.mean():.3f} model {cp.mean():.3f}")

cal = []
for n in ("1", "X", "2", "over_2.5", "btts", "another_goal"):
    mk = open_.get(n, allm); q, y = P["glm"][n][mk], yt[n][mk]
    b = pd.qcut(q, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"b": b, "p": q, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    cal.append(t.assign(market=n)); print("calibration error", n, round(float((abs(t.p - t.y) * t.n).sum() / t.n.sum()), 4))
pd.concat(cal).to_csv("reports/calibration.csv")

# league report: 1X2 log-loss gain over the half-time table
q = lambda k: np.clip(np.column_stack([P[k][n] / sum(P[k][z] for z in "1X2") for n in "1X2"]), 1e-9, 1)
Y = np.column_stack([yt[n] for n in "1X2"])
df = pd.DataFrame({"league": te.Division.to_numpy(), "k": -np.log(q("halftime_table")[Y]) + np.log(q("glm")[Y]), "accuracy": q("glm").argmax(1) == Y.argmax(1)})
league = df.groupby("league").agg(n=("k", "size"), gain=("k", "mean"), se=("k", "sem"), accuracy=("accuracy", "mean")).sort_values("gain", ascending=False)
league.to_csv("reports/league_report.csv"); print(league.round(3).to_string())

# refit on all data for live use
final = fit_all(d) | {"trained_through": str(d.MatchDate.max().date()), "n_matches": len(d)}
json.dump(final, open("models/goal_model.json", "w", encoding="utf-8"), indent=1)
print("coefficients home 2nd half", np.round(final["home2"]["b"], 3), "away", np.round(final["away2"]["b"], 3), "rho", round(final["rho"], 4))
