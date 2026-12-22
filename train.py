"""Eğit, doğrulama sezonunda model seç, test sezonlarında ölç."""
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
print(f"ham {n0} -> kullanılan {len(d)} | eğitim {len(tr)} doğrulama {len(va)} test {len(te)} ({te.MatchDate.min().date()}..{te.MatchDate.max().date()})")
A = lambda x, *c: [x[k].to_numpy() for k in c]


def fit_glm(x, y):
    r = PoissonRegressor(alpha=1e-6, max_iter=2000, tol=1e-7).fit(x, y)
    return {"b0": float(r.intercept_), "b": r.coef_.tolist()}


def nll(m, x):  # ikinci yarı skorunun log kaybı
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
# Basit rakip 1: skoru yok say, oranların gol beklentisinin sabit bir payı 2. yarıya düşer
sh, sa = tr.h2.sum() / tr.lh.sum(), tr.a2.sum() / tr.la.sum()

# Rakip 2: LightGBM (daha çok özellik)
def lx(x):
    f = x[["lh", "la", "HTHome", "HTAway", "HomeElo", "AwayElo", "Form5Home", "Form5Away"]].copy()
    f["ip_draw"] = 1 / x.OddDraw
    f["lig"] = pd.Categorical(x.Division, categories=sorted(d.Division.unique())).codes
    return f
gb = []
for y in ("h2", "a2"):
    m = lgb.LGBMRegressor(objective="poisson", n_estimators=1500, learning_rate=.03, num_leaves=15, min_child_samples=300,
                          subsample=.8, subsample_freq=1, colsample_bytree=.8, n_jobs=4, random_state=0, verbose=-1)
    m.fit(lx(tr), tr[y], eval_set=[(lx(va), va[y])], callbacks=[lgb.early_stopping(60, verbose=False)], categorical_feature=["lig"])
    gb.append(m)

def matrices(x):
    lh, la, hh, ha = A(x, "lh", "la", "HTHome", "HTAway")
    return {"sabit_pay": score_matrix(lh * sh, la * sa), "glm": glm.halftime(lh, la, hh, ha),
            "lightgbm": score_matrix(gb[0].predict(lx(x)), gb[1].predict(lx(x)), glm.p["rho"])}

print("\nDOĞRULAMA 2. yarı skor log kaybı:", {k: round(nll(m, va).mean(), 5) for k, m in matrices(va).items()}, "rho", round(glm.p["rho"], 4))
T = matrices(te)
print("TEST       2. yarı skor log kaybı:", {k: round(nll(m, te).mean(), 5) for k, m in T.items()})

# --- pazar bazında test ---
def truth(x):
    h, a, h2, a2 = A(x, "FTHome", "FTAway", "h2", "a2")
    y = {"1": h > a, "X": h == a, "2": h < a, "kg_var": (h > 0) & (a > 0), "gol_olur": h2 + a2 > 0,
         "kalan_1": h2 > a2, "kalan_X": h2 == a2, "kalan_2": h2 < a2}
    return y | {f"ust_{l}": h + a > l for l in LINES}

yt, ytr = truth(te), truth(tr)
key = lambda x: x.HTHome.clip(upper=3) * 4 + x.HTAway.clip(upper=3)
def table(name):  # rakip 0: "devre skoru buyken geçmişte ne olmuş" tablosu
    g = pd.DataFrame({"k": key(tr), "y": ytr[name].astype(float)}).groupby("k").y
    return key(te).map((g.sum() + 1) / (g.count() + 3)).to_numpy()

P = {k: markets(m, *A(te, "HTHome", "HTAway")) for k, m in T.items()}
P["devre_tablosu"] = {k: table(k) for k in yt}
ht = (te.HTHome + te.HTAway).to_numpy()
open_ = {f"ust_{l}": ht < l for l in LINES} | {"kg_var": ~((te.HTHome > 0) & (te.HTAway > 0)).to_numpy()}
order = ["devre_tablosu", "sabit_pay", "glm", "lightgbm"]
rows = []
def ci(diff):
    b = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(400)])
    return np.percentile(b, [2.5, 97.5])
def add(label, names, mask):
    r, loss = {"pazar": label, "n": int(mask.sum())}, {}
    Y = np.column_stack([yt[n][mask] for n in names])
    if len(names) == 1: Y = np.c_[Y, ~Y]
    for k in order:
        q = np.column_stack([P[k][n][mask] for n in names])
        if len(names) == 1: q = np.c_[q, 1 - q]
        q = np.clip(q / q.sum(1, keepdims=True), 1e-9, 1)
        loss[k] = -np.log(q[Y.astype(bool)])
        r[k] = loss[k].mean()
        if k in ("devre_tablosu", "glm"): r["isabet_" + k] = (q.argmax(1) == Y.argmax(1)).mean()
    r["taban"] = Y.mean(0).max()
    r["kazanc_lo"], r["kazanc_hi"] = ci(loss["devre_tablosu"] - loss["glm"])
    rows.append(r)
allm = np.ones(len(te), bool)
add("Maç sonucu", ["1", "X", "2"], allm)
for l in LINES: add(f"{l} üst*", [f"ust_{l}"], open_[f"ust_{l}"])
add("KG var*", ["kg_var"], open_["kg_var"])
add("2. yarı gol olur", ["gol_olur"], allm)
add("2. yarı sonucu", ["kalan_1", "kalan_X", "kalan_2"], allm)
R = pd.DataFrame(rows); R.to_csv("reports/test_pazarlar.csv", index=False)
print("\nTEST (log kaybı, düşük iyi; * = devrede henüz belli olmayan maçlar; taban = hep en sık sonucu söyle)")
print(R.round(4).to_string(index=False))

# senin kuralın: devrede gol varsa üst, yoksa alt
g = P["glm"]["ust_2.5"]
o = open_["ust_2.5"]
for nm, mk in (("tüm maçlar", allm), ("henüz belli olmayanlar", o)):
    print(f"2.5 üst isabet [{nm}] 'İY gol varsa üst': {((ht > 0) == yt['ust_2.5'])[mk].mean():.3f}  model: {((g > .5) == yt['ust_2.5'])[mk].mean():.3f}")
f = T["glm"].reshape(len(te), -1).argmax(1)
print("en olası skor tam isabet:", round(((f // K == te.h2) & (f % K == te.a2)).mean(), 3), "| skor hiç değişmez dersek:", round(((te.h2 == 0) & (te.a2 == 0)).mean(), 3))
bh = te.HTHome.to_numpy() < te.HTAway.to_numpy(); ba = te.HTHome.to_numpy() > te.HTAway.to_numpy()
cp = np.r_[P["glm"]["1"][bh], P["glm"]["2"][ba]]; cy = np.r_[yt["1"][bh], yt["2"][ba]]
print(f"geri dönüş (devrede geride olan kazanır): gerçek {cy.mean():.3f} model {cp.mean():.3f}")

cal = []
for n in ("1", "X", "2", "ust_2.5", "kg_var", "gol_olur"):
    mk = open_.get(n, allm); q, y = P["glm"][n][mk], yt[n][mk]
    b = pd.qcut(q, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"b": b, "p": q, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    cal.append(t.assign(pazar=n)); print("kalibrasyon hatası", n, round(float((abs(t.p - t.y) * t.n).sum() / t.n.sum()), 4))
pd.concat(cal).to_csv("reports/kalibrasyon.csv")

# lig karnesi: 1X2'de devre tablosuna göre kazanç
q = lambda k: np.clip(np.column_stack([P[k][n] / sum(P[k][z] for z in "1X2") for n in "1X2"]), 1e-9, 1)
Y = np.column_stack([yt[n] for n in "1X2"])
df = pd.DataFrame({"lig": te.Division.to_numpy(), "k": -np.log(q("devre_tablosu")[Y]) + np.log(q("glm")[Y]), "isabet": q("glm").argmax(1) == Y.argmax(1)})
lig = df.groupby("lig").agg(n=("k", "size"), kazanc=("k", "mean"), se=("k", "sem"), isabet=("isabet", "mean")).sort_values("kazanc", ascending=False)
lig.to_csv("reports/lig_karnesi.csv"); print(lig.round(3).to_string())

# canlı kullanım için tüm veriyle yeniden eğit
final = fit_all(d) | {"egitim_sonu": str(d.MatchDate.max().date()), "mac_sayisi": len(d)}
json.dump(final, open("models/goal_model.json", "w", encoding="utf-8"), indent=1)
print("katsayılar ev 2.yarı", np.round(final["home2"]["b"], 3), "dep", np.round(final["away2"]["b"], 3), "rho", round(final["rho"], 4))
