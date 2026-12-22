import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from model import GoalModel, markets, odds_to_lambdas

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"1": "#257de0", "X": "#f47230", "2": "#00b894"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "axes.axisbelow": True})
pct = matplotlib.ticker.FuncFormatter(lambda v, _: f"%{100 * v:.0f}")

# 1) canlı olasılık - uydurma senaryo, gerçek maç değil
gm = GoalModel.load()
lam = odds_to_lambdas(1.60, 4.0, 5.5, 1.80, 2.00)[0]
goals = [(23, "2"), (58, "1"), (81, "1")]
X, Y = [], []
for t in range(90):
    for upto in ([t - 1, t] if t in dict(goals) else [t]):
        hh = sum(g <= upto and s == "1" for g, s in goals); ha = sum(g <= upto and s == "2" for g, s in goals)
        p = markets(gm.live(*lam, t, hh, ha), hh, ha)
        X.append(t); Y.append([p[k][0] for k in ("1", "X", "2", "ust_2.5")])
Y = np.array(Y)
fig, ax = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True, height_ratios=[2, 1], gridspec_kw={"hspace": .28})
for i, (k, n) in enumerate((("1", "Ev sahibi"), ("X", "Beraberlik"), ("2", "Deplasman"))):
    ax[0].plot(X, Y[:, i], color=C[k], lw=2, label=n, solid_joinstyle="round")
ax[0].legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=3, frameon=False)
ax[1].plot(X, Y[:, 3], color="#6a4ce2", lw=2)
h = a = 0
for g, s in goals:
    h += s == "1"; a += s == "2"
    for x in ax: x.axvline(g, color=INK2, lw=1, zorder=0)
    ax[0].text(g, -.04, f"{g}' gol  {h}-{a}", color=INK2, va="top", ha="center", fontsize=10)
for x in ax:
    x.set_ylim(0, 1.0); x.yaxis.set_major_formatter(pct); x.grid(axis="y", color=GRID, lw=1); x.set_xlim(0, 90)
ax[1].set_title("2.5 üst olasılığı", loc="left", fontsize=11, color=INK); ax[1].set_xlabel("Dakika"); ax[1].set_xticks(range(0, 91, 15))
fig.suptitle("Maç boyunca kazanma olasılığı", x=.125, y=.985, ha="left", fontsize=15, weight="bold")
fig.text(.125, .925, "Örnek senaryo: goller uydurma, gerçek maç değil. Olasılıklar modelin çıktısı; dakika arası değerler yaklaşık.", color=INK2, fontsize=10)
fig.subplots_adjust(top=.84)
fig.savefig("reports/canli_olasilik.png", dpi=150); plt.close(fig)

# 2) kalibrasyon
c = pd.read_csv("reports/kalibrasyon.csv")
names = {"1": "Ev sahibi kazanır", "X": "Beraberlik", "2": "Deplasman kazanır", "ust_2.5": "2.5 üst", "kg_var": "Karşılıklı gol", "gol_olur": "2. yarıda gol olur"}
fig, ax = plt.subplots(2, 3, figsize=(10, 7), sharex=True, sharey=True)
for x, (k, n) in zip(ax.flat, names.items()):
    s = c[c.pazar == k]
    x.plot([0, 1], [0, 1], color=INK2, lw=1.5, dashes=(6, 4))
    x.plot(s.p, s.y, "o", ms=8, color="#257de0", mec="white", mew=1.5)
    x.set_title(n, loc="left", fontsize=11); x.grid(color=GRID, lw=1); x.set_xlim(0, 1); x.set_ylim(0, 1)
    x.xaxis.set_major_formatter(pct); x.yaxis.set_major_formatter(pct)
fig.supxlabel("Modelin verdiği olasılık", fontsize=11, color=INK2); fig.supylabel("Gerçekleşme oranı", fontsize=11, color=INK2)
fig.suptitle("Model %60 dediğinde gerçekten %60 mı oluyor?", x=.09, ha="left", fontsize=15, weight="bold")
fig.text(.09, .915, "Test sezonları, devre arası tahminleri. Kesikli çizgi kusursuz tahmin; her nokta maçların onda biri.", color=INK2, fontsize=10)
fig.subplots_adjust(top=.85, left=.09, right=.97, bottom=.09)
fig.savefig("reports/kalibrasyon.png", dpi=150)
