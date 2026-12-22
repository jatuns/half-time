"""İkinci yarı gol dağılımı: maç öncesi oranlar + ilk yarı skoru -> tüm gol pazarları."""
import json
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.special import gammaln

K = 11  # her takım için 0..10 gol
LINES = (0.5, 1.5, 2.5, 3.5, 4.5)
I, J = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")


def pmf(lam):
    lam = np.asarray(lam, float)[..., None]
    k = np.arange(K)
    p = np.exp(k * np.log(lam) - lam - gammaln(k + 1))
    return p / p.sum(-1, keepdims=True)


def score_matrix(lh, la, rho=0.0):
    """P(ev i gol, deplasman j gol); rho = Dixon-Coles düşük skor düzeltmesi."""
    lh, la = np.atleast_1d(lh).astype(float), np.atleast_1d(la).astype(float)
    m = pmf(lh)[:, :, None] * pmf(la)[:, None, :]
    if rho:
        m[:, 0, 0] *= 1 - lh * la * rho
        m[:, 0, 1] *= 1 + lh * rho
        m[:, 1, 0] *= 1 + la * rho
        m[:, 1, 1] *= 1 - rho
    m = np.clip(m, 1e-15, None)
    return m / m.sum((1, 2), keepdims=True)


_inv = None


def odds_to_lambdas(oh, od, oa, over, under):
    """Marjı temizlenmiş 1X2 ve 2.5 üst/alt oranlarından takımların gol beklentisi."""
    global _inv
    if _inv is None:
        g = np.linspace(np.log(0.08), np.log(6), 90)
        a, b = (x.ravel() for x in np.meshgrid(g, g))
        m = score_matrix(np.exp(a), np.exp(b))
        x = m[:, I > J].sum(1) - m[:, I < J].sum(1)
        y = m[:, I + J < 3].sum(1)
        _inv = LinearNDInterpolator(np.c_[x, y], np.c_[a, b])
    oh, od, oa, over, under = (np.atleast_1d(np.asarray(v, float)) for v in (oh, od, oa, over, under))
    s = 1 / oh + 1 / od + 1 / oa
    return np.exp(_inv(np.c_[(1 / oh - 1 / oa) / s, (1 / under) / (1 / over + 1 / under)]))


def features(own, opp, ht_own, ht_opp):
    """Bir takımın ikinci yarı golleri için özellikler (o takımın gözünden)."""
    d = np.clip(np.asarray(ht_own) - np.asarray(ht_opp), -3, 3)
    t = np.clip(np.asarray(ht_own) + np.asarray(ht_opp), 0, 5)
    lo, lp = np.log(own), np.log(opp)
    cols = [lo, lp] + [(d == k).astype(float) for k in (-3, -2, -1, 1, 2, 3)] + [t, d * (lo - lp)]
    return np.column_stack(cols)


def markets(m, hh, ha):
    """m: kalan gollerin matrisi (N,K,K); hh/ha: şu anki skor. Pazar -> olasılık."""
    hh, ha = np.atleast_1d(hh), np.atleast_1d(ha)
    fh, fa = hh[:, None, None] + I, ha[:, None, None] + J
    p = lambda mask: (m * mask).sum((1, 2))
    out = {"1": p(fh > fa), "X": p(fh == fa), "2": p(fh < fa)}
    for l in LINES:
        out[f"ust_{l}"] = p(fh + fa > l)
    out["kg_var"] = p((fh > 0) & (fa > 0))
    out["gol_olur"] = p(I + J > 0)
    out["kalan_1"], out["kalan_X"], out["kalan_2"] = p(I > J), p(I == J), p(I < J)
    return out


class GoalModel:
    def __init__(self, params):
        self.p = params

    @classmethod
    def load(cls, path="models/goal_model.json"):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _glm(self, name, x):
        c = self.p[name]
        return np.exp(c["b0"] + x @ np.array(c["b"]))

    def second_half(self, lh, la, hh, ha):
        """Maç geneli gol beklentisi + devre skoru -> ikinci yarı gol beklentisi."""
        return (self._glm("home2", features(lh, la, hh, ha)),
                self._glm("away2", features(la, lh, ha, hh)))

    def first_half(self, lh, la):
        x = np.column_stack([np.log(lh), np.log(la)])
        return self._glm("home1", x), self._glm("away1", x[:, ::-1])

    def halftime(self, lh, la, hh, ha):
        return score_matrix(*self.second_half(lh, la, hh, ha), self.p["rho"])

    def live(self, lh, la, minute, hh, ha):
        """Tek maç, herhangi bir dakika. Yarı içinde sabit gol hızı VARSAYAR (yaklaşık).
        2. yarıda devre skoru yerine anlık skor kullanılır."""
        lh, la = np.atleast_1d(lh), np.atleast_1d(la)
        if minute >= 45:
            f = max(90 - minute, 0) / 45
            a, b = self.second_half(lh, la, np.array([hh]), np.array([ha]))
            return score_matrix(np.maximum(a * f, 1e-9), np.maximum(b * f, 1e-9), self.p["rho"] * f)
        # 1. yarı: olası her devre skoru üzerinden topla
        a, b = self.first_half(lh, la)
        f = (45 - minute) / 45
        first = score_matrix(a * f, b * f)[0]
        n = 7
        i, j = (x.ravel() for x in np.meshgrid(range(n), range(n), indexing="ij"))
        second = self.halftime(np.repeat(lh, n * n), np.repeat(la, n * n), hh + i, ha + j)
        out = np.zeros((K, K))
        for a_, b_, s in zip(i, j, second):
            out[a_:, b_:] += first[a_, b_] * s[:K - a_, :K - b_]
        return (out / out.sum())[None]
