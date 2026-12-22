"""Load and clean the historical matches."""
import pandas as pd
from config import ROOT
from model import odds_to_lambdas

VALID, TEST = "2022-07-01", "2023-07-01"  # start of the validation and test periods
ODDS = ["OddHome", "OddDraw", "OddAway", "Over25", "Under25"]


def load_matches():
    d = pd.read_csv(ROOT / "data" / "raw" / "Matches.csv", low_memory=False, parse_dates=["MatchDate"])
    n_raw = len(d)
    d = d.dropna(subset=["HTHome", "HTAway", "FTHome", "FTAway"] + ODDS)
    d = d[(d[ODDS] > 1).all(axis=1)]
    d = d[(1 / d.OddHome + 1 / d.OddDraw + 1 / d.OddAway).between(1, 1.25) & (1 / d.Over25 + 1 / d.Under25).between(1, 1.25)]
    lam = odds_to_lambdas(*(d[c] for c in ODDS))
    d["lh"], d["la"] = lam[:, 0], lam[:, 1]
    d = d.dropna(subset=["lh", "la"]).sort_values("MatchDate", kind="stable").reset_index(drop=True)
    for c in ("HTHome", "HTAway", "FTHome", "FTAway"):
        d[c] = d[c].astype(int)
    d["h2"], d["a2"] = d.FTHome - d.HTHome, d.FTAway - d.HTAway
    return d, n_raw
