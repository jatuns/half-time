"""Örnek: python predict.py --oran 1.60 4.00 5.50 --ustalt 1.80 2.00 --skor 0-1 --dakika 45"""
import argparse
import numpy as np
from model import GoalModel, K, LINES, markets, odds_to_lambdas


def main():
    a = argparse.ArgumentParser(description="Maç öncesi oran + anlık skordan maç sonu olasılıkları")
    a.add_argument("--oran", nargs=3, type=float, required=True, metavar=("1", "X", "2"), help="maç öncesi 1X2 oranları")
    a.add_argument("--ustalt", nargs=2, type=float, required=True, metavar=("UST", "ALT"), help="maç öncesi 2.5 üst/alt oranları")
    a.add_argument("--skor", default="0-0", help="anlık skor, ör. 1-0")
    a.add_argument("--dakika", type=int, default=45, help="0-89; 45 = devre arası (en güvenilir)")
    v = a.parse_args()
    try:
        hh, ha = map(int, v.skor.split("-"))
    except ValueError:
        a.error("skor 1-0 biçiminde olmalı")
    if min(v.oran + v.ustalt) <= 1 or not 0 <= v.dakika < 90 or min(hh, ha) < 0:
        a.error("oranlar 1'den büyük, dakika 0-89 arası, skor negatif olmayan sayılar olmalı")
    lam = odds_to_lambdas(*v.oran, *v.ustalt)[0]
    if np.isnan(lam).any():
        a.error("bu oranlar birbiriyle tutarlı değil, gol beklentisi hesaplanamadı")
    m = GoalModel.load().live(*lam, v.dakika, hh, ha)
    p = {k: x[0] for k, x in markets(m, hh, ha).items()}
    print(f"{v.dakika}. dakika, skor {hh}-{ha} | maç öncesi gol beklentisi {lam[0]:.2f} - {lam[1]:.2f}\n")
    row = lambda n, x: print(f"  {n:<24}%{100 * x:5.1f}")
    print("Maç sonucu"); [row(n, p[k]) for n, k in (("Ev sahibi", "1"), ("Beraberlik", "X"), ("Deplasman", "2"))]
    print("Goller"); [row(f"{l} üst", p[f"ust_{l}"]) for l in LINES]
    row("Karşılıklı gol var", p["kg_var"]); row("Bir gol daha olur", p["gol_olur"])
    print("Maçın kalanını kim kazanır"); [row(n, p["kalan_" + k]) for n, k in (("Ev sahibi", "1"), ("Berabere", "X"), ("Deplasman", "2"))]
    if hh != ha:
        print("Geri dönüş"); row("Geride olan kazanır", p["1"] if hh < ha else p["2"])
    print("En olası maç sonu skorları")
    for i in np.argsort(-m[0].ravel())[:5]:
        row(f"{hh + i // K}-{ha + i % K}", m[0].flat[i])


if __name__ == "__main__":
    main()
