"""Canlı maçları API-Football'dan alır, tahmin üretir ve kaydeder.

python live.py --kontrol       anahtarı, lig numaralarını ve oran pazarlarını doğrula (3 istek)
python live.py --demo          anahtarsız deneme (samples/ içindeki uydurma maçlar)
python live.py                 şu an oynanan maçlar (1 istek + oranı bilinmeyen maç başına 1 istek)
python live.py --izle 10       10 dakikada bir tekrarla
python live.py --sonuc         biten maçların sonucunu al, tahminleri puanla
"""
import argparse, json, math, os, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from model import GoalModel, markets, odds_to_lambdas

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "live"
BASE = "https://v3.football.api-sports.io"
# API-Football lig kimlikleri; modelin eğitildiği büyük ligler
LEAGUES = {39: "İngiltere", 140: "İspanya", 135: "İtalya", 78: "Almanya", 61: "Fransa", 203: "Türkiye",
           88: "Hollanda", 94: "Portekiz", 144: "Belçika", 40: "İngiltere 2", 197: "Yunanistan", 179: "İskoçya"}
MS, AU = "Match Winner", "Goals Over/Under"  # API'deki pazar adları
DONE = {"FT", "AET", "PEN"}


class ApiError(RuntimeError):
    pass


def api_key():
    key = os.environ.get("API_FOOTBALL_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("API_FOOTBALL_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise ApiError("API anahtarı yok. .env.example dosyasını .env adıyla kopyalayıp anahtarını içine yaz (ya da --demo dene).")
    return key


class Api:
    def __init__(self, key, reserve=5):
        self.key, self.reserve, self.left, self.used, self.minute = key, reserve, None, 0, None

    def get(self, path, **params):
        if self.left is not None and self.left <= self.reserve:
            raise ApiError(f"günlük istek hakkı bitmek üzere ({self.left} kaldı), durdum")
        if self.left is None and self.used >= 90:  # API kalan hakkı bildirmiyorsa kendimiz sayalım
            raise ApiError("bu çalıştırmada 90 istek yapıldı, istek hakkı bilinmediği için durdum")
        if self.minute is not None and self.minute <= 1:  # dakikalık sınırı aşan hesap engellenebiliyor
            print("dakikalık istek sınırına gelindi, 60 sn bekleniyor")
            time.sleep(60)
        self.used += 1
        req = urllib.request.Request(f"{BASE}/{path}?{urllib.parse.urlencode(params)}", headers={"x-apisports-key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                left = r.headers.get("x-ratelimit-requests-remaining")
                self.left = int(left) if left and left.isdigit() else self.left
                per_min = r.headers.get("x-ratelimit-remaining")
                self.minute = int(per_min) if per_min and per_min.isdigit() else None
                body = json.load(r)
        except urllib.error.HTTPError as e:
            raise ApiError(f"API {e.code} döndürdü ({path})") from None
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            raise ApiError(f"API'ye ulaşılamadı: {getattr(e, 'reason', e)}") from None
        if body.get("errors"):  # API hataları 200 koduyla da gelebiliyor
            raise ApiError(f"API hatası: {body['errors']}")
        return body["response"]


class DemoApi:
    left = None

    def get(self, path, **params):
        d = json.loads((ROOT / "samples" / "demo.json").read_text(encoding="utf-8"))
        return d["odds"].get(str(params["fixture"]), []) if path == "odds" else d["fixtures"]


def parse_odds(response):
    """Bet365 varsa o, yoksa her iki pazarı da veren ilk şirket. -> [1, X, 2, üst, alt] ya da None"""
    books = [b for r in response for b in r.get("bookmakers", [])]
    for b in sorted(books, key=lambda b: b.get("name") != "Bet365"):
        v = {(bet.get("name"), x["value"]): float(x["odd"]) for bet in b.get("bets", []) if bet.get("name") in (MS, AU) for x in bet["values"]}
        out = [v.get(k) for k in ((MS, "Home"), (MS, "Draw"), (MS, "Away"), (AU, "Over 2.5"), (AU, "Under 2.5"))]
        if all(o and o > 1 for o in out):
            return out
    return None


def match_minute(status):
    """Modelin anladığı dakika; tahmin yapılamayan durumlarda None."""
    s, e = status.get("short"), status.get("elapsed")
    if s == "HT":
        return 45
    if e is None or s not in ("1H", "2H"):
        return None
    return min(e, 45) if s == "1H" else min(max(e, 45), 89)


def predict(model, odds, minute, hh, ha):
    lam = odds_to_lambdas(*odds)[0]
    if np.isnan(lam).any():
        return None
    return {k: round(float(v[0]), 4) for k, v in markets(model.live(*lam, minute, hh, ha), hh, ha).items()}


def load_odds():
    f = DATA / "odds.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def append(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read(name):
    f = DATA / name
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def tick(api, model, all_leagues=False, max_odds=8, save=True):
    """Bir tur: canlı maçlar -> oranlar (bir kez çekilip saklanır) -> tahmin."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cache, out, asked, waiting = load_odds() if save else {}, [], 0, 0
    try:
        for m in api.get("fixtures", live="all"):
            fx, lg = m["fixture"], m["league"]
            minute = match_minute(fx["status"])
            if minute is None or not (all_leagues or lg["id"] in LEAGUES):
                continue
            fid = str(fx["id"])
            if fid not in cache:
                if asked >= max_odds:
                    waiting += 1
                    continue
                asked += 1
                cache[fid] = parse_odds(api.get("odds", fixture=fx["id"]))
            hh, ha = m["goals"]["home"] or 0, m["goals"]["away"] or 0
            p = cache[fid] and predict(model, cache[fid], minute, hh, ha)
            if not p:
                continue
            ev = m.get("events") or []
            out.append({"zaman": now, "mac_id": fx["id"], "tarih": fx["date"][:10], "lig": lg["name"],
                        "ev": m["teams"]["home"]["name"], "dep": m["teams"]["away"]["name"], "durum": fx["status"]["short"],
                        "dakika": minute, "skor": [hh, ha], "oran": cache[fid], "tahmin": p,
                        "kirmizi": sum((e.get("detail") or "").lower() in ("red card", "second yellow card") for e in ev),
                        "olaylar": [{"dk": e["time"]["elapsed"], "uz": e["time"].get("extra"), "takim": e["team"]["name"],
                                     "tur": e["type"], "detay": e.get("detail")} for e in ev if e["type"] in ("Goal", "Card")]})
    finally:  # yarıda kesilse de harcanan istekler boşa gitmesin
        if save:
            DATA.mkdir(parents=True, exist_ok=True)
            (DATA / "odds.json").write_text(json.dumps(cache), encoding="utf-8")
            append("tahminler.jsonl", out)
    return out, waiting


def show(rows, waiting, left):
    if not rows:
        print("Şu an tahmin yapılabilecek canlı maç yok (seçili liglerde maç ya da oran bulunamadı).")
    for r in rows:
        p = r["tahmin"]
        print(f"\n{r['dakika']:>2}'  {r['ev']} {r['skor'][0]}-{r['skor'][1]} {r['dep']}  ({r['lig']})")
        print(f"     1 %{100*p['1']:.0f}  X %{100*p['X']:.0f}  2 %{100*p['2']:.0f}  |  2.5 üst %{100*p['ust_2.5']:.0f}  |  KG var %{100*p['kg_var']:.0f}  |  gol daha olur %{100*p['gol_olur']:.0f}")
        if r["kirmizi"]:
            print("     ! Kırmızı kart var; model bunu hesaba katmıyor.")
    if waiting: print(f"\n{waiting} maçın oranı bu tur çekilmedi (--max-oran sınırı).")
    if left is not None: print(f"\nKalan günlük istek: {left}")


def truth(h, a, hh, ha):
    return {"1": h > a, "X": h == a, "2": h < a, "ust_2.5": h + a > 2.5, "kg_var": h > 0 and a > 0, "gol_olur": h + a > hh + ha}


def settle(api):
    """Biten maçların 90 dakika sonucunu tarih başına 1 istekle alır."""
    known = {r["mac_id"] for r in read("sonuclar.jsonl")}
    todo = {}
    for r in read("tahminler.jsonl"):
        if r["mac_id"] not in known:
            todo.setdefault(r["tarih"], set()).add(r["mac_id"])
    for day, ids in sorted(todo.items()):
        try:
            res = api.get("fixtures", date=day)
        except ApiError as e:
            print(f"{day}: {e}")
            continue
        append("sonuclar.jsonl", [{"mac_id": m["fixture"]["id"], "skor": [m["score"]["fulltime"]["home"], m["score"]["fulltime"]["away"]]}
                                  for m in res if m["fixture"]["id"] in ids and m["fixture"]["status"]["short"] in DONE
                                  and m["score"]["fulltime"]["home"] is not None])
    report()


def report():
    final = {r["mac_id"]: r["skor"] for r in read("sonuclar.jsonl")}
    rows = [r for r in read("tahminler.jsonl") if r["mac_id"] in final]
    if not rows:
        return print("Henüz puanlanacak biten maç yok.")
    print(f"{len({r['mac_id'] for r in rows})} maç, {len(rows)} tahmin (aynı maçın tahminleri birbirinden bağımsız değildir)")
    ys = [(r["tahmin"], truth(*final[r["mac_id"]], *r["skor"])) for r in rows]
    ll = lambda q: -math.log(max(q, 1e-9))
    print(f"{'pazar':<12}{'isabet':>8}{'log kaybı':>11}")
    top = [max("1X2", key=p.get) for p, _ in ys]
    print(f"{'maç sonucu':<12}{np.mean([y[t] for t, (_, y) in zip(top, ys)]):>8.3f}{np.mean([ll(sum(p[k] for k in '1X2' if y[k])) for p, y in ys]):>11.3f}")
    for k in ("ust_2.5", "kg_var", "gol_olur"):
        print(f"{k:<12}{np.mean([(p[k] > .5) == y[k] for p, y in ys]):>8.3f}{np.mean([ll(p[k] if y[k] else 1 - p[k]) for p, y in ys]):>11.3f}")


def check(api):
    """Doküman yerine API'nin kendisine sor: lig numaraları, pazar adları, canlı yanıt."""
    got = {x["league"]["id"]: f"{x['league']['name']} ({x['country']['name']})" for x in api.get("leagues")}
    print("Ligler (soldaki ad ile sağdaki uyuşmalı):")
    for i, n in LEAGUES.items(): print(f"  {i:>4} {n:<14} -> {got.get(i, 'YOK')}")
    names = {b["name"] for b in api.get("odds/bets")}
    for n in (MS, AU): print(f"Pazar {n!r}: {'var' if n in names else 'YOK'}")
    live = api.get("fixtures", live="all")
    print(f"Canlı maç: {len(live)}, olay bilgisi gelen: {sum(bool(m.get('events')) for m in live)}")
    print(f"Kalan günlük istek: {api.left if api.left is not None else 'API bildirmedi'}")


def main():
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--demo", action="store_true"); a.add_argument("--sonuc", action="store_true"); a.add_argument("--kontrol", action="store_true")
    a.add_argument("--izle", type=int, metavar="DK", help="kaç dakikada bir tekrarlansın")
    a.add_argument("--tum-ligler", action="store_true"); a.add_argument("--max-oran", type=int, default=8, help="tur başına en çok kaç oran isteği")
    v = a.parse_args()
    if v.izle is not None and v.izle < 1: a.error("--izle en az 1 olmalı")
    try:
        api = DemoApi() if v.demo else Api(api_key())
        if v.kontrol and not v.demo: return check(api)
        if v.sonuc and not v.demo: return settle(api)
        model = GoalModel.load(ROOT / "models" / "goal_model.json")
        if v.demo: print("DEMO: maçlar ve oranlar uydurma.")
        while True:
            try:
                show(*tick(api, model, v.tum_ligler, v.max_oran, save=not v.demo), api.left)
            except ApiError as e:
                if not v.izle or "istek hakkı" in str(e): raise
                print(f"{e}; sonraki turda tekrar denenecek")
            if not v.izle or v.demo: break
            time.sleep(v.izle * 60)
    except ApiError as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        print("durduruldu")


if __name__ == "__main__":
    main()
