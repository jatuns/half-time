"""python test_live.py  (ağ ve anahtar gerektirmez)"""
import io, json, tempfile, urllib.request
from pathlib import Path
import live
from model import GoalModel

M = GoalModel.load()

class Fake(live.DemoApi):
    def __init__(self): self.calls = []
    def get(self, path, **p):
        self.calls.append(path)
        if "date" in p:
            r = super().get("fixtures")
            for m in r: m["fixture"]["status"]["short"] = "FT"; m["score"]["fulltime"] = {"home": 2, "away": 1}
            return r
        return super().get(path, **p)

def test_akis():
    with tempfile.TemporaryDirectory() as t:
        live.DATA = Path(t)
        a = Fake(); rows, _ = live.tick(a, M)
        assert [r["mac_id"] for r in rows] == [1, 2]      # 3: oran yok, 4: penaltılar
        assert abs(rows[0]["tahmin"]["1"] - .231) < .002  # predict.py ile aynı
        assert rows[1]["kirmizi"] == 1 and len(rows[1]["olaylar"]) == 3
        assert a.calls.count("odds") == 3
        live.tick(a, M); assert a.calls.count("odds") == 3  # oranlar saklandı
        live.settle(a); live.settle(a)
        assert len(live.read("sonuclar.jsonl")) == 2 and len(live.read("tahminler.jsonl")) == 4

def test_oran_siniri():
    with tempfile.TemporaryDirectory() as t:
        live.DATA = Path(t)
        rows, wait = live.tick(Fake(), M, max_odds=1)
        assert len(rows) == 1 and wait == 2

def test_oran_secimi():
    r = json.loads(Path("samples/demo.json").read_text(encoding="utf-8"))["odds"]["1"]
    assert live.parse_odds(r) == [1.6, 4.0, 5.5, 1.8, 2.0]
    r[0]["bookmakers"].append(json.loads(json.dumps(r[0]["bookmakers"][0]).replace('"1.6"', '"1.5"').replace('"Demo"', '"Bet365"')))
    assert live.parse_odds(r)[0] == 1.5 and live.parse_odds([]) is None

def test_dakikalik_sinir():
    class R(io.BytesIO):
        headers = {"x-ratelimit-remaining": "1"}
    old, slept = (urllib.request.urlopen, live.time.sleep), []
    try:
        urllib.request.urlopen = lambda *a, **k: R(b'{"errors": [], "response": []}')
        live.time.sleep = slept.append
        api = live.Api("test"); api.get("fixtures"); assert slept == []
        api.get("fixtures"); assert slept == [60]
    finally:
        urllib.request.urlopen, live.time.sleep = old

def test_dakika():
    f = lambda s, e: live.match_minute({"short": s, "elapsed": e})
    assert [f("1H", 47), f("HT", 45), f("2H", 90), f("ET", 100), f("NS", None)] == [45, 45, 89, None, None]

def test_api_hatasi_ve_kota():
    class R(io.BytesIO):
        headers = {"x-ratelimit-requests-remaining": "3"}
    old = urllib.request.urlopen
    try:
        api = live.Api("test")
        urllib.request.urlopen = lambda *a, **k: R(json.dumps({"errors": [], "response": [1]}).encode())
        assert api.get("fixtures", live="all") == [1] and api.left == 3
        for a in (api, live.Api("test")):  # kota doldu / 200 içinde hata
            urllib.request.urlopen = lambda *x, **k: R(json.dumps({"errors": {"token": "hatalı"}, "response": []}).encode())
            try: a.get("fixtures"); assert False
            except live.ApiError: pass
    finally:
        urllib.request.urlopen = old

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
