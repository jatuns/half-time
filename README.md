# half-time: devre arası gol modeli

Maç öncesi oranlara ve anlık skora bakıp maçın nasıl biteceğini tahmin eder. Eğlence ve merak projesidir, bahis tavsiyesi değildir.

![Maç boyunca kazanma olasılığı](reports/canli_olasilik.png)

## Nasıl çalışır?

1. 1X2 ve 2.5 üst/alt oranlarından marj temizlenir, iki takımın gol beklentisi çıkarılır.
2. Poisson regresyonu, bu beklenti ve devre skorundan ikinci yarı gol beklentisini tahmin eder.
3. Sonuç bir skor matrisidir. Maç sonucu, üst/alt, karşılıklı gol, geri dönüş ve olası skorların hepsi aynı matristen okunur, bu yüzden birbiriyle çelişmez.

## Sonuçlar

Eğitim: 2005 - Haziran 2022 (125.955 maç). Model seçimi: 2022/23 (7.557 maç). Test: Temmuz 2023 - Eylül 2026 (22.961 maç).

| Pazar (devre arasında) | Model isabeti | Sadece devre skoruna bakan tablo | Hep en sık sonucu söylemek |
|---|---|---|---|
| Maç sonucu (1/X/2) | %61,4 | %58,8 | %43,3 |
| 2.5 üst/alt* | %71,1 | %70,1 | %54,6 |
| Karşılıklı gol* | %64,2 | %61,2 | %57,5 |
| 2. yarının sonucu | %43,6 | %38,2 | %37,1 |
| 2. yarıda gol olur mu | %78,9 | %78,9 | %78,9 |

\* Devrede sonucu zaten belli olmuş maçlar çıkarıldı.

- "İlk yarıda gol varsa üst" kuralı aynı maçlarda %67,2 tutturuyor, model %71,1.
- En olası skor %22,8 tutuyor; "skor hiç değişmez" demek %21,1.
- LightGBM de denendi, doğrulama sezonunda bu sade modeli geçemedi.
- Tüm pazarlar: `reports/test_pazarlar.csv`, ligler: `reports/lig_karnesi.csv`.

![Kalibrasyon](reports/kalibrasyon.png)

## Sınırlar

- Bilginin çoğu maç öncesi oranlardan geliyor. Devre skorunun gol *hızına* etkisi küçük.
- Veride canlı oran yok. Modelin bahis şirketini yenip yenmediği **ölçülmedi**.
- Veride gol dakikası yok. 45 dışındaki dakikalar, gollerin yarı içinde eşit dağıldığını varsayar ve test edilmedi. Uzatma dakikaları ve kırmızı kart hesaba katılmaz.

## Kullanım

Veriyi [xgabora/Club-Football-Match-Data](https://github.com/xgabora/Club-Football-Match-Data) reposundan (MIT) indirip `data/raw/Matches.csv` olarak koy. Sadece tahmin için veri gerekmez, eğitilmiş model `models/` içinde.

```
pip install -r requirements.txt
python predict.py --oran 1.60 4.00 5.50 --ustalt 1.80 2.00 --skor 0-1 --dakika 45
python train.py        # yeniden eğit ve test et
python charts.py       # grafikler
python test_model.py   # kontroller
python test_live.py
```

## Canlı maçlar

`live.py`, oynanan maçları [API-Football](https://www.api-football.com)'dan alır, tahmin üretir ve maç bitmeden kaydeder. Anahtarsız denemek için `python live.py --demo` (uydurma maçlar).

1. Ücretsiz anahtar al, `.env.example` dosyasını `.env` adıyla kopyalayıp anahtarı içine yaz. `.env` Git'e girmez.
2. `python live.py --kontrol` ile anahtarı, lig numaralarını ve oran pazarlarını doğrula.
3. `python live.py` tek tur, `python live.py --izle 10` 10 dakikada bir.
4. Maçlar bitince `python live.py --sonuc` tahminleri gerçek sonuçla puanlar.

Tüm canlı maçlar 1 istekle gelir; her maçın oranı bir kez, ayrı istekle çekilip saklanır. Ücretsiz plan günde 100 istek verir. Tahminler, gol dakikaları ve kartlar `data/live/` içinde birikir ve Git'e girmez.

Lig numaraları, fikstür ve oranlar gerçek API ile doğrulandı. Oynanan bir maç üzerinde henüz denenmedi.

Ücretsiz planda dakikada 10 istek sınırı var; `live.py` sınıra gelince 60 saniye bekler.

## Model hakkında not

Depodaki model, test bittikten sonra tüm veriyle yeniden eğitilmiştir. Yukarıdaki sonuçlar yalnızca Haziran 2022'ye kadarki veriyle eğitilen sürüme aittir.
