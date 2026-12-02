# DC bileşeni ve spektrum — ölçüm ve nedensel müdahale (2 Aralık 2026)

## 1. Ölçüm (DONE; `kod/audit/dc_spectrum.py` → `result/audit/dc_spectrum.{md,json}`)
Eğitim kümesinden rastgele (seed 0) 384 örnek/veri seti; girdi, modelin gördüğü ön işlenmiş tensör (CREMA-D/AVE/VGG: orta kare + ImageNet normalizasyonu; spektrogramlar depolandığı gibi, zaten log-ölçekli). Bant tanımı `exact_energy.radial_bands`, K=4; enerji payı Hermitian ağırlıklı Parseval. DC çıkarma = kanal başına uzaysal ortalama çıkarma.

| girdi | DC / toplam enerji | bant 0 (DC dahil) | bant 0 (DC çıkarılmış) |
|---|---|---|---|
| AV-MNIST görüntü | 0.066 | 0.945 | 0.943 |
| AV-MNIST ses | 0.884 | 0.991 | 0.918 |
| CREMA-D görüntü | 0.540 | 0.992 | 0.982 |
| CREMA-D ses | 0.760 | 0.985 | 0.935 |
| AVE görüntü | 0.266 | 0.972 | 0.961 |
| AVE ses | 0.564 | 0.933 | 0.847 |
| VGGSound-30 görüntü | 0.298 | 0.968 | 0.945 |
| VGGSound-30 ses | 0.546 | 0.934 | 0.854 |

Bulgular (yalnız bu örneklem ve bant tanımı için geçerli):
1. **Makaledeki "düşük bant %94.6–99.5" aralığı bu yeniden ölçümle birebir örtüşmüyor**: burada (Hermitian ağırlıklı, gerçek-uzay enerji payı, eğitim kümesinden rastgele 384 örnek) DC dahil bant 0 payı 93.3–99.2 %. Bant tanımı eski (`models.radial_bands`) ve yeni (`exact_energy.radial_bands`) kodda AYNI (4 çözünürlükte bant boyutları birebir eşit, kontrol edildi). Fark bu yüzden örneklemden (eski betik ilk n örnek) ve/veya eski `spectrum.py`'nin güç payını rfft katsayıları üzerinden Hermitian ağırlık uygulamadan hesaplamasından gelir; hangisi olduğu ayrıştırılmadı (UNVERIFIED). Makale sayısı kendi betiğinden yeniden üretiliyor (tutarsızlık yok), ama gerçek-uzay enerji payı olarak ifade edilecekse bu ölçümle güncellenmeli.
2. **DC çıkarılınca iddia sürüyor ama zayıflıyor**: DC dışı en düşük bandın payı 84.7–98.2 %. Spektrogramlarda DC (ortalama düzey) toplam enerjinin %54–88'ini taşıyor (log-spektrogramın ortalama düzeyi), dolayısıyla "düşük bant" payının büyük kısmı spektrogramlarda ortalama düzeydir, görüntü yapısı değildir. AV-MNIST görüntüde DC payı küçük (0.066), yani oradaki yoğunluk gerçek düşük-frekans yapıdan.
3. Eksen ayrık: DC çıkarıldıktan sonra enerji hem satır hem sütun ekseninde düşük frekanstadır (spektrogramda her iki eksende ≥ 0.91; AVE/VGG sesinde en düşük). Zaman-ekseni ve frekans-ekseni modülasyonu ayrı eğitim müdahalesiyle test edilmedi (NOT_RUN). Radyal bantlar fiziksel ses frekansı değildir.
4. NOT_RUN: log-dönüşümün DC/AC üzerindeki etkisini ayırma (ham güç spektrogramı depolanmadı).

## 2. Nedensel müdahale (eğitim; PROTOCOL_LOCK 2 Aralık kaydı)
Aynı model, aynı s dağılımı, aynı kesin enerji hedefi ve aynı seed'lerle (200–204, AV-MNIST ve AVE) yalnız gürültünün bant/DC dağılımı değişir:
`ex_rand` (beyaz referans), `ex_low` (0.5 bant 0 + 0.5 beyaz), `ex_high` (0.5 bant 3 + 0.5 beyaz), `ex_nolow` (bant 0, DC dahil, dışlanmış), `ex_lowac` (yalnız bant 0, DC çıkarılmış), `ex_dc` (tüm enerji DC'de). Ek olarak `ex_rsn` ve `ex_spec` (Katman 1). Mekanizma ailesi (Holm, m = 5): her biri − `ex_rand`. **Durum: RUNNING/NOT_RUN — sonuç yok;** sonuçlar `result/confirm_v2_sonuc.md`'de ("Mekanizma ailesi") ve bu belgeye eklenecek. Mekanizma iddiasını desteklemiyorsa makalede "korelasyon" olarak kalır.

Test zamanı müdahale analizleri (kaydedilmiş checkpoint'lerle, her bant için kayıp artışı/doğruluk kaybı): `train_v2.py` artık checkpoint kaydediyor (`result/v2_*/ckpt/`); bant başına test-zamanı analiz betiği henüz yazılmadı → NOT_RUN.
