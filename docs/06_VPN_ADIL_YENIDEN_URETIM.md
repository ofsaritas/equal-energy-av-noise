# VPN: yazarların kendi düzeneğinde adil yeniden üretim (2 Aralık 2026)

Ön kayıt: `ai_md/vpn_resmi_onkayit.md` (1 Aralık 2026, hiçbir koşu yapılmadan). Kod: `kod/sipn/train_vpn_img.py` (yazarların kamuya açık kodu 1 Aralık 2026'da tarayıcıda okunarak YENİDEN YAZILDI; kopyalanmadı; commit/sürüm kaydı yok: UNVERIFIED hangi commit). Koşucu: `kod/sipn/run_vpn_resmi.sh`. İstatistik: `python -I kod/sipn/vpn_resmi_stats.py` → `result/vpn_resmi_sonuc.md`, `result/vpn_resmi_ozet.json`.

## Kapsam (DONE, 160 / 160 koşu)
Fashion-MNIST ve CIFAR-10; DNN3 ve ResNet18; eğitim A (resmî kod varsayılanı: SGD lr 0.1, momentum 0.9, wd 5e-4, kosinüs, batch 256, 200 epoch) ve B (makale metni: lr 1e-3, 40/100 epoch); yöntemler base, randpix (makalenin "Random" kontrolü), vpn, match; 5 seed (0–4). Çöken 6 koşu (OSError 22; Fashion ResNet18 A match s0–s3, CIFAR ResNet18 A base s3 ve randpix s3) aynı kod ve seed ile baştan koşuldu.

## Sonuçlar (son epoch, gürültü kapalı; ayrıntı: `result/vpn_resmi_sonuc.md`, ek tablosu `tex/tab_vpn_resmi.tex`)
| düzenek | base | randpix | vpn | match | vpn gürültü/girdi (%) | vpn−base (Holm) | vpn−match (Holm) | randpix−base (Holm) |
|---|---|---|---|---|---|---|---|---|
| Fashion DNN3 A | 90.26 | 90.25 | 90.37 | 90.27 | 0.99 | +0.11 (1.00) | +0.10 (1.00) | −0.01 (1.00) |
| Fashion ResNet18 A | 93.44 | 93.90 | 93.42 | 93.46 | 1.45 | −0.02 (1.00) | −0.04 (1.00) | +0.46 (0.008) |
| CIFAR DNN3 A | 54.82 | 56.05 | 54.90 | 54.43 | 1.12 | +0.08 (1.00) | +0.47 (0.885) | +1.24 (0.076) |
| CIFAR ResNet18 A | 84.31 | 85.34 | 83.08 | 83.34 | 1.10 | −1.23 (0.891) | −0.26 (1.00) | +1.04 (1.00) |
| Fashion DNN3 B | 82.52 | 81.25 | 82.51 | 82.51 | 0.17 | −0.01 (0.726) | +0.00 (0.711) | −1.27 (<0.001) |
| Fashion ResNet18 B | 91.07 | 92.35 | 91.06 | 91.17 | 0.29 | −0.01 (1.00) | −0.11 (1.00) | +1.28 (0.012) |
| CIFAR DNN3 B | 42.29 | 40.49 | 42.30 | 42.28 | 0.06 | +0.01 (1.00) | +0.01 (1.00) | −1.80 (<0.001) |
| CIFAR ResNet18 B | 70.54 | 73.67 | 70.81 | 70.90 | 0.30 | +0.26 (1.00) | −0.09 (1.00) | +3.13 (0.001) |

## Ön kayıtlı karara göre
- Üreteç gürültüsü son epoch'ta girdi rms'inin %0.06–1.45'i. "≥ %1 = etkin" tanımına göre 3/8 düzenekte etkin (Fashion ResNet18 A, CIFAR DNN3 A, CIFAR ResNet18 A); Fashion DNN3 A sınırda (%0.99, "etkisiz" sayılır).
- **vpn hiçbir düzenekte base'i veya match'i Holm sonrası geçmedi** (en büyük fark +0.26 / +0.47 puan, Holm p ≥ 0.71). Ön kayıtlı kural: etkin olduğu hâlde match'i geçmeyen düzeneklerde ana iddia güçlenir ("eşdeğer" denmez); etkisiz düzeneklerde olduğu gibi yazılır. Yazılan: "yazarların düzeneğinde de üreteç gürültüsü küçük kaldı ve kazanç vermedi; bu, π-noise'a karşı kanıt değildir".
- randpix (makalenin rastgele kontrolü; gürültü girdinin %60–73'ü): Holm sonrası 3 düzenekte anlamlı artış (Fashion ResNet18 A/B, CIFAR ResNet18 B), 2'de anlamlı düşüş (DNN3 B düzenekleri); yani büyük rastgele gürültü yardım da edebilir zarar da verebilir.
- Etiket sızıntısı: yalnız gürültüyle sınıflandırma tüm düzeneklerde şans düzeyinde (9.6–10.3 / 10); std haritası–piksel korelasyonu −0.17…+0.08.

## Makale ve paper tablosuyla karşılaştırma (sınırlar)
- VPN makalesinin Tablo I baz değerleri (Fashion DNN3 81.57, ResNet18 93.60; CIFAR-10 DNN3 46.92, ResNet18 94.77; 1 Aralık 2026'da okunduğu şekliyle, bu oturumda yeniden doğrulanmadı) bizim A düzeneği değerlerimizden (DNN3 90.26 / 54.82; ResNet18 93.44 / 84.31) farklı: özellikle CIFAR ResNet18'de 94.77 vs 84.31 (artırma yok; makalenin artırma/ön-eğitim kullanıp kullanmadığı doğrulanmadı). Bu fark bu düzeneğin makalenin tablosunu üretmediğini gösterir; hangisinin ayarı farklıydı bilinmiyor.
- Bu bir "yazarlarının sonuçlarını yeniden üretme" iddiası DEĞİLDİR: yalnız "yazarların kod varsayılanlarıyla eğitimde üreteç etkisiz/küçük kaldı".
- Çok-kipli veri, başka üreteç, başka düzenek: NOT_RUN.
- Test seti seçimde kullanılmadı; doğrulama bölümü ayrıldı (resmî kod tüm eğitim kümesini kullanır: sapma).
