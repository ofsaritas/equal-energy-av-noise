# AV-MNIST, 1. tur sonuçları (27 Kasım 2026)

**Kaynak:** `result/avmnist/*.json` (27 dosya: 9 yöntem × tohum 0, 1, 2). Tablo `kod/sipn/summarize.py` ile üretildi; ham hâli `result/avmnist_ozet_tablo.md`.
**Kod sürümü:** Tüm JSON'larda `code_sha256_16 = 6e6576eadbc2c492` (data.py + models.py + train.py).
**Ortam:** PyTorch 2.5.1+cu121, NVIDIA L40S.
**Ayarlar:** 30 epoch, Adam 1e-3, batch 128. Model, en iyi doğrulama (valid) doğruluğuna göre seçildi. Hiperparametreler **ayarlanmadı**; ayrıntılar `kod/sipn/README.md`'de.

## Ana tablo (test doğruluğu %, ortalama ± örneklem std, n = 3)

| Yöntem | Temiz | Sonda-img | Sonda-aud | Ses gürültü 0.3 | Ses gürültü 0.5 | Ses yok | Görüntü yok |
|---|---|---|---|---|---|---|---|
| none | 70.84 ± 0.27 | 64.69 ± 0.08 | 38.09 ± 2.01 | 55.93 ± 5.43 | 44.28 ± 7.08 | 50.58 ± 1.65 | 21.29 ± 1.60 |
| gauss | 70.89 ± 0.31 | 64.80 ± 0.18 | 38.01 ± 1.65 | 48.01 ± 15.24 | 30.79 ± 14.31 | 35.37 ± 14.64 | 22.69 ± 4.73 |
| moddrop | 71.27 ± 0.45 | 64.83 ± 0.20 | 39.15 ± 0.49 | 54.32 ± 1.00 | 39.07 ± 4.87 | 51.99 ± 1.47 | 26.87 ± 5.78 |
| ogmge | 70.17 ± 0.55 | 63.98 ± 0.66 | 37.66 ± 1.29 | 55.66 ± 4.63 | 41.88 ± 9.04 | 52.70 ± 4.19 | 20.42 ± 2.45 |
| tempo_fwd | 71.24 ± 0.42 | 64.44 ± 0.15 | 38.53 ± 2.18 | 51.49 ± 1.02 | 35.73 ± 1.47 | 41.69 ± 14.33 | 28.36 ± 3.89 |
| pini | 71.04 ± 0.22 | 64.70 ± 0.22 | 38.31 ± 0.60 | 57.12 ± 2.36 | 44.10 ± 9.05 | 49.88 ± 9.50 | 22.73 ± 0.73 |
| **sipn** | **68.70 ± 0.80** | 63.49 ± 1.00 | 32.50 ± 6.49 | 45.81 ± 13.41 | 30.26 ± 24.15 | 55.71 ± 5.38 | 19.06 ± 3.25 |
| sipn_norho | 70.88 ± 0.43 | 64.73 ± 0.06 | 38.89 ± 0.39 | 56.48 ± 1.71 | 42.92 ± 9.37 | 52.06 ± 7.92 | 23.01 ± 1.86 |
| sipn_k1 | 68.83 ± 0.68 | 62.80 ± 1.50 | 33.46 ± 2.11 | 47.15 ± 16.88 | 36.95 ± 24.55 | 44.92 ± 13.12 | 18.82 ± 4.51 |

Görüntü gürültüsü sütunları (std 0.3 ve 0.5) tabloya alınmadı. **Bütün yöntemler bu koşullarda %10–11'e (şans düzeyi) düşüyor**, dolayısıyla bu test yöntemleri ayırt etmiyor. Değerler `avmnist_ozet_tablo.md`'de.

## Gözlemler (yalnızca bu verilere dayanır)

1. **SIPN (tam hâli) temel modelden kötü:** temizde 68.70 ± 0.80, gürültüsüz füzyonda 70.84 ± 0.27. ρ koşullaması olan iki varyant (sipn, sipn_k1) da kötü.
2. **Sorun ρ koşullaması:** ρ'suz varyant (sipn_norho, 70.88) gürültüsüz füzyonla aynı düzeyde. Bant sayısı K = 4 ile K = 1 arasında, ρ varken belirgin bir fark yok (68.70 ile 68.83).
3. **Eğitim kararsızlığı:** `sipn_s0` doğrulama doğruluğu epoch 0'da 0.716; epoch 27 civarında 0.373'e düşüyor (her 3 epoch'tan bir örnek: 0.716, 0.714, 0.679, 0.583, 0.621, 0.528, 0.458, 0.422, 0.373, 0.455). Ses sondası da 0.30'dan yaklaşık 0.14–0.19'a düşüyor. En iyi epoch, tohumlara göre 1, 1 ve 4. Yani model başta öğreniyor, sonra bozuluyor. sipn_norho ve none modellerinde böyle bir düşüş yok.
4. **Frekans bandının katkısı yok:** sipn_norho (K = 4, 70.88), pini (K = 1, 71.04) ve none (70.84) arasındaki farklar standart sapmaların içinde. **Bu turda bant bazlı gürültünün faydası gösterilemedi.**
5. En yüksek temiz ortalamalar moddrop (71.27) ve tempo_fwd (71.24). none ile farkları yaklaşık 0.4 puan, std ise 0.3–0.45. **3 tohumla anlamlı bir fark iddia edilemez.**
6. Öğrenilen σ ortalamaları (sipn, ses): bantlar 0.228, 0.269, **0.426**, 0.289. Üçüncü bantta daha yüksek gürültü öğrenilmiş. Bunun ne anlama geldiği analiz edilmedi.

## Olası nedenler (hipotez, test edilmedi)
- ρ, **gerçek etiket** kullanılarak hesaplanıyor (doğru sınıf olasılığı). Bu, TEMPO ve OGM-GE ile aynı yaklaşım, ama burada gürültü üreteci ρ'ya göre öğreniliyor. Üreteç ile sondalar arasında bir geri besleme döngüsü oluşmuş olabilir: sondalar gürültülü özelliklerle eğitiliyor, ρ ise temiz özelliklerden hesaplanıyor.
- σ_max = 1.0 fazla büyük olabilir; λ_KL ile σ0 dengesi ayarlanmadı.

## Sonuç
Bu tur, **SIPN'in AV-MNIST'te faydalı olduğunu göstermiyor.** Mevcut hâliyle makale iddiası desteklenmiyor. Devam için tanı ve düzeltme deneyleri gerekiyor.
