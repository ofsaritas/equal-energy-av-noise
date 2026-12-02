# ρ kararsızlığı teşhisi (27 Kasım 2026)

**Kaynak:** `result/avmnist_teshis/*.json` (7 çalıştırma, yalnızca tohum 0). Özet çıktı `result/avmnist_teshis_ozet.txt` dosyasında; `kod/sipn/teshis_ozet.py` ile üretildi.
**Kod:** `train.py`'ye teşhis bayrakları eklendi (`--rho_src`, `--rho_mode`, `--probe_clean`) ve epoch bazlı loglama (log ρ, kırpılan oran, σ). Varsayılan bayraklar 1. turdaki davranışı korur. D0 çalıştırması 1. turdaki sipn_s0 ile aynı eğilimi gösterdi (test 69.28; 1. turda sipn_s0 değeri JSON'da). **Ancak kod hash'i değişti.**

## Sonuçlar (tohum 0)

| Varyant | Değişiklik | Valid (ep 0 → 29) | En iyi epoch | Test temiz | Son train kaybı |
|---|---|---|---|---|---|
| D0 | orijinal SIPN | 0.716 → 0.443 | 1 | 69.28 | **2.611** |
| D1 | sondalar temiz özellikle eğitiliyor | 0.719 → 0.322 | 1 | 69.14 | 3.243 |
| D2 | ρ etiketsiz (en yüksek olasılık) | 0.720 → 0.732 | 5 | 71.40 | 3.357 |
| D3 | ρ batch ortalaması | 0.717 → 0.734 | 6 | 70.81 | 3.363 |
| D4 | σ_max = 0.5 | 0.721 → 0.387 | 2 | 70.40 | — |
| D5 | D1 + D2 | 0.714 → 0.733 | 12 | 70.90 | — |
| D6 | ρ yok (referans) | 0.722 → 0.732 | 10 | 70.87 | 3.361 |

## Teşhis

**Neden: örnek bazlı, etikete bağlı ρ ile eğitim sırasında etiket bilgisi sızıyor.**

Kanıtlar:
1. Kararsızlık yalnızca ρ hem **örnek bazlı** hem **gerçek etikete bağlı** olduğunda ortaya çıkıyor (D0, D1, D4). ρ etiketsiz yapılınca (D2, D5) ya da batch ortalaması alınınca (D3) kararsızlık kayboluyor.
2. D0'da **eğitim kaybı en düşük** (2.611; D6'da 3.361), ama doğrulama doğruluğu çöküyor. Bu, modelin eğitimde var olan, testte olmayan bir ipucu öğrendiğinin klasik işareti.
3. Mekanizma (çıkarım): σ_m(x), doğru sınıfın olasılığına bağlı. Bu yüzden örneğin özelliklerine eklenen gürültünün **büyüklüğü** etiketle ilgili bilgi taşıyor. Sınıflandırıcı bu ipucunu kullanabiliyor. Çıkarımda gürültü kapalı ve etiket bilinmediği için ipucu kayboluyor. log ρ'nun kırpılan oranı D0'da %0'dan %31'e çıkıyor; yani sondalar aşırı uç ρ değerleri üretiyor.
4. Sondaları temiz özellikle eğitmek (D1) sorunu çözmüyor. Dolayısıyla geri besleme döngüsü hipotezi (1. tur dosyasında yazılmıştı) **desteklenmiyor**. σ_max'ı düşürmek (D4) yalnızca çöküşü geciktiriyor.

**Not:** TEMPO ve OGM-GE de etikete dayalı skor kullanıyor, ama ρ'yu batch düzeyinde hesaplayıp tek bir skaler kullanıyorlar. Bizim örnek bazlı ve etikete bağlı versiyonumuz bu farkın önemini gösteriyor. Bu, makalede bir tasarım gerekçesi olarak kullanılabilir.

## Düzeltme sonrası durum
- D2 (ρ etiketsiz) ve D3 (ρ batch) kararlı. Test temiz doğrulukları 71.40 ve 70.81; referans D6 ise 70.87.
- **Tek tohum olduğu için bir kazanç iddia edilemez.** 1. turda gürültüsüz füzyon 70.84 ± 0.27 idi. D2 bunun yaklaşık 2 std üstünde, ama bu tek bir ölçüm.
- Frekans bantlarının katkısı hâlâ test edilmedi; düzeltilmiş ρ ile K = 1 ve K = 4 karşılaştırılmalı.
