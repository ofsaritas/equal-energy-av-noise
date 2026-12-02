# AV-MNIST, 2. tur: düzeltilmiş ρ ile SIPN (27 Kasım 2026)

**Kaynak:** `result/avmnist_tur2/*.json` (9 dosya: 3 varyant × tohum 0, 1, 2). Tam tablo, 1. tur satırlarıyla birlikte `result/avmnist_tur2_tablo.md` dosyasında; `kod/sipn/summarize.py result/avmnist result/avmnist_tur2` ile üretildi.
**Not:** İlk denemede tohum 1'in üç çalıştırması, 9 süreç paralel koştuğu için **GPU belleği yetmediğinden** düştü. Logları `result/avmnist_tur2/oom_loglari/` klasöründe. Bu üç çalıştırma sonra tek başına yeniden çalıştırıldı. Kod 1. turdan farklı, çünkü teşhis bayrakları eklendi. Ancak 1. tur yöntemlerinin varsayılan davranışı değişmedi; teşhis turundaki D0 bunu destekliyor.

## Tablo (test %, ortalama ± std, n = 3)

| Yöntem | ρ | K | Temiz | Sonda-aud | Ses gürültü 0.3 | Ses yok | Görüntü yok |
|---|---|---|---|---|---|---|---|
| none (1. tur) | — | — | 70.84 ± 0.27 | 38.09 ± 2.01 | 55.93 ± 5.43 | 50.58 ± 1.65 | 21.29 ± 1.60 |
| pini (1. tur) | yok | 1 | 71.04 ± 0.22 | 38.31 ± 0.60 | 57.12 ± 2.36 | 49.88 ± 9.50 | 22.73 ± 0.73 |
| sipn_norho (1. tur) | yok | 4 | 70.88 ± 0.43 | 38.89 ± 0.39 | 56.48 ± 1.71 | 52.06 ± 7.92 | 23.01 ± 1.86 |
| moddrop (1. tur) | — | — | 71.27 ± 0.45 | 39.15 ± 0.49 | 54.32 ± 1.00 | 51.99 ± 1.47 | 26.87 ± 5.78 |
| tempo_fwd (1. tur) | batch, etiket | — | 71.24 ± 0.42 | 38.53 ± 2.18 | 51.49 ± 1.02 | 41.69 ± 14.33 | 28.36 ± 3.89 |
| **sipn_conf** | örnek, etiketsiz | 4 | 71.12 ± 0.23 | 39.11 ± 0.92 | 54.86 ± 2.42 | 37.41 ± 14.54 | 25.11 ± 3.31 |
| **sipn_k1_conf** | örnek, etiketsiz | 1 | 71.36 ± 0.32 | 38.40 ± 1.61 | 55.33 ± 2.24 | 47.85 ± 6.22 | 25.03 ± 2.92 |
| **sipn_batch** | batch, etiket | 4 | 71.06 ± 0.25 | 38.80 ± 0.19 | 55.88 ± 1.77 | 46.50 ± 13.89 | 21.84 ± 3.47 |

## Gözlemler
1. **Düzeltme işe yarıyor:** Üç varyantta da çöküş yok. En iyi epoch 4–11 arasında, son epoch doğrulama doğruluğu 0.731–0.739. 1. turda sipn 68.70 idi; düzeltilmiş hâlleri 71.06–71.36.
2. **Gürültüsüz füzyona göre fark küçük:** +0.2 ile +0.5 puan, std 0.2–0.45, n = 3. **İstatistiksel olarak anlamlı bir kazanç iddia edilemez** (test yapılmadı; aralıklar örtüşüyor).
3. **Frekans bandı katkısı yok:** K = 4 ile 71.12 ± 0.23, K = 1 ile 71.36 ± 0.32. Bant bazlı gürültü tek banttan iyi değil; ortalama olarak biraz daha düşük, ama fark std içinde.
4. **Dengesizlik:** Ses sondası tüm yöntemlerde %38–39. Veri kontrolüne göre sese dayalı doğruluğun üst sınırı ≈ %44 (`avmnist_veri_kontrolu.md`). Hiçbir yöntem ses modalitesini anlamlı biçimde iyileştirmiyor.
5. "Ses yok" testinde SIPN varyantlarının varyansı çok yüksek (std 6–15). Sonuç güvenilir değil.

## Sonuç
AV-MNIST'te SIPN, düzeltmeden sonra **kararlı ama faydasız.** Makalenin dayandığı iki iddia (bant bazlı gürültünün katkısı ve dengesizliği azaltması) bu veri setinde **desteklenmiyor.** AV-MNIST'in ses etiketi tutarsız olduğu için dengesizlik iddiasını sınamaya uygun değil. Bu yüzden asıl test CREMA-D gibi gerçek bir ses-video veri setinde yapılmalı. Ancak bant katkısının orada da çıkmama riski var.
