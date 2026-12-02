# Bozulma-ailesi kontrastı ve DC/düşük-AC kontrastı (KEŞİF)

Tanım: C = (pembe farkı) − (Gauss farkı), puan; pozitif = ilk yöntemin avantajı pembe bozulmalarda daha büyük. Seed 200–209 (Katman 1). Eşli t, %95 GA; Holm m = 6 (2 karşılaştırma × 3 veri seti, `both` kontrastı üzerinde). Test kümeleri görüldü; pembe ve Gauss gerçekleşen enerji/etkin şiddet bakımından aynı değil; DC etkisini ayırmaz.

| veri | karşılaştırma | pembe farkı | Gauss farkı | kontrast C [GA] (ham p) | Holm p | yalnız görüntü C | yalnız ses C |
|---|---|---|---|---|---|---|---|
| avmnist | ex_rsn − ex_rand | +4.43 | +2.62 | +1.82 [+0.55, +3.08] (0.010) | 0.050 | +3.61 | +0.03 |
| avmnist | saeen_dynamic − ex_rsn | +0.49 | +0.11 | +0.38 [-0.96, +1.72] (0.539) | 0.790 | +0.57 | +0.19 |
| ave | ex_rsn − ex_rand | +1.97 | +0.32 | +1.66 [+0.87, +2.44] (0.001) | 0.006 | +3.74 | -0.43 |
| ave | saeen_dynamic − ex_rsn | -0.97 | -0.59 | -0.38 [-1.35, +0.58] (0.395) | 0.790 | -0.79 | +0.03 |
| cremad | ex_rsn − ex_rand | +1.60 | +0.48 | +1.12 [+0.24, +2.00] (0.018) | 0.073 | +2.44 | -0.20 |
| cremad | saeen_dynamic − ex_rsn | -0.38 | +0.40 | -0.78 [-1.66, +0.10] (0.076) | 0.228 | -0.93 | -0.62 |

Red kuralı (kayıtlı): düzeltilmiş kontrast pozitif destek vermiyorsa ilgili veri setinde 'düşük frekans avantajı' iddiası kurulmaz; modalite yönleri ters ise ortak mekanizma iddiası kurulmaz.

## ex_dc − ex_lowac (Katman 2; seed 200–204; Holm m = 2)

| veri | n | 12-koşul fark [GA] (ham p) | Holm p | temiz fark |
|---|---|---|---|---|
| avmnist | <3 | NOT_RUN / henüz yok | | |
| ave | <3 | NOT_RUN / henüz yok | | |
