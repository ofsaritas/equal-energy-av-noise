# DC ve spektrum analizi (eğitim alt örneği N=384/veri seti, CPU)

Bant 0 = en düşük radyal bant (K=4, `exact_energy.radial_bands`). Pay = Hermitian ağırlıklı gerçek uzay enerji payı, ortalama ± std (örnekler arası). DC çıkarma = kanal başına uzaysal ortalamanın çıkarılması.

| girdi | şekil | DC / toplam enerji | bant 0 payı (DC dahil) | bant 0 payı (DC çıkarılmış) | bant 1 (AC) | bant 2 (AC) | bant 3 (AC) | düşük frekans payı satır / sütun (DC çıkarılmış) |
|---|---|---|---|---|---|---|---|---|
| AV-MNIST görüntü | [1, 28, 28] | 0.066 ± 0.065 | 0.945 | 0.943 ± 0.028 | 0.057 | 0.000 | 0.000 | 0.880 / 0.964 |
| AV-MNIST ses (spektrogram) | [1, 112, 112] | 0.884 ± 0.034 | 0.991 | 0.918 ± 0.037 | 0.049 | 0.033 | 0.001 | 0.979 / 0.938 |
| CREMA-D görüntü (orta kare, normalize) | [3, 224, 224] | 0.540 ± 0.136 | 0.992 | 0.982 ± 0.009 | 0.014 | 0.004 | 0.000 | 0.986 / 0.986 |
| CREMA-D ses (log-spektrogram) | [1, 257, 188] | 0.760 ± 0.060 | 0.985 | 0.935 ± 0.049 | 0.035 | 0.024 | 0.003 | 0.960 / 0.971 |
| AVE görüntü (orta kare, normalize) | [3, 224, 224] | 0.266 ± 0.269 | 0.972 | 0.961 ± 0.027 | 0.031 | 0.008 | 0.000 | 0.974 / 0.969 |
| AVE ses (log-spektrogram) | [1, 257, 188] | 0.564 ± 0.228 | 0.933 | 0.847 ± 0.107 | 0.081 | 0.060 | 0.010 | 0.911 / 0.915 |
| VGGSound-30 görüntü (orta kare, normalize) | [3, 224, 224] | 0.298 ± 0.286 | 0.968 | 0.945 ± 0.064 | 0.042 | 0.012 | 0.001 | 0.967 / 0.956 |
| VGGSound-30 ses (log-spektrogram) | [1, 257, 188] | 0.546 ± 0.229 | 0.934 | 0.854 ± 0.092 | 0.081 | 0.054 | 0.008 | 0.924 / 0.914 |

Okuma: 'bant 0 (DC çıkarılmış)', DC dışı en düşük bandın payıdır. Makaledeki 'düşük bant %94.6–99.5' ifadesi DC dahil bant 0 payıyla uyumlu mudur, DC çıkarılınca sürüyor mu: tabloda iki sütun karşılaştırılır. Eksen payları: satır = spektrogramda frekans ekseni, sütun = zaman ekseni (görüntüde dikey/yatay). Radyal bantlar fiziksel ses frekansı değildir.
NOT_RUN: log-dönüşümün etkisini ayırmak (ham güç spektrogramı depolanmadı); eksen-ayrık maskelerle eğitim; kanal-ortalaması çıkarılmış ayrı bir varyant (tek kanallı girdilerde DC çıkarma ile aynı).
