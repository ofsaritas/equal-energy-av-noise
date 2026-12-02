# Doğrulayıcı koşular (seed 200–209) — AV-MNIST, CREMA-D, AVE

Etiket: CONFIRMATORY (önceden kilitli protokol, `ai_md/PROTOCOL_LOCK.md`), **ancak test kümeleri makalede zaten görüldü → bu sonuçlar bağımsız doğrulama değil, benchmark/keşif niteliğindedir.** Fark = yüzde puan, eşli (aynı seed). Birincil: 12-koşul ortalaması, test gürültüsü kapalı.

CREMA-D bölmesi konuşmacı bağımsız değildir (`04_VERI_DENETIMI.md`).


## AV-MNIST

| yöntem | n | temiz | 12-koşul ort. |
|---|---|---|---|
| ex_rand | 10 | 72.32 ± 0.32 | 52.84 ± 0.91 |
| ex_rsn | 10 | 72.73 ± 0.39 | 54.94 ± 0.86 |
| ex_spec | 10 | 72.07 ± 0.39 | 45.44 ± 1.33 |
| ex_low | 10 | 72.26 ± 0.31 | 53.95 ± 1.32 |
| saeen_static | 10 | 72.44 ± 0.35 | 55.10 ± 0.93 |
| saeen_dynamic | 10 | 72.42 ± 0.36 | 54.86 ± 0.94 |
| saeen_shuffle | 10 | 72.40 ± 0.19 | 53.89 ± 1.70 |
| ascn_lin | 0 | NOT_RUN | |
| ascn_const | 0 | NOT_RUN | |
| ascn_inv | 0 | NOT_RUN | |
| xm_full | 0 | NOT_RUN | |
| xm_mod | 0 | NOT_RUN | |
| xm_rev | 0 | NOT_RUN | |
| ex_dc | 0 | NOT_RUN | |
| ex_lowac | 0 | NOT_RUN | |
| ex_high | 0 | NOT_RUN | |
| ex_nolow | 0 | NOT_RUN | |

### Birincil aile (12-koşul ort.; Holm m = 6)

| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | TOST ±1.0 | TOST ±0.5 | TOST ±2.0 | temiz fark [GA] | temiz kaybı ≤1? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| saeen_static − ex_rand | 10 | +2.26 | [+1.37, +3.15] | 9/10 | +1.81 | 0.0003 | 0.0009 | 0.9945 | 0.9992 | 0.7366 | +0.12 [-0.13, +0.38] | evet |
| saeen_static − ex_rsn | 10 | +0.16 | [-0.61, +0.94] | 5/10 | +0.15 | 0.6429 | 1.0000 | 0.0184 | 0.1753 | 0.0002 | -0.28 [-0.51, -0.06] | evet |
| saeen_static − ex_spec | 10 | +9.66 | [+8.67, +10.66] | 10/10 | +6.96 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | +0.37 [+0.04, +0.71] | evet |
| saeen_dynamic − ex_rand | 10 | +2.02 | [+1.24, +2.79] | 9/10 | +1.87 | 0.0002 | 0.0009 | 0.9922 | 0.9992 | 0.5210 | +0.10 [-0.14, +0.33] | evet |
| saeen_dynamic − ex_rsn | 10 | -0.08 | [-0.98, +0.82] | 4/10 | -0.06 | 0.8502 | 1.0000 | 0.0226 | 0.1573 | 0.0005 | -0.31 [-0.59, -0.03] | evet |
| saeen_dynamic − ex_spec | 10 | +9.42 | [+8.28, +10.56] | 10/10 | +5.91 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | +0.35 [-0.01, +0.70] | evet |

### İkinci aile: ASCN ve Cross-Modal (Holm)
NOT_RUN (yeterli koşu yok).

### Mekanizma ailesi: bant/DC müdahaleleri − ex_rand (Holm); m = 1

| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | temiz fark |
|---|---|---|---|---|---|---|---|---|
| ex_low − ex_rand | 10 | +1.11 | [+0.02, +2.20] | 8/10 | +0.73 | 0.0473 | 0.0473 | -0.06 |

### İkincil karşılaştırmalar (Holm yok; keşif)

| karşılaştırma | n | fark | %95 GA | ham p | temiz fark |
|---|---|---|---|---|---|
| ex_rsn − ex_rand | 10 | +2.10 | [+1.04, +3.15] | 0.0015 | +0.41 |
| ex_spec − ex_rand | 10 | -7.40 | [-8.53, -6.28] | 0.0000 | -0.25 |
| saeen_static − saeen_shuffle | 10 | +1.21 | [-0.16, +2.58] | 0.0770 | +0.04 |
| saeen_dynamic − saeen_shuffle | 10 | +0.97 | [-0.35, +2.28] | 0.1306 | +0.02 |
| saeen_dynamic − saeen_static | 10 | -0.24 | [-0.78, +0.30] | 0.3368 | -0.03 |
| saeen_static − ex_low | 10 | +1.15 | [+0.54, +1.76] | 0.0020 | +0.18 |
| saeen_dynamic − ex_low | 10 | +0.91 | [+0.27, +1.55] | 0.0107 | +0.15 |

### Bant duyarlılığı S (nat; kalibrasyon alt kümesi, eğitim içi; ilk ölçüm = warm-up sonrası, son ölçüm = eğitim sonuna en yakın)

| yöntem | mod | ölçüm | S bant 0..3 (seed ortalaması) |
|---|---|---|---|
| saeen_static | img | ilk | +0.1011, +0.0111, +0.0025, +0.0033 |
| saeen_static | img | son | +0.1011, +0.0111, +0.0025, +0.0033 |
| saeen_static | aud | ilk | +0.0429, +0.0001, +0.0004, +0.0001 |
| saeen_static | aud | son | +0.0429, +0.0001, +0.0004, +0.0001 |
| saeen_dynamic | img | ilk | +0.1036, +0.0112, +0.0021, +0.0026 |
| saeen_dynamic | img | son | +0.0493, +0.0156, +0.0061, +0.0089 |
| saeen_dynamic | aud | ilk | +0.0413, +0.0003, +0.0004, +0.0006 |
| saeen_dynamic | aud | son | +0.0226, +0.0006, +0.0003, +0.0003 |

## CREMA-D

| yöntem | n | temiz | 12-koşul ort. |
|---|---|---|---|
| ex_rand | 10 | 72.93 ± 1.32 | 60.94 ± 1.18 |
| ex_rsn | 10 | 73.24 ± 1.11 | 61.81 ± 0.80 |
| ex_spec | 10 | 70.15 ± 1.97 | 58.29 ± 1.28 |
| ex_low | 10 | 73.19 ± 0.62 | 61.85 ± 0.54 |
| saeen_static | 10 | 73.21 ± 1.25 | 61.60 ± 1.07 |
| saeen_dynamic | 10 | 73.29 ± 1.21 | 61.54 ± 0.86 |
| saeen_shuffle | 10 | 72.96 ± 2.03 | 61.18 ± 1.66 |
| ascn_lin | 0 | NOT_RUN | |
| ascn_const | 0 | NOT_RUN | |
| ascn_inv | 0 | NOT_RUN | |
| xm_full | 0 | NOT_RUN | |
| xm_mod | 0 | NOT_RUN | |
| xm_rev | 0 | NOT_RUN | |
| ex_dc | 0 | NOT_RUN | |
| ex_lowac | 0 | NOT_RUN | |
| ex_high | 0 | NOT_RUN | |
| ex_nolow | 0 | NOT_RUN | |

### Birincil aile (12-koşul ort.; Holm m = 6)

| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | TOST ±1.0 | TOST ±0.5 | TOST ±2.0 | temiz fark [GA] | temiz kaybı ≤1? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| saeen_static − ex_rand | 10 | +0.66 | [-0.55, +1.87] | 6/10 | +0.39 | 0.2462 | 0.8288 | 0.2721 | 0.6164 | 0.0169 | +0.28 [-1.15, +1.71] | evet |
| saeen_static − ex_rsn | 10 | -0.21 | [-1.26, +0.85] | 6/10 | -0.14 | 0.6670 | 1.0000 | 0.0615 | 0.2727 | 0.0020 | -0.03 [-1.01, +0.96] | evet |
| saeen_static − ex_spec | 10 | +3.31 | [+2.14, +4.49] | 10/10 | +2.02 | 0.0001 | 0.0006 | 0.9992 | 0.9998 | 0.9839 | +3.06 [+1.60, +4.53] | evet |
| saeen_dynamic − ex_rand | 10 | +0.61 | [-0.40, +1.61] | 8/10 | +0.43 | 0.2072 | 0.8288 | 0.1999 | 0.5913 | 0.0061 | +0.36 [-0.78, +1.50] | evet |
| saeen_dynamic − ex_rsn | 10 | -0.26 | [-1.26, +0.73] | 3/10 | -0.19 | 0.5630 | 1.0000 | 0.0645 | 0.3027 | 0.0017 | +0.05 [-1.03, +1.14] | evet |
| saeen_dynamic − ex_spec | 10 | +3.26 | [+2.31, +4.20] | 10/10 | +2.47 | 0.0000 | 0.0002 | 0.9998 | 1.0000 | 0.9927 | +3.15 [+2.01, +4.28] | evet |

### İkinci aile: ASCN ve Cross-Modal (Holm)
NOT_RUN (yeterli koşu yok).

### Mekanizma ailesi: bant/DC müdahaleleri − ex_rand (Holm); m = 1

| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | temiz fark |
|---|---|---|---|---|---|---|---|---|
| ex_low − ex_rand | 10 | +0.91 | [-0.00, +1.83] | 9/10 | +0.71 | 0.0509 | 0.0509 | +0.26 |

### İkincil karşılaştırmalar (Holm yok; keşif)

| karşılaştırma | n | fark | %95 GA | ham p | temiz fark |
|---|---|---|---|---|---|
| ex_rsn − ex_rand | 10 | +0.87 | [-0.25, +1.99] | 0.1126 | +0.31 |
| ex_spec − ex_rand | 10 | -2.65 | [-4.12, -1.19] | 0.0027 | -2.78 |
| saeen_static − saeen_shuffle | 10 | +0.42 | [-0.94, +1.78] | 0.5030 | +0.26 |
| saeen_dynamic − saeen_shuffle | 10 | +0.36 | [-0.86, +1.58] | 0.5193 | +0.34 |
| saeen_dynamic − saeen_static | 10 | -0.06 | [-0.69, +0.57] | 0.8423 | +0.08 |
| saeen_static − ex_low | 10 | -0.25 | [-1.09, +0.59] | 0.5185 | +0.03 |
| saeen_dynamic − ex_low | 10 | -0.31 | [-0.78, +0.17] | 0.1795 | +0.11 |

### Bant duyarlılığı S (nat; kalibrasyon alt kümesi, eğitim içi; ilk ölçüm = warm-up sonrası, son ölçüm = eğitim sonuna en yakın)

| yöntem | mod | ölçüm | S bant 0..3 (seed ortalaması) |
|---|---|---|---|
| saeen_static | img | ilk | +0.0779, +0.0649, +0.0338, +0.0062 |
| saeen_static | img | son | +0.0779, +0.0649, +0.0338, +0.0062 |
| saeen_static | aud | ilk | +0.2291, +0.0116, +0.0243, +0.0526 |
| saeen_static | aud | son | +0.2291, +0.0116, +0.0243, +0.0526 |
| saeen_dynamic | img | ilk | +0.0785, +0.0675, +0.0355, +0.0064 |
| saeen_dynamic | img | son | +0.1173, +0.0282, +0.0293, +0.0109 |
| saeen_dynamic | aud | ilk | +0.2251, +0.0133, +0.0266, +0.0489 |
| saeen_dynamic | aud | son | +0.5589, +0.1509, +0.1912, +0.1743 |

## AVE

| yöntem | n | temiz | 12-koşul ort. |
|---|---|---|---|
| ex_rand | 10 | 73.25 ± 1.96 | 56.48 ± 1.26 |
| ex_rsn | 10 | 73.63 ± 1.64 | 56.60 ± 1.44 |
| ex_spec | 10 | 71.95 ± 1.37 | 54.40 ± 1.50 |
| ex_low | 10 | 72.36 ± 1.33 | 56.59 ± 1.20 |
| saeen_static | 10 | 72.41 ± 1.15 | 56.80 ± 1.17 |
| saeen_dynamic | 10 | 73.05 ± 1.08 | 56.58 ± 0.89 |
| saeen_shuffle | 10 | 73.40 ± 1.92 | 56.54 ± 1.73 |
| ascn_lin | 0 | NOT_RUN | |
| ascn_const | 0 | NOT_RUN | |
| ascn_inv | 0 | NOT_RUN | |
| xm_full | 0 | NOT_RUN | |
| xm_mod | 0 | NOT_RUN | |
| xm_rev | 0 | NOT_RUN | |
| ex_dc | 0 | NOT_RUN | |
| ex_lowac | 0 | NOT_RUN | |
| ex_high | 0 | NOT_RUN | |
| ex_nolow | 0 | NOT_RUN | |

### Birincil aile (12-koşul ort.; Holm m = 6)

| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | TOST ±1.0 | TOST ±0.5 | TOST ±2.0 | temiz fark [GA] | temiz kaybı ≤1? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| saeen_static − ex_rand | 10 | +0.32 | [-0.48, +1.12] | 6/10 | +0.28 | 0.3917 | 1.0000 | 0.0437 | 0.3115 | 0.0005 | -0.84 [-2.30, +0.62] | evet |
| saeen_static − ex_rsn | 10 | +0.21 | [-0.72, +1.13] | 5/10 | +0.16 | 0.6296 | 1.0000 | 0.0426 | 0.2457 | 0.0009 | -1.22 [-2.20, -0.24] | HAYIR |
| saeen_static − ex_spec | 10 | +2.40 | [+1.49, +3.31] | 10/10 | +1.88 | 0.0002 | 0.0013 | 0.9964 | 0.9994 | 0.8254 | +0.46 [-0.81, +1.72] | evet |
| saeen_dynamic − ex_rand | 10 | +0.10 | [-1.00, +1.19] | 4/10 | +0.06 | 0.8486 | 1.0000 | 0.0473 | 0.2124 | 0.0017 | -0.20 [-1.90, +1.49] | evet |
| saeen_dynamic − ex_rsn | 10 | -0.02 | [-1.06, +1.02] | 4/10 | -0.01 | 0.9678 | 1.0000 | 0.0304 | 0.1605 | 0.0010 | -0.58 [-1.62, +0.45] | evet |
| saeen_dynamic − ex_spec | 10 | +2.17 | [+1.01, +3.34] | 9/10 | +1.34 | 0.0022 | 0.0111 | 0.9758 | 0.9950 | 0.6286 | +1.09 [-0.23, +2.42] | evet |

### İkinci aile: ASCN ve Cross-Modal (Holm)
NOT_RUN (yeterli koşu yok).

### Mekanizma ailesi: bant/DC müdahaleleri − ex_rand (Holm); m = 1

| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | temiz fark |
|---|---|---|---|---|---|---|---|---|
| ex_low − ex_rand | 10 | +0.11 | [-1.28, +1.50] | 4/10 | +0.06 | 0.8621 | 0.8621 | -0.89 |

### İkincil karşılaştırmalar (Holm yok; keşif)

| karşılaştırma | n | fark | %95 GA | ham p | temiz fark |
|---|---|---|---|---|---|
| ex_rsn − ex_rand | 10 | +0.11 | [-1.20, +1.43] | 0.8486 | +0.38 |
| ex_spec − ex_rand | 10 | -2.08 | [-3.51, -0.65] | 0.0094 | -1.29 |
| saeen_static − saeen_shuffle | 10 | +0.27 | [-1.02, +1.55] | 0.6509 | -0.99 |
| saeen_dynamic − saeen_shuffle | 10 | +0.04 | [-1.39, +1.47] | 0.9481 | -0.36 |
| saeen_dynamic − saeen_static | 10 | -0.22 | [-1.10, +0.66] | 0.5785 | +0.63 |
| saeen_static − ex_low | 10 | +0.21 | [-0.70, +1.12] | 0.6154 | +0.05 |
| saeen_dynamic − ex_low | 10 | -0.01 | [-0.81, +0.78] | 0.9675 | +0.69 |

### Bant duyarlılığı S (nat; kalibrasyon alt kümesi, eğitim içi; ilk ölçüm = warm-up sonrası, son ölçüm = eğitim sonuna en yakın)

| yöntem | mod | ölçüm | S bant 0..3 (seed ortalaması) |
|---|---|---|---|
| saeen_static | img | ilk | +0.5969, +0.3027, +0.1633, +0.0358 |
| saeen_static | img | son | +0.5969, +0.3027, +0.1633, +0.0358 |
| saeen_static | aud | ilk | +0.0367, +0.0108, +0.0138, +0.0136 |
| saeen_static | aud | son | +0.0367, +0.0108, +0.0138, +0.0136 |
| saeen_dynamic | img | ilk | +0.5942, +0.2985, +0.1632, +0.0356 |
| saeen_dynamic | img | son | +0.3730, +0.1990, +0.1299, +0.0104 |
| saeen_dynamic | aud | ilk | +0.0352, +0.0107, +0.0132, +0.0126 |
| saeen_dynamic | aud | son | +0.7260, +0.0793, +0.1619, +0.1687 |

## Önceden ilan edilen karar kuralı (PROTOCOL_LOCK §5)

SAEEN varyantı, Holm sonrası ≥ 2 veri setinde ex_rand **ve** ex_rsn'i birincil sonlanımda (pozitif fark, Holm p < 0.05) ve temiz kayıp ≤ 1 puanla geçerse katkı merkezine alınır; aksi hâlde kontrollü olumsuz sonuç olarak raporlanır.

- saeen_static: AV-MNIST: geçmedi, CREMA-D: geçmedi, AVE: geçmedi → geçilen veri seti sayısı 0 (kural ≥ 2)
- saeen_dynamic: AV-MNIST: geçmedi, CREMA-D: geçmedi, AVE: geçmedi → geçilen veri seti sayısı 0 (kural ≥ 2)
