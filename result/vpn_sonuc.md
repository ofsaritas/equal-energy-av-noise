
## avmnist

| yöntem | temiz (kapalı) | bozulma ort. (kapalı) | temiz (açık) | bozulma ort. (açık) | gürültü/sinyal img, aud | yalnız-gürültü: doğru koşul / yanlış koşulla uyum (şans) |
|---|---|---|---|---|---|---|
| attn_none | 71.87 ± 0.20 | 42.63 ± 1.58 | – | – | – | – |
| attn_in_rand | 72.21 ± 0.55 | 53.01 ± 1.79 | – | – | – | – |
| vpn | 71.78 ± 0.26 | 42.22 ± 0.34 | 71.78 ± 0.26 | 42.22 ± 0.34 | 0.0005, 0.0019 | 9.9 / 9.7 (10.0) |
| vpneq | 72.27 ± 0.45 | 45.92 ± 0.62 | 72.37 ± 0.43 | 45.65 ± 0.58 | 0.5001, 0.5008 | 9.4 / 10.0 (10.0) |
| rand2 | 72.33 ± 0.34 | 53.13 ± 0.56 | 71.70 ± 0.24 | 51.48 ± 0.40 | 0.5010, 0.4996 | 9.9 / 9.9 (10.0) |
| vpnmatch | 71.66 ± 0.21 | 42.47 ± 0.98 | 71.66 ± 0.21 | 42.47 ± 0.98 | 0.0006, 0.0021 | – |

| A − B | ölçüt | Δ [%95 GA] | Holm p |
|---|---|---|---|
| vpn − attn_none | temiz kapalı | -0.09 [-0.28, +0.09] | 1.000 |
| vpn − attn_none | bozulma ort. kapalı | -0.41 [-2.18, +1.36] | 1.000 |
| vpn − vpnmatch | temiz kapalı | +0.12 [-0.07, +0.30] | 1.000 |
| vpn − vpnmatch | bozulma ort. kapalı | -0.25 [-1.61, +1.11] | 1.000 |
| vpneq − rand2 | temiz kapalı | -0.07 [-0.43, +0.29] | 1.000 |
| vpneq − rand2 | bozulma ort. kapalı | -7.20 [-8.50, -5.91] | 0.001 |
| rand2 − attn_none | temiz kapalı | +0.46 [-0.00, +0.93] | 0.403 |
| rand2 − attn_none | bozulma ort. kapalı | +10.50 [+8.27, +12.72] | 0.002 |
| vpn − attn_none | temiz açık | -0.10 [-0.29, +0.10] | 1.000 |
| vpn − vpnmatch | temiz açık | +0.11 [-0.07, +0.30] | 1.000 |
| vpneq − rand2 | temiz açık | +0.67 [+0.20, +1.15] | 0.153 |

Ek kontrol (rand2 aynı eğitim olmalı): rand2 − attn_in_rand temiz +0.13, bozulma ort. +0.12

## ave

| yöntem | temiz (kapalı) | bozulma ort. (kapalı) | temiz (açık) | bozulma ort. (açık) | gürültü/sinyal img, aud | yalnız-gürültü: doğru koşul / yanlış koşulla uyum (şans) |
|---|---|---|---|---|---|---|
| attn_none | 74.37 ± 1.68 | 52.75 ± 1.18 | – | – | – | – |
| attn_in_rand | 72.79 ± 1.55 | 56.04 ± 1.20 | – | – | – | – |
| vpn | 74.37 ± 1.83 | 52.77 ± 1.56 | 74.21 ± 1.90 | 52.66 ± 1.54 | 0.0037, 0.0033 | 4.3 / 3.3 (3.6) |
| vpneq | 73.76 ± 0.77 | 57.32 ± 0.76 | 72.18 ± 1.02 | 55.46 ± 0.64 | 0.5026, 0.5011 | 4.7 / 4.8 (3.6) |
| rand2 | 73.71 ± 3.12 | 56.84 ± 1.20 | 70.51 ± 1.69 | 54.22 ± 1.04 | 0.4981, 0.5017 | 4.7 / 4.9 (3.6) |
| vpnmatch | 75.18 ± 1.31 | 53.45 ± 1.66 | 75.18 ± 1.05 | 53.28 ± 1.45 | 0.0039, 0.0034 | – |

| A − B | ölçüt | Δ [%95 GA] | Holm p |
|---|---|---|---|
| vpn − attn_none | temiz kapalı | +0.00 [-2.96, +2.96] | 1.000 |
| vpn − attn_none | bozulma ort. kapalı | +0.01 [-1.57, +1.60] | 1.000 |
| vpn − vpnmatch | temiz kapalı | -0.81 [-2.91, +1.28] | 1.000 |
| vpn − vpnmatch | bozulma ort. kapalı | -0.68 [-3.37, +2.01] | 1.000 |
| vpneq − rand2 | temiz kapalı | +0.05 [-3.63, +3.73] | 1.000 |
| vpneq − rand2 | bozulma ort. kapalı | +0.47 [-1.41, +2.36] | 1.000 |
| rand2 − attn_none | temiz kapalı | -0.66 [-5.32, +4.00] | 1.000 |
| rand2 − attn_none | bozulma ort. kapalı | +4.09 [+1.74, +6.44] | 0.093 |
| vpn − attn_none | temiz açık | -0.15 [-3.46, +3.16] | 1.000 |
| vpn − vpnmatch | temiz açık | -0.96 [-3.25, +1.32] | 1.000 |
| vpneq − rand2 | temiz açık | +1.68 [-0.20, +3.55] | 0.679 |

Ek kontrol (rand2 aynı eğitim olmalı): rand2 − attn_in_rand temiz +0.91, bozulma ort. +0.80

## cremad

| yöntem | temiz (kapalı) | bozulma ort. (kapalı) | temiz (açık) | bozulma ort. (açık) | gürültü/sinyal img, aud | yalnız-gürültü: doğru koşul / yanlış koşulla uyum (şans) |
|---|---|---|---|---|---|---|
| attn_none | 67.63 ± 2.25 | 54.47 ± 1.89 | – | – | – | – |
| attn_in_rand | 74.09 ± 1.12 | 61.92 ± 1.14 | – | – | – | – |
| vpn | 66.34 ± 0.94 | 53.96 ± 1.41 | 66.80 ± 1.05 | 54.01 ± 1.44 | 0.0435, 0.0008 | 16.6 / 14.9 (16.7) |
| vpneq | 72.88 ± 2.48 | 61.93 ± 2.01 | 71.77 ± 1.74 | 60.83 ± 1.59 | 0.4959, 0.4986 | 14.1 / 17.5 (16.7) |
| rand2 | 73.52 ± 2.61 | 61.96 ± 1.62 | 71.08 ± 1.55 | 59.59 ± 0.79 | 0.4997, 0.4989 | 14.1 / 17.5 (16.7) |
| vpnmatch | 66.61 ± 2.26 | 53.19 ± 1.74 | 66.61 ± 2.46 | 52.78 ± 1.96 | 0.0437, 0.0003 | – |

| A − B | ölçüt | Δ [%95 GA] | Holm p |
|---|---|---|---|
| vpn − attn_none | temiz kapalı | -1.29 [-3.71, +1.13] | 1.000 |
| vpn − attn_none | bozulma ort. kapalı | -0.51 [-3.69, +2.66] | 1.000 |
| vpn − vpnmatch | temiz kapalı | -0.27 [-2.18, +1.64] | 1.000 |
| vpn − vpnmatch | bozulma ort. kapalı | +0.77 [-1.62, +3.15] | 1.000 |
| vpneq − rand2 | temiz kapalı | -0.65 [-3.86, +2.57] | 1.000 |
| vpneq − rand2 | bozulma ort. kapalı | -0.03 [-2.63, +2.57] | 1.000 |
| rand2 − attn_none | temiz kapalı | +5.89 [+1.28, +10.50] | 0.239 |
| rand2 − attn_none | bozulma ort. kapalı | +7.49 [+4.58, +10.40] | 0.022 |
| vpn − attn_none | temiz açık | -0.83 [-3.41, +1.75] | 1.000 |
| vpn − vpnmatch | temiz açık | +0.19 [-2.88, +3.25] | 1.000 |
| vpneq − rand2 | temiz açık | +0.70 [-2.10, +3.50] | 1.000 |

Ek kontrol (rand2 aynı eğitim olmalı): rand2 − attn_in_rand temiz -0.56, bozulma ort. +0.04
