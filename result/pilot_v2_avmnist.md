# AV-MNIST pilot (PILOT, seed 100-102, n=3; nihai istatistiğe girmez)

Betimleyici özet; hipotez testi yok. Birincil sonlanım (PROTOCOL_LOCK §3) = 12 koşul ortalaması, test gürültüsü kapalı. Yüzde puan.

| yöntem | n | temiz | 12-koşul ort. | tohum başına 12-koşul | enerji oranı (img/aud, son epoch) | probe sn | koşu sn |
|---|---|---|---|---|---|---|---|
| ex_rand | 3 | 72.56 ± 0.45 | 53.31 ± 1.30 | 52.78, 52.36, 54.79 | 1.00000 / 1.00000 | 0.0 | 1558 |
| ex_rsn | 3 | 72.70 ± 0.29 | 54.60 ± 0.26 | 54.69, 54.31, 54.81 | 1.00000 / 1.00000 | 0.0 | 1558 |
| ex_spec | 3 | 72.03 ± 0.14 | 46.29 ± 1.21 | 45.46, 45.72, 47.68 | 1.00000 / 1.00000 | 0.0 | 2982 |
| ex_low | 3 | 72.44 ± 0.52 | 53.91 ± 1.78 | 53.47, 55.87, 52.39 | 1.00000 / 1.00000 | 0.0 | 1813 |
| saeen_static | 3 | 72.46 ± 0.12 | 55.02 ± 0.39 | 54.57, 55.28, 55.19 | 1.00000 / 1.00000 | 8.6 | 1624 |
| saeen_dynamic | 3 | 72.84 ± 0.23 | 55.24 ± 0.64 | 54.62, 55.91, 55.18 | 1.00000 / 1.00000 | 58.6 | 1723 |
| saeen_shuffle | 3 | 72.37 ± 0.44 | 52.52 ± 0.77 | 53.09, 51.64, 52.83 | 1.00000 / 1.00000 | 9.5 | 1602 |

## Eşli fark (12-koşul ort., aynı seed), yöntem − ex_rand ve yöntem − ex_rsn (puan)

| yöntem | − ex_rand (3 seed) | ort. | − ex_rsn (3 seed) | ort. |
|---|---|---|---|---|
| ex_rand | — | — | -1.91, -1.95, -0.02 | -1.30 |
| ex_rsn | +1.91, +1.95, +0.02 | +1.30 | — | — |
| ex_spec | -7.32, -6.64, -7.11 | -7.02 | -9.23, -8.59, -7.13 | -8.32 |
| ex_low | +0.69, +3.51, -2.40 | +0.60 | -1.22, +1.56, -2.42 | -0.69 |
| saeen_static | +1.79, +2.92, +0.40 | +1.71 | -0.12, +0.97, +0.38 | +0.41 |
| saeen_dynamic | +1.85, +3.55, +0.39 | +1.93 | -0.07, +1.60, +0.37 | +0.63 |
| saeen_shuffle | +0.31, -0.72, -1.96 | -0.79 | -1.60, -2.67, -1.98 | -2.09 |

## SAEEN duyarlılık ve öğrenilen bant payı (son ölçüm)

bant 0 = en düşük radyal bant ... 3 = en yüksek. S = ort. CE artışı (nat). π = bant başına enerji payı.

| yöntem | seed | mod | S (bant 0..3) | π (bant 0..3) | beyaza düşme |
|---|---|---|---|---|---|
| saeen_static | 100 | img | 0.1221, 0.0083, -0.0003, -0.0008 | 0.511, 0.180, 0.231, 0.078 | False |
| saeen_static | 100 | aud | 0.0341, -0.0010, -0.0008, -0.0004 | 0.544, 0.149, 0.232, 0.075 | False |
| saeen_static | 101 | img | 0.1186, 0.0095, -0.0028, -0.0021 | 0.506, 0.185, 0.231, 0.078 | False |
| saeen_static | 101 | aud | 0.0500, -0.0017, -0.0018, -0.0018 | 0.546, 0.148, 0.231, 0.074 | False |
| saeen_static | 102 | img | 0.0974, 0.0066, -0.0005, 0.0004 | 0.509, 0.180, 0.231, 0.080 | False |
| saeen_static | 102 | aud | 0.0633, -0.0005, 0.0002, 0.0000 | 0.545, 0.148, 0.233, 0.074 | False |
| saeen_dynamic | 100 | img | 0.0507, 0.0218, 0.0060, 0.0099 | 0.464, 0.203, 0.239, 0.093 | False |
| saeen_dynamic | 100 | aud | 0.0171, -0.0002, -0.0002, -0.0002 | 0.542, 0.151, 0.232, 0.075 | False |
| saeen_dynamic | 101 | img | 0.0525, 0.0175, 0.0051, 0.0083 | 0.470, 0.199, 0.241, 0.090 | False |
| saeen_dynamic | 101 | aud | 0.0243, -0.0005, -0.0001, -0.0004 | 0.541, 0.150, 0.232, 0.077 | False |
| saeen_dynamic | 102 | img | 0.0518, 0.0148, 0.0081, 0.0048 | 0.453, 0.206, 0.247, 0.094 | False |
| saeen_dynamic | 102 | aud | 0.0270, 0.0012, 0.0007, 0.0007 | 0.545, 0.149, 0.232, 0.075 | False |
| saeen_shuffle | 100 | img | 0.1252, 0.0106, -0.0008, -0.0005 | 0.044, 0.608, 0.231, 0.116 | False |
| saeen_shuffle | 100 | aud | 0.0427, 0.0004, 0.0002, 0.0002 | 0.536, 0.151, 0.236, 0.077 | False |
| saeen_shuffle | 101 | img | 0.1104, 0.0072, -0.0043, -0.0017 | 0.044, 0.148, 0.262, 0.545 | False |
| saeen_shuffle | 101 | aud | 0.0482, 0.0009, 0.0008, -0.0001 | 0.058, 0.627, 0.231, 0.083 | False |
| saeen_shuffle | 102 | img | 0.1069, 0.0072, -0.0031, -0.0007 | 0.076, 0.148, 0.698, 0.078 | False |
| saeen_shuffle | 102 | aud | 0.0509, 0.0003, 0.0006, 0.0008 | 0.057, 0.151, 0.237, 0.554 | False |

## Bağlam: eski protokol (yaklaşık enerji; seed 0–4; farklı tohum, doğrudan karşılaştırma DEĞİL)

| yöntem | temiz | 12-koşul ort. |
|---|---|---|
| attn_in_rand (eski, yaklaşık enerji, seed 0-4) | 72.21 | 53.01 |
| attn_in_rsn (eski, yaklaşık enerji, seed 0-4) | 72.59 | 54.82 |
| attn_in_spec (eski, yaklaşık enerji, seed 0-4) | 72.67 | 54.42 |
| attn_in_fix_low (eski, yaklaşık enerji, seed 0-4) | 72.58 | 54.04 |
| attn_none (eski, yaklaşık enerji, seed 0-4) | 71.87 | 42.63 |
