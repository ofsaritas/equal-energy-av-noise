| Yöntem | n | Temiz | Sonda-img | Sonda-aud | Ses gürültü 0.3 | Ses gürültü 0.5 | Görüntü gürültü 0.3 | Görüntü gürültü 0.5 | Ses yok | Görüntü yok |
|---|---|---|---|---|---|---|---|---|---|---|
| attn_drop | 3 | 72.07 ± 0.31 | 61.68 ± 0.27 | 35.45 ± 0.53 | 64.37 ± 1.89 | 63.54 ± 1.54 | 15.33 ± 1.82 | 13.62 ± 2.60 | 61.65 ± 2.45 | 27.62 ± 3.88 |
| attn_gauss | 3 | 71.65 ± 0.06 | 60.61 ± 0.31 | 35.55 ± 0.56 | 65.51 ± 1.65 | 63.04 ± 1.65 | 16.99 ± 2.82 | 14.43 ± 2.46 | 61.55 ± 0.96 | 25.82 ± 0.62 |
| attn_moddrop | 3 | 71.94 ± 0.88 | 61.34 ± 0.88 | 37.73 ± 0.62 | 66.11 ± 1.18 | 64.00 ± 1.42 | 17.75 ± 4.85 | 15.07 ± 3.12 | 61.80 ± 1.55 | 29.86 ± 2.98 |
| attn_none | 3 | 71.76 ± 0.55 | 61.05 ± 0.77 | 36.13 ± 0.65 | 66.83 ± 2.40 | 64.25 ± 1.82 | 16.94 ± 3.67 | 14.51 ± 3.15 | 61.77 ± 1.40 | 26.26 ± 1.86 |
| attn_pin_norho | 3 | 71.60 ± 0.52 | 61.50 ± 0.47 | 36.48 ± 0.21 | 65.97 ± 1.23 | 63.14 ± 0.71 | 19.11 ± 1.71 | 15.66 ± 0.48 | 61.90 ± 0.79 | 26.97 ± 3.72 |
| attn_pin | 3 | 71.95 ± 0.44 | 61.22 ± 0.43 | 36.07 ± 1.71 | 66.17 ± 0.70 | 64.33 ± 0.66 | 15.91 ± 2.85 | 13.55 ± 2.07 | 61.98 ± 1.30 | 27.62 ± 1.92 |
| attn_pin_shared | 3 | 71.81 ± 0.24 | 61.60 ± 0.26 | 34.39 ± 1.97 | 66.13 ± 1.32 | 64.42 ± 0.86 | 16.00 ± 5.40 | 14.72 ± 5.96 | 62.39 ± 0.59 | 26.35 ± 2.64 |

Değerler test doğruluğu (%), tohumlar üzerinden ortalama ± örneklem std. n = tohum sayısı.
- attn_pin_norho σ[img] bant ortalaması (düşük→yüksek frekans): 0.221
- attn_pin_norho σ[aud] bant ortalaması (düşük→yüksek frekans): 0.250
- attn_pin σ[img] bant ortalaması (düşük→yüksek frekans): 0.266
- attn_pin σ[aud] bant ortalaması (düşük→yüksek frekans): 0.170
- attn_pin_shared σ[img] bant ortalaması (düşük→yüksek frekans): 0.230
- attn_pin_shared σ[aud] bant ortalaması (düşük→yüksek frekans): 0.230
