
## fashion, dnn3, eğitim A

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 90.26 ± 0.07 | 90.26 ± 0.07 | 0.00 (0.00 - 0.00) |
| randpix | 90.25 ± 0.08 | 87.85 ± 0.11 | 72.64 (72.59 - 72.70) |
| vpn | 90.37 ± 0.18 | 90.37 ± 0.20 | 0.99 (0.98 - 1.01) |
| match | 90.27 ± 0.08 | 90.26 ± 0.08 | 0.99 (0.98 - 1.01) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 10.1 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): -0.057

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | +0.11 [-0.14, +0.37] | 0.2886 | 1.0000 |
| vpn − base | açık | +0.11 [-0.17, +0.39] | 0.3479 | 1.0000 |
| vpn − match | kapalı | +0.10 [-0.13, +0.34] | 0.2845 | 1.0000 |
| vpn − match | açık | +0.11 [-0.14, +0.35] | 0.2908 | 1.0000 |
| match − base | kapalı | +0.01 [-0.17, +0.19] | 0.8878 | 1.0000 |
| match − base | açık | +0.00 [-0.17, +0.17] | 0.9753 | 1.0000 |
| randpix − base | kapalı | -0.01 [-0.19, +0.18] | 0.9329 | 1.0000 |
| randpix − base | açık | -2.41 [-2.57, -2.24] | 0.0000 | 0.0000 |

## fashion, dnn3, eğitim B

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 82.52 ± 0.09 | 82.52 ± 0.09 | 0.00 (0.00 - 0.00) |
| randpix | 81.25 ± 0.12 | 79.72 ± 0.02 | 72.58 (72.55 - 72.63) |
| vpn | 82.51 ± 0.08 | 82.52 ± 0.08 | 0.17 (0.16 - 0.17) |
| match | 82.51 ± 0.08 | 82.51 ± 0.09 | 0.17 (0.16 - 0.17) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 10.1 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): +0.079

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | -0.01 [-0.02, +0.01] | 0.2420 | 0.7259 |
| vpn − base | açık | -0.01 [-0.02, +0.01] | 0.4263 | 0.8526 |
| vpn − match | kapalı | +0.00 [-0.00, +0.01] | 0.1778 | 0.7112 |
| vpn − match | açık | +0.01 [-0.02, +0.03] | 0.5529 | 0.8526 |
| match − base | kapalı | -0.01 [-0.03, +0.00] | 0.0705 | 0.4229 |
| match − base | açık | -0.01 [-0.03, +0.00] | 0.1087 | 0.5435 |
| randpix − base | kapalı | -1.27 [-1.36, -1.18] | 0.0000 | 0.0000 |
| randpix − base | açık | -2.80 [-2.92, -2.68] | 0.0000 | 0.0000 |

## fashion, resnet18, eğitim A

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 93.44 ± 0.18 | 93.44 ± 0.18 | 0.00 (0.00 - 0.00) |
| randpix | 93.90 ± 0.23 | 93.68 ± 0.10 | 72.64 (72.59 - 72.70) |
| vpn | 93.42 ± 0.12 | 93.39 ± 0.15 | 1.45 (1.05 - 1.69) |
| match | 93.46 ± 0.08 | 93.47 ± 0.13 | 1.45 (1.05 - 1.68) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 10.1 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): -0.171

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | -0.02 [-0.22, +0.18] | 0.7903 | 1.0000 |
| vpn − base | açık | -0.05 [-0.28, +0.18] | 0.5735 | 1.0000 |
| vpn − match | kapalı | -0.04 [-0.16, +0.09] | 0.4427 | 1.0000 |
| vpn − match | açık | -0.08 [-0.21, +0.05] | 0.1681 | 1.0000 |
| match − base | kapalı | +0.02 [-0.24, +0.27] | 0.8552 | 1.0000 |
| match − base | açık | +0.03 [-0.26, +0.32] | 0.8038 | 1.0000 |
| randpix − base | kapalı | +0.46 [+0.31, +0.60] | 0.0010 | 0.0081 |
| randpix − base | açık | +0.24 [+0.04, +0.44] | 0.0293 | 0.2053 |

## fashion, resnet18, eğitim B

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 91.07 ± 0.21 | 91.07 ± 0.21 | 0.00 (0.00 - 0.00) |
| randpix | 92.35 ± 0.23 | 91.50 ± 0.17 | 72.61 (72.59 - 72.63) |
| vpn | 91.06 ± 0.17 | 91.07 ± 0.16 | 0.29 (0.25 - 0.32) |
| match | 91.17 ± 0.19 | 91.19 ± 0.15 | 0.29 (0.25 - 0.32) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 10.3 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): -0.070

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | -0.01 [-0.28, +0.26] | 0.9083 | 1.0000 |
| vpn − base | açık | +0.00 [-0.28, +0.28] | 0.9851 | 1.0000 |
| vpn − match | kapalı | -0.11 [-0.40, +0.17] | 0.3237 | 1.0000 |
| vpn − match | açık | -0.12 [-0.37, +0.13] | 0.2582 | 1.0000 |
| match − base | kapalı | +0.10 [-0.25, +0.46] | 0.4688 | 1.0000 |
| match − base | açık | +0.12 [-0.22, +0.46] | 0.3723 | 1.0000 |
| randpix − base | kapalı | +1.28 [+0.82, +1.74] | 0.0015 | 0.0120 |
| randpix − base | açık | +0.43 [-0.01, +0.87] | 0.0524 | 0.3667 |

## cifar10, dnn3, eğitim A

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 54.82 ± 0.32 | 54.82 ± 0.32 | 0.00 (0.00 - 0.00) |
| randpix | 56.05 ± 0.39 | 53.24 ± 0.17 | 60.43 (60.40 - 60.46) |
| vpn | 54.90 ± 0.27 | 54.89 ± 0.33 | 1.12 (1.11 - 1.13) |
| match | 54.43 ± 0.56 | 54.46 ± 0.52 | 1.12 (1.11 - 1.13) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 9.6 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): +0.006

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | +0.08 [-0.50, +0.66] | 0.7153 | 1.0000 |
| vpn − base | açık | +0.07 [-0.56, +0.71] | 0.7686 | 1.0000 |
| vpn − match | kapalı | +0.47 [-0.26, +1.20] | 0.1474 | 0.8846 |
| vpn − match | açık | +0.42 [-0.28, +1.13] | 0.1707 | 0.8846 |
| match − base | kapalı | -0.39 [-1.15, +0.38] | 0.2323 | 0.9293 |
| match − base | açık | -0.35 [-1.07, +0.36] | 0.2433 | 0.9293 |
| randpix − base | kapalı | +1.24 [+0.47, +2.00] | 0.0109 | 0.0760 |
| randpix − base | açık | -1.57 [-1.92, -1.23] | 0.0002 | 0.0017 |

## cifar10, dnn3, eğitim B

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 42.29 ± 0.09 | 42.29 ± 0.09 | 0.00 (0.00 - 0.00) |
| randpix | 40.49 ± 0.17 | 39.78 ± 0.28 | 60.43 (60.41 - 60.44) |
| vpn | 42.30 ± 0.13 | 42.29 ± 0.13 | 0.06 (0.05 - 0.06) |
| match | 42.28 ± 0.11 | 42.29 ± 0.11 | 0.06 (0.05 - 0.06) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 9.6 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): -0.009

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | +0.01 [-0.04, +0.06] | 0.6842 | 1.0000 |
| vpn − base | açık | +0.00 [-0.05, +0.05] | 0.9169 | 1.0000 |
| vpn − match | kapalı | +0.01 [-0.02, +0.05] | 0.3627 | 1.0000 |
| vpn − match | açık | +0.00 [-0.04, +0.05] | 0.8216 | 1.0000 |
| match − base | kapalı | -0.01 [-0.04, +0.03] | 0.6657 | 1.0000 |
| match − base | açık | -0.00 [-0.04, +0.03] | 0.8868 | 1.0000 |
| randpix − base | kapalı | -1.80 [-1.98, -1.62] | 0.0000 | 0.0001 |
| randpix − base | açık | -2.50 [-2.77, -2.23] | 0.0000 | 0.0001 |

## cifar10, resnet18, eğitim A

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 84.31 ± 1.37 | 84.31 ± 1.37 | 0.00 (0.00 - 0.00) |
| randpix | 85.34 ± 1.36 | 84.77 ± 1.54 | 60.43 (60.40 - 60.46) |
| vpn | 83.08 ± 1.17 | 83.08 ± 1.13 | 1.10 (0.98 - 1.32) |
| match | 83.34 ± 2.68 | 83.33 ± 2.71 | 1.10 (0.97 - 1.32) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 9.8 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): +0.016

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | -1.23 [-2.94, +0.48] | 0.1173 | 0.8914 |
| vpn − base | açık | -1.23 [-2.90, +0.45] | 0.1114 | 0.8914 |
| vpn − match | kapalı | -0.26 [-3.59, +3.07] | 0.8378 | 1.0000 |
| vpn − match | açık | -0.25 [-3.62, +3.12] | 0.8470 | 1.0000 |
| match − base | kapalı | -0.97 [-3.43, +1.50] | 0.3376 | 1.0000 |
| match − base | açık | -0.98 [-3.45, +1.50] | 0.3355 | 1.0000 |
| randpix − base | kapalı | +1.04 [-1.58, +3.66] | 0.3338 | 1.0000 |
| randpix − base | açık | +0.46 [-2.50, +3.42] | 0.6859 | 1.0000 |

## cifar10, resnet18, eğitim B

| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |
|---|---|---|---|
| base | 70.54 ± 0.51 | 70.54 ± 0.51 | 0.00 (0.00 - 0.00) |
| randpix | 73.67 ± 0.62 | 71.52 ± 0.38 | 60.44 (60.43 - 60.46) |
| vpn | 70.81 ± 0.56 | 70.81 ± 0.59 | 0.30 (0.28 - 0.31) |
| match | 70.90 ± 0.49 | 70.92 ± 0.44 | 0.30 (0.28 - 0.31) |

Yalnız gürültü: doğru koşulda doğruluk 10.0, yanlış koşulla uyum 9.9 (şans 10.0). std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): +0.002

| A − B | ölçüt | Δ [%95 GA] | p | Holm p |
|---|---|---|---|---|
| vpn − base | kapalı | +0.26 [-0.39, +0.92] | 0.3253 | 1.0000 |
| vpn − base | açık | +0.26 [-0.40, +0.92] | 0.3338 | 1.0000 |
| vpn − match | kapalı | -0.09 [-0.76, +0.57] | 0.7198 | 1.0000 |
| vpn − match | açık | -0.11 [-0.78, +0.55] | 0.6603 | 1.0000 |
| match − base | kapalı | +0.36 [-0.40, +1.11] | 0.2611 | 1.0000 |
| match − base | açık | +0.38 [-0.41, +1.16] | 0.2538 | 1.0000 |
| randpix − base | kapalı | +3.13 [+2.50, +3.76] | 0.0002 | 0.0013 |
| randpix − base | açık | +0.98 [+0.51, +1.45] | 0.0044 | 0.0309 |
