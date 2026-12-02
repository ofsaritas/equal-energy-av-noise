# Resmî-ayar VPN: bağımsız denetim

- Bulunan koşu: 160 / 160; sorun sayısı: **0**; kod özeti dağılımı: {'1c3296bd7826e743': 160}
- Eşleşme: A = resmî kod varsayılanları (SGD lr 0.1, 200 epoch), B = makale metni (lr 1e-3, 40 epoch DNN3 / 100 epoch ResNet18). Bizim sapmalarımız: yeniden yazılmış kod (kopya değil), doğrulama bölümü ayrıldı, makale tablosundaki baz değerler yeniden üretilmedi.

| düzenek | yöntem | test (gürültü kapalı) ort ± sd | gürültü/girdi son epoch (%) | özet dosyası ort | uyum |
|---|---|---|---|---|---|
| fashion_dnn3_A | base | 90.26 ± 0.07 | 0.00 | 90.26 | evet |
| fashion_dnn3_A | randpix | 90.25 ± 0.08 | 72.64 | 90.25 | evet |
| fashion_dnn3_A | vpn | 90.37 ± 0.18 | 0.99 | 90.37 | evet |
| fashion_dnn3_A | match | 90.27 ± 0.08 | 0.99 | 90.27 | evet |
| fashion_dnn3_B | base | 82.52 ± 0.09 | 0.00 | 82.52 | evet |
| fashion_dnn3_B | randpix | 81.25 ± 0.12 | 72.58 | 81.25 | evet |
| fashion_dnn3_B | vpn | 82.51 ± 0.08 | 0.17 | 82.51 | evet |
| fashion_dnn3_B | match | 82.51 ± 0.08 | 0.17 | 82.51 | evet |
| fashion_resnet18_A | base | 93.44 ± 0.18 | 0.00 | 93.44 | evet |
| fashion_resnet18_A | randpix | 93.90 ± 0.23 | 72.64 | 93.90 | evet |
| fashion_resnet18_A | vpn | 93.42 ± 0.12 | 1.45 | 93.42 | evet |
| fashion_resnet18_A | match | 93.46 ± 0.08 | 1.45 | 93.46 | evet |
| fashion_resnet18_B | base | 91.07 ± 0.21 | 0.00 | 91.07 | evet |
| fashion_resnet18_B | randpix | 92.35 ± 0.23 | 72.61 | 92.35 | evet |
| fashion_resnet18_B | vpn | 91.06 ± 0.17 | 0.29 | 91.06 | evet |
| fashion_resnet18_B | match | 91.17 ± 0.19 | 0.29 | 91.17 | evet |
| cifar10_dnn3_A | base | 54.82 ± 0.32 | 0.00 | 54.82 | evet |
| cifar10_dnn3_A | randpix | 56.05 ± 0.39 | 60.43 | 56.05 | evet |
| cifar10_dnn3_A | vpn | 54.90 ± 0.27 | 1.12 | 54.90 | evet |
| cifar10_dnn3_A | match | 54.43 ± 0.56 | 1.12 | 54.43 | evet |
| cifar10_dnn3_B | base | 42.29 ± 0.09 | 0.00 | 42.29 | evet |
| cifar10_dnn3_B | randpix | 40.49 ± 0.17 | 60.43 | 40.49 | evet |
| cifar10_dnn3_B | vpn | 42.30 ± 0.13 | 0.06 | 42.30 | evet |
| cifar10_dnn3_B | match | 42.28 ± 0.11 | 0.06 | 42.28 | evet |
| cifar10_resnet18_A | base | 84.31 ± 1.37 | 0.00 | 84.31 | evet |
| cifar10_resnet18_A | randpix | 85.34 ± 1.36 | 60.43 | 85.34 | evet |
| cifar10_resnet18_A | vpn | 83.08 ± 1.17 | 1.10 | 83.08 | evet |
| cifar10_resnet18_A | match | 83.34 ± 2.68 | 1.10 | 83.34 | evet |
| cifar10_resnet18_B | base | 70.54 ± 0.51 | 0.00 | 70.54 | evet |
| cifar10_resnet18_B | randpix | 73.67 ± 0.62 | 60.44 | 73.67 | evet |
| cifar10_resnet18_B | vpn | 70.81 ± 0.56 | 0.30 | 70.81 | evet |
| cifar10_resnet18_B | match | 70.90 ± 0.49 | 0.30 | 70.90 | evet |

Sonuç: sorun sayısı 0.
