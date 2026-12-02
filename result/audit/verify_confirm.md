# Doğrulayıcı koşuların bağımsız denetimi (Katman 1)

- Bulunan koşu: **210 / 210**; sorun sayısı: **0**
- Kod özeti dağılımı (code_sha256_16): {'d561a525fc6a710f': 210}  (birden fazla özet = koşular sırasında kod değişti; PROTOCOL_LOCK'ta kayıtlı: checkpoint kaydı, enerji denetimi düzeltmesi)

## Bağımsız yeniden hesap (ham JSON) ve özet dosyasıyla karşılaştırma

| veri | karşılaştırma | ham fark | ham %95 GA | ham p | özet dosyası fark | uyum |
|---|---|---|---|---|---|---|
| avmnist | saeen_static − ex_rand | +2.260 | [+1.37, +3.15] | 0.0003 | +2.259 | evet |
| avmnist | saeen_static − ex_rsn | +0.164 | [-0.61, +0.94] | 0.6429 | +0.164 | evet |
| avmnist | saeen_dynamic − ex_rsn | -0.077 | [-0.98, +0.82] | 0.8502 | -0.077 | evet |
| avmnist | saeen_static − ex_spec | +9.662 | [+8.67, +10.66] | 0.0000 | +9.662 | evet |
| ave | saeen_static − ex_rand | +0.319 | [-0.48, +1.12] | 0.3917 | +0.319 | evet |
| ave | saeen_static − ex_rsn | +0.205 | [-0.72, +1.13] | 0.6296 | +0.205 | evet |
| ave | saeen_dynamic − ex_rsn | -0.019 | [-1.06, +1.02] | 0.9678 | -0.019 | evet |
| ave | saeen_static − ex_spec | +2.398 | [+1.49, +3.31] | 0.0002 | +2.398 | evet |
| cremad | saeen_static − ex_rand | +0.663 | [-0.55, +1.87] | 0.2462 | +0.663 | evet |
| cremad | saeen_static − ex_rsn | -0.207 | [-1.26, +0.85] | 0.6670 | -0.207 | evet |
| cremad | saeen_dynamic − ex_rsn | -0.264 | [-1.26, +0.73] | 0.5630 | -0.264 | evet |
| cremad | saeen_static − ex_spec | +3.314 | [+2.14, +4.49] | 0.0001 | +3.314 | evet |

## Eşleştirme kontrolü
Aynı seed'de farklı yöntemlerin 0. epoch eğitim kaybı farkı (AV-MNIST; ilk epoch gürültü beyaz/benzer olduğundan yakın olmalı): s200: 0.006, s201: 0.008, s202: 0.006, s203: 0.018, s204: 0.001

Sonuç: sorun sayısı 0.
