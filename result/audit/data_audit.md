# Veri / split grup denetimi (2 Aralık 2026)

Yöntem: `kod/audit/data_audit.py` (names.txt + split.npy + labels.npy). Piksel/ses içerik tekrarı bu denetimde ölçülmedi (NOT_RUN).


## CREMA-D (7442 klip)

- Örnek sayısı: labels 7442, split 7442, names 7442 → uzunluk eşleşmesi: **True**
- Bölme boyutları: {'train': 6029, 'valid': 669, 'test': 744}
- Yinelenen örnek kimliği: **0**
- Grup (aktör) sayısı: 91; birden fazla bölmede görünen grup: **91** ({'train∩valid': 91, 'train∩test': 91, 'valid∩test': 91}); bu gruplara ait örnek: 7442 (100.00 %)
- valid örneklerinden train ile aynı gruptan gelen: **669 / 669** (100.0 %)
- test örneklerinden train ile aynı gruptan gelen: **744 / 744** (100.0 %)
- Sınıf sayısı 6; bölme başına en küçük sınıf örneği: {'train': 867, 'valid': 104, 'test': 105}
  - train: [867, 1022, 1020, 1021, 1037, 1062]
  - valid: [106, 126, 111, 117, 105, 104]
  - test: [114, 123, 140, 133, 129, 105]
- Aktör bazında ayrık bölme (her aktör tek bölmede): False

## AVE (4052 klip)

- Örnek sayısı: labels 4052, split 4052, names 4052 → uzunluk eşleşmesi: **True**
- Bölme boyutları: {'train': 3268, 'valid': 390, 'test': 394}
- Yinelenen örnek kimliği: **0**
- Grup (video kimliği) sayısı: 4052; birden fazla bölmede görünen grup: **0** ({}); bu gruplara ait örnek: 0 (0.00 %)
- valid örneklerinden train ile aynı gruptan gelen: **0 / 390** (0.0 %)
- test örneklerinden train ile aynı gruptan gelen: **0 / 394** (0.0 %)
- Sınıf sayısı 28; bölme başına en küçük sınıf örneği: {'train': 48, 'valid': 6, 'test': 6}
  - train: [122, 148, 67, 133, 136, 57, 48, 126, 152, 128, 135, 147, 136, 146, 79, 142, 52, 135, 111, 78, 151, 89, 82, 144, 142, 112, 123, 147]
  - valid: [15, 18, 8, 12, 17, 6, 6, 16, 18, 16, 16, 18, 17, 18, 10, 17, 6, 17, 11, 8, 18, 10, 10, 18, 17, 13, 16, 18]
  - test: [15, 17, 8, 18, 17, 6, 6, 16, 18, 16, 16, 17, 17, 18, 10, 17, 6, 16, 13, 9, 17, 10, 10, 18, 17, 13, 16, 17]
- Hazırlama meta verisi: n_listed 4143, n 4052, çoklu listeden çıkarılan 91, birden fazla listede/sınıfta görünen video 45

## VGGSound-30 (30074 klip)

- Örnek sayısı: labels 30074, split 30074, names 30074 → uzunluk eşleşmesi: **True**
- Bölme boyutları: {'train': 25783, 'valid': 2864, 'test': 1427}
- Yinelenen örnek kimliği: **0**
- Grup (YouTube kimliği) sayısı: 29335; birden fazla bölmede görünen grup: **141** ({'train∩valid': 141}); bu gruplara ait örnek: 282 (0.94 %)
- valid örneklerinden train ile aynı gruptan gelen: **141 / 2864** (4.9 %)
- test örneklerinden train ile aynı gruptan gelen: **0 / 1427** (0.0 %)
- Sınıf sayısı 30; bölme başına en küçük sınıf örneği: {'train': 812, 'valid': 78, 'test': 44}
  - train: [856, 844, 849, 850, 841, 837, 872, 853, 860, 901, 896, 864, 870, 898, 889, 829, 812, 843, 858, 863, 844, 892, 870, 858, 847, 835, 850, 859, 866, 877]
  - valid: [100, 113, 95, 104, 115, 102, 78, 94, 86, 83, 78, 81, 87, 89, 99, 82, 128, 91, 97, 91, 106, 84, 81, 103, 107, 118, 94, 94, 87, 97]
  - test: [47, 48, 49, 47, 47, 50, 46, 48, 45, 48, 48, 50, 48, 49, 44, 46, 47, 48, 50, 50, 50, 46, 47, 48, 45, 48, 48, 48, 48, 44]
- Hazırlama meta verisi: seçilen 31500, kullanılan 30074, eksik/okunamayan 1426, eksik parça [8]
- VGGSound-30: test = yerel vggsound.csv'nin `test` etiketi (prep_vgg.py), valid = train'in rastgele %10'u (seed 0). Yerel CSV'nin resmî dağıtımla birebir aynılığı bu betikte denetlenmedi (UNVERIFIED).
