# Veri / split / grup denetimi (2 Aralık 2026) — PROTOCOL_LOCK 4.1

Kaynak: `kod/audit/data_audit.py` → `result/audit/data_audit.{json,md}` (names.txt, split.npy, labels.npy, meta.json; salt okunur). Split üretim kodu: `prep_cremad.py`, `prep_ave.py`, `prep_vgg.py`. Piksel/ses **içerik** tekrarı yalnızca AV-MNIST için ölçüldü (`result/avmnist_veri_kontrolu.md`, 27 Kasım); CREMA-D/AVE/VGGSound için içerik tekrarı NOT_RUN.

| veri seti | split kaynağı | grup | grup çakışması | sonuç |
|---|---|---|---|---|
| AV-MNIST | MultiBench: train dosyasının ilk 55 000'i = train, son 5 000'i = valid; test dosyası = test | ses klibi | train–test: 1 klip; valid–test: 2; **train–valid: 1600 klip** | test temiz (görüntü ve çift çakışması 0). Valid, train ile ses kliplerini paylaşıyor → valid yalnız checkpoint seçimi için; iyimser. Ses etiketi tutarsız (klip başına en sık etiket payı ≈ 0.44) |
| CREMA-D | OGM-GE listesi: train.csv 6 698 / test.csv 744; valid = train'in rastgele %10'u (seed 0, klip düzeyinde) | aktör (91) | **91 aktörün tamamı train, valid ve test'te var** (test örneklerinin 744/744'ü train'de görülen aktörden) | split **konuşmacı bağımsız değil**. Bu OGM-GE benchmark kuralıdır ve tüm yöntemler aynı bölmeyi kullanır; ama mutlak doğruluk "yeni konuşmacıya genelleme" diye okunamaz. Makalede bu ifade yok → eklenmeli (sınırlılık) |
| AVE | resmî liste (train/val/test), 91 çoklu listeli giriş çıkarılmış (n 4143 → 4052) | video kimliği | **0** (4052 grup, 4052 video) | grup güvenli. Sınıf başına en az 6 valid/test örneği (28 sınıf) → test sınıf-bazlı gürültülü |
| VGGSound-30 | CSV'nin kendi bölmesi (train/test); valid = train'in rastgele %10'u (seed 0) | YouTube video kimliği | train–valid: 141 video (282 klip, valid'in %4.9'u); **train–test: 0** | test grup güvenli; valid yalnız checkpoint seçimi için. 20 arşivden 1 tanesi okunamadı (parça 8): 31 500 seçilen kliptan 30 074 kullanıldı (1 426 eksik); eksiklik sınıflar arasında tekdüze olup olmadığı denetlenmedi |

## Sonuçlar ve yorum
1. Test kümeleri için örnek tekrarı yok; AVE ve VGGSound-30 testleri kaynak video ile ayrık. CREMA-D testi aynı aktörleri train ile paylaşıyor (benchmark kuralı). AV-MNIST testi MultiBench'in kendi bölmesi.
2. Valid kümeleri (AV-MNIST, CREMA-D, VGGSound-30) train ile grup/klip paylaşıyor; bu yalnız en iyi epoch seçimi için kullanılıyor, test hiçbir seçimde kullanılmadı. Seçim iyimserliği (valid ≥ test) beklenir; yöntemler arası karşılaştırmayı yanlı kılması için bir neden saptanmadı, ama ölçülmedi.
3. **Önceden kilitli kural (PROTOCOL_LOCK §1)**: grup güvenliği doğrulanmadan P1 doğrulayıcı koşulları başlatılmaz. Sonuç: AVE ve VGGSound-30 test grup güvenli (VERIFIED, bu denetim); CREMA-D konuşmacı bağımsız değil → CREMA-D sonuçları "konuşmacı bağımsız olmayan bölmede" etiketiyle yazılacak; AV-MNIST valid–train klip paylaşımı etiketiyle yazılacak.
4. VGGSound-30'da validation (%83) / test (%60) farkının nedeni bu denetimle açıklanamadı: valid train'in klip-düzeyinde rastgele alt kümesi (4.9 % aynı videodan başka kesit), test ise CSV'nin resmî ayrık bölmesi. Bu iki gerçek farkın bir kısmını açıklayabilir ama etkisi ölçülmedi: UNVERIFIED.
5. VGGSound-30 bölmesinin kaynağı: `prep_vgg.py` yerel `dataset/vgg_indirme/vggsound.csv` dosyasının 4. sütunundaki `train`/`test` etiketini kullanıyor (satır biçimi `YOUTUBEID,başlangıç,etiket,bölme`). Yerel CSV'nin resmî VGGSound dağıtımıyla birebir aynı olduğu bu oturumda ayrıca karşılaştırılmadı (UNVERIFIED).

## NOT_RUN
Piksel/ses karma (hash) çakışma kontrolü CREMA-D/AVE/VGGSound için; AVE'de "etiketli olayı kaçıran kare seçimi" oranı; VGG eksik klip dağılımı.
