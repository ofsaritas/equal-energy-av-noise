# AV-MNIST veri kontrolü (27 Kasım 2026)

**Neden yapıldı:** Kullanıcı, train/valid/test ayrımında sızıntı olup olmadığını sordu. Bu kontrol daha önce **yapılmamıştı**; ilk turda yalnızca dosya şekilleri doğrulanmıştı.
**Yöntem:** Her örneğin ham baytlarının SHA-1 özeti alındı (`numpy` dizisi, `tobytes`) ve kümeler arasındaki kesişimler sayıldı. Bölme, kodun kullandığıyla aynı: train = train dosyasının ilk 55000 örneği, valid = son 5000, test = test dosyası.
**Veri:** `dataset/avmnist_indirme/avmnist/`, arşivin SHA-256'sı `00_PROJE_DURUMU.md` dosyasında.

## 1. Kümeler arası çakışma

| Modalite | Train içinde benzersiz | Test içinde benzersiz | train∩test | valid∩test | train∩valid |
|---|---|---|---|---|---|
| Görüntü | 60000 / 60000 | 10000 / 10000 | 0 | 0 | 0 |
| Ses | **1601 / 60000** | **401 / 10000** | 1 klip | 2 klip | 1600 klip |
| (görüntü, ses) çifti | — | — | **0** | — | — |

- **Görüntüler:** Hiç tekrar ve çakışma yok.
- **Ses:** Train'de yalnızca 1601 farklı spektrogram var. Her biri 31–39 kez tekrar ediyor (medyan 34). Test'te 401 farklı spektrogram var. Train ve test **neredeyse tamamen farklı klipler** kullanıyor; yalnızca 1–2 klip ortak.
- **Valid kümesi**, train dosyasından ayrıldığı için aynı ses kliplerini paylaşıyor (1600 klip). Bu MultiBench'in kendi bölmesi. Sonuç: valid'deki ses performansı test'tekinden iyimser olabilir.
- Hiçbir (görüntü, ses) çifti train ile test arasında tekrar etmiyor.

**Sonuç:** Train ile test arasında anlamlı bir sızıntı yok. 1. turdaki SIPN çöküşü veri bölmesinden kaynaklanmıyor; çöküş yalnızca ρ bayrağına bağlı olarak ortaya çıkıyor ve aynı veriyle diğer yöntemler normal çalışıyor (`avmnist_teshis.md`).

## 2. Önemli bulgu: ses etiketi tutarsız

Aynı ses spektrogramı, train'de **farklı rakam etiketleriyle** eşleşmiş: 1601 klibin 1600'ü birden fazla etikete sahip.
- Her klip için en sık etiketin payı: ortalama 0.443, medyan 0.444 (en düşük 0.162, en yüksek 1.0).
- Örnek: bir klibin etiket dağılımı {5: 10, 1: 6, 7: 6, 4: 3, 6: 3, …}.
- Bu nedenle, yalnızca sese bakan bir sınıflandırıcının train'deki **üst sınırı yaklaşık %44.3** (her klip için çoğunluk etiketi tahmin edilirse).

**Etkileri:**
- Ses sondasının düşük doğruluğu (%38–40) büyük ölçüde **verinin kendisinden** kaynaklanıyor, optimizasyon dengesizliğinden değil.
- Bu yüzden AV-MNIST, "dengesizliğe duyarlı gürültü" iddiasını sınamak için **zayıf bir test ortamı.** Zayıf modalite, öğrenme dinamiği yüzünden değil, etiket gürültüsü yüzünden zayıf.
- Bu durumun kasıtlı olup olmadığı (AV-MNIST'in orijinal tasarımı mı, MultiBench dosyasının bir özelliği mi) **doğrulanmadı.** Orijinal AV-MNIST kaynağı okunmadı.
