# Ortak bozulma, waveform ve harici dayanıklılık benchmark'ı (3 Aralık 2026)

| iş | durum | not |
|---|---|---|
| Ortak (eşzamanlı) görüntü+ses bozulmaları | **NOT_RUN** | Kodlanmadı. Mevcut 12 koşul tek-modalite bozulması (+ modalite çıkarma); eşzamanlı bozulma yok. |
| Waveform düzeyi ses bozulmaları (gürültü, yansıma, kodek) | **NOT_RUN** | Kodlanmadı; ses işleme hattı log-spektrogramı depoluyor (ham dalga biçimi depolanmadı), bu yüzden waveform bozulması için ses dosyalarının yeniden işlenmesi gerekir. |
| AVROBUSTBENCH / VGGSound-2C uyumu | **NOT_RUN / UNVERIFIED** | Kaynak, veri kartı ve ön işlem uyumluluğu bu oturumda doğrulanmadı; kullanılmadı. Makalede anılmıyor. |
| Önceden eğitilmiş ses omurgası | **NOT_RUN** | Yalnız görüntü kolu ImageNet-önceden eğitilmiş (CREMA-D/AVE); ses kolu sıfırdan. |
| Test-zamanı tek-bant müdahale analizi (checkpoint'lerle) | RUNNING | `kod/sipn/ckpt_band_eval.py` → `result/bandeval_<veri>.md`; çıktı gelince `05_DC_SPEKTRAL_NEDENSELLIK.md`'ye işlenir. Tanı amaçlı (test seti kullanılır, hiçbir seçimde değil). |

Makaleye yansıması: sınırlılıklarda "Gaussian test noise belongs to the same family as the training noise of several methods; only blur and pink noise are unseen" ifadesi korunur; dış benchmark yok.
