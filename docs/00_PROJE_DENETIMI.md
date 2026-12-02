# Proje denetimi (2 Aralık 2026) — 1. aşama

Durum etiketleri: DONE, RUNNING, PILOT, FAILED, NOT_RUN, BLOCKED, UNVERIFIED. Bu dosya yalnız bu oturumda fiilen yapılan denetimi içerir.

## Ortam (ölçüldü)
- Windows Server 2022; GPU NVIDIA L40S 46 068 MiB (denetim sırasında 18.3 GB dolu, %100 kullanım: VPN koşuları çalışıyor); PyTorch 2.5.1+cu121; Python 3.11.
- Disk F: 600 GB, 542 GB dolu, **59 GB boş (%91)**. Büyük checkpoint/veri indirmeleri için sınırlı.
- **Proje bir git deposu değil** (git durumu/hash yok). Kod sürümü olarak her koşu JSON'unda `code_sha256_16` (VPN görüntü deneyi) ve `result/` zaman damgası var; eski sipn koşuları için kod hash'i kayıtlı değil: UNVERIFIED. Yeni işler `kod/audit/` altında, mevcut dosyalara dokunmadan yazıldı. Not: her koşu için "git hash" şartı karşılanamaz; yerine dosya SHA-256 kaydı kullanılacak (`PROTOCOL_LOCK.md`).
- Çalışan işler durdurulmadı: VPN resmî-ayar deneyi (zincirler + yeniden deneme betiği) sürüyor, bkz. EXPERIMENT_STATUS.md.

## Yöntem – kod – sonuç eşlemesi (kaynak: kod/sipn/train.py başlığı, result/final_*)
`result/final_{avmnist,cremad,ave,vgg}/` altında yöntem adları (dosya adı): attn_none, attn_drop, attn_gauss, attn_in_gauss, attn_in_rand, attn_in_pin (öğrenilen, eşitsiz), attn_in_pin_eq (= makaledeki **in_min**), attn_in_adv_eq (= **in_max**), attn_in_adv_xm (= in_max_xm), attn_in_fix_low, attn_in_fix_xm, attn_in_spec, attn_in_rsn, attn_in_rwn, attn_pin; gauss, moddrop, none, ogmge, pini, sipn, tempo_fwd (eski, eğitim-kaybı tabanlı tür). VPN: `result/vpn_{avmnist,cremad,ave}` (vpn, vpneq, rand2, vpnmatch), ayar aramaları `result/vpn_tune_*`; resmî-ayar VPN: `result/vpn_resmi/`.
Makaledeki 22 yöntem sayımı ile VPN ek deneyleri ayrı tutuluyor (VPN: vpn_stats.py, ayrı ön kayıt `vpn_deneyi_onkayit.md`).
Not: makale adları (in_min, in_max, in_max_xm) dosya adlarından farklı; eşleme tablosunu makale-ek tablolarıyla elle doğrulamadım: UNVERIFIED (yalnız in_min ↔ attn_in_pin_eq değerleri örtüşüyor, aşağıda).

## Tablo 1 kontrol değerleri — ham sonuçlardan yeniden hesaplandı (DONE)
12 koşulun ortalaması (eski tanım), `result/final_*/*_s*.json`:

| yöntem | AV-MNIST (n) | CREMA-D (n) | AVE (n) | VGGSound-30 (n) | beklenen (istek) |
|---|---|---|---|---|---|
| attn_none | 42.63 (5) | 54.47 (5) | 52.75 (5) | 49.19 (3) | 42.63 / 54.47 / 52.75 / 49.19 |
| in_rand (attn_in_rand) | 53.01 (5) | 61.92 (5) | 56.04 (5) | 51.03 (3) | 53.01 / 61.92 / 56.04 / 51.03 |
| in_min (attn_in_pin_eq) | 47.16 (5) | 61.13 (5) | 55.38 (5) | 50.84 (3) | 47.16 / 61.13 / 55.38 / 50.84 |
| in_rsn (attn_in_rsn) | 54.82 (5) | 61.98 (5) | 57.50 (5) | 51.18 (3) | 54.82 / 61.98 / 57.50 / 51.18 |

16 değerin 16'sı 0.01 puan içinde örtüşüyor; fark yok. (in_rand ve in_rsn VGGSound-30 hücreleri n = 3 seed ile, makaledeki azaltılmış protokolle uyumlu.)

## Veri durumu (kısmen doğrulandı)
- `dataset/`: ave_indirme, ave_islenmis, avmnist_indirme, cremad_indirme, cremad_islenmis, vgg_indirme, vgg_islenmis, pretrained, vpn_resmi (yeni).
- Veri manifesti/hash dökümü, split–grup çakışması, AVE etiketli olayı kaçırma oranı, CREMA-D konuşmacı bağımsızlığı, VGGSound-30 validation %83 / test %60 farkı: **NOT_RUN** (bu oturumda yapılmadı; 4. bölüm işi). Önceki oturumlarda yapılan veri kontrolü `result/avmnist_veri_kontrolu.md`'de; diğer veri setleri için aynı titizlikte kontrol kaydı yok.

## Eşit enerji denetimi — ÖNEMLİ BULGU (DONE, `ai_md/03_ENERJI_ESITLIGI.md`, `result/audit/energy_audit.md`)
Makaledeki enerji eşitliği "yaklaşık" ve **gerçek uzayda ölçülmemişti**. Ölçüm (s = 1 sabit, 4096 örnek, aynı girdi dağılımı): rms(δ)²/(s² rms(x)²) =
AV-MNIST görüntü (28×28): beyaz 0.965, düşük-bant yoğun (mix=0) 0.883, sinyal-gücü kuralı 0.896, rastgele spektrum 0.938 (örnek-başı %5–%95 aralığı 0.65–1.14);
AV-MNIST ses (112×112): 0.975–0.991; CREMA-D 224×224 ve 257×188: 0.982–0.996; tek/çift olmayan 33×31: 0.875–0.983.
Yani küçük girdide (AV-MNIST görüntü) bant payı değiştikçe gerçek enerji **%10'a kadar** düşüyor ve örnek başına %35'e kadar sapıyor. Bu, makaledeki eşit enerji iddiasını bu veri setinde zayıflatıyor: öğrenilen/yoğun dağıtımlar beyaz/rastgeleden biraz **daha az** enerji almış olabilir. Makale bunu "yaklaşık" diye anmıştı ama büyüklüğünü vermiyordu. Sonuçlar (öğrenilen gürültü rastgeleyi geçmiyor) bu sapmanın yönüyle çelişmiyor ama kesin protokolle yeniden eğitim yapılmadan bu bir kısıt olarak kalır.

## Riskler
1. Test verisi daha önce görüldü (makaledeki tüm sonuçlar); yeni yöntemler bu kümelerde yalnız **keşif/benchmark** olarak etiketlenebilir; kilitli dış test kümesi yok (AVROBUSTBENCH uyumluluğu doğrulanmadı: NOT_RUN).
2. Enerji eşitliği yaklaşık; kesin protokol yeni koşular gerektiriyor.
3. Ortak GPU: VPN koşuları bitene kadar yeni eğitimler yavaş.
4. 15 Aralık için ~13 gün; kapsamın tamamı sığmaz (bkz. PROTOCOL_LOCK.md "Kapsam ve öncelik").
5. Çöken VPN koşuları (OSError 22) yeniden deneniyor.

## İlk reprodüksiyon raporu
Tablo 1 kontrol değerleri ham sonuçlardan yeniden üretildi (yukarıda). Tabloların tamamı (Tablo 2–3, Şekil 1–2, ek tablolar) bu oturumda yeniden hesaplanmadı; bunlar `kod/sipn/build_paper.py` ile `«»` yer tutucularından üretiliyor ve her derlemede ham dosyalardan hesaplanıyor (önceki oturumlarda çalıştırıldı); bu denetimde ayrıca doğrulanmadı: UNVERIFIED.
