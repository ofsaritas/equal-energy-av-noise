# EXPERIMENT_STATUS — 2 Aralık 2026, 03:00 civarı

| iş | durum | komut / çıktı / not |
|---|---|---|
| Resmî-ayar VPN: Fashion-MNIST DNN3 (A, B) 40 koşu | DONE | `bash kod/sipn/run_vpn_resmi.sh fashion`; `result/vpn_resmi/fashion_dnn3_{A,B}/` |
| Resmî-ayar VPN: CIFAR-10 DNN3 (A, B) 40 koşu | DONE | `result/vpn_resmi/cifar10_dnn3_{A,B}/`; istatistik `result/vpn_resmi_sonuc.md` |
| Resmî-ayar VPN: Fashion-MNIST ResNet18 A | RUNNING/FAILED karışık | 16/20; `match` s0–s3 FAILED (`OSError: [Errno 22]` log yazarken, epoch 149, 21:23); yeniden deneme betiği bekliyor |
| Resmî-ayar VPN: Fashion-MNIST ResNet18 B | RUNNING | 15/20, 4 `match` koşusu devam ediyor |
| Resmî-ayar VPN: CIFAR-10 ResNet18 A | RUNNING/FAILED karışık | 13/20; base s3, randpix s3 FAILED (aynı OSError, 22:07); `match` s0–s2 devam |
| Resmî-ayar VPN: CIFAR-10 ResNet18 B | NOT_RUN | zincirde sırada (henüz başlamadı) |
| Yeniden deneme betiği | RUNNING | arka plan; zincirler bitince `P=4 bash kod/sipn/run_vpn_resmi.sh fashion` ve `cifar10` iki tur, sonra `python -I kod/sipn/vpn_resmi_stats.py`; yeniden başlatma: aynı komutlar (var olan JSON atlanır) |
| Tablo 1 kontrol değerleri yeniden hesaplama | DONE | `ai_md/00_PROJE_DENETIMI.md` (16/16 örtüştü) |
| Enerji denetimi (eski protokol, gerçek uzay) | DONE | `python -I kod/audit/energy_audit.py` → `result/audit/energy_audit.{json,md}` (yalnız AV-MNIST ve CREMA-D boyutları; AVE/VGG NOT_RUN) |
| Kesin enerji uygulaması + birim testler | DONE | `kod/audit/exact_energy.py`; `python -I kod/audit/test_exact_energy.py` → FAILS=0 (CPU, FP32). AV-MNIST smoke testinde ve başlatılan pilotta kullanıldı |
| Kesin protokolle yeniden eğitim (kontroller) | NOT_RUN | PROTOCOL_LOCK.md §4; GPU VPN koşularıyla dolu |
| SAEEN static/dynamic/shuffle + kesin enerjili kontroller (AV-MNIST) kodu | DONE (kod), smoke testi geçti | `kod/sipn/train_v2.py`; smoke (seed 90, 2-3 epoch, `result/smoke_v2/`): enerji oranı eğitimde 1.00000, probe 4-6 sn, çökme yok. Smoke sonuçları istatistiğe girmez |
| AV-MNIST pilot: 7 yöntem × seed 100-102 (21 koşu) | PILOT — başlatıldı | `SEEDS="100 101 102" P=3 bash kod/sipn/run_v2.sh avmnist` → `result/v2_avmnist/`, log `result/run_v2_avmnist_pilot.log`; yeniden başlatma aynı komut. PILOT: nihai istatistiğe girmez. α ızgarası {0.25,0.75} henüz NOT_RUN (α=0.5 ana) |
| SAEEN CREMA-D / AVE | NOT_RUN | `train_v2.py` şimdilik yalnız AV-MNIST (CREMA-D girişi eklenmedi) |
| ASCN, Cross-Modal SAEEN | NOT_RUN | P2, SAEEN pilotuna bağlı |
| VGBN | NOT_RUN | P4, koşullu |
| Veri/split denetimi (manifest, grup çakışması, AVE olay oranı, VGG %83/%60) | NOT_RUN | 4.1 |
| DC/AC spektral analiz ve nedensel müdahale | NOT_RUN | 4.2 |
| Literatür/kaynak doğrulama (01, 02 dosyaları) | NOT_RUN | önceki oturumlarda literatür dosyaları var (`literatur_inceleme.md`, `scopus_sorgulari.md`), bu görevin ölçütleriyle (DOI–künye eşleşmesi) yeniden doğrulanmadı: UNVERIFIED |
| Ortak/waveform bozulma, AVROBUSTBENCH, önceden eğitilmiş yedek ağ | NOT_RUN | P3/P5 |
| Makale güncellemesi | NOT_RUN | yalnız doğrulanmış sonuçlardan sonra |

## 2 Aralık 2026 — SAEEN uygulaması ve pilotun doğrulanması

- **Kod ve smoke testi — DONE.** AV-MNIST giriş noktası `kod/sipn/train_v2.py`, çalıştırıcı `kod/sipn/run_v2.sh`, enerji uygulaması `kod/audit/exact_energy.py`. `result/smoke_v2/` altında dinamik ve karıştırılmış SAEEN çıktıları var.
- **AV-MNIST pilotu — PILOT, başlatıldığı doğrulandı.** Komut `SEEDS="100 101 102" P=3 bash kod/sipn/run_v2.sh avmnist`. İlk üç koşunun (`ex_rand`, `ex_rsn`, `ex_spec`, seed 100) günlüklerinde eğitim adımları ve görüntü için `E-ratio 1.00000` görüldü. Kontrol anında 21 planlı koşudan tamamlanmış pilot JSON'u yoktu. İşlem listesine erişilemedi. Diğer yöntemlerin başlaması henüz doğrulanmadı.
- **VPN çıktıları.** Fashion-MNIST ResNet18 B 20/20, A 16/20, CIFAR-10 ResNet18 A 16/20 JSON. CIFAR-10 ResNet18 B için sonuç dizini görülmedi. Yeniden deneme betiğinin canlı durumu doğrulanamadı.

## 2 Aralık 2026, 09:10 — pilot sonrası güncelleme
| iş | durum | not |
|---|---|---|
| AV-MNIST pilot (7 yöntem × seed 100–102) | PILOT — DONE (21/21, HATA yok) | `python -I kod/sipn/pilot_v2_stats.py` → `result/pilot_v2_avmnist.md`. Betimleyici; nihai istatistiğe girmez |
| Veri/split/grup denetimi (4.1) | DONE (içerik karması hariç) | `ai_md/04_VERI_DENETIMI.md`, `result/audit/data_audit.md`. CREMA-D konuşmacı bağımsız değil |
| Kaynak künyesi doğrulaması | DONE (künye düzeyinde) | `ai_md/02_KAYNAK_DOGRULAMA.md`; refs.bib'de VPN (TPAMI 2025) ve Li (TNNLS 2024) düzeltildi, yedek `tex/refs.bib.bak_2026-12-02` |
| Literatür/yenilik değerlendirmesi | DONE (sınırlı: 3 arama) | `ai_md/01_LITERATUR_VE_NOVELTY.md`; sistematik tarama yok → "ilk" iddiası yok |
| `train_v2.py` CREMA-D/AVE desteği | DONE, smoke geçti | seed 90 smoke (`result/smoke_v2/{cremad,ave}_saeen_dynamic_s90.*`): probe ~56 sn/3 ölçüm (512 örnek) |
| Doğrulayıcı koşular (seed 200–209): AV-MNIST, AVE, CREMA-D × 7 yöntem | RUNNING (09:07 yeniden başlatıldı) | `SEEDS="200 … 209" P=3 bash kod/sipn/run_v2.sh avmnist` (AVE P=2, CREMA-D P=1); log `result/run_v2_*_confirm.log`; ilk başlatma OOM/tırnak hatası nedeniyle iptal (bkz. PROTOCOL_LOCK). Yeniden başlatma: aynı komut (mevcut JSON atlanır) |
| Doğrulayıcı istatistik betiği | HAZIR | `python -I kod/sipn/confirm_v2_stats.py` → `result/confirm_v2_sonuc.md` |
| VGGSound-30 doğrulayıcı koşuları, ASCN, Cross-Modal SAEEN, VGBN, AVROBUSTBENCH, waveform bozulmaları, α ızgarası | NOT_RUN | PROTOCOL_LOCK §6 (kapsam/zaman) |

## 2 Aralık 2026, ~09:50 — kapsam genişletme sonrası
| iş | durum | not |
|---|---|---|
| `train_v2.py`: checkpoint kaydı, ASCN, Cross-Modal, bant/DC kontrolleri | DONE (kod) + smoke (12 koşu, seed 90, AV-MNIST) geçti | `result/smoke_v2b/`; istatistiğe girmez |
| Katman 1 doğrulayıcı koşular: {AV-MNIST, AVE, CREMA-D} × 7 yöntem × seed 200–209 (210 koşu) | RUNNING | `P=3 bash kod/sipn/run_v2_all.sh` (log `result/run_v2_all_tier1_b.log`); OOM'da yeniden dener; eksikler zincirde ikinci tur |
| Katman 2: 10 yeni yöntem × seed 200–204 × {AV-MNIST, AVE} (100 koşu) | BEKLİYOR (zincir) | `TIER=2 P=4 bash kod/sipn/run_v2_all.sh`; Katman 1 birinci tur bitince `$TEMP/chain_next.sh` başlatır |
| VGBN ailesi (AV-MNIST) 7 yöntem × seed 200–204 | KOD HAZIR, öz-test kısmen doğrulandı; smoke BEKLİYOR | `kod/sipn/train_vgbn.py`, `run_vg_all.sh`; öz-test (`result/smoke_v2b/vgbn_selftest.txt`): meta-gradyan φ/ψ'ye ulaşıyor (norm 1.5e-3, 2.7e-3, 4.5e-4); sonlu fark φ_img için 7e-8 bağıl hata (eps 1e-5), φ_aud ≈ %5, ψ için sonlu fark kararsız (kayıp ~1e-6 sıçraması, nedeni çözülmedi: UNVERIFIED) → "kısmen doğrulandı" |
| DC/AC spektrum ölçümü | DONE | `ai_md/05_DC_SPEKTRAL_NEDENSELLIK.md`, `result/audit/dc_spectrum.md` |
| Checkpoint ile test-zamanı bant analizi | KOD HAZIR | `python -I kod/sipn/ckpt_band_eval.py run|agg …`; koşular bitince çalıştırılacak |
| Resmî-ayar VPN | CIFAR-10 ResNet18 A base s3, randpix s3 epoch ~20/200 (~11:00); diğerleri DONE | bitince `python -I kod/sipn/vpn_resmi_stats.py` |
| VGGSound-30 doğrulayıcı, AVROBUSTBENCH, waveform bozulmaları | NOT_RUN | kodlanmadı; sıra bekliyor |
| Makale ve ek güncellemesi | NOT_RUN | sonuçlar bitince |
| Bilinen sorunlar | — | (i) ilk başlatma OOM ve tırnak hatası (iptal; PROTOCOL_LOCK); (ii) enerji denetimi s=0 yanlış alarmı düzeltildi; (iii) AV-MNIST `ex_rand` s200 bu yüzden HATA oldu → zincirde yeniden denenecek |

- 10:00 — VGBN smoke GEÇTİ (`result/smoke_v2b/vg_*_s90.*`): vgbn/vgbn_rphi 8.2 GB VRAM, 116 meta adımı, E-oranı 1.0. Katman sırası zincirde: Katman 1 → (eksik turu) → Katman 2 → VGBN (AV-MNIST, seed 200–204).

- 10:58 — Resmî-ayar VPN TAMAMLANDI (160/160), istatistik `result/vpn_resmi_sonuc.md`, belge `ai_md/06_VPN_ADIL_YENIDEN_URETIM.md`. Makale (`tex/main_template.tex`) ve ek (`supplement_template.tex`, `tab_vpn_resmi`) güncellendi, ana makale 30 sayfa (ana VPN tablosu ekteye taşındı), 'hardly trained' ifadeleri kaldırıldı, cover letter paragrafı güncellendi. Eski şablon yedekleri `*.bak_2026-12-02`. Katman 1: 14/210.

## 3 Aralık 2026, 00:00 — Katman 1 TAMAMLANDI
- Katman 1: 210/210 koşu DONE (AV-MNIST 70, AVE 70, CREMA-D 70; seed 200–209). İstatistik: `python -I kod/sipn/confirm_v2_stats.py` → `result/confirm_v2_sonuc.md`, `result/confirm_v2_ozet.json`. Karar kuralı geçilmedi (PROTOCOL_LOCK son kayıt).
- Makale/ek güncellendi: ana metin 30 sayfa, özet 249 kelime, ek 18 sayfa; plan `ai_md/09_MAKALE_DEGISIKLIK_PLANI.md`.
- Katman 2 (100 koşu, P=4, 22:54'te başladı) RUNNING; ardından VGBN (35 koşu) zincirde (`$TEMP/chain_next.sh`).

## 3 Aralık 2026, 01:55 — gönderim sürümü (kullanıcı talimatı: yeni deney/GPU işi yok)
- `tex/main.pdf` **30 sayfa**, özet **248 kelime**; `tex/supplement.pdf` 19 sayfa. Sayı denetimi 0 uyuşmazlık; tanımsız referans yok.
- Eklenen tamamlanmış analizler: bozulma-ailesi kontrastı (Katman 1 JSON'larından, keşif; `result/contrast_sonuc.md`), DC/spektrum ölçümü (`result/audit/dc_spectrum.md`), enerji denetimi (sentetik girdi ifadesi düzeltildi), resmî-ayar VPN bağımsız denetimi (`result/audit/verify_vpn.md`, 160/160), Katman 1 bağımsız denetimi (`verify_confirm.md`, 210/210).
- Tamamlanmayan/rapor edilmeyen: Katman 2 (AV-MNIST 13/50, AVE 12/50), VGBN 0/35, VGGSound-30 doğrulayıcı (bellek yetersizliğiyle koşular düştü; 0/21), α ızgarası 0/6, ortak/waveform değerlendirme (kısmi), Katman 4 (NOT_RUN, talimat), AVROBUSTBENCH (veri indirilmedi). Makalede "tamamlanmadı/çalıştırılmadı" olarak yazıldı; kısmi sonuçlardan hüküm çıkarılmadı. DC ile düşük AC arasında eşli kontrast iddiası kurulmadı (Katman 2 tamamlanmadı).
