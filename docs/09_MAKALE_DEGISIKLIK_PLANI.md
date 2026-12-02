# Makale değişiklik planı ve kaydı (2 Aralık 2026)

Makale şablonlardan üretilir (`tex/main_template.tex`, `tex/supplement_template.tex`, `kod/sipn/build_paper.py`; sayılar `«…»` ifadeleriyle `result/` dosyalarından). Yedekler: `tex/*_template.tex.bak_2026-12-02` (bu oturumun başındaki hâl), `tex/refs.bib.bak_2026-12-02`.

## Yapıldı (doğrulanmış sonuçlardan)
| değişiklik | kaynak sonuç | yer |
|---|---|---|
| Resmî-ayar VPN deneyi (8 düzenek, 160 koşu): özet cümlesi, yöntem, sonuç, tartışma, sınırlılık, sonuç bölümü, ek bölümü ve tablosu; "üreteç neredeyse hiç eğitilmedi" ifadeleri kaldırıldı | `result/vpn_resmi_ozet.json`, `ai_md/06_*.md` | ana metin 3.3, 5.3; ek "Variational π-noise in the authors' own training setting" |
| VPN künyesi TPAMI 2025, Li TNNLS 2024 | Crossref | `tex/refs.bib` |
| Kesin enerjili yeniden test (SAEEN ve 6 kontrol; 3 veri seti × 10 seed): enerji denetimi bulgusu, kesin protokol, SAEEN tanımı, ön kayıtlı kural, sonuç (kural geçilmedi), tablo, özet ve katkı listesi, tartışma, sınırlılık, sonuç | `result/confirm_v2_ozet.json`, `ai_md/03_*.md`, `PROTOCOL_LOCK.md` | ana metin 3.5, 5.2, Tablo 1; ek "Exact-energy re-test" |
| CREMA-D bölmesinin konuşmacı bağımsız olmadığı | `ai_md/04_VERI_DENETIMI.md` | ana metin Veri bölümü |
| Cover letter sınırlılık paragrafı | — | `kod/make_submission_files.py` |
| Sayfa sınırı için: eski ana tablo (22 yöntem), çiftli karşılaştırma tablosu, iki şekil ve eski VPN tablosu ekteye taşındı; "modality removal" ve "other injection sites" bölümleri kısaltıldı | — | ek bölümleri "Tables and figures moved…" |

## Bekleyen (sonuç gelince) — makaleye girmeden önce
- Katman 2: ASCN, Cross-Modal SAEEN, bant/DC mekanizma kontrolleri (seed 200–204, AV-MNIST ve AVE) → `result/confirm_v2_sonuc.md` ikinci aile ve mekanizma ailesi; makalede yalnız ek bölümü + ana metinde 2–3 cümle (sayfa sınırı).
- VGBN ailesi (AV-MNIST, 5 seed) → ek bölümü.
- DC/AC ölçümü (`ai_md/05_*.md`): ana metindeki "düşük bant %94.6–99.5" ifadesi gerçek-uzay enerji payı olarak ayrıca verilecekse güncellenmeli (karar bekliyor).
- Checkpoint'li test-zamanı bant analizi (`kod/sipn/ckpt_band_eval.py`) çalıştırılacak.

## Yapılmayacak / yapılamayan (NOT_RUN)
VGGSound-30 doğrulayıcı koşuları, AVROBUSTBENCH, waveform bozulmaları, α ızgarası: kodlanmadı/çalıştırılmadı; makalede "not run" olarak anılır (sınırlılık).

## İddia sınırları (uygulandı)
"İlk/yeni/en iyi" yok; SAEEN "katkı değil" (ön kayıtlı kural geçilmedi); eşdeğerlik yalnız düzeltmesiz TOST ile ve iki veri setinde; test kümeleri görüldü → bağımsız doğrulama değil; AI kullanım beyanı gerçek kullanımı yansıtıyor.
