# Gönderim kontrol listesi (3 Aralık 2026, 00:15) — Signal Processing, VSI "Benef. Noise Processing", son tarih 15 Aralık 2026

Etiketler: DONE (bu oturumda doğrulandı), OPEN (yapılacak), USER (yalnız kullanıcı yapabilir), NOT_RUN.

## A. Makale dosyaları
| madde | durum | kanıt |
|---|---|---|
| Gönderilecek sürüm | DONE | **`tex/main.pdf` + `tex/supplement.pdf`** (kaynak: `tex/main.tex`, `supplement.tex`, `refs.bib`, `tab_*.tex`, `fig_*.pdf`). `tex/energy_dc_revision/` **kullanılmaz** (34 sayfa, resmî-ayar VPN bölümü yok; eski şablondan) |
| Sayfa sınırı ≤ 30 (çift aralık, tek sütun) | DONE | main.pdf 30 sayfa |
| Özet ≤ 250 kelime | DONE | 249 (`kod/audit/abstract_words.py`) |
| Highlights 3–5 madde, ≤ 85 karakter | DONE | `submission/highlights.docx` (betik doğrular) |
| Cover letter | DONE (tarih alanı boş) | `submission/cover_letter.docx`: "[Date of submission]" → **USER** doldurur |
| Sayı denetimi | DONE | `result/sayi_denetimi.md`: 186 değer, 0 uyuşmayan; koşu ayarları 6313 alan, 0 uyuşmayan |
| LaTeX tanımsız referans / `«»` artığı | DONE | 0 / 0 |
| Beyanlar (çıkar çatışması, finansman, CRediT, üretken YZ, veri/kod) | DONE (içerik); USER (onay) | `tex/main_template.tex` "Declarations"; yazar bilgisi ve finansman beyanı yazarın kendi beyanıdır: doğrulayın |
| Kaynakça | DONE (künye düzeyi) | `ai_md/02_KAYNAK_DOGRULAMA.md`: 33 girdi; JMLR dropout ve Holm 1979 Crossref'te yok (UNVERIFIED), iddia-kaynak uyumu tek tek okunmadı |
| Üretken YZ beyanı gerçek kullanımı yansıtıyor | DONE | Claude: kod, deney, analiz, tablo/şekil, kaynak arama, metin taslağı |
| Makalenin tam okunması | **USER** | okunmadı; özellikle yeni 3.5/5.3 bölümleri, ek bölümleri |

## B. Deneyler ve raporlar
| madde | durum |
|---|---|
| Katman 1: 210/210 koşu, bağımsız denetim | DONE (`result/audit/verify_confirm.md`: 0 sorun) |
| Resmî-ayar VPN: 160/160 | DONE |
| Veri/split/grup denetimi, DC ölçümü, enerji denetimi, kaynak denetimi, literatür/yenilik (sınırlı), istatistik planı, makale değişiklik planı | DONE (`ai_md/00–09`) |
| Katman 2 (ASCN, Cross-Modal, bant/DC kontrolleri; 100 koşu) | RUNNING (gönderim için zorunlu değil; sonuç gelirse ekte ve ana metinde 2–3 cümle) |
| VGBN (35 koşu) | PENDING (zincirde) |
| Checkpoint'li test-zamanı bant analizi | RUNNING |
| VGGSound-30 doğrulayıcı koşular, AVROBUSTBENCH, waveform/ortak bozulma, α ızgarası, önceden eğitilmiş ses omurgası | NOT_RUN (makalede sınırlılık/"not run") |
| `FINAL_REPORT.md` | DONE (ara rapor; Katman 2/VGBN bitince güncellenecek) |

## C. Depo (GitHub)
| madde | durum |
|---|---|
| `github/` klasörü yeniden eşitlendi, README güncel | DONE (bkz. FINAL_REPORT) |
| Boş depo oluşturma ve yükleme (`https://github.com/ofsaritas/equal-energy-av-noise`) | **USER** (ben dış sunucuya yükleme yapmıyorum); makale metni bu adresi veriyor → gönderimden önce canlı olmalı |
| Lisans dosyası | **USER** karar (şimdilik yok); veri setleri kendi lisanslarıyla |
| Checkpoint'ler (~12 GB) | yüklenmez; istenirse ayrıca |

## D. Editorial Manager (USER)
Makale türü "VSI: Benef. Noise Processing"; dosyalar: makale (PDF + kaynak), ek (supplement.pdf), highlights.docx, cover_letter.docx; yazar/ORCID/e-posta; önerilen/dışlanan hakem alanları; gönder düğmesi. Hiçbir şey benim tarafımdan gönderilmedi.

## E. Kalan riskler (dürüst)
- Ana katkı "kontrollü olumsuz sonuç"; SAEEN ön kayıtlı kuralı geçmedi. Kabul olasılığı yüksek değil (önceki değerlendirme: %50'nin altı).
- Test kümeleri makalede zaten görülmüştü (bağımsız doğrulama yok); CREMA-D konuşmacı bağımsız değil; VGGSound-30 azaltılmış protokol (3 seed).
- Makalenin ana deneyleri (22 yöntem) yaklaşık enerji protokolüyle; yalnız 7 yöntem kesin protokolle yeniden koşuldu.
