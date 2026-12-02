# Kaynak doğrulama (2 Aralık 2026)

Araç: `kod/audit/verify_refs.py` → `result/audit/refs_check.{md,json}` (Crossref herkese açık API; DOI'si olmayanlar için bibliyografik arama). Ek elle doğrulama: Crossref DOI kaydı (VPN, Li) ve DataCite üzerinden arXiv kayıtları. **Yalnızca künye (başlık, yazar, yıl, DOI, cilt/sayfa) doğrulandı; makaledeki iddiaların kaynak metinle uyumu bu denetimde tek tek okunarak doğrulanmadı.** İddia-kaynak uyumu önceki oturumlarda yalnızca öne çıkan kaynaklar için (VPN kodu, NILM-LIAN, editör makaleleri) okunarak yapıldı; diğerleri UNVERIFIED.

## Özet (33 girdi)
- **21 MATCH** (Crossref'te başlık benzerliği ≥ 0.9, yıl ve ilk yazar çelişmiyor).
- 12 PARTIAL araç çıktısı; elle incelenince:

| anahtar | neden PARTIAL | elle sonuç |
|---|---|---|
| zhang2023vpn | bib: arXiv 2023 (misc); Crossref: **TPAMI 47(9):8313–8320, Eylül 2025**, DOI 10.1109/TPAMI.2025.3575295, aynı başlık, aynı dört yazar | **düzeltildi**: refs.bib girdisi yayımlanmış TPAMI sürümüne güncellendi (arXiv:2306.07651 not olarak kaldı). Yedek: `tex/refs.bib.bak_2026-12-02`. DataCite: arXiv 2306.07651 başlık/yazar eşleşti |
| li2022pi | bib yıl 2022; Crossref yayın tarihi Haziran 2024 (TNNLS 35(6):8708–8714; DOI 2022'de erken erişim) | **düzeltildi**: cilt/sayı/sayfa eklendi, yıl 2024 |
| vielzeuf2018centralnet | bib 2018, Crossref 2019 (LNCS cilt yayın yılı; sunum ECCV 2018 çalıştayı) | değiştirilmedi; yıl farkı yayın-cilt tarihinden. UNVERIFIED hangisinin tercih edileceği (dergi stili) |
| hendrycks2019benchmarking, yin2019fourier, liang2021multibench, madry2018pgd, ganin2015grl, bouthillier2021variance, vaswani2017attention | DOI yok; Crossref araması başka kayıt döndürdü (araç hatası) | DataCite/arXiv kaydıyla **başlık ve ilk yazarlar eşleşti** (1903.12261, 1906.08988, 2107.07502, 1706.06083, 1409.7495, 2103.03098, 1706.03762). Konferans/yayın yeri (ICLR 2019, NeurIPS 2019, NeurIPS D&B 2021, ICLR 2018, ICML 2015 PMLR 37, MLSys 2021, NeurIPS 2017) ve sayfa bilgisi bu araçla doğrulanmadı: **UNVERIFIED (künye arXiv düzeyinde doğrulandı)** |
| srivastava2014dropout | JMLR'nin DOI'si yok; Crossref araması alakasız kayıt döndürdü | **UNVERIFIED** (JMLR 15(56):1929–1958 kitaplık bilgisi bu araçla doğrulanmadı) |
| holm1979 | Scand. J. Statist. 6(2):65–70; Crossref'te kaydı bulunamadı (arama Holm 1987 Biometrics kaydını döndürdü) | **UNVERIFIED** |

- 2027 tarihli xu2027cogload: Crossref yayın yılı 2027 (Information Fusion cilt yılı), DOI 10.1016/j.inffus.2026.104662 → MATCH. (Yıl 2027 görünüyor ama bugün 2 Aralık 2026; Crossref kaydı böyle.)
- arXiv API'si (export.arxiv.org) bu makineden 403 döndürdü; arXiv doğrulaması DataCite DOI kayıtlarıyla (10.48550/arXiv.*) yapıldı.

## Yapılmadı (NOT_RUN)
- Özel sayı çağrısındaki ve rakip yöntemlerin (PiNI, MuNG, BRMF, TEMPO, CogLoad, GANI, RAFT, FedVPN, NILM-LIAN) **içeriklerinin** tek tek okunarak makaledeki ifadelerle karşılaştırılması: önceki oturumlarda kısmen yapıldı (bkz. `literatur_inceleme.md`, `editor_makaleleri.md`); bu oturumda yeniden doğrulanmadı.
- Sayfa numaraları ve konferans yeri alanlarının resmî sayfalardan doğrulanması.
