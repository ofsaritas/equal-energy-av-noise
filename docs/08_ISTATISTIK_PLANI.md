# İstatistik planı ve uygulaması (2 Aralık 2026; sonuç görülmeden kilitlendi, bkz. PROTOCOL_LOCK.md)

Uygulama: `kod/sipn/confirm_v2_stats.py` (doğrulayıcı koşular, seed 200–209 / Katman 2: 200–204), `kod/sipn/vpn_resmi_stats.py` (resmî-ayar VPN), `kod/sipn/pilot_v2_stats.py` (pilot: betimleyici). Eski deneyler: `kod/sipn/paired.py`.

- **Birim:** seed (aynı seed = aynı model başlangıcı, aynı veri sırası; gürültü için ayrı RNG akışı seed+10000). Tüm karşılaştırmalar eşli.
- **Birincil sonlanım:** 12 bozulma koşulunun ortalaması (4 Gauss + 2 modalite çıkarma + 6 görülmeyen: blur×2, pembe×4 — `paired.py` tanımı), test gürültüsü kapalı. Eşzamanlı: temiz doğruluk (kayıp ≤ 1.0 puan koşulu).
- **Çıkarım:** fark (yüzde puan), %95 güven aralığı (t, n−1), ham eşli t-testi p, Holm düzeltmeli p (veri seti başına aile), paired dz (fark ortalaması / fark sd). 5 seed'de iki yönlü permütasyon alt sınırı p = 0.0625 (Katman 2 için "düşük güç").
- **Aileler (veri seti başına):** birincil 6 test (SAEEN-static/dynamic × ex_rand/ex_rsn/ex_spec); ikinci 8 test (ASCN, Cross-Modal); mekanizma 5 test (bant/DC kontrolleri − ex_rand). Veri setleri arasında düzeltme yok (veri seti başına ayrı aile; kazanç bir veri setinden diğerine genellenmez).
- **Eşdeğerlik:** TOST ±1.0 puan (iki tek yönlü eşli t); duyarlılık ±0.5 ve ±2.0. Anlamsız fark "eşdeğer" diye yazılmaz; yalnız TOST geçerse.
- **Pilot:** betimleyici; seed 100–102; nihai istatistiğe girmez.
- **Çoklu veri seti karar kuralı:** PROTOCOL_LOCK §5 (≥ 2 veri setinde ex_rand ve ex_rsn'i Holm sonrası geçmek + temiz kayıp ≤ 1 puan).
- **Tekrarlanabilirlik:** her koşu JSON'unda `code_sha256_16`, torch sürümü, GPU, tüm argümanlar, epoch bazında π/β/S günlüğü; checkpoint `result/v2_*/ckpt/`.
- **Sınırlar:** test kümeleri makalede zaten görülmüştü (bağımsız değil); n = 10 (veya 5) seed; GPU'da tam deterministiklik zorlanmadı (cuDNN deterministik mod kapalı) — aynı seed'in tekrar koşusu bit düzeyinde aynı olmayabilir, doğrulanmadı.
