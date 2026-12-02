# Literatür ve yenilik (novelty) değerlendirmesi — 2 Aralık 2026

Kapsam sınırı: Bu oturumda yalnızca 3 genel web araması yapıldı (sorgular aşağıda) ve künye doğrulaması `02_KAYNAK_DOGRULAMA.md`'de. Önceki oturumlardan `literatur_inceleme.md`, `scopus_sorgulari.md`, `editor_makaleleri.md` (Scopus/özel sayı editörleri) vardı; bu oturumda yeniden çalıştırılmadı. **Sistematik tarama yapılmadı; bu nedenle makalede "ilk", "yeni", "en iyi" iddiası yazılmaz.** Yazılabilecek ifade: "taradığımız kaynaklarda (Scopus sorguları ve genel arama) enerjisi eşitlenmiş rastgele kontrolle öğrenilen faydalı gürültüyü karşılaştıran bir çalışma bulamadık" — ve bu bir tarama sonucudur, yokluk kanıtı değildir.

## Bu oturumdaki aramalar (WebSearch, standart mod)
1. "frequency band noise allocation equal energy training noise multimodal audio-visual robustness sensitivity-guided" → doğrudan eşleşme yok; komşu işler: frekans bantlarına göre ayrıştırılmış görsel-işitsel segmentasyon (arXiv 2509.18912), bant bazlı konuşma kalitesi gürültü dayanıklılığı (arXiv 2511.02252), enerji-ağırlıklı bant seçimi (arXiv 2405.02821; navigasyon).
2. "learned vs random input noise equal energy control augmentation spectral noise injection training robustness Fourier" → öğrenilen ile rastgele spektral gürültüyü eşit toplam enerjiyle karşılaştıran çalışma görülmedi; komşu: Parametric Noise Injection / Random Self-Ensemble (gürültü ölçeğinin öğrenilmesi vs elle ayarlanması), Fourier perspektifi (Yin ve ark., künyesi doğrulandı).
3. "positive-incentive noise random noise baseline energy-matched control learned noise generator ablation" → ilgisiz (nörobilim) sonuçlar; π-noise literatürü bu aramayla bulunamadı (sorgu terimleri yetersiz); yapıdaki kaynaklar Crossref ile doğrulandı.

## Sonuç
- Makalenin ana katkısı (kontrollü olumsuz sonuç: eşit-enerji rastgele gürültü, öğrenilen gürültüyü geçiyor/yakalıyor; spektral/DC mekanizması) için "ilk" iddiası **kanıtlanmadı**.
- SAEEN (duyarlılık bilgili eşit enerji gürültü) yöntemi: benzer fikirler olabilir (bant duyarlılığı + gürültü ayrımı); bu aramalarla doğrudan önceki iş görülmedi ama sistematik tarama yok → "yeni yöntem" iddiası yalnız "tasarım olarak bizim önerimiz, benzer önceki iş bulamadık" biçiminde yazılabilir; üstünlük iddiası yalnız doğrulayıcı sonuçlardan (`result/confirm_v2_sonuc.md`) gelir.
- Özel sayı çağrısı (Signal Processing, "Beneficial Noise Processing in Multimodal Signal Processing") ile uyum: önceki oturumda değerlendirildi; bu oturumda yeniden doğrulanmadı.
