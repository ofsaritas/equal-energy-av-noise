# Eşit enerji protokolü (2 Aralık 2026)

## Eski protokol (makalede kullanılan; kod/sipn/models.py BudgetSpectralNoise, models_rsn.py RandomSpectrumNoise)
Gürültü rfft2 (ortonormal) katsayılarına bağımsız karmaşık Gauss olarak eklenir, `irfft2` ile geri dönülür. Hermitian simetrisi gözetilmez:
- eşlenik çifti olan sütunlarda enerji iki kez sayılır, DC ve (çift boyutta) Nyquist sütunlarında `irfft2` sanal kısmı atar;
- bant başına katsayı sayısı `n_k` yalnız rfft ızgarasından sayılıyor (Hermitian ağırlıksız), bu yüzden `sum_k n_k r_k^2 = N` gerçek uzayda tam eşit enerji vermez;
- gürültü eklendikten sonra örnek-başı rms normalizasyonu yok.
Makale metni bunu "approximately" diye söylüyor (DC/Nyquist), ama büyüklük raporlamıyordu.

## Ölçüm (kod/audit/energy_audit.py → result/audit/energy_audit.{json,md}); s = 1 sabit, B = 4096, CPU
Oran rms(δ)²/rms(x)² (1 = tam eşit):
| girdi | beyaz (mix=1) | düşük bant (mix=0) | sinyal gücü kuralı | rastgele spektrum (Dirichlet) |
|---|---|---|---|---|
| AV-MNIST görüntü 1×28×28 | 0.965 | 0.883 | 0.896 | 0.938 |
| AV-MNIST ses 1×112×112 | 0.991 | 0.975 | 0.978 | 0.983 |
| CREMA-D kare 3×224×224 | 0.996 | 0.986 | 0.988 | 0.992 |
| CREMA-D ses 1×257×188 | 0.995 | 0.982 | 0.984 | 0.990 |
| 1×33×31 (tek boyutlar) | 0.983 | 0.875 | 0.890 | 0.971 |
Örnek-başı %5–%95: AV-MNIST görüntü beyaz 0.89–1.05, düşük bant 0.65–1.14. AVE ve VGGSound-30 girdi boyutları bu denetimde ayrıca ölçülmedi (NOT_RUN).
(Ölçülen hata gürültü-örneğine bağlı: bant başına az katsayı → ki-kare dalgalanması; sistematik kısım Hermitian/DC etkisidir. İkisi ayrıştırılmadı.)

## Yeni kesin protokol (kod/audit/exact_energy.py)
δ = hedef_rms · Σ_k √π_k · u_k; u_k = gerçek beyaz gürültünün k. radyal banda süzülmüş, örnek-başı gerçek-uzay rms'i 1 olan hâli. Bantlar DFT desteği ayrık → Parseval gereği tam dik → Σπ_k = 1 ise rms(δ) = hedef_rms. hedef_rms = s · rms(x) · √β_m. Beyaz referans π_white = Hermitian ağırlıklı katsayı sayısı / hw (gerçek uzayda beyaz gürültünün beklenen bant payı). Davranışlar: s=0 → δ=0; π_k=0 → o bant sıfır enerji; rms(x)=0 → δ=0; boş bant → π yeniden normalize.
Birim testler (kod/audit/test_exact_energy.py; sonuç result/audit/test_exact_energy.txt; CPU, FP32): **FAILS = 0**. Altı şekilde (28×28, 112×112, 3×64×64, 33×31, 257×188, 2×8×9) max bağıl rms hatası ≤ 1.52e-7, bant payı sapması ≤ 1.12e-7, β bütçesi, s=0, rms(x)=0, π_k=0, gradyan (π, s) ve white_pi doğrulaması (≤ 0.0012) geçti. Mixed precision, clipping/standardizasyon sonrası etkin enerji, gradyanın bir eğitim döngüsünde yayılımı: NOT_RUN.
Bu yeni protokol henüz **hiçbir eğitimde kullanılmadı**; eski sonuçlar kesin protokol sonucu diye sunulamaz.
Modalite bütçesi: e_m = RMS(δ_m)²/RMS(x_m)², Σ_m β_m = 2, RMS(δ_m) = s √β_m RMS(x_m) — normalize edilmiş bütçedir; ham mutlak enerji karşılaştırması değildir (bu protokolde yapılmadı).
