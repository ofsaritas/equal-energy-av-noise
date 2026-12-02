# VPN, yazarların kendi düzeneğinde: ön kayıt (1 Aralık 2026, bu deneyin HİÇBİR koşusu yapılmadan yazıldı)

## Neden
İlk uyarlamada (vpn_deneyi_onkayit.md) seçilen üreteçlerin gürültüsü sinyalin %0.05-4'üydü. Uyarlama yazarların eğitim ayarlarını
(resmî kod: tek SGD, lr 0.1, momentum 0.9, wd 5e-4, kosinüs, batch 256, 200 epoch; girdi [0,1]) kullanmıyordu ve üreteç lr'si ayrıca seçilmişti.
Soru: yazarların düzeneğinde üreteç eğitiliyor mu; eğitiliyorsa aynı enerjili rastgele gürültüyü geçiyor mu?
(Makaledeki "Random" kontrolü piksellerin %10'una standart Gauss'tur; enerji eşlemesi yoktur.)

## Kaynak
github.com/hyzhang98/VPN (train.py, pi_noise_generator.py, data_loader.py, network/base_models.py, network/ResNet.py) ve arXiv 2306.07651v2;
1 Aralık 2026'da tarayıcıda okundu. Kod kopyalanıp çalıştırılmaz; kod/sipn/train_vpn_img.py ile yeniden yazılır.

## Düzenek (hiçbir ayar bizim tarafımızdan seçilmez/aranmaz)
- Veri: Fashion-MNIST, CIFAR-10; [0,1]; artırma yok (resmî data_loader). Fashion 50k eğitim/10k doğrulama (son 10k), CIFAR 45k/5k; test 10k.
  (Resmî kod tüm eğitim kümesiyle eğitir; doğrulama ayırmak sapmadır. Doğrulama hiçbir seçimde kullanılmaz.)
- Birincil temel ağ: DNN3 (d-1024-1024-10). İkincil: ResNet18 (resmî CIFAR tarzı tanım).
- Üreteç: DNN3 (d-1024-1024-d), başlatma N(0, 0.002), std = |çıktı|, girdi x + 0.01*y/9.
- Eğitim A (birincil, resmî kod varsayılanı): sınıflandırıcı ve üreteç tek SGD, lr 0.1, momentum 0.9, wd 5e-4, kosinüs, batch 256, 200 epoch.
- Eğitim B (ikincil, makale metni): lr 0.001, 40 epoch (sığ) / 100 (ResNet); optimizer belirtilmediği için kod varsayılanı (SGD+kosinüs).
- Kayıp: yalnız gürültülü girdide çapraz entropi, m = 1.
- Raporlanan doğruluk: SON epoch'un test doğruluğu (seçim yok). Tohum: 0-4.

## Yöntemler
- base: gürültü yok.
- randpix: makalenin "Random" kontrolü (piksellerin %10'una N(0,1), yalnız eğitimde; "gürültü açık" testte de).
- vpn: öğrenilen üreteç.
- match: izotropik Gauss; std = aynı tohumdaki vpn koşusunun o epoch'taki ortalama örnek-başı rms(eps) değeri.

## Sonuç ölçüleri
- Birincil: temiz test doğruluğu, test gürültüsü KAPALI. İkincil: gürültü AÇIK (vpn: Algoritma 2, her sınıf denenir; diğerleri tek çekim).
- rms(eps)/rms(x) epoch boyunca. Tanım: son epoch'ta < %1 ise üreteç "fiilen etkisiz".
- Etiket sızıntısı tanısı (yalnız eps ile sınıflandırma).

## Doğrulayıcı karşılaştırmalar
Veri seti başına, DNN3 + eğitim A: {vpn - base, vpn - match, match - base, randpix - base} x {gürültü kapalı, açık} = 8 testlik Holm ailesi, tohum eşli t testi.
ResNet18 ve eğitim B sonuçları aynı karşılaştırmalarla, ayrı ailelerde, ikincil olarak verilir.

## Karar
- vpn, match'i Holm sonrası geçerse: makale "yazarların düzeneğinde öğrenmenin kazancı var" diye yazılır ve ana iddia daraltılır.
- Üreteç etkin (>= %1) olduğu hâlde vpn match'i geçmezse: ana iddia güçlenir; "eşdeğer" denmez, güven aralığı verilir.
- Üreteç resmî ayarlarla da etkisizse: bu olduğu gibi yazılır; "π-noise işe yaramaz" denmez.
- Sonuç ne olursa olsun raporlanır. Makalede bildirilen tablo değerleriyle bizim base/vpn değerlerimiz yan yana verilir.
