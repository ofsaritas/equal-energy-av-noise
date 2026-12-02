# Sadık π-noise (VPN) deneyi: ön kayıt (1 Aralık 2026, hiçbir VPN sonucu görülmeden yazıldı)

Kaynak: Zhang, Huang, Guo, Li, arXiv 2306.07651 (HTML/PDF tam metin: Denklem 11-16, Algoritma 1-2, Bölüm 4.1).

## Makaleden alınan
- Üreteç: Σ = f_θ(x̂), x̂ = x + γ·y, γ = 0.01/|Y|, y = 0..|Y|-1. f_θ = DNN3 (d-1024-1024-d).
- ε = ϵ ⊙ Σ, ϵ ~ N(0, I) (sıfır ortalama, diyagonal), x + ε sınıflandırıcıya; m = 1; KL önseli yok.
- Kayıp: L = L_base + γ_L · L_VPN; L_base temiz girdide CE, L_VPN = CE(h(x + ε), y).
- Çıkarım (Algoritma 2): her Y için ε_Y üretilir, argmax_Y q(y = Y | x, ε_Y). Makale ayrıca "gürültüsüz" çıkarımın benzer sonuç verdiğini bildiriyor.
- lr = 0.001.

## Bizim seçimlerimiz (makaleden sapma ya da makalede belirtilmeyen)
- γ_L = 1 (makalede değer görülmedi).
- İki modalite: her birine ayrı üreteç, aynı y.
- Yalnızca DNN3 üreteci (ResNet18 üreteci denenmiyor).
- Kodlayıcı, epoch, optimizer, batch: bizim attention-fusion protokolümüz (AV-MNIST Adam; CREMA-D/AVE SGD).
- CREMA-D/AVE girdileri [0,1] değil, normalize edilmiş görüntü ve log-spektrogram.
- Model seçimi: temiz doğrulama, gürültüsüz çıkarım.

## Yöntemler (hepsi aynı iki terimli kayıp)
- vpn: yukarıdaki sadık sürüm (enerji serbest).
- vpnmatch: rastgele izotropik Gauss; standart sapma = aynı tohumdaki vpn koşusunun o epoch'taki ortalama rms(ε) değeri (modalite başına).
- vpneq: öğrenilen şekil, enerji eşit: rms(ε) = s·rms(x), s ~ U(0,1).
- rand2: s ~ U(0,1), ε = s·rms(x)·N(0, I).
- Karşılaştırma tabanı: mevcut attn_none ve attn_in_rand koşuları.

## Veri ve tohum
AV-MNIST, CREMA-D, AVE; 5 tohum (0-4). VGGSound-30 yalnızca süre kalırsa, ayrıca belirtilecek.

## Doğrulayıcı karşılaştırmalar (birincil: test gürültüsü KAPALI)
{vpn - attn_none, vpn - vpnmatch, vpneq - rand2, rand2 - attn_none} x {temiz doğruluk, bozulma ortalaması (12 koşul)} = veri seti başına 8 testlik Holm ailesi, tohum eşli t testi.

## Betimleyici (testsiz)
- Test gürültüsü açık: vpn ve vpneq için Algoritma 2; rand2 ve vpnmatch için tek rastgele çekim (2x2 tablosu).
- Öğrenilen enerji rms(ε)/rms(x) epoch boyunca.
- Etiket sızıntısı tanısı: sınıflandırıcıya yalnızca ε verilir (x = 0); koşul doğru etiket / rastgele yanlış etiket y'; doğruluk ve y' ile uyum oranı.

## Karar
vpn, vpnmatch'i anlamlı geçerse makalenin "öğrenmek gerekmiyor" iddiası geri çekilir ya da daraltılır. Sonuç ne olursa olsun raporlanır.

## Değişiklik 1 (1 Aralık 2026, gerçek koşular başlamadan)
Görülen: yalnızca 2 epoch'luk AV-MNIST deneme koşuları (ilk sürüm; varsayılan başlatma yüzünden gürültü sinyalin 15-100 katıydı).
Sonra yazarların resmî kodu bulundu (github.com/hyzhang98/VPN, train.py ve pi_noise_generator.py) ve kod ona hizalandı:
- Kayıp artık yalnızca gürültülü girdide CE (yukarıdaki L_base + γ_L L_VPN yerine; resmî kodda temiz terim yok). γ_L kalktı.
- DNN3 üreteci başlatması N(0, 0.002), sapma 0; std = |çıktı|.
- Etiket eklemesi 0.01 * y / (|Y| - 1).
- Dolayısıyla rand2, mevcut attn_in_rand ile aynı eğitimdir (tekrarlanabilirlik kontrolü; ayrıca "on" testi için gerekli). "Aynı iki terimli kayıp" ifadesi geçersiz.
- Resmî kod test doğruluğunu gürültü AÇIK (sınıf başına) raporluyor. Bu yüzden doğrulayıcı aileye test-açık temiz doğrulukta 3 karşılaştırma eklendi:
  {vpn - attn_none, vpn - vpnmatch, vpneq - rand2}. Holm ailesi veri seti başına 8 + 3 = 11 test.
- Optimizer/lr/epoch: resmî varsayılanlar (SGD lr 0.1, kosinüs, wd 5e-4) değil, bizim protokolümüz (makale metni lr 0.001 diyor). Sapma olarak raporlanacak.

## Değişiklik 2 (1 Aralık 2026, gerçek koşular başlamadan)
Görülen: 3 epoch'luk AVE denemesinde (SGD, lr 1e-3 ile) üreteç gürültüsü sinyalin yaklaşık %0.2'sinde kaldı; üreteç fiilen eğitilmiyordu.
Karar gürültü genliğine bakılarak alındı, doğruluk karşılaştırmasına göre değil.
- Üreteç optimizer'ı her veri setinde Adam, lr 1e-3 (makale metnindeki lr; AV-MNIST protokolüyle aynı). Sınıflandırıcı kendi protokolünde kalır. StepLR yalnızca sınıflandırıcıya uygulanır.

## Değişiklik 3 (1 Aralık 2026, gerçek koşular başlamadan; Değişiklik 2'nin yerine geçer)
Görülen: 3 epoch'luk AVE denemesinde Adam lr 1e-3 üreteçle gürültü sinyalin 400-1000 katına çıktı (doğruluk şans düzeyinde); SGD lr 1e-3 ile yaklaşık %0.2'de kalmıştı.
- Üreteç optimizer'ı Adam; öğrenme hızı veri seti ve yöntem (vpn, vpneq) başına {1e-6, 1e-5, 1e-4, 1e-3} ızgarasından seçilir.
- Seçim ölçütü yalnızca tohum 0'ın en iyi temiz DOĞRULAMA doğruluğu (gürültüsüz çıkarım). Test sayıları seçimde kullanılmaz.
- Rastgele kontroller ayarlanmaz (sigma_max = 1). Asimetri öğrenilen yöntemin lehinedir.
- vpnmatch, seçilen lr ile koşan aynı tohumun vpn koşusundan enerji alır.
- Makalede ızgaradaki tüm değerlerin doğrulama sonucu ve gürültü genliği verilir (hassasiyet).
