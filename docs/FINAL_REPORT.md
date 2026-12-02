# FINAL_REPORT (ara rapor, 3 Aralık 2026, 00:20)

Etiketler: DONE, RUNNING, PENDING, NOT_RUN, UNVERIFIED. Katman 2 ve VGBN bitince bu rapor güncellenecek.

## 1. Ne yapıldı
- **Denetim** (DONE): ortam, yöntem–kod–sonuç eşlemesi, Tablo 1 kontrol değerleri 16/16 yeniden üretildi (`00_PROJE_DENETIMI.md`). Veri/split/grup denetimi (`04`): CREMA-D konuşmacı bağımsız değil; AVE ve VGGSound-30 testleri kaynak videoya göre ayrık. Kaynak künyeleri (`02`): 33 girdi, VPN ve Li künyeleri düzeltildi. Literatür/yenilik (`01`): 3 arama, sistematik değil → "ilk" iddiası yok.
- **Eşit enerji** (DONE, `03`): eski protokol gerçek uzayda yaklaşık eşit (AV-MNIST görüntüde %10'a kadar sapma); kesin protokol (Parseval) yazıldı ve birim testlerden geçti.
- **SAEEN ve kontroller, Katman 1** (DONE): 3 veri seti × 7 yöntem × 10 seed (200–209) = 210 koşu; bağımsız denetim 0 sorun (`result/audit/verify_confirm.md`). **Ön kayıtlı kural geçilmedi** (SAEEN, ex_rand ve ex_rsn'i ≥ 2 veri setinde geçmedi: 0/3). Ayrıntı `result/confirm_v2_sonuc.md`.
- **VPN, yazarların kendi düzeneğinde** (DONE): 160 koşu; üreteç gürültüsü %0.06–1.45; hiçbir düzenekte gürültüsüz eğitimi veya `match`'i Holm sonrası geçmedi (`06`).
- **DC/spektrum ölçümü** (DONE, `05`): spektrogramlarda toplam enerjinin %54–88'i DC; DC çıkarılınca en düşük bant payı %84.7–98.2.
- **Makale** (DONE): `tex/main.pdf` 30 sayfa, `supplement.pdf` 18 sayfa; plan `09`; kontrol listesi `10`.

## 2. Çalışıyor / bekliyor
- Katman 2 (ASCN, Cross-Modal, bant/DC kontrolleri; 100 koşu) RUNNING (00:02'de 20/100). VGBN (35 koşu) PENDING. Checkpoint'li bant analizi RUNNING.
- Bunların makaleye girmesi: ek bölümü + ana metinde 2–3 cümle; ön kayıtlı aileler `PROTOCOL_LOCK.md`'de.

## 3. Yapılmadı
VGGSound-30 doğrulayıcı koşuları; AVROBUSTBENCH; waveform ve ortak bozulmalar (`07`); α ızgarası; önceden eğitilmiş ses omurgası; makaledeki 22 yöntemin tamamının kesin protokolle yeniden eğitimi (yalnız 7 yöntem).

## 4. Hatalar ve düzeltmeler (özet)
(i) `train_v2.py` ilk sürümde checkpoint kaydetmiyordu → eklendi, doğrulayıcı koşular yeni kodla koşuldu. (ii) İlk doğrulayıcı başlatma GPU belleği/tırnak hatasıyla iptal edildi, sonuç üretmedi. (iii) Enerji-oranı denetimi `s=0` örneğinde yanlış alarm verdi, düzeltildi. (iv) `code_sha256_16` koşu bitiminde hesaplanıyor: 210 dosya aynı özeti taşır; bu özet başlangıç sürümünü göstermez (kayıtlı). (v) VGBN meta-gradyan öz-testi yalnız kısmen doğrulandı. (vi) Önceki mesajlarımdaki "%94.6–99.5 güncellenmeli" ifadesi fazla genel idi: bant tanımı aynı, fark örneklem/ağırlıklandırmadan olabilir (ayrıştırılmadı).

## 5. Dosya haritası
`ai_md/00–10`, `PROTOCOL_LOCK.md` (kilit + tarihli değişiklik kaydı), `EXPERIMENT_STATUS.md`; kod: `kod/audit/`, `kod/sipn/`; sonuç: `result/v2_*`, `result/vpn_resmi*`, `result/audit/`; makale: `tex/`; depo: `github/` (`bash kod/sync_github.sh`; 34 MB, checkpoint yok).
