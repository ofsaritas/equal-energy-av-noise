#!/usr/bin/env bash
# github/ klasörünü proje durumuyla eşitler (yükleme yapmaz; kullanıcı kendisi yükler). Kullanım: bash kod/sync_github.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p github/kod/audit github/kod/sipn github/docs github/result github/tex github/submission
cp kod/audit/*.py github/kod/audit/
cp kod/sipn/*.py kod/sipn/*.sh kod/sipn/README.md github/kod/sipn/
cp kod/make_submission_files.py github/kod/ 2>/dev/null || true
cp ai_md/vpn_deneyi_onkayit.md github/docs/vpn_preregistration.md
for f in PROTOCOL_LOCK vpn_resmi_onkayit 00_PROJE_DENETIMI 01_LITERATUR_VE_NOVELTY 02_KAYNAK_DOGRULAMA 03_ENERJI_ESITLIGI 04_VERI_DENETIMI 05_DC_SPEKTRAL_NEDENSELLIK 06_VPN_ADIL_YENIDEN_URETIM 07_DAYANIKLILIK_VE_BOZULMALAR 08_ISTATISTIK_PLANI 09_MAKALE_DEGISIKLIK_PLANI 10_GONDERIM_KONTROL_LISTESI EXPERIMENT_STATUS FINAL_REPORT; do
  [ -f "ai_md/$f.md" ] && cp "ai_md/$f.md" "github/docs/$f.md"
done
[ -f FINAL_REPORT.md ] && cp FINAL_REPORT.md github/docs/FINAL_REPORT.md || true
# sonuçlar: json ve md; checkpoint, log, smoke, başarısız başlatma ve paralel revizyon kopyası hariç
(cd result && find . -type f \( -name '*.json' -o -name '*.md' -o -name 'spektrum_*' -o -name '*.txt' \) \
  ! -path '*/ckpt/*' ! -path './smoke_*' ! -path './v2_failed_launch_*' ! -path './saeen_unattended/*' ! -name '*.err' -print0 | xargs -0 -I{} cp --parents {} ../github/result/)
# makale (main/supplement tex ve pdf) depoya KONMAZ; yalniz tablolar, sekiller ve bib
cp tex/refs.bib tex/tab_*.tex tex/fig_*.pdf github/tex/
cp submission/*.docx github/submission/ 2>/dev/null || true
du -sh github
find github -name '*.log' | wc -l
find github -name '*.pt' | wc -l
grep -rIl -i "bloodandrose" github || echo "özel e-posta yok"
