#!/usr/bin/env bash
# 30 Kasım 2026: girdi düzeyinde modalite kaldırma (--in_drop) ile "modalite yok" çöküşünün sınanması.
# Hipotez (sınanıyor): özellik düzeyinde dropout (attn_moddrop) çöküşü düzeltmiyor (CREMA-D ses yok: 21.1, gürültüsüz 19.3),
# çünkü test anındaki "modalite yok" girdiyi sıfırlıyor ve kodlayıcı sıfır girdiyi eğitimde hiç görmüyor.
# Kullanım: bash run_indrop.sh <avmnist|cremad> <veri_klasoru> <paralel_sayisi>
# 3 yöntem x 5 tohum: attn_none (yalnızca drop), attn_in_rand (rastgele gürültü + drop), attn_in_adv_xm (min-max + drop).
# Çıktı: result/indrop_<ds>/ . UYARI: "modalite yok" testi bu eğitimle aynı işlemdir; bu yüzden bu testte
# "eğitimde görülmemiş bozulma" iddiası yapılamaz. 12 bozulma testinin 6'sı (bulanıklık, pembe gürültü) yine eğitimde görülmemiş türdür; 4'ü Gaussian, 2'si modalite kaldırmadır.
DS="$1"; DATA="$2"; P="${3:-1}"; PDROP="0.15"
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
OUT="$HERE/../../result/indrop_${DS}"
mkdir -p "$OUT"
if [ "$DS" = "cremad" ] || [ "$DS" = "ave" ]; then
  COMMON="--dataset $DS --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --ogm_alpha 0.8 --rho_src conf"
else
  COMMON="--dataset avmnist --rho_src conf"
fi
jobs=()
for s in 0 1 2 3 4; do
  for m in ${METHODS:-attn_none attn_in_rand attn_in_adv_xm}; do
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --in_drop '"$PDROP"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
