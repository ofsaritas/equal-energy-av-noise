#!/usr/bin/env bash
# B çerçevesi final deney takımı: 17 yöntem (attn_in_adv_* 29 Kasım 2026 eklendi) x 5 tohum, aynı kod (tek kod hash'i), yeni bozulma testleriyle.
# Kullanım: bash run_final.sh <avmnist|cremad> <veri_klasoru> <paralel_sayisi>
# AV-MNIST: train.py varsayılanları. CREMA-D: run_cremad_pt.sh ile aynı (pretrained img, 50 epoch, StepLR 35).
# Plan: ai_md/makale_plani_B.md
DS="$1"; DATA="$2"; P="${3:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
OUT="$HERE/../../result/final_${DS}"
mkdir -p "$OUT"
if [ "$DS" = "cremad" ] || [ "$DS" = "ave" ]; then
  COMMON="--dataset $DS --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --ogm_alpha 0.8 --rho_src conf"
else
  COMMON="--dataset avmnist --rho_src conf"
fi
jobs=()
for s in 0 1 2 3 4; do
  for m in none gauss moddrop ogmge tempo_fwd pini sipn attn_none attn_drop attn_gauss attn_pin attn_in_gauss attn_in_rand attn_in_pin attn_in_pin_eq attn_in_adv_eq attn_in_adv_xm; do
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
