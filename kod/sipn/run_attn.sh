#!/usr/bin/env bash
# ViT tarzı füzyon + PIAN: 7 yöntem x 3 tohum.
# Kullanım: bash run_attn.sh <avmnist|cremad> <veri_klasoru> <paralel_sayisi>
# AV-MNIST: train.py varsayılanları (Adam lr 1e-3, batch 128, 30 epoch), SIPN 2. turdaki gibi.
# CREMA-D: run_cremad.sh ile aynı optimizasyon ayarları (OGM-GE varsayılanları).
DS="$1"; DATA="$2"; P="${3:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../result/${DS}_attn"
mkdir -p "$OUT"
if [ "$DS" = "cremad" ]; then
  COMMON="--dataset cremad --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 100 --lr_step 70"
else
  COMMON="--dataset avmnist"
fi
jobs=()
for s in 0 1 2; do
  for m in attn_none attn_drop attn_gauss attn_moddrop attn_pin attn_pin_norho attn_pin_shared; do
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
