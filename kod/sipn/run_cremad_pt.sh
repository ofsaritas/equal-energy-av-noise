#!/usr/bin/env bash
# CREMA-D, görüntü dalı ImageNet ile önceden eğitilmiş (--pretrained img), 16 yöntem x 3 tohum, aynı anda 4 süreç.
# Önceden eğitilmiş dal hızlı yakınsadığı için 50 epoch, StepLR 35 (OGM-GE'nin 100/70 ayarından sapma).
# Ağırlık: dataset/pretrained/hub/checkpoints/resnet18-f37072fd.pth (TORCH_HOME).
# Kullanım: bash run_cremad_pt.sh <cremad_islenmis_klasoru>
DATA="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
OUT="$HERE/../../result/cremad_pt"
mkdir -p "$OUT"
COMMON="--dataset cremad --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --ogm_alpha 0.8 --rho_src conf"
jobs=()
for s in 0 1 2; do
  for m in none gauss moddrop ogmge tempo_fwd pini sipn sipn_k1 sipn_norho attn_none attn_drop attn_gauss attn_moddrop attn_pin attn_pin_norho attn_pin_shared; do
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
