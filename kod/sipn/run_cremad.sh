#!/usr/bin/env bash
# CREMA-D: 9 yöntem x 3 tohum, aynı anda en fazla 4 süreç (AV-MNIST 2. turdaki bellek hatasından sonra).
# Optimizasyon OGM-GE main.py varsayılanları: SGD lr 1e-3, momentum 0.9, wd 1e-4, batch 64, 100 epoch, StepLR 70.
# OGM-GE alpha = 0.8 (OGM-GE README'nin CREMA-D önerisi). SIPN ailesinde ρ etiketsiz (--rho_src conf).
# Kullanım: bash run_cremad.sh <cremad_islenmis_klasoru>
DATA="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../result/cremad"
mkdir -p "$OUT"
COMMON="--dataset cremad --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 100 --lr_step 70 --ogm_alpha 0.8 --rho_src conf"
jobs=()
for s in 0 1 2; do
  for m in none gauss moddrop ogmge tempo_fwd pini sipn sipn_k1 sipn_norho; do
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
