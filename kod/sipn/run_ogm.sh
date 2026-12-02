#!/usr/bin/env bash
# 30 Kasım 2026: OGM-GE'nin resmi main.py ile hizalanmış sürümü (katsayı 1-tanh(alpha*oran); yalnızca 4B ağırlıklar) için yalnızca ogmge koşuları.
# Kullanım: bash run_ogm.sh <ds> <veri> <paralel>   (eksik ogmge_s*.json dosyalarını koşar; eski sürüm result/ogmge_v1_tanh_ratio_minus1/ altında)
DS="$1"; DATA="$2"; P="${3:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
OUT="$HERE/../../result/final_${DS}"
if [ "$DS" = "cremad" ] || [ "$DS" = "ave" ]; then
  COMMON="--dataset $DS --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --ogm_alpha 0.8 --rho_src conf"
else
  COMMON="--dataset $DS --rho_src conf"
fi
jobs=()
for s in 0 1 2 3 4; do [ -f "$OUT/ogmge_s${s}.json" ] || jobs+=("ogmge $s"); done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
