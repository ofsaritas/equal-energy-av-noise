#!/usr/bin/env bash
# 30 Kasım 2026: yeni yöntemler (attn_in_rsn, attn_in_rwn) x 5 tohum -> result/final_<ds>/ ; bant testi (3 tohum) -> result/band_<ds>/ ; MODE: final | band
# Kullanım: bash run_new.sh <avmnist|cremad|ave> <veri> <paralel> [final|band] [yöntemler...]
DS="$1"; DATA="$2"; P="${3:-1}"; MODE="${4:-final}"; shift 4 2>/dev/null; METHODS="${*:-attn_in_rsn attn_in_rwn}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
if [ "$DS" = "cremad" ] || [ "$DS" = "ave" ]; then
  COMMON="--dataset $DS --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --ogm_alpha 0.8 --rho_src conf"
else
  COMMON="--dataset $DS --rho_src conf"
fi
if [ "$MODE" = "band" ]; then OUT="$HERE/../../result/band_${DS}"; SEEDS="0 1 2"; else OUT="$HERE/../../result/final_${DS}"; SEEDS="0 1 2 3 4"; fi
mkdir -p "$OUT"
jobs=()
for s in $SEEDS; do for m in $METHODS; do [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
