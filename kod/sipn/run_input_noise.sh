#!/usr/bin/env bash
# Pilot: girdi sinyaline gürültü (attn_in_*), AV-MNIST, 4 yöntem x 3 tohum, train.py varsayılanları.
# Karşılaştırma tabanı attn_none: result/avmnist_attn/ (aynı ayarlar, aynı kod yolu).
# Kullanım: bash run_input_noise.sh <avmnist_klasoru> <paralel_sayisi>
DATA="$1"; P="${2:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../result/avmnist_input_noise"
mkdir -p "$OUT"
jobs=()
for s in 0 1 2; do
  for m in attn_in_gauss attn_in_rand attn_in_pin attn_in_pin_k1; do
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 --dataset avmnist --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1'
