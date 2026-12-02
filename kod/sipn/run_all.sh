#!/usr/bin/env bash
# AV-MNIST: tüm yöntemler x 3 tohum. Kullanım: bash run_all.sh <avmnist_klasoru>
# Çıktı: result/avmnist/<yontem>_s<tohum>.json ve .log
set -e
DATA="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../result/avmnist"
mkdir -p "$OUT"
for seed in 0 1 2; do
  for m in none gauss moddrop ogmge tempo_fwd pini sipn sipn_norho sipn_k1; do
    [ -f "$OUT/${m}_s${seed}.json" ] && continue
    python "$HERE/train.py" --data "$DATA" --method "$m" --seed "$seed" \
      --out "$OUT/${m}_s${seed}.json" > "$OUT/${m}_s${seed}.log" 2>&1
  done
done
