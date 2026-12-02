#!/usr/bin/env bash
# 2. tur: düzeltilmiş ρ ile SIPN, 3 tohum, bant ablasyonu. Kullanım: bash run_tur2.sh <avmnist_klasoru>
DATA="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../result/avmnist_tur2"
mkdir -p "$OUT"
run() { name="$1"; seed="$2"; shift 2
  [ -f "$OUT/${name}_s${seed}.json" ] && return
  python "$HERE/train.py" --data "$DATA" --seed "$seed" --out "$OUT/${name}_s${seed}.json" "$@" > "$OUT/${name}_s${seed}.log" 2>&1; }
for s in 0 1 2; do
  run sipn_conf    $s --method sipn    --rho_src conf &
  run sipn_k1_conf $s --method sipn_k1 --rho_src conf &
  run sipn_batch   $s --method sipn    --rho_mode batch &
done
wait
