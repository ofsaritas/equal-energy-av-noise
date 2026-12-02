#!/usr/bin/env bash
# ρ kararsızlığı teşhisi: tohum 0, 7 varyant paralel. Kullanım: bash run_teshis.sh <avmnist_klasoru> [tohum]
DATA="$1"; SEED="${2:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../result/avmnist_teshis"
mkdir -p "$OUT"
run() { name="$1"; shift
  [ -f "$OUT/${name}_s${SEED}.json" ] && return
  python "$HERE/train.py" --data "$DATA" --seed "$SEED" --out "$OUT/${name}_s${SEED}.json" "$@" > "$OUT/${name}_s${SEED}.log" 2>&1; }
run D0_sipn_orijinal      --method sipn &
run D1_probe_temiz        --method sipn --probe_clean 1 &
run D2_rho_etiketsiz      --method sipn --rho_src conf &
run D3_rho_batch          --method sipn --rho_mode batch &
run D4_sigmamax05         --method sipn --sigma_max 0.5 &
run D5_temiz_etiketsiz    --method sipn --probe_clean 1 --rho_src conf &
run D6_norho_referans     --method sipn_norho &
wait
