#!/usr/bin/env bash
# VGBN ve kontrolleri (AV-MNIST) tek koşu; CUDA OOM'da 60 sn bekleyip en fazla 5 deneme. Kullanım: bash kod/sipn/run_one_vg.sh <yöntem> <seed>
cd "$(dirname "$0")/../.."
M="$1"; S="$2"; OUT="result/vg_avmnist"; mkdir -p "$OUT"
case "$M" in vgbn*) export GPU_FRAC="${GPU_FRAC:-0.33}" ;; *) export GPU_FRAC="${GPU_FRAC:-0.2}" ;; esac
[ -f "$OUT/${M}_s${S}.json" ] && exit 0
LOCK="$OUT/.lock_${M}_s${S}"
if [ -d "$LOCK" ] && [ -n "$(find "$OUT/${M}_s${S}.log" -mmin -15 2>/dev/null)" ]; then exit 0; fi
mkdir -p "$LOCK"; trap 'rmdir "$LOCK" 2>/dev/null' EXIT
for try in 1 2 3 4 5; do
  python -I kod/sipn/train_vgbn.py --method "$M" --seed "$S" --out "$OUT/${M}_s${S}.json" > "$OUT/${M}_s${S}.log" 2>&1 && exit 0
  if grep -q "OutOfMemoryError" "$OUT/${M}_s${S}.log"; then echo "OOM_RETRY vg $M s$S try$try"; sleep 60; else break; fi
done
echo "HATA vg $M s$S"
