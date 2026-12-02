#!/usr/bin/env bash
# Tek bir (veri seti, yöntem, seed) koşusu; CUDA OOM durumunda 60 sn bekleyip en fazla 5 kez yeniden dener (diğer hatalarda yeniden denemez).
# Kullanım: bash kod/sipn/run_one_v2.sh <avmnist|cremad|ave> <yöntem> <seed>
cd "$(dirname "$0")/../.."
DS="$1"; M="$2"; S="$3"
export TORCH_HOME="$PWD/dataset/pretrained"
case "$DS" in
  avmnist) DATA=dataset/avmnist_indirme/avmnist; COMMON="--dataset avmnist"; export GPU_FRAC="${GPU_FRAC:-0.13}" ;;
  cremad)  DATA=dataset/cremad_islenmis; COMMON="--dataset cremad --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --probe_bs 250"; export GPU_FRAC="${GPU_FRAC:-0.25}" ;;
  ave)     DATA=dataset/ave_islenmis; COMMON="--dataset ave --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --probe_bs 250"; export GPU_FRAC="${GPU_FRAC:-0.2}" ;;
  vgg)     DATA=dataset/vgg_islenmis; COMMON="--dataset vgg --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 12 --lr_step 8 --probe_bs 250"; export GPU_FRAC="${GPU_FRAC:-0.3}" ;;
  *) echo "bilinmeyen veri seti $DS"; exit 1 ;;
esac
OUT="result/v2_${DS}"; mkdir -p "$OUT"
[ -f "$OUT/${M}_s${S}.json" ] && exit 0
# çift başlatma kilidi: başka bir kuyruk bu işi 15 dakika içinde güncellediyse atla
LOCK="$OUT/.lock_${M}_s${S}"
if [ -d "$LOCK" ] && [ -n "$(find "$OUT/${M}_s${S}.log" -mmin -15 2>/dev/null)" ]; then exit 0; fi
mkdir -p "$LOCK"; trap 'rmdir "$LOCK" 2>/dev/null' EXIT
for try in 1 2 3 4 5; do
  python kod/sipn/train_v2.py --data "$DATA" $COMMON --method "$M" --seed "$S" --out "$OUT/${M}_s${S}.json" > "$OUT/${M}_s${S}.log" 2>&1 && exit 0
  if grep -q "OutOfMemoryError" "$OUT/${M}_s${S}.log"; then echo "OOM_RETRY $DS $M s$S try$try"; sleep 60; else break; fi
done
echo "HATA $DS $M s$S"
