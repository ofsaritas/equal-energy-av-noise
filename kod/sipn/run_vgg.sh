#!/usr/bin/env bash
# 30 Kasım 2026: VGGSound-30 (büyük veri). Seçilmiş yöntemler x 3 tohum, 12 epoch (StepLR 8), diğer ayarlar CREMA-D ile aynı, ayarlanmadı.
# Kullanım: bash run_vgg.sh <paralel>     Çıktı: result/final_vgg (ana), result/indrop_vgg (--in_drop 0.15)
P="${1:-2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
export GPU_FRAC="${GPU_FRAC:-0.3}"
DATA="$HERE/../../dataset/vgg_islenmis"
COMMON="--dataset vgg --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 12 --lr_step 8 --ogm_alpha 0.8 --rho_src conf"
OUT="$HERE/../../result/final_vgg"; OUTD="$HERE/../../result/indrop_vgg"
mkdir -p "$OUT" "$OUTD"
jobs=()
for grp in "none attn_none attn_in_rand attn_in_rsn attn_in_rwn attn_in_adv_xm" "attn_in_pin_eq ogmge moddrop"; do
  for s in 0 1 2; do for m in $grp; do [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s $OUT 0.0"); done; done
done
for s in 0 1 2; do for m in attn_none attn_in_rand attn_in_rsn; do [ -f "$OUTD/${m}_s${s}.json" ] || jobs+=("$m $s $OUTD 0.15"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --in_drop $3 --out "$2/$0_s$1.json" > "$2/$0_s$1.log" 2>&1'
echo VGG_DONE
