#!/usr/bin/env bash
# 30 Kasım 2026: öğrenmesiz kontroller (min-max'in sınır noktası ve sinyal gücüne göre dağıtım) + bant duyarlılık testi.
# Kullanım: bash run_controls.sh <avmnist|cremad> <veri_klasoru> <paralel_sayisi>
# 1) attn_in_fix_low, attn_in_fix_xm, attn_in_spec: 5 tohum -> result/final_<ds>/ (final tablosuyla aynı ayarlar).
#    --fix_beta = attn_in_adv_xm'in 5 tohumdaki son epoch eğitim beta ortalaması (test verisi kullanılmadı):
#    AV-MNIST 1.500, 0.500; CREMA-D 0.696, 1.304 -> 0.7, 1.3.
# 2) Bant duyarlılığı için 5 yöntem x 3 tohum yeniden eğitilir -> result/band_<ds>/ (yalnızca test_band_noise kullanılır;
#    final sayıları final_<ds>'den gelir). Plan: ai_md/makale_plani_B.md
DS="$1"; DATA="$2"; P="${3:-1}"; MODE="${4:-all}"  # MODE: ctrl | band | all
HERE="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$HERE/../../dataset/pretrained"
if [ "$DS" = "cremad" ] || [ "$DS" = "ave" ]; then
  COMMON="--dataset $DS --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --ogm_alpha 0.8 --rho_src conf"
  FB="0.7,1.3"
  [ "$DS" = "ave" ] && FB="${FB_AVE:?run_controls.sh ave icin FB_AVE ver: attn_in_adv_xm son epoch beta ortalamasi}"
else
  COMMON="--dataset avmnist --rho_src conf"
  FB="1.5,0.5"
fi
jobs=()
OUT="$HERE/../../result/final_${DS}"
for s in 0 1 2 3 4; do
  for m in attn_in_fix_low attn_in_fix_xm attn_in_spec; do
    [ "$MODE" = "band" ] && continue
    [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s $OUT")
  done
done
BOUT="$HERE/../../result/band_${DS}"
mkdir -p "$OUT" "$BOUT"
for s in 0 1 2; do
  for m in none attn_none attn_in_rand attn_in_pin_eq attn_in_adv_xm; do
    [ "$MODE" = "ctrl" ] && continue
    [ -f "$BOUT/${m}_s${s}.json" ] || jobs+=("$m $s $BOUT")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python "'"$HERE"'/train.py" --data "'"$DATA"'" --method $0 --seed $1 '"$COMMON"' --fix_beta '"$FB"' --out "$2/$0_s$1.json" > "$2/$0_s$1.log" 2>&1'
