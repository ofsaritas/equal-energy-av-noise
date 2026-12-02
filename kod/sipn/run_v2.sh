#!/usr/bin/env bash
# Kesin enerji + SAEEN (PROTOCOL_LOCK.md). Kullanım: SEEDS="100 101 102" P=3 bash kod/sipn/run_v2.sh <avmnist|cremad|ave>
# Var olan JSON atlanır (yeniden başlatma güvenli). Çıktı: result/v2_<veri>/<yöntem>_s<seed>.json
# Veri seti ayarları train.py final deneyleriyle aynı (run_final.sh): AV-MNIST = Adam lr 1e-3, bs 128, 30 epoch;
# CREMA-D/AVE = SGD lr 1e-3 wd 1e-4, bs 64, 50 epoch, StepLR 35, ImageNet-önceden eğitilmiş görüntü kolu.
cd "$(dirname "$0")/../.."
DS="$1"; P="${P:-3}"; SEEDS="${SEEDS:-100 101 102}"
METHODS="${METHODS:-ex_rand ex_rsn ex_spec ex_low saeen_static saeen_dynamic saeen_shuffle}"
export TORCH_HOME="$PWD/dataset/pretrained"
case "$DS" in
  avmnist) DATA=dataset/avmnist_indirme/avmnist; COMMON="--dataset avmnist"; export GPU_FRAC="${GPU_FRAC:-0.12}" ;;
  cremad)  DATA=dataset/cremad_islenmis; COMMON="--dataset cremad --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --probe_bs 250"; export GPU_FRAC="${GPU_FRAC:-0.25}" ;;
  ave)     DATA=dataset/ave_islenmis; COMMON="--dataset ave --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35 --probe_bs 250"; export GPU_FRAC="${GPU_FRAC:-0.2}" ;;
  *) echo "bilinmeyen veri seti $DS"; exit 1 ;;
esac
OUT="result/v2_${DS}"; mkdir -p "$OUT"
jobs=()
for s in $SEEDS; do for m in $METHODS; do [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
  'python kod/sipn/train_v2.py --data "'"$DATA"'" '"$COMMON"' --method $0 --seed $1 --out "'"$OUT"'/$0_s$1.json" > "'"$OUT"'/$0_s$1.log" 2>&1 || echo "HATA $0 s$1"'
echo "V2_DONE $DS $(ls $OUT/*.json 2>/dev/null | wc -l)"
