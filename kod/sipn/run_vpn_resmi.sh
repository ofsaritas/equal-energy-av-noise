#!/usr/bin/env bash
# VPN yazarların düzeneğinde. Ön kayıt: ai_md/vpn_resmi_onkayit.md
# Kullanım: bash kod/sipn/run_vpn_resmi.sh <fashion|cifar10>   (var olan sonuçlar atlanır)
cd "$(dirname "$0")/../.."
export DS="$1" GPU_FRAC=0.2
P="${P:-4}"
for cfg in "dnn3 A" "dnn3 B" "resnet18 A" "resnet18 B"; do
  read -r BASE SET <<< "$cfg"
  export BASE SET OUT="result/vpn_resmi/${DS}_${BASE}_${SET}"
  mkdir -p "$OUT"
  for grp in "base randpix vpn" "match"; do
    jobs=()
    for s in 0 1 2 3 4; do for m in $grp; do [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s"); done; done
    [ ${#jobs[@]} -eq 0 ] && continue
    printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
      'extra=""; [ "$0" = "match" ] && extra="--match_from $OUT/vpn_s$1.json"; python -I kod/sipn/train_vpn_img.py --dataset $DS --base $BASE --setting $SET --method $0 --seed $1 $extra --out "$OUT/$0_s$1.json" > "$OUT/$0_s$1.log" 2>&1 || echo "HATA $DS $BASE $SET $0 s$1"'
  done
  echo "CFG_DONE $DS $BASE $SET $(ls "$OUT"/*.json 2>/dev/null | wc -l)/20"
done
echo "VPN_RESMI_DONE $DS"
