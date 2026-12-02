#!/usr/bin/env bash
# 1 Aralık 2026: sadık π-noise (VPN) deneyi. Ön kayıt: ai_md/vpn_deneyi_onkayit.md
# 0) üreteç lr ızgarası (tohum 0) -> result/vpn_tune_<ds>/ ; seçim yalnızca doğrulama doğruluğuyla
# 1) vpn x 5 tohum  2) vpneq, rand2, vpnmatch x 5 tohum -> result/vpn_<ds>/
cd "$(dirname "$0")/../.."
export TORCH_HOME="$PWD/dataset/pretrained"
GRID="1e-6 1e-5 1e-4 1e-3"
pick() {  # ds yöntem -> en iyi doğrulama doğruluklu lr
  python -I -c "
import json,sys,glob
ds,m,grid=sys.argv[1],sys.argv[2],sys.argv[3].split()
v={g:json.load(open(f'result/vpn_tune_{ds}/{m}_lr{g}.json'))['best_valid_fused'] for g in grid}
print(max(grid,key=lambda g:v[g]))
" "$1" "$2" "$GRID"
}
run_ds() {  # ds veri paralel gpu_frac
  DS="$1"; DATA="$2"; P="$3"; export GPU_FRAC="$4"; OUT="result/vpn_$DS"; TUNE="result/vpn_tune_$DS"; mkdir -p "$OUT" "$TUNE"
  if [ "$DS" = "avmnist" ]; then COMMON="--dataset avmnist"
  else COMMON="--dataset $DS --pretrained img --opt sgd --lr 1e-3 --wd 1e-4 --bs 64 --epochs 50 --lr_step 35"; fi
  export DATA COMMON OUT TUNE
  jobs=()
  for m in vpn vpneq; do for g in $GRID; do [ -f "$TUNE/${m}_lr$g.json" ] || jobs+=("$m $g"); done; done
  [ ${#jobs[@]} -gt 0 ] && printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
    'python kod/sipn/train_vpn.py --data "$DATA" --method $0 --seed 0 --gen_lr $1 $COMMON --out "$TUNE/$0_lr$1.json" > "$TUNE/$0_lr$1.log" 2>&1'
  export LR_vpn=$(pick "$DS" vpn) LR_vpneq=$(pick "$DS" vpneq)
  echo "PICK $DS vpn=$LR_vpn vpneq=$LR_vpneq"
  for m in vpn vpneq; do lr=LR_$m; cp -n "$TUNE/${m}_lr${!lr}.json" "$OUT/${m}_s0.json"; done
  for grp in "vpn" "vpneq rand2 vpnmatch"; do
    jobs=()
    for s in 0 1 2 3 4; do for m in $grp; do [ -f "$OUT/${m}_s${s}.json" ] || jobs+=("$m $s"); done; done
    [ ${#jobs[@]} -eq 0 ] && continue
    printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c \
      'extra=""; [ "$0" = "vpnmatch" ] && extra="--match_from $OUT/vpn_s$1.json"; [ "$0" = "vpn" ] && extra="--gen_lr $LR_vpn"; [ "$0" = "vpneq" ] && extra="--gen_lr $LR_vpneq"; python kod/sipn/train_vpn.py --data "$DATA" --method $0 --seed $1 $COMMON $extra --out "$OUT/$0_s$1.json" > "$OUT/$0_s$1.log" 2>&1'
  done
  echo "DS_DONE $DS $(ls $OUT/*.json 2>/dev/null | wc -l)/20"
}
run_ds avmnist dataset/avmnist_indirme/avmnist 3 0.3
run_ds ave dataset/ave_islenmis 2 0.45
run_ds cremad dataset/cremad_islenmis 2 0.45
echo VPN_DONE
