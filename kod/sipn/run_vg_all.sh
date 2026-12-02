#!/usr/bin/env bash
# VGBN ailesi (AV-MNIST), seed 200-204 (n = 5, düşük güç beyanıyla), tek kuyruk. Kullanım: P=3 bash kod/sipn/run_vg_all.sh
cd "$(dirname "$0")/../.."
P="${P:-3}"
jobs=()
for s in 200 201 202 203 204; do for m in vgbn vg_rand vg_saeen vgbn_clean vgbn_corr vgbn_rphi vg_rsn; do
  [ -f "result/vg_avmnist/${m}_s${s}.json" ] || jobs+=("$m $s")
done; done
echo "vg kuyruk: ${#jobs[@]} is, P=$P, $(date +%H:%M)"
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash kod/sipn/run_one_vg.sh
echo "VG_ALL_DONE $(date +%H:%M)"
