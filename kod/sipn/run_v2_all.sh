#!/usr/bin/env bash
# Doğrulayıcı koşular (PROTOCOL_LOCK, Değişiklik kaydı 2 Aralık): tek kuyruk, toplam eşzamanlılık P (varsayılan 5), seed-öncelikli sıra.
# Katman 1: 7 ana yöntem x seed 200-209 x {avmnist, ave, cremad}. Katman 2 (ayrı komut): TIER=2 -> ASCN/XM/DC kontrolleri, avmnist+ave, seed 200-204.
# Var olan JSON atlanır; yeniden başlatma güvenli. Kullanım: P=5 bash kod/sipn/run_v2_all.sh   (TIER=1|2)
cd "$(dirname "$0")/../.."
P="${P:-5}"; TIER="${TIER:-1}"
if [ "$TIER" = "4" ]; then
  METHODS="saeen_dir ex_rsn_w"; SEEDS="200 201 202 203 204 205 206 207 208 209"; DSS="avmnist ave"
elif [ "$TIER" = "3" ]; then
  METHODS="ex_rand ex_rsn ex_spec ex_low saeen_static saeen_dynamic saeen_shuffle"; SEEDS="200 201 202"; DSS="vgg"
elif [ "$TIER" = "1" ]; then
  METHODS="ex_rand ex_rsn ex_spec ex_low saeen_static saeen_dynamic saeen_shuffle"; SEEDS="200 201 202 203 204 205 206 207 208 209"; DSS="cremad ave avmnist"
else
  METHODS="ascn_lin ascn_const ascn_inv xm_full xm_mod xm_rev ex_dc ex_lowac ex_high ex_nolow"; SEEDS="200 201 202 203 204"; DSS="${TIER2_DS:-avmnist ave}"
fi
jobs=()
for s in $SEEDS; do for m in $METHODS; do for ds in $DSS; do   # veri setleri iç döngüde: ardışık işler farklı veri setlerinden (GPU belleği dengesi)
  [ -f "result/v2_${ds}/${m}_s${s}.json" ] || jobs+=("$ds $m $s")
done; done; done
echo "kuyruk: ${#jobs[@]} is, P=$P, TIER=$TIER, $(date +%H:%M)"
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash kod/sipn/run_one_v2.sh
echo "V2_ALL_DONE TIER=$TIER $(date +%H:%M)"
