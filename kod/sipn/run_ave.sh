#!/usr/bin/env bash
# 30 Kasım 2026: AVE (üçüncü veri seti) tüm deney zinciri. Hiperparametreler CREMA-D ile aynı, ayarlanmadı.
# 1) 17 yöntem x 5 tohum  2) fix_beta = adv_xm'in 5 tohumda son epoch beta ortalaması (ondalık 1 basamak; test kullanılmaz)
# 3) fix_low/fix_xm/spec x 5 tohum + bant testi (5 yöntem x 3 tohum)  4) girdi düzeyinde modalite kaldırma (3 yöntem x 5 tohum)
cd "$(dirname "$0")/../.."
DATA=dataset/ave_islenmis
export GPU_FRAC=0.3
bash kod/sipn/run_final.sh ave $DATA 3
FB_AVE=$(python -I - <<'PY'
import json,glob,numpy as np
b=[json.load(open(f))["log"][-1]["diag"]["in_beta"]["sigma"] for f in sorted(glob.glob("result/final_ave/attn_in_adv_xm_s*.json"))]
m=np.mean(b,axis=0); print(f"{m[0]:.1f},{m[1]:.1f}")
PY
)
echo "FB_AVE=$FB_AVE"
export FB_AVE
bash kod/sipn/run_controls.sh ave $DATA 3 ctrl
bash kod/sipn/run_indrop.sh ave $DATA 3
bash kod/sipn/run_controls.sh ave $DATA 3 band
echo ALL_DONE
