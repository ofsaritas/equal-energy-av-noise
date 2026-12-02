cd "$(dirname "$0")/../.."
export GPU_FRAC=0.25 METHODS="attn_in_rsn"
bash kod/sipn/run_indrop.sh avmnist dataset/avmnist_indirme/avmnist 2
bash kod/sipn/run_indrop.sh ave dataset/ave_islenmis 2
bash kod/sipn/run_indrop.sh cremad dataset/cremad_islenmis 2
echo INDROP_RSN_DONE
