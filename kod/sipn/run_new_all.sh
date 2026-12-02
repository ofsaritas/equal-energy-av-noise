cd "$(dirname "$0")/../.."
export GPU_FRAC=0.3
bash kod/sipn/run_new.sh avmnist dataset/avmnist_indirme/avmnist 3 final
bash kod/sipn/run_new.sh ave dataset/ave_islenmis 3 final
bash kod/sipn/run_new.sh cremad dataset/cremad_islenmis 3 final
bash kod/sipn/run_new.sh avmnist dataset/avmnist_indirme/avmnist 3 band
bash kod/sipn/run_new.sh ave dataset/ave_islenmis 3 band
bash kod/sipn/run_new.sh cremad dataset/cremad_islenmis 3 band
echo NEW_DONE
