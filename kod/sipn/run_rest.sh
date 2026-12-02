#!/usr/bin/env bash
# 30 Kasım 2026: CREMA-D'de tek süreç 27 GB tutup diğerlerini OOM ile düşürdü; GPU_FRAC ile süreç başına bellek tavanı.
# AV-MNIST 6 paralel x 0.16, CREMA-D 3 paralel x 0.32 (44.7 GB * 0.32 = 14.3 GB; tek çalıştırma ~9-11 GB kullanıyordu).
# Sıra: AV-MNIST in_drop, CREMA-D kontroller, CREMA-D in_drop, CREMA-D bant duyarlılığı; her adım iki geçiş.
cd "$(dirname "$0")/../.." || exit 1
for i in 1 2; do GPU_FRAC=0.16 bash kod/sipn/run_indrop.sh avmnist dataset/avmnist_indirme/avmnist 6; done
for i in 1 2; do GPU_FRAC=0.32 bash kod/sipn/run_controls.sh cremad dataset/cremad_islenmis 3 ctrl; done
for i in 1 2; do GPU_FRAC=0.32 bash kod/sipn/run_indrop.sh cremad dataset/cremad_islenmis 3; done
for i in 1 2; do GPU_FRAC=0.32 bash kod/sipn/run_controls.sh cremad dataset/cremad_islenmis 3 band; done
echo ALL_DONE
