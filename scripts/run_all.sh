#!/usr/bin/env bash
# Train and evaluate the three configurations reported in the paper.
#
# Assumes:
#   - preprocessed slices under dataset/train/{mri_pt,ct_pt}
#   - the MedSAM ViT-B checkpoint at checkpoints/medsam_vit_b.pth
#   - 2 visible GPUs (adjust --nproc_per_node to match your machine)
set -euo pipefail

NPROC=${NPROC:-2}
MR_DIR=${MR_DIR:-dataset/train/mri_pt}
CT_DIR=${CT_DIR:-dataset/train/ct_pt}
CKPT=${CKPT:-checkpoints/medsam_vit_b.pth}

train () {  # train <exp_name> <extra args...>
  local exp="$1"; shift
  torchrun --nproc_per_node="${NPROC}" src/train.py \
    --exp_name "${exp}" --mr_dir "${MR_DIR}" --ct_dir "${CT_DIR}" \
    --checkpoint_path "${CKPT}" "$@"
}

evaluate () {  # evaluate <exp_name> <extra args...>
  local exp="$1"; shift
  python src/evaluate.py \
    --exp_name "${exp}_test" --mr_dir "${MR_DIR}" --ct_dir "${CT_DIR}" \
    --checkpoint_path "${CKPT}" \
    --pre_trained "logs/${exp}/best_model.pt" "$@"
}

# 1) non-adapted baseline: frozen encoder, decoder trained from scratch
train    baseline --arch baseline --batch_size 8
evaluate baseline --arch baseline

# 2) LoRA (10, 11)
train    lora_10_11 --arch lora --lora_layers 10,11 --batch_size 7
evaluate lora_10_11 --arch lora --lora_layers 10,11

# 3) LoRA (8-11)
train    lora_8_11 --arch lora --lora_layers 8,9,10,11 --batch_size 7
evaluate lora_8_11 --arch lora --lora_layers 8,9,10,11

echo "Per-subject metrics: logs/*_test/test_results.csv"
