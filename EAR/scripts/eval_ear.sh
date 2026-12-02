#!/usr/bin/env bash
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.
#
# 50k-sample FID / IS evaluation for an end-to-end GenFirst-EAR checkpoint.
#
# Paper settings on ImageNet 256x256 (`ear-imagenet256-640ep.pt`):
#   Guided (resampling CFG) : CFG_SCALE=1.5              -> gFID 2.10, IS 246.7
#   Unguided                : CFG_SCALE=0.0 VAR_SCALE=1.0 -> gFID 6.10, IS 138.4
#
# Usage:
#   CKPT=/path/to/ear-imagenet256-640ep.pt bash EAR/scripts/eval_ear.sh
#   CKPT=/path/to/ear-imagenet256-640ep.pt CFG_SCALE=0.0 bash EAR/scripts/eval_ear.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

: "${CKPT:?set CKPT to the GenFirst-EAR .pt checkpoint}"
[ -f "${CKPT}" ] || { echo "ERROR: checkpoint not found: ${CKPT}" >&2; exit 1; }

NPROC="${NPROC:-8}"
RESOLUTION="${RESOLUTION:-256}"
CFG_SCALE="${CFG_SCALE:-1.5}"
VAR_SCALE="${VAR_SCALE:-1.0}"
NUM_FID_SAMPLES="${NUM_FID_SAMPLES:-50000}"
PER_PROC_BATCH_SIZE="${PER_PROC_BATCH_SIZE:-50}"
PRECISION="${PRECISION:-bf16}"
SEED="${SEED:-0}"
SAMPLE_ROOT="${SAMPLE_ROOT:-samples}"

CKPT_STEM="$(basename "${CKPT}" .pt)"
CFG_TAG="$(echo "${CFG_SCALE}" | tr '.' 'p')"
SAMPLE_DIR="${SAMPLE_DIR:-${SAMPLE_ROOT}/${CKPT_STEM}_cfg${CFG_TAG}_n${NUM_FID_SAMPLES}}"

EXTRA_ARGS=()
[ -n "${VAE_CKPT:-}" ] && EXTRA_ARGS+=(--vae-ckpt="${VAE_CKPT}")

echo "==> Sampling ${NUM_FID_SAMPLES} images from ${CKPT} (CFG_SCALE=${CFG_SCALE}, precision=${PRECISION}) -> ${SAMPLE_DIR}"
torchrun --standalone --nproc_per_node="${NPROC}" EAR/generate.py \
    --ckpt="${CKPT}" \
    --sample-dir="${SAMPLE_DIR}" \
    --num-fid-samples="${NUM_FID_SAMPLES}" \
    --per-proc-batch-size="${PER_PROC_BATCH_SIZE}" \
    --precision="${PRECISION}" \
    --label-sampling=equal \
    --cfg-scale="${CFG_SCALE}" \
    --var-scale="${VAR_SCALE}" \
    --global-seed="${SEED}" \
    "${EXTRA_ARGS[@]}"

python Prior_only/eval_fid.py --sample-dir="${SAMPLE_DIR}" --resolution="${RESOLUTION}"
