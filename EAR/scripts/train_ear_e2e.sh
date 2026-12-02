#!/usr/bin/env bash
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.
#
# End-to-end GenFirst-EAR training on ImageNet 256x256 (`vae_f16d16` + `EAR-L`).
#
# Unlike diffusion priors, EAR's Gaussian Mixture Model (GMM) head provides an
# exact normalized log-likelihood, so the jointly trained end-to-end prior and
# VAE are evaluated directly without a separate prior-only retraining stage:
#
#   PHASE=1   0 -> 500 epochs    lambda_prior = lambda_ent = 1.0
#   PHASE=2   500 -> 640 epochs  lambda_prior = lambda_ent = 0.25  (resumed in-place)
#
# Usage:
#   DATA_PATH=/data/imagenet bash EAR/scripts/train_ear_e2e.sh
#   PHASE=2 DATA_PATH=/data/imagenet bash EAR/scripts/train_ear_e2e.sh

set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/dist_launch.sh

: "${DATA_PATH:?set DATA_PATH to ImageNet root (<root>/train) or HDF5 directory}"

PHASE="${PHASE:-1}"
MODEL="${MODEL:-EAR-L}"
VAE="${VAE:-vae_f16d16}"
RESOLUTION="${RESOLUTION:-256}"
NPROC="${NPROC:-8}"
BATCH_SIZE="${BATCH_SIZE:-512}"
OUTPUT_DIR="${OUTPUT_DIR:-exps}"
LOSS_CFG="${LOSS_CFG:-EAR/configs/l1_lpips_gan_ear.yaml}"
REPORT_TO="${REPORT_TO:-wandb}"
WANDB_PROJECT="${WANDB_PROJECT:-genfirst-ear}"
COMPILE="${COMPILE:-1}"

[ "${COMPILE}" = "1" ] && COMPILE_ARGS=(--compile) || COMPILE_ARGS=(--no-compile)

TAG="${TAG:-e2e-ear-${VAE#vae_}-$(echo "${MODEL}" | tr -d '/-' | tr '[:upper:]' '[:lower:]')-${RESOLUTION}}"

RESUME_ARGS=()
case "${PHASE}" in
  1)
    PRIOR_WEIGHT="${PRIOR_WEIGHT:-1.0}"
    EPOCHS="${EPOCHS:-500}"
    EXP_NAME="${EXP_NAME:-${TAG}-phase1}"
    if [ -n "${RESUME_CKPT:-}" ]; then
      RESUME_ARGS=(--resume="${RESUME_CKPT}")
    fi
    ;;
  2)
    PRIOR_WEIGHT="${PRIOR_WEIGHT:-0.25}"
    EPOCHS="${EPOCHS:-640}"
    EXP_NAME="${EXP_NAME:-${TAG}-phase2}"
    PREV_CKPT="${RESUME_CKPT:-${OUTPUT_DIR}/${TAG}-phase1/checkpoints/epoch_500.pt}"
    [ -f "${PREV_CKPT}" ] || { echo "ERROR: Phase-1 checkpoint not found: ${PREV_CKPT}" >&2; exit 1; }
    RESUME_ARGS=(--resume="${PREV_CKPT}")
    ;;
  *)
    echo "ERROR: unknown PHASE '${PHASE}'. Supported: 1, 2." >&2
    exit 1
    ;;
esac

ENTROPY_WEIGHT="${ENTROPY_WEIGHT:-${PRIOR_WEIGHT}}"

EXTRA_ARGS=()
[ -n "${MAX_TRAIN_STEPS:-}" ] && EXTRA_ARGS+=(--max-train-steps="${MAX_TRAIN_STEPS}")
[ -n "${LOG_EVERY:-}" ] && EXTRA_ARGS+=(--log-every="${LOG_EVERY}")
[ -n "${CKPT_EVERY:-}" ] && EXTRA_ARGS+=(--ckpt-every="${CKPT_EVERY}")

cat <<EOF
--------------------------------------------------------------------
 GenFirst-EAR end-to-end training, phase ${PHASE}
   vae / ar        : ${VAE} / ${MODEL}
   resolution      : ${RESOLUTION}
   lambda_prior    : ${PRIOR_WEIGHT}   (--pz-weight)
   lambda_ent      : ${ENTROPY_WEIGHT}   (--ent-weight)
   epochs          : ${EPOCHS} (absolute)
   global batch    : ${BATCH_SIZE}
   exp-name        : ${EXP_NAME}
--------------------------------------------------------------------
EOF

torchrun "${TORCHRUN_LAUNCH[@]}" --nproc_per_node="${NPROC}" EAR/train_e2e_ear.py \
    --data-path="${DATA_PATH}" \
    --output-dir="${OUTPUT_DIR}" \
    --exp-name="${EXP_NAME}" \
    --gpt-model="${MODEL}" \
    --vae="${VAE}" \
    --image-size="${RESOLUTION}" \
    --global-batch-size="${BATCH_SIZE}" \
    --epochs="${EPOCHS}" \
    --pz-weight="${PRIOR_WEIGHT}" \
    --ent-weight="${ENTROPY_WEIGHT}" \
    --loss-cfg-path="${LOSS_CFG}" \
    --report-to="${REPORT_TO}" \
    --wandb-project="${WANDB_PROJECT}" \
    "${COMPILE_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
