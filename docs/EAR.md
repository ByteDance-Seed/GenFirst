# End-to-End Autoregressive Modeling (`GenFirst-EAR`)

`EAR/` implements the continuous autoregressive (**EAR**) instantiation of GenFirst on ImageNet 256x256 (Table 6 in the paper).

Unlike diffusion priors (which optimize a surrogate denoising loss and therefore train a fresh prior on the frozen end-to-end VAE in a second stage), EAR equips a causal Transformer (`EAR-L`, 24 layers, width 1024, 16 heads, 2D RoPE, ~312M parameters) with a 64-component Gaussian Mixture Model (GMM) density head over 16-d continuous VAE tokens (`vae_f16d16`, $16 \times 16 = 256$ tokens). Because the GMM head provides an **exact normalized log-likelihood**, the jointly trained end-to-end prior and VAE are evaluated directly — no auxiliary KL term and no separate prior-only stage are needed.

## Pretrained checkpoints

| Model | Resolution | Params | VAE | gFID | IS | gFID (cfg) | IS (cfg) | Download |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `GenFirst-EAR`, 500 + 140 E2E epochs | 256x256 | 312M | `f16d16` (embedded) | 6.10 | 138.4 | **2.10** | **246.7** | [checkpoint](https://huggingface.co/ByteDance-Seed/GenFirst/blob/main/class-conditional/imagenet256/ear-imagenet256-640ep.pt) · [VAE](https://huggingface.co/ByteDance-Seed/GenFirst/tree/main/vae/e2e-ear-f16d16) |

`ear-imagenet256-640ep.pt` is self-contained: it embeds `model_ema`, `model`, `vae`, `vae_ema`, `vae_disc`, and optimizer states, so a single `.pt` file works for sampling, 50k FID/IS evaluation, VAE reconstruction evaluation, and resuming training. The standalone `vae/e2e-ear-f16d16/` bundle is also provided for standalone autoencoder evaluation.

## Sampling and 50k FID / IS evaluation

### Quick sample visualization (single GPU)

```bash
python EAR/generate.py \
    --ckpt /path/to/ear-imagenet256-640ep.pt \
    --num-fid-samples 16 --per-proc-batch-size 16 \
    --label-sampling random --cfg-scale 1.5 \
    --sample-dir samples/ear_preview --save-grid
```

### Full 50,000-sample ImageNet-256 FID / IS

`EAR/scripts/eval_ear.sh` generates 50,000 class-balanced images (50 per class) across 8 GPUs and scores them with `Prior_only/eval_fid.py` against `fid_stats/adm_in256_stats.npz`:

```bash
# Guided (likelihood-ratio importance resampling CFG = 1.5 -> gFID ~2.10, IS ~246.7)
CKPT=/path/to/ear-imagenet256-640ep.pt \
  CFG_SCALE=1.5 bash EAR/scripts/eval_ear.sh

# Unguided (CFG = 0.0, var_scale = 1.0 -> gFID ~6.10, IS ~138.4)
CKPT=/path/to/ear-imagenet256-640ep.pt \
  CFG_SCALE=0.0 VAR_SCALE=1.0 bash EAR/scripts/eval_ear.sh
```

For low-temperature unguided sampling, pass `CFG_SCALE=0.0 VAR_SCALE=0.8`.

### VAE reconstruction quality

Posterior-mean rFID, PSNR, SSIM, and LPIPS on the 50k ImageNet validation set (pass either `ear-imagenet256-640ep.pt` or the standalone `e2e-ear-f16d16.pt`):

```bash
python eval_recon.py \
    --vae-arch f16d16 \
    --vae-ckpt /path/to/e2e-ear-f16d16.pt \
    --data-dir /data/imagenet/val \
    --out-dir recon_eval/e2e-ear-f16d16
```

## Two-phase end-to-end training on ImageNet 256x256

`EAR/train_e2e_ear.py` trains `vae_f16d16` and `EAR-L` jointly **from scratch** alongside a PatchGAN discriminator under the GenFirst two-phase schedule:

$$\mathcal{L}_{\mathrm{E2E}} = \mathcal{L}_{\ell_1} + \mathcal{L}_{\mathrm{LPIPS}} + 0.1\,\mathcal{L}_{\mathrm{GAN}} + \lambda_{\mathrm{prior}}\,\mathcal{L}_{\mathrm{GMM}} - \lambda_{\mathrm{ent}}\,\mathcal{H}\!\left(q_\phi(z \mid x)\right)$$

- **Phase 1 (`0 -> 500` epochs):** $\lambda_{\mathrm{prior}} = \lambda_{\mathrm{ent}} = 1.0$ — shapes a generation-friendly continuous latent space from scratch without collapse.
- **Phase 2 (`500 -> 640` epochs):** $\lambda_{\mathrm{prior}} = \lambda_{\mathrm{ent}} = 0.25$ — resumes Phase 1 in-place (preserving model, VAE, discriminator, EMA, and optimizer states) so reconstruction detail recovers while keeping the learned latent geometry.

`DATA_PATH` accepts either a standard ImageNet directory (`<root>/train/<synset>/*.JPEG`) or the HDF5 directory produced by `tools/build_image_h5.py`:

```bash
# Multi-node (paper setting: global BATCH_SIZE=512 across e.g. 2x8=16 GPUs)
# Phase 1: 0 -> 500 epochs from scratch (lambda_prior = lambda_ent = 1.0)
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0_ip> DATA_PATH=/data/imagenet bash EAR/scripts/train_ear_e2e.sh

# Phase 2: 500 -> 640 epochs in-place (lambda_prior = lambda_ent = 0.25)
PHASE=2 NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0_ip> DATA_PATH=/data/imagenet bash EAR/scripts/train_ear_e2e.sh

# Single 8-GPU node (override BATCH_SIZE=256 or 128 to fit per-GPU memory)
BATCH_SIZE=256 DATA_PATH=/data/imagenet bash EAR/scripts/train_ear_e2e.sh
```

Overridable environment variables in `EAR/scripts/train_ear_e2e.sh`:

| Variable | Default | Description |
| --- | --- | --- |
| `PHASE` | `1` | `1` (`0 -> 500` ep, $\lambda = 1.0$) or `2` (`500 -> 640` ep, $\lambda = 0.25$) |
| `DATA_PATH` | *(required)* | ImageNet root (`<root>/train`) or HDF5 folder (`images.h5`) |
| `MODEL` | `EAR-L` | `EAR-B`, `EAR-L`, `EAR-XL`, or `EAR-XXL` |
| `VAE` | `vae_f16d16` | Continuous KL-VAE architecture (`16x` downsample, `16` channels) |
| `BATCH_SIZE` | `512` | Global batch size across all GPUs (`model_lr` scales with $\sqrt{\mathrm{bsz}/512}$) |
| `NPROC` | `8` | GPUs per node (supports multi-node via `NNODES`, `NODE_RANK`, `MASTER_ADDR`) |
| `REPORT_TO` | `wandb` | Set to `none` to disable Weights & Biases logging |
| `COMPILE` | `1` | `1` enables `torch.compile` on the EAR Transformer; `0` disables it |
