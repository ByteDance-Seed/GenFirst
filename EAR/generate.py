# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.

"""Class-conditional ImageNet sampling for end-to-end GenFirst-EAR checkpoints.

Supports both single-GPU quick visualization (``python EAR/generate.py ...``) and
multi-GPU 50k FID/IS evaluation (``torchrun --standalone --nproc_per_node=8 EAR/generate.py ...``).

Examples:
    # Quick 16-sample preview grid on a single GPU
    python EAR/generate.py \\
        --ckpt /path/to/ear-imagenet256-640ep.pt \\
        --num-fid-samples 16 --per-proc-batch-size 16 \\
        --label-sampling random --cfg-scale 1.5 \\
        --sample-dir samples/ear_preview --save-grid

    # Full 50,000-sample balanced ImageNet-256 generation (for Prior_only/eval_fid.py)
    torchrun --standalone --nproc_per_node=8 EAR/generate.py \\
        --ckpt /path/to/ear-imagenet256-640ep.pt \\
        --num-fid-samples 50000 --per-proc-batch-size 50 \\
        --label-sampling equal --cfg-scale 1.5 \\
        --sample-dir samples/ear_in256_cfg1p5
"""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
import os
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from EAR.models.ear import EAR_models  # noqa: E402
from EAR.models.sampler import DEFAULT_GUIDED_CFG_KWARGS, generate_ear  # noqa: E402
from EAR.models.vae import VAE_MODEL_DICT, build_ear_vae  # noqa: E402


def _strip_orig_mod(sd):
    out = OrderedDict()
    for k, v in sd.items():
        nk = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
        out[nk] = v
    return out


def load_ear_checkpoint(
    ckpt_path: str,
    device: torch.device,
    vae_ckpt: str = None,
    model_name_override: str = None,
    vae_name_override: str = None,
    use_ema: bool = True,
    use_vae_ema: bool = False,
):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_args = ckpt.get("args", None)

    vae_name = vae_name_override or getattr(ck_args, "vae", "vae_f16d16")
    vae_cfg = VAE_MODEL_DICT[vae_name]
    vae_embed_dim = vae_cfg["embed_dim"]
    vae_patch_size = vae_cfg["vae_patch_size"]

    image_size = int(getattr(ck_args, "image_size", 256))
    downsample_size = int(getattr(ck_args, "downsample_size", vae_patch_size))
    latent_size = image_size // downsample_size
    img_size = image_size // vae_patch_size

    vae = build_ear_vae(
        vae_name=vae_name,
        use_variational=bool(getattr(ck_args, "use_variational", True)),
        fixed_std=float(getattr(ck_args, "fixed_std", 1.0)),
    )
    if vae_ckpt is not None:
        raw_vae = torch.load(vae_ckpt, map_location="cpu", weights_only=False)
        vae_sd = raw_vae["vae"] if (isinstance(raw_vae, dict) and "vae" in raw_vae) else raw_vae
    else:
        vae_key = "vae_ema" if (use_vae_ema and "vae_ema" in ckpt) else "vae"
        if vae_key not in ckpt:
            raise KeyError(
                f"Checkpoint {ckpt_path} has no '{vae_key}' state dict; pass --vae-ckpt explicitly."
            )
        vae_sd = ckpt[vae_key]
    vae.load_state_dict(_strip_orig_mod(vae_sd), strict=True)
    vae = vae.to(device).eval()
    vae.requires_grad_(False)

    arch = model_name_override or getattr(ck_args, "gpt_model", "EAR-L")
    model = EAR_models[arch](
        vocab_size=int(getattr(ck_args, "vocab_size", 16384)),
        block_size=latent_size ** 2,
        downsample_size=downsample_size,
        num_classes=int(getattr(ck_args, "num_classes", 1000)),
        cls_token_num=int(getattr(ck_args, "cls_token_num", 64)),
        model_type=str(getattr(ck_args, "gpt_type", "c2i")),
        resid_dropout_p=0.0,
        ffn_dropout_p=0.0,
        drop_path_rate=0.0,
        token_dropout_p=0.0,
        nf_patch_size=int(getattr(ck_args, "nf_patch_size", downsample_size)),
        nf_channels=int(getattr(ck_args, "nf_channels", 768)),
        nf_num_blocks=int(getattr(ck_args, "nf_num_blocks", 6)),
        nf_layers_per_block=list(getattr(ck_args, "nf_layers_per_block", [2] * 6)),
        nf_k=int(getattr(ck_args, "nf_k", 64)),
        fact_out_dim=int(getattr(ck_args, "fact_out_dim", vae_embed_dim)),
        img_size=img_size,
        vae_embed_dim=vae_embed_dim,
        nf_num_heads=int(getattr(ck_args, "num_heads", 16)),
        nvp=bool(getattr(ck_args, "nvp", True)),
    )
    model_key = "model_ema" if (use_ema and "model_ema" in ckpt) else "model"
    model.load_state_dict(_strip_orig_mod(ckpt[model_key]), strict=True)
    steps = int(ckpt.get("steps", -1))
    del ckpt

    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, vae, image_size, downsample_size, steps


def _save_grid_png(image_paths, out_path: str, max_images: int = 64):
    paths = sorted(image_paths)[:max_images]
    if not paths:
        return
    pil_imgs = [Image.open(p).convert("RGB") for p in paths]
    w, h = pil_imgs[0].size
    ncol = int(math.ceil(math.sqrt(len(pil_imgs))))
    nrow = int(math.ceil(len(pil_imgs) / ncol))
    canvas = Image.new("RGB", (ncol * w, nrow * h))
    for idx, im in enumerate(pil_imgs):
        r, c = divmod(idx, ncol)
        canvas.paste(im, (c * w, r * h))
    canvas.save(out_path)


def parse_args():
    p = argparse.ArgumentParser(description="Sample images from a GenFirst-EAR checkpoint.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to GenFirst-EAR .pt checkpoint.")
    p.add_argument("--vae-ckpt", type=str, default=None, help="Optional standalone VAE .pt override.")
    p.add_argument("--model", type=str, default=None, choices=sorted(EAR_models.keys()))
    p.add_argument("--vae-arch", type=str, default=None, choices=sorted(VAE_MODEL_DICT.keys()))
    p.add_argument("--sample-dir", type=str, default="samples/ear_samples")
    p.add_argument("--num-fid-samples", type=int, default=50000)
    p.add_argument("--per-proc-batch-size", type=int, default=50)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "none"],
                   help="Autocast precision for the EAR Transformer during sampling (GMM math stays fp32).")
    p.add_argument(
        "--label-sampling",
        type=str,
        default="equal",
        choices=["equal", "random"],
        help="'equal' generates an exact class-balanced set (for 50k FID); 'random' draws uniform random classes.",
    )
    p.add_argument("--class-labels", type=int, nargs="*", default=None,
                   help="Optional explicit list of class IDs [0..999] for qualitative sampling.")
    p.add_argument("--cfg-scale", type=float, default=1.5,
                   help="Resampling CFG scale (>0 enables guided resampling; 0.0 runs unguided sampling).")
    p.add_argument("--cfg-interval", type=float, default=-1.0)
    p.add_argument("--var-scale", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["var_scale"],
                   help="GMM variance scale for unguided sampling (--cfg-scale 0.0).")
    p.add_argument("--global-seed", type=int, default=0)
    p.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-vae-ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--save-grid", action="store_true", help="Write a preview grid.png next to the sample folder.")

    # Advanced resampling-CFG hyperparameters (default to paper settings for Gen1st-EAR)
    p.add_argument("--stage1-var-scale-c", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_var_scale_c"])
    p.add_argument("--stage1-var-probs-c", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_var_probs_c"])
    p.add_argument("--stage1-sample-num-c", type=int, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_sample_num_c"])
    p.add_argument("--stage1-top-k-c", type=int, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_top_k_c"])
    p.add_argument("--stage1-top-p-c", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_top_p_c"])
    p.add_argument("--stage1-var-scale-u", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_var_scale_u"])
    p.add_argument("--stage1-var-probs-u", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_var_probs_u"])
    p.add_argument("--stage1-sample-num-u", type=int, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_sample_num_u"])
    p.add_argument("--stage1-top-k-u", type=int, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_top_k_u"])
    p.add_argument("--stage1-top-p-u", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage1_top_p_u"])
    p.add_argument("--stage2-var-scale-c", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage2_var_scale_c"])
    p.add_argument("--stage2-var-probs-c", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage2_var_probs_c"])
    p.add_argument("--stage2-var-scale-u", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage2_var_scale_u"])
    p.add_argument("--stage2-var-probs-u", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage2_var_probs_u"])
    p.add_argument("--stage3-var-scale", type=float, default=DEFAULT_GUIDED_CFG_KWARGS["stage3_var_scale"])
    return p.parse_args()


def main():
    args = parse_args()

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if rank == 0:
        os.makedirs(args.sample_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    model, vae, image_size, downsample_size, steps = load_ear_checkpoint(
        args.ckpt,
        device=device,
        vae_ckpt=args.vae_ckpt,
        model_name_override=args.model,
        vae_name_override=args.vae_arch,
        use_ema=args.use_ema,
        use_vae_ema=args.use_vae_ema,
    )
    latent_size = image_size // downsample_size
    num_tokens = latent_size ** 2

    cudnn.benchmark = True
    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_samples = len(args.class_labels) if args.class_labels else args.num_fid_samples
    batch_size = args.per_proc_batch_size
    global_batch = batch_size * world_size
    num_steps = int(math.ceil(num_samples / global_batch))
    padded_total = num_steps * global_batch

    num_classes = model.num_classes
    if args.class_labels:
        world_labels = np.array(args.class_labels, dtype=np.int64)
    elif args.label_sampling == "equal":
        if num_samples >= num_classes:
            if num_samples % num_classes != 0:
                raise ValueError(
                    f"--label-sampling=equal requires --num-fid-samples ({num_samples}) "
                    f"to be divisible by {num_classes} (or < {num_classes})."
                )
            world_labels = np.arange(0, num_classes, dtype=np.int64).repeat(
                num_samples // num_classes
            )
        else:
            world_labels = np.arange(0, num_samples, dtype=np.int64)
    else:
        rng = np.random.default_rng(args.global_seed)
        world_labels = rng.integers(0, num_classes, size=num_samples, dtype=np.int64)

    if padded_total > len(world_labels):
        pad = np.zeros(padded_total - len(world_labels), dtype=np.int64)
        world_labels = np.concatenate([world_labels, pad], axis=0)

    if rank == 0:
        mode_desc = f"CFG={args.cfg_scale}" if args.cfg_scale > 0 else f"unguided (var_scale={args.var_scale})"
        print(
            f"==> Sampling {num_samples} images @ {image_size}x{image_size} "
            f"({mode_desc}, steps={steps}, world_size={world_size}, bsz/gpu={batch_size}) -> {args.sample_dir}",
            flush=True,
        )

    t0 = time.time()
    use_bf16_decode = device.type == "cuda"
    save_pool = ThreadPoolExecutor(max_workers=8)
    for step_idx in range(num_steps):
        if rank == 0 and (step_idx % max(1, num_steps // 10) == 0 or step_idx == num_steps - 1):
            print(
                f"  step {step_idx + 1}/{num_steps} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        start = step_idx * global_batch + rank * batch_size
        end = start + batch_size
        labels_batch = torch.tensor(world_labels[start:end], dtype=torch.long, device=device)

        sampled_tokens = generate_ear(
            model,
            labels_batch,
            num_tokens=num_tokens,
            cfg_scale=args.cfg_scale,
            cfg_interval=args.cfg_interval,
            precision=args.precision,
            args=args,
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16_decode
        ):
            nf_tokens = model.ar_to_nf(sampled_tokens)
            latents = model.nf_model.reverse(nf_tokens)
            decoded = vae.decode(latents).sample
        model.remove_kvcache()

        imgs01 = (decoded.detach().cpu().to(torch.float32) + 1.0) / 2.0
        imgs_np = np.round(np.clip(imgs01.numpy().transpose(0, 2, 3, 1) * 255.0, 0, 255)).astype(np.uint8)
        futs = []
        for b_id in range(imgs_np.shape[0]):
            img_id = start + b_id
            if img_id >= num_samples:
                break
            out_file = os.path.join(args.sample_dir, f"{img_id:06d}.png")
            futs.append(save_pool.submit(Image.fromarray(imgs_np[b_id]).save, out_file))
        for fut in futs:
            fut.result()
    save_pool.shutdown(wait=True)

    if distributed:
        dist.barrier()

    if rank == 0:
        elapsed = time.time() - t0
        print(f"==> Saved {num_samples} PNGs to {args.sample_dir} in {elapsed:.1f}s.", flush=True)
        if args.save_grid:
            pngs = [
                os.path.join(args.sample_dir, f)
                for f in os.listdir(args.sample_dir)
                if f.endswith(".png") and f != "grid.png"
            ]
            grid_path = os.path.join(args.sample_dir, "grid.png")
            _save_grid_png(pngs, grid_path)
            print(f"==> Wrote preview grid to {grid_path}", flush=True)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
