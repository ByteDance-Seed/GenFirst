# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.

"""End-to-end GenFirst-EAR trainer on ImageNet 256x256.

Trains a continuous KL-VAE (`vae_f16d16`, initialized from scratch) jointly with a
causal continuous Autoregressive Transformer + GMM density head (`EAR-L`) and a
PatchGAN discriminator under the two-phase GenFirst weight schedule:

    L_total = L_L1 + L_LPIPS + 0.1 * L_GAN + lambda_prior * L_GMM - lambda_ent * H(q(z|x))

    Phase 1 (0 -> 500 epochs):   lambda_prior = lambda_ent = 1.0
    Phase 2 (500 -> 640 epochs): lambda_prior = lambda_ent = 0.25  (resumed in-place)

Both standard ImageNet ``ImageFolder`` directories (``<data-path>/train/<synset>/*.JPEG``)
and the repository's HDF5 archive (``tools/build_image_h5.py``) are accepted via ``--data-path``.
"""

import argparse
from collections import OrderedDict
import copy
import inspect
import logging
import math
import os
import sys
import time

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
import torchvision.datasets as datasets
import torchvision.transforms as transforms

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from EAR.models.ear import EAR_models  # noqa: E402
from EAR.models.vae import VAE_MODEL_DICT, build_ear_vae  # noqa: E402
from loss.losses import ReconstructionLoss_Single_Stage  # noqa: E402


def center_crop_arr(pil_image: Image.Image, image_size: int) -> Image.Image:
    """ADM bicubic center crop."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size])


class _H5ImageNetWrapper(Dataset):
    """Adapts ``images.h5`` + ``images_h5.json`` (uint8 CHW) to ``float32 [0, 1]`` with random horizontal flip."""

    def __init__(self, data_dir: str):
        import json
        import h5py
        import PIL.Image
        from dataset import load_h5_file

        PIL.Image.init()
        supported_ext = PIL.Image.EXTENSION.keys() | {".npy"}
        self.h5_path = os.path.join(data_dir, "images.h5")
        with open(os.path.join(data_dir, "images_h5.json"), "r") as f:
            h5_json = json.load(f)
        self.filelist = sorted(
            fname for fname in set(h5_json) if os.path.splitext(fname)[1].lower() in supported_ext
        )
        with h5py.File(self.h5_path, "r") as hf:
            labels = dict(load_h5_file(hf, "dataset.json")["labels"])
        self.labels = np.array(
            [labels[fname.replace("\\", "/")] for fname in self.filelist], dtype=np.int64
        )
        self._h5f = None
        self._pid = None

    def __len__(self) -> int:
        return len(self.filelist)

    def __getitem__(self, index: int):
        import h5py
        from dataset import load_h5_file

        pid = os.getpid()
        if self._h5f is None or self._pid != pid:
            self._h5f = h5py.File(self.h5_path, "r")
            self._pid = pid
        img_u8 = torch.from_numpy(load_h5_file(self._h5f, self.filelist[index]))
        img = img_u8.float().div_(255.0)
        if torch.rand(()) < 0.5:
            img = torch.flip(img, dims=[2])
        return img, int(self.labels[index])


def build_imagenet_dataset(data_path: str, image_size: int) -> Dataset:
    if os.path.isfile(os.path.join(data_path, "images.h5")) and os.path.isfile(
        os.path.join(data_path, "images_h5.json")
    ):
        return _H5ImageNetWrapper(data_path)

    train_dir = os.path.join(data_path, "train")
    folder = train_dir if os.path.isdir(train_dir) else data_path
    transform_train = transforms.Compose(
        [
            transforms.Lambda(lambda pil_img: center_crop_arr(pil_img, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    return datasets.ImageFolder(folder, transform=transform_train)


def create_logger(logging_dir: str = None) -> logging.Logger:
    logger = logging.getLogger("ear_e2e")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    if logging_dir is not None:
        fmt = logging.Formatter(
            "[\033[34m%(asctime)s\033[0m] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(os.path.join(logging_dir, "log.txt"))
        fh.setFormatter(
            logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(sh)
        logger.addHandler(fh)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def create_ar_optimizer(model, weight_decay: float, learning_rate: float, betas, logger):
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    num_decay = sum(p.numel() for p in decay_params)
    num_nodecay = sum(p.numel() for p in nodecay_params)
    logger.info(
        f"AR decayed tensors: {len(decay_params)} ({num_decay:,} params); "
        f"non-decayed: {len(nodecay_params)} ({num_nodecay:,} params)"
    )
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    extra_args = {"fused": True} if fused_available else {}
    return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)


def adjust_learning_rate(optimizer, base_lr: float, epoch: int, args) -> float:
    if epoch < args.warmup_epochs:
        lr = base_lr * (epoch + 1) / max(1, args.warmup_epochs)
    elif args.lr_schedule == "constant":
        lr = base_lr
    elif args.lr_schedule == "cosine":
        denom = max(1, args.epochs - args.warmup_epochs)
        lr = args.min_lr + (base_lr - args.min_lr) * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - args.warmup_epochs) / denom)
        )
    elif args.lr_schedule == "const_then_cosine":
        if epoch < args.hold_epochs:
            lr = base_lr
        else:
            denom = max(1, args.epochs - args.hold_epochs)
            lr = args.min_lr + (base_lr - args.min_lr) * 0.5 * (
                1.0 + math.cos(math.pi * (epoch - args.hold_epochs) / denom)
            )
    else:
        raise ValueError(f"Unsupported lr_schedule: {args.lr_schedule}")

    for param_group in optimizer.param_groups:
        scale = param_group.get("lr_scale", 1.0)
        param_group["lr"] = lr * scale
    return lr


@torch.no_grad()
def update_ema(target_params, source_params, rate: float = 0.9999):
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1.0 - rate)


def _strip_orig_mod(sd):
    out = OrderedDict()
    for k, v in sd.items():
        nk = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
        out[nk] = v
    return out


def _pack_ema_state_dict(module: torch.nn.Module, ema_params) -> OrderedDict:
    sd = copy.deepcopy(module.state_dict())
    for (name, _), ema_p in zip(module.named_parameters(), ema_params):
        sd[name] = ema_p.detach().cpu()
    return sd


def _save_checkpoint(
    path: str,
    raw_model: torch.nn.Module,
    model_ema_params,
    raw_vae: torch.nn.Module,
    vae_ema_params,
    raw_loss_fn: torch.nn.Module,
    optimizer,
    optimizer_vae,
    optimizer_loss_fn,
    train_steps: int,
    completed_epoch: int,
    args,
):
    ckpt = {
        "model": raw_model.state_dict(),
        "model_ema": _pack_ema_state_dict(raw_model, model_ema_params),
        "vae": raw_vae.state_dict(),
        "vae_ema": _pack_ema_state_dict(raw_vae, vae_ema_params),
        "vae_disc": raw_loss_fn.discriminator.state_dict(),
        "optimizer": optimizer.state_dict(),
        "optimizer_vae": optimizer_vae.state_dict(),
        "optimizer_loss_fn": optimizer_loss_fn.state_dict(),
        "steps": int(train_steps),
        "epoch": int(completed_epoch),
        "args": args,
    }
    tmp_path = path + ".tmp"
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)


def parse_args():
    p = argparse.ArgumentParser(description="End-to-end GenFirst-EAR ImageNet trainer.")
    p.add_argument("--data-path", "--data_path", dest="data_path", type=str, required=True,
                   help="ImageNet root (<root>/train/<synset>/*.JPEG) or HDF5 directory.")
    p.add_argument("--output-dir", type=str, default="exps")
    p.add_argument("--exp-name", type=str, default="e2e-ear-f16d16-earl-256-phase1")
    p.add_argument("--resume", "--gpt-ckpt", dest="gpt_ckpt", type=str, default=None,
                   help="Checkpoint path to resume in-place (keeps model, VAE, discriminator, EMA, and optimizers).")

    # Model & VAE architecture
    p.add_argument("--gpt-model", "--model", dest="gpt_model", type=str, default="EAR-L",
                   choices=sorted(EAR_models.keys()))
    p.add_argument("--gpt-type", type=str, default="c2i", choices=["c2i", "t2i"])
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--cls-token-num", "--cls_token_num", dest="cls_token_num", type=int, default=64)
    p.add_argument("--dropout-p", type=float, default=0.1)
    p.add_argument("--token-dropout-p", type=float, default=0.1)
    p.add_argument("--drop-path-rate", type=float, default=0.0)
    p.add_argument("--nf-patch-size", "--nf_patch_size", dest="nf_patch_size", type=int, default=16)
    p.add_argument("--nf-channels", "--nf_channels", dest="nf_channels", type=int, default=768)
    p.add_argument("--nf-num-blocks", "--nf_num_blocks", dest="nf_num_blocks", type=int, default=6)
    p.add_argument("--nf-k", "--nf_k", dest="nf_k", type=int, default=64,
                   help="Number of Gaussian mixture components in the EAR density head.")
    p.add_argument("--fact-out-dim", "--fact_out_dim", dest="fact_out_dim", type=int, default=16)
    p.add_argument("--num-heads", "--num_heads", dest="num_heads", type=int, default=16)
    p.add_argument("--nvp", default=True, action=argparse.BooleanOptionalAction)

    p.add_argument("--vae", type=str, default="vae_f16d16", choices=sorted(VAE_MODEL_DICT.keys()))
    p.add_argument("--vae-ckpt", "--vae_path", dest="vae_path", type=str, default=None,
                   help="Optional pretrained VAE initialization (GenFirst-EAR trains from scratch by default).")
    p.add_argument("--disc-pretrained-ckpt", type=str, default=None)
    p.add_argument("--use-variational", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fixed-std", type=float, default=1.0)
    p.add_argument(
        "--loss-cfg-path",
        type=str,
        default=os.path.join(_THIS_DIR, "configs", "l1_lpips_gan_ear.yaml"),
    )

    # GenFirst two-phase schedule weights
    p.add_argument("--pz-weight", "--pz_weight", dest="pz_weight", type=float, default=1.0,
                   help="Prior NLL weight lambda_prior (1.0 in Phase 1, 0.25 in Phase 2).")
    p.add_argument("--ent-weight", "--ent_weight", dest="ent_weight", type=float, default=-1.0,
                   help="Posterior entropy weight lambda_ent (-1 defaults to --pz-weight).")

    # Optimization & schedule
    p.add_argument("--image-size", type=int, default=256, choices=[256, 512])
    p.add_argument("--downsample-size", type=int, default=16, choices=[8, 16])
    p.add_argument("--num-classes", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=500,
                   help="Absolute target epoch count (500 for Phase 1; 640 for Phase 2).")
    p.add_argument("--max-train-steps", type=int, default=0,
                   help="Optional absolute step cap (0 runs for --epochs).")
    p.add_argument("--max-train-samples", type=int, default=0,
                   help="Optional dataset subset cap for quick debugging (0 uses full dataset).")
    p.add_argument("--global-batch-size", type=int, default=512)
    p.add_argument("--model-learning-rate", type=float, default=1e-4)
    p.add_argument("--vae-learning-rate", type=float, default=1e-4)
    p.add_argument("--disc-learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--adam-epsilon", type=float, default=1e-8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-rate", "--ema_rate", dest="ema_rate", type=float, default=0.9999)
    p.add_argument("--disturb-latents", "--disturb_latents", dest="disturb_latents", type=str, default="none")
    p.add_argument("--lr-schedule", "--lr_schedule", dest="lr_schedule", type=str, default="constant",
                   choices=["constant", "cosine", "const_then_cosine"])
    p.add_argument("--warmup-epochs", "--warmup_epochs", dest="warmup_epochs", type=int, default=10)
    p.add_argument("--hold-epochs", "--hold_epochs", dest="hold_epochs", type=int, default=0)
    p.add_argument("--min-lr", "--min_lr", dest="min_lr", type=float, default=0.0)
    p.add_argument("--mixed-precision", type=str, default="bf16", choices=["none", "fp16", "bf16"])
    p.add_argument("--compile", dest="no_compile", action="store_false", help="Enable torch.compile on EAR prior.")
    p.add_argument("--no-compile", dest="no_compile", action="store_true", help="Disable torch.compile.")
    p.set_defaults(no_compile=False)

    # Runtime & logging
    p.add_argument("--global-seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=50000)
    p.add_argument("--save-epoch-every", type=int, default=20)
    p.add_argument("--report-to", type=str, default="none", choices=["wandb", "none"])
    p.add_argument("--wandb-project", type=str, default="genfirst-ear")
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("End-to-end EAR training requires CUDA GPUs.")

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if args.global_batch_size % world_size != 0:
        raise ValueError(
            f"--global-batch-size ({args.global_batch_size}) must be divisible by world_size ({world_size})."
        )

    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    np.random.seed(seed)

    exp_dir = os.path.join(args.output_dir, args.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        logger = create_logger(exp_dir)
        logger.info(f"Experiment directory: {exp_dir}")
        if args.report_to == "wandb":
            import wandb

            wandb.init(
                project=args.wandb_project,
                name=args.exp_name,
                dir=exp_dir,
                config=vars(args),
            )
    else:
        logger = create_logger(None)
    dist.barrier()

    ent_weight = args.ent_weight if args.ent_weight >= 0.0 else args.pz_weight
    logger.info(
        f"Rank={rank}/{world_size} | model={args.gpt_model} | vae={args.vae} | "
        f"pz_weight={args.pz_weight} | ent_weight={ent_weight} | bsz={args.global_batch_size}"
    )

    vae_cfg = VAE_MODEL_DICT[args.vae]
    vae_embed_dim = vae_cfg["embed_dim"]
    vae_patch_size = vae_cfg["vae_patch_size"]
    latent_size = args.image_size // args.downsample_size
    img_size = args.image_size // vae_patch_size
    dropout_p = 0.0 if args.drop_path_rate > 0.0 else args.dropout_p

    raw_model = EAR_models[args.gpt_model](
        vocab_size=args.vocab_size,
        block_size=latent_size ** 2,
        downsample_size=args.downsample_size,
        num_classes=args.num_classes,
        cls_token_num=args.cls_token_num,
        model_type=args.gpt_type,
        resid_dropout_p=dropout_p,
        ffn_dropout_p=dropout_p,
        drop_path_rate=args.drop_path_rate,
        token_dropout_p=args.token_dropout_p,
        nf_patch_size=args.nf_patch_size,
        nf_channels=args.nf_channels,
        nf_num_blocks=args.nf_num_blocks,
        nf_layers_per_block=[2] * args.nf_num_blocks,
        nf_k=args.nf_k,
        fact_out_dim=args.fact_out_dim,
        img_size=img_size,
        vae_embed_dim=vae_embed_dim,
        nf_num_heads=args.num_heads,
        nvp=args.nvp,
    ).to(device)
    logger.info(
        f"EAR trainable parameters: {sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6:.2f}M"
    )

    raw_vae = build_ear_vae(
        vae_name=args.vae,
        use_variational=args.use_variational,
        fixed_std=args.fixed_std,
        ckpt_path=args.vae_path,
    ).to(device)
    logger.info(
        f"VAE trainable parameters: {sum(p.numel() for p in raw_vae.parameters() if p.requires_grad) / 1e6:.2f}M"
    )

    loss_cfg = OmegaConf.load(args.loss_cfg_path)
    raw_loss_fn = ReconstructionLoss_Single_Stage(loss_cfg).to(device)
    if args.disc_pretrained_ckpt is not None:
        disc_sd = torch.load(args.disc_pretrained_ckpt, map_location="cpu", weights_only=False)
        if isinstance(disc_sd, dict) and "vae_disc" in disc_sd:
            disc_sd = disc_sd["vae_disc"]
        raw_loss_fn.discriminator.load_state_dict(_strip_orig_mod(disc_sd), strict=True)
        logger.info(f"Loaded pretrained discriminator from {args.disc_pretrained_ckpt}")

    scaled_model_lr = args.model_learning_rate * math.sqrt(args.global_batch_size / 512.0)
    optimizer = create_ar_optimizer(
        raw_model, args.weight_decay, scaled_model_lr, (args.beta1, args.beta2), logger
    )
    optimizer_vae = torch.optim.AdamW(
        raw_vae.parameters(),
        lr=args.vae_learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
        eps=args.adam_epsilon,
    )
    optimizer_loss_fn = torch.optim.AdamW(
        raw_loss_fn.parameters(),
        lr=args.disc_learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
        eps=args.adam_epsilon,
    )

    dataset_train = build_imagenet_dataset(args.data_path, args.image_size)
    if args.max_train_samples > 0:
        dataset_train = Subset(
            dataset_train, list(range(min(args.max_train_samples, len(dataset_train))))
        )
    sampler = DistributedSampler(
        dataset_train,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.global_seed,
    )
    loader = DataLoader(
        dataset_train,
        batch_size=args.global_batch_size // world_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    steps_per_epoch = max(1, len(loader))
    logger.info(
        f"Dataset size: {len(dataset_train):,} | bsz/gpu: {args.global_batch_size // world_size} "
        f"| steps/epoch: {steps_per_epoch:,}"
    )

    model_params = list(raw_model.parameters())
    vae_params = list(raw_vae.parameters())

    if args.gpt_ckpt:
        checkpoint = torch.load(args.gpt_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(_strip_orig_mod(checkpoint["model"]), strict=True)
        raw_vae.load_state_dict(_strip_orig_mod(checkpoint["vae"]), strict=True)
        raw_loss_fn.discriminator.load_state_dict(
            _strip_orig_mod(checkpoint["vae_disc"]), strict=True
        )

        ema_sd = _strip_orig_mod(checkpoint["model_ema"])
        model_ema_params = [ema_sd[name].to(device) for name, _ in raw_model.named_parameters()]
        vae_ema_sd = _strip_orig_mod(checkpoint["vae_ema"])
        vae_ema_params = [vae_ema_sd[name].to(device) for name, _ in raw_vae.named_parameters()]

        optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer_vae.load_state_dict(checkpoint["optimizer_vae"])
        optimizer_loss_fn.load_state_dict(checkpoint["optimizer_loss_fn"])

        train_steps = int(checkpoint.get("steps", 0))
        if "epoch" in checkpoint:
            start_epoch = int(checkpoint["epoch"])
        else:
            start_epoch = int(train_steps // max(1, len(dataset_train) // args.global_batch_size))
        del checkpoint
        logger.info(f"Resumed from {args.gpt_ckpt} at epoch={start_epoch}, steps={train_steps}")
    else:
        train_steps = 0
        start_epoch = 0
        model_ema_params = [p.detach().clone() for p in model_params]
        vae_ema_params = [p.detach().clone() for p in vae_params]

    compiled_or_raw = raw_model
    if not args.no_compile:
        logger.info("Compiling EAR prior with torch.compile...")
        compiled_or_raw = torch.compile(raw_model)

    model = DDP(compiled_or_raw, device_ids=[local_rank], find_unused_parameters=False)
    vae = DDP(raw_vae, device_ids=[local_rank], find_unused_parameters=False)
    vae_loss_fn = DDP(raw_loss_fn, device_ids=[local_rank], find_unused_parameters=False)
    model.train()
    vae.train()
    vae_loss_fn.train()

    ptdtype = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.mixed_precision]
    use_autocast = args.mixed_precision != "none"
    scaler = torch.amp.GradScaler("cuda", enabled=(args.mixed_precision == "fp16"))

    log_steps = 0
    running_gmm = 0.0
    running_rec = 0.0
    start_time = time.time()
    stop_early = False

    logger.info(f"Starting training from epoch {start_epoch} -> {args.epochs}...")
    for epoch in range(start_epoch, args.epochs):
        vae_lr = adjust_learning_rate(optimizer_vae, args.vae_learning_rate, epoch, args)
        disc_lr = adjust_learning_rate(optimizer_loss_fn, args.disc_learning_rate, epoch, args)
        model_lr = adjust_learning_rate(optimizer, scaled_model_lr, epoch, args)

        sampler.set_epoch(epoch)
        logger.info(
            f"=== Epoch {epoch + 1}/{args.epochs} (model_lr={model_lr:.2e}, vae_lr={vae_lr:.2e}) ==="
        )

        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 1) Joint Generator (VAE + EAR prior) forward & update
            optimizer.zero_grad(set_to_none=True)
            optimizer_vae.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=ptdtype, enabled=use_autocast):
                vae_imgs = imgs * 2.0 - 1.0
                posterior, z_ori, z, recon_image = vae(
                    vae_imgs, disturb_latents=args.disturb_latents
                )
                loss_gmm, gmm_stats = model(z, labels)
                extra_result_dict = {
                    "posterior": posterior,
                    "prior_loss": args.pz_weight * loss_gmm,
                    "pz_weight": args.pz_weight,
                    "ent_weight": ent_weight,
                }
                vae_loss, vae_loss_dict = vae_loss_fn(
                    vae_imgs, recon_image, extra_result_dict, train_steps, "generator"
                )

            if scaler.is_enabled():
                scaler.scale(vae_loss).backward()
                scaler.unscale_(optimizer)
                scaler.unscale_(optimizer_vae)
                grad_norm_vae = torch.nn.utils.clip_grad_norm_(vae.parameters(), args.max_grad_norm)
                grad_norm_model = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.step(optimizer_vae)
            else:
                vae_loss.backward()
                grad_norm_vae = torch.nn.utils.clip_grad_norm_(vae.parameters(), args.max_grad_norm)
                grad_norm_model = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer_vae.step()

            # 2) PatchGAN discriminator forward & update
            optimizer_loss_fn.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=ptdtype, enabled=use_autocast):
                d_loss, d_loss_dict = vae_loss_fn(
                    vae_imgs, recon_image.detach(), posterior, train_steps, "discriminator"
                )

            if scaler.is_enabled():
                scaler.scale(d_loss).backward()
                scaler.unscale_(optimizer_loss_fn)
                grad_norm_disc = torch.nn.utils.clip_grad_norm_(
                    vae_loss_fn.parameters(), args.max_grad_norm
                )
                scaler.step(optimizer_loss_fn)
                scaler.update()
            else:
                d_loss.backward()
                grad_norm_disc = torch.nn.utils.clip_grad_norm_(
                    vae_loss_fn.parameters(), args.max_grad_norm
                )
                optimizer_loss_fn.step()

            update_ema(vae_ema_params, vae_params, rate=args.ema_rate)
            update_ema(model_ema_params, model_params, rate=args.ema_rate)

            train_steps += 1
            log_steps += 1
            running_gmm += float(loss_gmm.detach().item())
            running_rec += float(vae_loss_dict["reconstruction_loss"].item())

            if rank == 0 and args.report_to == "wandb":
                import wandb

                wandb.log(
                    {
                        "prior/loss_gmm": loss_gmm.item(),
                        "prior/entropy_boi": gmm_stats["entropy_boi"].item(),
                        "prior/entropy_image": gmm_stats["entropy_image"].item(),
                        "vae_loss/total": vae_loss.item(),
                        "vae_loss/reconstruction_loss": vae_loss_dict["reconstruction_loss"].item(),
                        "vae_loss/perceptual_loss": vae_loss_dict["perceptual_loss"].item(),
                        "vae_loss/latent_entropy": vae_loss_dict["latent_entropy"].item(),
                        "vae_loss/weighted_gan_loss": vae_loss_dict["weighted_gan_loss"].item(),
                        "d_loss/total": d_loss.item(),
                        "d_loss/logits_real": d_loss_dict["logits_real"].item(),
                        "d_loss/logits_fake": d_loss_dict["logits_fake"].item(),
                        "latent/z_std": z_ori.std().item(),
                        "latent/post_var_mean": posterior.var.mean().item(),
                        "latent/post_mean_abs": posterior.mean.abs().mean().item(),
                        "grad_norm/model": float(grad_norm_model),
                        "grad_norm/vae": float(grad_norm_vae),
                        "grad_norm/disc": float(grad_norm_disc),
                        "lr/model": model_lr,
                        "lr/vae": vae_lr,
                        "lr/disc": disc_lr,
                        "epoch": epoch + 1,
                    },
                    step=train_steps,
                )

            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                elapsed = max(1e-6, time.time() - start_time)
                steps_per_sec = log_steps / elapsed
                metrics_t = torch.tensor(
                    [
                        running_gmm / log_steps,
                        running_rec / log_steps,
                        float(vae_loss_dict["perceptual_loss"].item()),
                        float(vae_loss_dict["latent_entropy"].item()),
                        float(d_loss.detach().item()),
                        float(z_ori.std().item()),
                        float(posterior.var.mean().item()),
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(metrics_t, op=dist.ReduceOp.AVG)
                m_gmm, m_rec, m_lpips, m_ent, m_disc, m_zstd, m_pvar = metrics_t.tolist()
                logger.info(
                    f"(step={train_steps:07d}) gmm={m_gmm:.4f} | l1={m_rec:.4f} | "
                    f"lpips={m_lpips:.4f} | H(q)={m_ent:.4f} | disc={m_disc:.4f} | "
                    f"z_std={m_zstd:.3f} | post_var={m_pvar:.4f} | {steps_per_sec:.2f} steps/s"
                )
                log_steps = 0
                running_gmm = 0.0
                running_rec = 0.0
                start_time = time.time()

            if args.ckpt_every > 0 and train_steps % args.ckpt_every == 0:
                if rank == 0:
                    step_ckpt = os.path.join(ckpt_dir, f"{train_steps:07d}.pt")
                    last_ckpt = os.path.join(ckpt_dir, "last.pt")
                    _save_checkpoint(
                        step_ckpt,
                        raw_model,
                        model_ema_params,
                        raw_vae,
                        vae_ema_params,
                        raw_loss_fn,
                        optimizer,
                        optimizer_vae,
                        optimizer_loss_fn,
                        train_steps,
                        epoch + 1,
                        args,
                    )
                    _save_checkpoint(
                        last_ckpt,
                        raw_model,
                        model_ema_params,
                        raw_vae,
                        vae_ema_params,
                        raw_loss_fn,
                        optimizer,
                        optimizer_vae,
                        optimizer_loss_fn,
                        train_steps,
                        epoch + 1,
                        args,
                    )
                    logger.info(f"Saved step checkpoint: {step_ckpt}")
                dist.barrier()

            if args.max_train_steps > 0 and train_steps >= args.max_train_steps:
                stop_early = True
                break

        completed_epoch = epoch + 1
        should_save_epoch = (
            (args.save_epoch_every > 0 and completed_epoch % args.save_epoch_every == 0)
            or completed_epoch == args.epochs
            or stop_early
        )
        if should_save_epoch:
            if rank == 0:
                last_ckpt = os.path.join(ckpt_dir, "last.pt")
                _save_checkpoint(
                    last_ckpt,
                    raw_model,
                    model_ema_params,
                    raw_vae,
                    vae_ema_params,
                    raw_loss_fn,
                    optimizer,
                    optimizer_vae,
                    optimizer_loss_fn,
                    train_steps,
                    completed_epoch,
                    args,
                )
                if not stop_early or completed_epoch == args.epochs:
                    ep_ckpt = os.path.join(ckpt_dir, f"epoch_{completed_epoch:03d}.pt")
                    _save_checkpoint(
                        ep_ckpt,
                        raw_model,
                        model_ema_params,
                        raw_vae,
                        vae_ema_params,
                        raw_loss_fn,
                        optimizer,
                        optimizer_vae,
                        optimizer_loss_fn,
                        train_steps,
                        completed_epoch,
                        args,
                    )
                    logger.info(f"Saved epoch checkpoint: {ep_ckpt}")
                else:
                    step_ckpt = os.path.join(ckpt_dir, f"{train_steps:07d}.pt")
                    _save_checkpoint(
                        step_ckpt,
                        raw_model,
                        model_ema_params,
                        raw_vae,
                        vae_ema_params,
                        raw_loss_fn,
                        optimizer,
                        optimizer_vae,
                        optimizer_loss_fn,
                        train_steps,
                        completed_epoch,
                        args,
                    )
                    logger.info(f"Saved final step checkpoint: {step_ckpt}")
            dist.barrier()

        if stop_early:
            break

    logger.info(f"Training complete at step={train_steps}!")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
