# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.

"""KL-VAE definitions for end-to-end EAR training and inference.

Shares the CompVis latent-diffusion ``AutoencoderKL`` implementation in the
repository root's ``models/autoencoder.py`` so checkpoints are directly
interchangeable with ``eval_recon.py --vae-arch f16d16``.
"""

import importlib.util
import os
import sys
from collections import OrderedDict

import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_root_autoencoder():
    mod_name = "_genfirst_root_autoencoder"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    ae_path = os.path.join(_REPO_ROOT, "models", "autoencoder.py")
    spec = importlib.util.spec_from_file_location(mod_name, ae_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_root_ae = _load_root_autoencoder()
AutoencoderKL = _root_ae.AutoencoderKL
DiagonalGaussianDistribution = _root_ae.DiagonalGaussianDistribution


VAE_MODEL_DICT = {
    "vae_f8d4": {
        "embed_dim": 4,
        "ch_mult": (1, 2, 4, 4),
        "vae_patch_size": 8,
        "decoder_attn_resolutions": (16,),
    },
    "f8d4": {
        "embed_dim": 4,
        "ch_mult": (1, 2, 4, 4),
        "vae_patch_size": 8,
        "decoder_attn_resolutions": (16,),
    },
    "vae_f8d8": {
        "embed_dim": 8,
        "ch_mult": (1, 2, 4, 4),
        "vae_patch_size": 8,
        "decoder_attn_resolutions": (),
    },
    "vae_f8d16": {
        "embed_dim": 16,
        "ch_mult": (1, 2, 4, 4),
        "vae_patch_size": 8,
        "decoder_attn_resolutions": (),
    },
    "vae_f16d16": {
        "embed_dim": 16,
        "ch_mult": (1, 1, 2, 2, 4),
        "vae_patch_size": 16,
        "decoder_attn_resolutions": (),
    },
    "f16d16": {
        "embed_dim": 16,
        "ch_mult": (1, 1, 2, 2, 4),
        "vae_patch_size": 16,
        "decoder_attn_resolutions": (),
    },
    "vae_f16d32": {
        "embed_dim": 32,
        "ch_mult": (1, 1, 2, 2, 4),
        "vae_patch_size": 16,
        "decoder_attn_resolutions": (),
    },
    "f16d32": {
        "embed_dim": 32,
        "ch_mult": (1, 1, 2, 2, 4),
        "vae_patch_size": 16,
        "decoder_attn_resolutions": (),
    },
}


def _strip_orig_mod(state_dict):
    out = OrderedDict()
    for k, v in state_dict.items():
        nk = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
        out[nk] = v
    return out


class EARAutoencoderKL(AutoencoderKL):
    """``AutoencoderKL`` with end-to-end training forward pass returning ``(posterior, z_ori, z, dec)``."""

    def __init__(
        self,
        embed_dim: int = 16,
        ch_mult=(1, 1, 2, 2, 4),
        use_variational: bool = True,
        fixed_std: float = 1.0,
        decoder_attn_resolutions=(),
        ckpt_path: str = None,
    ):
        super().__init__(
            embed_dim=embed_dim,
            ch_mult=ch_mult,
            use_variational=use_variational,
            fixed_std=fixed_std,
            decoder_attn_resolutions=decoder_attn_resolutions,
        )
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

    def init_from_ckpt(self, path: str):
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            if "vae" in raw:
                sd = raw["vae"]
            elif "model" in raw:
                sd = raw["model"]
            else:
                sd = raw
        else:
            sd = raw
        msg = self.load_state_dict(_strip_orig_mod(sd), strict=False)
        if msg.missing_keys or msg.unexpected_keys:
            print(
                f"[EARAutoencoderKL] Restored from {path} "
                f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})"
            )

    def forward_e2e(self, x: torch.Tensor, disturb_latents: str = "none"):
        posterior = self.encode(x)
        z = posterior.sample()
        z_ori = z.detach().clone()

        if disturb_latents == "linear":
            noise = torch.randn_like(z)
            ratio = torch.rand_like(z)
            z = z * ratio + noise * (1.0 - ratio)
        elif disturb_latents == "additive":
            z = z + torch.randn_like(z)
        elif disturb_latents == "slerp":
            noise = torch.randn_like(z)
            ratio = torch.rand_like(z)
            z = ratio * z + torch.sqrt(1.0 - ratio ** 2) * noise
        elif disturb_latents in ("none", False, None):
            pass
        else:
            raise ValueError(f"Unsupported disturb_latents mode: {disturb_latents}")

        dec = self.decode(z).sample
        return posterior, z_ori, z, dec

    def forward(self, x: torch.Tensor, disturb_latents: str = "none", return_recon: bool = True):
        if not return_recon:
            posterior = self.encode(x)
            z = posterior.sample()
            return posterior, z, None
        return self.forward_e2e(x, disturb_latents=disturb_latents)


def build_ear_vae(
    vae_name: str = "vae_f16d16",
    use_variational: bool = True,
    fixed_std: float = 1.0,
    ckpt_path: str = None,
) -> EARAutoencoderKL:
    if vae_name not in VAE_MODEL_DICT:
        raise ValueError(
            f"Unknown EAR VAE '{vae_name}'. Supported: {sorted(VAE_MODEL_DICT.keys())}"
        )
    cfg = VAE_MODEL_DICT[vae_name]
    return EARAutoencoderKL(
        embed_dim=cfg["embed_dim"],
        ch_mult=cfg["ch_mult"],
        use_variational=use_variational,
        fixed_std=fixed_std,
        decoder_attn_resolutions=cfg.get("decoder_attn_resolutions", ()),
        ckpt_path=ckpt_path,
    )


__all__ = [
    "DiagonalGaussianDistribution",
    "EARAutoencoderKL",
    "VAE_MODEL_DICT",
    "build_ear_vae",
]
