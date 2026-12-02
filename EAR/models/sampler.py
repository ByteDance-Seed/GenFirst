# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.

"""Autoregressive GMM sampler with likelihood-ratio importance resampling CFG."""

from types import SimpleNamespace
from typing import Optional

import torch


DEFAULT_GUIDED_CFG_KWARGS = dict(
    stage1_var_scale_c=0.9,
    stage1_var_probs_c=0.9,
    stage1_sample_num_c=4,
    stage1_top_k_c=-1,
    stage1_top_p_c=-1.0,
    stage1_var_scale_u=0.8,
    stage1_var_probs_u=0.9,
    stage1_sample_num_u=4,
    stage1_top_k_u=-1,
    stage1_top_p_u=-1.0,
    stage2_var_scale_c=1.1,
    stage2_var_probs_c=-0.55,
    stage2_var_scale_u=1.1,
    stage2_var_probs_u=-0.55,
    stage3_var_scale=0.9,
    var_scale=1.0,
)


def _resample_cfg_step(
    model,
    cond_logits: torch.Tensor,
    uncond_logits: torch.Tensor,
    cfg_scale: float,
    cfg_args,
):
    """Two-proposal importance resampling for continuous GMM classifier-free guidance."""
    cand_c = model.gmm_params_to_predictions(
        cond_logits,
        model.k,
        do_sample=True,
        var_scale=cfg_args.stage1_var_scale_c,
        var_probs=cfg_args.stage1_var_probs_c,
        weighted_sample=False,
        num_samples=int(cfg_args.stage1_sample_num_c),
        top_k=int(cfg_args.stage1_top_k_c),
        top_p=float(cfg_args.stage1_top_p_c),
    )
    cand_u = model.gmm_params_to_predictions(
        uncond_logits,
        model.k,
        do_sample=True,
        var_scale=cfg_args.stage1_var_scale_u,
        var_probs=cfg_args.stage1_var_probs_u,
        weighted_sample=False,
        num_samples=int(cfg_args.stage1_sample_num_u),
        top_k=int(cfg_args.stage1_top_k_u),
        top_p=float(cfg_args.stage1_top_p_u),
    )

    ll_c_on_c = model.compute_ll(
        cond_logits,
        cand_c,
        var_scale=cfg_args.stage2_var_scale_c,
        var_probs=cfg_args.stage2_var_probs_c,
    )
    ll_u_on_c = model.compute_ll(
        uncond_logits,
        cand_c,
        var_scale=cfg_args.stage2_var_scale_u,
        var_probs=cfg_args.stage2_var_probs_u,
    )
    log_w_c = (ll_c_on_c - ll_u_on_c) * cfg_scale

    ll_c_on_u = model.compute_ll(
        cond_logits,
        cand_u,
        var_scale=cfg_args.stage2_var_scale_c,
        var_probs=cfg_args.stage2_var_probs_c,
    )
    ll_u_on_u = model.compute_ll(
        uncond_logits,
        cand_u,
        var_scale=cfg_args.stage2_var_scale_u,
        var_probs=cfg_args.stage2_var_probs_u,
    )
    log_w_u = (ll_c_on_u - ll_u_on_u) * (cfg_scale + 1.0)

    candidates = torch.cat([cand_c.permute(0, 2, 1), cand_u.permute(0, 2, 1)], dim=-1)
    weights = torch.cat([log_w_c.unsqueeze(1), log_w_u.unsqueeze(1)], dim=-1)
    selected = torch.distributions.Categorical(
        logits=weights * cfg_args.stage3_var_scale, validate_args=False
    ).sample()
    gather_idx = selected.unsqueeze(1).expand(-1, model.fact_out_dim, 1)
    return torch.gather(candidates, dim=2, index=gather_idx).permute(0, 2, 1)


def prefill(
    model,
    cond_idx: torch.Tensor,
    input_pos: torch.Tensor,
    cfg_scale: float,
    cfg_args,
    amp_dtype: torch.dtype,
    use_amp: bool,
):
    with torch.autocast(device_type=cond_idx.device.type, dtype=amp_dtype, enabled=use_amp):
        logits, _ = model.forward_sample(None, cond_idx, input_pos)
    if cfg_scale > 0.0:
        logits = logits[:, -1:]
        cond_logits, uncond_logits = torch.split(logits, len(logits) // 2, dim=0)
        return _resample_cfg_step(model, cond_logits, uncond_logits, cfg_scale, cfg_args)

    return model.gmm_params_to_predictions(
        logits,
        model.k,
        do_sample=True,
        var_scale=cfg_args.var_scale,
        weighted_sample=False,
        num_samples=1,
    )[:, -1:]


def decode_one_token(
    model,
    x: torch.Tensor,
    input_pos: torch.Tensor,
    cfg_scale: float,
    cfg_flag: bool,
    cfg_args,
    amp_dtype: torch.dtype,
    use_amp: bool,
):
    assert input_pos.shape[-1] == 1
    active_cfg = cfg_scale if cfg_flag else 0.0
    if cfg_scale > 0.0:
        x_combined = torch.cat([x, x], dim=0)
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model.forward_sample(x_combined, cond_idx=None, input_pos=input_pos)
        cond_logits, uncond_logits = torch.split(logits, len(logits) // 2, dim=0)
        if active_cfg > 0.0:
            return _resample_cfg_step(
                model, cond_logits, uncond_logits, active_cfg, cfg_args
            )
        return model.gmm_params_to_predictions(
            cond_logits,
            model.k,
            do_sample=True,
            var_scale=cfg_args.var_scale,
            weighted_sample=False,
            num_samples=1,
        )

    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        logits, _ = model.forward_sample(x, cond_idx=None, input_pos=input_pos)
    return model.gmm_params_to_predictions(
        logits,
        model.k,
        do_sample=True,
        var_scale=cfg_args.var_scale,
        weighted_sample=False,
        num_samples=1,
    )


def decode_n_tokens(
    model,
    cur_token: torch.Tensor,
    input_pos: torch.Tensor,
    num_decode_steps: int,
    cfg_scale: float,
    cfg_interval: float,
    cfg_args,
    amp_dtype: torch.dtype,
    use_amp: bool,
):
    new_tokens = []
    cfg_flag = True
    for i in range(num_decode_steps):
        if cfg_interval > -1 and i > cfg_interval:
            cfg_flag = False
        next_token = decode_one_token(
            model,
            cur_token,
            input_pos,
            cfg_scale,
            cfg_flag,
            cfg_args,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        input_pos += 1
        new_tokens.append(next_token.clone())
        cur_token = next_token
    return new_tokens


@torch.no_grad()
def generate_ear(
    model,
    cond: torch.Tensor,
    num_tokens: int,
    emb_masks: Optional[torch.Tensor] = None,
    cfg_scale: float = 1.5,
    cfg_interval: float = -1,
    precision: str = "bf16",
    args=None,
) -> torch.Tensor:
    """Autoregressively sample ``num_tokens`` continuous latent tokens for ``cond``."""
    if args is None:
        cfg_args = SimpleNamespace(**DEFAULT_GUIDED_CFG_KWARGS)
    else:
        merged = dict(DEFAULT_GUIDED_CFG_KWARGS)
        for k in merged:
            if hasattr(args, k):
                merged[k] = getattr(args, k)
        cfg_args = SimpleNamespace(**merged)

    if model.model_type == "c2i":
        if cfg_scale > 0.0:
            cond_null = torch.full_like(cond, model.num_classes)
            cond_combined = torch.cat([cond, cond_null], dim=0)
        else:
            cond_combined = cond
        prefix_len = model.cls_token_num
    elif model.model_type == "t2i":
        if cfg_scale > 0.0:
            cond_null = torch.zeros_like(cond) + model.cls_embedding.uncond_embedding
            cond_combined = torch.cat([cond, cond_null], dim=0)
        else:
            cond_combined = cond
        prefix_len = cond.shape[1]
    else:
        raise ValueError(f"Unsupported model_type: {model.model_type}")

    max_seq_length = prefix_len + num_tokens + 1
    max_batch_size = cond.shape[0]
    device = cond.device

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "none": torch.float32,
    }
    amp_dtype = dtype_map[precision] if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and precision != "none"

    with torch.device(device):
        max_batch_size_cfg = max_batch_size * 2 if cfg_scale > 0.0 else max_batch_size
        model.setup_caches(
            max_batch_size=max_batch_size_cfg,
            max_seq_length=max_seq_length,
            dtype=amp_dtype,
        )

    if emb_masks is not None:
        assert emb_masks.shape == (max_batch_size, prefix_len)
        if cfg_scale > 0.0:
            model.causal_mask[:, :, :prefix_len] *= torch.cat(
                [emb_masks, emb_masks], dim=0
            ).unsqueeze(1)
        else:
            model.causal_mask[:, :, :prefix_len] *= emb_masks.unsqueeze(1)
        eye = torch.eye(
            model.causal_mask.size(1), model.causal_mask.size(2), device=device, dtype=torch.bool
        )
        model.causal_mask |= eye

    out_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    seq = torch.empty(
        (max_batch_size, num_tokens, model.in_proj[0].in_features),
        dtype=out_dtype,
        device=device,
    )

    input_pos = torch.arange(0, prefix_len, device=device)
    first_token = prefill(
        model,
        cond_combined,
        input_pos,
        cfg_scale,
        cfg_args,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
    )[:, -1:]
    seq[:, 0:1] = first_token

    if num_tokens > 1:
        decode_pos = torch.tensor([prefix_len], device=device, dtype=torch.int)
        rem_tokens = decode_n_tokens(
            model,
            first_token,
            decode_pos,
            num_tokens - 1,
            cfg_scale,
            cfg_interval,
            cfg_args,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        seq[:, 1:] = torch.cat(rem_tokens, dim=1)

    return seq
