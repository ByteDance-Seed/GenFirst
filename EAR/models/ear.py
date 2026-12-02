# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the MIT license in LICENSE.
#
# Causal Transformer backbone and 2D RoPE adapted from:
#   LlamaGen (https://github.com/FoundationVision/LlamaGen, MIT License)
#   gpt-fast (https://github.com/pytorch-labs/gpt-fast, BSD-3-Clause License)

"""Continuous Autoregressive Transformer with Gaussian Mixture Model (GMM) head for GenFirst-EAR."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.distributions as D
import torch.nn as nn
from torch.nn import functional as F


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


class DropPath(nn.Module):
    """Stochastic depth per sample (when applied in residual main paths)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class LatentTokenBridge(nn.Module):
    """Reshapes 2D continuous VAE latents ``(B, C, H, W)`` <-> token sequences ``(B, H*W, C)``.

    Maintains a per-token scale buffer ``var`` (initialized to ones) so checkpoints
    trained with the continuous token bridge load with ``strict=True``.
    """

    var: torch.Tensor

    def __init__(self, in_channels: int, img_size: int, patch_size: int = 1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.in_channels = in_channels
        self.register_buffer(
            "var", torch.ones(self.num_patches, in_channels * patch_size ** 2)
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        u = F.unfold(x, self.patch_size, stride=self.patch_size)
        return u.transpose(1, 2)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        u = x.transpose(1, 2)
        return F.fold(
            u,
            (self.img_size, self.img_size),
            self.patch_size,
            stride=self.patch_size,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.patchify(x)
        zero = torch.zeros((), device=x.device, dtype=x.dtype)
        return tokens, zero, zero

    def reverse(self, tokens: torch.Tensor) -> torch.Tensor:
        scaled = tokens * self.var.to(device=tokens.device, dtype=tokens.dtype).sqrt()
        return self.unpatchify(scaled)


@dataclass
class ModelArgs:
    dim: int = 1024
    n_layer: int = 24
    n_head: int = 16
    n_kv_head: Optional[int] = None
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float] = None
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    initializer_range: float = 0.02

    token_dropout_p: float = 0.1
    attn_dropout_p: float = 0.0
    resid_dropout_p: float = 0.1
    ffn_dropout_p: float = 0.1
    drop_path_rate: float = 0.0

    num_classes: int = 1000
    caption_dim: int = 2048
    class_dropout_prob: float = 0.1
    model_type: str = "c2i"

    vocab_size: int = 16384
    cls_token_num: int = 64
    block_size: int = 256
    downsample_size: int = 16
    max_batch_size: int = 32
    max_seq_len: int = 2048

    img_size: int = 16
    vae_embed_dim: int = 16

    nf_patch_size: int = 16
    nf_channels: int = 768
    nf_num_blocks: int = 6
    nf_layers_per_block: List[int] = field(default_factory=list)
    nf_k: int = 64
    nf_num_heads: int = 16
    fact_out_dim: int = 16
    nvp: bool = True


class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations with classifier-free guidance dropout."""

    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float):
        super().__init__()
        use_cfg_embedding = int(dropout_prob > 0)
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels: torch.Tensor, force_drop_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        return torch.where(drop_ids, self.num_classes, labels)

    def forward(
        self,
        labels: torch.Tensor,
        train: bool,
        force_drop_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels).unsqueeze(1)


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class CaptionEmbedder(nn.Module):
    """Embeds text features into vector representations with classifier-free guidance dropout."""

    def __init__(self, in_channels: int, hidden_size: int, uncond_prob: float, token_num: int = 120):
        super().__init__()
        self.cap_proj = MLP(
            in_features=in_channels,
            hidden_features=hidden_size,
            out_features=hidden_size,
        )
        self.register_buffer(
            "uncond_embedding",
            torch.randn(token_num, in_channels) / (in_channels ** 0.5),
        )
        self.uncond_prob = uncond_prob

    def token_drop(self, caption: torch.Tensor, force_drop_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if force_drop_ids is None:
            drop_ids = torch.rand(caption.shape[0], device=caption.device) < self.uncond_prob
        else:
            drop_ids = force_drop_ids == 1
        return torch.where(drop_ids[:, None, None], self.uncond_embedding, caption)

    def forward(
        self,
        caption: torch.Tensor,
        train: bool,
        force_drop_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        use_dropout = self.uncond_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            caption = self.token_drop(caption, force_drop_ids)
        return self.cap_proj(caption)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()).type_as(x) * self.weight


class FeedForward(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        hidden_dim = int(2 * (4 * config.dim) / 3)
        if config.ffn_dim_multiplier is not None:
            hidden_dim = int(config.ffn_dim_multiplier * hidden_dim)
        hidden_dim = find_multiple(hidden_dim, config.multiple_of)

        self.w1 = nn.Linear(config.dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(config.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, config.dim, bias=False)
        self.ffn_dropout = nn.Dropout(config.ffn_dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn_dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class KVCache(nn.Module):
    def __init__(self, max_batch_size: int, max_seq_length: int, n_head: int, head_dim: int, dtype: torch.dtype):
        super().__init__()
        cache_shape = (max_batch_size, n_head, max_seq_length, head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=dtype))

    def update(self, input_pos: torch.Tensor, k_val: torch.Tensor, v_val: torch.Tensor):
        assert input_pos.shape[0] == k_val.shape[2]
        k_out = self.k_cache
        v_out = self.v_cache
        k_out[:, :, input_pos] = k_val.to(k_out.dtype)
        v_out[:, :, input_pos] = v_val.to(v_out.dtype)
        return k_out, v_out


class Attention(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert config.dim % config.n_head == 0
        self.dim = config.dim
        self.head_dim = config.dim // config.n_head
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head if config.n_kv_head is not None else config.n_head
        total_kv_dim = (self.n_head + 2 * self.n_kv_head) * self.head_dim

        self.wqkv = nn.Linear(config.dim, total_kv_dim, bias=False)
        self.wo = nn.Linear(config.dim, config.dim, bias=False)
        self.kv_cache = None

        self.attn_dropout_p = config.attn_dropout_p
        self.resid_dropout = nn.Dropout(config.resid_dropout_p)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor = None,
        input_pos: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        kv_size = self.n_kv_head * self.head_dim
        xq, xk, xv = self.wqkv(x).split([self.dim, kv_size, kv_size], dim=-1)

        xq = xq.view(bsz, seqlen, self.n_head, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_head, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_head, self.head_dim)

        xq = apply_rotary_emb(xq, freqs_cis)
        xk = apply_rotary_emb(xk, freqs_cis)

        xq, xk, xv = map(lambda t: t.transpose(1, 2), (xq, xk, xv))

        if self.kv_cache is not None:
            keys, values = self.kv_cache.update(input_pos, xk, xv)
        else:
            keys, values = xk, xv
        keys = keys.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
        values = values.repeat_interleave(self.n_head // self.n_kv_head, dim=1)

        output = F.scaled_dot_product_attention(
            xq,
            keys,
            values,
            attn_mask=mask,
            is_causal=True if mask is None else False,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
        return self.resid_dropout(self.wo(output))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelArgs, drop_path: float):
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.attention_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = x + self.drop_path(
            self.attention(self.attention_norm(x), freqs_cis, start_pos, mask)
        )
        return h + self.drop_path(self.feed_forward(self.ffn_norm(h)))


class Transformer(nn.Module):
    """Causal continuous autoregressive Transformer with GMM density head."""

    def __init__(self, config: ModelArgs, **unused_kwargs):
        super().__init__()
        self.config = config
        self.n_layer = config.n_layer
        self.block_size = config.block_size
        self.num_classes = config.num_classes
        self.model_type = config.model_type
        self.cls_token_num = config.cls_token_num
        self.fact_out_dim = config.fact_out_dim

        if self.model_type == "c2i":
            self.cls_embedding = LabelEmbedder(
                config.num_classes, config.dim, config.class_dropout_prob
            )
        elif self.model_type == "t2i":
            self.cls_embedding = CaptionEmbedder(
                config.caption_dim, config.dim, config.class_dropout_prob
            )
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        self.tok_dropout = nn.Dropout(config.token_dropout_p)
        self.in_proj = nn.Sequential(
            nn.Linear(self.fact_out_dim, config.dim, bias=True),
            nn.GELU(),
            nn.Linear(config.dim, config.dim),
            nn.LayerNorm(config.dim),
        )

        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, config.n_layer)]
        self.layers = nn.ModuleList(
            [TransformerBlock(config, dpr[layer_id]) for layer_id in range(config.n_layer)]
        )

        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.k = config.nf_k
        self.output = nn.Linear(
            config.dim, self.fact_out_dim * self.k * 2 + self.k, bias=False
        )

        grid_size = int(self.block_size ** 0.5)
        self.downsample_size = config.downsample_size
        assert grid_size * grid_size == self.block_size
        self.freqs_cis = precompute_freqs_cis_2d(
            grid_size,
            self.config.dim // self.config.n_head,
            self.config.rope_base,
            self.cls_token_num,
        )

        self.max_batch_size = -1
        self.max_seq_length = -1

        self.second_patch_size = config.downsample_size // config.nf_patch_size
        assert config.downsample_size % config.nf_patch_size == 0

        self.nf_model = LatentTokenBridge(
            in_channels=config.vae_embed_dim,
            img_size=config.img_size,
            patch_size=1,
        )

    def nf_to_ar(self, x: torch.Tensor) -> torch.Tensor:
        bsz, s, c = x.shape
        p = self.second_patch_size
        h = w = int(s ** 0.5)
        h_, w_ = h // p, w // p
        x = x.reshape(bsz, h_, p, w_, p, c)
        x = torch.einsum("nhpwqc->nhwcpq", x)
        return x.reshape(bsz, h_ * w_, c * p ** 2)

    def ar_to_nf(self, x: torch.Tensor) -> torch.Tensor:
        bsz, s, _ = x.shape
        p = self.second_patch_size
        h_ = w_ = int(s ** 0.5)
        x = x.reshape(bsz, h_, w_, -1, p, p)
        x = torch.einsum("nhwcpq->nhpwqc", x)
        return x.reshape(bsz, h_ * p * w_ * p, -1)

    def remove_kvcache(self):
        for layer in self.layers:
            layer.attention.kv_cache = None

    def setup_caches(self, max_batch_size: int, max_seq_length: int, dtype: torch.dtype):
        head_dim = self.config.dim // self.config.n_head
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size
        for layer in self.layers:
            layer.attention.kv_cache = KVCache(
                max_batch_size, max_seq_length, self.config.n_head, head_dim, dtype
            )

        causal_mask = torch.tril(
            torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool)
        )
        self.causal_mask = causal_mask.unsqueeze(0).repeat(self.max_batch_size, 1, 1)
        grid_size = int(self.config.block_size ** 0.5)
        self.freqs_cis = precompute_freqs_cis_2d(
            grid_size,
            self.config.dim // self.config.n_head,
            self.config.rope_base,
            self.cls_token_num,
        )

    def forward(self, idx: torch.Tensor, cond_idx: torch.Tensor):
        """Training forward pass returning ``(loss_gmm, stats_dict)``."""
        cond_embeddings = self.cls_embedding(cond_idx, train=self.training).repeat(
            1, self.cls_token_num, 1
        )
        nf_tokens, _, _ = self.nf_model(idx)
        targets = self.nf_to_ar(nf_tokens)

        visual_tokens = self.in_proj(targets[:, :-1])
        token_embeddings = torch.cat((cond_embeddings, visual_tokens), dim=1)
        h = self.tok_dropout(token_embeddings)

        self.freqs_cis = self.freqs_cis.to(h.device)
        freqs_cis = self.freqs_cis[: token_embeddings.shape[1]]

        for layer in self.layers:
            h = layer(h, freqs_cis)

        h = self.norm(h)
        logits = self.output(h[:, self.cls_token_num - 1 :]).float()

        means, variances, weights = self.gmm_split_params(
            gmm_params=logits, k=self.k, d=self.fact_out_dim, var_scale=1.0
        )
        probs = F.softmax(weights, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        max_weight, _ = probs.max(dim=-1)

        log_probs = self.compute_gmm_log_probs(means, variances, weights, targets)
        num_subpixels = idx[0].numel()
        loss = (-log_probs.sum(dim=-1) / num_subpixels).mean()

        stats = {
            "entropy_boi": entropy[:, 0].mean().detach(),
            "entropy_image": entropy[:, 1:].mean().detach(),
            "max_weight_boi": max_weight[:, 0].mean().detach(),
            "max_weight_image": max_weight[:, 1:].mean().detach(),
            "gmm_mean_mean": means.mean().detach(),
            "gmm_var_mean": variances.mean().detach(),
            "gmm_mean_min": means.min().detach(),
            "gmm_mean_max": means.max().detach(),
            "gmm_var_min": variances.min().detach(),
            "gmm_var_max": variances.max().detach(),
        }
        return loss, stats

    def forward_sample(
        self,
        idx: Optional[torch.Tensor],
        cond_idx: Optional[torch.Tensor],
        input_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        """Autoregressive inference step with KV cache."""
        if cond_idx is not None:
            token_embeddings = self.cls_embedding(cond_idx, train=self.training).repeat(
                1, self.cls_token_num, 1
            )
        else:
            token_embeddings = self.in_proj(idx)

        bs = token_embeddings.shape[0]
        if self.causal_mask.device != token_embeddings.device:
            self.causal_mask = self.causal_mask.to(token_embeddings.device)
        if self.freqs_cis.device != token_embeddings.device:
            self.freqs_cis = self.freqs_cis.to(token_embeddings.device)

        mask = self.causal_mask[:bs, None, input_pos]
        h = self.tok_dropout(token_embeddings)
        freqs_cis = self.freqs_cis[input_pos]

        for layer in self.layers:
            h = layer(h, freqs_cis, input_pos, mask)

        h = self.norm(h)
        logits = self.output(h).float()
        return logits, None

    def gmm_split_params(
        self, gmm_params: torch.Tensor, k: int, d: int, var_scale: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, num_tokens, _ = gmm_params.shape
        means = gmm_params[..., : k * d].reshape(batch_size, num_tokens, k, d)
        variances = gmm_params[..., k * d : 2 * k * d].reshape(
            batch_size, num_tokens, k, d
        )
        variances = torch.clamp(F.softplus(variances), min=1e-5) * var_scale
        weights = gmm_params[..., 2 * k * d :]
        return means, variances, weights

    def compute_gmm_log_probs(
        self,
        means: torch.Tensor,
        variances: torch.Tensor,
        weights: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        assert means.shape[-1] == targets.shape[-1]
        mixture = D.Categorical(logits=weights, validate_args=False)
        components = D.Independent(
            D.Normal(means, torch.sqrt(variances), validate_args=False),
            1,
            validate_args=False,
        )
        gmm = D.MixtureSameFamily(mixture, components, validate_args=False)
        return gmm.log_prob(targets)

    def compute_ll(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        var_scale: float,
        var_probs: float = 1.0,
    ) -> torch.Tensor:
        means, variances, weights = self.gmm_split_params(
            gmm_params=logits, k=self.k, d=targets.shape[-1], var_scale=var_scale
        )
        assert means.shape[-1] == targets.shape[-1]
        mixture = D.Categorical(logits=weights * var_probs, validate_args=False)
        components = D.Independent(
            D.Normal(means, torch.sqrt(variances), validate_args=False),
            1,
            validate_args=False,
        )
        gmm = D.MixtureSameFamily(mixture, components, validate_args=False)
        return gmm.log_prob(targets)

    def gmm_predict(self, means: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bnkd,bnk->bnd", means, weights.softmax(-1))

    def gmm_sample_weighted(
        self, means: torch.Tensor, variances: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        samples = D.Normal(means, torch.sqrt(variances), validate_args=False).sample()
        probs = weights.softmax(-1)
        return (samples * probs.unsqueeze(-1)).sum(-2)

    def gmm_sample(
        self, means: torch.Tensor, variances: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        batch_size, num_tokens, k, d = means.shape
        weights_flat = weights.view(-1, k)
        component_indices = D.Categorical(logits=weights_flat, validate_args=False).sample()

        means_flat = means.view(-1, k, d)
        variances_flat = variances.view(-1, k, d)
        row_idx = torch.arange(means_flat.size(0), device=means.device)
        means_selected = means_flat[row_idx, component_indices]
        variances_selected = variances_flat[row_idx, component_indices]

        samples_flat = D.Normal(
            means_selected, torch.sqrt(variances_selected), validate_args=False
        ).sample()
        return samples_flat.view(batch_size, num_tokens, d)

    def _top_k_logits(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 0:
            return logits
        k_th_vals, _ = torch.topk(logits, k, dim=-1)
        k_th_val = k_th_vals[:, -1].unsqueeze(-1)
        return logits.masked_fill(logits < k_th_val, -100.0)

    def _top_p_logits(self, logits: torch.Tensor, p: float) -> torch.Tensor:
        if p <= 0.0 or p >= 1.0:
            return logits
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = False
        indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
        indices_to_remove.scatter_(-1, sorted_indices, sorted_indices_to_remove)
        return logits.masked_fill(indices_to_remove, -100.0)

    def gmm_sample_num(
        self,
        means: torch.Tensor,
        variances: torch.Tensor,
        weights: torch.Tensor,
        num_samples: int = 4,
        var_probs: float = 1.0,
        top_k: int = -1,
        top_p: float = -1.0,
    ) -> torch.Tensor:
        batch_size, num_tokens, k, d = means.shape
        weights_flat = weights.view(-1, k)
        if top_k > 0:
            weights_flat = self._top_k_logits(weights_flat, top_k)
        if top_p > 0.0:
            weights_flat = self._top_p_logits(weights_flat, top_p)

        mixture_dist = D.Categorical(logits=weights_flat * var_probs, validate_args=False)
        component_indices = mixture_dist.sample(sample_shape=(num_samples,)).permute(1, 0)

        means_expanded = means.view(-1, k, d).unsqueeze(1).expand(-1, num_samples, -1, -1)
        variances_expanded = variances.view(-1, k, d).unsqueeze(1).expand(-1, num_samples, -1, -1)

        gather_idx = component_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, d)
        means_selected = torch.gather(means_expanded, 2, gather_idx).squeeze(2)
        variances_selected = torch.gather(variances_expanded, 2, gather_idx).squeeze(2)

        samples_flat = D.Normal(
            means_selected, torch.sqrt(variances_selected), validate_args=False
        ).sample()
        return samples_flat.view(batch_size, num_samples * num_tokens, d)

    def gmm_params_to_predictions(
        self,
        params: torch.Tensor,
        k: int,
        do_sample: bool = False,
        var_scale: float = 1.0,
        var_probs: float = 1.0,
        weighted_sample: bool = False,
        num_samples: int = 1,
        top_k: int = -1,
        top_p: float = -1.0,
    ) -> torch.Tensor:
        d = (params.shape[-1] - k) // k // 2
        assert 2 * k * d + k == params.shape[-1], (
            f"Invalid GMM params shape {params.shape} for k={k}"
        )
        means, variances, weights = self.gmm_split_params(params, k, d, var_scale=var_scale)
        if do_sample:
            if weighted_sample:
                return self.gmm_sample_weighted(means, variances, weights)
            if num_samples == 1:
                return self.gmm_sample(means, variances, weights)
            return self.gmm_sample_num(
                means,
                variances,
                weights,
                num_samples=num_samples,
                var_probs=var_probs,
                top_k=top_k,
                top_p=top_p,
            )
        return self.gmm_predict(means, weights)


def precompute_freqs_cis_2d(
    grid_size: int, n_elem: int, base: float = 10000.0, cls_token_num: int = 64
) -> torch.Tensor:
    half_dim = n_elem // 2
    freqs = 1.0 / (
        base ** (torch.arange(0, half_dim, 2)[: (half_dim // 2)].float() / half_dim)
    )
    t = torch.arange(grid_size, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_grid = torch.cat(
        [
            freqs[:, None, :].expand(-1, grid_size, -1),
            freqs[None, :, :].expand(grid_size, -1, -1),
        ],
        dim=-1,
    )
    cache_grid = torch.stack([torch.cos(freqs_grid), torch.sin(freqs_grid)], dim=-1)
    cache = cache_grid.flatten(0, 1)
    return torch.cat([torch.zeros(cls_token_num, n_elem // 2, 2), cache], dim=0)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        dim=-1,
    )
    return x_out.flatten(3).type_as(x)


def EAR_B(**kwargs) -> Transformer:
    return Transformer(ModelArgs(n_layer=12, n_head=12, dim=768, **kwargs))


def EAR_L(**kwargs) -> Transformer:
    return Transformer(ModelArgs(n_layer=24, n_head=16, dim=1024, **kwargs))


def EAR_XL(**kwargs) -> Transformer:
    return Transformer(ModelArgs(n_layer=36, n_head=20, dim=1280, **kwargs))


def EAR_XXL(**kwargs) -> Transformer:
    return Transformer(ModelArgs(n_layer=48, n_head=24, dim=1536, **kwargs))


EAR_models = {
    "EAR-B": EAR_B,
    "EAR-L": EAR_L,
    "EAR-XL": EAR_XL,
    "EAR-XXL": EAR_XXL,
    # Checkpoint compatibility aliases (`args.gpt_model` in saved checkpoints)
    "GPT-B": EAR_B,
    "GPT-L": EAR_L,
    "GPT-XL": EAR_XL,
    "GPT-XXL": EAR_XXL,
}

GPT_models = EAR_models
