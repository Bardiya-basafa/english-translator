"""Encoder-decoder Transformer written from scratch.

Pre-LayerNorm blocks, sinusoidal positions, one embedding matrix shared by the
encoder input, decoder input and the output projection, and an incremental
(KV-cached) decoding path used by greedy and beam search.

Mask convention everywhere: boolean, True = "may attend".
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

Cache = Dict[str, object]


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention (self or cross).

    * self-attention:  forward(x, mask=...)
    * cross-attention: forward(x, memory=enc_out, mask=...)
    * incremental decoding: pass a per-layer `cache` dict. For self-attention
      the new keys/values are appended to the cache; for cross-attention the
      projected encoder keys/values are computed once and reused.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, fused: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.fused = fused
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        cache: Optional[Dict[str, torch.Tensor]] = None,
        need_weights: bool = False,
    ):
        b, tq, _ = x.shape
        q = self._split(self.q_proj(x))

        if memory is not None:  # cross-attention
            if cache is not None and "k" in cache:
                k, v = cache["k"], cache["v"]
            else:
                k = self._split(self.k_proj(memory))
                v = self._split(self.v_proj(memory))
                if cache is not None:
                    cache["k"], cache["v"] = k, v
        else:  # self-attention
            k = self._split(self.k_proj(x))
            v = self._split(self.v_proj(x))
            if cache is not None:
                if "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v

        weights = None
        if self.fused and not need_weights:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if mask is not None:
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(F.dropout(weights, self.dropout, self.training), v)

        out = out.transpose(1, 2).reshape(b, tq, self.d_model)
        out = self.out_proj(out)
        return (out, weights) if need_weights else out


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, act_dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act_dropout = act_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.dropout(x, self.act_dropout, self.training)
        return self.fc2(x)


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout, cfg.fused_attention)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.act_dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.drop(self.self_attn(self.norm1(x), mask=mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout, cfg.fused_attention)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout, cfg.fused_attention)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.act_dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: Optional[torch.Tensor],
        cross_mask: Optional[torch.Tensor],
        cache: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        self_cache = cache["self"] if cache is not None else None
        cross_cache = cache["cross"] if cache is not None else None
        x = x + self.drop(self.self_attn(self.norm1(x), mask=self_mask, cache=self_cache))
        x = x + self.drop(self.cross_attn(self.norm2(x), memory=memory, mask=cross_mask, cache=cross_cache))
        x = x + self.drop(self.ff(self.norm3(x)))
        return x


def sinusoidal_table(n_positions: int, d_model: int) -> torch.Tensor:
    position = torch.arange(n_positions, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    table = torch.zeros(n_positions, d_model)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)
    return table


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.pad_id = cfg.pad_id
        self.bos_id = cfg.bos_id
        self.eos_id = cfg.eos_id
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.embed_scale = math.sqrt(cfg.d_model)
        self.register_buffer("pos_table", sinusoidal_table(cfg.max_positions, cfg.d_model), persistent=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.enc_layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.enc_layers)])
        self.enc_norm = nn.LayerNorm(cfg.d_model)
        self.dec_layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.dec_layers)])
        self.dec_norm = nn.LayerNorm(cfg.d_model)
        # Output projection is a real nn.Linear (so dynamic quantisation can
        # pick it up) whose weight is the shared embedding matrix.
        self.out_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._reset_parameters()
        self.out_proj.weight = self.embed.weight

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[self.cfg.pad_id].zero_()

    def _embed(self, tokens: torch.Tensor, offset: int = 0) -> torch.Tensor:
        t = tokens.size(1)
        if offset + t > self.pos_table.size(0):
            raise ValueError(
                f"sequence length {offset + t} exceeds max_positions={self.pos_table.size(0)}"
            )
        x = self.embed(tokens) * self.embed_scale
        x = x + self.pos_table[offset : offset + t].to(x.dtype)
        return self.drop(x)

    def encode(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """src: (B, S) -> memory (B, S, D), src_mask (B, 1, 1, S)."""
        src_mask = (src != self.pad_id)[:, None, None, :]
        x = self._embed(src)
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return self.enc_norm(x), src_mask

    def init_cache(self) -> Cache:
        return {"pos": 0, "layers": [{"self": {}, "cross": {}} for _ in self.dec_layers]}

    @staticmethod
    def reorder_cache(cache: Cache, index: torch.Tensor) -> None:
        """Re-index the self-attention cache along the batch axis (beam search).

        The cross-attention cache is left alone: beams are only ever permuted
        within one source sentence, and all beams of a sentence share the same
        encoder keys/values.
        """
        for layer in cache["layers"]:
            self_cache = layer["self"]
            if "k" in self_cache:
                self_cache["k"] = self_cache["k"].index_select(0, index)
                self_cache["v"] = self_cache["v"].index_select(0, index)

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        cache: Optional[Cache] = None,
    ) -> torch.Tensor:
        """Returns logits (B, T, V).

        Without a cache, `tgt_in` is the full prefix and a causal mask is used.
        With a cache, `tgt_in` holds only the new token(s); earlier positions
        are served from the cache, so no mask is needed for a single new token.
        """
        t = tgt_in.size(1)
        if cache is None:
            offset = 0
            self_mask = torch.ones(t, t, dtype=torch.bool, device=tgt_in.device).tril()[None, None]
        else:
            offset = int(cache["pos"])
            self_mask = None
            if t > 1:  # several new tokens at once: causal among new, full over cached
                new = torch.ones(t, t, dtype=torch.bool, device=tgt_in.device).tril()
                old = torch.ones(t, offset, dtype=torch.bool, device=tgt_in.device)
                self_mask = torch.cat([old, new], dim=1)[None, None]
            cache["pos"] = offset + t
        x = self._embed(tgt_in, offset)
        for i, layer in enumerate(self.dec_layers):
            layer_cache = cache["layers"][i] if cache is not None else None
            x = layer(x, memory, self_mask, src_mask, layer_cache)
        return self.out_proj(self.dec_norm(x))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)


def label_smoothed_nll(
    logits: torch.Tensor, target: torch.Tensor, eps: float, pad_id: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Label-smoothed cross entropy, summed over non-pad tokens.

    Returns (smoothed_loss_sum, nll_sum, n_tokens). Computed in float32 so it
    is safe under fp16 autocast.
    """
    logp = F.log_softmax(logits.float(), dim=-1)
    keep = target != pad_id
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    smooth = -logp.mean(dim=-1)
    nll_sum = (nll * keep).sum()
    smooth_sum = (smooth * keep).sum()
    loss = (1.0 - eps) * nll_sum + eps * smooth_sum
    return loss, nll_sum, keep.sum()


def count_parameters(model: nn.Module) -> int:
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def build_model(cfg: ModelConfig) -> Transformer:
    return Transformer(cfg)
