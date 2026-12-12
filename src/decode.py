"""Batched greedy and beam search decoding, with an optional decoder KV cache.

Both functions take a padded source batch (B, S) and return, per sentence, the
generated ids without <s> and </s>. `use_cache=False` re-runs the decoder over
the whole prefix at every step; it exists for the speed comparison and for the
cache-equivalence tests.
"""
from __future__ import annotations

from typing import List, Tuple

import torch

from .model import Transformer


def _max_lengths(model: Transformer, src: torch.Tensor, max_len_a: float, max_len_b: int) -> torch.Tensor:
    """Per-sentence cap on generated tokens (</s> included)."""
    src_len = (src != model.pad_id).sum(dim=1)
    cap = model.cfg.max_positions - 1
    return (src_len.float() * max_len_a + max_len_b).long().clamp(min=1, max=cap)


def _step_log_probs(
    model: Transformer,
    ys: torch.Tensor,
    memory: torch.Tensor,
    src_mask: torch.Tensor,
    cache,
) -> torch.Tensor:
    if cache is not None:
        logits = model.decode(ys[:, -1:], memory, src_mask, cache)[:, -1]
    else:
        logits = model.decode(ys, memory, src_mask)[:, -1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    logp[:, model.pad_id] = float("-inf")
    logp[:, model.bos_id] = float("-inf")
    return logp


def _force_eos(logp: torch.Tensor, force: torch.Tensor, eos_id: int) -> torch.Tensor:
    """For rows where `force` is set, make </s> the only possible token."""
    if force.any():
        eos_scores = logp[:, eos_id].clone()
        logp = logp.masked_fill(force[:, None], float("-inf"))
        logp[:, eos_id] = eos_scores
    return logp


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    max_len_a: float = 1.5,
    max_len_b: int = 10,
    use_cache: bool = True,
) -> List[List[int]]:
    bsz = src.size(0)
    device = src.device
    memory, src_mask = model.encode(src)
    max_lens = _max_lengths(model, src, max_len_a, max_len_b)
    ys = torch.full((bsz, 1), model.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    cache = model.init_cache() if use_cache else None

    for t in range(int(max_lens.max())):
        logp = _step_log_probs(model, ys, memory, src_mask, cache)
        logp = _force_eos(logp, (t + 1) >= max_lens, model.eos_id)
        nxt = logp.argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, model.pad_id), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished = finished | (nxt == model.eos_id)
        if bool(finished.all()):
            break

    out: List[List[int]] = []
    for row in ys[:, 1:].tolist():
        hyp = []
        for tok in row:
            if tok == model.eos_id or tok == model.pad_id:
                break
            hyp.append(tok)
        out.append(hyp)
    return out


def length_penalty(length: int, alpha: float) -> float:
    """GNMT length penalty: ((5 + len) / 6) ** alpha."""
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def beam_search(
    model: Transformer,
    src: torch.Tensor,
    beam_size: int = 4,
    alpha: float = 1.0,
    max_len_a: float = 1.5,
    max_len_b: int = 10,
    use_cache: bool = True,
    return_scores: bool = False,
):
    """Batched beam search.

    Hypothesis score = sum of token log-probs / length_penalty(len, alpha),
    where len counts </s>. A sentence stops once `beam_size` hypotheses have
    finished (a hypothesis only finishes while it ranks inside the beam) or
    when its length cap forces </s>. With beam_size=1 this is exactly greedy.
    """
    bsz = src.size(0)
    k = beam_size
    device = src.device
    vocab = model.cfg.vocab_size
    n_cand = min(2 * k, k * vocab)
    neg_inf = float("-inf")

    memory, src_mask = model.encode(src)
    max_lens = _max_lengths(model, src, max_len_a, max_len_b)
    memory = memory.repeat_interleave(k, dim=0)
    src_mask = src_mask.repeat_interleave(k, dim=0)
    max_lens_k = max_lens.repeat_interleave(k)

    ys = torch.full((bsz * k, 1), model.bos_id, dtype=torch.long, device=device)
    scores = torch.full((bsz, k), neg_inf, device=device)
    scores[:, 0] = 0.0  # all beams start identical: keep only the first alive
    batch_base = (torch.arange(bsz, device=device) * k)[:, None]
    cand_rank = torch.arange(n_cand, device=device)[None, :]
    cache = model.init_cache() if use_cache else None

    finished: List[List[Tuple[float, List[int]]]] = [[] for _ in range(bsz)]
    done = [False] * bsz
    max_lens_list = max_lens.tolist()

    for t in range(int(max_lens.max())):
        logp = _step_log_probs(model, ys, memory, src_mask, cache)
        logp = _force_eos(logp, (t + 1) >= max_lens_k, model.eos_id)
        cand = (scores[:, :, None] + logp.view(bsz, k, vocab)).view(bsz, k * vocab)
        top_scores, top_idx = cand.topk(n_cand, dim=1)
        top_beam = torch.div(top_idx, vocab, rounding_mode="floor")
        top_tok = top_idx % vocab
        is_eos = top_tok == model.eos_id

        # Hypotheses that end here: </s> candidates ranked inside the beam.
        ending = (is_eos[:, :k] & torch.isfinite(top_scores[:, :k])).nonzero().tolist()
        if ending:
            prefixes = ys.view(bsz, k, -1)
            lp = length_penalty(t + 1, alpha)
            for b, j in ending:
                if done[b] or len(finished[b]) >= k:
                    continue
                hyp = prefixes[b, top_beam[b, j], 1:].tolist()
                finished[b].append((float(top_scores[b, j]) / lp, hyp))
        for b in range(bsz):
            if not done[b] and (len(finished[b]) >= k or t + 1 >= max_lens_list[b]):
                done[b] = True
        if all(done):
            break

        # Next beam: the best k candidates that did not end. There are at most
        # k </s> candidates (one per beam), so k non-</s> ones always exist.
        rank = cand_rank + is_eos.long() * n_cand
        sel = rank.topk(k, dim=1, largest=False).indices
        scores = top_scores.gather(1, sel)
        sel_beam = top_beam.gather(1, sel)
        sel_tok = top_tok.gather(1, sel)
        flat = (sel_beam + batch_base).view(-1)
        ys = torch.cat([ys.index_select(0, flat), sel_tok.view(-1, 1)], dim=1)
        if cache is not None:
            model.reorder_cache(cache, flat)

    hyps: List[List[int]] = []
    best_scores: List[float] = []
    for b in range(bsz):
        if finished[b]:
            score, hyp = max(finished[b], key=lambda item: item[0])
        else:  # unreachable in practice (the length cap always forces </s>)
            score, hyp = float(scores[b, 0]), ys.view(bsz, k, -1)[b, 0, 1:].tolist()
        hyps.append(hyp)
        best_scores.append(score)
    return (hyps, best_scores) if return_scores else hyps


def generate(
    model: Transformer,
    src: torch.Tensor,
    beam_size: int = 1,
    alpha: float = 1.0,
    max_len_a: float = 1.5,
    max_len_b: int = 10,
    use_cache: bool = True,
) -> List[List[int]]:
    """beam_size <= 1 -> greedy, otherwise beam search."""
    if beam_size <= 1:
        return greedy_decode(model, src, max_len_a, max_len_b, use_cache)
    return beam_search(model, src, beam_size, alpha, max_len_a, max_len_b, use_cache)
