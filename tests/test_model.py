"""Attention masks, shared embeddings, loss and model size."""
import torch
import torch.nn.functional as F
from torch.testing import assert_close

from conftest import random_src, tiny_config
from src.config import ModelConfig
from src.model import MultiHeadAttention, build_model, count_parameters, label_smoothed_nll


def test_padding_mask_attention_weights_are_zero():
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4, fused=False).eval()
    x = torch.randn(2, 5, 32)
    mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)
    mask[0, ..., 3:] = False  # last two keys of sentence 0 are padding
    _, weights = mha(x, mask=mask, need_weights=True)
    assert torch.all(weights[0, :, :, 3:] == 0)
    assert torch.all(weights[1] > 0)
    assert_close(weights.sum(-1), torch.ones(2, 4, 5))


def test_causal_mask_attention_weights_are_lower_triangular():
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4, fused=False).eval()
    x = torch.randn(1, 6, 32)
    causal = torch.ones(6, 6, dtype=torch.bool).tril()[None, None]
    _, weights = mha(x, mask=causal, need_weights=True)
    upper = torch.ones(6, 6, dtype=torch.bool).triu(1)
    assert torch.all(weights[0][:, upper] == 0)


def test_encoder_and_decoder_ignore_source_padding(tiny_model):
    short = random_src(64, [6], seed=1)
    long = random_src(64, [11], seed=2)
    batch = torch.zeros(2, 11, dtype=torch.long)
    batch[0, :6] = short[0]
    batch[1] = long[0]

    mem_solo, mask_solo = tiny_model.encode(short)
    mem_batch, mask_batch = tiny_model.encode(batch)
    assert_close(mem_batch[0, :6], mem_solo[0], atol=1e-5, rtol=1e-5)

    tgt = torch.tensor([[2, 7, 9, 11, 13]])
    logits_solo = tiny_model.decode(tgt, mem_solo, mask_solo)
    logits_batch = tiny_model.decode(tgt.repeat(2, 1), mem_batch, mask_batch)
    assert_close(logits_batch[0], logits_solo[0], atol=1e-4, rtol=1e-4)


def test_causal_mask_future_tokens_do_not_leak(tiny_model):
    src = random_src(64, [7, 5])
    tgt_a = torch.tensor([[2, 10, 11, 12, 13, 14, 15], [2, 20, 21, 22, 23, 24, 25]])
    tgt_b = tgt_a.clone()
    tgt_b[:, 4:] = torch.tensor([40, 41, 42])
    logits_a = tiny_model(src, tgt_a)
    logits_b = tiny_model(src, tgt_b)
    assert_close(logits_a[:, :4], logits_b[:, :4], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(logits_a[:, 4:], logits_b[:, 4:])


def test_fused_and_explicit_attention_agree(tiny_model):
    explicit = build_model(tiny_config(fused=False)).eval()
    explicit.load_state_dict(tiny_model.state_dict())
    src = random_src(64, [9, 4, 6])
    tgt = torch.tensor([[2, 5, 6, 7], [2, 8, 9, 0], [2, 10, 0, 0]])
    assert_close(explicit(src, tgt), tiny_model(src, tgt), atol=1e-4, rtol=1e-4)


def test_embeddings_are_shared(tiny_model):
    assert tiny_model.out_proj.weight is tiny_model.embed.weight
    reloaded = build_model(tiny_config()).eval()
    reloaded.load_state_dict(tiny_model.state_dict())
    assert reloaded.out_proj.weight is reloaded.embed.weight
    assert_close(reloaded.embed.weight, tiny_model.embed.weight)


def test_label_smoothed_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 10)
    target = torch.randint(1, 10, (2, 5))
    target[0, 3:] = 0  # padding
    loss, nll, ntok = label_smoothed_nll(logits, target, 0.0, pad_id=0)
    ref = F.cross_entropy(logits.view(-1, 10), target.view(-1), ignore_index=0, reduction="sum")
    assert_close(nll, ref)
    assert_close(loss, ref)
    assert int(ntok) == 8

    eps = 0.1
    loss_s, _, _ = label_smoothed_nll(logits, target, eps, pad_id=0)
    logp = torch.log_softmax(logits, -1)
    keep = target != 0
    smooth = (-logp.mean(-1) * keep).sum()
    assert_close(loss_s, (1 - eps) * ref + eps * smooth)


def test_base_small_parameter_count():
    n = count_parameters(build_model(ModelConfig()))
    assert 30e6 <= n <= 60e6, n
