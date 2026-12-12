"""INT8 quantisation: both formats decode and survive a save/load round-trip."""
import pytest
import torch

from conftest import random_src, tiny_config
from src.decode import greedy_decode
from src.quantize import DYNAMIC, WEIGHT_ONLY, load_quantized, quantize_model, save_quantized


@pytest.mark.parametrize("method", ["auto", WEIGHT_ONLY])
def test_quantized_model_round_trip(tmp_path, tiny_model, method):
    qmodel, fmt = quantize_model(tiny_model, method)
    assert fmt in (DYNAMIC, WEIGHT_ONLY)
    src = random_src(64, [5, 9, 3])
    hyps = greedy_decode(qmodel, src)
    assert len(hyps) == 3

    path = tmp_path / "model_int8.pt"
    save_quantized(qmodel, fmt, str(path))
    reloaded = load_quantized(tiny_config(), str(path))
    assert reloaded.quant_format == fmt
    assert greedy_decode(reloaded, src) == hyps


def test_quantisation_leaves_float_model_untouched(tiny_model):
    before = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    quantize_model(tiny_model, "auto")
    quantize_model(tiny_model, WEIGHT_ONLY)
    assert isinstance(tiny_model.out_proj, torch.nn.Linear)
    for k, v in tiny_model.state_dict().items():
        assert torch.equal(v, before[k])


def test_weight_only_logits_close_to_float(tiny_model):
    qmodel, _ = quantize_model(tiny_model, WEIGHT_ONLY)
    src = random_src(64, [6, 8])
    tgt = torch.tensor([[2, 10, 11, 12], [2, 13, 14, 15]])
    ref = torch.log_softmax(tiny_model(src, tgt), -1)
    out = torch.log_softmax(qmodel(src, tgt), -1)
    assert (ref.argmax(-1) == out.argmax(-1)).float().mean() >= 0.75
