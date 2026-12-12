"""INT8 quantisation for CPU inference.

Primary path ("dynamic_int8"): PyTorch dynamic quantisation. Every nn.Linear
(attention projections, feed-forward layers, output projection) gets int8
weights and int8 GEMMs with activations quantised on the fly; the embedding
table and LayerNorms stay float32.

Fallback ("weight_only_int8"): used only if this PyTorch build no longer ships
`torch.ao.quantization.quantize_dynamic`. Weights are stored as per-channel
int8 and de-quantised on the fly: same 4x smaller Linear weights, but no int8
GEMM speed-up. The format is saved in the file and printed everywhere, so a
fallback result is never reported as dynamic INT8.

Usage:
    python -m src.quantize --model_dir export
"""
from __future__ import annotations

import argparse
import os
import warnings
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .model import Transformer, build_model

DYNAMIC = "dynamic_int8"
WEIGHT_ONLY = "weight_only_int8"


def _quantize_dynamic_fn():
    try:
        from torch.ao.quantization import quantize_dynamic

        return quantize_dynamic
    except Exception:
        return None


def _select_engine() -> None:
    supported = torch.backends.quantized.supported_engines
    if torch.backends.quantized.engine in ("none", None):
        for engine in ("x86", "fbgemm", "qnnpack"):
            if engine in supported:
                torch.backends.quantized.engine = engine
                break


class Int8WeightLinear(nn.Module):
    """Linear layer with symmetric per-output-channel int8 weights."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.ones(out_features, 1))
        self.register_buffer("bias", torch.zeros(out_features) if has_bias else None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8WeightLinear":
        layer = cls(linear.in_features, linear.out_features, linear.bias is not None)
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        layer.qweight.copy_(torch.round(w / scale).clamp(-127, 127).to(torch.int8))
        layer.scale.copy_(scale)
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.detach().float())
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, weight, self.bias)


def _replace_linears(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8WeightLinear.from_linear(child))
        else:
            _replace_linears(child)


def quantize_model(model: Transformer, method: str = "auto") -> Tuple[nn.Module, str]:
    """Returns (INT8 copy of `model`, format name). The input is untouched."""
    import copy

    model = model.cpu().eval()
    fn = _quantize_dynamic_fn()
    if method in ("auto", DYNAMIC) and fn is not None:
        _select_engine()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # deprecation notices in recent PyTorch
            return fn(model, {nn.Linear}, dtype=torch.qint8), DYNAMIC
    if method == DYNAMIC:
        raise RuntimeError("this PyTorch build has no torch.ao.quantization.quantize_dynamic")
    qmodel = copy.deepcopy(model)
    _replace_linears(qmodel)
    return qmodel.eval(), WEIGHT_ONLY


def save_quantized(qmodel: nn.Module, fmt: str, path: str) -> None:
    torch.save({"format": fmt, "state": qmodel.state_dict()}, path)


def load_quantized(cfg: ModelConfig, path: str) -> nn.Module:
    """Rebuild the quantised module structure, then load the int8 weights."""
    # Packed int8 weights are not plain tensors, so the restricted unpickler
    # cannot read them. Only load quantised files you produced yourself.
    payload: Dict = torch.load(path, map_location="cpu", weights_only=False)
    fmt = payload.get("format", DYNAMIC)
    model, built_fmt = quantize_model(build_model(cfg), method=fmt)
    model.load_state_dict(payload["state"])
    model.quant_format = built_fmt
    return model.eval()


def quant_format(model: nn.Module) -> Optional[str]:
    return getattr(model, "quant_format", None)


def file_size_mb(path: str) -> float:
    return os.path.getsize(path) / 1e6


def main() -> None:
    from .translator import Translator

    ap = argparse.ArgumentParser(description="Quantise an exported model to INT8.")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--method", default="auto", choices=["auto", DYNAMIC, WEIGHT_ONLY])
    args = ap.parse_args()

    translator = Translator.from_dir(args.model_dir, "cpu")
    qmodel, fmt = quantize_model(translator.model, args.method)
    out_path = os.path.join(args.model_dir, "model_int8.pt")
    save_quantized(qmodel, fmt, out_path)

    float_mb = file_size_mb(os.path.join(args.model_dir, "model.pt"))
    int8_mb = file_size_mb(out_path)
    print(f"format: {fmt}")
    print(f"float32: {float_mb:.1f} MB   int8: {int8_mb:.1f} MB   ({float_mb / int8_mb:.2f}x smaller)")
    if fmt == WEIGHT_ONLY:
        print("NOTE: weight-only fallback (no int8 GEMMs): smaller file, no CPU speed-up expected")

    check = Translator.from_dir(args.model_dir, "cpu", quantized=True)
    for src, tgt, text in (("en", "fa", "Where is the nearest pharmacy?"), ("fa", "en", "نزدیک‌ترین داروخانه کجاست؟")):
        print(f"[{src}->{tgt}] {text} => {check.translate([text], src, tgt, beam_size=4)[0]}")


if __name__ == "__main__":
    main()
