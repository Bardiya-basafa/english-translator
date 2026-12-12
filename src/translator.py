"""Inference wrapper shared by evaluation, the API service and the demo app.

A "model directory" (what gets pushed to the Hub) contains:
    config.json      model hyper-parameters and metadata
    model.pt         float32 state dict
    model_int8.pt    dynamically quantised state dict (optional)
    spm.model        joint SentencePiece model
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence

import torch

from .config import ModelConfig, model_config_from_dict
from .decode import generate
from .model import Transformer, build_model
from .tokenizer import Tokenizer

LANGS = ("en", "fa")
_ARABIC_SCRIPT_RE = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN_RE = re.compile("[A-Za-zÀ-ɏ]")
_SENT_SPLIT_RE = re.compile("(?<=[.!?؟۔…])\\s+")


def detect_lang(text: str) -> str:
    """Script-based guess between Persian and English."""
    arabic = len(_ARABIC_SCRIPT_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    return "fa" if arabic > latin else "en"


def split_sentences(text: str) -> List[str]:
    return [s for s in _SENT_SPLIT_RE.split(text.strip()) if s]


class Translator:
    def __init__(self, model: Transformer, tokenizer: Tokenizer, device: str = "cpu", meta: Optional[Dict] = None):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.meta = meta or {}

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dir(cls, model_dir: str, device: str = "cpu", quantized: bool = False) -> "Translator":
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        cfg = model_config_from_dict(meta["model"])
        tokenizer = Tokenizer(os.path.join(model_dir, "spm.model"))
        if quantized:
            from .quantize import load_quantized

            if str(device) != "cpu":
                raise ValueError("the INT8 model only runs on CPU")
            model = load_quantized(cfg, os.path.join(model_dir, "model_int8.pt"))
        else:
            model = build_model(cfg)
            state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        return cls(model, tokenizer, device, meta)

    @classmethod
    def from_hub(cls, repo_id: str, device: str = "cpu", quantized: bool = False, revision: Optional[str] = None) -> "Translator":
        from huggingface_hub import snapshot_download

        wanted = ["config.json", "spm.model", "model_int8.pt" if quantized else "model.pt"]
        model_dir = snapshot_download(repo_id, revision=revision, allow_patterns=wanted)
        return cls.from_dir(model_dir, device, quantized)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, spm_path: str, device: str = "cpu") -> "Translator":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = model_config_from_dict(ckpt["config"]["model"])
        model = build_model(cfg)
        model.load_state_dict(ckpt["model"])
        return cls(model, Tokenizer(spm_path), device, {"step": ckpt.get("step")})

    # -------------------------------------------------------------- translation
    def _encode_sources(self, texts: Sequence[str], src_lang: str, tgt_lang: str, max_src_tokens: int) -> List[List[int]]:
        tok = self.tokenizer
        limit = min(max_src_tokens, self.model.cfg.max_positions - 2)
        tag = tok.tag_id(tgt_lang)
        return [[tag] + ids[:limit] + [tok.eos_id] for ids in tok.encode_batch(texts, src_lang)]

    @torch.no_grad()
    def translate(
        self,
        texts: Sequence[str],
        src_lang: str,
        tgt_lang: str,
        beam_size: int = 4,
        alpha: float = 1.0,
        batch_size: int = 32,
        max_src_tokens: int = 256,
        max_len_a: float = 1.5,
        max_len_b: int = 10,
        use_cache: bool = True,
        amp: bool = False,
    ) -> List[str]:
        """Translate a list of sentences. Output order matches input order."""
        if src_lang not in LANGS or tgt_lang not in LANGS or src_lang == tgt_lang:
            raise ValueError(f"unsupported direction {src_lang}->{tgt_lang}")
        was_training = self.model.training
        self.model.eval()
        outputs = [""] * len(texts)
        todo = [i for i, t in enumerate(texts) if t and t.strip()]
        sources = self._encode_sources([texts[i] for i in todo], src_lang, tgt_lang, max_src_tokens)
        order = sorted(range(len(todo)), key=lambda j: len(sources[j]))
        use_amp = amp and self.device.type == "cuda"
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            width = max(len(sources[j]) for j in chunk)
            src = torch.full((len(chunk), width), self.tokenizer.pad_id, dtype=torch.long)
            for row, j in enumerate(chunk):
                src[row, : len(sources[j])] = torch.tensor(sources[j], dtype=torch.long)
            src = src.to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                hyps = generate(self.model, src, beam_size, alpha, max_len_a, max_len_b, use_cache)
            for row, j in enumerate(chunk):
                outputs[todo[j]] = self.tokenizer.decode(hyps[row])
        if was_training:
            self.model.train()
        return outputs

    def translate_text(self, text: str, src_lang: str, tgt_lang: str, **kwargs) -> str:
        """Translate free text: split into lines and sentences, then re-join."""
        lines = text.split("\n")
        pieces: List[str] = []
        spans = []
        for line in lines:
            sents = split_sentences(line)
            spans.append((len(pieces), len(pieces) + len(sents)))
            pieces.extend(sents)
        translated = self.translate(pieces, src_lang, tgt_lang, **kwargs) if pieces else []
        return "\n".join(" ".join(translated[a:b]) for a, b in spans)


def save_model_dir(
    out_dir: str,
    model_state: Dict[str, torch.Tensor],
    model_cfg: ModelConfig,
    spm_path: str,
    extra_meta: Optional[Dict] = None,
) -> None:
    """Write config.json, model.pt and spm.model into `out_dir`."""
    import dataclasses
    import shutil

    os.makedirs(out_dir, exist_ok=True)
    meta = {"format_version": 1, "langs": list(LANGS), "model": dataclasses.asdict(model_cfg)}
    meta.update(extra_meta or {})
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    state = {k: v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu() for k, v in model_state.items()}
    if "embed.weight" in state and "out_proj.weight" in state:
        state["out_proj.weight"] = state["embed.weight"]  # stored once on disk
    torch.save(state, os.path.join(out_dir, "model.pt"))
    dst = os.path.join(out_dir, "spm.model")
    if os.path.abspath(spm_path) != os.path.abspath(dst):
        shutil.copyfile(spm_path, dst)
