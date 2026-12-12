"""Typed configuration loaded from YAML, with dotted command-line overrides."""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    src_lang: str = "en"
    tgt_lang: str = "fa"
    dataset: str = "Helsinki-NLP/opus-100"
    dataset_config: str = "en-fa"
    data_dir: str = "data"
    # FLORES+ (gated: accept the terms on the Hub and log in first)
    flores_repo: str = "openlanguagedata/flores_plus"
    flores_src: str = "eng_Latn"
    flores_tgt: str = "pes_Arab"
    # cleaning
    min_words: int = 1
    max_words: int = 100
    max_chars: int = 600
    max_ratio: float = 2.5
    min_script_frac_fa: float = 0.5
    min_script_frac_en: float = 0.9
    max_train_pairs: int = 0  # 0 = use everything
    # binarisation
    max_subwords: int = 128


@dataclass
class TokenizerConfig:
    vocab_size: int = 16000
    model_type: str = "bpe"
    character_coverage: float = 0.9995
    input_sentence_size: int = 2_000_000
    model_prefix: str = ""  # empty = <data.data_dir>/spm/joint


@dataclass
class ModelConfig:
    vocab_size: int = 16000
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    attn_dropout: float = 0.0
    act_dropout: float = 0.0
    max_positions: int = 1024
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    fused_attention: bool = True  # use F.scaled_dot_product_attention kernel


@dataclass
class TrainConfig:
    out_dir: str = "runs/base_small"
    device: str = "auto"  # auto | cuda | cpu
    seed: int = 1234
    max_steps: int = 50000
    max_tokens: int = 6000  # padded tokens per micro-batch
    max_sentences: int = 512
    bucket_size: int = 100_000  # examples sorted together before batching
    accum: int = 2  # gradient accumulation (micro-batches per update)
    lr: float = 5e-4
    warmup_steps: int = 4000
    betas: List[float] = field(default_factory=lambda: [0.9, 0.98])
    adam_eps: float = 1e-9
    weight_decay: float = 0.0
    clip_norm: float = 1.0
    label_smoothing: float = 0.1
    amp: bool = True  # fp16 autocast + GradScaler (CUDA only)
    num_workers: int = 2
    log_every: int = 100
    save_every: int = 1000  # full exact-resume checkpoint (last.pt)
    avg_every: int = 2000  # model-only checkpoints used for averaging
    keep_avg: int = 8
    eval_every: int = 2000
    eval_sentences: int = 500  # dev sentences per direction
    eval_batch_size: int = 64
    max_minutes: float = 0.0  # stop cleanly after this wall time (0 = off)
    hub_repo: str = ""  # optional: mirror checkpoints to this (private) HF Hub repo
    hub_every: int = 5000  # must be a multiple of save_every
    wandb_project: str = ""  # empty = wandb disabled
    wandb_run_name: str = ""


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Config":
        cfg = Config()
        for section in fields(cfg):
            sub = getattr(cfg, section.name)
            for key, value in (d.get(section.name) or {}).items():
                if not hasattr(sub, key):
                    raise KeyError(f"unknown config key: {section.name}.{key}")
                setattr(sub, key, value)
        return cfg

    @staticmethod
    def from_yaml(path: str, overrides: Optional[List[str]] = None) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            cfg = Config.from_dict(yaml.safe_load(f) or {})
        cfg.apply_overrides(overrides or [])
        return cfg.finalize()

    def finalize(self) -> "Config":
        """Fill derived defaults and check invariants."""
        if not self.tokenizer.model_prefix:
            self.tokenizer.model_prefix = os.path.join(self.data.data_dir, "spm", "joint")
        if self.train.hub_every % self.train.save_every != 0:
            raise ValueError("train.hub_every must be a multiple of train.save_every")
        if self.train.device not in ("auto", "cuda", "cpu"):
            raise ValueError("train.device must be auto, cuda or cpu")
        return self

    @property
    def spm_path(self) -> str:
        return self.tokenizer.model_prefix + ".model"

    def apply_overrides(self, overrides: List[str]) -> None:
        """Apply `section.key=value` strings (values parsed as YAML)."""
        for item in overrides:
            if "=" not in item or "." not in item.split("=", 1)[0]:
                raise ValueError(f"override must look like section.key=value, got {item!r}")
            dotted, raw = item.split("=", 1)
            section, key = dotted.split(".", 1)
            sub = getattr(self, section, None)
            if sub is None or not is_dataclass(sub) or not hasattr(sub, key):
                raise KeyError(f"unknown config key: {dotted}")
            setattr(sub, key, _parse_value(raw))


def _parse_value(raw: str) -> Any:
    """YAML-parse a command-line value. PyYAML reads `5e-4` as a string
    (YAML 1.1 floats need a dot), so try float() on leftover strings."""
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def model_config_from_dict(d: Dict[str, Any]) -> ModelConfig:
    known = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in d.items() if k in known})
