"""Shared CPU-only fixtures: a tiny random model and a tiny SentencePiece
model trained on a synthetic English/Persian corpus (no network needed)."""
from __future__ import annotations

import itertools
import os
import random
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import ModelConfig  # noqa: E402

EN_SUBJECTS = ["I", "you", "we", "they", "my friend", "the doctor", "the teacher", "her brother"]
EN_VERBS = ["want", "need", "like", "see", "buy", "find", "read", "bring"]
EN_OBJECTS = ["a book", "the tickets", "some water", "the old map", "a small house", "fresh bread", "the keys", "green tea"]
EN_TAILS = ["today.", "tomorrow.", "now!", "at the station?", "in the morning.", "near the market."]

FA_SUBJECTS = ["من", "تو", "ما", "آنها", "دوستم", "دکتر", "معلم", "برادرش"]
FA_OBJECTS = ["یک کتاب", "بلیت‌ها را", "کمی آب", "نقشه قدیمی را", "یک خانه کوچک", "نان تازه", "کلیدها را", "چای سبز"]
FA_VERBS = ["می‌خواهم", "لازم دارم", "دوست دارم", "می‌بینم", "می‌خرم", "پیدا می‌کنم", "می‌خوانم", "می‌آورم"]
FA_TAILS = ["امروز.", "فردا.", "الان!", "در ایستگاه؟", "صبح.", "نزدیک بازار."]


def synthetic_pairs(n: int, seed: int = 0):
    rng = random.Random(seed)
    combos = list(itertools.product(range(8), range(8), range(8), range(6)))
    rng.shuffle(combos)
    pairs = []
    for s, v, o, t in combos[:n]:
        en = f"{EN_SUBJECTS[s].capitalize() if s else 'I'} {EN_VERBS[v]} {EN_OBJECTS[o]} {EN_TAILS[t]}"
        fa = f"{FA_SUBJECTS[s]} {FA_TAILS[t][:-1]} {FA_OBJECTS[o]} {FA_VERBS[v]}{FA_TAILS[t][-1]}"
        pairs.append((en, fa))
    return pairs


@pytest.fixture(scope="session")
def corpus_pairs():
    return synthetic_pairs(600)


@pytest.fixture(scope="session")
def spm_model(tmp_path_factory, corpus_pairs):
    from src.tokenizer import normalize_text, train_tokenizer

    d = tmp_path_factory.mktemp("spm")
    en_path, fa_path = d / "train.en", d / "train.fa"
    en_path.write_text("\n".join(normalize_text(e, "en") for e, _ in corpus_pairs) + "\n", encoding="utf-8")
    fa_path.write_text("\n".join(normalize_text(f, "fa") for _, f in corpus_pairs) + "\n", encoding="utf-8")
    return train_tokenizer(
        [str(en_path), str(fa_path)],
        str(d / "joint"),
        vocab_size=200,
        character_coverage=1.0,
        num_threads=1,
        hard_vocab_limit=False,
    )


@pytest.fixture(scope="session")
def tokenizer(spm_model):
    from src.tokenizer import Tokenizer

    return Tokenizer(spm_model)


def tiny_config(vocab_size: int = 64, fused: bool = True) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_heads=4,
        enc_layers=2,
        dec_layers=2,
        d_ff=64,
        dropout=0.1,
        max_positions=256,
        fused_attention=fused,
    )


@pytest.fixture
def tiny_model():
    from src.model import build_model

    torch.manual_seed(0)
    model = build_model(tiny_config())
    # Random init gives near-uniform outputs. Scaling the final decoder
    # LayerNorm spreads the logits (std ~4) so decoding has no near-ties,
    # while the output still depends on the source (scaling the shared
    # embedding instead would make every step just repeat its input token).
    with torch.no_grad():
        model.dec_norm.weight.mul_(4.0)
    return model.eval()


def random_src(vocab_size: int, lengths, pad_id: int = 0, seed: int = 0) -> torch.Tensor:
    """Padded source batch of the given lengths (ids avoid pad/bos/eos)."""
    g = torch.Generator().manual_seed(seed)
    src = torch.full((len(lengths), max(lengths)), pad_id, dtype=torch.long)
    for i, n in enumerate(lengths):
        src[i, : n - 1] = torch.randint(4, vocab_size, (n - 1,), generator=g)
        src[i, n - 1] = 3  # </s>
    return src
