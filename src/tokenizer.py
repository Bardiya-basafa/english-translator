"""Text normalisation (Persian-aware) and the joint SentencePiece BPE tokenizer.

All normalisation happens here, in Python, and SentencePiece is trained with
`normalization_rule_name="identity"`. The stock `nmt_nfkc` rule strips the
zero-width non-joiner (U+200C), which is a real orthographic character in
Persian ("می‌خواهم"), so it must not be used for this language pair.

Usage:
    python -m src.tokenizer --config configs/base_small.yaml
"""
from __future__ import annotations

import argparse
import os
import re
import unicodedata
from typing import Iterable, List, Sequence

ZWNJ = "‌"
LANG_TAGS = {"en": "<2en>", "fa": "<2fa>"}

# Arabic code points that are commonly (mis)used for Persian letters/digits.
_FA_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",  # ARABIC YEH           -> FARSI YEH
        "ى": "ی",  # ALEF MAKSURA         -> FARSI YEH
        "ك": "ک",  # ARABIC KAF           -> KEHEH
        "ہ": "ه",  # HEH GOAL             -> HEH
        "ھ": "ه",  # HEH DOACHASHMEE      -> HEH
        "ە": "ه",  # AE                   -> HEH
        "٠": "۰",  # Arabic-Indic digits  -> Persian digits
        "١": "۱",
        "٢": "۲",
        "٣": "۳",
        "٤": "۴",
        "٥": "۵",
        "٦": "۶",
        "٧": "۷",
        "٨": "۸",
        "٩": "۹",
    }
)

# Bidi marks, zero-width space/joiner, BOM, soft hyphen: invisible noise.
_INVISIBLE_RE = re.compile("[​‍‎‏‪-‮⁦-⁩﻿­]")
# Other control characters (keeps \t \n \r which become spaces later).
_CONTROL_RE = re.compile("[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")
# Tatweel (kashida), harakat and superscript alef: optional in Persian text.
_FA_DIACRITICS_RE = re.compile("[ـً-ْٰ]")
# Legacy encodings use the NOT SIGN between letters where a ZWNJ is meant.
_NOT_SIGN_ZWNJ_RE = re.compile("(?<=[؀-ۿ])¬(?=[؀-ۿ])")
_MULTI_ZWNJ_RE = re.compile(ZWNJ + "{2,}")
# A ZWNJ is only meaningful between two Arabic-script letters, and only when
# the letter before it would otherwise join (i.e. is not a right-joining-only
# letter such as alef, dal, reh, zeh, vav).
_ARABIC_LETTER = "ء-غف-يٮ-ۓۺ-ۿ"
_USELESS_ZWNJ_RE = re.compile(
    "(?<![" + _ARABIC_LETTER + "])" + ZWNJ
    + "|" + ZWNJ + "(?![" + _ARABIC_LETTER + "])"
    + "|(?<=[اآأإدذرزژوؤ])" + ZWNJ
)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, lang: str) -> str:
    """Normalise one sentence. Idempotent; never raises on odd input."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub(" ", text)
    text = _INVISIBLE_RE.sub("", text)
    if lang == "fa":
        text = text.translate(_FA_CHAR_MAP)
        text = _FA_DIACRITICS_RE.sub("", text)
        text = _NOT_SIGN_ZWNJ_RE.sub(ZWNJ, text)
        text = _MULTI_ZWNJ_RE.sub(ZWNJ, text)
        # Removing one useless ZWNJ can expose another, so iterate to a fixpoint.
        while True:
            cleaned = _USELESS_ZWNJ_RE.sub("", text)
            if cleaned == text:
                break
            text = cleaned
    else:
        text = text.replace(ZWNJ, "")
    return _SPACE_RE.sub(" ", text).strip()


def train_tokenizer(
    files: Sequence[str],
    model_prefix: str,
    vocab_size: int = 16000,
    model_type: str = "bpe",
    character_coverage: float = 0.9995,
    input_sentence_size: int = 2_000_000,
    num_threads: int = 0,
    hard_vocab_limit: bool = True,
) -> str:
    """Train a joint SentencePiece model on already-normalised text files."""
    import sentencepiece as spm

    os.makedirs(os.path.dirname(os.path.abspath(model_prefix)), exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=",".join(files),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=True,
        normalization_rule_name="identity",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        user_defined_symbols=list(LANG_TAGS.values()),
        num_threads=num_threads or (os.cpu_count() or 4),
        max_sentence_length=8192,
        hard_vocab_limit=hard_vocab_limit,
    )
    return model_prefix + ".model"


class Tokenizer:
    """Thin wrapper: normalise -> SentencePiece ids, and back."""

    def __init__(self, model_path: str):
        import sentencepiece as spm

        self.model_path = model_path
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.vocab_size = self.sp.get_piece_size()
        self.tag_ids = {lang: self.sp.piece_to_id(tag) for lang, tag in LANG_TAGS.items()}
        for lang, idx in self.tag_ids.items():
            if idx == self.unk_id:
                raise ValueError(f"language tag for {lang!r} is missing from {model_path}")
        self._special = {self.pad_id, self.bos_id, self.eos_id, *self.tag_ids.values()}

    def tag_id(self, lang: str) -> int:
        return self.tag_ids[lang]

    def encode(self, text: str, lang: str, normalize: bool = True) -> List[int]:
        if normalize:
            text = normalize_text(text, lang)
        return self.sp.encode(text, out_type=int)

    def encode_batch(self, texts: Iterable[str], lang: str, normalize: bool = True) -> List[List[int]]:
        texts = [normalize_text(t, lang) if normalize else t for t in texts]
        return self.sp.encode(texts, out_type=int)

    def decode(self, ids: Sequence[int]) -> str:
        return self.sp.decode([int(i) for i in ids if int(i) not in self._special]).strip()

    def decode_batch(self, batch: Iterable[Sequence[int]]) -> List[str]:
        return [self.decode(ids) for ids in batch]


def main() -> None:
    from .config import Config

    ap = argparse.ArgumentParser(description="Train the joint SentencePiece tokenizer.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. tokenizer.vocab_size=8000")
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config, args.set)

    clean = os.path.join(cfg.data.data_dir, "clean")
    files = [os.path.join(clean, f"train.{cfg.data.src_lang}"), os.path.join(clean, f"train.{cfg.data.tgt_lang}")]
    for f in files:
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found: run `python -m src.data --stage clean` first")
    path = train_tokenizer(
        files,
        cfg.tokenizer.model_prefix,
        vocab_size=cfg.tokenizer.vocab_size,
        model_type=cfg.tokenizer.model_type,
        character_coverage=cfg.tokenizer.character_coverage,
        input_sentence_size=cfg.tokenizer.input_sentence_size,
    )
    tok = Tokenizer(path)
    print(f"tokenizer saved to {path} (vocab={tok.vocab_size}, tags={tok.tag_ids})")
    for lang, sample in (("en", "The weather is nice today, isn't it?"), ("fa", "من می‌خواهم به کتابخانه‌ها بروم.")):
        ids = tok.encode(sample, lang)
        print(lang, [tok.sp.id_to_piece(i) for i in ids], "->", tok.decode(ids))


if __name__ == "__main__":
    main()
