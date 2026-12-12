"""Persian-aware normalisation and SentencePiece round-trips."""
import pytest

from conftest import synthetic_pairs
from src.tokenizer import LANG_TAGS, ZWNJ, normalize_text

FA_CASES = [
    ("كتاب يك", "کتاب یک"),  # Arabic kaf/yeh -> Persian keheh/yeh
    ("مي" + "‌" + "خواهم", "می" + ZWNJ + "خواهم"),  # ZWNJ kept between joining letters
    ("کتاب" + ZWNJ + ZWNJ + "ها", "کتاب" + ZWNJ + "ها"),  # repeated ZWNJ collapsed
    (ZWNJ + "سلام" + ZWNJ, "سلام"),  # ZWNJ at word edges removed
    ("خانه" + ZWNJ + " ها", "خانه ها"),  # ZWNJ before a space removed
    ("آرزو" + ZWNJ + "ها", "آرزوها"),  # ZWNJ after non-joining vav removed
    ("کتاب¬ها", "کتاب" + ZWNJ + "ها"),  # legacy NOT SIGN used as ZWNJ
    ("١٢٣ و ۴۵", "۱۲۳ و ۴۵"),  # Arabic-Indic digits -> Persian digits
    ("کـــتاب", "کتاب"),  # tatweel removed
    ("‏سلام‎", "سلام"),  # bidi marks removed
    ("سَلامٌ", "سلام"),  # harakat removed
    ("  سلام \t  دنیا  ", "سلام دنیا"),  # whitespace collapsed
]

EN_CASES = [
    ("Hello" + ZWNJ + " world", "Hello world"),
    ("ﬁne print", "fine print"),  # NFKC ligature + no-break space
    ("Tab\tand\nnewline", "Tab and newline"),
    ("﻿BOM​ here", "BOM here"),
]


@pytest.mark.parametrize("raw,expected", FA_CASES)
def test_persian_normalisation(raw, expected):
    assert normalize_text(raw, "fa") == expected


@pytest.mark.parametrize("raw,expected", EN_CASES)
def test_english_normalisation(raw, expected):
    assert normalize_text(raw, "en") == expected


@pytest.mark.parametrize("raw", [r for r, _ in FA_CASES])
def test_normalisation_is_idempotent(raw):
    once = normalize_text(raw, "fa")
    assert normalize_text(once, "fa") == once


def test_special_ids(tokenizer):
    assert (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.eos_id) == (0, 1, 2, 3)
    tags = set(tokenizer.tag_ids.values())
    assert len(tags) == len(LANG_TAGS) and tokenizer.unk_id not in tags
    assert all(tokenizer.sp.id_to_piece(tokenizer.tag_id(lang)) == tag for lang, tag in LANG_TAGS.items())


def test_round_trip_on_training_and_unseen_sentences(tokenizer, corpus_pairs):
    unseen = synthetic_pairs(700)[600:]  # same vocabulary, sentences not in the corpus
    for en, fa in list(corpus_pairs[:50]) + unseen:
        for text, lang in ((en, "en"), (fa, "fa")):
            ids = tokenizer.encode(text, lang)
            assert tokenizer.unk_id not in ids
            assert not set(tokenizer.tag_ids.values()) & set(ids)
            assert tokenizer.decode(ids) == normalize_text(text, lang)


def test_zwnj_survives_tokenisation(tokenizer):
    text = "من می" + ZWNJ + "خواهم بلیت" + ZWNJ + "ها را"
    ids = tokenizer.encode(text, "fa")
    assert ZWNJ in tokenizer.decode(ids)
    assert tokenizer.decode(ids) == normalize_text(text, "fa")


def test_unnormalised_input_maps_to_same_ids(tokenizer):
    clean = "من یک کتاب می" + ZWNJ + "خواهم"
    messy = "  مَن يك كتاب مي" + ZWNJ + ZWNJ + "خواهم‏ "
    assert tokenizer.encode(messy, "fa") == tokenizer.encode(clean, "fa")


def test_decode_drops_special_tokens(tokenizer):
    ids = tokenizer.encode("I want a book today.", "en")
    noisy = [tokenizer.tag_id("fa"), tokenizer.bos_id] + ids + [tokenizer.eos_id, tokenizer.pad_id, tokenizer.pad_id]
    assert tokenizer.decode(noisy) == "I want a book today."
