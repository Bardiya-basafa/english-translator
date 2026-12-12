"""Cleaning filters and language identification (no downloads)."""
from src.config import DataConfig
from src.data import clean_pairs, is_english, is_persian, looks_arabic
from src.tokenizer import normalize_text


def test_language_id():
    assert is_persian("من می‌خواهم به خانه بروم.")
    assert not is_persian("This is English.")
    assert looks_arabic("ذهب الولد إلى المدرسة في الصباح الباكر")
    assert not is_persian("ذهب الولد إلى المدرسة في الصباح الباكر")
    assert not looks_arabic("پدرم امروز به بازار رفت")
    assert is_english("Hello, how are you?")
    assert not is_english("سلام")
    assert not is_english("12345")


def test_clean_pairs_filters():
    held = [(normalize_text("We will meet at the station tomorrow", "en"), normalize_text("فردا در ایستگاه همدیگر را می‌بینیم", "fa"))]
    pairs = [
        ("Hello, how are you?", "سلام، حال شما چطور است؟"),  # kept
        ("Hello,  how are you?", "سلام، حال شما چطور است؟"),  # duplicate after normalisation
        ("", "سلام"),  # empty
        ("This is fine.", "This is fine."),  # wrong language on the Persian side
        ("one two three four five six seven eight nine ten", "یک"),  # length ratio
        ("Good morning my dear friend in the city", "صباح الخير يا صديقي العزيز في المدينة"),  # Arabic, not Persian
        ("We will meet at the station tomorrow", "فردا همدیگر را می‌بینیم"),  # overlaps the test set
        (" ".join(["word"] * 150), " ".join(["کلمه"] * 150)),  # too long
        ("I am going home.", "من به خانه مي‌روم."),  # kept, normalised
    ]
    kept, stats = clean_pairs(pairs, DataConfig(), held)
    assert kept == [
        ("Hello, how are you?", "سلام، حال شما چطور است؟"),
        ("I am going home.", "من به خانه می‌روم."),
    ]
    assert stats["total"] == len(pairs)
    assert stats["kept"] == 2
    for key in ("drop_duplicate", "drop_empty", "drop_lang_id", "drop_ratio", "drop_held_out_overlap", "drop_length"):
        assert stats.get(key, 0) >= 1, key
    assert stats["drop_lang_id"] == 2
