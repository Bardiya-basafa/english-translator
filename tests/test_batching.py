"""Binarised storage, bidirectional examples and token-based batching."""
import numpy as np
import torch

from src.batching import BatchDataset, BidirectionalData, make_batches, save_binarized

TAGS = {"en": 4, "fa": 5}


def _write_split(tmp_path):
    en = [[10, 11, 12], [13], [14, 15]]
    fa = [[20, 21], [22, 23, 24, 25], [26]]
    save_binarized(str(tmp_path / "train.en"), en)
    save_binarized(str(tmp_path / "train.fa"), fa)
    return BidirectionalData(str(tmp_path), "train", "en", "fa", TAGS)


def test_bidirectional_examples_and_collate(tmp_path):
    data = _write_split(tmp_path)
    assert len(data) == 6
    assert data.src_lens.tolist() == [5, 3, 4, 4, 6, 3]
    assert data.tgt_lens.tolist() == [3, 5, 2, 4, 2, 3]

    batch = data.collate([0, 4])  # en->fa pair 0, fa->en pair 1
    assert batch["src"].tolist() == [[5, 10, 11, 12, 3, 0], [4, 22, 23, 24, 25, 3]]
    assert batch["tgt_in"].tolist() == [[2, 20, 21], [2, 13, 0]]
    assert batch["tgt_out"].tolist() == [[20, 21, 3], [13, 3, 0]]
    for k in ("src", "tgt_in", "tgt_out"):
        assert batch[k].dtype == torch.long
    # Decoder input is the target shifted right by one (compare the real tokens).
    out = batch["tgt_out"][:, :-1]
    real = (out != 0) & (out != 3)
    assert torch.equal(batch["tgt_in"][:, 1:][real], out[real])


def test_batch_dataset_survives_pickling(tmp_path):
    import pickle

    data = _write_split(tmp_path)
    _ = data.collate([1])  # opens the memmap
    clone = pickle.loads(pickle.dumps(BatchDataset(data, [np.array([0, 3])])))
    assert clone[0]["src"].tolist() == data.collate([0, 3])["src"].tolist()


def test_make_batches_cover_every_example_once_within_budget():
    rng = np.random.default_rng(0)
    src = rng.integers(3, 60, 1000)
    tgt = rng.integers(2, 60, 1000)
    cost = np.maximum(src, tgt)
    batches = make_batches(src, tgt, max_tokens=300, max_sentences=32, bucket_size=200, seed=1, epoch=0)
    assert sorted(np.concatenate(batches).tolist()) == list(range(1000))
    for b in batches:
        assert len(b) <= 32
        assert len(b) * cost[b].max() <= 300
    # Sorted buckets keep padding low.
    padded = sum(len(b) * cost[b].max() for b in batches)
    assert padded / cost.sum() < 1.5


def test_make_batches_is_deterministic_per_epoch():
    rng = np.random.default_rng(0)
    src = rng.integers(3, 60, 500)
    tgt = rng.integers(2, 60, 500)
    a = make_batches(src, tgt, 300, seed=7, epoch=3)
    b = make_batches(src, tgt, 300, seed=7, epoch=3)
    c = make_batches(src, tgt, 300, seed=7, epoch=4)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not (len(a) == len(c) and all(np.array_equal(x, y) for x, y in zip(a, c)))


def test_oversized_example_gets_its_own_batch():
    src = np.array([5, 400, 6, 7])
    tgt = np.array([5, 10, 6, 7])
    batches = make_batches(src, tgt, max_tokens=100, shuffle=False)
    assert sorted(np.concatenate(batches).tolist()) == [0, 1, 2, 3]
    assert any(b.tolist() == [1] for b in batches)
