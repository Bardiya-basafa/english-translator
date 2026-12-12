"""Binarised parallel data and token-based dynamic batching.

A split is stored as four numpy files per language pair:
    {split}.{lang}.ids.npy   flat uint16 array of subword ids
    {split}.{lang}.off.npy   int64 offsets, sentence i = ids[off[i]:off[i+1]]

Every sentence pair yields two training examples (en->fa and fa->en). The
source is `[<2tgt>] + ids + [</s>]`, the decoder input `[<s>] + ids` and the
decoder target `ids + [</s>]`.

Batches are deterministic functions of (seed, epoch), which is what makes
exact resume possible: a checkpoint only has to remember (epoch, batch index).
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def save_binarized(prefix: str, sentences: Sequence[Sequence[int]]) -> None:
    lengths = np.fromiter((len(s) for s in sentences), dtype=np.int64, count=len(sentences))
    offsets = np.zeros(len(sentences) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.zeros(int(offsets[-1]), dtype=np.uint16)
    for i, s in enumerate(sentences):
        flat[offsets[i] : offsets[i + 1]] = s
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    np.save(prefix + ".ids.npy", flat)
    np.save(prefix + ".off.npy", offsets)


class BinarizedSide:
    """One language side of a split, memory-mapped lazily (worker-safe)."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        self.offsets = np.load(prefix + ".off.npy")
        self._ids = None

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def __getitem__(self, i: int) -> np.ndarray:
        if self._ids is None:
            self._ids = np.load(self.prefix + ".ids.npy", mmap_mode="r")
        return np.asarray(self._ids[self.offsets[i] : self.offsets[i + 1]], dtype=np.int64)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_ids"] = None  # never pickle the memmap into DataLoader workers
        return state


class BidirectionalData:
    """Parallel split exposed as 2N directed examples.

    Example e < N is lang_a -> lang_b for pair e; example e >= N is
    lang_b -> lang_a for pair e - N.
    """

    def __init__(
        self,
        bin_dir: str,
        split: str,
        lang_a: str,
        lang_b: str,
        tag_ids: Dict[str, int],
        pad_id: int = 0,
        bos_id: int = 2,
        eos_id: int = 3,
    ):
        self.a = BinarizedSide(os.path.join(bin_dir, f"{split}.{lang_a}"))
        self.b = BinarizedSide(os.path.join(bin_dir, f"{split}.{lang_b}"))
        if len(self.a) != len(self.b):
            raise ValueError("the two sides of the split have different lengths")
        self.n_pairs = len(self.a)
        self.tag_a = tag_ids[lang_a]
        self.tag_b = tag_ids[lang_b]
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        la, lb = self.a.lengths, self.b.lengths
        # +2 on the source for the language tag and </s>; +1 on the target for <s> (or </s>).
        self.src_lens = np.concatenate([la + 2, lb + 2])
        self.tgt_lens = np.concatenate([lb + 1, la + 1])

    def __len__(self) -> int:
        return 2 * self.n_pairs

    def example(self, e: int) -> Tuple[np.ndarray, np.ndarray, int]:
        """Returns (source ids, target ids, target-language tag id), all raw."""
        if e < self.n_pairs:
            return self.a[e], self.b[e], self.tag_b
        p = e - self.n_pairs
        return self.b[p], self.a[p], self.tag_a

    def collate(self, indices: Sequence[int]) -> Dict[str, torch.Tensor]:
        examples = [self.example(int(e)) for e in indices]
        s_max = max(len(s) for s, _, _ in examples) + 2
        t_max = max(len(t) for _, t, _ in examples) + 1
        n = len(examples)
        src = np.full((n, s_max), self.pad_id, dtype=np.int64)
        tgt_in = np.full((n, t_max), self.pad_id, dtype=np.int64)
        tgt_out = np.full((n, t_max), self.pad_id, dtype=np.int64)
        for i, (s, t, tag) in enumerate(examples):
            src[i, 0] = tag
            src[i, 1 : 1 + len(s)] = s
            src[i, 1 + len(s)] = self.eos_id
            tgt_in[i, 0] = self.bos_id
            tgt_in[i, 1 : 1 + len(t)] = t
            tgt_out[i, : len(t)] = t
            tgt_out[i, len(t)] = self.eos_id
        return {
            "src": torch.from_numpy(src),
            "tgt_in": torch.from_numpy(tgt_in),
            "tgt_out": torch.from_numpy(tgt_out),
        }


def make_batches(
    src_lens: np.ndarray,
    tgt_lens: np.ndarray,
    max_tokens: int,
    max_sentences: int = 512,
    bucket_size: int = 100_000,
    seed: int = 0,
    epoch: int = 0,
    shuffle: bool = True,
) -> List[np.ndarray]:
    """Token-based batching over length-sorted buckets.

    1. shuffle all examples (seeded by seed and epoch),
    2. cut the shuffled stream into buckets of `bucket_size` examples,
    3. sort each bucket by length and pack consecutive examples into batches
       whose padded size (n_sentences * longest sequence) is <= max_tokens,
    4. shuffle the order of the batches.

    Sentences longer than max_tokens on their own are placed in a batch of one.
    """
    n = len(src_lens)
    cost = np.maximum(src_lens, tgt_lens).astype(np.int64)
    rng = np.random.default_rng([int(seed), int(epoch)])
    order = rng.permutation(n) if shuffle else np.arange(n)
    if not shuffle:
        bucket_size = n  # one global sort: tightest padding for evaluation

    batches: List[np.ndarray] = []
    for start in range(0, n, max(1, bucket_size)):
        bucket = order[start : start + bucket_size]
        bucket = bucket[np.argsort(cost[bucket], kind="stable")]
        bucket_cost = cost[bucket].tolist()
        begin, longest = 0, 0
        for i, c in enumerate(bucket_cost):
            size = i - begin
            new_longest = max(longest, c)
            if size > 0 and ((size + 1) * new_longest > max_tokens or size + 1 > max_sentences):
                batches.append(bucket[begin:i])
                begin, new_longest = i, c
            longest = new_longest
        if begin < len(bucket):
            batches.append(bucket[begin:])

    if shuffle:
        perm = rng.permutation(len(batches))
        batches = [batches[i] for i in perm]
    return batches


class BatchDataset(Dataset):
    """Map-style dataset whose item i is the already-collated batch i.

    Use with DataLoader(batch_size=None) so workers do the padding.
    """

    def __init__(self, data: BidirectionalData, batches: List[np.ndarray]):
        self.data = data
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return self.data.collate(self.batches[i])
