"""Greedy / beam search and decoder KV-cache equivalence."""
import pytest
import torch
from torch.testing import assert_close

from conftest import random_src
from src.decode import beam_search, generate, greedy_decode

LENGTHS = [7, 12, 3, 9, 5]


@pytest.mark.parametrize("use_cache", [True, False])
def test_beam_size_one_equals_greedy(tiny_model, use_cache):
    src = random_src(64, LENGTHS)
    greedy = greedy_decode(tiny_model, src, use_cache=use_cache)
    beam = beam_search(tiny_model, src, beam_size=1, use_cache=use_cache)  # direct call, not generate()
    assert beam == greedy
    assert len({tuple(h) for h in greedy}) > 1  # outputs depend on the source


def test_incremental_decoding_matches_full_decoding(tiny_model):
    src = random_src(64, [6, 10])
    memory, src_mask = tiny_model.encode(src)
    tgt = torch.tensor([[2, 5, 9, 14, 20, 33, 41, 50], [2, 7, 7, 8, 60, 12, 13, 4]])
    full = tiny_model.decode(tgt, memory, src_mask)

    cache = tiny_model.init_cache()
    steps = [tiny_model.decode(tgt[:, i : i + 1], memory, src_mask, cache) for i in range(tgt.size(1))]
    assert_close(torch.cat(steps, dim=1), full, atol=1e-4, rtol=1e-4)
    assert cache["pos"] == tgt.size(1)

    # Several tokens at once, then one at a time (exercises the chunk mask).
    cache = tiny_model.init_cache()
    first = tiny_model.decode(tgt[:, :3], memory, src_mask, cache)
    rest = [tiny_model.decode(tgt[:, i : i + 1], memory, src_mask, cache) for i in range(3, tgt.size(1))]
    assert_close(torch.cat([first] + rest, dim=1), full, atol=1e-4, rtol=1e-4)


def test_greedy_with_and_without_cache_agree(tiny_model):
    src = random_src(64, LENGTHS)
    assert greedy_decode(tiny_model, src, use_cache=True) == greedy_decode(tiny_model, src, use_cache=False)


def test_beam_search_with_and_without_cache_agree(tiny_model):
    """Beam 4 re-orders the cache between steps, so this covers reorder_cache."""
    src = random_src(64, LENGTHS)
    with_cache, s1 = beam_search(tiny_model, src, beam_size=4, use_cache=True, return_scores=True)
    without, s2 = beam_search(tiny_model, src, beam_size=4, use_cache=False, return_scores=True)
    assert with_cache == without
    assert_close(torch.tensor(s1), torch.tensor(s2), atol=1e-4, rtol=1e-4)


def test_hypotheses_contain_no_special_tokens_and_respect_length_cap(tiny_model):
    src = random_src(64, LENGTHS)
    for hyps in (
        greedy_decode(tiny_model, src, max_len_a=0.0, max_len_b=3),
        beam_search(tiny_model, src, beam_size=3, max_len_a=0.0, max_len_b=3),
    ):
        assert len(hyps) == len(LENGTHS)
        for h in hyps:
            assert len(h) <= 2  # cap of 3 tokens includes </s>
            assert not {0, 2, 3} & set(h)


def test_beam_results_do_not_depend_on_batch_composition(tiny_model):
    src = random_src(64, LENGTHS)
    batched = beam_search(tiny_model, src, beam_size=4)
    for i, n in enumerate(LENGTHS):
        solo = beam_search(tiny_model, src[i : i + 1, :n], beam_size=4)
        assert solo[0] == batched[i]


def test_generate_dispatch(tiny_model):
    src = random_src(64, LENGTHS)
    assert generate(tiny_model, src, beam_size=1) == greedy_decode(tiny_model, src)
    assert generate(tiny_model, src, beam_size=3) == beam_search(tiny_model, src, beam_size=3)
