"""Config, LR schedule, checkpoint averaging and exact resume (CPU)."""
import os
import shutil

import pytest
import torch
from torch.testing import assert_close

from conftest import ROOT, tiny_config
from src.average import average_checkpoints
from src.batching import save_binarized
from src.config import Config
from src.model import build_model
from src.train import lr_at, train


def test_configs_load_and_override():
    cfg = Config.from_yaml(os.path.join(ROOT, "configs", "base_small.yaml"), ["train.lr=5e-4", "model.d_model=256"])
    assert cfg.train.lr == pytest.approx(5e-4) and isinstance(cfg.train.lr, float)
    assert cfg.model.d_model == 256
    assert cfg.spm_path == os.path.join("data", "spm", "joint.model")
    tiny = Config.from_yaml(os.path.join(ROOT, "configs", "tiny_debug.yaml"))
    assert tiny.spm_path == os.path.join("data_tiny", "spm", "joint.model")
    assert tiny.model.vocab_size == tiny.tokenizer.vocab_size
    with pytest.raises(KeyError):
        Config.from_yaml(os.path.join(ROOT, "configs", "base_small.yaml"), ["train.not_a_key=1"])
    with pytest.raises(ValueError):
        Config.from_yaml(os.path.join(ROOT, "configs", "base_small.yaml"), ["train.hub_every=1500"])


def test_lr_schedule():
    peak, warmup = 1e-3, 10
    assert lr_at(1, peak, warmup) == pytest.approx(1e-4)
    assert lr_at(10, peak, warmup) == pytest.approx(peak)
    assert lr_at(40, peak, warmup) == pytest.approx(peak / 2)
    warm = [lr_at(s, peak, warmup) for s in range(1, 11)]
    assert warm == sorted(warm)


def test_checkpoint_averaging(tmp_path):
    paths, states = [], []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        state = build_model(tiny_config()).state_dict()
        path = tmp_path / f"ckpt_step{seed:07d}.pt"
        torch.save({"model": state, "config": {"model": {}}, "step": seed}, path)
        paths.append(str(path))
        states.append(state)
    avg = average_checkpoints(paths)
    name = "enc_layers.0.ff.fc1.weight"
    assert_close(avg["model"][name], sum(s[name] for s in states) / 3)
    assert avg["model"]["out_proj.weight"] is avg["model"]["embed.weight"]
    assert avg["averaged_steps"] == [1, 2, 3]
    model = build_model(tiny_config())
    model.load_state_dict(avg["model"])


def _prepare_data(root, tokenizer, pairs):
    data_dir = root / "data"
    (data_dir / "clean").mkdir(parents=True)
    (data_dir / "spm").mkdir()
    shutil.copyfile(tokenizer.model_path, data_dir / "spm" / "joint.model")
    dev, train_pairs = pairs[:16], pairs[16:]
    for lang, i in (("en", 0), ("fa", 1)):
        (data_dir / "clean" / f"dev.{lang}").write_text("\n".join(p[i] for p in dev) + "\n", encoding="utf-8")
        for name, split in (("train", train_pairs), ("dev", dev)):
            save_binarized(str(data_dir / "bin" / f"{name}.{lang}"), tokenizer.encode_batch([p[i] for p in split], lang))
    return data_dir


def _config(data_dir, out_dir, vocab_size, max_steps):
    cfg = Config()
    cfg.data.data_dir = str(data_dir)
    cfg.model = tiny_config(vocab_size)
    t = cfg.train
    t.out_dir = str(out_dir)
    t.device = "cpu"
    t.amp = False
    t.num_workers = 0
    t.max_steps = max_steps
    t.max_tokens = 120
    t.max_sentences = 64
    t.bucket_size = 1000
    t.accum = 2
    t.lr = 1e-3
    t.warmup_steps = 2
    t.log_every = 1
    t.save_every = 1000
    t.avg_every = 1000
    t.eval_every = 1000
    t.hub_every = 1000
    t.eval_sentences = 4
    t.eval_batch_size = 4
    return cfg.finalize()


def test_resume_is_exact(tmp_path, tokenizer, corpus_pairs):
    """6 uninterrupted steps == 3 steps, stop, resume, 3 more steps."""
    data_dir = _prepare_data(tmp_path, tokenizer, corpus_pairs)
    vocab = tokenizer.vocab_size

    straight = train(_config(data_dir, tmp_path / "run_a", vocab, 6))

    first = train(_config(data_dir, tmp_path / "run_b", vocab, 3))
    assert first["step"] == 3
    assert os.path.exists(tmp_path / "run_b" / "last.pt")
    resumed = train(_config(data_dir, tmp_path / "run_b", vocab, 6))

    assert straight["step"] == resumed["step"] == 6
    assert (straight["epoch"], straight["batch_in_epoch"]) == (resumed["epoch"], resumed["batch_in_epoch"])
    a = straight["model"].state_dict()
    b = resumed["model"].state_dict()
    for name in a:
        assert_close(a[name], b[name], atol=1e-6, rtol=0, msg=name)

    # A third call is a no-op: the run is already at max_steps.
    again = train(_config(data_dir, tmp_path / "run_b", vocab, 6))
    assert again["step"] == 6
