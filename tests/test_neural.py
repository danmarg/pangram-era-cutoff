"""CPU tests for the neural trainer on a tiny random encoder: resume reproduces an uninterrupted run; seeds matter."""
import sys; sys.path.insert(0, ".")
import numpy as np, pytest, shutil
torch = pytest.importorskip("torch")
from transformers import BertConfig, BertModel
from era_cutoff.neural import TrainConfig, build_model, train, score


class Tok:   # tiny deterministic tokenizer: hash words into a small vocab
    def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
        ids = [[1 + hash_(w) % 200 for w in t.split()][:max_length] or [1] for t in texts]
        L = max(map(len, ids)); mask = [[1] * len(x) + [0] * (L - len(x)) for x in ids]
        return {"input_ids": torch.tensor([x + [0] * (L - len(x)) for x in ids]), "attention_mask": torch.tensor(mask)}


def hash_(w):  # stable across processes
    return sum(ord(c) * (i + 1) for i, c in enumerate(w))


def make(cfg):
    torch.manual_seed(123)        # a pretrained encoder loads deterministically; mimic that
    enc = BertModel(BertConfig(vocab_size=256, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32))
    return build_model(cfg, enc)


def data():
    rng = np.random.default_rng(0)
    h = [" ".join(rng.choice(list("abcdefgh"), 6)) for _ in range(40)]
    a = [" ".join(rng.choice(list("stuvwxyz"), 6)) for _ in range(40)]
    return h + a, [0] * 40 + [1] * 40


def run(tmp, seed, stop=None, cfgkw=None):
    cfg = TrainConfig(seed=seed, epochs=2, batch_size=8, lr=1e-3, ckpt_every=3, device="cpu", **(cfgkw or {}))
    texts, y = data(); m = make(cfg)
    train(m, Tok(), texts, y, cfg, tmp, log=lambda *_: None, stop_after_step=stop)
    return m, cfg


def test_resume_matches_uninterrupted(tmp_path):
    a, cfg = run(tmp_path / "a", seed=1)
    run(tmp_path / "b", seed=1, stop=7)                       # interrupted mid-epoch, then resumed from checkpoint
    b = make(cfg); train(b, Tok(), *data(), cfg, tmp_path / "b", log=lambda *_: None)
    t = data()[0]
    assert np.allclose(score(a, Tok(), t, cfg), score(b, Tok(), t, cfg), atol=1e-5)


def test_seed_changes_result_and_same_seed_repeats(tmp_path):
    t = data()[0]
    s1 = score(run(tmp_path / "x", 1)[0], Tok(), t, TrainConfig(device="cpu"))
    s1b = score(run(tmp_path / "y", 1)[0], Tok(), t, TrainConfig(device="cpu"))
    s2 = score(run(tmp_path / "z", 2)[0], Tok(), t, TrainConfig(device="cpu"))
    assert np.allclose(s1, s1b, atol=1e-5) and not np.allclose(s1, s2, atol=1e-3)
