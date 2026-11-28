import json

import pytest

from lstm_textgen.cli import main
from lstm_textgen.generate import TextGenerator
from lstm_textgen.train import train


def test_train_and_generate(tiny_config, tmp_path):
    summary = train(tiny_config)
    ckpt_dir = tmp_path / "ckpt"
    assert (ckpt_dir / "best.pt").exists()
    assert (ckpt_dir / "last.pt").exists()
    assert summary["epochs_run"] == 2
    history = json.loads((ckpt_dir / "history.json").read_text())
    assert history["history"][-1]["train_loss"] < history["history"][0]["train_loss"] + 1.0

    gen = TextGenerator.from_checkpoint(ckpt_dir / "best.pt", device="cpu")
    out = gen.generate("the quick", length=40, temperature=0.8, seed=1)
    assert out.startswith("the quick") and len(out) == len("the quick") + 40
    # Same seed -> same text.
    assert out == gen.generate("the quick", length=40, temperature=0.8, seed=1)
    # Greedy decoding works.
    assert len(gen.generate("the", length=10, temperature=0)) == 13


def test_training_reduces_loss(tiny_config):
    cfg = tiny_config.update(epochs=8, learning_rate=0.01)
    summary = train(cfg)
    first, last = summary["history"][0]["train_loss"], summary["history"][-1]["train_loss"]
    assert last < first


def test_resume(tiny_config, tmp_path):
    train(tiny_config)
    summary = train(tiny_config.update(epochs=1), resume=str(tmp_path / "ckpt" / "last.pt"))
    assert summary["history"][0]["epoch"] == 3


def test_word_level(tiny_config):
    summary = train(tiny_config.update(tokenizer="word", seq_len=8, lowercase=True))
    gen = TextGenerator.from_checkpoint(summary["checkpoint"], device="cpu")
    assert gen.generate("the lazy", length=5, seed=0).startswith("the lazy")


def test_cli(tiny_config, tmp_path, capsys):
    cfg_path = tmp_path / "cfg.json"
    tiny_config.save(cfg_path)
    assert main(["train", "--config", str(cfg_path), "--epochs", "1"]) == 0
    ckpt = str(tmp_path / "ckpt" / "best.pt")
    assert main(["generate", "--checkpoint", ckpt, "--prompt", "the", "--length", "20", "--seed", "3"]) == 0
    assert capsys.readouterr().out.strip().startswith("the")


def test_invalid_config(tiny_config):
    with pytest.raises(ValueError):
        tiny_config.update(tie_weights=True).validate()
    with pytest.raises(ValueError):
        tiny_config.update(not_a_key=1)
