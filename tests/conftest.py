import pytest

from lstm_textgen.config import TrainConfig

CORPUS = (
    "the quick brown fox jumps over the lazy dog.\n"
    "a lazy dog sleeps while the quick fox runs.\n"
) * 20


@pytest.fixture
def corpus_file(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(CORPUS, encoding="utf-8")
    return path


@pytest.fixture
def tiny_config(corpus_file, tmp_path):
    return TrainConfig(
        data_path=str(corpus_file),
        seq_len=16,
        embedding_dim=16,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        batch_size=32,
        epochs=2,
        stride=4,
        output_dir=str(tmp_path / "ckpt"),
        log_every=0,
        sample_every_epoch=False,
        device="cpu",
    )
