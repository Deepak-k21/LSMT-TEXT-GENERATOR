import torch

from lstm_textgen.data import SequenceDataset, make_dataloaders
from lstm_textgen.generate import filter_logits
from lstm_textgen.model import LSTMLanguageModel
from lstm_textgen.tokenizer import CharTokenizer


def test_forward_shapes():
    model = LSTMLanguageModel(vocab_size=30, embedding_dim=8, hidden_dim=16, num_layers=2)
    x = torch.randint(0, 30, (4, 10))
    logits, (h, c) = model(x)
    assert logits.shape == (4, 10, 30)
    assert h.shape == c.shape == (2, 4, 16)


def test_tied_weights_share_storage():
    model = LSTMLanguageModel(vocab_size=20, embedding_dim=16, hidden_dim=16, tie_weights=True)
    assert model.head.weight.data_ptr() == model.embedding.weight.data_ptr()


def test_sequence_dataset_targets_are_shifted():
    ids = torch.arange(20)
    ds = SequenceDataset(ids, seq_len=5, stride=2)
    x, y = ds[1]
    assert torch.equal(x, torch.arange(2, 7))
    assert torch.equal(y, torch.arange(3, 8))


def test_dataloaders_split():
    text = "abcdefghij" * 50
    tok = CharTokenizer.fit(text)
    train, val = make_dataloaders(text, tok, seq_len=10, batch_size=8, val_split=0.2)
    assert val is not None
    x, y = next(iter(train))
    assert x.shape[1] == 10 and y.shape == x.shape


def test_filter_logits_top_k_and_top_p():
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    k = filter_logits(logits, top_k=2)
    assert torch.isinf(k[2:]).all() and torch.isfinite(k[:2]).all()
    p = filter_logits(logits, top_p=0.5)
    assert torch.isfinite(p[0]) and torch.isinf(p[-1])
