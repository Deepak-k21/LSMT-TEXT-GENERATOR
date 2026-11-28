"""Corpus loading and next-token-prediction datasets."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from lstm_textgen.tokenizer import BaseTokenizer


def load_corpus(path: str | Path) -> str:
    """Read a UTF-8 text file, or every .txt file in a directory."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("**/*.txt"))
        if not files:
            raise FileNotFoundError(f"No .txt files found in {path}")
        text = "\n".join(f.read_text(encoding="utf-8") for f in files)
    elif path.is_file():
        text = path.read_text(encoding="utf-8")
    else:
        raise FileNotFoundError(f"Corpus not found: {path}")
    text = text.replace("\r\n", "\n")
    if not text.strip():
        raise ValueError(f"Corpus at {path} is empty")
    return text


class SequenceDataset(Dataset):
    """Sliding windows over a token stream: input x[t:t+L], target x[t+1:t+L+1]."""

    def __init__(self, ids: torch.Tensor, seq_len: int, stride: int = 1) -> None:
        if ids.numel() <= seq_len:
            raise ValueError(
                f"Need more than seq_len={seq_len} tokens, got {ids.numel()}. "
                "Use a larger corpus or a smaller seq_len."
            )
        self.ids = ids
        self.seq_len = seq_len
        self.starts = range(0, ids.numel() - seq_len, stride)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[idx]
        chunk = self.ids[s : s + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


def make_dataloaders(
    text: str,
    tokenizer: BaseTokenizer,
    seq_len: int,
    batch_size: int,
    val_split: float = 0.1,
    stride: int = 1,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader | None]:
    """Split the token stream contiguously (no leakage) into train/val loaders."""
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n_val = int(ids.numel() * val_split)
    val_loader = None
    if n_val > seq_len + 1:
        train_ids, val_ids = ids[:-n_val], ids[-n_val:]
        val_ds = SequenceDataset(val_ids, seq_len, stride=seq_len)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    else:
        train_ids = ids
    train_ds = SequenceDataset(train_ids, seq_len, stride=stride)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)
    return train_loader, val_loader
