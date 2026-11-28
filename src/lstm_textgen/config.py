"""Training configuration, loadable from YAML or JSON and overridable from the CLI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainConfig:
    # Data
    data_path: str = "data/sample.txt"
    tokenizer: str = "char"  # "char" or "word"
    lowercase: bool = False
    min_freq: int = 1  # word tokenizer only: drop rarer words to <unk>
    seq_len: int = 100
    val_split: float = 0.1

    # Model
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    tie_weights: bool = False  # requires embedding_dim == hidden_dim

    # Optimisation
    batch_size: int = 64
    epochs: int = 20
    learning_rate: float = 2e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    patience: int = 5  # early stopping on val loss; 0 disables
    stride: int = 1  # step between training windows; larger = faster epochs
    max_steps_per_epoch: int = 0  # 0 = no limit

    # Runtime
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"
    output_dir: str = "checkpoints"
    log_every: int = 50
    sample_every_epoch: bool = True
    sample_prompt: str = ""
    sample_length: int = 200

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | Path) -> TrainConfig:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.from_dict(data)

    def update(self, **overrides: Any) -> TrainConfig:
        """Return a copy with every non-None override applied."""
        data = self.to_dict()
        for key, value in overrides.items():
            if value is None:
                continue
            if key not in data:
                raise ValueError(f"Unknown config key: {key}")
            data[key] = value
        return TrainConfig(**data)

    def validate(self) -> None:
        if self.tokenizer not in {"char", "word"}:
            raise ValueError("tokenizer must be 'char' or 'word'")
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if not 0.0 <= self.val_split < 1.0:
            raise ValueError("val_split must be in [0, 1)")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.tie_weights and self.embedding_dim != self.hidden_dim:
            raise ValueError("tie_weights requires embedding_dim == hidden_dim")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
