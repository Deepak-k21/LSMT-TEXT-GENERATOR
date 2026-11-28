"""Character- and word-level tokenizers with JSON persistence."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

UNK = "<unk>"

# Words, or any single non-space symbol (punctuation), or newlines.
_WORD_RE = re.compile(r"\n|[A-Za-z0-9']+|[^\sA-Za-z0-9']")


class BaseTokenizer:
    kind: str = "base"

    def __init__(self, vocab: list[str], lowercase: bool = False) -> None:
        if len(vocab) != len(set(vocab)):
            raise ValueError("vocab contains duplicates")
        self.vocab = list(vocab)
        self.lowercase = lowercase
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}

    def __len__(self) -> int:
        return len(self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _prep(self, text: str) -> str:
        return text.lower() if self.lowercase else text

    def tokenize(self, text: str) -> list[str]:
        raise NotImplementedError

    def detokenize(self, tokens: list[str]) -> str:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        unk = self.stoi.get(UNK)
        ids = []
        for tok in self.tokenize(self._prep(text)):
            idx = self.stoi.get(tok, unk)
            if idx is not None:
                ids.append(idx)
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.detokenize([self.vocab[i] for i in ids])

    def to_dict(self) -> dict:
        return {"kind": self.kind, "vocab": self.vocab, "lowercase": self.lowercase}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def from_dict(data: dict) -> BaseTokenizer:
        cls = {"char": CharTokenizer, "word": WordTokenizer}[data["kind"]]
        return cls(data["vocab"], lowercase=data.get("lowercase", False))

    @staticmethod
    def load(path: str | Path) -> BaseTokenizer:
        return BaseTokenizer.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class CharTokenizer(BaseTokenizer):
    kind = "char"

    @classmethod
    def fit(cls, text: str, lowercase: bool = False) -> CharTokenizer:
        text = text.lower() if lowercase else text
        return cls(sorted(set(text)), lowercase=lowercase)

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def detokenize(self, tokens: list[str]) -> str:
        return "".join(tokens)


class WordTokenizer(BaseTokenizer):
    kind = "word"

    @classmethod
    def fit(cls, text: str, lowercase: bool = True, min_freq: int = 1) -> WordTokenizer:
        text = text.lower() if lowercase else text
        counts = Counter(_WORD_RE.findall(text))
        vocab = [UNK] + sorted(tok for tok, c in counts.items() if c >= min_freq)
        return cls(vocab, lowercase=lowercase)

    def tokenize(self, text: str) -> list[str]:
        return _WORD_RE.findall(text)

    def detokenize(self, tokens: list[str]) -> str:
        out = ""
        for tok in tokens:
            if tok == "\n":
                out = out.rstrip(" ") + "\n"
            elif re.fullmatch(r"[.,!?;:)\]}'\"]", tok) or not out or out.endswith(("\n", "(", "[")):
                out += tok
            else:
                out += " " + tok
        return out


def build_tokenizer(text: str, kind: str = "char", lowercase: bool = False, min_freq: int = 1) -> BaseTokenizer:
    if kind == "char":
        return CharTokenizer.fit(text, lowercase=lowercase)
    if kind == "word":
        return WordTokenizer.fit(text, lowercase=lowercase, min_freq=min_freq)
    raise ValueError(f"Unknown tokenizer kind: {kind}")
