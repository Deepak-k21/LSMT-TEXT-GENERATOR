"""LSTM Text Generator: train an LSTM language model on any text and sample from it."""

from lstm_textgen.config import TrainConfig
from lstm_textgen.generate import TextGenerator
from lstm_textgen.model import LSTMLanguageModel
from lstm_textgen.tokenizer import CharTokenizer, WordTokenizer, build_tokenizer

__all__ = [
    "CharTokenizer",
    "LSTMLanguageModel",
    "TextGenerator",
    "TrainConfig",
    "WordTokenizer",
    "build_tokenizer",
]

__version__ = "1.0.0"
