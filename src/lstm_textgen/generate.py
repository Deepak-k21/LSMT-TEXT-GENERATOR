"""Autoregressive sampling with temperature, top-k and nucleus (top-p) filtering."""

from __future__ import annotations

from pathlib import Path

import torch

from lstm_textgen.checkpoint import load_checkpoint
from lstm_textgen.model import LSTMLanguageModel
from lstm_textgen.tokenizer import BaseTokenizer
from lstm_textgen.utils import resolve_device


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Mask logits outside the top-k / top-p set with -inf. logits: (vocab,)."""
    logits = logits.clone()
    if top_k and 0 < top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum > top_p
        remove[1:] = remove[:-1].clone()  # keep the first token that crosses the threshold
        remove[0] = False
        logits[sorted_idx[remove]] = float("-inf")
    return logits


@torch.no_grad()
def sample(
    model: LSTMLanguageModel,
    tokenizer: BaseTokenizer,
    prompt: str = "",
    length: int = 200,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int | None = None,
    device: torch.device | str = "cpu",
) -> str:
    """Generate `length` new tokens after `prompt`. Returns prompt + continuation."""
    if temperature < 0:
        raise ValueError("temperature must be >= 0 (0 means greedy)")
    model.eval()
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()

    ids = tokenizer.encode(prompt) if prompt else []
    if not ids:
        start = torch.randint(0, tokenizer.vocab_size, (1,), generator=gen).item()
        ids = [start]
        prompt_out = tokenizer.decode(ids)
    else:
        prompt_out = prompt

    # Warm up the hidden state on the prompt, then feed one token at a time.
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, hidden = model(x)
    next_logits = logits[0, -1]
    out_ids: list[int] = []
    for _ in range(length):
        if temperature == 0:
            nxt = int(torch.argmax(next_logits))
        else:
            filtered = filter_logits(next_logits / temperature, top_k=top_k, top_p=top_p)
            probs = torch.softmax(filtered, dim=-1).cpu()
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        out_ids.append(nxt)
        logits, hidden = model(torch.tensor([[nxt]], device=device), hidden)
        next_logits = logits[0, -1]

    continuation = tokenizer.decode(out_ids)
    if tokenizer.kind == "word" and continuation and not continuation[0] in ".,!?;:'\n":
        continuation = " " + continuation
    return prompt_out + continuation


class TextGenerator:
    """Convenience wrapper: load a checkpoint once, generate many times."""

    def __init__(self, model: LSTMLanguageModel, tokenizer: BaseTokenizer, device: torch.device | str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto") -> TextGenerator:
        dev = resolve_device(device)
        model, tokenizer, _ = load_checkpoint(path, device=dev)
        return cls(model, tokenizer, dev)

    def generate(
        self,
        prompt: str = "",
        length: int = 200,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> str:
        return sample(
            self.model,
            self.tokenizer,
            prompt=prompt,
            length=length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            device=self.device,
        )
