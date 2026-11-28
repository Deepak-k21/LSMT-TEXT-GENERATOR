# LSTM Text Generator

[![CI](https://github.com/Deepak-k21/LSMT-TEXT-GENERATOR/actions/workflows/ci.yml/badge.svg)](https://github.com/Deepak-k21/LSMT-TEXT-GENERATOR/actions/workflows/ci.yml)

An end-to-end, production-style **LSTM language model** in PyTorch. Train it on any plain-text corpus,
then generate new text from the command line, from Python, or from a small web app.

| | |
|---|---|
| **Company** | CODETECH IT SOLUTIONS |
| **Name** | DEEPAK K |
| **Intern ID** | CT08GMD |
| **Domain** | Artificial Intelligence |
| **Batch duration** | December 25th, 2024 to January 25th, 2025 |
| **Mentor** | NEELA SANTHOSH |

## Features

- **Character- or word-level** tokenization (with `<unk>`, lowercasing and min-frequency pruning)
- **Stacked LSTM** with dropout, optional weight tying, forget-gate bias init and gradient clipping
- **Training pipeline**: contiguous train/val split (no leakage), AdamW, LR-on-plateau scheduling,
  perplexity tracking, early stopping, atomic `best.pt` / `last.pt` checkpoints and resume
- **Sampling**: temperature, greedy (`temperature=0`), top-k and nucleus (top-p), reproducible seeds
- **Interfaces**: `lstm-textgen` CLI, Python API, and a FastAPI REST API + browser UI
- YAML/JSON configs with CLI overrides, unit + end-to-end tests, GitHub Actions CI, Dockerfile
- A bundled ~100 KB public-domain corpus (Shakespeare) so it works out of the box

## Project structure

```
├── src/lstm_textgen/
│   ├── config.py       # TrainConfig dataclass (YAML/JSON + overrides + validation)
│   ├── tokenizer.py    # CharTokenizer / WordTokenizer, save & load
│   ├── data.py         # corpus loading, sliding-window dataset, train/val loaders
│   ├── model.py        # LSTMLanguageModel
│   ├── train.py        # training loop, evaluation, early stopping, checkpoints
│   ├── generate.py     # temperature / top-k / top-p sampling, TextGenerator
│   ├── checkpoint.py   # self-contained checkpoints (weights + tokenizer + config)
│   ├── app.py          # FastAPI app (REST API + web UI)
│   └── cli.py          # `lstm-textgen train | generate | serve`
├── configs/            # default.yaml, quick.yaml, word.yaml
├── data/sample.txt     # bundled training corpus
├── scripts/download_data.py   # fetch the full Tiny Shakespeare corpus (1.1 MB)
├── tests/              # pytest suite
├── Dockerfile, Makefile, pyproject.toml, requirements.txt
```

## Quick start

```bash
git clone https://github.com/Deepak-k21/LSMT-TEXT-GENERATOR.git
cd LSMT-TEXT-GENERATOR
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[serve]"            # or: pip install -r requirements.txt && pip install -e .

# 1. Smoke test (< 1 minute on CPU)
lstm-textgen train --config configs/quick.yaml
lstm-textgen generate --checkpoint checkpoints/quick/best.pt --prompt "First Citizen:" --length 300

# 2. Full training run (better text; a few minutes per epoch on CPU, much faster on GPU)
lstm-textgen train --config configs/default.yaml
lstm-textgen generate --prompt "ROMEO:" --length 500 --temperature 0.7

# 3. Web demo at http://127.0.0.1:8000
lstm-textgen serve --checkpoint checkpoints/best.pt
```

`python -m lstm_textgen ...` works the same as `lstm-textgen ...`. The `Makefile` has shortcuts
(`make quick`, `make train`, `make generate`, `make serve`, `make test`).

## Training on your own text

Point `data_path` at a `.txt` file, or at a directory (all `.txt` files inside are concatenated):

```bash
lstm-textgen train --data-path my_books/ --tokenizer word --lowercase true --epochs 30 --output-dir checkpoints/books
```

Every field in `TrainConfig` is available as a flag (`--hidden-dim 512`, `--num-layers 3`, `--seq-len 200`, ...),
and flags override values from `--config`. Resume an interrupted run with `--resume checkpoints/last.pt`.

Key hyperparameters:

| Option | Default | Notes |
|---|---|---|
| `tokenizer` | `char` | `char` learns spelling and formatting; `word` gives more fluent words with a smaller vocabulary of context |
| `seq_len` | 100 | Tokens of context per training window (backprop-through-time length) |
| `hidden_dim` / `num_layers` | 256 / 2 | Model capacity |
| `dropout` | 0.2 | Raise it (0.3–0.5) if val loss climbs while train loss falls |
| `stride` | 1 | Step between windows; larger values make epochs faster |
| `patience` | 5 | Early stopping on validation loss (0 disables) |
| `max_steps_per_epoch` | 0 | Cap steps per epoch, useful for quick experiments |
| `device` | `auto` | Picks CUDA, then Apple MPS, then CPU |

Each run writes to `output_dir`: `best.pt`, `last.pt`, `tokenizer.json`, `config.json` and `history.json`
(loss and perplexity per epoch).

## Generating text

```bash
lstm-textgen generate --checkpoint checkpoints/best.pt \
  --prompt "To be" --length 400 --temperature 0.8 --top-k 40 --num-samples 3 --seed 7
```

- `--temperature`: `0` = greedy, `0.5–0.8` = focused, `1.0+` = creative/noisy
- `--top-k` / `--top-p`: restrict sampling to the k most likely tokens / the smallest set with cumulative probability p

### Python API

```python
from lstm_textgen import TextGenerator, TrainConfig
from lstm_textgen.train import train

summary = train(TrainConfig(data_path="data/sample.txt", epochs=5))
gen = TextGenerator.from_checkpoint(summary["checkpoint"])
print(gen.generate("ROMEO:", length=300, temperature=0.7, top_p=0.9))
```

### REST API

```bash
curl -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" \
  -d '{"prompt": "ROMEO:", "length": 200, "temperature": 0.8, "top_k": 0, "top_p": 1.0, "seed": 42}'
```

`GET /health` reports the loaded model; interactive docs are at `/docs`.

## Docker

```bash
docker build -t lstm-textgen .        # trains a small model during the build
docker run -p 8000:8000 lstm-textgen
# or serve your own checkpoint:
docker run -p 8000:8000 -v $PWD/checkpoints:/app/checkpoints lstm-textgen
```

## How it works

1. **Tokenize** the corpus into integer ids (characters or words).
2. **Window** the id stream into overlapping sequences; the target is the input shifted by one token.
3. **Model**: `Embedding → LSTM × N → Dropout → Linear` produces a distribution over the next token at every position.
4. **Train** with cross-entropy (equivalently, minimise perplexity) on the training split, and select the
   checkpoint with the lowest validation loss.
5. **Generate** autoregressively: run the prompt through the LSTM to build up its hidden state, then repeatedly
   sample the next token from the (temperature-scaled, filtered) softmax and feed it back in.

Example output after ~2 minutes of CPU training (600 steps, val perplexity ≈ 5.7):

```
KING:
I dest in the peon, and mo made them have with he are of that his, sir, with dind
He mo peadies beterping his mookise in mut the greplors to the rede
```

Train longer (`configs/default.yaml`, or the full corpus via `python scripts/download_data.py`) and the
output becomes much more coherent.

## Development

```bash
pip install -e ".[dev]"
pytest -q              # unit + end-to-end tests (trains tiny models, ~5 s)
ruff check src tests
```

## License

MIT. The bundled corpus is an excerpt of the public-domain Tiny Shakespeare dataset.
