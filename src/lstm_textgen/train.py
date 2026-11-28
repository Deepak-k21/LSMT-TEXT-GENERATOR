"""Training loop with validation, perplexity, early stopping and checkpointing."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from lstm_textgen.checkpoint import load_checkpoint, save_checkpoint
from lstm_textgen.config import TrainConfig
from lstm_textgen.data import load_corpus, make_dataloaders
from lstm_textgen.generate import sample
from lstm_textgen.model import LSTMLanguageModel
from lstm_textgen.tokenizer import build_tokenizer
from lstm_textgen.utils import get_logger, resolve_device, set_seed

log = get_logger()


@torch.no_grad()
def evaluate(model: LSTMLanguageModel, loader, device: torch.device) -> float:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        total += loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
        count += y.numel()
    return total / max(count, 1)


def train(config: TrainConfig, resume: str | None = None) -> dict:
    """Train a model according to `config`. Returns a summary dict (also written to disk)."""
    config.validate()
    set_seed(config.seed)
    device = resolve_device(config.device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    text = load_corpus(config.data_path)
    start_epoch = 1
    optimizer_state = None
    if resume:
        model, tokenizer, state = load_checkpoint(resume, device=device)
        start_epoch = state.get("epoch", 0) + 1
        optimizer_state = state.get("optimizer_state")
        log.info("Resumed from %s (epoch %d)", resume, start_epoch - 1)
    else:
        tokenizer = build_tokenizer(text, config.tokenizer, lowercase=config.lowercase, min_freq=config.min_freq)
        model = LSTMLanguageModel(
            vocab_size=tokenizer.vocab_size,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            tie_weights=config.tie_weights,
        ).to(device)

    train_loader, val_loader = make_dataloaders(
        text,
        tokenizer,
        seq_len=config.seq_len,
        batch_size=config.batch_size,
        val_split=config.val_split,
        stride=config.stride,
        seed=config.seed,
    )
    log.info(
        "Corpus: %d chars | vocab: %d (%s) | train windows: %d | val windows: %d",
        len(text),
        tokenizer.vocab_size,
        tokenizer.kind,
        len(train_loader.dataset),
        len(val_loader.dataset) if val_loader else 0,
    )
    log.info("Model: %s parameters on %s", f"{model.num_parameters():,}", device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    loss_fn = nn.CrossEntropyLoss()

    tokenizer.save(out_dir / "tokenizer.json")
    config.save(out_dir / "config.json")

    history: list[dict] = []
    best_val = math.inf
    bad_epochs = 0
    end_epoch = start_epoch + config.epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        t0 = time.time()
        running, steps = 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            running += loss.item()
            steps += 1
            if config.log_every and step % config.log_every == 0:
                log.info("epoch %d step %d | loss %.4f", epoch, step, running / steps)
            if config.max_steps_per_epoch and step >= config.max_steps_per_epoch:
                break

        train_loss = running / max(steps, 1)
        val_loss = evaluate(model, val_loader, device) if val_loader else train_loss
        scheduler.step(val_loss)
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_perplexity": round(math.exp(min(val_loss, 50)), 2),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 1),
        }
        history.append(record)
        log.info(
            "epoch %d/%d | train %.4f | val %.4f | ppl %.2f | %.1fs",
            epoch, end_epoch, train_loss, val_loss, record["val_perplexity"], record["seconds"],
        )

        metrics = {"train_loss": train_loss, "val_loss": val_loss}
        save_checkpoint(out_dir / "last.pt", model, tokenizer, config.to_dict(), optimizer, epoch, metrics)
        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            save_checkpoint(out_dir / "best.pt", model, tokenizer, config.to_dict(), optimizer, epoch, metrics)
            log.info("New best model saved (val %.4f)", val_loss)
        else:
            bad_epochs += 1

        if config.sample_every_epoch:
            preview = sample(
                model, tokenizer, prompt=config.sample_prompt, length=config.sample_length,
                temperature=0.8, seed=config.seed, device=device,
            )
            log.info("Sample:\n%s\n%s", preview, "-" * 60)

        if config.patience and bad_epochs >= config.patience:
            log.info("Early stopping: no val improvement for %d epochs", config.patience)
            break

    summary = {
        "best_val_loss": round(best_val, 4),
        "best_val_perplexity": round(math.exp(min(best_val, 50)), 2),
        "epochs_run": len(history),
        "history": history,
        "checkpoint": str(out_dir / "best.pt"),
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Done. Best val loss %.4f (ppl %.2f). Checkpoint: %s",
             best_val, summary["best_val_perplexity"], summary["checkpoint"])
    return summary
