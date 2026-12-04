"""
Training utilities for the BTX and PHATGOOSE recipes. Callers configure logging.

    get_batch = training.sampler(pools, seq_len=2048, seed=0, device="cuda")
    optimizer = training.adamw(model, lr=1e-4, weight_decay=0.1)
    scheduler = LambdaLR(optimizer, functools.partial(training.cosine, steps=1000, warmup=100))
    training.train(model, optimizer, scheduler, get_batch, steps=1000, batch_size=32, micro_batch=4)
"""

import logging
import math
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LRScheduler

import gpt  # code/gpt.py; callers put code/ on the import path

logger = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor]  # (inputs, targets), both [batch, seq_len] int64
AuxLoss = Callable[[torch.nn.Module], torch.Tensor]


def sampler(
    pools: Sequence[np.ndarray],
    seq_len: int,
    seed: int,
    device: str,
    weights: Sequence[float] | None = None,
) -> Callable[[int], Batch]:
    """get_batch(n): n random token windows, each from a pool drawn with probabilities `weights`
    (uniform if None). Targets are the inputs shifted by one token."""
    if min(len(pool) for pool in pools) <= seq_len:
        raise ValueError(f"every pool needs more than seq_len={seq_len} tokens")
    rng = np.random.default_rng(seed)

    def get_batch(n: int) -> Batch:
        rows = []
        for _ in range(n):
            pool = pools[rng.choice(len(pools), p=weights)]
            start = rng.integers(len(pool) - seq_len)  # every start whose window fits
            rows.append(pool[start : start + seq_len + 1])
        tokens = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        return tokens[:, :-1], tokens[:, 1:]

    return get_batch


# Schedules: fraction of the peak learning rate at 0-indexed `step`, for LambdaLR. Decays end at
# step == steps, one step after the last update, as in PyTorch and Hugging Face schedules.


def linear(step: int, *, steps: int, warmup: int) -> float:
    """Linear warmup to 1, then linear decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 1 - (step - warmup) / max(1, steps - warmup)


def cosine(step: int, *, steps: int, warmup: int, final: float = 0.1) -> float:
    """Linear warmup to 1, then cosine decay to `final`. BTX (arXiv 2403.07816, sec. 4.1.2): peak 1e-4,
    warmup 100, final 0.1."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2


def constant(step: int, *, warmup: int) -> float:
    """Linear warmup from 0, then 1. PHATGOOSE (arXiv 2402.05859, sec. 4.1; official code
    constant_with_warmup): peak 5e-3, warmup int(0.06 * steps)."""
    return min(1.0, step / warmup) if warmup else 1.0


def adamw(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """AdamW over the muP groups (gpt.optimizer_groups), each at lr * lr_mult. Frozen parameters get no
    gradient, so they are never updated or decayed. Weight decay: BTX 0.1, PHATGOOSE 0."""
    groups = [{**group, "lr": lr * group["lr_mult"]} for group in gpt.optimizer_groups(model, weight_decay)]
    fused = next(model.parameters()).is_cuda  # local CPU tests run torch 2.1, whose fused AdamW needs CUDA
    return torch.optim.AdamW(groups, betas=betas, fused=fused)


def train(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    get_batch: Callable[[int], Batch],
    *,
    steps: int,
    batch_size: int,
    micro_batch: int,
    aux_loss: AuxLoss | None = None,
    clip: float = 1.0,
    log_every: int = 10,
    on_step: Callable[[int], None] | None = None,
) -> list[float]:
    """Minimize next-token cross-entropy plus aux_loss(model) with bf16 autocast, gradient accumulation and
    gradient-norm clipping, calling on_step(completed_steps) after each step (e.g. to score dev). The logged
    seconds are training time: on_step's time is excluded. `optimizer` comes from adamw(). Returns each step's
    mean cross-entropy. Raises RuntimeError if a gradient is NaN or infinite."""
    if batch_size % micro_batch:
        raise ValueError(f"batch_size {batch_size} is not a multiple of micro_batch {micro_batch}")
    accum = batch_size // micro_batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses, seconds = [], 0.0
    on_cuda = next(model.parameters()).is_cuda
    for step in range(steps):
        start = time.perf_counter()
        base_lr = optimizer.param_groups[0]["lr"] / optimizer.param_groups[0]["lr_mult"]
        step_loss = step_aux = 0.0
        for _ in range(accum):
            loss, aux = _backward(model, *get_batch(micro_batch), aux_loss, scale=1 / accum)
            step_loss += loss / accum
            step_aux += aux / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)  # fail fast on NaN/inf
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        if on_cuda:
            torch.cuda.synchronize()  # CUDA runs asynchronously: count the optimizer's queued kernels here
        seconds += time.perf_counter() - start
        losses.append(step_loss)
        if (step + 1) % log_every == 0 or step + 1 == steps:
            logger.info(
                "step %d/%d | loss %.4f | aux %.4f | lr %.2e | %.0fs",
                step + 1,
                steps,
                step_loss,
                step_aux,
                base_lr,
                seconds,
            )
        if on_step is not None:
            on_step(step + 1)
    return losses


def _backward(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    aux_loss: AuxLoss | None,
    scale: float,
) -> tuple[float, float]:
    """Backpropagate (cross-entropy + aux) * scale for one micro-batch; return both losses."""
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        logits = model(x)
    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
    aux = aux_loss(model) if aux_loss else torch.zeros((), device=x.device)
    ((loss + aux) * scale).backward()
    return loss.item(), aux.item()
