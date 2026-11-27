"""Checks on a tiny random GPT; needs no downloaded models or data."""

import copy
import dataclasses
import functools

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

import gpt
import training

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)


def pools() -> list[np.ndarray]:
    """Two random uint16 token pools of different lengths."""
    rng = np.random.default_rng(0)
    return [rng.integers(TINY.vocab_size, size=n).astype(np.uint16) for n in (200, 300)]


def tiny_model(config: gpt.Config = TINY) -> gpt.GPT:
    torch.manual_seed(0)
    return gpt.GPT(config)


def run_train(
    model: gpt.GPT,
    *,
    steps: int = 4,
    warmup: int = 2,
    lr: float = 1e-2,
    weight_decay: float = 0.1,
    aux_loss: training.AuxLoss | None = None,
) -> list[float]:
    optimizer = training.adamw(model, lr=lr, weight_decay=weight_decay)
    scheduler = LambdaLR(optimizer, functools.partial(training.linear, steps=steps, warmup=warmup))
    get_batch = training.sampler(pools(), seq_len=TINY.block_size, seed=0, device="cpu")
    return training.train(
        model, optimizer, scheduler, get_batch, steps=steps, batch_size=4, micro_batch=2, aux_loss=aux_loss
    )


def reference_loop(model, pools, *, steps, batch_size, micro_batch, lr, warmup, weight_decay, seed) -> list[float]:
    """short_training.py's sampler, optimizer and train loop (sections 3-5), copied verbatim except
    on CPU and without fused AdamW."""
    device, seq_len = "cpu", model.config.block_size
    rng = np.random.default_rng(seed)

    def get_batch(n):
        rows = []
        for _ in range(n):
            pool = pools[rng.integers(len(pools))]
            start = rng.integers(len(pool) - seq_len - 1)
            rows.append(pool[start : start + seq_len + 1])
        xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        return xy[:, :-1], xy[:, 1:]

    optimizer = torch.optim.AdamW(gpt.optimizer_groups(model, weight_decay), lr=lr, betas=(0.9, 0.95), eps=1e-8)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        return lr * (1 - (step - warmup) / max(1, steps - warmup))

    accum = batch_size // micro_batch
    losses = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step) * group["lr_mult"]
        step_loss = 0.0
        for _ in range(accum):
            x, y = get_batch(micro_batch)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
            (loss / accum).backward()
            step_loss += loss.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss)
    return losses


def test_sampler_targets_are_inputs_shifted_by_one():
    get_batch = training.sampler([np.arange(100, dtype=np.uint16)], seq_len=16, seed=0, device="cpu")
    x, y = get_batch(3)
    assert x.shape == y.shape == (3, 16) and x.dtype == torch.int64
    assert torch.equal(y, x + 1)


def test_sampler_follows_weights():
    zeros, ones = np.zeros(100, dtype=np.uint16), np.ones(100, dtype=np.uint16)
    x, _ = training.sampler([zeros, ones], seq_len=16, seed=0, device="cpu", weights=[1.0, 0.0])(8)
    assert (x == 0).all()


def test_linear_schedule_endpoints():
    schedule = functools.partial(training.linear, steps=10, warmup=4)
    assert [schedule(0), schedule(3), schedule(10)] == [0.25, 1.0, 0.0]


def test_cosine_schedule_endpoints():
    schedule = functools.partial(training.cosine, steps=10, warmup=4, final=0.1)
    assert schedule(4) == 1.0
    assert schedule(10) == pytest.approx(0.1)


def test_constant_schedule():
    assert [training.constant(s, warmup=6) for s in (0, 3, 6, 50)] == [0.0, 0.5, 1.0, 1.0]
    assert training.constant(0, warmup=0) == 1.0


def test_adamw_groups_scale_lr_by_lr_mult():
    model = tiny_model(dataclasses.replace(TINY, width_mult=2.0))
    optimizer = training.adamw(model, lr=1e-3, weight_decay=0.1)
    assert sorted(group["lr"] for group in optimizer.param_groups) == [5e-4, 1e-3, 1e-3]


def test_adamw_leaves_frozen_parameters_unchanged():
    model = tiny_model()
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("transformer.ln_f"))
    before = copy.deepcopy(model.state_dict())
    run_train(model, weight_decay=1.0)
    for name, p in model.state_dict().items():
        assert torch.equal(p, before[name]) != name.startswith("transformer.ln_f"), name


def test_train_matches_short_training_loop():
    model, reference = tiny_model(), tiny_model()
    losses = run_train(model)
    expected = reference_loop(
        reference, pools(), steps=4, batch_size=4, micro_batch=2, lr=1e-2, warmup=2, weight_decay=0.1, seed=0
    )
    torch.testing.assert_close(losses, expected)
    for (name, p), q in zip(model.state_dict().items(), reference.state_dict().values(), strict=True):
        torch.testing.assert_close(p, q, msg=name)


def test_train_adds_aux_loss():
    plain, with_aux = tiny_model(), tiny_model()
    plain_losses = run_train(plain)
    aux_losses = run_train(with_aux, aux_loss=lambda m: 100 * m.transformer.wpe.weight.square().sum())
    assert aux_losses[0] == plain_losses[0]  # returned losses exclude aux; step 0 precedes any update
    assert not torch.equal(plain.transformer.wpe.weight, with_aux.transformer.wpe.weight)


def test_train_rejects_indivisible_batch():
    model = tiny_model()
    optimizer = training.adamw(model, lr=1e-3, weight_decay=0.0)
    scheduler = LambdaLR(optimizer, lambda step: 1.0)
    get_batch = training.sampler(pools(), seq_len=TINY.block_size, seed=0, device="cpu")
    with pytest.raises(ValueError):
        training.train(model, optimizer, scheduler, get_batch, steps=1, batch_size=5, micro_batch=2)
