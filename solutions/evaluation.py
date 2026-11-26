"""
Dev-set evaluation for comparing methods: per-window losses (scored as create_submission.py does) and
paired bootstrap intervals for the report.

    a = evaluation.window_losses(model_a, device)
    b = evaluation.window_losses(model_b, device)
    diff, low, high = evaluation.paired_bootstrap(a, b)
"""

import os

import torch
import torch.nn.functional as F

import create_submission  # code/create_submission.py: the scorer's window length, vocabulary and checks
import data

DEV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dev")
DOMAINS = create_submission.DOMAINS
T, VOCAB = create_submission.T, create_submission.VOCAB


@torch.no_grad()
def window_losses(model: torch.nn.Module, device: str, batch: int = 4, data_dir: str = DEV) -> dict[str, torch.Tensor]:
    """Mean next-token cross-entropy of each non-overlapping T-token window, per domain, in eval mode with bf16
    autocast. Windows have equal length, so score() matches create_submission.file_loss up to rounding."""
    was_training = model.training
    model.eval()
    try:
        return {d: _file_window_losses(model, os.path.join(data_dir, f"{d}.bin"), device, batch) for d in DOMAINS}
    finally:
        model.train(was_training)


def _file_window_losses(model: torch.nn.Module, path: str, device: str, batch: int) -> torch.Tensor:
    tokens = data.read_tokens(path)
    n = (len(tokens) - 1) // T
    tokens = torch.from_numpy(tokens[: n * T + 1].astype("int64")).to(device)
    losses = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = tokens[start * T : (start + b) * T + 1]
        x, y = chunk[:-1].view(b, T), chunk[1:].view(b, T)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
            logits = create_submission.logits_of(model, x)
        loss = F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), y.reshape(-1), reduction="none")
        losses.append(loss.view(b, T).mean(1).cpu())
    return torch.cat(losses)


def score(losses: dict[str, torch.Tensor]) -> float:
    """The leaderboard score: mean over domains of the mean window loss."""
    return sum(window.mean().item() for window in losses.values()) / len(losses)


def paired_bootstrap(
    a: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
    samples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """score(a) - score(b) and its percentile interval, resampling the same windows for both within each domain."""
    if a.keys() != b.keys() or any(a[d].shape != b[d].shape for d in a):
        raise ValueError("a and b must have the same domains and windows")
    generator = torch.Generator().manual_seed(seed)
    resampled = torch.zeros(samples, dtype=torch.double)
    for domain in a:
        diff = (a[domain] - b[domain]).double()
        index = torch.randint(len(diff), (samples, len(diff)), generator=generator)
        resampled += diff[index].mean(1) / len(a)
    tail = (1 - confidence) / 2
    low, high = torch.quantile(resampled, torch.tensor([tail, 1 - tail], dtype=torch.double)).tolist()
    return score(a) - score(b), low, high
