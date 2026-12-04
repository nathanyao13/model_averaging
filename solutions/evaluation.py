"""
Dev-set evaluation for comparing methods: per-window losses (scored as create_submission.py does) and
paired bootstrap intervals for the report.

    a = evaluation.window_losses(model_a, device)
    b = evaluation.window_losses(model_b, device)
    diff, low, high = evaluation.paired_bootstrap(a, b)

As a script, saves a solution directory's per-window dev losses as JSON (read back with evaluation.load):

    python3 solutions/evaluation.py runs/btx results/btx/dev_window_losses.json
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

import create_submission  # noqa: E402  # code/create_submission.py: the scorer's window length, vocabulary and checks
import data  # noqa: E402

DEV = os.path.join(ROOT, "dev")
DOMAINS = create_submission.DOMAINS
T, VOCAB = create_submission.T, create_submission.VOCAB

Losses = dict[str, torch.Tensor]  # domain -> one mean loss per window, float32


@torch.no_grad()
def window_losses(model: torch.nn.Module, device: str, batch: int = 4, data_dir: str = DEV) -> Losses:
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
        loss = F.cross_entropy(
            logits[..., :VOCAB].float().reshape(-1, VOCAB),
            y.reshape(-1),
            reduction="none",
        )
        losses.append(loss.view(b, T).mean(1).cpu())
    return torch.cat(losses)


def save(losses: Losses, path: str | os.PathLike) -> None:
    """Write losses as JSON: plain text that git can diff and the report can read without a GPU."""
    with open(path, "w") as f:
        json.dump({d: w.tolist() for d, w in losses.items()}, f)


def load(path: str | os.PathLike) -> Losses:
    """Read losses written by save(); exact, since every float32 survives the round trip through JSON."""
    with open(path) as f:
        return {d: torch.tensor(w, dtype=torch.float32) for d, w in json.load(f).items()}


def score(losses: Losses) -> float:
    """The leaderboard score: mean over domains of the mean window loss."""
    return sum(window.mean().item() for window in losses.values()) / len(losses)


def paired_bootstrap(
    a: Losses,
    b: Losses,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Save a solution's per-window dev losses as JSON.")
    parser.add_argument("directory", help="the solution's output directory (with model_def.py)")
    parser.add_argument("out", help="JSON file to write")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi, and install torch==2.10.0 as in the README")
    sys.path.insert(0, os.path.abspath(args.directory))  # as create_submission.py loads a solution
    import model_def

    losses = window_losses(model_def.load_model(args.directory, "cuda"), "cuda")
    save(losses, args.out)
    print(f"dev mean {score(losses):.4f}; wrote {args.out}")


if __name__ == "__main__":
    main()
