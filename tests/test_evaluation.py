"""Checks on a tiny random GPT and random token files; needs no downloaded models."""

import numpy as np
import pytest
import torch

import create_submission
import data
import evaluation
import gpt


@pytest.fixture
def dev_dir(tmp_path):
    rng = np.random.default_rng(0)
    for domain in evaluation.DOMAINS:
        data.write_tokens(tmp_path / f"{domain}.bin", rng.integers(0, evaluation.VOCAB, 2 * evaluation.T + 1))
    return tmp_path


def test_score_matches_the_scorer(dev_dir):
    torch.manual_seed(0)
    model = gpt.GPT(gpt.Config(block_size=evaluation.T, n_layer=1, n_head=2, n_embd=8)).eval()
    losses = evaluation.window_losses(model, "cpu", data_dir=str(dev_dir))
    expected = [
        create_submission.file_loss(model, data.read_tokens(dev_dir / f"{d}.bin"), 4, "cpu") for d in evaluation.DOMAINS
    ]
    assert evaluation.score(losses) == pytest.approx(sum(expected) / len(expected), abs=1e-5)


def test_bootstrap_of_a_constant_shift_is_exact():
    a = {d: torch.rand(50) for d in evaluation.DOMAINS}
    b = {d: losses - 0.1 for d, losses in a.items()}
    diff, low, high = evaluation.paired_bootstrap(a, b, samples=200)
    assert [diff, low, high] == pytest.approx([0.1] * 3, abs=1e-6)


def test_bootstrap_interval_contains_the_difference():
    generator = torch.Generator().manual_seed(1)
    a = {d: torch.rand(50, generator=generator) for d in evaluation.DOMAINS}
    b = {d: torch.rand(50, generator=generator) for d in evaluation.DOMAINS}
    diff, low, high = evaluation.paired_bootstrap(a, b, samples=2_000)
    assert low < diff < high
