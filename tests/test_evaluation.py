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
        # 3 windows plus a remainder: with batch=2, a full batch, a partial batch and trimmed tokens
        data.write_tokens(
            tmp_path / f"{domain}.bin",
            rng.integers(0, evaluation.VOCAB, 3 * evaluation.T + 7),
        )
    return tmp_path


def test_score_matches_the_scorer_and_restores_mode(dev_dir):
    torch.manual_seed(0)
    model = gpt.GPT(gpt.Config(block_size=evaluation.T, n_layer=1, n_head=2, n_embd=8)).train()
    losses = evaluation.window_losses(model, "cpu", batch=2, data_dir=str(dev_dir))
    assert model.training
    model.eval()
    expected = [
        create_submission.file_loss(model, data.read_tokens(dev_dir / f"{d}.bin"), 2, "cpu") for d in evaluation.DOMAINS
    ]
    assert evaluation.score(losses) == pytest.approx(sum(expected) / len(expected), abs=1e-5)


def test_save_and_load_round_trip_exactly(tmp_path):
    losses = {d: torch.rand(5, generator=torch.Generator().manual_seed(i)) for i, d in enumerate(evaluation.DOMAINS)}
    evaluation.save(losses, tmp_path / "losses.json")
    loaded = evaluation.load(tmp_path / "losses.json")
    assert loaded.keys() == losses.keys() and all(torch.equal(loaded[d], losses[d]) for d in losses)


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


def test_bootstrap_rejects_unpaired_inputs():
    a = {d: torch.rand(50) for d in evaluation.DOMAINS}
    with pytest.raises(ValueError):
        evaluation.paired_bootstrap(a, {d: torch.rand(1) for d in evaluation.DOMAINS})
