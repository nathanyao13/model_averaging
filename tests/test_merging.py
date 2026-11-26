"""Checks on random tensors and a tiny random GPT; needs no downloaded models."""

import pytest
import torch

import checkpoints
import merging


def test_average_is_the_mean(random_state_dict):
    experts = [random_state_dict(seed) for seed in range(4)]
    merged = merging.average(experts)
    for name in merged:
        torch.testing.assert_close(merged[name], torch.stack([e[name] for e in experts]).mean(0))


def test_average_normalizes_weights(random_state_dict):
    a, b = random_state_dict(0), random_state_dict(1)
    merged = merging.average([a, b], weights=[3.0, 1.0])
    for name in merged:
        torch.testing.assert_close(merged[name], 0.75 * a[name] + 0.25 * b[name])


def test_average_rejects_zero_sum_weights(random_state_dict):
    with pytest.raises(ValueError):
        merging.average([random_state_dict(0), random_state_dict(1)], weights=[1.0, -1.0])


def test_low_rank_at_full_rank_reconstructs():
    delta = torch.randn(12, 8)
    b, a = merging.low_rank(delta, rank=8)
    torch.testing.assert_close(b @ a, delta)


def test_low_rank_error_is_the_dropped_singular_values():
    delta = torch.randn(12, 8)
    b, a = merging.low_rank(delta, rank=3)
    dropped = torch.linalg.svdvals(delta)[3:]
    torch.testing.assert_close(torch.linalg.norm(delta - b @ a) ** 2, (dropped**2).sum())


def test_low_rank_rejects_bad_rank():
    with pytest.raises(ValueError):
        merging.low_rank(torch.randn(4, 3), rank=4)


def test_split_ffn_partitions_and_averages_the_rest(random_state_dict):
    experts = [random_state_dict(seed) for seed in range(4)]
    rest, ffns = merging.split_ffn(experts)
    assert set(rest).isdisjoint(ffns[0])
    assert set(rest) | set(ffns[0]) == set(experts[0])
    assert all(checkpoints.is_ffn(name) for name in ffns[0])
    for name in rest:
        torch.testing.assert_close(rest[name], merging.average(experts)[name])
