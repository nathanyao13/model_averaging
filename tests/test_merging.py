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


def test_ties_trims_globally_with_cutoff_ties_in_checkpoint_order():
    first = {"a": torch.tensor([1.0, 4.0]), "b": torch.tensor([9.0, 4.0])}
    second = {"b": first["b"].clone(), "a": first["a"].clone()}

    merged = merging.ties([first, second], density=0.5)

    torch.testing.assert_close(merged["a"], torch.tensor([0.0, 4.0]))
    torch.testing.assert_close(merged["b"], torch.tensor([9.0, 0.0]))
    torch.testing.assert_close(first["b"], torch.tensor([9.0, 4.0]))
    torch.testing.assert_close(second["b"], first["b"])


def test_ties_elects_by_magnitude_and_averages_only_agreeing_nonzero_updates():
    vectors = [
        {"weight": torch.tensor(values)}
        for values in ([2.0, -8.0, 4.0], [3.0, -2.0, -4.0], [-8.0, 3.0, 0.0], [0.0, 0.0, 0.0])
    ]

    merged = merging.ties(vectors, density=1.0)

    torch.testing.assert_close(merged["weight"], torch.tensor([-8.0, -5.0, 0.0]))


def test_ties_trims_before_electing():
    vectors = [{"weight": torch.tensor(values)} for values in ([3.0, 0.0], [-9.0, 10.0], [2.0, 0.0])]

    merged = merging.ties(vectors, density=0.5)

    torch.testing.assert_close(merged["weight"], torch.tensor([2.5, 10.0]))


@pytest.mark.parametrize("density", [0.0, 0.2])  # floor(density * 4) = 0
def test_ties_empty_trim_returns_zero_updates(density):
    vector = {"weight": torch.ones(4)}
    torch.testing.assert_close(merging.ties([vector], density)["weight"], torch.zeros(4))


@pytest.mark.parametrize("density", [-0.1, 1.1, float("nan"), float("inf")])
def test_ties_rejects_invalid_density(density):
    with pytest.raises(ValueError, match="density"):
        merging.ties([{"weight": torch.ones(4)}], density)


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
