"""Task arithmetic sanity checks on the tiny synthetic GPT fixture."""

import torch

import task_arithmetic


def test_zero_scale_reproduces_seed(random_state_dict):
    seed = random_state_dict(0)
    experts = (random_state_dict(i) for i in range(1, 5))

    merged = task_arithmetic.merge(seed, experts, scale=0.0)

    for name, expected in seed.items():
        torch.testing.assert_close(merged[name], expected, atol=0, rtol=0)


def test_quarter_scale_matches_uniform_average(random_state_dict):
    seed = random_state_dict(0)
    experts = [random_state_dict(i) for i in range(1, 5)]

    merged = task_arithmetic.merge(seed, experts, scale=0.25)

    for name in seed:
        expected = sum(expert[name] for expert in experts) / len(experts)
        torch.testing.assert_close(merged[name], expected)
