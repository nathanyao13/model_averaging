"""Checks on a tiny random GPT; needs no downloaded models."""

import torch

import checkpoints
import gpt

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)


def random_state_dict(seed: int) -> checkpoints.StateDict:
    torch.manual_seed(seed)
    return dict(gpt.GPT(TINY).named_parameters())


def test_add_inverts_task_vector():
    base, model = random_state_dict(0), random_state_dict(1)
    restored = checkpoints.add(base, checkpoints.task_vector(model, base))
    for name in base:
        torch.testing.assert_close(restored[name], model[name])


def test_is_ffn_selects_exactly_the_mlp_tensors():
    names = [name for name in random_state_dict(0) if checkpoints.is_ffn(name)]
    assert len(names) == TINY.n_layer * 4  # c_fc and c_proj, weight and bias
    assert all(".mlp.c_fc." in name or ".mlp.c_proj." in name for name in names)
