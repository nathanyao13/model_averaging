"""Checks on a tiny random GPT; needs no downloaded models."""

import torch

import checkpoints


def test_add_inverts_task_vector(random_state_dict):
    base, model = random_state_dict(0), random_state_dict(1)
    restored = checkpoints.add(base, checkpoints.task_vector(model, base))
    for name in base:
        torch.testing.assert_close(restored[name], model[name])


def test_is_ffn_selects_exactly_the_mlp_tensors(random_state_dict):
    names = [name for name in random_state_dict(0) if checkpoints.is_ffn(name)]
    assert len(names) == 2 * 4  # 2 layers x {c_fc, c_proj} x {weight, bias}
    assert all(".mlp.c_fc." in name or ".mlp.c_proj." in name for name in names)
    assert checkpoints.is_ffn("mlp.c_fc.weight")  # a Block's own parameter names
