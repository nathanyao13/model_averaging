"""Put code/ and solutions/ on the import path, as the solution scripts do, and share test fixtures."""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "code"), os.path.join(ROOT, "solutions")]

import gpt  # noqa: E402

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)


@pytest.fixture
def random_state_dict():
    """Factory: random_state_dict(seed) -> the parameters of a tiny random GPT (2 layers)."""

    def make(seed: int) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed)
        return dict(gpt.GPT(TINY).named_parameters())

    return make
