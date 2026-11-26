"""
The released checkpoints as state dicts, and experts as task vectors (expert - seed), the common input of
task arithmetic, TIES-merging, BTX and PHATGOOSE.

    seed, experts = checkpoints.load_all()
    vectors = [checkpoints.task_vector(e, seed) for e in experts.values()]
    gpt.write_checkpoint(out, gpt.read_header(checkpoints.path("seed")), checkpoints.add(seed, vectors[0]))
"""

import os

import numpy as np
import torch

import gpt  # code/gpt.py; callers put code/ on the import path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAINS = ("math", "code", "medicine", "history")
StateDict = dict[str, torch.Tensor]


def path(name: str) -> str:
    """models/<name>.bin, e.g. "seed" or "expert_math"."""
    return os.path.join(ROOT, "models", f"{name}.bin")


def load(name: str) -> tuple[np.ndarray, StateDict]:
    """(header, float32 tensors) of models/<name>.bin; the embedding keeps its padded rows."""
    return gpt.read_checkpoint(path(name))


def load_all() -> tuple[StateDict, dict[str, StateDict]]:
    """The seed and the four experts, keyed by domain, read once."""
    _, seed = load("seed")
    experts = {domain: load(f"expert_{domain}")[1] for domain in DOMAINS}
    return seed, experts


def task_vector(model: StateDict, base: StateDict) -> StateDict:
    """model - base, tensor by tensor."""
    return {name: model[name] - base[name] for name in base}


def add(base: StateDict, vector: StateDict, scale: float = 1.0) -> StateDict:
    """base + scale * vector, tensor by tensor."""
    return {name: base[name] + scale * vector[name] for name in base}


def is_ffn(name: str) -> bool:
    """True for feed-forward (MLP) tensors, e.g. transformer.h.3.mlp.c_fc.weight."""
    return "mlp" in name.split(".")
