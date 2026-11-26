"""
Operations on state dicts and task vectors: pure tensor code, no I/O.

    merged = checkpoints.add(seed, merging.average(vectors), scale=1.0)
"""

from collections.abc import Callable

import torch

from checkpoints import StateDict, is_ffn


def average(state_dicts: list[StateDict], weights: list[float] | None = None) -> StateDict:
    """Weighted mean, tensor by tensor (uniform if weights is None; weights are normalized to sum to 1)."""
    if weights is None:
        weights = [1.0] * len(state_dicts)
    pairs = list(zip(weights, state_dicts, strict=True))  # ValueError on a length mismatch
    total = sum(weights)
    if total == 0:
        raise ValueError("weights sum to zero")
    return {name: sum(w * sd[name] for w, sd in pairs) / total for name in state_dicts[0]}


def ties(vectors: list[StateDict], density: float) -> StateDict:
    """TIES-merging (Yadav et al. 2023, arXiv 2306.01708): trim each vector to its top `density`
    fraction by magnitude, elect a sign per entry, average the entries that agree with it."""
    raise NotImplementedError("TIES-merging: owned by the task-vector branch")


def low_rank(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, A) with B @ A the best rank-`rank` approximation of a 2-D delta (truncated SVD, Eckart-Young).
    The singular values are split evenly, sqrt to each factor, so B and A have comparable scale."""
    if delta.dim() != 2 or not 1 <= rank <= min(delta.shape):
        raise ValueError(f"rank {rank} for a delta of shape {tuple(delta.shape)}")
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    root = s[:rank].sqrt()
    return u[:, :rank] * root, root[:, None] * vh[:rank]


def split_ffn(
    experts: list[StateDict],
    merge_rest: Callable[[list[StateDict]], StateDict] = average,
) -> tuple[StateDict, list[StateDict]]:
    """BTX's split: (non-FFN tensors merged by merge_rest, each expert's FFN tensors)."""
    rest = [{name: t for name, t in expert.items() if not is_ffn(name)} for expert in experts]
    ffns = [{name: t for name, t in expert.items() if is_ffn(name)} for expert in experts]
    return merge_rest(rest), ffns
