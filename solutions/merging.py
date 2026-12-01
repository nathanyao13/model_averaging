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
    """Globally trim each expert's task vector, then mean-merge nonzero updates of the elected sign.

    Ties at the trim cutoff follow the first vector's checkpoint order. An exactly canceled
    signed sum leaves that parameter unchanged. The input vectors are not modified.
    """
    if not 0 <= density <= 1:
        raise ValueError("density must be in [0, 1]")
    if not vectors:
        raise ValueError("TIES needs at least one task vector")

    reference = vectors[0]
    count = sum(tensor.numel() for tensor in reference.values())
    keep = int(density * count)
    if keep == 0:
        return {name: torch.zeros_like(tensor) for name, tensor in reference.items()}

    # Keep only the scalar cutoff and the number of ties to admit for each expert.
    cutoffs = [_trim_cutoff(vector, reference, count, keep) for vector in vectors] if keep < count else []
    merged = {}
    for name in reference:
        updates = []
        for i, vector in enumerate(vectors):
            update = vector[name]
            if cutoffs:
                cutoff, ties_left = cutoffs[i]
                if cutoff > 0:
                    update, ties_left = _trim_tensor(update, cutoff, ties_left)
                    cutoffs[i] = cutoff, ties_left
            updates.append(update)

        stacked = torch.stack(updates)
        elected = stacked.sum(dim=0)
        agrees = ((elected > 0) & (stacked > 0)) | ((elected < 0) & (stacked < 0))
        stacked.masked_fill_(~agrees, 0)
        merged[name] = stacked.sum(dim=0) / agrees.sum(dim=0).clamp_min_(1)
    return merged


def _trim_cutoff(vector: StateDict, reference: StateDict, count: int, keep: int) -> tuple[float, int]:
    first = next(iter(vector.values()))
    magnitudes = first.new_empty(count)
    offset = 0
    for name in reference:
        tensor = vector[name]
        size = tensor.numel()
        magnitudes[offset : offset + size].view(tensor.shape).copy_(tensor)
        offset += size
    magnitudes.abs_()
    cutoff = magnitudes.kthvalue(count - keep + 1).values.item()
    # A zero cutoff keeps every nonzero update, regardless of which zero entries are selected.
    ties_left = keep - torch.count_nonzero(magnitudes > cutoff).item() if cutoff > 0 else 0
    return cutoff, ties_left


def _trim_tensor(tensor: torch.Tensor, cutoff: float, ties_left: int) -> tuple[torch.Tensor, int]:
    flat = tensor.reshape(-1)
    magnitudes = flat.abs()
    keep = magnitudes > cutoff
    if ties_left:
        tied_indices = (magnitudes == cutoff).nonzero(as_tuple=True)[0][:ties_left]
        keep[tied_indices] = True
        ties_left -= tied_indices.numel()
    return torch.where(keep, flat, 0).view_as(tensor), ties_left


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
