"""
model_def.py for mixture-of-experts solutions: a provided GPT with modules swapped for routed ones.

- BTX (arXiv 2403.07816): each block's MLP becomes MoEMLP, one expert MLP per domain, LinearRouter.
- PHATGOOSE (arXiv 2402.05859): each block's linear layers become LoRAMoELinear, a frozen base plus one
  low-rank delta per domain, StandardizedRouter.

Both route each token to its top-k experts with softmax weights over those k (top_k_softmax), and run each
expert only on its own tokens, so create_submission.py counts only the active weights. Routers run in fp32.

The builders add new modules on the CPU in fp32 with placeholder values (zero deltas and gates, which
gradients cannot move: load them, from SVD and post-hoc gate training), so build first, then load weights,
then move to the device:

    model = to_btx(gpt.GPT(config), n_experts=4, top_k=2)   # top-2 in all 12 layers: ~180M active > 150M
    model.load_state_dict(...)
    save(model, "runs/btx")   # writes model.pt; the builder's settings travel with the model
"""

import math
import os
from collections.abc import Callable
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

import gpt  # code/gpt.py; create_submission.py puts code/ on the import path


def top_k_softmax(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights, indices), each [tokens, k]: the k highest scores per token, softmax over those k."""
    top = scores.topk(k, dim=-1)
    return top.values.softmax(-1), top.indices


def _mix(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    expert: Callable[[int, torch.Tensor], torch.Tensor],
    n_experts: int,
    out_features: int,
) -> torch.Tensor:
    """sum over each token's k experts of weight * expert(e, token), running expert e only on its tokens.
    Sums in fp32, returns x's dtype."""
    out = x.new_zeros(x.shape[0], out_features, dtype=torch.float32)
    for e in range(n_experts):
        token, slot = (indices == e).nonzero(as_tuple=True)
        if token.numel():
            out.index_add_(0, token, (weights[token, slot, None] * expert(e, x[token])).float())
    return out.to(x.dtype)


class LinearRouter(nn.Module):
    """BTX: scores = W x, W [n_experts, n_embd], trained jointly with the model."""

    def __init__(self, n_embd: int, n_experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_experts, n_embd) * 0.02)  # GPT-2's init; zeros would tie

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight.float())


class StandardizedRouter(nn.Module):
    """PHATGOOSE: scores = standardize(v_z) . standardize(x) / sqrt(n), one gate vector v_z per expert,
    each trained post hoc (standardize: subtract the mean, divide by the std across the n dimensions)."""

    def __init__(self, n_features: int, n_experts: int):
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(n_experts, n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(F.layer_norm(x.float(), (n,)), F.layer_norm(self.gates.float(), (n,))) / math.sqrt(n)


class MoEMLP(nn.Module):
    """sum over the top-k experts of weight * expert_mlp(x). In training, keeps the routing for
    load_balancing_loss, which consumes it."""

    def __init__(self, experts: list[gpt.MLP], router: LinearRouter, top_k: int):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.router = router
        self.top_k = top_k
        self.last_routing = None  # (scores, weights, indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        scores = self.router(flat)
        weights, indices = top_k_softmax(scores, self.top_k)
        if self.top_k == 1:  # Switch gating: the full-softmax probability (a weight of 1 would get no gradient)
            weights = scores.softmax(-1).gather(-1, indices)
        if self.training:
            self.last_routing = scores, weights, indices
        out = _mix(flat, weights, indices, lambda e, t: self.experts[e](t), len(self.experts), x.shape[-1])
        return out.view_as(x)


class LoRAMoELinear(nn.Module):
    """base(x) + sum over the top-k experts of weight * B_z A_z x, with base frozen."""

    def __init__(self, base: nn.Linear, n_experts: int, rank: int, top_k: int):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(n_experts, rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(n_experts, base.out_features, rank))
        self.router = StandardizedRouter(base.in_features, n_experts)
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        weights, indices = top_k_softmax(self.router(flat), self.top_k)
        delta = _mix(flat, weights, indices, self._delta, len(self.A), self.base.out_features)
        out = self.base(x)
        return out + delta.view_as(out).to(out.dtype)

    def _delta(self, e: int, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A[e]), self.B[e])


def load_balancing_loss(model: nn.Module) -> torch.Tensor:
    """BTX's auxiliary loss, summed over MoE layers as BTX adds it per layer: n_experts * sum_i u_i p_i, with
    u_i the mean gate weight and p_i the mean softmax probability of expert i. Consumes each MoEMLP's routing
    from its last training forward pass: call after every training forward (each micro-batch)."""
    total = torch.zeros(())
    for layer in model.modules():
        if isinstance(layer, MoEMLP) and layer.last_routing is not None:
            scores, weights, indices = layer.last_routing
            layer.last_routing = None
            u = torch.zeros_like(scores).scatter(1, indices, weights).mean(0)
            total = total + scores.shape[-1] * (u * scores.softmax(-1).mean(0)).sum()
    return total


def _check_top_k(top_k: int, n_experts: int) -> None:
    if not 1 <= top_k <= n_experts:
        raise ValueError(f"top_k {top_k} not in [1, {n_experts}]")


def to_btx(model: gpt.GPT, n_experts: int, top_k: int, layers: list[int] | None = None) -> gpt.GPT:
    """Swap the MLP of each block in `layers` (default: all) for an MoEMLP, in place."""
    c = model.config
    _check_top_k(top_k, n_experts)
    layers = list(range(c.n_layer)) if layers is None else sorted({int(i) for i in layers})
    if not set(layers) <= set(range(c.n_layer)):
        raise ValueError(f"layers {layers} not all in range({c.n_layer})")
    for i in layers:
        model.transformer.h[i].mlp = MoEMLP(
            [gpt.MLP(c) for _ in range(n_experts)], LinearRouter(c.n_embd, n_experts), top_k
        )
    model.moe_settings = {"kind": "btx", "n_experts": n_experts, "top_k": top_k, "layers": layers}
    return model.train(model.training)  # new modules take the model's mode


def to_phatgoose(model: gpt.GPT, n_experts: int, rank: int, top_k: int) -> gpt.GPT:
    """Swap every linear layer inside the blocks for a LoRAMoELinear, in place."""
    _check_top_k(top_k, n_experts)
    if rank < 1:
        raise ValueError(f"rank {rank} < 1")
    for block in model.transformer.h:
        for parent in (block.attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, LoRAMoELinear(child, n_experts, rank, top_k))
    model.moe_settings = {"kind": "phatgoose", "n_experts": n_experts, "rank": rank, "top_k": top_k}
    return model.train(model.training)  # new modules take the model's mode


BUILDERS = {"btx": to_btx, "phatgoose": to_phatgoose}


def save(model: gpt.GPT, directory: str) -> None:
    """Write directory/model.pt (config, builder settings, weights), which load_model reads."""
    state = {"config": asdict(model.config), "moe": model.moe_settings, "state_dict": model.state_dict()}
    torch.save(state, os.path.join(directory, "model.pt"))


def load_model(directory: str, device: str) -> nn.Module:
    """Rebuild the model from directory/model.pt: config, builder settings, state dict."""
    saved = torch.load(os.path.join(directory, "model.pt"), map_location="cpu", weights_only=True)
    settings = dict(saved["moe"])
    model = BUILDERS[settings.pop("kind")](gpt.GPT(gpt.Config(**saved["config"])), **settings)
    model.load_state_dict(saved["state_dict"])
    return model.to(device)
