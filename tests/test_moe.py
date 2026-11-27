"""Checks on tiny random GPTs; needs no downloaded models."""

import copy

import pytest
import torch
import torch.nn.functional as F

import create_submission
import gpt
import moe_model_def as moe

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)


def tokens(config: gpt.Config = TINY, batch: int = 2) -> torch.Tensor:
    return torch.randint(0, config.vocab_size, (batch, config.block_size), generator=torch.Generator().manual_seed(0))


def dense(config: gpt.Config = TINY) -> gpt.GPT:
    torch.manual_seed(0)
    return gpt.GPT(config).eval()


def btx_with_copied_experts(model: gpt.GPT, top_k: int) -> gpt.GPT:
    """Every expert a copy of the dense MLP, and a random router."""
    mlps = [block.mlp for block in model.transformer.h]
    routed = moe.to_btx(copy.deepcopy(model), n_experts=4, top_k=top_k)
    for block, mlp in zip(routed.transformer.h, mlps, strict=True):
        block.mlp.experts = torch.nn.ModuleList(copy.deepcopy(mlp) for _ in range(4))
    return routed


def test_top_k_softmax():
    weights, indices = moe.top_k_softmax(torch.tensor([[0.0, 3.0, 1.0, 2.0]]), k=2)
    assert indices.tolist() == [[1, 3]]
    torch.testing.assert_close(weights, torch.tensor([[3.0, 2.0]]).softmax(-1))


def test_standardized_router_matches_the_paper_formula():
    router = moe.StandardizedRouter(n_features=16, n_experts=4)
    torch.nn.init.normal_(router.gates)
    x = torch.randn(10, 16)

    def standardize(t):
        return (t - t.mean(-1, keepdim=True)) / t.std(-1, unbiased=False, keepdim=True)

    torch.testing.assert_close(router(x), standardize(x) @ standardize(router.gates).T / 4.0, atol=1e-4, rtol=1e-4)


def test_routers_run_in_fp32_under_autocast():
    x = torch.randn(10, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert moe.LinearRouter(8, 4)(x).dtype == torch.float32
        assert moe.StandardizedRouter(8, 4)(x).dtype == torch.float32


def test_btx_with_identical_experts_is_the_dense_model():
    model, x = dense(), tokens()
    torch.testing.assert_close(btx_with_copied_experts(model, top_k=2)(x), model(x))


@pytest.mark.parametrize("top_k", [1, 2])
def test_btx_router_learns_from_the_lm_loss(top_k):
    model = moe.to_btx(dense(), n_experts=4, top_k=top_k).train()
    x = tokens()
    F.cross_entropy(model(x).flatten(0, 1), x.flatten()).backward()
    assert all(block.mlp.router.weight.grad.norm() > 0 for block in model.transformer.h)


def test_phatgoose_with_zero_deltas_is_the_frozen_base_model():
    model, x = dense(), tokens()
    routed = moe.to_phatgoose(copy.deepcopy(model), n_experts=4, rank=2, top_k=2)
    torch.testing.assert_close(routed(x), model(x))
    assert not routed.transformer.h[0].attn.c_attn.base.weight.requires_grad


def test_sparse_dispatch_matches_dense_mixture():
    layer = moe.LoRAMoELinear(torch.nn.Linear(8, 6), n_experts=4, rank=2, top_k=2)
    for p in (layer.A, layer.B, layer.router.gates):
        torch.nn.init.normal_(p)
    x = torch.randn(10, 8)
    weights, indices = moe.top_k_softmax(layer.router(x), 2)
    gate = torch.zeros(10, 4).scatter(1, indices, weights)  # [tokens, experts], zero off the top k
    every_delta = torch.einsum("ter,eor->teo", torch.einsum("ti,eri->ter", x, layer.A), layer.B)
    torch.testing.assert_close(layer(x), layer.base(x) + torch.einsum("te,teo->to", gate, every_delta))


def test_load_balancing_loss_is_one_per_layer_for_a_tied_router_and_consumes_routing():
    model = btx_with_copied_experts(dense(), top_k=2).train()
    for block in model.transformer.h:
        torch.nn.init.zeros_(block.mlp.router.weight)  # ties: top 2 = experts 0 and 1, u = (.5, .5, 0, 0)
    model(tokens())
    assert moe.load_balancing_loss(model).item() == pytest.approx(TINY.n_layer * 1.0)
    assert moe.load_balancing_loss(model).item() == 0.0  # consumed
    copy.deepcopy(model)  # no stored graph left


@pytest.mark.parametrize("top_k, layers", [(2, [-1]), (0, None), (5, None)])
def test_to_btx_rejects_bad_arguments(top_k, layers):
    with pytest.raises(ValueError):
        moe.to_btx(dense(), n_experts=4, top_k=top_k, layers=layers)


def test_to_phatgoose_rejects_rank_zero():
    with pytest.raises(ValueError):
        moe.to_phatgoose(dense(), n_experts=4, rank=0, top_k=2)


def test_builders_keep_the_model_mode():
    assert not any(m.training for m in moe.to_btx(dense(), n_experts=4, top_k=2).modules())
    assert not any(m.training for m in moe.to_phatgoose(dense(), n_experts=4, rank=2, top_k=2).modules())


def test_scorer_sees_causal_model_and_only_active_weights():
    config = gpt.Config(n_layer=2, n_head=2, n_embd=8)  # the scorer's window and vocabulary
    model = dense(config)
    window = tokens(config, batch=1)[0]
    active = {k: create_submission.active_parameters(btx_with_copied_experts(model, k), window, "cpu") for k in (1, 2)}
    mlp_weights = sum(p.numel() for n, p in model.transformer.h[0].mlp.named_parameters() if n.endswith("weight"))
    assert active[2] - active[1] == pytest.approx(config.n_layer * mlp_weights)
    assert create_submission.causal(btx_with_copied_experts(model, 2), window)


@pytest.mark.parametrize(
    "build",
    [
        lambda m: moe.to_btx(m, n_experts=4, top_k=1, layers=range(1, 2)),
        lambda m: moe.to_phatgoose(m, n_experts=4, rank=2, top_k=2),
    ],
)
def test_save_and_load_model_round_trip(tmp_path, build):
    model, x = build(dense()), tokens()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    moe.save(model, str(tmp_path))
    torch.testing.assert_close(moe.load_model(str(tmp_path), "cpu").eval()(x), model(x))
