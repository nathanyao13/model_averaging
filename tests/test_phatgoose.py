"""Checks on tiny random checkpoints; needs no downloaded models or data."""

import argparse

import numpy as np
import pytest
import torch

import gpt
import moe_model_def as moe
import phatgoose
import training

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)
PADDED_ROWS = 8  # released checkpoints pad the embedding beyond vocab_size
FULL_RANK = 8  # n_embd: the smallest dimension of every block linear


def checkpoint(seed: int) -> dict[str, torch.Tensor]:
    """A random tiny GPT as checkpoints.load returns it: no lm_head key, padded embedding."""
    torch.manual_seed(seed)
    state = {name: p.detach().clone() for name, p in gpt.GPT(TINY).named_parameters()}
    state["transformer.wte.weight"] = torch.cat([state["transformer.wte.weight"], torch.randn(PADDED_ROWS, 8)])
    return state


def experts(rank: int = 2, n: int = 4) -> tuple[dict[str, torch.Tensor], list[phatgoose.Factors]]:
    seed = checkpoint(100)
    return seed, [phatgoose.factors(seed, checkpoint(e), rank, TINY.n_layer) for e in range(n)]


def tokens(batch: int = 2) -> torch.Tensor:
    return torch.randint(0, TINY.vocab_size, (batch, TINY.block_size), generator=torch.Generator().manual_seed(0))


def lora_layers(model: torch.nn.Module) -> list[moe.LoRAMoELinear]:
    return [m for m in model.modules() if isinstance(m, moe.LoRAMoELinear)]


def test_full_rank_reconstruction_has_the_experts_linears_and_the_seeds_rest():
    seed, expert = checkpoint(100), checkpoint(1)
    model = phatgoose.reconstruction(TINY, seed, phatgoose.factors(seed, expert, FULL_RANK, TINY.n_layer))
    torch.testing.assert_close(model.transformer.h[1].mlp.c_fc.weight, expert["transformer.h.1.mlp.c_fc.weight"])
    assert torch.equal(model.transformer.h[1].mlp.c_fc.bias, seed["transformer.h.1.mlp.c_fc.bias"])
    assert torch.equal(model.transformer.h[0].ln_1.weight, seed["transformer.h.0.ln_1.weight"])
    assert model.lm_head.weight is model.transformer.wte.weight


def test_build_puts_the_seed_under_the_modules_and_leaves_the_gates_zero():
    seed, factors = experts()
    model = phatgoose.build(TINY, seed, factors, top_k=2)
    layer = model.transformer.h[1].mlp.c_fc
    assert torch.equal(layer.base.weight, seed["transformer.h.1.mlp.c_fc.weight"])
    b, a = factors[2]["transformer.h.1.mlp.c_fc"]
    assert torch.equal(layer.A[2], a) and torch.equal(layer.B[2], b)
    assert len(lora_layers(model)) == len(phatgoose.LINEARS) * TINY.n_layer
    assert all(not layer.router.gates.any() for layer in lora_layers(model))


def test_identical_modules_give_the_reconstruction():
    seed, factors = experts()
    model = phatgoose.build(TINY, seed, [factors[1]] * 4, top_k=2).eval()  # top-2 weights sum to 1
    for layer in lora_layers(model):
        torch.nn.init.normal_(layer.router.gates)
    dense = phatgoose.reconstruction(TINY, seed, factors[1]).eval()
    with torch.no_grad():
        torch.testing.assert_close(model(tokens()), dense(tokens()), atol=1e-5, rtol=1e-4)  # (W + BA)x vs Wx + BAx


def test_gated_lora_starts_at_half_the_module():
    base, a, b, x = torch.nn.Linear(8, 6), torch.randn(2, 8), torch.randn(6, 2), torch.randn(10, 8)
    with torch.no_grad():
        torch.testing.assert_close(phatgoose.GatedLoRA(base, a, b)(x), base(x) + 0.5 * x @ a.T @ b.T)


def test_single_expert_writes_its_gates_and_restores_the_layers():
    seed, factors = experts()
    model = phatgoose.build(TINY, seed, factors, top_k=2)
    with phatgoose.single_expert(model, 1) as gated:
        assert not lora_layers(model)
        assert len(gated) == len(phatgoose.LINEARS) * TINY.n_layer
        for module in gated:
            torch.nn.init.ones_(module.gate)
    for layer in lora_layers(model):
        assert layer.router.gates[1].eq(1).all() and not layer.router.gates[[0, 2, 3]].any()
    assert len(lora_layers(model)) == len(phatgoose.LINEARS) * TINY.n_layer


def test_single_expert_keeps_the_gates_on_error():
    seed, factors = experts()
    model = phatgoose.build(TINY, seed, factors, top_k=2)
    with pytest.raises(RuntimeError), phatgoose.single_expert(model, 1) as gated:
        torch.nn.init.ones_(gated[0].gate)
        raise RuntimeError
    assert len(lora_layers(model)) == len(phatgoose.LINEARS) * TINY.n_layer
    assert all(not layer.router.gates.any() for layer in lora_layers(model))


def test_train_gate_changes_only_expert_e_gates():
    seed, factors = experts()
    model = phatgoose.build(TINY, seed, factors, top_k=2)
    before = {name: t.clone() for name, t in model.state_dict().items()}
    pools = [np.random.default_rng(0).integers(0, TINY.vocab_size, 1000).astype(np.uint16)]
    get_batch = training.sampler(pools, seq_len=TINY.block_size, seed=0, device="cpu")
    args = argparse.Namespace(steps=2, batch_size=2, micro_batch=1, lr=5e-3, warmup_ratio=0.06)  # warmup 0 steps
    phatgoose.train_gate(model, 2, get_batch, args)
    after = model.state_dict()
    for name, tensor in before.items():
        if name.endswith("router.gates"):
            assert after[name][2].ne(0).all() and not after[name][[0, 1, 3]].any()
        else:
            assert torch.equal(after[name], tensor), name


def test_save_and_load_model_round_trip(tmp_path):
    seed, factors = experts()
    model = phatgoose.build(TINY, seed, factors, top_k=2).eval()
    for layer in lora_layers(model):
        torch.nn.init.normal_(layer.router.gates)
    phatgoose.save(model, tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.pt", "model_def.py"]  # staging removed
    with torch.no_grad():
        torch.testing.assert_close(moe.load_model(str(tmp_path), "cpu").eval()(tokens()), model(tokens()))


def test_active_parameters_grow_by_two_modules_per_rank():
    config = gpt.Config(block_size=16, n_layer=2, n_head=2, n_embd=8)  # the scorer requires a full vocabulary
    window = torch.zeros(config.block_size, dtype=torch.int64)
    active = [
        phatgoose.active_parameters(moe.to_phatgoose(gpt.GPT(config), n_experts=4, rank=r, top_k=2), window)
        for r in (1, 2)
    ]
    per_rank = sum(i + o for i, o in [(8, 24), (8, 8), (8, 32), (32, 8)])  # in + out of each block linear
    assert active[1] - active[0] == pytest.approx(2 * config.n_layer * per_rank)


@pytest.mark.parametrize("rank, over", [(88, False), (89, True)])
def test_rank_limit_at_full_size(rank, over):
    """GPT-2 small: 123.5M matmul weights + 0.26M router + 2 x rank x 147,456 per token (about 2 s on a CPU)."""
    model = moe.to_phatgoose(gpt.GPT(gpt.Config()), n_experts=4, rank=rank, top_k=2)
    active = phatgoose.active_parameters(model, torch.zeros(16, dtype=torch.int64))
    assert active == pytest.approx(123_532_032 + 258_048 + 2 * rank * 147_456)
    assert (active > phatgoose.ACTIVE_LIMIT) == over


def test_previous_outputs(tmp_path):
    assert phatgoose.previous_outputs(tmp_path) == []
    written = {"model.pt", "train.log", "submission.log", "dev_window_losses.json", "dev_window_losses_seed.json"}
    for name in [*written, "notes.txt"]:
        (tmp_path / name).touch()
    assert {path.name for path in phatgoose.previous_outputs(tmp_path)} == written


def test_limit_violations():
    assert phatgoose.limit_violations(173_000_000, 147.4e6) == []
    assert len(phatgoose.limit_violations(352_000_000, 150.1e6)) == 2


@pytest.mark.parametrize(
    "argv, ok",
    [
        ([], True),  # the default run: --rank only (regression: max() of one int raised TypeError)
        (["--rank", "8"], True),
        (["--rank", "9"], False),
        (["--reconstruction-ranks", "4", "8"], True),
        (["--reconstruction-ranks", "4", "9"], False),
    ],
)
def test_check_ranks(argv, ok):
    args = phatgoose.parse_args(["--out", "runs/x", "--rank", "2", *argv])  # a later --rank wins
    if ok:
        phatgoose.check_ranks(args, TINY)
    else:
        with pytest.raises(SystemExit):
            phatgoose.check_ranks(args, TINY)


@pytest.mark.parametrize(
    "bad",
    [
        ["--steps", "0"],
        ["--batch-size", "5", "--micro-batch", "2"],
        ["--batch-size", "0"],
        ["--rank", "0"],
        ["--reconstruction-ranks", "16", "0"],
        ["--top-k", "5"],
        ["--warmup-ratio", "1"],
    ],
)
def test_parse_args_rejects_bad_settings(bad):
    with pytest.raises(SystemExit):
        phatgoose.parse_args(["--out", "runs/x", *bad])
    assert phatgoose.parse_args(["--out", "runs/x", "--top-k", "5", "--generalist-expert"]).top_k == 5
