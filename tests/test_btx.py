"""Checks on tiny random experts; needs no downloaded models or data."""

import dataclasses

import pytest
import torch

import btx
import create_submission
import gpt
import moe_model_def as moe

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)
PADDED_ROWS = 8  # released checkpoints pad the embedding beyond vocab_size


def experts(n: int = 4) -> list[dict[str, torch.Tensor]]:
    """n random tiny GPTs as checkpoints.load returns them: no lm_head key, padded embedding."""
    out = []
    for seed in range(n):
        torch.manual_seed(seed)
        state = {name: p.detach().clone() for name, p in gpt.GPT(TINY).named_parameters()}
        state["transformer.wte.weight"] = torch.cat(
            [
                state["transformer.wte.weight"],
                torch.randn(PADDED_ROWS, TINY.n_embd),
            ]
        )
        out.append(state)
    return out


def test_experts_keep_their_ffn_and_the_rest_is_averaged():
    sources = experts()
    state = btx.moe_state_dict(sources, layers=[0, 1], vocab_size=TINY.vocab_size)
    for e, source in enumerate(sources):
        assert torch.equal(
            state[f"transformer.h.1.mlp.experts.{e}.c_fc.weight"],
            source["transformer.h.1.mlp.c_fc.weight"],
        )
    mean = torch.stack([s["transformer.h.1.attn.c_attn.weight"] for s in sources]).mean(0)
    torch.testing.assert_close(state["transformer.h.1.attn.c_attn.weight"], mean)
    assert "transformer.h.1.mlp.c_fc.weight" not in state


def test_ffns_outside_moe_layers_are_averaged():
    sources = experts()
    state = btx.moe_state_dict(sources, layers=[1], vocab_size=TINY.vocab_size)
    mean = torch.stack([s["transformer.h.0.mlp.c_proj.bias"] for s in sources]).mean(0)
    torch.testing.assert_close(state["transformer.h.0.mlp.c_proj.bias"], mean)
    assert not any(name.startswith("transformer.h.0.mlp.experts") for name in state)


def test_embedding_is_trimmed_and_tied():
    state = btx.moe_state_dict(experts(), layers=[0, 1], vocab_size=TINY.vocab_size)
    assert state["transformer.wte.weight"].shape == (
        TINY.vocab_size,
        TINY.n_embd,
    )
    assert state["lm_head.weight"] is state["transformer.wte.weight"]


def test_build_loads_every_weight_but_the_routers():
    sources = experts()
    model = btx.build(TINY, sources, top_k=2, layers=[1])
    torch.testing.assert_close(
        model.transformer.h[1].mlp.experts[2].c_fc.weight,
        sources[2]["transformer.h.1.mlp.c_fc.weight"],
    )
    assert model.lm_head.weight is model.transformer.wte.weight


def test_build_takes_any_number_of_experts():
    sources = experts(5)  # four domain experts plus the generalist
    model = btx.build(TINY, sources, top_k=2, layers=[1])
    assert len(model.transformer.h[1].mlp.experts) == 5
    torch.testing.assert_close(
        model.transformer.h[1].mlp.experts[4].c_proj.weight,
        sources[4]["transformer.h.1.mlp.c_proj.weight"],
    )


def test_no_moe_layers_gives_the_averaged_dense_model():
    sources = experts()
    model = btx.build(TINY, sources, top_k=2, layers=[])
    assert isinstance(model.transformer.h[0].mlp, gpt.MLP)
    mean = torch.stack([s["transformer.h.0.mlp.c_fc.weight"] for s in sources]).mean(0)
    torch.testing.assert_close(model.transformer.h[0].mlp.c_fc.weight, mean)


def test_active_parameters_count_only_the_routed_experts():
    config = dataclasses.replace(TINY, vocab_size=create_submission.VOCAB)  # the scorer requires a full vocabulary
    window = torch.zeros(config.block_size, dtype=torch.int64)
    top1, top2 = (moe.to_btx(gpt.GPT(config), n_experts=4, top_k=k) for k in (1, 2))
    ffn_weights = 2 * config.n_embd * 4 * config.n_embd  # c_fc + c_proj
    assert btx.active_parameters(top2, window) - btx.active_parameters(top1, window) == pytest.approx(
        config.n_layer * ffn_weights
    )
    assert top2.training and all(block.mlp.last_routing is None for block in top2.transformer.h)


def test_previous_outputs(tmp_path):
    assert btx.previous_outputs(tmp_path) == []
    written = {"model.pt", "train.log", "submission.log", "submission_test.log"}
    written |= {"dev_window_losses_0.json", "dev_window_losses.json"}
    for name in [*written, "notes.txt"]:
        (tmp_path / name).touch()
    assert {path.name for path in btx.previous_outputs(tmp_path)} == written  # never files the workflow did not write


def test_previous_outputs_of_a_missing_directory(tmp_path):
    assert btx.previous_outputs(tmp_path / "new") == []


@pytest.mark.parametrize(
    "bad",
    [
        ["--steps", "0"],
        ["--batch-size", "5", "--micro-batch", "2"],
        ["--micro-batch", "0"],
        ["--batch-size", "0"],
    ],
)
def test_parse_args_rejects_untrainable_settings(bad):
    with pytest.raises(SystemExit):
        btx.parse_args(["--out", "runs/x", "--steps", "10", *bad])  # the later --steps wins
    assert btx.parse_args(["--out", "runs/x", "--steps", "10"]).micro_batch == 4


def test_save_stages_and_replaces_both_files(tmp_path):
    model = moe.to_btx(gpt.GPT(TINY), n_experts=4, top_k=2)
    (tmp_path / "model_def.py").write_text("stale")
    btx.save(model, tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "model.pt",
        "model_def.py",
    ]  # staging removed
    assert (tmp_path / "model_def.py").read_text() == (btx.ROOT / "solutions" / "moe_model_def.py").read_text()


def test_limit_violations():
    assert btx.limit_violations(220_000_000, 147e6) == []
    assert btx.limit_violations(352_000_000, 124e6) == ["352.0M parameters > 300M"]
    assert len(btx.limit_violations(352_000_000, 180e6)) == 2


def test_identical_experts_match_the_dense_model():
    source = experts(1)[0]
    dense = gpt.GPT(TINY).eval()
    embedding = source["transformer.wte.weight"][: TINY.vocab_size]
    dense.load_state_dict(
        {
            **source,
            "transformer.wte.weight": embedding,
            "lm_head.weight": embedding,
        }
    )
    routed = btx.build(TINY, [source] * 4, top_k=2, layers=None).eval()  # top-2 weights sum to 1
    x = torch.randint(
        0,
        TINY.vocab_size,
        (2, TINY.block_size),
        generator=torch.Generator().manual_seed(0),
    )
    with torch.no_grad():
        torch.testing.assert_close(routed(x), dense(x))
