"""Checks on tiny random experts; needs no downloaded models or data."""

import torch

import btx
import gpt

TINY = gpt.Config(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=8)
PADDED_ROWS = 8  # released checkpoints pad the embedding beyond vocab_size


def experts(n: int = 4) -> list[dict[str, torch.Tensor]]:
    """n random tiny GPTs as checkpoints.load returns them: no lm_head key, padded embedding."""
    out = []
    for seed in range(n):
        torch.manual_seed(seed)
        state = {name: p.detach().clone() for name, p in gpt.GPT(TINY).named_parameters()}
        state["transformer.wte.weight"] = torch.cat(
            [state["transformer.wte.weight"], torch.randn(PADDED_ROWS, TINY.n_embd)]
        )
        out.append(state)
    return out


def test_experts_keep_their_ffn_and_the_rest_is_averaged():
    sources = experts()
    state = btx.moe_state_dict(sources, layers=[0, 1], vocab_size=TINY.vocab_size)
    for e, source in enumerate(sources):
        assert torch.equal(
            state[f"transformer.h.1.mlp.experts.{e}.c_fc.weight"], source["transformer.h.1.mlp.c_fc.weight"]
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
    assert state["transformer.wte.weight"].shape == (TINY.vocab_size, TINY.n_embd)
    assert state["lm_head.weight"] is state["transformer.wte.weight"]


def test_build_loads_every_weight_but_the_routers():
    sources = experts()
    model = btx.build(TINY, sources, top_k=2, layers=[1])
    torch.testing.assert_close(
        model.transformer.h[1].mlp.experts[2].c_fc.weight, sources[2]["transformer.h.1.mlp.c_fc.weight"]
    )
    assert model.lm_head.weight is model.transformer.wte.weight


def test_no_moe_layers_gives_the_averaged_dense_model():
    sources = experts()
    model = btx.build(TINY, sources, top_k=2, layers=[])
    assert isinstance(model.transformer.h[0].mlp, gpt.MLP)
    mean = torch.stack([s["transformer.h.0.mlp.c_fc.weight"] for s in sources]).mean(0)
    torch.testing.assert_close(model.transformer.h[0].mlp.c_fc.weight, mean)


def test_identical_experts_match_the_dense_model():
    source = experts(1)[0]
    dense = gpt.GPT(TINY).eval()
    embedding = source["transformer.wte.weight"][: TINY.vocab_size]
    dense.load_state_dict({**source, "transformer.wte.weight": embedding, "lm_head.weight": embedding})
    routed = btx.build(TINY, [source] * 4, top_k=2, layers=None).eval()
    x = torch.randint(0, TINY.vocab_size, (2, TINY.block_size), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(routed(x), dense(x))
