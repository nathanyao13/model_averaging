"""
Branch-Train-MiX (BTX, arXiv 2403.07816): each expert's feed-forward (FFN) layers become the experts of a
mixture-of-experts layer, every other weight is averaged across the experts (sec. 3.2), and the whole model is
finetuned on all four pools with a load-balancing loss (sec. 3.3, 4.1.2).

Defaults meet the course limits: top-1 routing in all layers (~124M active parameters per token). The paper's
top-2 in all layers (~180M) exceeds the 150M limit, so it runs only with --over-limit, as a reference.

    python3 solutions/btx.py --out runs/btx --steps 5 --warmup 2                         # smoke test
    python3 solutions/btx.py --out runs/btx_top2_l5 --steps N --top-k 2 --layers 7 8 9 10 11   # ~147M active
    python3 solutions/btx.py --out runs/btx_paper --steps N --top-k 2 --over-limit         # reference only
    python3 solutions/btx.py --out runs/dense --steps N --layers                           # baseline: averaged, dense
    python3 solutions/btx.py --out runs/upcycle --steps N --init generalist                # baseline: sparse upcycling
    python3 code/create_submission.py runs/btx

Writes model.pt, model_def.py (a copy of moe_model_def.py), train.log and dev_window_losses.pt to --out.
"""

import argparse
import functools
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import checkpoints  # noqa: E402
import create_submission  # noqa: E402
import data  # noqa: E402
import evaluation  # noqa: E402
import gpt  # noqa: E402
import merging  # noqa: E402
import moe_model_def as moe  # noqa: E402
import training  # noqa: E402

logger = logging.getLogger(__name__)
ACTIVE_LIMIT = 150_000_000  # README rule 3: active parameters per token


def moe_state_dict(experts: list[checkpoints.StateDict], layers: list[int], vocab_size: int) -> checkpoints.StateDict:
    """Weights for to_btx(..., layers), routers excluded: expert e's FFN at mlp.experts.{e} in `layers`, the
    average of all experts everywhere else (FFNs of the other layers included). The embedding is trimmed to
    vocab_size rows and tied to lm_head."""
    rest, ffns = merging.split_ffn(experts)
    mean_ffn = merging.average(ffns)
    state = dict(rest)
    for name, mean in mean_ffn.items():  # transformer.h.{i}.mlp.{c_fc,c_proj}.{weight,bias}
        if int(name.split(".")[2]) in layers:
            state |= {name.replace(".mlp.", f".mlp.experts.{e}."): ffn[name] for e, ffn in enumerate(ffns)}
        else:
            state[name] = mean
    state["transformer.wte.weight"] = state["lm_head.weight"] = state["transformer.wte.weight"][:vocab_size]
    return state


def build(config: gpt.Config, experts: list[checkpoints.StateDict], top_k: int, layers: list[int] | None) -> gpt.GPT:
    """A BTX model (MoE in `layers`, default all) with every weight but the routers loaded from the experts."""
    model = moe.to_btx(gpt.GPT(config), n_experts=len(experts), top_k=top_k, layers=layers)
    state = moe_state_dict(experts, model.moe_settings["layers"], config.vocab_size)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not name.endswith("mlp.router.weight") for name in missing):
        raise ValueError(f"missing {missing}, unexpected {unexpected}")
    return model


def active_parameters(model: torch.nn.Module, window: torch.Tensor) -> float:
    """The scorer's estimate of active parameters per token (create_submission.active_parameters), measured in
    eval mode so that no routing is left behind for the load-balancing loss."""
    was_training = model.training
    try:
        return create_submission.active_parameters(model.eval(), window, window.device.type)
    finally:
        model.train(was_training)


def evaluate(model: gpt.GPT, args: argparse.Namespace, step: int) -> None:
    """Log dev loss against training tokens (the compute curve) and save the per-window losses for paired
    bootstrap intervals."""
    losses = evaluation.window_losses(model, "cuda")
    by_domain = " | ".join(f"{d} {w.mean().item():.4f}" for d, w in losses.items())
    tokens = step * args.batch_size * model.config.block_size
    logger.info("dev step %d | tokens %d | %s | mean %.4f", step, tokens, by_domain, evaluation.score(losses))
    torch.save(losses, args.out / "dev_window_losses.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument("--steps", required=True, type=int, help="optimizer steps (set from measured throughput)")
    parser.add_argument("--top-k", type=int, default=1, help="experts per token (BTX sec. 3.2: 2; 1 fits 150M)")
    parser.add_argument(
        "--layers", type=int, nargs="*", help="blocks that get MoE (BTX: all, the default; none: dense baseline)"
    )
    parser.add_argument(
        "--init",
        choices=["experts", "generalist"],
        default="experts",
        help="experts: BTX; generalist: 4 copies of the generalist, i.e. sparse upcycling (BTX sec. 4.1.2)",
    )
    parser.add_argument("--over-limit", action="store_true", help="allow > 150M active parameters (reference runs)")
    parser.add_argument("--eval-every", type=int, default=0, help="steps between dev evaluations (0: only at the end)")
    parser.add_argument("--alpha", type=float, default=0.01, help="load-balancing loss weight (BTX sec. 4.1.1)")
    parser.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (BTX sec. 4.1.2)")
    parser.add_argument("--warmup", type=int, default=100, help="warmup steps (BTX sec. 4.1.2)")
    parser.add_argument("--final", type=float, default=0.1, help="final lr as a fraction of peak (BTX sec. 4.1.2)")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="AdamW weight decay (BTX sec. 4.1.2)")
    parser.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    parser.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass")
    parser.add_argument("--seed", type=int, default=0, help="router initialization and data order")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "train.log", mode="w")],
    )
    logger.info("settings: %s", vars(args))
    torch.manual_seed(args.seed)

    config = gpt.config_from_header(gpt.read_header(checkpoints.path("seed")))
    if args.init == "experts":
        experts = [checkpoints.load(f"expert_{domain}")[1] for domain in checkpoints.DOMAINS]
    else:
        experts = [checkpoints.load("generalist")[1]] * len(checkpoints.DOMAINS)
    model = build(config, experts, args.top_k, args.layers).cuda()
    pools: list[np.ndarray] = [data.read_tokens(str(ROOT / "pool" / f"{d}.bin")) for d in checkpoints.DOMAINS]

    active = active_parameters(model, torch.from_numpy(pools[0][: config.block_size].astype(np.int64)).cuda())
    total = sum(p.numel() for p in model.parameters())
    logger.info("model: %s parameters, %.1fM active, MoE %s", f"{total:,}", active / 1e6, model.moe_settings)
    if active > ACTIVE_LIMIT and not args.over_limit:
        raise SystemExit(f"{active / 1e6:.1f}M active parameters exceed the 150M limit (--over-limit to allow)")

    get_batch = training.sampler(pools, seq_len=config.block_size, seed=args.seed, device="cuda")
    optimizer = training.adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    schedule = functools.partial(training.cosine, steps=args.steps, warmup=args.warmup, final=args.final)

    def evaluate_during_training(step: int) -> None:
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:  # the last runs after saving
            evaluate(model, args, step)

    training.train(
        model,
        optimizer,
        LambdaLR(optimizer, schedule),
        get_batch,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        aux_loss=lambda m: args.alpha * moe.load_balancing_loss(m),
        on_step=evaluate_during_training,
    )

    moe.save(model, str(args.out))  # before the final evaluation, so a failed evaluation loses no training
    shutil.copyfile(ROOT / "solutions" / "moe_model_def.py", args.out / "model_def.py")
    logger.info("saved %s and model_def.py", args.out / "model.pt")
    evaluate(model, args, args.steps)


if __name__ == "__main__":
    main()
