"""
Branch-Train-MiX (BTX, arXiv 2403.07816): each expert's feed-forward (FFN) layers become the experts of a
mixture-of-experts layer, every other weight is averaged across the experts (sec. 3.2), and the whole model is
finetuned on all four pools with a load-balancing loss (sec. 3.3, 4.1.2).

BTX adds its general-purpose seed model as a fifth "generalist" expert (sec. 4.1.1). Our seed is only partly
trained, so the generalist (models/generalist.bin: the seed trained as long as the experts, on the general mix)
takes that role; --no-generalist-expert drops it. BTX also finetunes on the generalist's own data; we have only
the four domain pools. The load-balancing loss is computed per micro-batch, where BTX uses the whole batch.

The paper routes each token to its top-2 experts in every layer, which here would be about 180M active and
about 352M total parameters, over the course limits of 150M and 300M. The default keeps top-2 routing but uses
MoE in 5 layers (about 147M active, about 220M total), placed in every other layer as in GShard (arXiv
2006.16668, sec. 2.1); 6 such layers would be about 152M active. A run over either limit needs --over-limit and
serves only as a reference.

    python3 solutions/btx.py --out runs/btx --steps 5 --warmup 2                  # smoke test
    python3 solutions/btx.py --out runs/btx --steps N --eval-every 200            # default, with compute curve
    python3 solutions/btx.py --out runs/btx_paper --steps N --layers {0..11} --over-limit   # reference only
    python3 solutions/btx.py --out runs/btx_top1 --steps N --top-k 1 --layers {0..11} --no-generalist-expert
    python3 solutions/btx.py --out runs/dense --steps N --layers                  # baseline: all 5 models averaged
    python3 solutions/btx.py --out runs/upcycle --steps N --init generalist       # baseline: sparse upcycling
    python3 code/create_submission.py runs/btx

({0..11} is bash brace expansion: layers 0 to 11. The top-1 run, Switch routing, is about 124M active and 295M
total.) Writes model.pt, model_def.py (a copy of moe_model_def.py), train.log, dev_window_losses_<step>.json
per dev evaluation (the compute curve), and a copy of the last as dev_window_losses.json (the final model) to
--out, which must not hold an earlier run's outputs unless --overwrite is passed. With --eval-every, the model
is also saved at each evaluation, so a failed run keeps its last evaluated checkpoint.
"""

import argparse
import functools
import logging
import os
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
DEFAULT_LAYERS = [
    3,
    5,
    7,
    9,
    11,
]  # every other block (GShard sec. 2.1), 5 to stay under ACTIVE_LIMIT with top-2


def moe_state_dict(experts: list[checkpoints.StateDict], layers: list[int], vocab_size: int) -> checkpoints.StateDict:
    """Weights for to_btx(..., layers), routers excluded: expert e's FFN at mlp.experts.{e} in `layers`, the
    average of all experts everywhere else (FFNs of the other layers included). The embedding is trimmed to
    vocab_size rows and tied to lm_head."""
    rest, ffns = merging.split_ffn(experts)
    mean_ffn = merging.average(ffns)
    state = dict(rest)
    for (
        name,
        mean,
    ) in mean_ffn.items():  # transformer.h.{i}.mlp.{c_fc,c_proj}.{weight,bias}
        if int(name.split(".")[2]) in layers:
            state |= {name.replace(".mlp.", f".mlp.experts.{e}."): ffn[name] for e, ffn in enumerate(ffns)}
        else:
            state[name] = mean
    state["transformer.wte.weight"] = state["lm_head.weight"] = state["transformer.wte.weight"][:vocab_size]
    return state


def build(
    config: gpt.Config,
    experts: list[checkpoints.StateDict],
    top_k: int,
    layers: list[int] | None,
) -> gpt.GPT:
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


def limit_violations(total: int, active: float) -> list[str]:
    """The course limits (README rule 3) that a model with these parameter counts breaks."""
    violations = []
    if total > create_submission.MAX_PARAMETERS:
        violations.append(f"{total / 1e6:.1f}M parameters > {create_submission.MAX_PARAMETERS / 1e6:.0f}M")
    if active > ACTIVE_LIMIT:
        violations.append(f"{active / 1e6:.1f}M active > {ACTIVE_LIMIT / 1e6:.0f}M")
    return violations


def previous_outputs(out: Path) -> list[Path]:
    """Files that an earlier run of this script, or create_submission.py, left in `out`."""
    named = [out / name for name in ("model.pt", "model_def.py", "train.log")]
    globbed = [
        *out.glob("submission*.log"),
        *out.glob("dev_window_losses*.json"),
    ]
    return [path for path in named if path.exists()] + sorted(globbed)


def save(model: gpt.GPT, out: Path) -> None:
    """model.pt and model_def.py, the files create_submission.py loads. Each is written to a staging directory,
    then moved into place, so an interrupted save leaves the previous files intact."""
    staging = out / ".saving"
    staging.mkdir(exist_ok=True)
    moe.save(model, str(staging))
    shutil.copyfile(ROOT / "solutions" / "moe_model_def.py", staging / "model_def.py")
    for name in ("model.pt", "model_def.py"):
        os.replace(staging / name, out / name)
    staging.rmdir()
    logger.info("saved %s and model_def.py", out / "model.pt")


def evaluate(model: gpt.GPT, args: argparse.Namespace, step: int) -> evaluation.Losses:
    """Log dev loss against training tokens (the compute curve) and save the per-window losses, for paired
    bootstrap intervals, as dev_window_losses_<step>.json."""
    losses = evaluation.window_losses(model, "cuda")
    by_domain = " | ".join(f"{d} {w.mean().item():.4f}" for d, w in losses.items())
    tokens = step * args.batch_size * model.config.block_size
    logger.info(
        "dev step %d | tokens %d | %s | mean %.4f",
        step,
        tokens,
        by_domain,
        evaluation.score(losses),
    )
    evaluation.save(losses, args.out / f"dev_window_losses_{step}.json")
    return losses


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete an earlier run's outputs in --out first",
    )
    parser.add_argument(
        "--steps",
        required=True,
        type=int,
        help="optimizer steps (set from measured throughput)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="experts per token (BTX sec. 3.2: 2). 1 is Switch routing (sec. 3.3), which weights the chosen expert "
        "by its softmax probability, about 1/n_experts with a new router, so the experts start scaled down",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="*",
        default=DEFAULT_LAYERS,
        help=f"blocks that get MoE (default {DEFAULT_LAYERS}; BTX: all 12; none: dense baseline)",
    )
    parser.add_argument(
        "--init",
        choices=["experts", "generalist"],
        default="experts",
        help="experts: BTX; generalist: the generalist copied into every expert, i.e. sparse upcycling "
        "(BTX sec. 4.1.2)",
    )
    parser.add_argument(
        "--generalist-expert",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add the generalist as a fifth expert (BTX sec. 4.1.1)",
    )
    parser.add_argument(
        "--over-limit",
        action="store_true",
        help="allow > 150M active or > 300M total parameters (reference runs)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="steps between dev evaluations (0: only at the end)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="load-balancing loss weight (BTX sec. 4.1.1)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="peak learning rate (BTX sec. 4.1.2)",
    )
    parser.add_argument("--warmup", type=int, default=100, help="warmup steps (BTX sec. 4.1.2)")
    parser.add_argument(
        "--final",
        type=float,
        default=0.1,
        help="final lr as a fraction of peak (BTX sec. 4.1.2)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="AdamW weight decay (BTX sec. 4.1.2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="sequences of 2,048 tokens per step",
    )
    parser.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="router initialization and data order",
    )
    args = parser.parse_args(argv)
    # Checked here, not only in training.train, so an --overwrite run that cannot train keeps the earlier outputs.
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.micro_batch < 1 or args.batch_size < 1 or args.batch_size % args.micro_batch:
        parser.error("--batch-size and --micro-batch must be positive, and --micro-batch must divide --batch-size")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    previous = previous_outputs(args.out)
    if previous and not args.overwrite:
        raise SystemExit(f"{args.out} holds an earlier run's outputs: use a new --out, or --overwrite to delete them")
    torch.manual_seed(args.seed)

    # Build and check the model before touching --out, so a run that cannot start leaves earlier outputs intact.
    config = gpt.config_from_header(gpt.read_header(checkpoints.path("seed")))
    names = [f"expert_{domain}" for domain in checkpoints.DOMAINS]
    if args.generalist_expert:
        names.append("generalist")
    if args.init == "generalist":
        names = ["generalist"] * len(names)
    loaded = {name: checkpoints.load(name)[1] for name in set(names)}
    model = build(config, [loaded[name] for name in names], args.top_k, args.layers).cuda()
    del loaded  # up to 2.5 GB of host memory, no longer needed
    pools: list[np.ndarray] = [data.read_tokens(str(ROOT / "pool" / f"{d}.bin")) for d in checkpoints.DOMAINS]
    active = active_parameters(
        model,
        torch.from_numpy(pools[0][: config.block_size].astype(np.int64)).cuda(),
    )
    total = create_submission.count_parameters(model)
    violations = limit_violations(total, active)
    if violations and not args.over_limit:
        raise SystemExit(f"over the course limits: {', '.join(violations)} (--over-limit to allow)")
    get_batch = training.sampler(pools, seq_len=config.block_size, seed=args.seed, device="cuda")

    args.out.mkdir(parents=True, exist_ok=True)
    for path in previous:
        path.unlink()
    shutil.rmtree(args.out / ".saving", ignore_errors=True)  # left by an interrupted save
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.out / "train.log", mode="w"),
        ],
    )
    logger.info("settings: %s", vars(args))
    logger.info("experts: %s", names)
    logger.info(
        "model: %s parameters, %.1fM active, muP width_mult %g, MoE %s",
        f"{total:,}",
        active / 1e6,
        config.width_mult,
        model.moe_settings,
    )

    optimizer = training.adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    schedule = functools.partial(training.cosine, steps=args.steps, warmup=args.warmup, final=args.final)

    def save_and_evaluate(step: int) -> None:
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:  # the last step is handled below
            save(model, args.out)
            evaluate(model, args, step)

    if args.eval_every:
        evaluate(model, args, 0)  # the merged model before finetuning: the compute curve's first point
    training.train(
        model,
        optimizer,
        LambdaLR(optimizer, schedule),
        get_batch,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        aux_loss=lambda m: args.alpha * moe.load_balancing_loss(m),
        on_step=save_and_evaluate,
    )
    save(model, args.out)  # before the final evaluation, so a failed evaluation loses no training
    # The saved model's losses under the name scripts/run.sh reuses instead of scoring the model again.
    evaluation.save(evaluate(model, args, args.steps), args.out / "dev_window_losses.json")


if __name__ == "__main__":
    main()
