"""
PHATGOOSE (arXiv 2402.05859): each expert becomes one low-rank module per linear layer of the blocks, on a frozen
base. Each module gets a gate trained post hoc on its expert's data with everything else frozen (sec. 3). At
inference, the standardized gates route each token to its top-2 modules at every linear layer
(moe_model_def.LoRAMoELinear, StandardizedRouter).

Settings follow the paper (sec. 3, 4.1) and the official code (github.com/r-three/phatgoose: colm/experiments/
train.gin, bash_scripts/train_gate.sh, src/procedures/trainer.py, src/models/addons/moe.py): a zero-initialized
gate vector v, sigmoid(v . x) scaling the module's input, 100 steps, AdamW at lr 5e-3 without weight decay, a
constant schedule with 6% warmup, gradient clipping at 1.0, and top-2 routing.

Deviations:
- Modules: the paper trains rank-16 LoRAs; our experts are full finetunes, so each module is the truncated SVD of
  expert - seed for its linear layer (merging.low_rank: the best rank-r approximation). The rank sets how much of
  each expert survives, so the default, 80, is close to the largest under the limit: about 147.4M active by the
  scorer's estimate, where rank 89 would be 150.04M. --rank 16 is the paper's size.
- Everything outside the block linears (embeddings, LayerNorms, biases) is the seed's, the paper's frozen base;
  the experts' changes there are dropped. --reconstruction-ranks measures what this and the SVD cost.
- GPT-2 computes q, k and v with one linear (attn.c_attn), so they share one module and one router.
- Gates train on pool/<domain> (README rule 1), not the experts' own training data, in 2,048-token sequences. The
  paper's step is 1,024 sequences of at most 512 tokens (official p3_t5xl.gin: 32 x 32 accumulation); the default,
  64 sequences, is a quarter of its tokens, so that 4 gates fit the 2-hour budget (to check against throughput).
- Optional, --generalist-expert: the generalist as a fifth module (generalist - seed), as BTX adds one (BTX sec.
  4.1.1). Its gate trains on an equal mix of the four pools, since we do not have its general data.

    python3 solutions/phatgoose.py --out runs/phatgoose --steps 5 --batch-size 4    # smoke test
    python3 solutions/phatgoose.py --out runs/phatgoose                              # default
    python3 solutions/phatgoose.py --out runs/phatgoose_r16 --rank 16                # the paper's rank
    python3 solutions/phatgoose.py --out runs/recon --reconstruction-ranks 16 32 64 80 768
    python3 code/create_submission.py runs/phatgoose

Writes model.pt, model_def.py (a copy of moe_model_def.py), train.log and dev_window_losses.json to --out, which
must not hold an earlier run's outputs unless --overwrite is passed. --reconstruction-ranks instead scores the seed
and, for each expert and rank, the dense model seed + B A (no routing) on dev, to choose the rank (rank 768 keeps
every linear delta exactly), writing train.log and dev_window_losses_<name>.json; run it without scripts/run.sh,
since it saves no model.
"""

import argparse
import contextlib
import functools
import logging
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
LINEARS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")  # every nn.Linear in a block (gpt.py)
Factors = dict[str, tuple[torch.Tensor, torch.Tensor]]  # block linear, e.g. transformer.h.3.mlp.c_fc -> (B, A)


# 1. Modules: truncated SVD of each expert's change to each block linear


def linear_names(n_layer: int) -> list[str]:
    return [f"transformer.h.{i}.{linear}" for i in range(n_layer) for linear in LINEARS]


def factors(
    seed: checkpoints.StateDict,
    model: checkpoints.StateDict,
    rank: int,
    n_layer: int,
    device: str = "cpu",
) -> Factors:
    """(B, A) per block linear, with B @ A the best rank-`rank` approximation of model - seed, computed on `device`
    and returned on the CPU."""
    out = {}
    for name in linear_names(n_layer):
        delta = model[f"{name}.weight"].to(device) - seed[f"{name}.weight"].to(device)
        b, a = merging.low_rank(delta, rank)
        out[name] = b.cpu(), a.cpu()
    return out


def _tie_embedding(state: checkpoints.StateDict, vocab_size: int) -> checkpoints.StateDict:
    """Trim the padded embedding to vocab_size rows and tie lm_head to it, in place."""
    state["transformer.wte.weight"] = state["lm_head.weight"] = state["transformer.wte.weight"][:vocab_size]
    return state


def phatgoose_state_dict(seed: checkpoints.StateDict, experts: list[Factors], vocab_size: int) -> checkpoints.StateDict:
    """Weights for to_phatgoose, routers excluded: the seed as the frozen base, expert e's factors as A[e], B[e]."""
    state = dict(seed)
    for name in experts[0]:
        for kind in ("weight", "bias"):
            state[f"{name}.base.{kind}"] = state.pop(f"{name}.{kind}")
        state[f"{name}.B"] = torch.stack([expert[name][0] for expert in experts])
        state[f"{name}.A"] = torch.stack([expert[name][1] for expert in experts])
    return _tie_embedding(state, vocab_size)


def build(config: gpt.Config, seed: checkpoints.StateDict, experts: list[Factors], top_k: int) -> gpt.GPT:
    """A PHATGOOSE model with every weight but the gates loaded; the gates stay zero until train_gate."""
    rank = next(iter(experts[0].values()))[1].shape[0]
    model = moe.to_phatgoose(gpt.GPT(config), n_experts=len(experts), rank=rank, top_k=top_k)
    missing, unexpected = model.load_state_dict(phatgoose_state_dict(seed, experts, config.vocab_size), strict=False)
    if unexpected or any(not name.endswith("router.gates") for name in missing):
        raise ValueError(f"missing {missing}, unexpected {unexpected}")
    return model


def reconstruction(config: gpt.Config, seed: checkpoints.StateDict, expert: Factors) -> gpt.GPT:
    """A dense GPT: the seed with B @ A added to each block linear's weight, i.e. one expert as PHATGOOSE keeps it."""
    state = dict(seed)
    for name, (b, a) in expert.items():
        state[f"{name}.weight"] = state[f"{name}.weight"] + b @ a
    model = gpt.GPT(config)
    model.load_state_dict(_tie_embedding(state, config.vocab_size))
    return model


# 2. Gate training


class GatedLoRA(nn.Module):
    """Gate training only (paper sec. 3): base(x) + B A (sigmoid(v . x) x), with base, A and B frozen and v
    zero-initialized, as the official input gate (src/models/addons/moe.py, learn_input_gate "only_sigmoid"). The
    gate is computed in fp32, as the routers are."""

    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor):
        super().__init__()
        self.base, self.A, self.B = base, A.detach(), B.detach()
        self.gate = nn.Parameter(torch.zeros(base.in_features, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            gate = torch.sigmoid(x.float() @ self.gate)[..., None]
        return self.base(x) + F.linear(F.linear(x * gate.to(x.dtype), self.A), self.B)


@contextlib.contextmanager
def single_expert(model: gpt.GPT, e: int) -> Iterator[list[GatedLoRA]]:
    """Within the block, every LoRAMoELinear is replaced by expert e's module behind a new GatedLoRA. On a normal
    exit, the gate vectors become row e of the routers' gates. The LoRAMoELinear layers always come back."""
    swapped = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, moe.LoRAMoELinear)
    ]
    gated = [GatedLoRA(layer.base, layer.A[e], layer.B[e]) for _, _, layer in swapped]
    for (parent, name, _), module in zip(swapped, gated, strict=True):
        setattr(parent, name, module)
    try:
        yield gated
        with torch.no_grad():
            for (_, _, layer), module in zip(swapped, gated, strict=True):
                layer.router.gates[e].copy_(module.gate)
    finally:
        for parent, name, layer in swapped:
            setattr(parent, name, layer)


def train_gate(model: gpt.GPT, e: int, get_batch: Callable[[int], training.Batch], args: argparse.Namespace) -> None:
    """Train expert e's gates alone, everything else frozen (official train_gate.sh: trainable_params ".*gate.*"),
    and write them into the routers. Plain AdamW at args.lr: the gates are new, so muP's per-group rates do not
    apply; betas are PyTorch's defaults (the official optimizer code was not checked)."""
    model.requires_grad_(False)
    with single_expert(model, e) as gated:
        gates = [module.gate for module in gated]
        group = {"params": gates, "lr": args.lr, "lr_mult": 1.0, "weight_decay": 0.0}  # lr_mult: training.train logs
        optimizer = torch.optim.AdamW([group], fused=gates[0].is_cuda)
        schedule = functools.partial(training.constant, warmup=int(args.warmup_ratio * args.steps))
        training.train(
            model,
            optimizer,
            LambdaLR(optimizer, schedule),
            get_batch,
            steps=args.steps,
            batch_size=args.batch_size,
            micro_batch=args.micro_batch,
            clip=1.0,  # official src/procedures/trainer.py: gradient_clipping=1.0
        )


# 3. Checks and outputs (as in btx.py)


def active_parameters(model: torch.nn.Module, window: torch.Tensor) -> float:
    """The scorer's estimate of active parameters per token (create_submission.active_parameters), in eval mode."""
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
    globbed = [*out.glob("submission*.log"), *out.glob("dev_window_losses*.json")]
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


def evaluate(model: torch.nn.Module, path: Path, name: str) -> None:
    """Log the model's dev loss per domain and save its per-window losses to `path`."""
    losses = evaluation.window_losses(model, "cuda")
    by_domain = " | ".join(f"{d} {w.mean().item():.4f}" for d, w in losses.items())
    logger.info("dev %s | %s | mean %.4f", name, by_domain, evaluation.score(losses))
    evaluation.save(losses, path)


def start_outputs(out: Path, previous: list[Path]) -> None:
    """Delete an earlier run's outputs and log to out/train.log as well as the console."""
    out.mkdir(parents=True, exist_ok=True)
    for path in previous:
        path.unlink()
    shutil.rmtree(out / ".saving", ignore_errors=True)  # left by an interrupted save
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "train.log", mode="w")],
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument("--overwrite", action="store_true", help="delete an earlier run's outputs in --out first")
    parser.add_argument("--rank", type=int, default=80, help="module rank (paper: 16; 88 is the most under 150M)")
    parser.add_argument("--top-k", type=int, default=2, help="modules per token at each linear (paper sec. 4.1: 2)")
    parser.add_argument("--steps", type=int, default=100, help="gate-training steps per expert (paper sec. 3: 100)")
    parser.add_argument("--lr", type=float, default=5e-3, help="gate learning rate (paper sec. 4.1: 5e-3)")
    parser.add_argument("--warmup-ratio", type=float, default=0.06, help="warmup fraction (paper sec. 4.1: 0.06)")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="sequences of 2,048 tokens per step (paper: 1,024 of 512)"
    )
    parser.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass")
    parser.add_argument(
        "--generalist-expert",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="add the generalist as a fifth module, its gate trained on all four pools",
    )
    parser.add_argument("--over-limit", action="store_true", help="allow > 150M active or > 300M total parameters")
    parser.add_argument(
        "--reconstruction-ranks",
        type=int,
        nargs="+",
        help="instead of training: dev loss of seed + B A per expert at each rank, to choose --rank",
    )
    parser.add_argument("--seed", type=int, default=0, help="data order")
    args = parser.parse_args(argv)
    # Checked here, so an --overwrite run that cannot train keeps the earlier outputs.
    n_experts = len(checkpoints.DOMAINS) + args.generalist_expert
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.micro_batch < 1 or args.batch_size < 1 or args.batch_size % args.micro_batch:
        parser.error("--batch-size and --micro-batch must be positive, and --micro-batch must divide --batch-size")
    if args.rank < 1 or any(rank < 1 for rank in args.reconstruction_ranks or []):
        parser.error("ranks must be at least 1")
    if not 1 <= args.top_k <= n_experts:
        parser.error(f"--top-k must be in [1, {n_experts}]")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    return args


def check_ranks(args: argparse.Namespace, config: gpt.Config) -> None:
    """Exit if a rank exceeds n_embd, the smallest dimension of a block linear (merging.low_rank's limit), before
    any output is touched. parse_args cannot check this: the dimension comes from the seed's header."""
    ranks = [args.rank, *(args.reconstruction_ranks or [])]
    if max(ranks) > config.n_embd:
        raise SystemExit(f"ranks must be at most {config.n_embd}, the smallest dimension of a block linear")


def reconstruct(args: argparse.Namespace, config: gpt.Config, seed: checkpoints.StateDict, sources: dict) -> None:
    """--reconstruction-ranks: score the seed, then seed + B A for each expert and rank."""
    model = gpt.GPT(config)
    model.load_state_dict(_tie_embedding(dict(seed), config.vocab_size))
    evaluate(model.cuda(), args.out / "dev_window_losses_seed.json", "seed")
    for name, source in sources.items():
        for rank in args.reconstruction_ranks:
            expert = factors(seed, source, rank, config.n_layer, "cuda")
            path = args.out / f"dev_window_losses_{name}_r{rank}.json"
            evaluate(reconstruction(config, seed, expert).cuda(), path, f"{name} rank {rank}")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    previous = previous_outputs(args.out)
    if previous and not args.overwrite:
        raise SystemExit(f"{args.out} holds an earlier run's outputs: use a new --out, or --overwrite to delete them")
    torch.manual_seed(args.seed)

    config = gpt.config_from_header(gpt.read_header(checkpoints.path("seed")))
    check_ranks(args, config)
    names = [f"expert_{domain}" for domain in checkpoints.DOMAINS] + ["generalist"] * args.generalist_expert
    seed = checkpoints.load("seed")[1]
    sources = {name: checkpoints.load(name)[1] for name in names}
    if args.reconstruction_ranks:
        start_outputs(args.out, previous)
        logger.info("settings: %s", vars(args))
        reconstruct(args, config, seed, sources)
        return

    # Build and check the model before touching --out, so a run that cannot start leaves earlier outputs intact.
    experts = [factors(seed, sources.pop(name), args.rank, config.n_layer, "cuda") for name in names]
    model = build(config, seed, experts, args.top_k).cuda()
    del seed, experts  # host memory, no longer needed
    pools: list[np.ndarray] = [data.read_tokens(str(ROOT / "pool" / f"{d}.bin")) for d in checkpoints.DOMAINS]
    active = active_parameters(model, torch.from_numpy(pools[0][: config.block_size].astype(np.int64)).cuda())
    total = create_submission.count_parameters(model)
    violations = limit_violations(total, active)
    if violations and not args.over_limit:
        raise SystemExit(f"over the course limits: {', '.join(violations)} (--over-limit to allow)")

    start_outputs(args.out, previous)
    logger.info("settings: %s", vars(args))
    logger.info("experts: %s", names)
    logger.info("model: %s parameters, %.1fM active, MoE %s", f"{total:,}", active / 1e6, model.moe_settings)
    seconds = 0.0
    for e, name in enumerate(names):
        own = pools if name == "generalist" else [pools[e]]  # names follow checkpoints.DOMAINS, as pools do
        get_batch = training.sampler(own, seq_len=config.block_size, seed=args.seed + e, device="cuda")
        logger.info("gate %d/%d: %s", e + 1, len(names), name)
        start = time.perf_counter()
        train_gate(model, e, get_batch, args)
        seconds += time.perf_counter() - start  # train_gate ends with a CUDA synchronize (training.train)
    logger.info("gate training: %.0fs in all", seconds)
    save(model, args.out)  # before the evaluation, so a failed evaluation loses no training
    # The saved model's losses under the name scripts/run.sh reuses instead of scoring the model again.
    evaluate(model, args.out / "dev_window_losses.json", "final")


if __name__ == "__main__":
    main()
