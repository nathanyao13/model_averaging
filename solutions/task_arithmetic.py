"""Add a scaled sum of the four expert task vectors to the seed, without training."""

import argparse
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import checkpoints  # noqa: E402
import gpt  # noqa: E402
import merging  # noqa: E402


def merge(seed: checkpoints.StateDict, experts: Iterable[checkpoints.StateDict], scale: float) -> checkpoints.StateDict:
    vectors = [checkpoints.task_vector(expert, seed) for expert in experts]
    mean_delta = merging.average(vectors)
    return checkpoints.add(seed, mean_delta, scale=scale * len(vectors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument(
        "--scale", type=float, default=0.25, help="multiplier on the sum of task vectors (default: 0.25)"
    )
    args = parser.parse_args()

    header, seed = checkpoints.load("seed")
    experts = (checkpoints.load(f"expert_{domain}")[1] for domain in checkpoints.DOMAINS)
    merged = merge(seed, experts, args.scale)

    args.out.mkdir(parents=True, exist_ok=True)
    gpt.write_checkpoint(args.out / "model.bin", header, merged)
    shutil.copyfile(ROOT / "solutions" / "gpt_model_def.py", args.out / "model_def.py")
    summary = (
        f"method: task arithmetic\n"
        f"domains: {', '.join(checkpoints.DOMAINS)}\n"
        f"scale on sum: {args.scale}\n"
        "training steps: 0\n"
    )
    (args.out / "train.log").write_text(summary, encoding="utf-8")
    print(f"saved {args.out / 'model.bin'} and model_def.py")


if __name__ == "__main__":
    main()
