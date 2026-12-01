"""Trim, elect, and merge expert task vectors into one checkpoint without training."""

import argparse
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import checkpoints  # noqa: E402
import gpt  # noqa: E402
import merging  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument("--density", type=float, default=0.20, help="fraction of updates to keep per expert")
    parser.add_argument("--scale", type=float, default=1.0, help="multiplier on the merged update (default: 1.0)")
    args = parser.parse_args()
    if not 0 <= args.density <= 1:
        parser.error("--density must be in [0, 1]")
    if not math.isfinite(args.scale):
        parser.error("--scale must be finite")

    header, seed = checkpoints.load("seed")
    vectors = [checkpoints.task_vector(checkpoints.load(f"expert_{domain}")[1], seed) for domain in checkpoints.DOMAINS]
    merged = checkpoints.add(seed, merging.ties(vectors, args.density), scale=args.scale)
    args.out.mkdir(parents=True, exist_ok=True)
    gpt.write_checkpoint(args.out / "model.bin", header, merged)
    shutil.copyfile(ROOT / "solutions" / "gpt_model_def.py", args.out / "model_def.py")
    (args.out / "train.log").write_text(
        f"method: TIES-Merging\n"
        f"domains: {', '.join(checkpoints.DOMAINS)}\n"
        f"density: {args.density}\n"
        f"scale on merged update: {args.scale}\n"
        "training steps: 0\n",
        encoding="utf-8",
    )
    print(f"saved {args.out / 'model.bin'} and model_def.py")


if __name__ == "__main__":
    main()
