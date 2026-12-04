#!/usr/bin/env bash
# Run one experiment, score it, and keep its small outputs in results/NAME/ for the report. Weights stay in
# runs/NAME/, which git ignores.
#
#   bash scripts/run.sh NAME SCRIPT [ARGS...]
#   bash scripts/run.sh btx_smoke solutions/btx.py --steps 5 --warmup 2
#
# Runs `python3 SCRIPT ARGS... --out runs/NAME`, then create_submission.py on runs/NAME, and evaluation.py
# unless SCRIPT already wrote the final model's per-window losses to runs/NAME/dev_window_losses.json.
# results/NAME/ gets stdout.log, train.log, submission.log, dev_window_losses*.json and meta.json (command,
# git commit, GPU, torch version, wall-clock seconds of SCRIPT and of scoring). Training time, which excludes
# setup, saving and dev evaluation, is in train.log; recipes that do not train have none.
#
# Everything in code/, solutions/ and scripts/ must be committed first, so the recorded commit reproduces
# the run. NAME must be new: a failed run keeps its stdout.log; deleting runs/NAME/ and results/NAME/ frees it.
# Queue runs by listing run.sh lines in a file and running it with bash inside tmux.
set -euo pipefail
cd "$(dirname "$0")/.."

if (($# < 2)); then
  echo "usage: bash scripts/run.sh NAME SCRIPT [ARGS...]" >&2
  exit 2
fi
name=$1
shift
if [[ "${name}" == */* || "${name}" == .* ]]; then
  echo "NAME must be a plain directory name" >&2
  exit 2
fi
out="runs/${name}"
results="results/${name}"
if [[ -e "${out}" || -e "${results}" ]]; then
  echo "${out} or ${results} already exists: pick a new NAME" >&2
  exit 1
fi
if [[ -n "$(git status --porcelain -- code solutions scripts)" ]]; then
  echo "uncommitted or untracked code: commit it so meta.json's commit reproduces this run" >&2
  exit 1
fi
commit=$(git rev-parse HEAD)  # now, before a commit or pull during the run can change it

mkdir -p "${results}"
command=(python3 "$@" --out "${out}")
started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start=$(date +%s)
"${command[@]}" 2>&1 | tee "${results}/stdout.log"
seconds=$(($(date +%s) - start))

start=$(date +%s)
python3 code/create_submission.py "${out}"
score_seconds=$(($(date +%s) - start))
if [[ ! -e "${out}/dev_window_losses.json" ]]; then
  python3 solutions/evaluation.py "${out}" "${out}/dev_window_losses.json"
fi
cp "${out}/train.log" "${out}/submission.log" "${out}"/dev_window_losses*.json "${results}/"

python3 - "${results}" "${name}" "$(printf '%q ' "${command[@]}")" "${commit}" "${started}" "${seconds}" \
  "${score_seconds}" <<'EOF'
import json, sys, torch

results, name, command, commit, started, seconds, score_seconds = sys.argv[1:]
# The per-window losses may come from the recipe's in-memory model: check them against the scorer's
# submission.log, which loads the saved model, so the report's intervals describe the submitted model.
with open(f"{results}/dev_window_losses.json") as f:
    windows = json.load(f)
mean = sum(sum(w) / len(w) for w in windows.values()) / len(windows)
with open(f"{results}/submission.log") as f:
    scored = json.loads(f.read().splitlines()[-1].removeprefix("RESULT "))["mean"]
if abs(mean - scored) > 1e-3:
    sys.exit(f"dev_window_losses.json mean {mean:.4f} != submission.log mean {scored:.4f}")
meta = {
    "name": name,
    "command": command.strip(),
    "commit": commit,
    "started": started,
    # The 2-hour budget covers training and evaluation: check script_seconds + score_seconds against it.
    "script_seconds": int(seconds),  # SCRIPT end to end
    "score_seconds": int(score_seconds),  # create_submission.py, the official dev scoring
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
}
with open(f"{results}/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
EOF
echo "wrote ${results}/"
