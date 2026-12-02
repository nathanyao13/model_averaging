#!/usr/bin/env bash
# Run one experiment, score it, and keep its small outputs in results/NAME/ for the report. Weights stay in
# runs/NAME/, which git ignores.
#
#   bash scripts/run.sh NAME SCRIPT [ARGS...]
#   bash scripts/run.sh btx_smoke solutions/btx.py --steps 5 --warmup 2
#
# Runs `python3 SCRIPT ARGS... --out runs/NAME`, then create_submission.py and evaluation.py on runs/NAME.
# results/NAME/ gets stdout.log, train.log, submission.log, dev_window_losses*.json and meta.json (command,
# git commit, GPU, torch version, the script's wall-clock seconds). Everything in code/, solutions/ and scripts/ must be committed
# first, so the recorded commit reproduces the run. NAME must be new: a failed run keeps its stdout.log, and
# deleting runs/NAME/ and results/NAME/ frees the name.
# Queue runs by listing run.sh lines in a file and running it with bash inside tmux.
set -euo pipefail
cd "$(dirname "$0")/.."

if (($# < 2)); then
  echo "usage: bash scripts/run.sh NAME SCRIPT [ARGS...]" >&2
  exit 2
fi
name=$1
shift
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

python3 code/create_submission.py "${out}"
python3 solutions/evaluation.py "${out}" "${results}/dev_window_losses.json"
cp "${out}/train.log" "${out}/submission.log" "${results}/"
shopt -s nullglob
curve=("${out}"/dev_window_losses_*.json)  # intermediate evaluations, if the script wrote any
if ((${#curve[@]})); then
  cp "${curve[@]}" "${results}/"
fi

python3 - "${results}/meta.json" "${name}" "$(printf '%q ' "${command[@]}")" "${commit}" \
  "${started}" "${seconds}" <<'EOF'
import json, sys, torch

path, name, command, commit, started, seconds = sys.argv[1:]
meta = {
    "name": name,
    "command": command.strip(),
    "commit": commit,
    "started": started,
    "script_seconds": int(seconds),  # SCRIPT alone, scoring excluded: the report's A10G-hours
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
}
with open(path, "w") as f:
    json.dump(meta, f, indent=2)
EOF
echo "wrote ${results}/"
