# 10-605 Model Averaging Submission

Nathan Yao and Justin Fung

https://github.com/nathanyao13/model_averaging

## Reproduce the submitted model

The submitted recipe is **BTX-1200**. Its code was run at commit `eab6148a340587a8ee7a176ecfd12d93e8963434`, which is the source snapshot in `code.zip`.

Use one NVIDIA A10G (`g5.xlarge`) with CUDA-enabled PyTorch **2.10.0**. Unpack `code.zip` into the project root so that `code/` and `solutions/` sit alongside the course-provided `models/`, `pool/`, and `dev/` directories. With those inputs and the Python environment in place, the recipe does not need network access or a prior run's checkpoint.

From the project root, with a fresh output directory:

```bash
python3 solutions/btx.py --steps 1200 --warmup 20 --eval-every 300 --out runs/btx_1200
python3 code/create_submission.py runs/btx_1200
```

The recipe builds and trains the model from the supplied checkpoints and training pools. It writes `model.pt`, `model_def.py`, and `train.log` under `runs/btx_1200/`. The official scorer writes `submission.log` in the same directory.

Our run scored **3.052481** mean dev cross-entropy with **219,694,080 total parameters** and **147,144,192 active parameters per token**, and passed the causality check. It took **44m 14s** of training and **49m 40s** for the recipe plus official scoring on one A10G.

## Run experiments from a Git checkout

For a clean Git checkout with the same inputs, `scripts/run.sh` is an alternative to the two commands above. It builds the model, invokes the official scorer, and copies logs, run metadata, and per-window dev losses to `results/<run-name>/`. Use a new run name for each command.

```bash
bash scripts/run.sh btx_1200 solutions/btx.py --steps 1200 --warmup 20 --eval-every 300
bash scripts/run.sh ta_015 solutions/task_arithmetic.py --scale 0.15
bash scripts/run.sh ties_d60_s025 solutions/ties_merging.py --density 0.60 --scale 0.25
bash scripts/run.sh average_report solutions/average_experts.py
```

Use the direct reproduction commands when working from the unpacked submission ZIP, which has no Git metadata.
