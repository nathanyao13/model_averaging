"""Exercise the TIES CLI and model loader with synthetic release-format checkpoints."""

import runpy
import sys

import numpy as np
import pytest
import torch

import checkpoints
import gpt
import ties_merging


def test_ties_cli_checkpoint_round_trip(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    header = np.zeros(256, dtype=np.int32)
    header[:9] = [gpt.MODEL_MAGIC, 5, 16, 64, 2, 2, 8, 72, gpt.MUP_MAGIC]
    header[10] = 1
    header[11:13] = np.array([2.0, 0.5], dtype=np.float32).view(np.int32)
    seed = {name: torch.zeros(shape) for name, shape in gpt.tensor_shapes(header)}
    embedding = "transformer.wte.weight"
    gpt.write_checkpoint(models / "seed.bin", header, seed)
    for domain, update in zip(checkpoints.DOMAINS, [8.0, 4.0, -3.0, 0.0], strict=True):
        expert = {**seed, embedding: seed[embedding].clone()}
        expert[embedding][0, 0] = update
        gpt.write_checkpoint(models / f"expert_{domain}.bin", header, expert)

    out = tmp_path / "output"
    monkeypatch.setattr(checkpoints, "ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ties_merging.py", "--out", str(out), "--scale", "0.5"])
    ties_merging.main()

    actual_header, weights = gpt.read_checkpoint(out / "model.bin")
    np.testing.assert_array_equal(actual_header, header)
    expected = seed[embedding].clone()
    expected[0, 0] = 3.0  # 0.5 times the mean of +8 and +4
    torch.testing.assert_close(weights[embedding], expected)
    log = (out / "train.log").read_text(encoding="utf-8")
    assert all(line in log for line in ("density: 0.2", "scale on merged update: 0.5", "training steps: 0"))
    load_model = runpy.run_path(str(out / "model_def.py"))["load_model"]
    model = load_model(out, "cpu")
    assert model(torch.zeros((1, 8), dtype=torch.long)).shape == (1, 8, 64)


def test_ties_cli_rejects_nonfinite_scale_before_loading(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ties_merging.py", "--out", "unused", "--scale", "nan"])

    with pytest.raises(SystemExit) as exc:
        ties_merging.main()

    assert exc.value.code == 2
    assert "--scale must be finite" in capsys.readouterr().err
