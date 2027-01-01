# SPDX-License-Identifier: MIT
"""``python -m batchlas`` tests every device and names the reason when no GPU is used."""
import subprocess
import sys

import pytest

import batchlas
from batchlas import __main__ as check

CPU = {"name": "a CPU", "type": "cpu"}
GPU = {"name": "a GPU", "type": "gpu"}


def test_runs_as_a_command():
    run = subprocess.run([sys.executable, "-m", "batchlas"], capture_output=True, text=True)
    assert run.stdout.startswith(f"BatchLAS {batchlas.__version__} ("), run.stderr
    assert "works" in run.stdout


@pytest.fixture
def computer(monkeypatch):
    """No GPU listed, though the build supports one and there is a card; each test changes one thing."""
    for name in check._FILTERS:
        monkeypatch.delenv(name, raising=False)
    features = dict(batchlas.compiled_features(), has_gpu_backend=True)
    monkeypatch.setattr(batchlas, "compiled_features", lambda: features)
    monkeypatch.setattr(batchlas, "available_devices", lambda: [CPU])
    monkeypatch.setattr(check, "solve_on", lambda device: None)
    monkeypatch.setattr(check, "nvidia_card_absent", lambda: False)
    monkeypatch.setattr(check, "cuda_driver", lambda: None)
    return monkeypatch


def test_card_without_a_driver(computer, capsys):
    assert check.main() == 1
    assert "no NVIDIA driver" in capsys.readouterr().out


def test_old_driver(computer, capsys):
    computer.setattr(check, "cuda_driver", lambda: 12040)
    assert check.main() == 1
    assert "CUDA 12.4" in capsys.readouterr().out


def test_hidden_gpu(computer, capsys):
    computer.setenv("CUDA_VISIBLE_DEVICES", "")
    assert check.main() == 1
    assert "CUDA_VISIBLE_DEVICES=" in capsys.readouterr().out


def test_no_card_is_fine(computer, capsys):
    computer.setattr(check, "nvidia_card_absent", lambda: True)
    assert check.main() == 0
    assert "no NVIDIA card" in capsys.readouterr().out


def test_every_gpu_is_tried_and_a_failure_shows(computer, capsys):
    computer.setattr(batchlas, "available_devices", lambda: [GPU, CPU, GPU])
    computer.setattr(check, "solve_on", lambda device: "wrong results" if device == "gpu:1" else None)
    assert check.main() == 1
    lines = capsys.readouterr().out.splitlines()[1:]
    assert lines == ["  gpu:0: a GPU: works", "  gpu:1: a GPU: wrong results", "  cpu: a CPU: works"]


def test_an_error_is_reported_not_raised():
    assert check.solve_on("no such device").startswith("ValueError")
