# SPDX-License-Identifier: MIT
"""AdaptiveCpp's start-up warnings are hidden only where there is no NVIDIA card."""
import os
import subprocess
import sys

import pytest

from batchlas import _quiet


def _computer(root, vendors, device=None):
    for index, vendor in enumerate(vendors):
        slot = root / "sys/bus/pci/devices" / f"0000:0{index}:00.0"
        slot.mkdir(parents=True)
        (slot / "vendor").write_text(vendor + "\n")
    (root / "dev").mkdir()
    if device:
        (root / "dev" / device).touch()
    return str(root)


@pytest.mark.parametrize(
    "vendors, device, absent",
    [
        (["0x8086", "0x1002"], None, True),
        (["0x8086", "0x10de"], None, False),  # a card whose driver is missing: the warning is wanted
        (["0x8086"], "nvidiactl", False),
        (["0x8086"], "nvmap", False),
        (["0x8086"], "dxg", False),
        ([], None, False),  # nothing listed: unknown
    ],
)
def test_nvidia_card_absent(tmp_path, vendors, device, absent):
    assert _quiet.nvidia_card_absent(_computer(tmp_path, vendors, device)) is absent


@pytest.fixture
def no_level(monkeypatch):
    monkeypatch.setattr(_quiet.sys, "platform", "linux")
    for name in _quiet._LEVELS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("absent, level", [(True, "1"), (False, None)])
def test_level_only_while_loading(monkeypatch, no_level, absent, level):
    monkeypatch.setattr(_quiet, "nvidia_card_absent", lambda: absent)
    with pytest.raises(ImportError), _quiet.quiet_without_nvidia():
        assert os.environ.get("ACPP_DEBUG_LEVEL") == level
        raise ImportError
    assert "ACPP_DEBUG_LEVEL" not in os.environ


@pytest.mark.parametrize("name", _quiet._LEVELS)
def test_a_level_that_is_set_stays(monkeypatch, no_level, name):
    monkeypatch.setattr(_quiet, "nvidia_card_absent", lambda: True)
    monkeypatch.setenv(name, "3")
    with _quiet.quiet_without_nvidia():
        assert [os.environ.get(n) for n in _quiet._LEVELS if n in os.environ] == ["3"]
    assert os.environ[name] == "3"


@pytest.mark.skipif(not sys.platform.startswith("linux") or not _quiet.nvidia_card_absent(), reason="may have an NVIDIA card")
def test_import_prints_nothing():
    env = {k: v for k, v in os.environ.items() if k not in _quiet._LEVELS}
    run = subprocess.run([sys.executable, "-c", "import batchlas"], env=env, capture_output=True, text=True, check=True)
    assert "AdaptiveCpp Warning" not in run.stderr
