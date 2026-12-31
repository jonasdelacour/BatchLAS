# SPDX-License-Identifier: MIT
"""Hides AdaptiveCpp's start-up warnings on a computer without an NVIDIA card.

AdaptiveCpp warns there that the CUDA driver is missing, which looks like a broken install. With a
card in the computer the same message is a real problem, so it stays.
"""
import os
import sys
from contextlib import contextmanager
from pathlib import Path

_LEVELS = ("ACPP_DEBUG_LEVEL", "HIPSYCL_DEBUG_LEVEL")


def nvidia_card_absent(root: str = "/") -> bool:
    """True only when Linux lists its PCI devices and none is NVIDIA's; in doubt False."""
    base = Path(root)
    # A driver without a PCI device: a container, Jetson (nvmap) and WSL (dxg).
    if any((base / "dev" / name).exists() for name in ("nvidiactl", "nvmap", "dxg")):
        return False
    try:
        vendors = [path.read_text().strip() for path in (base / "sys/bus/pci/devices").glob("*/vendor")]
    except OSError:
        return False
    return bool(vendors) and "0x10de" not in vendors


@contextmanager
def quiet_without_nvidia():
    """While the library loads, ask AdaptiveCpp for errors only, unless a level is set already.

    It reads the variable once, so its warnings stay off in this process. Other processes don't see it.
    """
    if not sys.platform.startswith("linux") or any(name in os.environ for name in _LEVELS) or not nvidia_card_absent():
        yield
        return
    os.environ[_LEVELS[0]] = "1"
    try:
        yield
    finally:
        os.environ.pop(_LEVELS[0], None)
