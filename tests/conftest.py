"""
Shared pytest fixtures.

Provides minimal synthetic label files so unit tests never touch the real
dataset — tests run fast and offline.
"""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tiny_gt_file(tmp_path: Path) -> Path:
    """A two-instance GT file: one male adult, one female adult."""
    content = (
        "0 10.0 20.0 50.0 80.0\n"   # demographic=0, box 40×60
        "1 100.0 150.0 200.0 300.0\n"  # demographic=1, box 100×150
    )
    f = tmp_path / "img_001.txt"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def tiny_dt_file(tmp_path: Path) -> Path:
    """Two detections closely matching the GT boxes above."""
    content = (
        "0.95 10.5 19.5 50.5 80.5\n"
        "0.80 98.0 148.0 201.0 302.0\n"
    )
    f = tmp_path / "img_001.txt"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def no_overlap_dt_file(tmp_path: Path) -> Path:
    """Detection far from every GT — produces zero matches."""
    content = "0.90 500.0 500.0 600.0 600.0\n"
    f = tmp_path / "img_001.txt"
    f.write_text(content, encoding="utf-8")
    return f
