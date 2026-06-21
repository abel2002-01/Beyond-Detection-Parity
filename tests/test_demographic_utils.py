"""
Unit tests for bdp.utils.demographic_utils.

Uses synthetic label files from conftest.py — never touches the real dataset.
"""

import numpy as np
import pandas as pd
import pytest

from bdp.utils.demographic_utils import (
    DEMOGRAPHIC_AXES,
    load_dt_file,
    load_gt_file,
)


class TestLoadGtFile:
    def test_loads_two_instances(self, tiny_gt_file):
        df = load_gt_file(tiny_gt_file)
        assert len(df) == 2
        assert list(df.columns) == ["demographic", "x1", "y1", "x2", "y2"]

    def test_demographic_dtype_is_int(self, tiny_gt_file):
        df = load_gt_file(tiny_gt_file)
        assert df["demographic"].dtype == int

    def test_coordinates_are_float(self, tiny_gt_file):
        df = load_gt_file(tiny_gt_file)
        for col in ["x1", "y1", "x2", "y2"]:
            assert df[col].dtype == float

    def test_correct_values(self, tiny_gt_file):
        df = load_gt_file(tiny_gt_file)
        assert df.iloc[0]["demographic"] == 0
        assert df.iloc[0]["x1"] == pytest.approx(10.0)
        assert df.iloc[1]["demographic"] == 1
        assert df.iloc[1]["y2"] == pytest.approx(300.0)

    def test_missing_file_returns_empty(self, tmp_path):
        df = load_gt_file(tmp_path / "nonexistent.txt")
        assert df.empty
        assert list(df.columns) == ["demographic", "x1", "y1", "x2", "y2"]

    def test_empty_file_returns_empty(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        df = load_gt_file(f)
        assert df.empty


class TestLoadDtFile:
    def test_loads_two_detections(self, tiny_dt_file):
        df = load_dt_file(tiny_dt_file)
        assert len(df) == 2
        assert list(df.columns) == ["confidence", "x1", "y1", "x2", "y2"]

    def test_confidence_values(self, tiny_dt_file):
        df = load_dt_file(tiny_dt_file)
        assert df.iloc[0]["confidence"] == pytest.approx(0.95)
        assert df.iloc[1]["confidence"] == pytest.approx(0.80)

    def test_missing_file_returns_empty(self, tmp_path):
        df = load_dt_file(tmp_path / "ghost.txt")
        assert df.empty


class TestDemographicAxes:
    def test_all_axes_present(self):
        for axis in ["gender", "age", "skin"]:
            assert axis in DEMOGRAPHIC_AXES

    def test_binary_labels(self):
        for axis, mapping in DEMOGRAPHIC_AXES.items():
            assert set(mapping.keys()) == {0, 1}, f"{axis} should be binary"
