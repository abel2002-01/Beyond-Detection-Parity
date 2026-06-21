"""
Unit tests for bdp.utils.iou_utils.

Tests are grouped by function. Each test covers one invariant so failures
point to exactly one thing. No external files needed.
"""

import numpy as np
import pytest

from bdp.utils.iou_utils import (
    assign_scale_bins,
    box_area,
    box_height,
    compute_iou,
    compute_iou_matrix,
    match_detections,
    scale_bin,
)

SCALE_BINS = {"small": [0, 32], "medium": [32, 96], "large": [96, 99999]}


# ---------------------------------------------------------------------------
# box_area
# ---------------------------------------------------------------------------

class TestBoxArea:
    def test_unit_square(self):
        assert box_area(np.array([[0, 0, 1, 1]], dtype=float))[0] == 1.0

    def test_degenerate_zero(self):
        assert box_area(np.array([[5, 5, 5, 5]], dtype=float))[0] == 0.0

    def test_inverted_box_is_zero(self):
        # x2 < x1 — should not give negative area
        assert box_area(np.array([[10, 10, 5, 5]], dtype=float))[0] == 0.0

    def test_batch(self):
        boxes = np.array([[0, 0, 2, 3], [1, 1, 4, 5]], dtype=float)
        np.testing.assert_array_equal(box_area(boxes), [6.0, 12.0])


# ---------------------------------------------------------------------------
# compute_iou_matrix
# ---------------------------------------------------------------------------

class TestIoUMatrix:
    def test_identical_boxes_iou_one(self):
        box = np.array([[10, 20, 50, 80]], dtype=float)
        iou = compute_iou_matrix(box, box)
        assert iou.shape == (1, 1)
        np.testing.assert_allclose(iou[0, 0], 1.0)

    def test_no_overlap_iou_zero(self):
        a = np.array([[0, 0, 1, 1]], dtype=float)
        b = np.array([[2, 2, 3, 3]], dtype=float)
        assert compute_iou_matrix(a, b)[0, 0] == 0.0

    def test_half_overlap(self):
        # A = [0,0,2,2] area=4; B = [1,0,3,2] area=4; inter=1×2=2; union=6
        a = np.array([[0, 0, 2, 2]], dtype=float)
        b = np.array([[1, 0, 3, 2]], dtype=float)
        np.testing.assert_allclose(compute_iou_matrix(a, b)[0, 0], 2 / 6, rtol=1e-6)

    def test_shape(self):
        a = np.random.rand(5, 4)
        b = np.random.rand(7, 4)
        assert compute_iou_matrix(a, b).shape == (5, 7)

    def test_empty_a(self):
        assert compute_iou_matrix(np.zeros((0, 4)), np.zeros((4, 4))).shape == (0, 4)

    def test_empty_b(self):
        assert compute_iou_matrix(np.zeros((3, 4)), np.zeros((0, 4))).shape == (3, 0)

    def test_diagonal_is_one_for_same_boxes(self):
        boxes = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=float)
        iou = compute_iou_matrix(boxes, boxes)
        np.testing.assert_allclose(np.diag(iou), [1.0, 1.0])


# ---------------------------------------------------------------------------
# compute_iou (single-pair wrapper)
# ---------------------------------------------------------------------------

class TestComputeIoU:
    def test_identical(self):
        b = np.array([0, 0, 10, 10], dtype=float)
        assert compute_iou(b, b) == pytest.approx(1.0)

    def test_disjoint(self):
        assert compute_iou(
            np.array([0, 0, 1, 1], dtype=float),
            np.array([2, 2, 3, 3], dtype=float),
        ) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# match_detections
# ---------------------------------------------------------------------------

class TestMatchDetections:
    def test_perfect_match(self):
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        dt = np.array([[0, 0, 10, 10]], dtype=float)
        gt_m, dt_m, ious = match_detections(gt, dt, np.array([0.9]))
        assert gt_m[0] == 0
        assert dt_m[0] == 0
        np.testing.assert_allclose(ious[0], 1.0)

    def test_below_threshold_no_match(self):
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        dt = np.array([[20, 20, 30, 30]], dtype=float)
        gt_m, dt_m, ious = match_detections(gt, dt, np.array([0.9]), iou_thresh=0.5)
        assert gt_m[0] == -1
        assert dt_m[0] == -1
        assert len(ious) == 0

    def test_empty_gt(self):
        gt_m, dt_m, ious = match_detections(
            np.zeros((0, 4)), np.ones((3, 4)), np.ones(3)
        )
        assert len(gt_m) == 0
        assert np.all(dt_m == -1)

    def test_empty_dt(self):
        gt_m, dt_m, ious = match_detections(
            np.ones((2, 4)), np.zeros((0, 4)), np.zeros(0)
        )
        assert np.all(gt_m == -1)

    def test_higher_confidence_wins_contested_gt(self):
        # Two detections overlap the same GT; only the higher-confidence one matches
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        dt = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
        scores = np.array([0.6, 0.9])
        gt_m, dt_m, _ = match_detections(gt, dt, scores, iou_thresh=0.5)
        assert gt_m[0] == 1        # matched to higher-confidence detection (index 1)
        assert dt_m[1] == 0        # detection 1 → GT 0
        assert dt_m[0] == -1       # detection 0 loses the contest

    def test_one_to_one_constraint(self):
        # Each GT matched at most once even when multiple detections overlap it
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        dt = np.array([[0, 0, 10, 10]] * 5, dtype=float)
        scores = np.ones(5)
        gt_m, dt_m, ious = match_detections(gt, dt, scores)
        assert sum(gt_m != -1) == 1
        assert sum(dt_m != -1) == 1


# ---------------------------------------------------------------------------
# scale_bin / assign_scale_bins
# ---------------------------------------------------------------------------

class TestScaleBin:
    def test_small(self):
        assert scale_bin(20.0, SCALE_BINS) == "small"

    def test_boundary_medium(self):
        assert scale_bin(32.0, SCALE_BINS) == "medium"

    def test_large(self):
        assert scale_bin(200.0, SCALE_BINS) == "large"

    def test_batch(self):
        boxes = np.array([[0, 0, 10, 20], [0, 0, 10, 50], [0, 0, 10, 200]], dtype=float)
        bins = assign_scale_bins(boxes, SCALE_BINS)
        assert list(bins) == ["small", "medium", "large"]
