"""
Bounding-box IoU computation and box-matching utilities.

All boxes use [x_min, y_min, x_max, y_max] absolute pixel coordinates.
All functions are pure NumPy — no GPU required, so Phase 1 runs without torch.

Matching protocol follows PASCAL VOC: greedy, highest-confidence-first,
each GT can be matched at most once.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Area helpers
# ---------------------------------------------------------------------------

def box_area(boxes: np.ndarray) -> np.ndarray:
    """
    Compute area for a batch of boxes.

    Args:
        boxes: (N, 4) array [x1, y1, x2, y2]

    Returns:
        (N,) area array — zero for degenerate boxes
    """
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return w * h


def box_height(boxes: np.ndarray) -> np.ndarray:
    """Return heights for a batch of boxes. boxes: (N, 4)"""
    return np.maximum(0.0, boxes[:, 3] - boxes[:, 1])


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------

def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Compute the full N×M pairwise IoU matrix between two sets of boxes.

    Args:
        boxes_a: (N, 4) [x1, y1, x2, y2]
        boxes_b: (M, 4) [x1, y1, x2, y2]

    Returns:
        (N, M) float64 IoU matrix in [0, 1]
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    # Broadcast: (N,1,4) vs (1,M,4)
    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = box_area(boxes_a)  # (N,)
    area_b = box_area(boxes_b)  # (M,)

    union = area_a[:, None] + area_b[None, :] - inter_area
    # Safe division: avoid 0/0 warning from np.where's eager evaluation
    safe_union = np.where(union > 0, union, 1.0)
    return np.where(union > 0, inter_area / safe_union, 0.0)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two single boxes (1D arrays of length 4)."""
    return float(compute_iou_matrix(box_a[None], box_b[None])[0, 0])


# ---------------------------------------------------------------------------
# Box matching
# ---------------------------------------------------------------------------

def match_detections(
    gt_boxes: np.ndarray,
    dt_boxes: np.ndarray,
    dt_scores: np.ndarray,
    iou_thresh: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Match detections to ground-truth boxes (PASCAL VOC greedy protocol).

    Detections are processed in descending confidence order.
    Each GT can be matched at most once; each detection matches at most one GT.

    Args:
        gt_boxes:   (N, 4) ground-truth boxes
        dt_boxes:   (M, 4) predicted boxes
        dt_scores:  (M,)   confidence scores
        iou_thresh: minimum IoU to count as a valid match

    Returns:
        gt_matched_dt: (N,) index of the detection matched to each GT, -1 if none
        dt_matched_gt: (M,) index of the GT matched to each detection, -1 if none
        matched_ious:  (K,) IoU values for all K matched pairs (K ≤ min(N, M))
    """
    n_gt = len(gt_boxes)
    n_dt = len(dt_boxes)

    gt_matched_dt = np.full(n_gt, -1, dtype=np.int32)
    dt_matched_gt = np.full(n_dt, -1, dtype=np.int32)

    if n_gt == 0 or n_dt == 0:
        return gt_matched_dt, dt_matched_gt, np.array([], dtype=np.float64)

    iou_matrix = compute_iou_matrix(gt_boxes, dt_boxes)  # (N, M)
    matched_ious = []

    for dt_idx in np.argsort(-dt_scores):
        col = iou_matrix[:, dt_idx].copy()
        col[gt_matched_dt != -1] = -1.0  # mask already-matched GTs

        best_gt = int(np.argmax(col))
        best_iou = col[best_gt]

        if best_iou >= iou_thresh:
            gt_matched_dt[best_gt] = dt_idx
            dt_matched_gt[dt_idx] = best_gt
            matched_ious.append(best_iou)

    return gt_matched_dt, dt_matched_gt, np.array(matched_ious, dtype=np.float64)


# ---------------------------------------------------------------------------
# Scale / confounder binning
# ---------------------------------------------------------------------------

def scale_bin(height: float, bins: Dict[str, list]) -> str:
    """
    Assign a scalar height to a named scale bin.

    Args:
        height: box height in pixels
        bins:   dict mapping bin name -> [lo, hi) boundaries
                e.g. {"small": [0, 32], "medium": [32, 96], "large": [96, 99999]}

    Returns:
        bin name — last bin acts as catch-all for out-of-range values
    """
    for name, (lo, hi) in bins.items():
        if lo <= height < hi:
            return name
    return list(bins.keys())[-1]


def assign_scale_bins(boxes: np.ndarray, bins: Dict[str, list]) -> np.ndarray:
    """
    Vectorized scale-bin assignment for a batch of boxes.

    Returns:
        (N,) array of bin-name strings
    """
    heights = box_height(boxes)
    return np.array([scale_bin(float(h), bins) for h in heights])
