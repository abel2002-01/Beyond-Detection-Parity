"""
DWBBR loss: BboxLoss and v8DetectionLoss extended for demographic weighting.

Design:
  DWBBRBboxLoss   — identical to BboxLoss except both (1-IoU) and DFL are
                    multiplied by per-anchor demog_weights before summing.
                    demog_weights is already normalised to mean=1 per batch
                    by the trainer, so total loss magnitude is preserved in
                    expectation and the existing LR schedule is valid.

  DWBBRDetectionLoss — identical to v8DetectionLoss except it:
                    (a) uses DWBBRBboxLoss instead of BboxLoss,
                    (b) reads batch["demog_weights"] and batch["demographics"],
                    (c) maps flat per-GT weights → per-anchor weights via
                        target_gt_idx after the task-aligned assigner runs.

Nothing else in ultralytics is modified.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import dist2bbox, make_anchors
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import bbox2dist


# ---------------------------------------------------------------------------
# DWBBRBboxLoss — the only change to ultralytics core logic
# ---------------------------------------------------------------------------

class DWBBRBboxLoss(BboxLoss):
    """
    BboxLoss with per-instance demographic weighting.

    Changes vs. BboxLoss (ultralytics 8.4.51, loss.py lines 109-153):

      __init__: adds `iou_recorder` parameter.

      forward:  adds `demog_weights`, `gender_codes`, `age_codes` parameters.
                Three lines changed in the loss computation:

                  ORIGINAL:  loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
                  MODIFIED:  loss_iou = ((1.0 - iou) * weight * dw).sum() / target_scores_sum

                  ORIGINAL:  loss_dfl = dfl_loss(...) * weight
                  MODIFIED:  loss_dfl = dfl_loss(...) * weight * dw

                where dw = demog_weights.unsqueeze(-1), shape (num_fg, 1).
                dw defaults to 1.0 when demog_weights is None (baseline mode).

                iou_recorder is called after IoU computation to accumulate
                per-group IoUs for the epoch-end weight update.
    """

    def __init__(self, reg_max: int = 16, iou_recorder: Optional[Callable] = None):
        super().__init__(reg_max)
        self.iou_recorder = iou_recorder

    def forward(
        self,
        pred_dist:          torch.Tensor,
        pred_bboxes:        torch.Tensor,
        anchor_points:      torch.Tensor,
        target_bboxes:      torch.Tensor,
        target_scores:      torch.Tensor,
        target_scores_sum:  torch.Tensor,
        fg_mask:            torch.Tensor,
        imgsz:              torch.Tensor,
        stride:             torch.Tensor,
        # ---- DWBBR additions ----
        demog_weights:      Optional[torch.Tensor] = None,  # (num_fg,) mean-normalised
        gender_codes:       Optional[torch.Tensor] = None,  # (num_fg,) for recorder
        age_codes:          Optional[torch.Tensor] = None,  # (num_fg,) for recorder
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute IoU and DFL losses, scaled by demographic weights."""

        # Task-score weight (unchanged from BboxLoss)
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)  # (num_fg, 1)

        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)

        # Accumulate per-group IoUs for epoch-end weight update
        if self.iou_recorder is not None and gender_codes is not None:
            self.iou_recorder(
                iou.detach().squeeze(-1).cpu().float().numpy(),
                gender_codes.cpu().numpy(),
                age_codes.cpu().numpy(),
            )

        # Demographic weight multiplier — (num_fg, 1) or scalar 1.0
        dw = demog_weights.unsqueeze(-1) if demog_weights is not None else 1.0

        # ---- CHANGED LINE (IoU loss) ----
        loss_iou = ((1.0 - iou) * weight * dw).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            # ---- CHANGED LINE (DFL loss) ----
            loss_dfl = (
                self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask])
                * weight * dw
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist_s = pred_dist * stride
            pred_dist_s[..., 0::2] /= imgsz[1]
            pred_dist_s[..., 1::2] /= imgsz[0]
            # ---- CHANGED LINE (L1 DFL fallback) ----
            loss_dfl = (
                F.l1_loss(pred_dist_s[fg_mask], target_ltrb[fg_mask], reduction="none")
                .mean(-1, keepdim=True) * weight * dw
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


# ---------------------------------------------------------------------------
# DWBBRDetectionLoss — wires up per-anchor weight lookup
# ---------------------------------------------------------------------------

class DWBBRDetectionLoss(v8DetectionLoss):
    """
    v8DetectionLoss extended to pass per-anchor demographic weights to BboxLoss.

    Additional per-batch work (all on GPU, vectorised):
      1. Read batch["demog_weights"] (N_total,) and batch["demographics"] (N_total, 2).
      2. Reshape to (B, max_gt) padded tensors using the same offsets logic
         as v8DetectionLoss.preprocess (lines 368-384 of loss.py).
      3. After the task-aligned assigner returns target_gt_idx (B, num_anchors),
         index per-anchor demographic weights: dw_padded[batch_idx, gt_idx].
      4. Pass the (num_fg,) tensor to DWBBRBboxLoss.forward as demog_weights.

    get_assigned_targets_and_loss is a verbatim copy of the parent with the
    demographic weight block inserted between the assigner call and bbox_loss call.
    """

    def __init__(self, model, iou_recorder: Optional[Callable] = None, **kwargs):
        super().__init__(model, **kwargs)
        # Replace BboxLoss with our weighted version
        self.bbox_loss = DWBBRBboxLoss(
            model.model[-1].reg_max, iou_recorder=iou_recorder
        ).to(self.device)

    def get_assigned_targets_and_loss(
        self,
        preds:  dict[str, torch.Tensor],
        batch:  dict[str, torch.Tensor],
    ) -> tuple:
        """
        Identical to v8DetectionLoss.get_assigned_targets_and_loss except for
        the demographic weight block marked with # <<DWBBR>>.
        """
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = (
            torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype)
            * self.stride[0]
        )

        # Targets
        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1
        )
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss (unchanged)
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # <<DWBBR>> Build per-anchor demographic weights -------------------------
        demog_weights_pa = None   # per-anchor, shape (num_fg,)
        gender_codes_pa  = None
        age_codes_pa     = None

        if "demog_weights" in batch and fg_mask.sum() > 0:
            dw_flat     = batch["demog_weights"].to(self.device)      # (N_total,)
            bidx_flat   = batch["batch_idx"].to(self.device).long()   # (N_total,)
            demog_flat  = batch["demographics"].to(self.device).long() # (N_total, 2)
            n_total     = len(bidx_flat)
            max_gt      = int(targets.shape[1])

            # Compute within-image GT index for each entry (same logic as preprocess())
            offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
            offsets.scatter_add_(
                0, bidx_flat + 1, torch.ones(n_total, dtype=torch.long, device=self.device)
            )
            offsets = offsets.cumsum(0)
            within_idx = torch.arange(n_total, device=self.device) - offsets[bidx_flat]

            # Build (B, max_gt) padded tensors (pad = 1.0 for weights, -1 for codes)
            dw_padded    = torch.ones(batch_size, max_gt, device=self.device)
            demog_padded = torch.full((batch_size, max_gt, 2), -1, dtype=torch.long, device=self.device)

            valid = within_idx < max_gt  # guard against rare max_gt overflow
            dw_padded[bidx_flat[valid], within_idx[valid]]    = dw_flat[valid]
            demog_padded[bidx_flat[valid], within_idx[valid]] = demog_flat[valid]

            # Index per foreground anchor
            fg_b_idx         = fg_mask.nonzero(as_tuple=False)[:, 0]   # (num_fg,)
            fg_gt_idx        = target_gt_idx[fg_mask]                   # (num_fg,)
            demog_weights_pa = dw_padded[fg_b_idx, fg_gt_idx]           # (num_fg,)
            gender_codes_pa  = demog_padded[fg_b_idx, fg_gt_idx, 0]     # (num_fg,)
            age_codes_pa     = demog_padded[fg_b_idx, fg_gt_idx, 1]     # (num_fg,)
        # <<DWBBR>> end ---------------------------------------------------------

        # Bbox loss
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
                demog_weights = demog_weights_pa,  # <<DWBBR>>
                gender_codes  = gender_codes_pa,   # <<DWBBR>>
                age_codes     = age_codes_pa,       # <<DWBBR>>
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )
