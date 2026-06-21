"""
DWBBRTrainer — YOLOv8 DetectionTrainer with Demographic-Weighted BBR.

Responsibilities beyond DetectionTrainer:
  1. build_dataset()         returns DWBBRDataset (with demographics_dir).
                             build_dataloader() then picks up DWBBRDataset.collate_fn
                             automatically (ultralytics reads it via getattr).
  2. preprocess_batch()      computes per-GT joint weight from demographics
                             + current group weights; adds batch["demog_weights"].
  3. on_train_start cb       replaces model.criterion with DWBBRDetectionLoss.
  4. _record_iou()           called by DWBBRBboxLoss each forward pass;
                             accumulates per-group CIoU into epoch buffers.
  5. on_train_epoch_start cb clears epoch buffers.
  6. on_fit_epoch_end cb     computes group means → updates weights → logs.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from loguru import logger
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from bdp.phase2.dataset import MISSING, DWBBRDataset
from bdp.phase2.loss import DWBBRDetectionLoss

GENDER_LABELS = {0: "male", 1: "female"}
AGE_LABELS    = {0: "adult", 1: "child"}


class DWBBRTrainer(DetectionTrainer):
    """
    YOLOv8 trainer with Demographic-Weighted Bounding Box Regression.

    Group weights are initialised to 1.0 (uniform).
    After each epoch's training pass, per-axis mean CIoU values (accumulated
    from the loss's iou_recorder) are used to update weights:

        w_gender[g] = max_mu_gender / mu_gender[g]   (lower IoU → higher weight)
        w_age[a]    = max_mu_age    / mu_age[a]

    Per-instance joint weight for instance with gender_code g, age_code a:
        raw_w = w_gender[g] * w_age[a]   (missing axis, code=-1, → factor 1.0)

    Batch normalisation (preserves total gradient magnitude):
        w_i = raw_w_i / mean(raw_w in batch)          mean batch weight = 1.0
    """

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks: dict | None = None,
    ):
        super().__init__(cfg, overrides, _callbacks)

        # Per-axis group weights (uniform init; updated each epoch)
        self.group_weights_gender: Dict[int, float] = {0: 1.0, 1: 1.0}
        self.group_weights_age:    Dict[int, float] = {0: 1.0, 1: 1.0}

        # IoU accumulation buffers cleared at each epoch start
        self.epoch_gender_ious: Dict[int, List[float]] = defaultdict(list)
        self.epoch_age_ious:    Dict[int, List[float]] = defaultdict(list)

        # Val child count — fixed; set once after val dataset is built
        self._val_child_n: int = 0

        # Register callbacks
        self.add_callback("on_train_start",        self._on_train_start)
        self.add_callback("on_train_epoch_start",  self._on_train_epoch_start)
        self.add_callback("on_fit_epoch_end",      self._on_fit_epoch_end)

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """
        Return DWBBRDataset with demographics_dir.

        demographics/ is a sibling of images/ inside the dataset root:
            artifact/phase2/bdd100k/
                images/{train,val}/
                labels/{train,val}/         ← found by ultralytics automatically
                demographics/{train,val}/   ← injected here
        """
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        demo_dir = Path(img_path).parent.parent / "demographics" / mode

        dataset = DWBBRDataset(
            img_path         = img_path,
            imgsz            = self.args.imgsz,
            batch_size       = batch,
            augment          = mode == "train",
            hyp              = self.args,
            rect             = self.args.rect or (mode == "val"),
            cache            = self.args.cache or None,
            single_cls       = self.args.single_cls or False,
            stride           = gs,
            pad              = 0.0 if mode == "train" else 0.5,
            prefix           = colorstr(f"{mode}: "),
            task             = self.args.task,
            classes          = self.args.classes,
            data             = self.data,
            fraction         = self.args.fraction if mode == "train" else 1.0,
            demographics_dir = demo_dir,
        )

        if mode == "val":
            # Count child instances in val (fixed across epochs; used for weight stability logging)
            self._val_child_n = sum(
                int((d[:, 1] == 1).sum())   # age_code column == 1 → child
                for d in dataset.demographics
            )
            logger.info(f"[DWBBR] Val child instances (fixed): {self._val_child_n}")

        return dataset

    # ------------------------------------------------------------------
    # Batch preprocessing — per-GT joint weight computation
    # ------------------------------------------------------------------

    def preprocess_batch(self, batch: dict) -> dict:
        """
        Extend parent preprocessing with demographic weight computation.

        Reads  batch["demographics"] (N_total, 2) LongTensor  [gender, age]
        Writes batch["demog_weights"] (N_total,) FloatTensor  mean-normalised to 1.0

        For each GT instance i:
            w_gender = group_weights_gender.get(gender_code, 1.0)
            w_age    = group_weights_age.get(age_code,    1.0)
            raw_w    = w_gender * w_age
        Then:
            batch["demog_weights"] = raw_w / mean(raw_w)
        """
        batch = super().preprocess_batch(batch)

        if "demographics" not in batch:
            return batch

        demog = batch["demographics"].to(self.device)  # (N_total, 2)
        n = len(demog)

        if n == 0:
            batch["demog_weights"] = torch.ones(0, device=self.device)
            return batch

        gender_codes = demog[:, 0]  # (N_total,)
        age_codes    = demog[:, 1]  # (N_total,)

        # Per-axis weights (default 1.0 for missing axis = code -1)
        w_gender = torch.ones(n, dtype=torch.float32, device=self.device)
        for code, w in self.group_weights_gender.items():
            w_gender[gender_codes == code] = float(w)

        w_age = torch.ones(n, dtype=torch.float32, device=self.device)
        for code, w in self.group_weights_age.items():
            w_age[age_codes == code] = float(w)

        raw_weights = w_gender * w_age                          # (N_total,)
        batch["demog_weights"] = raw_weights / (raw_weights.mean() + 1e-8)  # mean = 1.0

        return batch

    # ------------------------------------------------------------------
    # IoU recorder — called by DWBBRBboxLoss each training forward pass
    # ------------------------------------------------------------------

    def _record_iou(
        self,
        ious:         np.ndarray,  # (num_fg,)  CIoU values, float32
        gender_codes: np.ndarray,  # (num_fg,)  int
        age_codes:    np.ndarray,  # (num_fg,)  int
    ) -> None:
        """Accumulate per-group CIoUs from one training batch into epoch buffers."""
        for iou, g, a in zip(ious.tolist(), gender_codes.tolist(), age_codes.tolist()):
            g, a = int(g), int(a)
            if g != MISSING:
                self.epoch_gender_ious[g].append(iou)
            if a != MISSING:
                self.epoch_age_ious[a].append(iou)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_train_start(self, trainer) -> None:
        """Install DWBBRDetectionLoss on model.criterion before first forward pass."""
        model = unwrap_model(self.model)
        model.criterion = DWBBRDetectionLoss(model, iou_recorder=self._record_iou)
        logger.info("[DWBBR] DWBBRDetectionLoss installed")
        logger.info(
            f"[DWBBR] Initial weights — "
            f"gender: {self.group_weights_gender}  age: {self.group_weights_age}"
        )

    def _on_train_epoch_start(self, trainer) -> None:
        """Clear IoU accumulation buffers at the start of each epoch."""
        self.epoch_gender_ious = defaultdict(list)
        self.epoch_age_ious    = defaultdict(list)

    def _on_fit_epoch_end(self, trainer) -> None:
        """
        Per-epoch weight update and logging (fires after training + validation).

        Algorithm:
          1. Compute per-axis group mean CIoU from epoch buffers.
          2. Update weights: w = max_mu / mu  (lower IoU → higher weight).
             Requires both groups to have samples; skips update otherwise.
          3. Log per-group IoU, updated weights, and val child N every epoch.
          4. Push metrics to ultralytics results.csv.

        Note: weights computed at end of epoch E take effect in epoch E+1.
        """
        epoch = self.epoch

        _MAX_WEIGHT = 2.0  # stability guard: prevents child-weight spike on small N

        # --- Gender axis ---
        mu_g = {
            g: float(np.mean(ious))
            for g, ious in self.epoch_gender_ious.items()
            if ious
        }
        if len(mu_g) >= 2:
            ref_g = max(mu_g.values())
            self.group_weights_gender = {
                g: min(ref_g / mu, _MAX_WEIGHT) for g, mu in mu_g.items()
            }

        # --- Age axis ---
        mu_a = {
            a: float(np.mean(ious))
            for a, ious in self.epoch_age_ious.items()
            if ious
        }
        if len(mu_a) >= 2:
            ref_a = max(mu_a.values())
            self.group_weights_age = {
                a: min(ref_a / mu, _MAX_WEIGHT) for a, mu in mu_a.items()
            }

        # --- Log ---
        sep = "=" * 70
        logger.info(f"\n{sep}")
        logger.info(f"[DWBBR] Epoch {epoch:3d} — group IoU + weight update")
        logger.info(sep)

        logger.info("[DWBBR] Gender axis (training CIoU):")
        for code, label in GENDER_LABELS.items():
            ious_list = self.epoch_gender_ious.get(code, [])
            mu        = mu_g.get(code, float("nan"))
            w         = self.group_weights_gender.get(code, 1.0)
            clipped   = " [CLIPPED]" if w >= _MAX_WEIGHT else ""
            logger.info(
                f"  {label:8s} (code={code})  "
                f"n={len(ious_list):6,d}  mean_iou={mu:.4f}  weight={w:.4f}{clipped}"
            )

        logger.info("[DWBBR] Age axis (training CIoU):")
        for code, label in AGE_LABELS.items():
            ious_list = self.epoch_age_ious.get(code, [])
            mu        = mu_a.get(code, float("nan"))
            w         = self.group_weights_age.get(code, 1.0)
            clipped   = " [CLIPPED]" if w >= _MAX_WEIGHT else ""
            logger.info(
                f"  {label:8s} (code={code})  "
                f"n={len(ious_list):6,d}  mean_iou={mu:.4f}  weight={w:.4f}{clipped}"
            )

        logger.info(
            f"[DWBBR] Val child N (fixed): {self._val_child_n}  |  "
            f"child weight (next epoch): {self.group_weights_age.get(1, 1.0):.4f}"
        )
        logger.info(sep)

        # Push to ultralytics metrics dict → results.csv
        if hasattr(self, "metrics") and isinstance(self.metrics, dict):
            for code, label in GENDER_LABELS.items():
                self.metrics[f"iou_gender_{label}"] = round(mu_g.get(code, float("nan")), 5)
                self.metrics[f"w_gender_{label}"]   = round(self.group_weights_gender.get(code, 1.0), 5)
            for code, label in AGE_LABELS.items():
                self.metrics[f"iou_age_{label}"]  = round(mu_a.get(code, float("nan")), 5)
                self.metrics[f"w_age_{label}"]    = round(self.group_weights_age.get(code, 1.0), 5)
            self.metrics["val_child_n"] = self._val_child_n
