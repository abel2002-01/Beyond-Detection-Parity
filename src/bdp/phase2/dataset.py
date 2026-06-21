"""
DWBBRDataset — YOLODataset extended with per-instance demographic codes.

Demographic metadata is stored in a parallel file tree:
  demographics/{train,val}/{image_id}.txt
Each line: "gender_code age_code"  (-1 = not labeled on that axis)
Line N in the demographics file always matches line N in the YOLO label file.

Augmentation constraint (enforced by caller via config):
  mosaic=0.0, translate=0.0, scale=0.0 — no transform removes boxes,
  so the N-line demographic file stays aligned with the N surviving GT boxes.
  A runtime mismatch triggers a WARNING and falls back to neutral codes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from ultralytics.data.dataset import YOLODataset


MISSING = -1  # demographic code when axis is unannotated for this instance


class DWBBRDataset(YOLODataset):
    """
    YOLODataset with an extra 'demographics' tensor per sample.

    Each sample dict gains:
        demographics: LongTensor (N, 2) — [gender_code, age_code] per instance.
                      -1 means the axis is unannotated (weight = 1.0 in loss).

    Collate: 'demographics' is torch.cat'd across the batch, parallel to 'bboxes'.
    """

    def __init__(self, *args: Any, demographics_dir: Path, **kwargs: Any):
        self.demographics_dir = Path(demographics_dir)
        super().__init__(*args, **kwargs)
        self._load_demographics()

    # ------------------------------------------------------------------
    # Demographics pre-loading
    # ------------------------------------------------------------------

    def _load_demographics(self) -> None:
        """
        Pre-load all demographics files into self.demographics.
        Index i in self.demographics corresponds to self.labels[i].
        """
        self.demographics: list[np.ndarray] = []
        n_missing = 0

        for label in self.labels:
            stem = Path(label["im_file"]).stem
            path = self.demographics_dir / f"{stem}.txt"

            if path.exists():
                lines = [l for l in path.read_text().strip().splitlines() if l.strip()]
                if lines:
                    codes = [[int(p) for p in l.split()[:2]] for l in lines]
                    self.demographics.append(np.array(codes, dtype=np.int32))
                else:
                    self.demographics.append(np.empty((0, 2), dtype=np.int32))
            else:
                n_missing += 1
                n_boxes = len(label.get("bboxes", []))
                self.demographics.append(np.full((n_boxes, 2), MISSING, dtype=np.int32))

        if n_missing > 0:
            logger.warning(
                f"DWBBRDataset: {n_missing}/{len(self.labels)} images "
                f"have no demographics file — using neutral codes (weight=1.0)"
            )

    # ------------------------------------------------------------------
    # Per-sample retrieval
    # ------------------------------------------------------------------

    def __getitem__(self, index: int) -> dict[str, Any]:
        result = super().__getitem__(index)
        n_boxes = len(result["bboxes"])
        pre_demog = self.demographics[index]  # (N_file,) or (N_file, 2)

        if len(pre_demog) == n_boxes:
            result["demographics"] = torch.from_numpy(pre_demog).long()
        else:
            logger.warning(
                f"DWBBRDataset index={index}: demographic mismatch "
                f"(file={len(pre_demog)}, boxes={n_boxes}) — using neutral codes. "
                f"Check that mosaic/translate/scale augmentation is disabled."
            )
            result["demographics"] = torch.full((n_boxes, 2), MISSING, dtype=torch.long)

        return result

    # ------------------------------------------------------------------
    # Collate: extend parent to cat demographics across the batch
    # ------------------------------------------------------------------

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """
        Parent collate_fn handles all standard keys.
        'demographics' arrives as a tuple of (N_i, 2) tensors — we cat them.
        """
        new_batch = YOLODataset.collate_fn(batch)
        # Parent stores unknown keys as tuples; cat demographics like bboxes
        new_batch["demographics"] = torch.cat(list(new_batch["demographics"]), dim=0)
        return new_batch
