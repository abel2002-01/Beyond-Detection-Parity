"""
Parse DWBBR training log and write dwbbr_metrics.csv.

Reads outputs/phase2/train_stdout.log (handles UTF-16-LE Windows encoding).
Writes outputs/phase2/dwbbr_bdd100k/dwbbr_metrics.csv.

Column mapping:
  epoch               → self.epoch + 1  (matches results.csv epoch column)
  iou_gender_male     → male   mean_iou in DWBBR Gender axis block
  iou_gender_female   → female mean_iou
  w_gender_female     → female weight (set for epoch+1)
  iou_age_adult       → adult  mean_iou
  iou_age_child       → child  mean_iou
  w_age_child         → child  weight  (set for epoch+1)
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

LOG_PATH = PROJECT_ROOT / "outputs" / "phase2" / "train_stdout.log"
OUT_PATH = PROJECT_ROOT / "outputs" / "phase2" / "dwbbr_bdd100k" / "dwbbr_metrics.csv"

COLUMNS = [
    "epoch",
    "iou_gender_male",
    "iou_gender_female",
    "w_gender_female",
    "iou_age_adult",
    "iou_age_child",
    "w_age_child",
]

_EPOCH_RE   = re.compile(r"\[DWBBR\] Epoch\s+(\d+)")
_METRIC_RE  = re.compile(r"mean_iou=([\d.]+)\s+weight=([\d.]+)")


def _read_log(path: Path) -> str:
    """Read log file, trying UTF-16-LE first (Windows PowerShell default), then UTF-8."""
    for enc in ("utf-16", "utf-16-le", "utf-8", "cp1252"):
        try:
            text = path.read_text(encoding=enc, errors="strict")
            if "[DWBBR]" in text:
                return text
        except (UnicodeDecodeError, UnicodeError):
            pass
    # Final fallback: strip null bytes from raw binary (UTF-16LE artifact)
    raw = path.read_bytes()
    return raw.replace(b"\x00", b"").decode("utf-8", errors="ignore")


def parse(log_text: str) -> list[dict]:
    """Return list of per-epoch metric dicts, sorted by epoch."""
    lines = log_text.splitlines()

    # Collect line indices where each DWBBR epoch block starts, and the epoch number
    epoch_starts: list[tuple[int, int]] = []  # (line_idx, epoch_num_0indexed)
    for i, line in enumerate(lines):
        m = _EPOCH_RE.search(line)
        if m:
            epoch_starts.append((i, int(m.group(1))))

    rows: list[dict] = []

    for k, (start_idx, ep0) in enumerate(epoch_starts):
        end_idx = epoch_starts[k + 1][0] if k + 1 < len(epoch_starts) else len(lines)
        block = lines[start_idx:end_idx]

        # Extract (mean_iou, weight) tuples in order: male, female, adult, child
        metrics: list[tuple[float, float]] = []
        for line in block:
            m = _METRIC_RE.search(line)
            if m:
                metrics.append((float(m.group(1)), float(m.group(2))))
            if len(metrics) == 4:
                break

        if len(metrics) < 4:
            continue  # incomplete block (training still running for this epoch)

        male_iou,   _           = metrics[0]
        female_iou, female_w    = metrics[1]
        adult_iou,  _           = metrics[2]
        child_iou,  child_w     = metrics[3]

        rows.append({
            "epoch":              ep0 + 1,   # 0-indexed → matches results.csv epoch column
            "iou_gender_male":    round(male_iou,   4),
            "iou_gender_female":  round(female_iou, 4),
            "w_gender_female":    round(female_w,   4),
            "iou_age_adult":      round(adult_iou,  4),
            "iou_age_child":      round(child_iou,  4),
            "w_age_child":        round(child_w,    4),
        })

    rows.sort(key=lambda r: r["epoch"])
    # Deduplicate: keep last entry per epoch (final callback firing wins)
    seen: dict[int, dict] = {}
    for row in rows:
        seen[row["epoch"]] = row
    return list(seen.values())


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {out_path}")


def main() -> None:
    if not LOG_PATH.exists():
        print(f"Log not found: {LOG_PATH}", file=sys.stderr)
        sys.exit(1)

    log_text = _read_log(LOG_PATH)
    rows = parse(log_text)

    if not rows:
        print("No complete DWBBR epoch blocks found in log.", file=sys.stderr)
        sys.exit(1)

    write_csv(rows, OUT_PATH)

    # Print last row for quick sanity check
    last = rows[-1]
    print(f"\nLast epoch parsed: {last['epoch']}")
    print(f"  iou_gender_male={last['iou_gender_male']}  iou_gender_female={last['iou_gender_female']}  w_gender_female={last['w_gender_female']}")
    print(f"  iou_age_adult={last['iou_age_adult']}  iou_age_child={last['iou_age_child']}  w_age_child={last['w_age_child']}")


if __name__ == "__main__":
    main()
