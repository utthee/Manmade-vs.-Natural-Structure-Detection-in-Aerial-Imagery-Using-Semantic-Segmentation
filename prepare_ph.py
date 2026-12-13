"""
prepare_ph.py - Turn Philippine screenshots into 512x512 chips + draft masks.

Input  : data/ph_raw/train/*.png  and  data/ph_raw/test/*.png
         (train and test must be DIFFERENT locations)
Output : data/ph/chips/<name>.jpg        image chips
         data/ph/labels/<name>_m.png     draft masks from the current model
                                         (0 = natural, 255 = manmade) -> YOU CORRECT THESE
         data/ph/train.txt, test.txt     chip lists, split by location

Existing masks in data/ph/labels are NEVER overwritten, so it is safe to
re-run after adding new screenshots - your corrections are kept.

Usage:
    python prepare_ph.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from predict import CHECKPOINT, IMG_EXTS, load_model, predict_large

# ----------------------------- CONFIG ---------------------------------
RAW_DIR = Path("data/ph_raw")
OUT_DIR = Path("data/ph")
TILE = 512
SCALE = 1.0                  # default resize factor for screenshots
SCALES_FILE = RAW_DIR / "scales.json"   # optional per-image factors {"file.png": 0.4}
MIN_EDGE_TILE = 128          # add an extra edge-aligned tile if >= this many px remain
CROP = dict(top=0, bottom=40, left=0, right=0)   # trim UI/logo strips (pixels)
DRAFT_THRESHOLD = 0.40       # slightly low: easier to erase extra than draw missing
# ----------------------------------------------------------------------


def tile_starts(length):
    """Non-overlapping starts, plus one edge-aligned tile if enough is left over."""
    starts = list(range(0, length - TILE + 1, TILE))
    if length - (starts[-1] + TILE) >= MIN_EDGE_TILE:
        starts.append(length - TILE)
    return starts


def norm(name):
    """Match file names regardless of spaces/underscores/case."""
    return name.lower().replace(" ", "_")


def main():
    scales = json.loads(SCALES_FILE.read_text()) if SCALES_FILE.exists() else {}
    scales = {norm(k): v for k, v in scales.items()}
    if scales:
        print(f"Per-image scales loaded from {SCALES_FILE} ({len(scales)} entries)")
    chips_dir, labels_dir = OUT_DIR / "chips", OUT_DIR / "labels"
    chips_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device, CHECKPOINT)
    summary = {}

    for split in ("train", "test"):
        src_dir = RAW_DIR / split
        paths = sorted(p for p in src_dir.glob("*") if p.suffix.lower() in IMG_EXTS) \
            if src_dir.is_dir() else []
        if not paths:
            print(f"[warn] no images in {src_dir}")
        names = []
        for path in paths:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  [skip] cannot read {path.name}")
                continue
            h, w = img.shape[:2]
            img = img[CROP["top"]:h - CROP["bottom"], CROP["left"]:w - CROP["right"]]
            if scales and norm(path.name) not in scales:
                print(f"  [warn] {path.name} not in {SCALES_FILE.name} - using default {SCALE}")
            scale = float(scales.get(norm(path.name), SCALE))
            min_scale = TILE / min(img.shape[:2])          # keep at least one full tile
            if scale < min_scale:
                print(f"  [note] {path.name}: scale {scale:.2f} raised to {min_scale:.2f} "
                      f"so it still fits a {TILE}px tile")
                scale = min_scale
            if scale != 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]

            # Draft labels from the full screenshot (more context than per chip)
            prob = predict_large(model, rgb, device, tta=True)
            draft = ((prob > DRAFT_THRESHOLD) * 255).astype(np.uint8)

            stem = f"{split}_{path.stem}".replace(" ", "_")
            n_new = 0
            for r, y in enumerate(tile_starts(h)):
                for c, x in enumerate(tile_starts(w)):
                    name = f"{stem}_r{r}c{c}"
                    cv2.imwrite(str(chips_dir / f"{name}.jpg"), img[y:y + TILE, x:x + TILE],
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    label_path = labels_dir / f"{name}_m.png"
                    if not label_path.exists():
                        cv2.imwrite(str(label_path), draft[y:y + TILE, x:x + TILE])
                        n_new += 1
                    names.append(name)
            print(f"  {split}/{path.name}: scale {scale:.2f} -> {w}x{h} px, chips so far {len(names)} "
                  f"({n_new} new draft masks)")
        (OUT_DIR / f"{split}.txt").write_text("\n".join(names) + ("\n" if names else ""))
        summary[split] = len(names)

    print(f"\nChips: train {summary['train']}, test {summary['test']}")
    print(f"Now correct the masks in {labels_dir} (white = manmade, black = natural).")


if __name__ == "__main__":
    main()