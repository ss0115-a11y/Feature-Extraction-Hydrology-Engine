"""
Data Curation Pipeline — MoPR Geospatial Intelligence Challenge
================================================================
Two-phase curation of the 27,520 tile dataset for semantic
segmentation training, optimised for pushing accuracy past 95 %.

Phase 1 — Smart filtering
  * Scans every mask and classifies tiles into:
    - "empty"   (100 % background, class 0 only)
    - "labelled" (at least one foreground pixel)
  * Keeps a configurable random fraction (KEEP_EMPTY_FRAC) of
    empty tiles so the model still learns 'nothing'.
  * Reports per-class pixel counts + recommended class weights.

Phase 2 — Stratified 80/20 train / val split
  * Tiles are stratified by their *dominant foreground class*
    (or "empty" for pure-background tiles) so rare classes like
    water are distributed proportionally.
  * Files are COPIED (not moved) into a PyTorch-ready layout:
      dataset/train/images/   dataset/train/masks/
      dataset/val/images/     dataset/val/masks/

Phase 3 — Outputs a class_weights.json with median-frequency
  balancing weights ready to plug into CrossEntropyLoss / Dice.
"""

import sys, io, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import rasterio
import shutil
from pathlib import Path
from collections import Counter, defaultdict

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR          = Path(__file__).resolve().parent
MASK_DIR          = BASE_DIR / "output" / "masks"
IMG_DIR           = BASE_DIR / "output" / "images"
DATASET_DIR       = BASE_DIR / "dataset"

KEEP_EMPTY_FRAC   = 0.07       # keep 7 % of pure-background tiles
VAL_FRAC          = 0.20       # 80 / 20 split
SEED              = 42

NUM_CLASSES       = 4          # 0=bg, 1=building, 2=road, 3=water
CLASS_NAMES       = {0: "background", 1: "building", 2: "road", 3: "water"}
# ────────────────────────────────────────────────────────────────────


def scan_masks(mask_dir: Path) -> tuple[list[str], list[str], dict[int, int], dict[str, int]]:
    """
    Classify every mask tile as 'empty' or 'labelled'.

    Returns
    -------
    empty_stems   : list[str]   stems of pure-background tiles
    labelled_stems: list[str]   stems of tiles with >= 1 foreground px
    pixel_counts  : dict[int, int]  total pixel count per class (global)
    """
    empty_stems: list[str] = []
    labelled_stems: list[str] = []
    pixel_counts: Counter = Counter()
    dominant_class: dict[str, int] = {}

    masks = sorted(mask_dir.glob("*_mask.tif"))
    total = len(masks)
    print(f"\n  Scanning {total} masks ...\n")

    for i, mpath in enumerate(masks):
        stem = mpath.stem.replace("_mask", "")   # matches image stem
        with rasterio.open(mpath) as src:
            arr = src.read(1)

        unique, counts = np.unique(arr, return_counts=True)
        for cls_id, cnt in zip(unique, counts):
            pixel_counts[int(cls_id)] += int(cnt)

        fg_classes = [c for c in unique if c != 0]
        if len(fg_classes) == 0:
            empty_stems.append(stem)
            dominant_class[stem] = -1          # sentinel for 'empty'
        else:
            labelled_stems.append(stem)
            # dominant = foreground class with the most pixels in this tile
            counts_dict = dict(zip(unique, counts))
            fg_counts = {int(c): int(counts_dict[c]) for c in fg_classes}
            if fg_counts:
                dominant_class[stem] = max(fg_counts.items(), key=lambda x: x[1])[0]
            else:
                dominant_class[stem] = -1

        if (i + 1) % 2000 == 0 or i + 1 == total:
            print(f"    [{i+1:>6}/{total}]  "
                  f"empty={len(empty_stems)}  labelled={len(labelled_stems)}")

    return empty_stems, labelled_stems, dict(pixel_counts), dominant_class


def filter_empty(empty_stems: list, keep_frac: float,
                 rng: random.Random) -> list:
    """Return the subset of empty stems to KEEP."""
    n_keep = max(1, int(len(empty_stems) * keep_frac))
    kept = rng.sample(empty_stems, n_keep)
    print(f"\n  Empty tiles: {len(empty_stems)} total  "
          f"-> keeping {n_keep} ({keep_frac*100:.0f} %)")
    return kept


def stratified_split(stems: list[str], dominant_class: dict[str, int],
                     val_frac: float, rng: random.Random) -> tuple[list[str], list[str]]:
    """
    Split stems into train/val sets, stratified by dominant class.
    """
    buckets: dict[int, list[str]] = defaultdict(list)
    for s in stems:
        buckets[dominant_class.get(s, -1)].append(s)

    train_stems, val_stems = [], []
    for cls_id in sorted(buckets.keys()):
        bucket = buckets[cls_id]
        rng.shuffle(bucket)
        n_val = max(1, int(len(bucket) * val_frac))
        val_stems.extend(bucket[:n_val])
        train_stems.extend(bucket[n_val:])
        label = CLASS_NAMES.get(cls_id, "empty")
        print(f"    class {cls_id:>2} ({label:<12s}): "
              f"{len(bucket)} tiles  -> "
              f"train {len(bucket)-n_val}  val {n_val}")

    return train_stems, val_stems


def compute_class_weights(pixel_counts: dict, num_classes: int) -> dict:
    """
    Median-frequency balancing: weight_c = median(freq) / freq_c
    Handles missing classes gracefully.
    """
    total_px = sum(pixel_counts.values())
    freqs = []
    for c in range(num_classes):
        cnt = pixel_counts.get(c, 0)
        freqs.append(cnt / total_px if total_px > 0 else 0.0)

    median_freq = float(np.median([f for f in freqs if f > 0]))
    weights = {}
    for c in range(num_classes):
        if freqs[c] > 0:
            weights[c] = int(float(median_freq) / float(freqs[c]))
        else:
            weights[c] = 0.0
    return weights


def copy_tiles(stems: list, src_img: Path, src_mask: Path,
               dst_img: Path, dst_mask: Path) -> None:
    """Copy image + mask pairs into destination directories."""
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_mask.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        img_src = src_img / f"{stem}.tif"
        msk_src = src_mask / f"{stem}_mask.tif"
        if img_src.exists() and msk_src.exists():
            shutil.copy2(img_src, dst_img / img_src.name)
            shutil.copy2(msk_src, dst_mask / msk_src.name)


def main() -> None:
    rng = random.Random(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print("  DATA CURATION PIPELINE")
    print("=" * 60)

    # ── Phase 1: scan & classify ──────────────────────────────────
    empty, labelled, pixel_counts, dom_cls = scan_masks(MASK_DIR)

    print(f"\n  Global pixel counts:")
    total_px = sum(pixel_counts.values())
    for c in range(NUM_CLASSES):
        cnt = pixel_counts.get(c, 0)
        pct = 100 * cnt / total_px if total_px else 0
        print(f"    class {c} ({CLASS_NAMES[c]:<12s}):  "
              f"{cnt:>14,} px  ({pct:5.2f} %)")

    # ── Phase 1b: filter empty tiles ──────────────────────────────
    kept_empty = filter_empty(empty, KEEP_EMPTY_FRAC, rng)

    # ── Curated set ───────────────────────────────────────────────
    curated = labelled + kept_empty
    # update dominant class for kept empties
    print(f"\n  Curated dataset size: {len(curated)} tiles "
          f"(from {len(empty)+len(labelled)} original)")

    # ── Phase 2: stratified split ─────────────────────────────────
    print(f"\n  Stratified {int((1-VAL_FRAC)*100)}/{int(VAL_FRAC*100)} "
          f"split:")
    train_stems, val_stems = stratified_split(
        curated, dom_cls, VAL_FRAC, rng)
    print(f"\n  Train: {len(train_stems)}   Val: {len(val_stems)}")

    # ── Phase 3: copy files ───────────────────────────────────────
    print(f"\n  Copying tiles to {DATASET_DIR} ...\n")

    # Clean previous run if any
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    copy_tiles(train_stems, IMG_DIR, MASK_DIR,
               DATASET_DIR / "train" / "images",
               DATASET_DIR / "train" / "masks")
    print(f"    train: {len(train_stems)} pairs copied")

    copy_tiles(val_stems, IMG_DIR, MASK_DIR,
               DATASET_DIR / "val" / "images",
               DATASET_DIR / "val" / "masks")
    print(f"    val:   {len(val_stems)} pairs copied")

    # ── Phase 4: class weights ────────────────────────────────────
    weights = compute_class_weights(pixel_counts, NUM_CLASSES)
    print(f"\n  Median-frequency class weights (for loss function):")
    for c, w in weights.items():
        print(f"    class {c} ({CLASS_NAMES[c]:<12s}):  {w:.4f}")

    weights_path = DATASET_DIR / "class_weights.json"
    with open(weights_path, "w") as f:
        json.dump({
            "class_names": CLASS_NAMES,
            "pixel_counts": pixel_counts,
            "weights": weights,
            "train_size": len(train_stems),
            "val_size": len(val_stems),
            "kept_empty_tiles": len(kept_empty),
            "total_original_tiles": len(empty) + len(labelled),
        }, f, indent=2, default=str)

    # ── summary ───────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(f"  Original tiles:         {len(empty)+len(labelled):>8,}")
    print(f"  Empty (discarded):      {len(empty)-len(kept_empty):>8,}")
    print(f"  Empty (kept ~7%%):       {len(kept_empty):>8,}")
    print(f"  Labelled:               {len(labelled):>8,}")
    print(f"  Curated total:          {len(curated):>8,}")
    print(f"  Train split:            {len(train_stems):>8,}")
    print(f"  Val split:              {len(val_stems):>8,}")
    print(f"\n  Weights saved to:  {weights_path}")
    print(f"  Dataset dir:       {DATASET_DIR}")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
