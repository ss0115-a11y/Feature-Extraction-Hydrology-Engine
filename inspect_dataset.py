"""
inspect_dataset.py
------------------
Run this once to understand your dataset structure.
It will tell you exactly what label format you have
and what needs to be done before training.

Usage:
    python inspect_dataset.py --data_dir dataset
    python inspect_dataset.py --data_dir C:/path/to/your/dataset
"""

import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from collections import Counter


def check_dir(path: Path, label: str):
    exists = path.exists()
    files  = list(path.glob("*")) if exists else []
    exts   = Counter(f.suffix.lower() for f in files)
    status = "✓ EXISTS" if exists else "✗ MISSING"
    print(f"  [{status}] {label:<20} → {path}")
    if exists:
        print(f"             {len(files)} files  {dict(exts)}")
    return exists, files


def inspect_mask(mask_path: Path, name: str, n_samples=5):
    """Open a mask and report unique values and shape."""
    arr = np.array(Image.open(mask_path))
    unique = np.unique(arr)
    print(f"\n  Sample mask : {mask_path.name}")
    print(f"  Shape       : {arr.shape}   dtype={arr.dtype}")
    print(f"  Unique vals : {unique.tolist()}")
    if arr.ndim == 3:
        print(f"  *** MULTI-CHANNEL mask detected ({arr.shape[2]} channels) ***")
        for ch in range(arr.shape[2]):
            print(f"    Channel {ch} unique: {np.unique(arr[:,:,ch]).tolist()}")
    return arr


def main(args):
    root = Path(args.data_dir)
    print(f"\n{'='*60}")
    print(f"  Dataset Inspector")
    print(f"  Root: {root.resolve()}")
    print(f"{'='*60}\n")

    # ── Top-level structure ───────────────────────────────────────────────────
    print("TOP-LEVEL CONTENTS:")
    for item in sorted(root.iterdir()):
        tag = "[DIR]" if item.is_dir() else "[FILE]"
        print(f"  {tag} {item.name}")

    print()

    # ── Check each split ──────────────────────────────────────────────────────
    for split in ["train", "val"]:
        split_dir = root / split
        if not split_dir.exists():
            print(f"\n[{split}/] NOT FOUND — skipping\n")
            continue

        print(f"\n── {split}/ ────────────────────────────────────────────")
        has_img,  img_files  = check_dir(split_dir / "images",     "images/")
        has_mask, mask_files = check_dir(split_dir / "masks",      "masks/")
        has_roof, roof_files = check_dir(split_dir / "roof_masks", "roof_masks/")
        has_road, road_files = check_dir(split_dir / "road_masks", "road_masks/")

        # Check for other possible sub-directories
        known = {"images", "masks", "roof_masks", "road_masks"}
        others = [d for d in split_dir.iterdir() if d.is_dir() and d.name not in known]
        if others:
            print(f"\n  Other subdirs found:")
            for d in others:
                files = list(d.glob("*"))
                print(f"    [{d.name}/]  {len(files)} files")

        # ── Inspect a sample geo mask ────────────────────────────────────
        if has_mask and mask_files:
            sample = mask_files[0]
            arr    = inspect_mask(sample, "geo mask")

            # Is it a multi-channel file that encodes all labels?
            if arr.ndim == 3 and arr.shape[2] >= 3:
                print("\n  *** FINDING: Your mask is RGB/multi-channel ***")
                print("  This suggests sub-task labels may be encoded as:")
                print("    Channel 0 (R) = geometry  (Building/Road/Water)")
                print("    Channel 1 (G) = roof type")
                print("    Channel 2 (B) = road material")
                print("  → You do NOT need separate roof_masks/ folders.")
                print("  → Use the multi-channel decoder below.")
            elif arr.ndim == 2:
                geo_unique = np.unique(arr).tolist()
                print(f"\n  FINDING: Single-channel geo mask. Values: {geo_unique}")
                if max(geo_unique) <= 3:
                    print("  → Standard 0=BG, 1=Building, 2=Road, 3=Water encoding")
                elif max(geo_unique) > 3:
                    print("  *** VALUES > 3 DETECTED ***")
                    print("  → Possible combined encoding (e.g. value 5 = Building+RoofType2)")
                    print("  → See combined-label decoder section below")

        if split == "train":  # only need one split for structure check
            break

    # ── Summary & recommendation ──────────────────────────────────────────────
    print(f"\n\n{'='*60}")
    print("  SUMMARY & NEXT STEPS")
    print(f"{'='*60}")

    train_masks    = list((root / "train" / "masks").glob("*")) if (root / "train" / "masks").exists() else []
    has_roof_train = (root / "train" / "roof_masks").exists()
    has_road_train = (root / "train" / "road_masks").exists()

    if train_masks:
        sample_arr = np.array(Image.open(train_masks[0]))
        is_multichannel = (sample_arr.ndim == 3)
    else:
        is_multichannel = False

    if has_roof_train and has_road_train:
        print("""
  CASE A — Separate mask directories (ideal):
  ✓ You have roof_masks/ and road_masks/
  ✓ fine_tune_95target.py will work AS-IS
  → Just run: python fine_tune_95target.py --data_dir dataset
""")
    elif is_multichannel:
        print("""
  CASE B — Multi-channel mask (all labels in one file):
  Your masks/ files have multiple channels.
  The Dataset class needs to split channels on load.

  Add this to SegmentationDataset.__getitem__() instead of the current geo_mask load:

      mask_full = np.array(Image.open(geo_path))  # shape [H, W, 3]
      geo_mask  = mask_full[:, :, 0]              # channel 0
      roof_mask = mask_full[:, :, 1]              # channel 1
      road_mask = mask_full[:, :, 2]              # channel 2

  → Tell me if this is your case and I will patch the Dataset automatically.
""")
    elif not has_roof_train and not has_road_train:
        print("""
  CASE C — Only geo masks exist (most likely):
  You only have masks/ with geometry labels (0-3).
  roof_masks/ and road_masks/ are missing entirely.

  This means your sub-task heads (Roof Type, Road Material) have
  NO ground truth labels to train against. Two options:

  OPTION 1 — Train geometry only (fast, simpler):
    Set W_ROOF = 0 and W_ROAD = 0 in fine_tune_95target.py
    Focus on improving Building/Road/Water IoU first.
    Sub-task heads stay frozen/random but don't hurt geo training.

  OPTION 2 — Generate sub-task labels from geo mask (recommended):
    Run the label_generator.py script (ask me to create it).
    It derives roof_type and road_material pseudo-labels from
    your existing shapefile attributes if available.
""")

    print("Run this script first, then share the output and I will tell you exactly what to do next.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset",
                        help="Path to your dataset root folder")
    args = parser.parse_args()
    main(args)
