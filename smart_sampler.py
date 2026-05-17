"""
smart_sampler.py
----------------
Scans your dataset/train/ masks and builds a WeightedRandomSampler that
oversamples tiles containing Roads and Water — the two classes killing your mIoU.

Usage (standalone — run once to generate weights cache):
    python smart_sampler.py --mask_dir dataset/train/masks --output tile_weights.npy

Then in your training loop, pass the returned sampler to DataLoader.
"""

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import WeightedRandomSampler
import torch

# ── Class IDs matching your mask generation ──────────────────────────────────
CLASS_BACKGROUND = 0
CLASS_BUILDING   = 1
CLASS_ROAD       = 2
CLASS_WATER      = 3

# ── Boost multipliers: how much to oversample each class ─────────────────────
# Roads are the weakest (IoU 0.30), so they get the highest boost.
BOOST = {
    CLASS_ROAD:     6.0,   # 6× oversample — roads are rare + thin
    CLASS_WATER:    3.5,   # 3.5× oversample — water moderate
    CLASS_BUILDING: 1.5,   # slight boost
    CLASS_BACKGROUND: 1.0, # baseline
}


def compute_tile_weight(mask_path: Path) -> float:
    """Return a sampling weight for a single mask tile."""
    mask = np.array(Image.open(mask_path))
    total_pixels = mask.size
    if total_pixels == 0:
        return 1.0

    weight = 1.0
    for cls_id, boost in BOOST.items():
        pixel_fraction = np.sum(mask == cls_id) / total_pixels
        if pixel_fraction > 0.01:          # tile has >1% of this class
            weight = max(weight, boost * (1 + pixel_fraction * 10))
    return weight


def build_sampler(mask_dir: str, output_path: str = None):
    """
    Scans all masks in mask_dir, computes per-tile weights,
    returns (file_list, WeightedRandomSampler).
    """
    mask_dir = Path(mask_dir)
    mask_files = sorted(list(mask_dir.glob("*.png")) + list(mask_dir.glob("*.tif")))

    if not mask_files:
        raise FileNotFoundError(f"No mask files found in {mask_dir}")

    print(f"[SmartSampler] Scanning {len(mask_files)} tiles...")
    weights = []
    stats = {cls: 0 for cls in BOOST}

    for mf in mask_files:
        mask = np.array(Image.open(mf))
        for cls_id in BOOST:
            if np.any(mask == cls_id):
                stats[cls_id] += 1
        weights.append(compute_tile_weight(mf))

    weights = np.array(weights, dtype=np.float32)
    weights = weights / weights.sum()  # normalize

    if output_path:
        np.save(output_path, weights)
        print(f"[SmartSampler] Weights saved → {output_path}")

    # Print class coverage stats
    print("\n── Tile Coverage Stats ──────────────────────────────────")
    class_names = {0: "Background", 1: "Building", 2: "Road", 3: "Water"}
    for cls_id, count in stats.items():
        pct = count / len(mask_files) * 100
        print(f"  {class_names[cls_id]:<12}: {count:>5} tiles ({pct:5.1f}%)")
    print(f"\n  Weight range: {weights.min():.4f} – {weights.max():.4f}")
    print("─────────────────────────────────────────────────────────\n")

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(weights),
        replacement=True,
    )
    return mask_files, sampler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask_dir", default="dataset/train/masks")
    parser.add_argument("--output",   default="tile_weights.npy")
    args = parser.parse_args()
    build_sampler(args.mask_dir, args.output)
