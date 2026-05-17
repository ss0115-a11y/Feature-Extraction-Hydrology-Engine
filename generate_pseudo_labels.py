"""
Pseudo-Labeling Pipeline — MoPR Hackathon
=============================================
Generates high-confidence predicted masks from unlabeled satellite imagery
using the trained Multi-Head U-Net++ model. Includes a human-in-the-loop
verification step by producing side-by-side comparison images.

Usage (Google Colab):
    !python /content/workspace/generate_pseudo_labels.py

Usage (Local — update paths in CONFIGURATION section):
    python generate_pseudo_labels.py
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from multi_head_unet import MultiHeadUNetPlusPlus

# ─── CONFIGURATION ──────────────────────────────────────────────────
# Linux/Colab paths (update for local Windows if needed)
WORKSPACE_DIR   = Path("/content/workspace")
INPUT_DIR       = Path("/content/unlabeled_images")
OUTPUT_DIR      = Path("/content/pending_review")
WEIGHTS_PATH    = WORKSPACE_DIR / "best_model_national.pth"

# Confidence threshold: only accept predictions where softmax > this value.
# 0.90 = the model must be at least 90% sure about each pixel's class.
CONFIDENCE_THRESHOLD = 0.90

# Minimum percentage of confident pixels required to save a tile.
# Prevents saving near-empty masks where the model is only confident
# about background pixels.
MIN_CONFIDENT_RATIO = 0.60

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class definitions for visualization
CLASS_NAMES = {0: "Background", 1: "Building", 2: "Road", 3: "Water"}
CLASS_COLORS = {
    0: [0.2, 0.2, 0.2],      # Dark gray  — Background
    1: [1.0, 0.3, 0.3],      # Red        — Building
    2: [1.0, 0.85, 0.0],     # Yellow     — Road
    3: [0.2, 0.5, 1.0],      # Blue       — Water
    255: [1.0, 1.0, 1.0],    # White      — Uncertain (below threshold)
}
# ────────────────────────────────────────────────────────────────────

# ─── 1. IMAGE LOADING ───────────────────────────────────────────────
def load_tile(path):
    """
    Loads a GeoTIFF tile and returns:
      - image_tensor: [1, 3, H, W] float32 tensor ready for the model
      - image_rgb:    [H, W, 3] numpy array for visualization
      - profile:      rasterio profile for saving the output mask
    """
    with rasterio.open(path) as src:
        image = src.read()                          # [C, H, W]
        profile = src.profile.copy()

    image = np.transpose(image, (1, 2, 0))          # [H, W, C]
    if image.shape[2] > 3:
        image = image[:, :, :3]                     # Drop alpha/NIR bands

    # Keep a copy for visualization before normalizing
    image_rgb = image.copy()
    if image_rgb.max() > 1.0:
        image_rgb = image_rgb.astype(np.float32) / 255.0

    # Normalize to [0, 1] for model input
    image_norm = image.astype(np.float32) / 255.0

    # Convert to tensor: [1, 3, H, W]
    image_tensor = torch.from_numpy(image_norm.transpose(2, 0, 1)).unsqueeze(0)

    return image_tensor, image_rgb, profile

# ─── 2. CONFIDENCE-FILTERED INFERENCE ───────────────────────────────
def predict_with_confidence(model, image_tensor, threshold=0.90):
    """
    Runs inference and applies a confidence filter.

    Returns:
      - pred_mask:       [H, W] int64 array with class predictions.
                         Uncertain pixels are set to 255.
      - confidence_map:  [H, W] float32 array with per-pixel max softmax.
      - confident_ratio: float, fraction of pixels above the threshold.
    """
    with torch.no_grad():
        # Model returns (geo_logits, roof_logits, road_logits)
        # We only use Head 1 (geometry) for pseudo-labeling
        logits = model(image_tensor.to(DEVICE))[0]          # [1, C, H, W]
        probs = F.softmax(logits, dim=1)                    # [1, C, H, W]

    # Max confidence and predicted class per pixel
    confidence_map, pred_classes = probs.max(dim=1)         # [1, H, W]
    confidence_map = confidence_map.squeeze(0).cpu().numpy() # [H, W]
    pred_classes = pred_classes.squeeze(0).cpu().numpy()     # [H, W]

    # Apply confidence threshold: uncertain pixels → 255
    pred_mask = pred_classes.copy().astype(np.int64)
    uncertain = confidence_map < threshold
    pred_mask[uncertain] = 255

    # Calculate what percentage of pixels passed the threshold
    total_pixels = pred_mask.size
    confident_pixels = np.sum(~uncertain)
    confident_ratio = confident_pixels / total_pixels

    return pred_mask, confidence_map, confident_ratio

# ─── 3. VERIFICATION IMAGE GENERATION ───────────────────────────────
def create_verification_image(image_rgb, pred_mask, confidence_map,
                              confident_ratio, tile_name, save_path):
    """
    Creates a side-by-side verification PNG:
      Left:   Original satellite image
      Center: Predicted mask (color-coded by class, white = uncertain)
      Right:  Confidence heatmap (darker = less confident)

    This allows human reviewers to spot hallucinations at a glance.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # ── Panel 1: Original Image ──
    axes[0].imshow(np.clip(image_rgb, 0, 1))
    axes[0].set_title("Original Tile", fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # ── Panel 2: Predicted Mask (color-coded) ──
    h, w = pred_mask.shape
    mask_rgb = np.zeros((h, w, 3), dtype=np.float32)
    for cls_id, color in CLASS_COLORS.items():
        mask_rgb[pred_mask == cls_id] = color

    axes[1].imshow(mask_rgb)
    axes[1].set_title(f"Predicted Mask ({confident_ratio:.0%} confident)",
                      fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # Add legend
    legend_patches = [
        mpatches.Patch(color=CLASS_COLORS[k], label=CLASS_NAMES[k])
        for k in CLASS_NAMES
    ]
    legend_patches.append(mpatches.Patch(color=[1, 1, 1], label="Uncertain"))
    axes[1].legend(handles=legend_patches, loc='lower right',
                   fontsize=8, framealpha=0.8)

    # ── Panel 3: Confidence Heatmap ──
    im = axes[2].imshow(confidence_map, cmap='RdYlGn', vmin=0.5, vmax=1.0)
    axes[2].set_title("Confidence Heatmap", fontsize=12, fontweight='bold')
    axes[2].axis('off')
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(f"Pseudo-Label Review: {tile_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ─── 4. MASK SAVING (GeoTIFF) ───────────────────────────────────────
def save_mask_geotiff(pred_mask, profile, save_path):
    """
    Saves the predicted mask as a single-band GeoTIFF.
    Preserves the original tile's CRS and transform metadata so the
    mask can be overlaid on the original imagery in QGIS.
    """
    profile.update(
        dtype=rasterio.uint8,
        count=1,
        nodata=255
    )
    with rasterio.open(save_path, 'w', **profile) as dst:
        dst.write(pred_mask.astype(np.uint8), 1)

# ─── 5. MAIN PIPELINE ───────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  PSEUDO-LABELING PIPELINE (HUMAN-IN-THE-LOOP)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Min Confident Ratio: {MIN_CONFIDENT_RATIO}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all .tif tiles from the input directory
    tiles = sorted([f for f in INPUT_DIR.iterdir() if f.suffix == '.tif'])
    if not tiles:
        print(f"[ERROR] No .tif files found in {INPUT_DIR}")
        return

    print(f"Found {len(tiles)} unlabeled tiles in {INPUT_DIR}")

    # ── Load Model ───────────────────────────────────────────────────
    print("Loading Multi-Head U-Net++ (ResNet-101) in eval mode...")
    model = MultiHeadUNetPlusPlus(encoder_name="resnet101").to(DEVICE)

    if not WEIGHTS_PATH.exists():
        print(f"[ERROR] Weights not found: {WEIGHTS_PATH}")
        return

    ckpt = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)

    model.eval()
    print("Model loaded and set to eval() mode.\n")

    # ── Process Each Tile ────────────────────────────────────────────
    accepted = 0
    rejected = 0

    for tile_path in tqdm(tiles, desc="Generating Pseudo-Labels"):
        stem = tile_path.stem

        # Load tile
        image_tensor, image_rgb, profile = load_tile(tile_path)

        # Run confidence-filtered inference
        pred_mask, confidence_map, confident_ratio = predict_with_confidence(
            model, image_tensor, threshold=CONFIDENCE_THRESHOLD
        )

        # ── CONFIDENCE GATE ──────────────────────────────────────────
        # Only accept tiles where enough pixels pass the 90% threshold.
        # This prevents saving tiles where the model is guessing.
        if confident_ratio < MIN_CONFIDENT_RATIO:
            rejected += 1
            continue

        accepted += 1

        # ── Save Raw Mask (.tif) ─────────────────────────────────────
        mask_save_path = OUTPUT_DIR / f"{stem}_mask.tif"
        save_mask_geotiff(pred_mask, profile, mask_save_path)

        # ── Save Verification Image (.png) ───────────────────────────
        verify_save_path = OUTPUT_DIR / f"{stem}_verify.png"
        create_verification_image(
            image_rgb, pred_mask, confidence_map,
            confident_ratio, stem, verify_save_path
        )

    # ── Summary Report ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PSEUDO-LABELING SUMMARY")
    print("=" * 70)
    print(f"Total Tiles Processed:  {len(tiles)}")
    print(f"Accepted (>{CONFIDENCE_THRESHOLD:.0%} conf): {accepted}")
    print(f"Rejected (too uncertain):   {rejected}")
    print(f"Acceptance Rate:        {accepted/max(len(tiles),1):.1%}")
    print(f"Output Directory:       {OUTPUT_DIR}")
    print("=" * 70)
    print("\nNext Steps:")
    print("  1. Open the _verify.png files in the output directory.")
    print("  2. Manually spot-check for hallucinations (false roads, etc.).")
    print("  3. Delete any bad masks. Keep the good _mask.tif files.")
    print("  4. Move verified masks into dataset/train/masks/ for retraining.")

if __name__ == '__main__':
    main()
