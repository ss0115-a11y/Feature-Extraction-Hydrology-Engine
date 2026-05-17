"""
Semantic Segmentation Inference Pipeline — MoPR Geospatial Intelligence
======================================================================
Loads the trained U-Net++ model (best_model.pth) and runs inference
on a set of validation tiles. Generates both raw predicted masks and
color-mapped PNGs for visual inspection.

Class Colors:
  0 = Background -> Black  [0, 0, 0]
  1 = Building   -> Red    [255, 0, 0]
  2 = Road       -> Yellow [255, 255, 0]
  3 = Water      -> Blue   [0, 0, 255]
"""

import os
import torch
import numpy as np
import rasterio
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
from tqdm import tqdm
import segmentation_models_pytorch as smp

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
DATASET_DIR   = BASE_DIR / "dataset"
VAL_IMG_DIR   = DATASET_DIR / "val" / "images"
PRED_DIR      = BASE_DIR / "predictions"
MODEL_PATH    = BASE_DIR / "best_model.pth"

NUM_CLASSES   = 4
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# RGB Color Mapping for Visualization
COLOR_MAP = {
    0: [0, 0, 0],         # Background: Black
    1: [255, 0, 0],       # Building: Red
    2: [255, 255, 0],     # Road: Yellow
    3: [0, 0, 255]        # Water: Blue
}
# ────────────────────────────────────────────────────────────────────

def get_inference_augmentation():
    """Only tensor conversion is needed for inference."""
    return A.Compose([
        ToTensorV2(),
    ])

def colorize_mask(mask_arr):
    """Converts a [H, W] class index array into a [H, W, 3] RGB image."""
    color_mask = np.zeros((mask_arr.shape[0], mask_arr.shape[1], 3), dtype=np.uint8)
    for class_id, color in COLOR_MAP.items():
        color_mask[mask_arr == class_id] = color
    return color_mask

def main():
    print("=" * 60)
    print("  PHASE 3: U-NET++ INFERENCE & VISUALIZATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print(f"ERROR: Trained model '{MODEL_PATH.name}' not found.")
        print("Please wait for train.py to finish at least one successful epoch.")
        return

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading U-Net++ (ResNet-101) from {MODEL_PATH.name} onto {DEVICE}...")

    # Initialize model architectural identical to training
    model = smp.UnetPlusPlus(
        encoder_name="resnet101",        
        encoder_weights=None, # Loading our own weights     
        in_channels=3,                  
        classes=NUM_CLASSES,                      
    ).to(DEVICE)
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    transform = get_inference_augmentation()
    
    # Grab a random sample of 20 validation images to predict (or do all if you prefer)
    images = sorted([f for f in os.listdir(VAL_IMG_DIR) if f.endswith(".tif")])
    # For quick visual inspection, let's just do the first 50
    images = list(images)[:50]
    
    print(f"\nGenerating predictions for {len(images)} validation tiles...")

    with torch.no_grad():
        for img_name in tqdm(images, desc="Predicting"):
            img_path = VAL_IMG_DIR / img_name
            
            # Read image
            with rasterio.open(img_path) as src:
                image = src.read()
                image = np.transpose(image, (1, 2, 0)) # [H, W, C]
                if image.shape[2] > 3:
                    image = image[:, :, :3]
                meta = src.meta.copy()
            
            # Save original image for side-by-side comparison
            # We scale it down from 16-bit to 8-bit if necessary for cv2 writing
            image_vis = (image / image.max() * 255).astype(np.uint8)
            cv2.imwrite(str(PRED_DIR / f"{img_name.replace('.tif', '_orig.png')}"), cv2.cvtColor(image_vis, cv2.COLOR_RGB2BGR))

            # Normalize for model
            image_tensor = image.astype(np.float32) / 255.0
            
            # Apply augmentation (ToTensor)
            augmented = transform(image=image_tensor)
            input_tensor = augmented['image'].unsqueeze(0).to(DEVICE) # [1, C, H, W]
            
            # Forward pass
            logits = model(input_tensor) # [1, NUM_CLASSES, H, W]
            
            # Argmax to get class indices
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8) # [H, W]
            
            # Save Raw Mask as GeoTIFF (CRS preserved)
            meta.update(count=1, dtype='uint8')
            pred_tif_path = PRED_DIR / f"{img_name.replace('.tif', '_pred.tif')}"
            with rasterio.open(pred_tif_path, 'w', **meta) as dst:
                dst.write(pred_mask, 1)
                
            # Save Colorized Mask as PNG
            color_mask = colorize_mask(pred_mask)
            pred_png_path = PRED_DIR / f"{img_name.replace('.tif', '_pred_color.png')}"
            cv2.imwrite(str(pred_png_path), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))

    print("\nInference complete!")
    print(f"Check the '{PRED_DIR.name}/' folder for original images, raw masks, and colored overlays.")

if __name__ == '__main__':
    main()
