"""
National Model Evaluation Script (with Test-Time Augmentation)
================================================================
Loads the `best_model_national.pth` and evaluates its performance over the
20% validation split for the MoPR Hackathon.

TTA via the `ttach` library applies D4 transforms (flips + 90° rotations)
and averages predictions for a free accuracy boost.

Calculates:
- Mean IoU (mIoU) and F1-Scores for Buildings, Roads, Water.
- Multi-Head Top-1 accuracies for Roof Types and Road Materials.
- Final Global Pixel Accuracy.
"""

import os
import rasterio
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import ttach as tta

from multi_head_unet import MultiHeadUNetPlusPlus

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
DATASET_DIR   = BASE_DIR / "dataset"
WEIGHTS_PATH  = BASE_DIR / "best_model_national.pth"
VAL_DIR       = DATASET_DIR / "val"
BATCH_SIZE    = 2
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES_GEO = {0: "Background", 1: "Building", 2: "Road", 3: "Water Body"}
NUM_CLASSES_GEO = 4
NUM_CLASSES_ROOF = 5
NUM_CLASSES_ROAD = 4
# ────────────────────────────────────────────────────────────────────

# ─── 1. DATASET ─────────────────────────────────────────────────────
class MultiTaskGeoDataset(Dataset):
    def __init__(self, images_dir: Path, masks_geo_dir: Path, transform=None):
        self.images_dir = images_dir
        self.masks_geo_dir = masks_geo_dir
        
        self.masks_roof_dir = VAL_DIR / "masks_roof"
        self.masks_road_dir = VAL_DIR / "masks_road"
        
        self.transform = transform
        self.images = [f for f in sorted(os.listdir(images_dir)) if f.endswith('.tif')]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        stem = img_name.replace(".tif", "")
        
        img_path = self.images_dir / img_name
        mask_geo_path = self.masks_geo_dir / f"{stem}_mask.tif"
        
        mask_roof_path = self.masks_roof_dir / f"{stem}_roof_mask.tif"
        mask_road_path = self.masks_road_dir / f"{stem}_road_mask.tif"
        
        with rasterio.open(img_path) as src:
            image = src.read()
            image = np.transpose(image, (1, 2, 0)) # [H, W, C]
            if image.shape[2] > 3:
                image = image[:, :, :3]
            image = image.astype(np.float32) / 255.0
            h, w = image.shape[:2]
            
        with rasterio.open(mask_geo_path) as src:
            mask_geo = src.read(1).astype(np.int64)
            mask_geo = np.clip(mask_geo, 0, 3)
            
        if mask_roof_path.exists():
            with rasterio.open(mask_roof_path) as src:
                mask_roof = src.read(1).astype(np.int64)
        else:
            mask_roof = np.zeros((h, w), dtype=np.int64)
            
        if mask_road_path.exists():
            with rasterio.open(mask_road_path) as src:
                mask_road = src.read(1).astype(np.int64)
        else:
            mask_road = np.zeros((h, w), dtype=np.int64)
            
        if self.transform:
            augmented = self.transform(image=image, masks=[mask_geo, mask_roof, mask_road])
            image = augmented['image']
            mask_geo = augmented['masks'][0]
            mask_roof = augmented['masks'][1]
            mask_road = augmented['masks'][2]
            
        return image, mask_geo, mask_roof, mask_road

def get_validation_augmentation():
    return A.Compose([
        ToTensorV2(),
    ])

# ─── 2. METRICS EXECUTOR ─────────────────────────────────────────────
class MetricTracker:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, preds, targets):
        preds = preds.flatten()
        targets = targets.flatten()
        
        valid_idx = (targets >= 0) & (targets < self.num_classes)
        preds = preds[valid_idx]
        targets = targets[valid_idx]
        
        bincount = np.bincount(
            self.num_classes * targets + preds,
            minlength=self.num_classes ** 2
        )
        self.confusion_matrix += bincount.reshape((self.num_classes, self.num_classes))

    def get_metrics(self):
        diag = np.diag(self.confusion_matrix)
        row_sum = self.confusion_matrix.sum(axis=1)
        col_sum = self.confusion_matrix.sum(axis=0)

        ious = diag / (row_sum + col_sum - diag + 1e-10)
        precisions = diag / (col_sum + 1e-10)
        recalls = diag / (row_sum + 1e-10)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        
        pixel_accuracy = np.sum(diag) / (np.sum(self.confusion_matrix) + 1e-10)

        invalid_classes = row_sum == 0
        ious = np.array(ious, dtype=np.float32)
        f1_scores = np.array(f1_scores, dtype=np.float32)
        ious[invalid_classes] = np.nan
        f1_scores[invalid_classes] = np.nan

        return {
            'ious': ious,
            'f1_scores': f1_scores,
            'miou': np.nanmean(ious),
            'pixel_accuracy': pixel_accuracy,
            'present_classes': ~invalid_classes
        }

# ─── 3. EVALUATION PIPELINE ─────────────────────────────────────────
def main():
    print("=" * 75)
    print("  NATIONAL MODEL EVALUATION (MoPR HACKATHON)")
    print("=" * 75)
    
    if not WEIGHTS_PATH.exists():
        print(f"Error: Weights not found at {WEIGHTS_PATH}")
        return
        
    print(f"Device: {DEVICE}")
    print("Loading Validation Split...")
    val_dataset = MultiTaskGeoDataset(VAL_DIR / "images", VAL_DIR / "masks", transform=get_validation_augmentation())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Total Evaluation Tiles: {len(val_dataset)}")

    print("Booting Multi-Head U-Net++ (ResNet-101)...")
    model = MultiHeadUNetPlusPlus(encoder_name="resnet101").to(DEVICE)
    
    print(f"Injecting Weights: {WEIGHTS_PATH.name}")
    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"(Model Checkpoint Restored | Recorded mIoU: {checkpoint.get('val_miou', 'N/A'):.4f})")
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    # ── BASE MODEL INFERENCE (TTA Disabled for 6GB VRAM) ──────────────
    print("TTA Disabled: Running base model inference to prevent CUDA OOM")

    tracker_geo = MetricTracker(NUM_CLASSES_GEO)
    tracker_roof = MetricTracker(NUM_CLASSES_ROOF)
    tracker_road = MetricTracker(NUM_CLASSES_ROAD)

    print("\nExecuting Complete Inference Pass...")
    with torch.no_grad():
        for images, m_geo, m_roof, m_road in tqdm(val_loader, desc="Validating", leave=False):
            images = images.to(DEVICE)
            
            # Pull ALL three heads directly from the base model in one single pass!
            logits_geo, logits_roof, logits_road = model(images)
            
            preds_geo = torch.argmax(logits_geo, dim=1).cpu().numpy()
            preds_roof = torch.argmax(logits_roof, dim=1).cpu().numpy()
            preds_road = torch.argmax(logits_road, dim=1).cpu().numpy()
            
            tracker_geo.update(preds_geo, m_geo.numpy())
            tracker_roof.update(preds_roof, m_roof.numpy())
            tracker_road.update(preds_road, m_road.numpy())
            
    # <--- NOTICE HOW THIS IS MOVED TO THE LEFT!
    # --- GEOMETRY HEAD METRICS ---
    print("\n" + "=" * 75)
    print("  HEAD 1: GEOMETRY FOOTPRINTS (Buildings, Roads, Water)")
    print("=" * 75)
    geo_metrics = tracker_geo.get_metrics()
    
    print(f"{'Class Name':<25} | {'IoU':<10} | {'F1-Score':<10}")
    print("-" * 55)
    
    for i in range(1, NUM_CLASSES_GEO): # Exclude Background
        present = geo_metrics['present_classes'][i]
        iou_val = float(geo_metrics['ious'][i])
        f1_val = float(geo_metrics['f1_scores'][i])
        iou = f"{iou_val:.4f}" if present else "N/A"
        f1 = f"{f1_val:.4f}" if present else "N/A"
        print(f"{CLASS_NAMES_GEO[i]:<25} | {iou:<10} | {f1:<10}")
        
    print("-" * 55)
    print(f"{'Mean IoU (Calculated)':<25} | {geo_metrics['miou']:.4f}")

    # --- MULTI-HEAD HEAD METRICS ---
    roof_metrics = tracker_roof.get_metrics()
    road_metrics = tracker_road.get_metrics()
    
    print("\n" + "=" * 75)
    print("  MULTI-HEAD CLASSIFICATION SUB-TASKS")
    print("=" * 75)
    print(f"Head 2: Roof Type Accuracy (5 Classes)     : {roof_metrics['pixel_accuracy'] * 100:.2f}%")
    print(f"Head 3: Road Material Accuracy (4 Classes) : {road_metrics['pixel_accuracy'] * 100:.2f}%")
    
    print("\n" + "=" * 75)
    print(f"  FINAL GLOBAL PIXEL ACCURACY: {geo_metrics['pixel_accuracy'] * 100:.2f}%")
    print("=" * 75 + "\n")

if __name__ == '__main__':
    main()
