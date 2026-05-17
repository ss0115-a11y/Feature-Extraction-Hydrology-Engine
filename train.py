"""
Golden Training Run — National Scale Multi-Head U-Net++
=========================================================
Trains the Multi-Head U-Net++ architecture on the unified PB + CG datasets.
Features:
- Multi-Head Support for Geometries, Roof Types, and Road Surfaces.
- Domain Adaptation augmentations (CLAHE, HueSaturationValue, GaussNoise).
- DiceFocalLoss for extreme class imbalance (Road/Water targeting).
- Sniper Optimizer (AdamW 1e-5 + CosineAnnealingWarmRestarts).
- VRAM Optimization (AMP + dynamic batch size).
- Checkpointing based strictly on Validation mIoU.
"""

import os
import json
import cv2
import rasterio
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss

# Import the custom Multi-Head model correctly
from multi_head_unet import MultiHeadUNetPlusPlus

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
DATASET_DIR   = BASE_DIR / "dataset"
WEIGHTS_FILE  = DATASET_DIR / "class_weights.json"
SAVE_PATH     = BASE_DIR / "best_model_national.pth"

BATCH_SIZE    = int(os.environ.get("BATCH_SIZE", 32))  # Dynamic scaling for Cloud VRAM
EPOCHS        = 50
LEARNING_RATE = 3e-4
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ────────────────────────────────────────────────────────────────────

# ─── 1. MULTI-HEAD DATASET & AUGMENTATIONS ──────────────────────────
class MultiTaskGeoDataset(Dataset):
    def __init__(self, images_dir: Path, masks_geo_dir: Path, transform=None):
        self.images_dir = images_dir
        self.masks_geo_dir = masks_geo_dir
        
        # In a full-production environment, you would point these to the respective dirs.
        # For now, we gracefully fallback if the roof/road sub-masks are missing.
        self.masks_roof_dir = DATASET_DIR / "train" / "masks_roof"
        self.masks_road_dir = DATASET_DIR / "train" / "masks_road"
        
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
            mask_geo = np.clip(mask_geo, 0, 3) # Head 1: 4 Classes
            
        # Target Fallbacks if sub-masks aren't generated yet
        if mask_roof_path.exists():
            with rasterio.open(mask_roof_path) as src:
                mask_roof = src.read(1).astype(np.int64)
        else:
            mask_roof = np.zeros((h, w), dtype=np.int64) # Head 2: 5 Classes
            
        if mask_road_path.exists():
            with rasterio.open(mask_road_path) as src:
                mask_road = src.read(1).astype(np.int64)
        else:
            mask_road = np.zeros((h, w), dtype=np.int64) # Head 3: 4 Classes
            
        if self.transform:
            augmented = self.transform(image=image, masks=[mask_geo, mask_roof, mask_road])
            image = augmented['image']
            mask_geo = augmented['masks'][0]
            mask_roof = augmented['masks'][1]
            mask_road = augmented['masks'][2]
            
        return image, mask_geo, mask_roof, mask_road

def get_training_augmentation():
    """Domain Adaptation augmentations targeting Kancha road separation."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.15, rotate_limit=45,
            border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.5
        ),
        A.CLAHE(clip_limit=(2.0, 6.0), tile_grid_size=(8, 8), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.HueSaturationValue(
            hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=20, p=0.4
        ),
        A.GridDistortion(
            num_steps=5, distort_limit=0.3,
            border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.4
        ),
        A.GaussNoise(var_limit=(10.0, 40.0), p=0.2),
        ToTensorV2(),
    ])

def get_validation_augmentation():
    return A.Compose([
        ToTensorV2(),
    ])

# ─── 2. METRICS ─────────────────────────────────────────────────────
def calculate_miou(preds, targets, num_classes):
    """Calculates mean IoU for a single head."""
    preds = torch.argmax(preds, dim=1)
    ious = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = targets == cls
        intersection = (pred_inds & target_inds).sum().item()
        union = pred_inds.sum().item() + target_inds.sum().item() - intersection
        if union == 0:
            continue
        ious.append(float(intersection) / float(max(union, 1)))
    return np.mean(ious) if ious else 0.0

# ─── 3. DICE + FOCAL COMPOUND LOSS ──────────────────────────────────
class DiceFocalLoss(nn.Module):
    def __init__(self, num_classes=4, alpha_weights=None, focal_gamma=2.0,
                 dice_weight=0.5, focal_weight=0.5):
        super().__init__()
        self.dice: nn.Module = DiceLoss(mode='multiclass', classes=list(range(num_classes)), smooth=1e-4)
        self.focal: nn.Module = FocalLoss(mode='multiclass', gamma=focal_gamma, normalized=True)
        if alpha_weights is None:
            alpha_weights = [0.1, 0.2, 0.8, 0.8]
        self.alpha = torch.tensor(alpha_weights, dtype=torch.float32)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, y_pred, y_true):
        if self.alpha.device != y_pred.device:
            self.alpha = self.alpha.to(y_pred.device)
        loss_dice = self.dice(y_pred, y_true.long())
        loss_focal = self.focal(y_pred, y_true.long())
        weight_map = self.alpha[y_true.long()]
        weighted_focal = (loss_focal * weight_map).mean()
        return (self.dice_weight * loss_dice) + (self.focal_weight * weighted_focal)

# ─── 4. TRAINING PIPELINE ───────────────────────────────────────────
def main():
    print("=" * 70)
    print("  GOLDEN RUN: DOMAIN ADAPT + SNIPER + DICEFOCAL")
    print("=" * 70)
    print(f"Device: {DEVICE} | Batch: {BATCH_SIZE} | Epochs: {EPOCHS} | AMP: ON")

    train_dir = DATASET_DIR / "train"
    val_dir   = DATASET_DIR / "val"

    train_dataset = MultiTaskGeoDataset(train_dir / "images", train_dir / "masks", transform=get_training_augmentation())
    val_dataset   = MultiTaskGeoDataset(val_dir / "images", val_dir / "masks", transform=get_validation_augmentation())

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train: {len(train_dataset)} tiles | Val: {len(val_dataset)} tiles")

    print("Initializing Multi-Head U-Net++ (ResNet-101)...")
    model = MultiHeadUNetPlusPlus(encoder_name="resnet101").to(DEVICE)

    # DiceFocalLoss per head (3x penalty for Road/Water via alpha)
    criterion_geo: nn.Module  = DiceFocalLoss(num_classes=4, alpha_weights=[0.1, 0.2, 0.8, 0.8])
    criterion_roof: nn.Module = DiceFocalLoss(num_classes=5, alpha_weights=[0.05, 0.5, 0.5, 0.5, 0.5])
    criterion_road: nn.Module = DiceFocalLoss(num_classes=4, alpha_weights=[0.05, 0.5, 0.5, 0.5])

    def compute_multitask_loss(preds, targets):
        return criterion_geo(preds[0], targets[0]) + criterion_roof(preds[1], targets[1]) + criterion_road(preds[2], targets[2])

    # Sniper Optimizer: surgical fine-tuning
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-7)
    
    scaler: GradScaler = GradScaler() if DEVICE.type == 'cuda' else None

    best_val_miou_geo = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        print("-" * 40)
        
        # ─── TRAIN ───
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc="Training", leave=False)
        
        for images, m_geo, m_roof, m_road in pbar:
            images = images.to(DEVICE)
            targets = (m_geo.to(DEVICE), m_roof.to(DEVICE), m_road.to(DEVICE))
            
            optimizer.zero_grad()
            
            if DEVICE.type == 'cuda':
                with autocast():
                    preds = model(images)
                    loss = compute_multitask_loss(preds, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = model(images)
                loss = compute_multitask_loss(preds, targets)
                loss.backward()
                optimizer.step()
                
            train_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': loss.item()})
            
        epoch_train_loss = train_loss / len(train_loader.dataset)
        
        # ─── VALIDATION ───
        model.eval()
        val_loss = 0.0
        val_mious_geo = []
        
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc="Validating", leave=False)
            for images, m_geo, m_roof, m_road in pbar_val:
                images = images.to(DEVICE)
                targets = (m_geo.to(DEVICE), m_roof.to(DEVICE), m_road.to(DEVICE))
                
                with autocast(enabled=(DEVICE.type == 'cuda')):
                    preds = model(images)
                    loss = compute_multitask_loss(preds, targets)
                
                val_loss += loss.item() * images.size(0)
                
                # We primarily track Geometry mIoU for our core 95% metric
                miou_geo = calculate_miou(preds[0], targets[0], num_classes=4)
                val_mious_geo.append(miou_geo)
                
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_miou_geo = np.mean(val_mious_geo)
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Geo mIoU: {epoch_val_miou_geo:.4f}")
        
        scheduler.step(epoch - 1)
        
        # Save Best Model Based on mIoU
        if epoch_val_miou_geo > best_val_miou_geo:
            best_val_miou_geo = epoch_val_miou_geo
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_miou': best_val_miou_geo,
            }, SAVE_PATH)
            print(f">>> New Best Model Checkpoint Saved! (Geo mIoU: {best_val_miou_geo:.4f})")

    print(f"\nTraining complete! Best Primary Validation mIoU: {best_val_miou_geo:.4f}")
    print(f"Golden weights saved to: {SAVE_PATH}")

if __name__ == '__main__':
    main()
