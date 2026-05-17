"""
MoPR Hackathon — Cloud Master Training Script (Colab A100/T4)
==============================================================
Multi-Head U-Net++ | Domain Adaptation | Sniper Optimizer | DiceFocalLoss
Target: 95% Global Accuracy | Road IoU > 0.60 | Water IoU > 0.65

Usage (Google Colab):
    !python /content/workspace/train_colab_master.py

Usage (Local with reduced batch):
    BATCH_SIZE=4 python train_colab_master.py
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

from multi_head_unet import MultiHeadUNetPlusPlus

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR      = Path("/content/workspace")
DATASET_DIR   = BASE_DIR / "dataset"
WEIGHTS_FILE  = DATASET_DIR / "class_weights.json"
LOAD_PATH     = BASE_DIR / "best_model_national.pth"
SAVE_PATH     = Path("/content/drive/MyDrive/Mopr_Hackathon/best_model_95_target.pth")

BATCH_SIZE    = 32
NUM_WORKERS   = 2
EPOCHS        = 50
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ────────────────────────────────────────────────────────────────────

# ─── 1. MULTI-TASK DATASET ──────────────────────────────────────────
class MultiTaskGeoDataset(Dataset):
    def __init__(self, images_dir: Path, masks_geo_dir: Path, transform=None):
        self.images_dir = images_dir
        self.masks_geo_dir = masks_geo_dir
        self.masks_roof_dir = masks_geo_dir.parent / "masks_roof"
        self.masks_road_dir = masks_geo_dir.parent / "masks_road"
        self.transform = transform
        self.images = [f for f in sorted(os.listdir(images_dir)) if f.endswith('.tif')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        stem = img_name.replace(".tif", "")

        with rasterio.open(self.images_dir / img_name) as src:
            image = src.read()
            image = np.transpose(image, (1, 2, 0))
            if image.shape[2] > 3:
                image = image[:, :, :3]
            image = image.astype(np.float32) / 255.0
            h, w = image.shape[:2]

        with rasterio.open(self.masks_geo_dir / f"{stem}_mask.tif") as src:
            mask_geo = src.read(1).astype(np.int64)
            mask_geo = np.clip(mask_geo, 0, 3)

        roof_path = self.masks_roof_dir / f"{stem}_roof_mask.tif"
        mask_roof = np.zeros((h, w), dtype=np.int64)
        if roof_path.exists():
            with rasterio.open(roof_path) as src:
                mask_roof = src.read(1).astype(np.int64)

        road_path = self.masks_road_dir / f"{stem}_road_mask.tif"
        mask_road = np.zeros((h, w), dtype=np.int64)
        if road_path.exists():
            with rasterio.open(road_path) as src:
                mask_road = src.read(1).astype(np.int64)

        if self.transform:
            augmented = self.transform(image=image, masks=[mask_geo, mask_roof, mask_road])
            image = augmented['image']
            mask_geo = augmented['masks'][0]
            mask_roof = augmented['masks'][1]
            mask_road = augmented['masks'][2]

        return image, mask_geo, mask_roof, mask_road

# ─── 2. DOMAIN ADAPTATION AUGMENTATION PIPELINE ─────────────────────
def get_training_augmentation():
    """
    Aggressively targets Kancha road visual similarity and PB/CG terrain
    differences. CLAHE forces road boundary micro-contrast to pop.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.15, rotate_limit=45,
            border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.5
        ),
        # CLAHE: forces micro-contrast at Kancha road boundary edges
        A.CLAHE(clip_limit=(2.0, 6.0), tile_grid_size=(8, 8), p=0.5),
        # Exposure shift between PB (bright soil) and CG (dark soil)
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        # Color gamut shift for different times of day and seasons
        A.HueSaturationValue(
            hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=20, p=0.4
        ),
        # Irregular road and water body shape warping
        A.GridDistortion(
            num_steps=5, distort_limit=0.3,
            border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.4
        ),
        # Sensor noise variation across drone flights
        A.GaussNoise(var_limit=(10.0, 40.0), p=0.2),
        ToTensorV2(),
    ])

def get_validation_augmentation():
    return A.Compose([
        ToTensorV2(),
    ])

# ─── 3. DICE + FOCAL COMPOUND LOSS ──────────────────────────────────
class DiceFocalLoss(nn.Module):
    """
    Combined Dice + Focal Loss for extreme class imbalance.
    Dice directly optimizes IoU. Focal down-weights easy Background pixels
    and forces the model to focus on Road/Water boundaries.
    """
    def __init__(self, num_classes=4, alpha_weights=None, focal_gamma=2.0,
                 dice_weight=0.5, focal_weight=0.5):
        super().__init__()
        self.dice: nn.Module = DiceLoss(
            mode='multiclass',
            classes=list(range(num_classes)),
            smooth=1e-4
        )
        self.focal: nn.Module = FocalLoss(
            mode='multiclass',
            gamma=focal_gamma,
            normalized=True
        )
        if alpha_weights is None:
            alpha_weights = [0.1, 0.2, 0.8, 0.8]
        self.alpha = torch.tensor(alpha_weights, dtype=torch.float32)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, y_pred, y_true):
        if self.alpha.device != y_pred.device:
            self.alpha = self.alpha.to(y_pred.device)
        loss_dice  = self.dice(y_pred, y_true.long())
        loss_focal = self.focal(y_pred, y_true.long())
        weight_map = self.alpha[y_true.long()]
        weighted_focal = (loss_focal * weight_map).mean()
        return (self.dice_weight * loss_dice) + (self.focal_weight * weighted_focal)

# ─── 4. METRICS ─────────────────────────────────────────────────────
def calculate_miou(preds, targets, num_classes):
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

# ─── 5. TRAINING PIPELINE ───────────────────────────────────────────
def main():
    print("=" * 70)
    print("  FINAL GOLDEN RUN: DOMAIN ADAPT + SNIPER + DICEFOCAL")
    print("=" * 70)
    print(f"Device: {DEVICE} | Batch: {BATCH_SIZE} | Epochs: {EPOCHS} | AMP: ON")

    # Ensure Google Drive save directory exists
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_dir = DATASET_DIR / "train"
    val_dir   = DATASET_DIR / "val"

    train_dataset = MultiTaskGeoDataset(
        train_dir / "images", train_dir / "masks",
        transform=get_training_augmentation()
    )
    val_dataset = MultiTaskGeoDataset(
        val_dir / "images", val_dir / "masks",
        transform=get_validation_augmentation()
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    print(f"Train: {len(train_dataset)} tiles | Val: {len(val_dataset)} tiles")

    # ── MODEL ────────────────────────────────────────────────────────
    print("Loading Multi-Head U-Net++ (ResNet-101)...")
    model = MultiHeadUNetPlusPlus(encoder_name="resnet101").to(DEVICE)

    if LOAD_PATH.exists():
        print(f"Restoring base weights: {LOAD_PATH.name}")
        ckpt = torch.load(LOAD_PATH, map_location=DEVICE, weights_only=False)
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
    else:
        print("[WARN] No base weights found, training from scratch.")

    # ── DICE + FOCAL LOSS (per head) ─────────────────────────────────
    criterion_geo: nn.Module  = DiceFocalLoss(num_classes=4, alpha_weights=[0.1, 0.2, 0.8, 0.8])
    criterion_roof: nn.Module = DiceFocalLoss(num_classes=5, alpha_weights=[0.05, 0.5, 0.5, 0.5, 0.5])
    criterion_road: nn.Module = DiceFocalLoss(num_classes=4, alpha_weights=[0.05, 0.5, 0.5, 0.5])

    def compute_multitask_loss(preds, targets):
        return (
            criterion_geo(preds[0], targets[0])
            + criterion_roof(preds[1], targets[1])
            + criterion_road(preds[2], targets[2])
        )

    # ── SNIPER OPTIMIZER (lr=1e-5 to protect existing weights) ───────
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=5e-4)

    # ── COSINE ANNEALING WITH WARM RESTARTS ──────────────────────────
    # Cycle 1: epochs 1-5   (fast exploration)
    # Cycle 2: epochs 6-15  (deeper convergence)
    # Cycle 3: epochs 16-35 (final precision tuning)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-7
    )

    scaler: GradScaler = GradScaler() if DEVICE.type == 'cuda' else None
    best_val_miou = 0.0

    for epoch in range(1, EPOCHS + 1):
        lr_now = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch}/{EPOCHS} | LR: {lr_now:.2e}")
        print("-" * 40)

        # ── TRAIN ────────────────────────────────────────────────────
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
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        epoch_train_loss = train_loss / len(train_loader.dataset)

        # ── VALIDATE ─────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        val_mious = []

        with torch.no_grad():
            for images, m_geo, m_roof, m_road in tqdm(val_loader, desc="Validating", leave=False):
                images = images.to(DEVICE)
                targets = (m_geo.to(DEVICE), m_roof.to(DEVICE), m_road.to(DEVICE))

                with autocast(enabled=(DEVICE.type == 'cuda')):
                    preds = model(images)
                    loss = compute_multitask_loss(preds, targets)

                val_loss += loss.item() * images.size(0)
                val_mious.append(calculate_miou(preds[0], targets[0], num_classes=4))

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_miou = np.mean(val_mious)

        print(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Geo mIoU: {epoch_val_miou:.4f}")

        # CosineAnnealingWarmRestarts is epoch-based, not metric-based
        scheduler.step(epoch - 1)

        if epoch_val_miou > best_val_miou:
            best_val_miou = epoch_val_miou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_miou': best_val_miou,
            }, SAVE_PATH)
            print(f">>> BEST MODEL SAVED (mIoU: {best_val_miou:.4f})")

    print(f"\nTraining Complete. Best Val mIoU: {best_val_miou:.4f}")
    print(f"Final weights saved to: {SAVE_PATH}")

if __name__ == '__main__':
    main()
