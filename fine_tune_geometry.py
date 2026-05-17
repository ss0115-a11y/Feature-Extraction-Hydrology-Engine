"""
fine_tune_geometry.py — MoPR Hackathon (FINAL BULLETPROOF VERSION)
========================================
Geometry-only fine-tuning for Multi-Head U-Net++.
"""

import os
import sys
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import rasterio
from pathlib import Path
from tqdm import tqdm
import json
import random

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    print("[WARN] albumentations not installed — falling back to basic augmentations")

# ─── 1. ROBUST PATH DISCOVERY (KAGGLE SAFE) ─────────────────────────────────
def find_kaggle_path(file_name, search_root="/kaggle/input"):
    """Search for a file in Kaggle inputs using common paths first."""
    common_subdirs = [
        "",
        "mopr-hackathon/",
        "mopr-hackathon/mopr_hackathon/",
        "datasets/suryadityanair/mopr-hackathon/mopr_hackathon/",
        "datasets/suryadityanair/mopr-hackathon/mopr_hackathon/multi_head_unet/",
        "datasets/suryadityanair/mopr-hackathon/mopr_hackathon/dataset/dataset/"
    ]
    for subdir in common_subdirs:
        p = Path(search_root) / subdir / file_name
        if p.exists():
            return p
            
    print(f"  [?] Scanning {search_root} for {file_name} (this might take a second)...")
    for p in Path(search_root).rglob(file_name):
        return p
    return None

def find_dataset_dir():
    weights_json = find_kaggle_path("class_weights.json")
    if weights_json: return weights_json.parent
    train_dir = find_kaggle_path("train")
    if train_dir and train_dir.is_dir(): return train_dir.parent
    return Path("/kaggle/input/dataset/dataset")

DATASET_DIR  = find_dataset_dir()
WEIGHTS_PATH = find_kaggle_path("best_model_national.pth") or Path("best_model_national.pth")
OUTPUT_PATH  = Path("/kaggle/working/best_model_geometry_v2.pth")

print(f"  [i] Dataset Dir: {DATASET_DIR}")
print(f"  [i] Weights Path: {WEIGHTS_PATH}")

# Copy the model architecture file to the working directory natively
unet_source = find_kaggle_path("multi_head_unet.py")
unet_dest   = Path("/kaggle/working/multi_head_unet.py")

if unet_source and unet_source.exists():
    if not unet_dest.exists() or unet_dest.stat().st_size != unet_source.stat().st_size:
        shutil.copy2(unet_source, unet_dest)
        print(f"  [✓] Copied {unet_source.name} to /kaggle/working")
else:
    print("  [!] multi_head_unet.py NOT FOUND in /kaggle/input")

# Tell Python to look in the working directory for imports
if "/kaggle/working" not in sys.path:
    sys.path.insert(0, "/kaggle/working")

try:
    from multi_head_unet import MultiHeadUNetPlusPlus
except ImportError:
    print("  [!] Failed to import from /kaggle/working. Trying source parent dir...")
    if unet_source and str(unet_source.parent) not in sys.path:
        sys.path.insert(0, str(unet_source.parent))
        from multi_head_unet import MultiHeadUNetPlusPlus
    else:
        raise ImportError("Could not find or import multi_head_unet.py anywhere!")

# ─── 2. CONFIGURATION ────────────────────────────────────────────────────────
W_GEO  = 1.0   
W_ROOF = 0.0   
W_ROAD = 0.0   

BATCH_SIZE     = 4       # FIXED: Lowered to 4 to prevent Out Of Memory (OOM) silent crashes
NUM_EPOCHS     = 30
LR_MAX         = 3e-4    
NUM_WORKERS    = 0       # FIXED: ZERO WORKERS PREVENTS DATALOADER DEADLOCKS
ENCODER_NAME   = "resnet101"
EARLY_STOP_PATIENCE = 7  

ROAD_OVERSAMPLE  = 2.0
WATER_OVERSAMPLE = 3.0
FOCAL_GAMMA = 2.0

_class_weights_path = DATASET_DIR / "class_weights.json"
if _class_weights_path.exists():
    with open(_class_weights_path) as _f:
        _cw = json.load(_f)
    CE_CLASS_WEIGHTS = torch.tensor(
        [_cw["weights"][str(i)] for i in range(4)], dtype=torch.float32
    )
    print(f"Loaded class weights from {_class_weights_path.name}: {CE_CLASS_WEIGHTS.tolist()}")
else:
    CE_CLASS_WEIGHTS = torch.tensor([0.03, 0.62, 2.64, 4.42], dtype=torch.float32)
    print(f"Using default class weights: {CE_CLASS_WEIGHTS.tolist()}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"  

# ─── 3. LOSS FUNCTIONS ───────────────────────────────────────────────────────
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)            
        valid = (targets != self.ignore_index)       
        targets_valid = targets.clone()
        targets_valid[~valid] = 0                   
        one_hot = F.one_hot(targets_valid, num_classes).permute(0, 3, 1, 2).float()
        valid_4d = valid.unsqueeze(1).float()
        probs   = probs  * valid_4d
        one_hot = one_hot * valid_4d
        dice_per_class = []
        for c in range(num_classes):
            p = probs[:, c].reshape(-1)
            g = one_hot[:, c].reshape(-1)
            intersection = (p * g).sum()
            dice = (2 * intersection + self.smooth) / (p.sum() + g.sum() + self.smooth)
            dice_per_class.append(1.0 - dice)       
        return torch.stack(dice_per_class).mean()

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, ignore_index=255):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits, targets,
            weight=self.weight.to(logits.device) if self.weight is not None else None,
            ignore_index=self.ignore_index,
            reduction='none'
        )                                           
        with torch.no_grad():
            probs = F.softmax(logits, dim=1)
            p_t = probs.gather(1, targets.clamp(0).unsqueeze(1)).squeeze(1)
            p_t = torch.where(targets != self.ignore_index, p_t, torch.ones_like(p_t))
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = focal_weight * ce
        valid = (targets != self.ignore_index)
        return loss[valid].mean() if valid.any() else loss.mean()

class CombinedGeometryLoss(nn.Module):
    def __init__(self, alpha=0.5, focal_gamma=2.0, ce_weights=None, ignore_index=255):
        super().__init__()
        self.alpha = alpha
        self.dice  = DiceLoss(ignore_index=ignore_index)
        self.focal = FocalLoss(gamma=focal_gamma, weight=ce_weights, ignore_index=ignore_index)

    def forward(self, logits, targets):
        d = self.dice(logits, targets)
        f = self.focal(logits, targets)
        return self.alpha * d + (1.0 - self.alpha) * f

# ─── 4. ALBUMENTATIONS TRANSFORMS (SAFE VERSION) ────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_train_transforms(img_size: int = 512):
    if not HAS_ALBUMENTATIONS: return None
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Transpose(p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

def get_val_transforms(img_size: int = 512):
    if not HAS_ALBUMENTATIONS: return None
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

# ─── 5. DATASET (WITH TIF & PNG FIX) ────────────────────────────────────────
class GeoTileDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, augment=False):
        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir)
        self.transform = transform     
        self.augment   = augment       

        self.image_paths = sorted(list(self.image_dir.glob("*.tif")) + list(self.image_dir.glob("*.png")))
        mask_stems = {
            p.stem.replace("_mask", ""): p
            for p in list(self.mask_dir.glob("*.tif")) + list(self.mask_dir.glob("*.png"))
        }

        self.pairs = []
        for img_path in self.image_paths:
            stem = img_path.stem
            if stem in mask_stems:
                self.pairs.append((img_path, mask_stems[stem]))
            else:
                for suffix in ("_mask.tif", ".tif", "_mask.png", ".png"):
                    candidate = self.mask_dir / (stem + suffix)
                    if candidate.exists():
                        self.pairs.append((img_path, candidate))
                        break

        print(f"  Dataset: {len(self.pairs)} paired tiles "
              f"({'train+aug' if transform or augment else 'val'})")

        self._flags = self._scan_flags()

    def _scan_flags(self):
        print("  Scanning masks for road/water tiles (one-time)...")
        flags = []
        for _, mask_path in tqdm(self.pairs, desc="  Scanning", leave=False):
            with rasterio.open(mask_path) as src:
                mask = src.read(1)
            unique = set(np.unique(mask))
            flags.append({
                "has_road":  2 in unique,
                "has_water": 3 in unique,
            })
        road_count  = sum(f["has_road"]  for f in flags)
        water_count = sum(f["has_water"] for f in flags)
        print(f"  Road tiles:  {road_count} / {len(flags)}")
        print(f"  Water tiles: {water_count} / {len(flags)}")
        return flags

    def get_sample_weights(self, road_oversample=2.0, water_oversample=3.0):
        weights = []
        for f in self._flags:
            w = 1.0
            if f["has_road"]:  w = max(w, road_oversample)
            if f["has_water"]: w = max(w, water_oversample)
            weights.append(w)
        return weights

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        with rasterio.open(img_path) as src:
            image = src.read()                      
        image = np.transpose(image, (1, 2, 0))      
        if image.shape[2] > 3:
            image = image[:, :, :3]

        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.int64)     

        if self.transform is not None:
            if image.dtype != np.uint8:
                if image.max() > 255:
                    image = (image / image.max() * 255).astype(np.uint8)
                elif image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            augmented = self.transform(image=image, mask=mask.astype(np.int32))
            image_t = augmented["image"].float()     
            mask_t  = augmented["mask"].long()        
            mask_t = torch.where(mask_t != 255, mask_t.clamp(0, 3), mask_t)
            return image_t, mask_t

        image = image.astype(np.float32)
        if image.max() > 1.0: image /= 255.0
        if self.augment:
            image, mask = self._augment_basic(image, mask)
        image_t = torch.from_numpy(image.transpose(2, 0, 1))  
        mask_t  = torch.from_numpy(mask).long()               
        mask_t = torch.where(mask_t != 255, mask_t.clamp(0, 3), mask_t)
        return image_t, mask_t

    @staticmethod
    def _augment_basic(image, mask):
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask  = np.fliplr(mask).copy()
        if random.random() > 0.5:
            image = np.flipud(image).copy()
            mask  = np.flipud(mask).copy()
        k = random.randint(0, 3)
        if k > 0:
            image = np.rot90(image, k).copy()
            mask  = np.rot90(mask, k).copy()
        return image, mask

# ─── 6. METRICS ─────────────────────────────────────────────────────────────
def compute_iou(preds, targets, num_classes=4, ignore_index=255):
    iou_per_class = {}
    valid = (targets != ignore_index)
    preds_valid   = preds[valid].cpu().numpy()
    targets_valid = targets[valid].cpu().numpy()
    for c in range(num_classes):
        pred_c   = (preds_valid == c)
        target_c = (targets_valid == c)
        intersection = np.logical_and(pred_c, target_c).sum()
        union        = np.logical_or(pred_c, target_c).sum()
        iou_per_class[c] = intersection / (union + 1e-6) if union > 0 else float('nan')
    valid_ious = [v for v in iou_per_class.values() if not np.isnan(v)]
    mean_iou = np.mean(valid_ious) if valid_ious else 0.0
    return iou_per_class, mean_iou

# ─── 7. TRAINING LOOP ───────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, scaler=None):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []
    for images, masks in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device)
        masks  = masks.to(device)
        optimizer.zero_grad()
        
        # FIXED: Updated AMP Autocast Syntax
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                geo_logits, _, _ = model(images)
                loss = criterion(geo_logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            geo_logits, _, _ = model(images)
            loss = criterion(geo_logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
        scheduler.step()
        total_loss += loss.item()
        preds = geo_logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())
    avg_loss = total_loss / len(loader)
    preds_cat   = torch.cat([p.reshape(-1) for p in all_preds])
    targets_cat = torch.cat([t.reshape(-1) for t in all_targets])
    _, mean_iou = compute_iou(preds_cat, targets_cat)
    return avg_loss, mean_iou

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    for images, masks in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device)
        masks  = masks.to(device)
        geo_logits, _, _ = model(images)
        loss = criterion(geo_logits, masks)
        total_loss += loss.item()
        preds = geo_logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())
    avg_loss = total_loss / len(loader)
    preds_cat   = torch.cat([p.reshape(-1) for p in all_preds])
    targets_cat = torch.cat([t.reshape(-1) for t in all_targets])
    CLASS_NAMES = {0: "BG", 1: "Building", 2: "Road", 3: "Water"}
    iou_dict, mean_iou = compute_iou(preds_cat, targets_cat)
    return avg_loss, mean_iou, iou_dict, CLASS_NAMES

# ─── 8. MAIN ────────────────────────────────────────────────────────────────
def main():
    print("═" * 70)
    print("  GEOMETRY-ONLY FINE-TUNING  (FINAL KAGGLE V4)")
    print("═" * 70)
    
    train_tf = get_train_transforms(512)
    val_tf   = get_val_transforms(512)

    train_img_dir = DATASET_DIR / "train" / "images"
    train_msk_dir = DATASET_DIR / "train" / "masks"
    val_img_dir   = DATASET_DIR / "val"   / "images"
    val_msk_dir   = DATASET_DIR / "val"   / "masks"

    train_ds = GeoTileDataset(train_img_dir, train_msk_dir, transform=train_tf, augment=(train_tf is None))
    val_ds = GeoTileDataset(val_img_dir, val_msk_dir, transform=val_tf, augment=False)

    sample_weights = train_ds.get_sample_weights(
        road_oversample=ROAD_OVERSAMPLE,
        water_oversample=WATER_OVERSAMPLE
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    print("\nLoading model...")
    model = MultiHeadUNetPlusPlus(encoder_name=ENCODER_NAME).to(DEVICE)

    if WEIGHTS_PATH.exists():
        ckpt = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"  Loaded weights from: {WEIGHTS_PATH.name}")

    criterion = CombinedGeometryLoss(
        alpha=0.5, focal_gamma=FOCAL_GAMMA, ce_weights=CE_CLASS_WEIGHTS, ignore_index=255
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LR_MAX / 10, weight_decay=1e-4)
    scheduler = OneCycleLR(
        optimizer, max_lr=LR_MAX, steps_per_epoch=len(train_loader),
        epochs=NUM_EPOCHS, pct_start=0.1, anneal_strategy='cos'
    )

    # FIXED: Updated AMP Scaler Syntax
    scaler = torch.amp.GradScaler('cuda') if USE_AMP else None

    best_miou = 0.0
    history   = []
    epochs_without_improvement = 0

    print("\nStarting training...\n")
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS}")
        train_loss, train_miou = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, DEVICE, scaler=scaler)
        val_loss, val_miou, iou_dict, CLASS_NAMES = validate(model, val_loader, criterion, DEVICE)

        iou_str = "  ".join(f"{CLASS_NAMES[c]}={iou_dict[c]:.3f}" if not np.isnan(iou_dict[c]) else f"{CLASS_NAMES[c]}=N/A" for c in sorted(iou_dict))
        print(f"  Train Loss={train_loss:.4f}  mIoU={train_miou:.4f}")
        print(f"  Val   Loss={val_loss:.4f}  mIoU={val_miou:.4f}")
        print(f"  Per-class : {iou_str}")

        if val_miou > best_miou:
            best_miou = val_miou
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
            }, OUTPUT_PATH)
            print(f"  ✓ Saved new best model  (val mIoU={val_miou:.4f})")
        else:
            epochs_without_improvement += 1
            print(f"  ⏳ No improvement for {epochs_without_improvement}/{EARLY_STOP_PATIENCE} epochs")

        print()
        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print(f"  🛑 Early stopping triggered")
            break

    print("═" * 70)
    print("  TRAINING COMPLETE")
    print(f"Best val mIoU : {best_miou:.4f}")

if __name__ == "__main__":
    main()