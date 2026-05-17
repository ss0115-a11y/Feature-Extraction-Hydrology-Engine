"""
augmentation_pipeline.py
------------------------
Defines TRAIN and VAL augmentation transforms using albumentations.
Designed specifically for aerial orthomosaic tiles:
  - Geometric transforms handle the rotational symmetry of top-down imagery
  - Color jitter handles lighting variation across seasons/sensors
  - Elastic + grid distortion helps generalize road shapes

Import get_train_transforms() and get_val_transforms() in your Dataset class.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Image normalization stats (ImageNet defaults work well for RGB orthos) ───
MEAN = (0.485, 0.456, 0.406)
STD  = (0.229, 0.224, 0.225)


def get_train_transforms(img_size: int = 512):
    """
    Aggressive augmentation pipeline for training.
    All geometric transforms are applied to both image AND mask simultaneously.
    """
    return A.Compose([
        # ── Spatial / Geometric ────────────────────────────────────────────
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Transpose(p=0.3),                            # diagonal flip — free aug for top-down

        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            border_mode=0,                             # reflect border avoids edge artifacts
            p=0.6
        ),

        # ── Elastic / Grid — helps roads that curve ────────────────────────
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
            A.OpticalDistortion(distort_limit=0.2, shift_limit=0.05, p=1.0),
        ], p=0.4),

        # ── Crop / Resize ──────────────────────────────────────────────────
        A.RandomResizedCrop(
            height=img_size, width=img_size,
            scale=(0.7, 1.0),
            ratio=(0.9, 1.1),
            p=0.5
        ),
        A.Resize(img_size, img_size),                  # always end at target size

        # ── Color / Photometric (image only, mask unchanged) ──────────────
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
        ], p=0.7),

        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),

        # ── Regularization ────────────────────────────────────────────────
        # CoarseDropout: randomly masks patches — forces model to use context
        A.CoarseDropout(
            max_holes=8, max_height=32, max_width=32,
            min_holes=1, min_height=8, min_width=8,
            fill_value=0,
            mask_fill_value=None,                      # None = don't mask ground truth
            p=0.3
        ),

        # ── Normalize + Tensor ────────────────────────────────────────────
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 512):
    """
    Minimal val transforms — only resize + normalize. No randomness.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    dummy_img  = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    dummy_mask = np.random.randint(0, 4,   (512, 512),    dtype=np.uint8)

    train_tf = get_train_transforms()
    result   = train_tf(image=dummy_img, mask=dummy_mask)

    print("✓ Train augmentation OK")
    print(f"  Image tensor : {result['image'].shape}")   # [3, 512, 512]
    print(f"  Mask tensor  : {result['mask'].shape}")    # [512, 512]
    print(f"  Unique mask values: {result['mask'].unique()}")
