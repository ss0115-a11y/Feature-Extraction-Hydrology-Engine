"""
loss_functions.py
-----------------
Replaces your current cross-entropy loss with a combined
Dice + Focal loss that heavily penalizes misses on Roads and Water.

Why this combination:
  - Focal Loss:  down-weights easy background pixels, focuses on hard minority classes
  - Dice Loss:   directly optimizes IoU-like overlap — addresses class imbalance structurally
  - Combined:    complementary gradients; Dice for region overlap, Focal for pixel precision

Drop-in replacement: call CombinedSegmentationLoss() where you currently use CrossEntropyLoss().
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Per-class weights (higher = penalize misses more) ─────────────────────────
# Tuned based on your evaluation: Road worst (0.30 IoU) → highest weight
# Adjust these if your class distribution shifts after smart sampling.
DEFAULT_CLASS_WEIGHTS = torch.tensor([
    0.5,   # 0: Background  — down-weighted, it's easy
    1.0,   # 1: Building    — baseline
    4.0,   # 2: Road        — highest weight: worst performing class
    2.5,   # 3: Water       — second highest
])


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss.
    gamma: focusing parameter. Higher = more focus on hard examples.
           gamma=2 is the standard from Lin et al. 2017.
    """
    def __init__(self, gamma: float = 2.0, class_weights=None, ignore_index: int = -1):
        super().__init__()
        self.gamma         = gamma
        self.class_weights = class_weights
        self.ignore_index  = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : [B, C, H, W]  — raw model output (before softmax)
        targets : [B, H, W]     — integer class labels
        """
        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None

        # Standard CE loss as base
        ce_loss = F.cross_entropy(
            logits, targets,
            weight=weights,
            ignore_index=self.ignore_index,
            reduction="none"
        )  # [B, H, W]

        # Focal modulation
        pt = torch.exp(-ce_loss)                       # probability of correct class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()


class DiceLoss(nn.Module):
    """
    Soft Dice Loss for multi-class segmentation.
    Computes dice per class then averages with optional per-class weighting.
    smooth: Laplace smoothing to avoid division by zero.
    """
    def __init__(self, num_classes: int = 4, class_weights=None, smooth: float = 1.0):
        super().__init__()
        self.num_classes   = num_classes
        self.class_weights = class_weights
        self.smooth        = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)               # [B, C, H, W]

        # One-hot encode targets → [B, C, H, W]
        B, C, H, W = probs.shape
        targets_onehot = F.one_hot(targets.long(), num_classes=C)  # [B, H, W, C]
        targets_onehot = targets_onehot.permute(0, 3, 1, 2).float()

        dice_per_class = []
        for cls in range(C):
            p = probs[:, cls].reshape(B, -1)
            t = targets_onehot[:, cls].reshape(B, -1)
            intersection = (p * t).sum(dim=1)
            dice = (2.0 * intersection + self.smooth) / (p.sum(dim=1) + t.sum(dim=1) + self.smooth)
            dice_per_class.append(1.0 - dice.mean())   # dice loss = 1 - dice score

        dice_per_class = torch.stack(dice_per_class)   # [C]

        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)
            return (dice_per_class * w).sum() / w.sum()

        return dice_per_class.mean()


class CombinedSegmentationLoss(nn.Module):
    """
    Final combined loss = α * FocalLoss + β * DiceLoss

    Default α=0.4, β=0.6 slightly favors Dice since your main
    problem is low IoU (region-level), not per-pixel accuracy.
    """
    def __init__(
        self,
        num_classes: int = 4,
        class_weights=None,
        focal_gamma: float = 2.0,
        alpha: float = 0.4,
        beta:  float = 0.6,
    ):
        super().__init__()
        if class_weights is None:
            class_weights = DEFAULT_CLASS_WEIGHTS

        self.alpha = alpha
        self.beta  = beta
        self.focal = FocalLoss(gamma=focal_gamma, class_weights=class_weights)
        self.dice  = DiceLoss(num_classes=num_classes, class_weights=class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits  : [B, C, H, W]
        targets : [B, H, W]  (long)
        """
        targets = targets.long()
        focal_l = self.focal(logits, targets)
        dice_l  = self.dice(logits, targets)
        total   = self.alpha * focal_l + self.beta * dice_l
        return total, focal_l.item(), dice_l.item()   # return components for logging


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    B, C, H, W = 2, 4, 512, 512
    logits  = torch.randn(B, C, H, W)
    targets = torch.randint(0, C, (B, H, W))

    criterion = CombinedSegmentationLoss(num_classes=C)
    loss, fl, dl = criterion(logits, targets)
    print(f"✓ Combined loss: {loss:.4f}  (Focal: {fl:.4f}, Dice: {dl:.4f})")
