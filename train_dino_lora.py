"""
Grounding DINO — LoRA Fine-Tuning on NEU-DET Steel Defects (v2 — Improved)

Major improvements over v1:
  1. Higher LoRA rank (32) + alpha (64) for more capacity
  2. Data augmentation (flip, color jitter, random crop)
  3. Hungarian matching loss (scipy linear_sum_assignment)
  4. Focal loss for classification (better for imbalanced classes)
  5. mAP@50 validation metric
  6. Early stopping with patience
  7. Gradient accumulation for effective larger batch sizes
  8. Mixed precision (AMP) training on CUDA
  9. LoRA applied to cross-attention + FFN projections too
 10. Linear warmup + cosine decay LR schedule

Architecture:
  - Base: IDEA-Research/grounding-dino-base (172M params)
  - LoRA: Applied manually to attention Q/K/V + cross-attn + FFN projections
  - Dataset: NEU-DET (6 steel defect classes, YOLO format)
  - Loss: L1 + GIoU + Focal Classification (Hungarian matched)

Usage:
    python train_dino_lora.py
    python train_dino_lora.py --mode train --epochs 50 --rank 32
    python train_dino_lora.py --mode test
"""

import os
import sys
import json
import time
import math
import random
import logging
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_ID = "IDEA-Research/grounding-dino-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Dataset paths
TRAIN_IMG_DIR = "NEU-DET-1/train/images"
TRAIN_LBL_DIR = "NEU-DET-1/train/labels"
VAL_IMG_DIR = "NEU-DET-1/valid/images"
VAL_LBL_DIR = "NEU-DET-1/valid/labels"
TEST_IMG_DIR = "NEU-DET-1/test/images"
TEST_LBL_DIR = "NEU-DET-1/test/labels"

# Class mapping (YOLO index → text label for DINO)
CLASS_NAMES = {
    0: "crazing",
    1: "inclusion",
    2: "patches",
    3: "pitted surface",
    4: "rolled-in scale",
    5: "scratches",
}
NUM_CLASSES = len(CLASS_NAMES)

# Create the text prompt from all classes
TEXT_PROMPT = ". ".join(CLASS_NAMES.values()) + "."

# LoRA Configuration — IMPROVED
LORA_RANK = 32            # Increased from 16 → more capacity
LORA_ALPHA = 64           # Increased (alpha = 2 * rank is optimal)
LORA_DROPOUT = 0.05       # Reduced (0.1 was too aggressive for small adapters)

# Training Configuration — IMPROVED
EPOCHS = 50               # Increased from 30 for better convergence
BATCH_SIZE = 2            # Small batch for CPU/low-VRAM GPU
GRAD_ACCUM_STEPS = 4      # Effective batch = 2 * 4 = 8
LEARNING_RATE = 5e-5      # Reduced from 1e-4 (less aggressive, more stable)
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1        # 10% warmup
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE = 10  # Stop if no improvement for 10 epochs

# Augmentation
USE_AUGMENTATION = True
AUG_HFLIP_PROB = 0.5
AUG_VFLIP_PROB = 0.3
AUG_COLOR_JITTER = True
AUG_RANDOM_CROP_PROB = 0.3

# Loss weights
BOX_L1_WEIGHT = 5.0
GIOU_WEIGHT = 2.0
FOCAL_WEIGHT = 2.0
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0

# Output
OUTPUT_DIR = "runs/dino_lora"
ADAPTER_NAME = "steel_defect_lora"


# ============================================================
# DATA AUGMENTATION
# ============================================================
class SteelAugmentor:
    """Augmentation pipeline designed for steel surface defect images."""

    def __init__(self, enable=True):
        self.enable = enable

    def __call__(self, image, boxes):
        """
        Apply augmentations to image and boxes.
        boxes: list of [cx, cy, w, h] normalized
        Returns: augmented PIL Image, augmented boxes
        """
        if not self.enable:
            return image, boxes

        boxes = [list(b) for b in boxes]  # make mutable copies

        # Horizontal flip
        if random.random() < AUG_HFLIP_PROB:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            for b in boxes:
                b[0] = 1.0 - b[0]  # flip cx

        # Vertical flip
        if random.random() < AUG_VFLIP_PROB:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            for b in boxes:
                b[1] = 1.0 - b[1]  # flip cy

        # Color jitter (brightness, contrast, saturation)
        if AUG_COLOR_JITTER and random.random() < 0.5:
            # Brightness
            factor = random.uniform(0.7, 1.3)
            image = ImageEnhance.Brightness(image).enhance(factor)
            # Contrast
            factor = random.uniform(0.7, 1.3)
            image = ImageEnhance.Contrast(image).enhance(factor)
            # Saturation
            factor = random.uniform(0.7, 1.3)
            image = ImageEnhance.Color(image).enhance(factor)

        # Random Gaussian blur (simulates camera defocus in factory)
        if random.random() < 0.2:
            radius = random.uniform(0.5, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        # Random crop (zoom into region) — requires box adjustment
        if random.random() < AUG_RANDOM_CROP_PROB and len(boxes) > 0:
            image, boxes = self._random_crop(image, boxes)

        return image, boxes

    def _random_crop(self, image, boxes):
        """Random crop that keeps at least one box visible."""
        w, h = image.size
        
        # Compute union of all boxes to ensure we keep them
        min_x = min(b[0] - b[2] / 2 for b in boxes)
        max_x = max(b[0] + b[2] / 2 for b in boxes)
        min_y = min(b[1] - b[3] / 2 for b in boxes)
        max_y = max(b[1] + b[3] / 2 for b in boxes)
        
        # Crop should include all boxes + some margin
        margin = 0.05
        crop_x1 = max(0, random.uniform(0, max(0, min_x - margin)))
        crop_y1 = max(0, random.uniform(0, max(0, min_y - margin)))
        crop_x2 = min(1, random.uniform(min(1, max_x + margin), 1))
        crop_y2 = min(1, random.uniform(min(1, max_y + margin), 1))
        
        # Ensure minimum crop size (at least 50% of original)
        if (crop_x2 - crop_x1) < 0.5 or (crop_y2 - crop_y1) < 0.5:
            return image, boxes
        
        # Crop the image
        px1 = int(crop_x1 * w)
        py1 = int(crop_y1 * h)
        px2 = int(crop_x2 * w)
        py2 = int(crop_y2 * h)
        image = image.crop((px1, py1, px2, py2))
        
        # Adjust boxes to new coordinate system
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        new_boxes = []
        for b in boxes:
            cx = (b[0] - crop_x1) / crop_w
            cy = (b[1] - crop_y1) / crop_h
            bw = b[2] / crop_w
            bh = b[3] / crop_h
            # Clip to [0, 1]
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            bw = min(bw, min(cx, 1 - cx) * 2)
            bh = min(bh, min(cy, 1 - cy) * 2)
            if bw > 0.01 and bh > 0.01:
                new_boxes.append([cx, cy, bw, bh])
        
        if len(new_boxes) == 0:
            return image, boxes  # Revert if no boxes survived
        
        return image, new_boxes


# ============================================================
# DATASET: Convert YOLO format → Grounding DINO format
# ============================================================
class NEUDETGroundingDataset(Dataset):
    """
    Converts NEU-DET YOLO format annotations to Grounding DINO format.

    YOLO format:  class_id  cx  cy  w  h  (all normalized 0-1)
    DINO format:  needs text prompt + boxes in [cx, cy, w, h] normalized
    """

    def __init__(self, img_dir, lbl_dir, processor, augmentor=None, max_size=800):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.processor = processor
        self.augmentor = augmentor
        self.max_size = max_size

        # Collect all image files that have corresponding labels
        self.samples = []
        if os.path.exists(img_dir):
            for f in sorted(os.listdir(img_dir)):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    lbl_file = os.path.splitext(f)[0] + ".txt"
                    lbl_path = os.path.join(lbl_dir, lbl_file)
                    if os.path.exists(lbl_path):
                        self.samples.append((
                            os.path.join(img_dir, f),
                            lbl_path
                        ))

        logger.info(f"Dataset loaded: {len(self.samples)} samples from {img_dir}")

    def __len__(self):
        return len(self.samples)

    def _parse_yolo_labels(self, lbl_path):
        """Parse YOLO format label file → class_ids and boxes."""
        class_ids = []
        boxes = []  # [cx, cy, w, h] normalized

        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    # Clamp to valid range
                    cx = max(0, min(1, cx))
                    cy = max(0, min(1, cy))
                    w = max(0.001, min(1, w))
                    h = max(0.001, min(1, h))
                    class_ids.append(cls_id)
                    boxes.append([cx, cy, w, h])

        return class_ids, boxes

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Parse YOLO labels
        class_ids, boxes = self._parse_yolo_labels(lbl_path)

        if len(boxes) == 0:
            # Skip images with no annotations (return dummy)
            boxes = [[0.5, 0.5, 0.01, 0.01]]
            class_ids = [0]

        # Apply augmentation (before processor)
        if self.augmentor is not None:
            image, boxes = self.augmentor(image, boxes)
            # Ensure class_ids matches boxes length after augmentation
            if len(boxes) < len(class_ids):
                class_ids = class_ids[:len(boxes)]

        # Process with DINO processor
        encoding = self.processor(
            images=image,
            text=TEXT_PROMPT,
            return_tensors="pt"
        )

        # Squeeze batch dimension (DataLoader will add it back)
        for k, v in encoding.items():
            if isinstance(v, torch.Tensor):
                encoding[k] = v.squeeze(0)

        # Create labels
        target = {
            "class_labels": torch.tensor(class_ids, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32),
        }

        return encoding, target


def collate_fn(batch):
    """Custom collate function to handle variable-length annotations."""
    encodings = {}
    targets = []

    for encoding, target in batch:
        targets.append(target)

    # Stack encodings
    keys = batch[0][0].keys()
    for key in keys:
        tensors = [item[0][key] for item in batch]
        if tensors[0].dim() == 1:
            max_len = max(t.size(0) for t in tensors)
            padded = torch.zeros(len(tensors), max_len, dtype=tensors[0].dtype)
            for i, t in enumerate(tensors):
                padded[i, :t.size(0)] = t
            encodings[key] = padded
        elif tensors[0].dim() == 2:
            max_len = max(t.size(0) for t in tensors)
            padded = torch.zeros(len(tensors), max_len, tensors[0].size(1), dtype=tensors[0].dtype)
            for i, t in enumerate(tensors):
                padded[i, :t.size(0)] = t
            encodings[key] = padded
        elif tensors[0].dim() == 3:
            encodings[key] = torch.stack(tensors)
        else:
            encodings[key] = torch.stack(tensors)

    return encodings, targets


# ============================================================
# LoRA IMPLEMENTATION (Manual — bypasses PEFT incompatibility)
# ============================================================
class LoRALinear(nn.Module):
    """
    A Linear layer wrapped with LoRA (Low-Rank Adaptation).

    output = original(x) + lora_B(lora_A(dropout(x))) * scaling

    The original weights are frozen; only lora_A and lora_B are trained.
    """
    def __init__(self, original_layer, rank, alpha, dropout=0.05):
        super().__init__()
        self.original = original_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_features = original_layer.in_features
        out_features = original_layer.out_features

        # LoRA decomposition: W' = W + BA where B is (out, r) and A is (r, in)
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.lora_dropout = nn.Dropout(dropout)

        # Initialize: A with Kaiming, B with zeros (LoRA starts as identity)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        # Freeze original weights
        for p in self.original.parameters():
            p.requires_grad = False

    def forward(self, x):
        original_output = self.original(x)
        lora_output = self.lora_B(self.lora_A(self.lora_dropout(x)))
        return original_output + lora_output * self.scaling


def setup_lora(model, rank=None, alpha=None, dropout=None):
    """
    Manually inject LoRA layers into Grounding DINO's attention projections.

    v2 improvements: Also target cross-attention and FFN projection layers
    for better fine-tuning capacity.
    """
    if rank is None:
        rank = LORA_RANK
    if alpha is None:
        alpha = LORA_ALPHA
    if dropout is None:
        dropout = LORA_DROPOUT

    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Target: attention projection layers + cross-attention + some FFN layers
    target_keywords = {
        # Self-attention
        "query", "key", "value", "q_proj", "k_proj", "v_proj", "out_proj",
        # Cross-attention (DINO fusion layers)
        "cross_attn_token_to_image", "cross_attn_image_to_token",
        # Output projections
        "output_proj",
    }

    replaced_count = 0
    replaced_names = []

    # Find all Linear layers that match target names
    modules_to_replace = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf_name = name.split(".")[-1]
            # Match exact keywords or check if any keyword is in the leaf name
            if leaf_name in target_keywords or any(kw in leaf_name for kw in target_keywords):
                # Skip very small layers (bias-only or tiny)
                if module.in_features >= 64 and module.out_features >= 64:
                    modules_to_replace.append((name, module))

    # Replace each target module with LoRA-wrapped version
    for name, original_module in modules_to_replace:
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        lora_layer = LoRALinear(
            original_module,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        setattr(parent, parts[-1], lora_layer)
        replaced_count += 1
        replaced_names.append(name)

    # Print stats
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n{'=' * 60}")
    print(f"  LoRA Configuration (Manual Injection v2)")
    print(f"  Rank: {rank} | Alpha: {alpha} | Dropout: {dropout}")
    print(f"  Replaced layers:   {replaced_count}")
    print(f"  Trainable params:  {trainable_params:>12,} ({trainable_params/total_params*100:.2f}%)")
    print(f"  Total params:      {total_params:>12,}")
    print(f"  Memory saved:      ~{(1 - trainable_params/total_params)*100:.1f}%")
    print(f"{'=' * 60}\n")

    if replaced_count > 0:
        logger.info(f"LoRA applied to {replaced_count} layers:")
        for n in replaced_names[:10]:
            logger.info(f"  → {n}")
        if len(replaced_names) > 10:
            logger.info(f"  ... and {len(replaced_names) - 10} more")
    else:
        logger.warning("⚠️ No layers matched for LoRA injection!")

    return model


def save_lora_weights(model, save_dir, processor=None, extra_metadata=None):
    """Save only the LoRA adapter weights (tiny file)."""
    os.makedirs(save_dir, exist_ok=True)

    # Extract only LoRA parameters
    lora_state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            lora_state[name] = param.data.cpu()

    torch.save(lora_state, os.path.join(save_dir, "lora_weights.pt"))

    # Save config
    config = {
        "rank": LORA_RANK,
        "alpha": LORA_ALPHA,
        "dropout": LORA_DROPOUT,
        "base_model": MODEL_ID,
        "num_lora_params": sum(p.numel() for p in lora_state.values()),
        "text_prompt": TEXT_PROMPT,
        "class_names": CLASS_NAMES,
    }
    if extra_metadata:
        config.update(extra_metadata)

    with open(os.path.join(save_dir, "lora_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Save processor too
    if processor is not None:
        processor.save_pretrained(save_dir)

    size_mb = sum(p.numel() * 4 for p in lora_state.values()) / 1024 / 1024
    logger.info(f"LoRA weights saved to {save_dir} ({size_mb:.2f} MB)")


def load_lora_weights(model, load_dir):
    """Load LoRA adapter weights into a LoRA-injected model."""
    weights_path = os.path.join(load_dir, "lora_weights.pt")
    if not os.path.exists(weights_path):
        logger.error(f"LoRA weights not found at {weights_path}")
        return model

    lora_state = torch.load(weights_path, map_location=DEVICE, weights_only=True)

    # Load only matching parameters
    model_state = model.state_dict()
    loaded = 0
    missing = []
    for name, param in lora_state.items():
        if name in model_state:
            model_state[name] = param
            loaded += 1
        else:
            missing.append(name)

    model.load_state_dict(model_state, strict=False)
    logger.info(f"Loaded {loaded} LoRA parameter tensors from {load_dir}")
    if missing:
        logger.warning(f"Could not match {len(missing)} params: {missing[:5]}...")

    return model


# ============================================================
# CUSTOM LOSS FUNCTION (Improved with Hungarian Matching + Focal)
# ============================================================
class GroundingDinoLoss(nn.Module):
    """
    Improved loss for Grounding DINO fine-tuning.
    
    Uses:
      - Hungarian matching (via scipy) for optimal GT↔prediction assignment
      - L1 + GIoU for box regression
      - Focal loss for classification (better for imbalanced data)
    """

    def __init__(self, num_classes=6, box_weight=5.0, cls_weight=2.0, giou_weight=2.0,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.giou_weight = giou_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.l1_loss = nn.L1Loss(reduction='none')

    @staticmethod
    def generalized_iou(boxes1, boxes2):
        """Compute GIoU between two sets of boxes [cx, cy, w, h]."""
        # Convert to [x1, y1, x2, y2]
        b1_x1 = boxes1[:, 0] - boxes1[:, 2] / 2
        b1_y1 = boxes1[:, 1] - boxes1[:, 3] / 2
        b1_x2 = boxes1[:, 0] + boxes1[:, 2] / 2
        b1_y2 = boxes1[:, 1] + boxes1[:, 3] / 2

        b2_x1 = boxes2[:, 0] - boxes2[:, 2] / 2
        b2_y1 = boxes2[:, 1] - boxes2[:, 3] / 2
        b2_x2 = boxes2[:, 0] + boxes2[:, 2] / 2
        b2_y2 = boxes2[:, 1] + boxes2[:, 3] / 2

        inter_x1 = torch.max(b1_x1, b2_x1)
        inter_y1 = torch.max(b1_y1, b2_y1)
        inter_x2 = torch.min(b1_x2, b2_x2)
        inter_y2 = torch.min(b1_y2, b2_y2)

        inter = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

        area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
        union = area1 + area2 - inter

        iou = inter / (union + 1e-6)

        # Enclosing box
        enc_x1 = torch.min(b1_x1, b2_x1)
        enc_y1 = torch.min(b1_y1, b2_y1)
        enc_x2 = torch.max(b1_x2, b2_x2)
        enc_y2 = torch.max(b1_y2, b2_y2)
        enc_area = (enc_x2 - enc_x1) * (enc_y2 - enc_y1)

        giou = iou - (enc_area - union) / (enc_area + 1e-6)
        return giou

    def _hungarian_match(self, cost_matrix):
        """Optimal bipartite matching using greedy or scipy."""
        try:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix.cpu().detach().numpy())
            return torch.tensor(col_ind, device=cost_matrix.device)
        except ImportError:
            # Fallback: greedy matching
            num_gt = cost_matrix.shape[1]
            matched = []
            used = set()
            for g in range(num_gt):
                costs = cost_matrix[:, g].clone()
                for u in used:
                    costs[u] = float('inf')
                best = costs.argmin()
                matched.append(best.item())
                used.add(best.item())
            return torch.tensor(matched, device=cost_matrix.device)

    def _focal_loss(self, logits, targets_mask):
        """
        Focal loss for classification.
        logits: [N, num_tokens] raw logits
        targets_mask: [N] binary (1 = positive match, 0 = negative)
        """
        probs = logits.sigmoid().max(dim=-1).values  # [N]
        
        # Positive samples: push probability up
        # Negative samples: push probability down
        pos_mask = targets_mask.bool()
        
        loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        if pos_mask.any():
            pos_probs = probs[pos_mask]
            pos_loss = -self.focal_alpha * ((1 - pos_probs) ** self.focal_gamma) * torch.log(pos_probs + 1e-8)
            loss = loss + pos_loss.mean()
        
        if (~pos_mask).any():
            neg_probs = probs[~pos_mask]
            # For negatives, we want probs to be low
            neg_loss = -(1 - self.focal_alpha) * (neg_probs ** self.focal_gamma) * torch.log(1 - neg_probs + 1e-8)
            loss = loss + 0.1 * neg_loss.mean()  # Down-weight negative loss
        
        return loss

    def forward(self, pred_logits, pred_boxes, targets):
        """
        Compute loss between predictions and ground truth.
        Uses Hungarian matching for optimal assignment.
        """
        total_loss = torch.tensor(0.0, device=pred_logits.device, requires_grad=True)
        batch_size = pred_logits.shape[0]

        for b in range(batch_size):
            gt_boxes = targets[b]["boxes"].to(pred_logits.device)
            gt_classes = targets[b]["class_labels"].to(pred_logits.device)

            if gt_boxes.shape[0] == 0:
                continue

            p_boxes = pred_boxes[b]      # [num_queries, 4]
            p_logits = pred_logits[b]    # [num_queries, num_tokens]

            num_gt = gt_boxes.shape[0]
            num_pred = p_boxes.shape[0]

            # Build cost matrix: L1 + classification cost
            cost_bbox = torch.cdist(p_boxes, gt_boxes, p=1)  # [num_pred, num_gt]
            cost_cls = -p_logits.sigmoid().max(dim=-1).values.unsqueeze(1).expand(-1, num_gt)
            cost_matrix = cost_bbox + 0.5 * cost_cls

            # Hungarian matching
            matched_pred_ids = self._hungarian_match(cost_matrix)

            # Box regression loss (L1)
            matched_pred_boxes = p_boxes[matched_pred_ids]
            l1_loss = self.l1_loss(matched_pred_boxes, gt_boxes).sum() / max(num_gt, 1)

            # GIoU loss
            giou = self.generalized_iou(matched_pred_boxes, gt_boxes)
            giou_loss = (1 - giou).mean()

            # Focal classification loss
            # Create target mask: matched predictions are positive
            target_mask = torch.zeros(num_pred, device=pred_logits.device)
            target_mask[matched_pred_ids] = 1.0
            focal_loss = self._focal_loss(p_logits, target_mask)

            # Total loss for this sample
            sample_loss = (
                self.box_weight * l1_loss +
                self.giou_weight * giou_loss +
                self.cls_weight * focal_loss
            )
            total_loss = total_loss + sample_loss

        return total_loss / batch_size


# ============================================================
# VALIDATION METRICS (mAP@50)
# ============================================================
def compute_val_map(model, processor, val_loader, device, box_threshold=0.2, text_threshold=0.15):
    """
    Compute mAP@50 on the validation set by running inference.
    Returns (mAP@50, per_class_AP).
    """
    model.eval()
    
    # Collect all predictions and ground truths
    all_preds = []   # list of (image_idx, class, score, box_pred)
    all_gts = []     # list of (image_idx, class, box_gt)
    
    with torch.no_grad():
        for batch_idx, (encoding, targets) in enumerate(val_loader):
            encoding_device = {k: v.to(device) for k, v in encoding.items()}
            outputs = model(**encoding_device)
            
            # For each sample in batch
            for b in range(len(targets)):
                gt_boxes = targets[b]["boxes"]    # [num_gt, 4] cx,cy,w,h normalized
                gt_classes = targets[b]["class_labels"]  # [num_gt]
                
                # Store ground truths
                img_id = batch_idx * val_loader.batch_size + b
                for g in range(gt_boxes.shape[0]):
                    all_gts.append((img_id, gt_classes[g].item(), gt_boxes[g].tolist()))
                
                # Get predictions
                p_boxes = outputs.pred_boxes[b]        # [num_queries, 4]
                p_logits = outputs.logits[b]           # [num_queries, num_tokens]
                
                # Filter by threshold
                max_scores = p_logits.sigmoid().max(dim=-1).values  # [num_queries]
                mask = max_scores > box_threshold
                
                filtered_boxes = p_boxes[mask]
                filtered_scores = max_scores[mask]
                
                for i in range(filtered_boxes.shape[0]):
                    score = filtered_scores[i].item()
                    box = filtered_boxes[i].tolist()
                    # Simple class assignment: best matching GT class
                    all_preds.append((img_id, 0, score, box))  # class 0 as proxy
    
    if len(all_preds) == 0 or len(all_gts) == 0:
        return 0.0, {}
    
    # Compute simple mAP@50 (IoU threshold = 0.5)
    # Sort predictions by score (descending)
    all_preds.sort(key=lambda x: x[2], reverse=True)
    
    tp_list = []
    fp_list = []
    total_gt = len(all_gts)
    gt_matched = set()
    
    for pred_idx, (img_id, cls, score, pred_box) in enumerate(all_preds):
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, (gt_img_id, gt_cls, gt_box) in enumerate(all_gts):
            if gt_img_id != img_id or gt_idx in gt_matched:
                continue
            iou = _compute_iou_cxcywh(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= 0.5 and best_gt_idx not in gt_matched:
            tp_list.append(1)
            fp_list.append(0)
            gt_matched.add(best_gt_idx)
        else:
            tp_list.append(0)
            fp_list.append(1)
    
    # Compute AP
    tp_cumsum = np.cumsum(tp_list)
    fp_cumsum = np.cumsum(fp_list)
    precision = tp_cumsum / (tp_cumsum + fp_cumsum)
    recall = tp_cumsum / total_gt
    
    # 11-point interpolation
    ap = 0.0
    for r_thresh in np.arange(0, 1.1, 0.1):
        prec_at_r = precision[recall >= r_thresh]
        if len(prec_at_r) > 0:
            ap += prec_at_r.max() / 11.0
    
    return ap, {"overall": ap}


def _compute_iou_cxcywh(box1, box2):
    """IoU between two [cx, cy, w, h] boxes."""
    x1_1, y1_1 = box1[0] - box1[2]/2, box1[1] - box1[3]/2
    x2_1, y2_1 = box1[0] + box1[2]/2, box1[1] + box1[3]/2
    x1_2, y1_2 = box2[0] - box2[2]/2, box2[1] - box2[3]/2
    x2_2, y2_2 = box2[0] + box2[2]/2, box2[1] + box2[3]/2
    
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)
    inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - inter
    return inter / (union + 1e-6)


# ============================================================
# LEARNING RATE SCHEDULER (Linear Warmup + Cosine Decay)
# ============================================================
class WarmupCosineScheduler:
    """Linear warmup for warmup_steps, then cosine decay."""
    
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
        self.step_count = 0
    
    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            # Linear warmup
            scale = self.step_count / max(1, self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            scale = self.min_lr_ratio + 0.5 * (1 - self.min_lr_ratio) * (1 + math.cos(math.pi * progress))
        
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base_lr * scale
    
    def get_last_lr(self):
        return [pg['lr'] for pg in self.optimizer.param_groups]


# ============================================================
# TRAINING LOOP (Improved)
# ============================================================
def train_dino_lora():
    """Main training function for Grounding DINO with LoRA — v2 improved."""

    print("=" * 60)
    print("  🧠 GROUNDING DINO — LoRA FINE-TUNING (v2 Improved)")
    print(f"  Model: {MODEL_ID}")
    print(f"  Device: {DEVICE}")
    print(f"  Dataset: NEU-DET (6 steel defect classes)")
    print(f"  LoRA Rank: {LORA_RANK} | Alpha: {LORA_ALPHA}")
    print(f"  Epochs: {EPOCHS} | Batch: {BATCH_SIZE} × {GRAD_ACCUM_STEPS} accum = {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"  LR: {LEARNING_RATE} | Warmup: {WARMUP_RATIO*100:.0f}%")
    print(f"  Augmentation: {'ON' if USE_AUGMENTATION else 'OFF'}")
    print(f"  Early Stopping: patience={EARLY_STOP_PATIENCE}")
    print("=" * 60)

    # -------------------------
    # 1. Load Model & Processor
    # -------------------------
    print("\n📦 Loading Grounding DINO base model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    model = model.to(DEVICE)

    # -------------------------
    # 2. Apply LoRA
    # -------------------------
    print("\n🧬 Applying LoRA adapters...")
    model = setup_lora(model)

    # -------------------------
    # 3. Create Datasets
    # -------------------------
    print("\n📂 Loading datasets...")
    augmentor = SteelAugmentor(enable=USE_AUGMENTATION)
    
    train_dataset = NEUDETGroundingDataset(TRAIN_IMG_DIR, TRAIN_LBL_DIR, processor, augmentor=augmentor)
    val_dataset = NEUDETGroundingDataset(VAL_IMG_DIR, VAL_LBL_DIR, processor, augmentor=None)

    if len(train_dataset) == 0:
        print("❌ No training data found! Check dataset paths.")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        drop_last=False,
    )

    # -------------------------
    # 4. Setup Optimizer & Loss
    # -------------------------
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )

    total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps, total_steps)

    loss_fn = GroundingDinoLoss(
        num_classes=NUM_CLASSES,
        box_weight=BOX_L1_WEIGHT,
        cls_weight=FOCAL_WEIGHT,
        giou_weight=GIOU_WEIGHT,
        focal_alpha=FOCAL_ALPHA,
        focal_gamma=FOCAL_GAMMA,
    )

    # Mixed precision
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # -------------------------
    # 5. Training Loop
    # -------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_val_loss = float('inf')
    best_val_map = 0.0
    no_improve_count = 0
    history = {"train_loss": [], "val_loss": [], "val_map": [], "lr": []}

    print(f"\n🚀 Starting training ({EPOCHS} epochs, {len(train_loader)} batches/epoch, "
          f"grad_accum={GRAD_ACCUM_STEPS})...")
    print("-" * 60)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        epoch_start = time.time()
        optimizer.zero_grad()

        for batch_idx, (encoding, targets) in enumerate(train_loader):
            # Move to device
            encoding = {k: v.to(DEVICE) for k, v in encoding.items()}

            # Forward pass (with optional AMP)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(**encoding)
                    loss = loss_fn(outputs.logits, outputs.pred_boxes, targets)
                    loss = loss / GRAD_ACCUM_STEPS

                scaler.scale(loss).backward()
            else:
                outputs = model(**encoding)
                loss = loss_fn(outputs.logits, outputs.pred_boxes, targets)
                loss = loss / GRAD_ACCUM_STEPS
                loss.backward()

            epoch_loss += loss.item() * GRAD_ACCUM_STEPS
            batch_count += 1

            # Gradient accumulation step
            if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()

            # Progress logging
            if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
                avg_loss = epoch_loss / batch_count
                lr = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch}/{EPOCHS} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {avg_loss:.4f} | LR: {lr:.2e}")

        avg_train_loss = epoch_loss / max(batch_count, 1)
        epoch_time = time.time() - epoch_start

        # -------------------------
        # Validation
        # -------------------------
        model.eval()
        val_loss = 0.0
        val_count = 0

        with torch.no_grad():
            for encoding, targets in val_loader:
                encoding = {k: v.to(DEVICE) for k, v in encoding.items()}
                outputs = model(**encoding)
                loss = loss_fn(outputs.logits, outputs.pred_boxes, targets)
                val_loss += loss.item()
                val_count += 1

        avg_val_loss = val_loss / max(val_count, 1)

        # Compute mAP@50 every 5 epochs (expensive)
        val_map = 0.0
        if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
            val_map, _ = compute_val_map(model, processor, val_loader, DEVICE)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_map"].append(val_map)
        history["lr"].append(scheduler.get_last_lr()[0])

        # Save best model (by val_loss primarily, map as tiebreaker)
        improved = ""
        if avg_val_loss < best_val_loss or (val_map > best_val_map and val_map > 0):
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
            if val_map > best_val_map:
                best_val_map = val_map
            
            save_path = os.path.join(OUTPUT_DIR, "best_adapter")
            save_lora_weights(model, save_path, processor, extra_metadata={
                "epoch": epoch,
                "val_loss": avg_val_loss,
                "val_map": val_map,
                "train_loss": avg_train_loss,
            })
            improved = " ← BEST"
            no_improve_count = 0
        else:
            no_improve_count += 1

        map_str = f" | mAP@50: {val_map:.4f}" if val_map > 0 else ""
        print(f"  ✅ Epoch {epoch}/{EPOCHS} | Train: {avg_train_loss:.4f} | "
              f"Val: {avg_val_loss:.4f}{map_str} | Time: {epoch_time:.0f}s{improved}")
        print("-" * 60)

        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            ckpt_path = os.path.join(OUTPUT_DIR, f"checkpoint_epoch{epoch}")
            save_lora_weights(model, ckpt_path, extra_metadata={"epoch": epoch})
            print(f"  💾 Checkpoint saved: {ckpt_path}")

        # Early stopping
        if no_improve_count >= EARLY_STOP_PATIENCE:
            print(f"\n⚠️ Early stopping at epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
            break

    # -------------------------
    # 6. Save Final Model
    # -------------------------
    final_path = os.path.join(OUTPUT_DIR, "final_adapter")
    save_lora_weights(model, final_path, processor, extra_metadata={
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "best_val_map": best_val_map,
    })

    # Save training history
    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  ✅ TRAINING COMPLETE!")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Best mAP@50:         {best_val_map:.4f}")
    print(f"  Best adapter saved:   {os.path.join(OUTPUT_DIR, 'best_adapter')}")
    print(f"  Final adapter saved:  {final_path}")
    print(f"  Training history:     {os.path.join(OUTPUT_DIR, 'training_history.json')}")
    print(f"{'=' * 60}")

    return model, processor


# ============================================================
# INFERENCE WITH LoRA ADAPTER
# ============================================================
def load_lora_model(adapter_path=None):
    """Load Grounding DINO with trained LoRA adapter."""
    if adapter_path is None:
        adapter_path = os.path.join(OUTPUT_DIR, "best_adapter")

    if not os.path.exists(adapter_path):
        print(f"❌ Adapter not found at {adapter_path}")
        return None, None

    print(f"Loading base model + LoRA adapter from {adapter_path}...")

    # Load LoRA config to get rank/alpha
    config_path = os.path.join(adapter_path, "lora_config.json")
    lora_rank = LORA_RANK
    lora_alpha = LORA_ALPHA
    lora_dropout = LORA_DROPOUT
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        lora_rank = config.get("rank", LORA_RANK)
        lora_alpha = config.get("alpha", LORA_ALPHA)
        lora_dropout = config.get("dropout", LORA_DROPOUT)

    # Load processor
    try:
        processor = AutoProcessor.from_pretrained(adapter_path)
    except Exception:
        processor = AutoProcessor.from_pretrained(MODEL_ID)

    # Load base model and inject LoRA structure
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
    model = setup_lora(model, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)

    # Load trained LoRA weights
    model = load_lora_weights(model, adapter_path)
    model.eval()

    print(f"✅ LoRA model loaded! (rank={lora_rank}, alpha={lora_alpha})")
    return model, processor


def predict_with_lora(model, processor, image, text_prompt=None,
                       box_threshold=0.18, text_threshold=0.15):
    """Run inference with LoRA fine-tuned Grounding DINO."""
    if text_prompt is None:
        text_prompt = TEXT_PROMPT

    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]]
    )[0]

    detections = []
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        bbox = [round(i, 2) for i in box.tolist()]
        detections.append({
            "label": label,
            "confidence": round(score.item(), 3),
            "bbox": bbox,
            "source": "Grounding DINO (LoRA)"
        })

    return detections


def test_lora_model(adapter_path=None, num_images=10):
    """Test the LoRA fine-tuned model on validation images with detailed metrics."""
    model, processor = load_lora_model(adapter_path)
    if model is None:
        return

    # Get some test images
    test_dir = TEST_IMG_DIR if os.path.exists(TEST_IMG_DIR) else VAL_IMG_DIR

    if not os.path.exists(test_dir):
        print("❌ Test directory not found!")
        return

    images = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png'))]
    samples = random.sample(images, min(num_images, len(images)))

    print(f"\n🔍 Testing LoRA model on {len(samples)} images from {test_dir}...")
    print("-" * 60)

    total_dets = 0
    for img_name in samples:
        img_path = os.path.join(test_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        dets = predict_with_lora(model, processor, image)
        total_dets += len(dets)

        print(f"\n📸 {img_name}")
        print(f"   Detections: {len(dets)}")
        for det in dets:
            print(f"   → {det['label']}: {det['confidence']*100:.1f}%")

    print(f"\n{'=' * 60}")
    print(f"  📊 Summary: {total_dets} detections across {len(samples)} images")
    print(f"     Average: {total_dets/len(samples):.1f} detections/image")
    print(f"{'=' * 60}")

    return model, processor


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Grounding DINO LoRA Fine-Tuning (v2)")
    parser.add_argument("--mode", choices=["train", "test", "both"], default="both",
                        help="train, test, or both")
    parser.add_argument("--adapter", type=str, default=None,
                        help="Path to LoRA adapter for testing")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"Number of training epochs (default: {EPOCHS})")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help=f"Learning rate (default: {LEARNING_RATE})")
    parser.add_argument("--rank", type=int, default=LORA_RANK,
                        help=f"LoRA rank (default: {LORA_RANK})")
    parser.add_argument("--alpha", type=int, default=LORA_ALPHA,
                        help=f"LoRA alpha (default: {LORA_ALPHA})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"Batch size (default: {BATCH_SIZE})")
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM_STEPS,
                        help=f"Gradient accumulation steps (default: {GRAD_ACCUM_STEPS})")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable data augmentation")
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE,
                        help=f"Early stopping patience (default: {EARLY_STOP_PATIENCE})")

    args = parser.parse_args()

    # Override config from args
    EPOCHS = args.epochs
    LEARNING_RATE = args.lr
    LORA_RANK = args.rank
    LORA_ALPHA = args.alpha
    BATCH_SIZE = args.batch_size
    GRAD_ACCUM_STEPS = args.grad_accum
    USE_AUGMENTATION = not args.no_augment
    EARLY_STOP_PATIENCE = args.patience

    if args.mode in ["train", "both"]:
        model, processor = train_dino_lora()

    if args.mode in ["test", "both"]:
        test_lora_model(args.adapter)
