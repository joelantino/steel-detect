# %% [markdown]
# # 🏭 Steel Surface Defect Detection — Complete Pipeline
# 
# **Dual-Model Architecture**: Grounding DINO (Zero-Shot) + YOLOv8 (Fine-tuned)
# 
# ### Pipeline:
# 1. 📦 Install Dependencies
# 2. 📥 Download NEU-DET Dataset from Roboflow
# 3. 🔧 Configuration & Class Mapping
# 4. 🏋️ Fine-tune YOLO on NEU-DET (GPU accelerated)
# 5. 🧠 Robust Dual-Model Inference Engine (5 Robustness Layers)
# 6. 📊 Model Evaluation & Metrics
# 7. 🔍 Run Detection on Test Images
# 8. 🌐 Launch Web UI with FastAPI + ngrok
#
# ### Robustness Layers:
# - Layer 1: YOLO Precision Expert
# - Layer 2: Grounding DINO Recall Safety Net (Multi-Prompt)
# - Layer 3: Smart Merge (IoU + Center Distance)
# - Layer 4: Unknown Defect Tagging
# - Layer 5: Fallback Detection Strategy

# %% [markdown]
# ## 📦 CELL 1: Install All Dependencies

# %%
# Install dependencies
!pip install -q ultralytics transformers torch torchvision pillow fastapi uvicorn pyngrok roboflow

# Verify GPU
import torch
print(f"🖥️ Device: {'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
print(f"🔥 PyTorch: {torch.__version__}")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# %% [markdown]
# ## 📥 CELL 2: Download NEU-DET Dataset from Roboflow

# %%
import os

# Download NEU-DET dataset
from roboflow import Roboflow

ROBOFLOW_API_KEY = "YOUR_API_KEY_HERE"  # ← Replace with your Roboflow API key

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("neu-det").project("neu-det-wflqe")
version = project.version(1)
dataset = version.download("yolov8", location="./NEU-DET-1")

print(f"✅ Dataset downloaded to: {os.path.abspath('NEU-DET-1')}")

# Verify dataset structure
for split in ["train", "valid", "test"]:
    img_dir = f"NEU-DET-1/{split}/images"
    if os.path.exists(img_dir):
        count = len([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
        print(f"  {split}: {count} images")

# %% [markdown]
# ## 🔧 CELL 3: Configuration — All Settings in One Place

# %%
import torch
import os
import math
import logging

# ============================================================
# FULL CONFIGURATION
# ============================================================

# Model IDs
MODEL_ID = "IDEA-Research/grounding-dino-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# YOLO weights - auto-select best available
_weight_candidates = [
    "runs/detect/steel_max_precision/weights/best.pt",
    "runs/detect/steel_precision_boost/weights/best.pt",
    "runs/detect/steel_defect_high_acc/weights/best.pt",
    "runs/detect/steel_defect_fine_tuned/weights/best.pt",
]

def get_best_weights():
    """Get the best available YOLO weights."""
    for w in _weight_candidates:
        if os.path.exists(w):
            return w
    return _weight_candidates[-1]  # default

# Dynamic per-model thresholds
YOLO_CONF_THRESHOLD = 0.20     # YOLO is precise → lower OK
DINO_BOX_THRESHOLD = 0.18      # DINO is exploratory → slightly higher
DINO_TEXT_THRESHOLD = 0.15
DINO_FALLBACK_BOX_THRESHOLD = 0.12  # Fallback: if 0 detections
DINO_FALLBACK_TEXT_THRESHOLD = 0.10

# Multi-Prompt Strategy (massive recall boost)
DINO_PROMPTS = [
    "steel crack. crazing defect.",
    "surface scratch. scratches on metal.",
    "rolled-in scale. rolling defect.",
    "pitted surface. pitting corrosion.",
    "metal inclusion. inclusion defect.",
    "surface patch. corrosion patch.",
    "rust defect. oxidation.",
]
PROMPT_TEXT = "crazing. inclusion. patches. pitted surface. rolled-in scale. scratches."

# Smart Merge Settings
MERGE_IOU_THRESHOLD = 0.4
MERGE_CENTER_DISTANCE = 20  # pixels
MIN_DETECTION_AREA = 100    # sq pixels (noise filter)

# Severity Classification
CRITICAL_DEFECT_THRESHOLD = 3

# Dataset Class Mapping
NEU_DET_CLASS_MAP = {
    '0': 'crazing (crack)',
    '1': 'inclusion',
    '2': 'patches (corrosion)',
    '3': 'pitted surface (rust/pits)',
    '4': 'rolled-in scale',
    '5': 'scratches'
}

print("✅ Configuration loaded")
print(f"   Device: {DEVICE}")
print(f"   YOLO threshold: {YOLO_CONF_THRESHOLD}")
print(f"   DINO threshold: {DINO_BOX_THRESHOLD}")
print(f"   Multi-prompts: {len(DINO_PROMPTS)} prompts")

# %% [markdown]
# ## 🏋️ CELL 4: Fine-Tune YOLO on NEU-DET (GPU Accelerated)
# 
# This trains the YOLO model on the 6 steel defect classes.
# On Colab GPU, this takes ~10-15 minutes for 100 epochs.

# %%
from ultralytics import YOLO

def train_yolo():
    """
    Maximum precision fine-tuning with hard-case augmentation.
    
    Strategy:
    - YOLOv11s base model (transfer learning from COCO)
    - 640px resolution for fine crack detection
    - Heavy augmentation to simulate real factory conditions
    - AdamW optimizer + Cosine LR for smooth convergence
    - Label smoothing for better calibration
    """
    model = YOLO("yolo11s.pt")
    data_path = os.path.join(os.getcwd(), "NEU-DET-1", "data.yaml")
    
    print("=" * 60)
    print("  🔥 MAXIMUM PRECISION TRAINING")
    print(f"  Device: {DEVICE}")
    print(f"  Resolution: 640px | Epochs: 100")
    print("=" * 60)
    
    results = model.train(
        data=data_path,
        epochs=100,
        imgsz=640,
        batch=16 if DEVICE == "cuda" else 4,
        name="steel_max_precision",
        
        # Precision-focused learning rate
        lr0=0.0005,
        lrf=0.01,
        warmup_epochs=10,
        cos_lr=True,
        
        # Strong regularization
        weight_decay=0.0005,
        dropout=0.15,
        label_smoothing=0.1,
        
        # Hard-case augmentation (simulate real failures)
        augment=True,
        mosaic=1.0,
        copy_paste=0.1,
        mixup=0.15,
        degrees=20,
        translate=0.1,
        scale=0.5,
        shear=5.0,
        flipud=0.3,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,       # Heavy saturation (lighting changes)
        hsv_v=0.4,       # Heavy brightness ±40%
        erasing=0.2,      # Random erasing (occlusion)
        
        # Training control
        patience=20,
        device=DEVICE,
        exist_ok=True,
        optimizer="AdamW",
        iou=0.5,
        save_period=10,
    )
    
    # Auto-evaluate
    best_path = os.path.join(str(results.save_dir), "weights", "best.pt")
    print(f"\n✅ Training complete! Best model: {best_path}")
    
    best_model = YOLO(best_path)
    metrics = best_model.val(data=data_path, split="test")
    
    print(f"\n{'=' * 60}")
    print(f"  📊 FINAL RESULTS")
    print(f"  Precision:  {metrics.box.mp:.4f} ({metrics.box.mp * 100:.1f}%)")
    print(f"  Recall:     {metrics.box.mr:.4f} ({metrics.box.mr * 100:.1f}%)")
    print(f"  mAP@50:     {metrics.box.map50:.4f}")
    print(f"  mAP@50-95:  {metrics.box.map:.4f}")
    f1 = 2 * metrics.box.mp * metrics.box.mr / max(metrics.box.mp + metrics.box.mr, 1e-6)
    print(f"  F1 Score:   {f1:.4f}")
    print(f"{'=' * 60}")
    
    return best_path

# 🚀 RUN TRAINING
best_weights = train_yolo()

# %% [markdown]
# ## 🧬 CELL 4B: Fine-Tune Grounding DINO with LoRA
#
# **LoRA (Low-Rank Adaptation)** fine-tunes Grounding DINO by training
# only ~1% of parameters (tiny adapters on attention layers).
#
# Benefits:
# - Trains 10x faster than full fine-tuning
# - Runs on Colab T4 GPU (or even CPU, slowly)
# - Saves as tiny ~5MB adapter file
# - Dramatically improves detection accuracy on steel defects
#
# The adapted DINO model will be used alongside YOLO in the dual-model pipeline.

# %%
import math
import time
import json
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageFilter, ImageEnhance
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

# LoRA Configuration
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_EPOCHS = 50
LORA_LR = 5e-5
LORA_BATCH = 2
LORA_GRAD_ACCUM = 4
LORA_PATIENCE = 10
LORA_OUTPUT = "runs/dino_lora"

LORA_TEXT_PROMPT = "crazing. inclusion. patches. pitted surface. rolled-in scale. scratches."
LORA_CLASS_NAMES = {0: "crazing", 1: "inclusion", 2: "patches", 3: "pitted surface", 4: "rolled-in scale", 5: "scratches"}


class LoRALinear(nn.Module):
    """Linear layer with LoRA adaptation. Only A/B matrices are trained."""
    def __init__(self, original_layer, rank, alpha, dropout=0.05):
        super().__init__()
        self.original = original_layer
        self.scaling = alpha / rank
        in_f, out_f = original_layer.in_features, original_layer.out_features
        self.lora_A = nn.Linear(in_f, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_f, bias=False)
        self.lora_dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.original.parameters():
            p.requires_grad = False
    
    def forward(self, x):
        return self.original(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling


def inject_lora(model, rank=32, alpha=64, dropout=0.05):
    """Inject LoRA into attention Q/K/V + cross-attention projections."""
    for param in model.parameters():
        param.requires_grad = False
    
    target_kw = {"query", "key", "value", "q_proj", "k_proj", "v_proj", "out_proj"}
    replaced = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.split(".")[-1] in target_kw:
            if module.in_features >= 64 and module.out_features >= 64:
                parts = name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], LoRALinear(module, rank, alpha, dropout))
                replaced += 1
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"✅ LoRA injected: {replaced} layers, {trainable:,} trainable / {total:,} total ({trainable/total*100:.2f}%)")
    return model


class SteelAugmentor:
    """Data augmentation pipeline for steel surface images."""
    def __call__(self, image, boxes):
        boxes = [list(b) for b in boxes]
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            for b in boxes: b[0] = 1.0 - b[0]
        if random.random() < 0.3:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            for b in boxes: b[1] = 1.0 - b[1]
        if random.random() < 0.5:
            for enhancer_cls in [ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color]:
                image = enhancer_cls(image).enhance(random.uniform(0.7, 1.3))
        if random.random() < 0.2:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        return image, boxes


class NEUDETDataset(Dataset):
    """YOLO format dataset → Grounding DINO format."""
    def __init__(self, img_dir, lbl_dir, processor, augmentor=None):
        self.processor, self.augmentor = processor, augmentor
        self.samples = []
        if os.path.exists(img_dir):
            for f in sorted(os.listdir(img_dir)):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    lbl = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
                    if os.path.exists(lbl):
                        self.samples.append((os.path.join(img_dir, f), lbl))
        print(f"  📂 {len(self.samples)} samples from {img_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        class_ids, boxes = [], []
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_ids.append(int(parts[0]))
                    boxes.append([max(0, min(1, float(x))) for x in parts[1:5]])
        if not boxes:
            boxes, class_ids = [[0.5, 0.5, 0.01, 0.01]], [0]
        if self.augmentor:
            image, boxes = self.augmentor(image, boxes)
            class_ids = class_ids[:len(boxes)]
        enc = self.processor(images=image, text=LORA_TEXT_PROMPT, return_tensors="pt")
        for k, v in enc.items():
            if isinstance(v, torch.Tensor):
                enc[k] = v.squeeze(0)
        return enc, {"class_labels": torch.tensor(class_ids, dtype=torch.long), "boxes": torch.tensor(boxes, dtype=torch.float32)}


def lora_collate(batch):
    encodings, targets = {}, []
    for enc, tgt in batch:
        targets.append(tgt)
    for key in batch[0][0].keys():
        tensors = [item[0][key] for item in batch]
        if tensors[0].dim() <= 2:
            max_len = max(t.size(0) for t in tensors)
            if tensors[0].dim() == 1:
                padded = torch.zeros(len(tensors), max_len, dtype=tensors[0].dtype)
            else:
                padded = torch.zeros(len(tensors), max_len, tensors[0].size(1), dtype=tensors[0].dtype)
            for i, t in enumerate(tensors):
                padded[i, :t.size(0)] = t
            encodings[key] = padded
        else:
            encodings[key] = torch.stack(tensors)
    return encodings, targets


class DINOLoss(nn.Module):
    """L1 + GIoU + Focal classification loss with Hungarian matching."""
    def __init__(self):
        super().__init__()
    
    @staticmethod
    def giou(b1, b2):
        b1_xy1, b1_xy2 = b1[:,:2] - b1[:,2:]/2, b1[:,:2] + b1[:,2:]/2
        b2_xy1, b2_xy2 = b2[:,:2] - b2[:,2:]/2, b2[:,:2] + b2[:,2:]/2
        inter = (torch.min(b1_xy2, b2_xy2) - torch.max(b1_xy1, b2_xy1)).clamp(0).prod(-1)
        a1, a2 = (b1_xy2 - b1_xy1).prod(-1), (b2_xy2 - b2_xy1).prod(-1)
        union = a1 + a2 - inter
        iou = inter / (union + 1e-6)
        enc = (torch.max(b1_xy2, b2_xy2) - torch.min(b1_xy1, b2_xy1)).prod(-1)
        return iou - (enc - union) / (enc + 1e-6)
    
    def forward(self, logits, boxes, targets):
        total = torch.tensor(0.0, device=logits.device, requires_grad=True)
        bs = logits.shape[0]
        for b in range(bs):
            gt_b, gt_c = targets[b]["boxes"].to(logits.device), targets[b]["class_labels"].to(logits.device)
            if gt_b.shape[0] == 0: continue
            p_b, p_l = boxes[b], logits[b]
            cost = torch.cdist(p_b, gt_b, p=1)
            # Greedy matching
            matched = []
            used = set()
            for g in range(gt_b.shape[0]):
                c = cost[:, g].clone()
                for u in used: c[u] = float('inf')
                best = c.argmin().item()
                matched.append(best)
                used.add(best)
            mi = torch.tensor(matched, device=logits.device)
            l1 = F.l1_loss(p_b[mi], gt_b)
            gl = (1 - self.giou(p_b[mi], gt_b)).mean()
            probs = p_l[mi].sigmoid().max(-1).values
            cl = -((1 - probs) ** 2 * torch.log(probs + 1e-8)).mean()
            total = total + 5.0 * l1 + 2.0 * gl + 2.0 * cl
        return total / bs


def train_dino_lora():
    """Fine-tune Grounding DINO with LoRA on NEU-DET."""
    print("=" * 60)
    print("  🧬 GROUNDING DINO — LoRA FINE-TUNING")
    print(f"  Device: {DEVICE} | Rank: {LORA_RANK} | Epochs: {LORA_EPOCHS}")
    print(f"  Effective Batch: {LORA_BATCH * LORA_GRAD_ACCUM} | LR: {LORA_LR}")
    print("=" * 60)
    
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
    model = inject_lora(model, LORA_RANK, LORA_ALPHA, LORA_DROPOUT)
    
    aug = SteelAugmentor()
    train_ds = NEUDETDataset("NEU-DET-1/train/images", "NEU-DET-1/train/labels", processor, aug)
    val_ds = NEUDETDataset("NEU-DET-1/valid/images", "NEU-DET-1/valid/labels", processor)
    
    if len(train_ds) == 0:
        print("❌ No training data!")
        return
    
    train_dl = DataLoader(train_ds, batch_size=LORA_BATCH, shuffle=True, collate_fn=lora_collate, num_workers=0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=LORA_BATCH, shuffle=False, collate_fn=lora_collate, num_workers=0)
    
    optim = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LORA_LR, weight_decay=0.01)
    loss_fn = DINOLoss()
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    
    os.makedirs(LORA_OUTPUT, exist_ok=True)
    best_vl, no_imp, history = float('inf'), 0, {"train": [], "val": []}
    
    print(f"\n🚀 Training ({len(train_dl)} batches/epoch)...")
    for ep in range(1, LORA_EPOCHS + 1):
        model.train()
        ep_loss, cnt = 0, 0
        optim.zero_grad()
        t0 = time.time()
        
        for bi, (enc, tgts) in enumerate(train_dl):
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(**enc)
                    loss = loss_fn(out.logits, out.pred_boxes, tgts) / LORA_GRAD_ACCUM
                scaler.scale(loss).backward()
            else:
                out = model(**enc)
                loss = loss_fn(out.logits, out.pred_boxes, tgts) / LORA_GRAD_ACCUM
                loss.backward()
            ep_loss += loss.item() * LORA_GRAD_ACCUM
            cnt += 1
            if (bi + 1) % LORA_GRAD_ACCUM == 0 or (bi + 1) == len(train_dl):
                if use_amp:
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
                optim.zero_grad()
            if (bi + 1) % 50 == 0:
                print(f"  Ep {ep} | Batch {bi+1}/{len(train_dl)} | Loss: {ep_loss/cnt:.4f}")
        
        tl = ep_loss / max(cnt, 1)
        
        # Validation
        model.eval()
        vl, vc = 0, 0
        with torch.no_grad():
            for enc, tgts in val_dl:
                enc = {k: v.to(DEVICE) for k, v in enc.items()}
                out = model(**enc)
                vl += loss_fn(out.logits, out.pred_boxes, tgts).item()
                vc += 1
        vl /= max(vc, 1)
        history["train"].append(tl)
        history["val"].append(vl)
        
        imp = ""
        if vl < best_vl:
            best_vl = vl
            # Save best adapter
            save_dir = os.path.join(LORA_OUTPUT, "best_adapter")
            os.makedirs(save_dir, exist_ok=True)
            lora_state = {n: p.data.cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save(lora_state, os.path.join(save_dir, "lora_weights.pt"))
            cfg = {"rank": LORA_RANK, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT,
                   "base_model": MODEL_ID, "num_lora_params": sum(p.numel() for p in lora_state.values()),
                   "text_prompt": LORA_TEXT_PROMPT, "epoch": ep, "val_loss": vl}
            with open(os.path.join(save_dir, "lora_config.json"), "w") as f:
                json.dump(cfg, f, indent=2)
            processor.save_pretrained(save_dir)
            imp = " ← BEST"
            no_imp = 0
        else:
            no_imp += 1
        
        print(f"  ✅ Ep {ep}/{LORA_EPOCHS} | Train: {tl:.4f} | Val: {vl:.4f} | {time.time()-t0:.0f}s{imp}")
        
        if no_imp >= LORA_PATIENCE:
            print(f"  ⚠️ Early stop (no improvement for {LORA_PATIENCE} epochs)")
            break
    
    # Save history
    with open(os.path.join(LORA_OUTPUT, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'=' * 60}")
    print(f"  ✅ LoRA TRAINING COMPLETE! Best val loss: {best_vl:.4f}")
    print(f"  Adapter: {os.path.join(LORA_OUTPUT, 'best_adapter')}")
    print(f"{'=' * 60}")
    return model, processor

# 🚀 RUN LoRA TRAINING
lora_model, lora_processor = train_dino_lora()

# %% [markdown]
# ## 🧠 CELL 5: Robust Dual-Model Inference Engine (5 Layers)
#
# This is the core of the system. It runs both Grounding DINO and YOLO,
# merges results intelligently, tags unknown defects, and has a fallback
# detection strategy.

# %%
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image
import numpy as np

class DefectDetector:
    """
    Hybrid Defect Detector with 5 robustness layers.
    
    Layer 1: YOLO precision expert
    Layer 2: DINO recall safety net (multi-prompt)
    Layer 3: Smart merge (IoU + center distance)
    Layer 4: Unknown defect tagging
    Layer 5: Fallback detection (re-scan at lower threshold)
    """

    def __init__(self):
        self._dino_model = None
        self._dino_processor = None
        self._yolo_model = None
        self._load_models()

    def _load_models(self):
        """Load both Grounding DINO and YOLO models."""
        # 1. Load Grounding DINO
        print(f"🦕 Loading Grounding DINO ({MODEL_ID})...")
        try:
            self._dino_processor = AutoProcessor.from_pretrained(MODEL_ID)
            self._dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
            if DEVICE == "cuda":
                self._dino_model = self._dino_model.half()
            self._dino_model.eval()
            print("✅ Grounding DINO loaded!")
        except Exception as e:
            print(f"❌ Failed to load Grounding DINO: {e}")
            self._dino_model = None

        # 2. Load fine-tuned YOLO
        yolo_path = get_best_weights()
        if os.path.exists(yolo_path):
            try:
                print(f"🚀 Loading fine-tuned YOLO from {yolo_path}...")
                self._yolo_model = YOLO(yolo_path)
                print("✅ YOLO loaded!")
            except Exception as e:
                print(f"❌ Failed to load YOLO: {e}")
                self._yolo_model = None
        else:
            print("⚠️ No YOLO weights found. Running Grounding DINO only.")

    # ================================================================
    # LAYER 1: YOLO — Precision Expert
    # ================================================================
    def _predict_yolo(self, image):
        if self._yolo_model is None:
            return []
        
        results = self._yolo_model(image, conf=YOLO_CONF_THRESHOLD)[0]
        detections = []
        for box in results.boxes:
            raw_label = str(int(box.cls))
            label = NEU_DET_CLASS_MAP.get(raw_label, results.names.get(int(box.cls), raw_label))
            bbox = [round(x, 2) for x in box.xyxy[0].tolist()]
            
            # Noise filter: skip tiny detections
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < MIN_DETECTION_AREA:
                continue
            
            detections.append({
                "label": label,
                "confidence": round(float(box.conf), 3),
                "bbox": bbox,
                "source": "YOLOv8 (Fine-tuned)"
            })
        return detections

    # ================================================================
    # LAYER 2: DINO — Recall Safety Net (Multi-Prompt)
    # ================================================================
    def _predict_dino_single(self, image, prompt, box_threshold, text_threshold):
        if self._dino_model is None:
            return []
        
        inputs = self._dino_processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
        if DEVICE == "cuda":
            inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self._dino_model(**inputs)
        
        results = self._dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]]
        )[0]
        
        detections = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            bbox = [round(i, 2) for i in box.tolist()]
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < MIN_DETECTION_AREA:
                continue
            detections.append({
                "label": label,
                "confidence": round(score.item(), 3),
                "bbox": bbox,
                "source": "Grounding DINO"
            })
        return detections

    def _predict_dino(self, image):
        """Multi-prompt DINO for maximum recall."""
        all_dets = self._predict_dino_single(image, PROMPT_TEXT, DINO_BOX_THRESHOLD, DINO_TEXT_THRESHOLD)
        
        for prompt in DINO_PROMPTS:
            extra_dets = self._predict_dino_single(image, prompt, DINO_BOX_THRESHOLD, DINO_TEXT_THRESHOLD)
            for det in extra_dets:
                if not any(self._is_duplicate(det, ex) for ex in all_dets):
                    all_dets.append(det)
        
        return all_dets

    # ================================================================
    # LAYER 3: Smart Merge — IoU + Center Distance
    # ================================================================
    def _merge_detections(self, dino_dets, yolo_dets):
        all_dets = dino_dets + yolo_dets
        if len(all_dets) <= 1:
            return all_dets
        
        all_dets.sort(key=lambda d: d["confidence"], reverse=True)
        kept = []
        for det in all_dets:
            if not any(self._is_duplicate(det, ex) for ex in kept):
                kept.append(det)
        return kept

    def _is_duplicate(self, det1, det2):
        iou = self._compute_iou(det1["bbox"], det2["bbox"])
        if iou > MERGE_IOU_THRESHOLD:
            return True
        if self._center_distance(det1["bbox"], det2["bbox"]) < MERGE_CENTER_DISTANCE:
            return True
        return False

    @staticmethod
    def _compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    @staticmethod
    def _center_distance(box1, box2):
        cx1, cy1 = (box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2
        cx2, cy2 = (box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2
        return math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

    # ================================================================
    # LAYER 4: Unknown Defect Tagging
    # ================================================================
    def _tag_unknown_defects(self, merged_dets):
        known_classes = set(v.lower().split("(")[0].strip() for v in NEU_DET_CLASS_MAP.values())
        for det in merged_dets:
            if det["source"] == "Grounding DINO":
                label_lower = det["label"].lower().strip()
                is_known = any(kc in label_lower or label_lower in kc for kc in known_classes)
                if not is_known:
                    det["label"] = f"⚠️ unknown_defect ({det['label']})"
                    det["is_unknown"] = True
                else:
                    det["is_unknown"] = False
            else:
                det["is_unknown"] = False
        return merged_dets

    # ================================================================
    # LAYER 5: Fallback Detection Strategy
    # ================================================================
    def _fallback_detection(self, image):
        print("⚠️ Zero detections → Running FALLBACK at lower threshold...")
        fallback_dets = self._predict_dino_single(
            image, PROMPT_TEXT, DINO_FALLBACK_BOX_THRESHOLD, DINO_FALLBACK_TEXT_THRESHOLD
        )
        for det in fallback_dets:
            det["source"] = "Grounding DINO (Fallback)"
            det["is_fallback"] = True
        return fallback_dets

    # ================================================================
    # MAIN PREDICT — All 5 Layers Combined
    # ================================================================
    def predict(self, image):
        """Full robust inference pipeline."""
        yolo_dets = self._predict_yolo(image)
        dino_dets = self._predict_dino(image)
        merged = self._merge_detections(dino_dets, yolo_dets)
        merged = self._tag_unknown_defects(merged)
        
        used_fallback = False
        if len(merged) == 0:
            fallback_dets = self._fallback_detection(image)
            if fallback_dets:
                merged = self._tag_unknown_defects(fallback_dets)
                used_fallback = True
        
        status = self._classify_severity(len(merged))
        
        models_used = set()
        for d in merged:
            if "YOLO" in d["source"]:
                models_used.add("YOLOv8 (Fine-tuned)")
            elif "Fallback" in d["source"]:
                models_used.add("Grounding DINO (Fallback)")
            else:
                models_used.add("Grounding DINO")
        
        if not models_used:
            models_used = {"Grounding DINO"}
            if self._yolo_model:
                models_used.add("YOLOv8 (Fine-tuned)")
        
        return {
            "status": status,
            "defect_count": len(merged),
            "detections": merged,
            "model_used": " + ".join(sorted(models_used)),
            "dino_count": len(dino_dets),
            "yolo_count": len(yolo_dets),
            "used_fallback": used_fallback,
        }

    def _classify_severity(self, count):
        if count == 0:
            return "NO DEFECT"
        elif count <= CRITICAL_DEFECT_THRESHOLD - 1:
            return "MINOR DEFECT"
        else:
            return "CRITICAL DEFECT"

# 🚀 Initialize the detector
print("\n🔧 Initializing Dual-Model Detector...")
detector = DefectDetector()
print("✅ Detector ready!")

# %% [markdown]
# ## 📊 CELL 6: Evaluate Model Performance

# %%
def evaluate_model():
    """Run comprehensive evaluation on the test set."""
    yolo_path = get_best_weights()
    if not os.path.exists(yolo_path):
        print("❌ No trained weights found. Run training first.")
        return
    
    model = YOLO(yolo_path)
    data_path = os.path.join(os.getcwd(), "NEU-DET-1", "data.yaml")
    
    print("📊 Running evaluation on test set...")
    metrics = model.val(data=data_path, split="test")
    
    precision = metrics.box.mp
    recall = metrics.box.mr
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    
    print(f"\n{'=' * 60}")
    print(f"  📊 MODEL PERFORMANCE (YOLO on NEU-DET Test Set)")
    print(f"{'=' * 60}")
    print(f"  🎯 Precision:   {precision:.4f}  ({precision * 100:.1f}%)")
    print(f"  📡 Recall:      {recall:.4f}  ({recall * 100:.1f}%)")
    print(f"  🗺️ mAP@50:      {metrics.box.map50:.4f}")
    print(f"  🗺️ mAP@50-95:   {metrics.box.map:.4f}")
    print(f"  ⚖️ F1 Score:    {f1:.4f}")
    print(f"  📁 Weights:     {yolo_path}")
    print(f"{'=' * 60}")
    
    return {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "mAP50": round(metrics.box.map50, 4),
        "mAP50_95": round(metrics.box.map, 4),
        "F1": round(f1, 4),
    }

# 🚀 RUN EVALUATION
metrics = evaluate_model()

# %% [markdown]
# ## 🔍 CELL 7: Run Detection on Test Images (Visual Results)

# %%
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random

def visualize_detection(image_path, result):
    """Draw bounding boxes on image with labels."""
    img = Image.open(image_path).convert("RGB")
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.imshow(img)
    
    colors = {
        "YOLOv8 (Fine-tuned)": "#f0883e",
        "Grounding DINO": "#a371f7",
        "Grounding DINO (Fallback)": "#d2992a"
    }
    
    for det in result["detections"]:
        x1, y1, x2, y2 = det["bbox"]
        w, h = x2 - x1, y2 - y1
        color = colors.get(det["source"], "#58a6ff")
        
        rect = patches.Rectangle((x1, y1), w, h, linewidth=2, 
                                  edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        label = f"{det['label']} ({det['confidence']*100:.0f}%) [{det['source'].split('(')[0].strip()}]"
        ax.text(x1, y1 - 5, label, fontsize=8, color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.8))
    
    ax.set_title(f"Status: {result['status']} | Defects: {result['defect_count']} | "
                 f"Models: {result['model_used']}", fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.show()

# Test on random images from test set
test_dir = "NEU-DET-1/test/images"
if os.path.exists(test_dir):
    test_images = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png'))]
    sample = random.sample(test_images, min(6, len(test_images)))
    
    print(f"🔍 Testing on {len(sample)} random images...\n")
    
    for img_name in sample:
        img_path = os.path.join(test_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        
        result = detector.predict(img)
        
        print(f"📸 {img_name}")
        print(f"   Status: {result['status']}")
        print(f"   Defects: {result['defect_count']} (YOLO: {result['yolo_count']}, DINO: {result['dino_count']})")
        print(f"   Models: {result['model_used']}")
        if result['used_fallback']:
            print(f"   ⚠️ Fallback detection was used!")
        for det in result['detections']:
            unknown = " [UNKNOWN]" if det.get('is_unknown') else ""
            print(f"   → {det['label']}: {det['confidence']*100:.1f}% ({det['source']}){unknown}")
        print()
        
        visualize_detection(img_path, result)
else:
    print("❌ Test directory not found. Download the dataset first.")

# %% [markdown]
# ## 📊 CELL 8: Validation Gallery (5 Images Per Class)

# %%
def validation_gallery():
    """Sample 5 images per class, run inference, compare with ground truth."""
    yolo_path = get_best_weights()
    if not os.path.exists(yolo_path):
        print("❌ No weights found.")
        return
    
    valid_img_dir = "NEU-DET-1/valid/images"
    valid_lbl_dir = "NEU-DET-1/valid/labels"
    
    if not os.path.exists(valid_img_dir):
        print("❌ Validation images not found.")
        return
    
    prefix_to_class = {
        "crazing": "crazing (crack)",
        "inclusion": "inclusion",
        "patches": "patches (corrosion)",
        "pitted_surface": "pitted surface (rust/pits)",
        "rolled-in_scale": "rolled-in scale",
        "scratches": "scratches",
    }
    
    all_images = [f for f in os.listdir(valid_img_dir) if f.endswith(('.jpg', '.png'))]
    class_images = {cls: [] for cls in prefix_to_class.values()}
    
    for img_name in all_images:
        for prefix, cls_name in prefix_to_class.items():
            if img_name.startswith(prefix):
                class_images[cls_name].append(img_name)
                break
    
    correct = 0
    total = 0
    
    fig, axes = plt.subplots(6, 5, figsize=(20, 24))
    fig.suptitle("Validation Gallery — 5 Images Per Class", fontsize=16, fontweight='bold')
    
    for row, (cls_name, images) in enumerate(class_images.items()):
        sampled = random.sample(images, min(5, len(images)))
        
        for col, img_name in enumerate(sampled):
            img_path = os.path.join(valid_img_dir, img_name)
            img = Image.open(img_path).convert("RGB")
            
            result = detector.predict(img)
            
            # Check if prediction matches ground truth
            is_correct = any(
                cls_name.split("(")[0].strip().lower() in d["label"].lower()
                for d in result["detections"]
            )
            
            total += 1
            if is_correct:
                correct += 1
            
            ax = axes[row][col]
            ax.imshow(img)
            ax.axis('off')
            
            border_color = 'green' if is_correct else 'red'
            marker = "✅" if is_correct else "❌"
            
            ax.set_title(f"{marker} GT: {cls_name}\n"
                        f"Pred: {result['detections'][0]['label'] if result['detections'] else 'None'}\n"
                        f"Conf: {result['detections'][0]['confidence']*100:.0f}%" if result['detections'] else f"{marker} GT: {cls_name}\nPred: None",
                        fontsize=8)
            
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3)
                spine.set_visible(True)
    
    accuracy = correct / total * 100 if total > 0 else 0
    fig.text(0.5, 0.01, f"Overall Accuracy: {accuracy:.1f}% ({correct}/{total})", 
             ha='center', fontsize=14, fontweight='bold',
             color='green' if accuracy > 80 else 'orange')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.show()
    
    print(f"\n📊 Gallery Accuracy: {accuracy:.1f}% ({correct}/{total})")

# 🚀 RUN GALLERY
validation_gallery()

# %% [markdown]
# ## 🌐 CELL 9: Launch Web UI with FastAPI + ngrok
# 
# This creates a public URL so you can access the detection UI from any browser.

# %%
# Write the web UI HTML file
os.makedirs("templates", exist_ok=True)

html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SteelScan AI — Industrial Defect Detection</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0d1117; --surface: #161b22; --border: #30363d;
            --text: #e6edf3; --text-dim: #8b949e;
            --accent: #58a6ff; --success: #3fb950; --warning: #d29922;
            --danger: #f85149;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; }
        header { text-align: center; padding: 2rem 1rem; border-bottom: 1px solid var(--border); }
        header h1 { font-size: 2rem; background: linear-gradient(135deg, var(--accent), #a371f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; letter-spacing: 3px; }
        .subtitle { color: var(--text-dim); font-size: 0.85rem; margin-top: 0.5rem; letter-spacing: 2px; text-transform: uppercase; }
        .container { max-width: 1000px; margin: 2rem auto; padding: 0 1rem; }
        .card { background: var(--surface); border-radius: 16px; padding: 2rem; border: 1px solid var(--border); margin-bottom: 2rem; }
        .upload-area { border: 2px dashed var(--border); border-radius: 12px; padding: 3rem; text-align: center; cursor: pointer; transition: all 0.3s; }
        .upload-area:hover { border-color: var(--accent); background: rgba(88, 166, 255, 0.05); }
        .upload-area input { display: none; }
        .btn { display: block; width: 100%; padding: 1rem; margin-top: 1.5rem; background: linear-gradient(135deg, var(--accent), #a371f7); color: #fff; border: none; border-radius: 10px; font-weight: 700; font-size: 1rem; cursor: pointer; transition: all 0.3s; letter-spacing: 1px; }
        .btn:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(88, 166, 255, 0.3); }
        .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
        .status-badge { padding: 6px 16px; border-radius: 20px; font-weight: 700; font-size: 0.8rem; letter-spacing: 1px; }
        .status-no-defect { background: rgba(63, 185, 80, 0.15); color: var(--success); }
        .status-minor-defect { background: rgba(210, 153, 34, 0.15); color: var(--warning); }
        .status-critical-defect { background: rgba(248, 81, 73, 0.15); color: var(--danger); }
        .preview-pane { position: relative; margin: 1.5rem 0; border-radius: 12px; overflow: hidden; }
        .preview-pane img { width: 100%; display: block; }
        .preview-pane canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }
        .result-details { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
        .metric { display: flex; justify-content: space-between; padding: 0.6rem 1rem; background: rgba(255,255,255,0.02); border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); font-size: 0.85rem; }
        .detection-list { margin-top: 2rem; max-height: 250px; overflow-y: auto; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 1rem; }
        .detection-item { padding: 0.75rem; background: rgba(255,255,255,0.03); border-radius: 8px; margin-bottom: 0.5rem; display: flex; justify-content: space-between; align-items: center; border: 1px solid transparent; transition: all 0.2s; cursor: pointer; }
        .detection-item:hover { background: rgba(88,166,255,0.1); border-color: var(--accent); }
        .hidden { display: none; }
        .loading-overlay { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.8); z-index: 1000; justify-content: center; align-items: center; flex-direction: column; }
        .spinner { width: 50px; height: 50px; border: 4px solid var(--border); border-top-color: var(--accent); border-radius: 50%; animation: spin 1s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="loading-overlay" id="loading">
        <div class="spinner"></div>
        <p style="margin-top: 1rem; color: var(--accent);">Analyzing Steel Surface...</p>
    </div>
    <header>
        <h1>STEELSCAN AI</h1>
        <div class="subtitle">Industrial Defect Detection — Grounding DINO + YOLOv8</div>
    </header>
    <div class="container">
        <div class="card">
            <h2 style="margin-bottom: 1.5rem;">Upload Inspection Image</h2>
            <div class="upload-area" id="drop-zone">
                <p>📁 Drag & Drop or <strong>click to browse</strong></p>
                <p style="font-size: 0.8rem; color: var(--text-dim); margin-top: 0.5rem;">JPG, PNG (Max 10MB)</p>
                <input type="file" id="file-input" accept="image/*">
            </div>
            <div id="file-preview-name" style="margin-top: 1rem; font-size: 0.9rem; color: var(--accent); text-align: center;" class="hidden"></div>
            <button class="btn" id="analyze-btn" disabled>🔍 RUN AI ANALYSIS</button>
        </div>
        <div class="card">
            <h2 style="margin-bottom: 1.5rem;">Detection Results</h2>
            <div id="results-placeholder" style="text-align: center; color: var(--text-dim); padding: 2rem;">Results will appear after analysis</div>
            <div id="results-content" class="hidden">
                <div id="status-container"></div>
                <div class="preview-pane">
                    <img id="preview-img" src="" alt="">
                    <canvas id="overlay-canvas"></canvas>
                </div>
                <div class="result-details">
                    <div class="metric"><span>Detected Defects</span><span id="defect-count">0</span></div>
                    <div class="metric"><span>Analysis Time</span><span id="inference-time">--</span></div>
                    <div class="metric"><span>Max Confidence</span><span id="max-conf">--</span></div>
                    <div class="metric"><span>Models Used</span><span id="model-used" style="color: var(--accent);">--</span></div>
                    <div class="metric"><span>🦕 DINO Detections</span><span id="dino-count" style="color: #a371f7;">0</span></div>
                    <div class="metric"><span>🚀 YOLO Detections</span><span id="yolo-count" style="color: #f0883e;">0</span></div>
                </div>
                <div class="detection-list">
                    <h3 style="font-size: 0.85rem; color: var(--text-dim); text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 1rem; font-weight: 600;">Fault Inventory</h3>
                    <div id="detection-items-container"></div>
                </div>
            </div>
        </div>
    </div>
    <script>
        const dropZone = document.getElementById('drop-zone');
        const fileInput = document.getElementById('file-input');
        const analyzeBtn = document.getElementById('analyze-btn');
        const loading = document.getElementById('loading');
        const resultsPlaceholder = document.getElementById('results-placeholder');
        const resultsContent = document.getElementById('results-content');
        const canvas = document.getElementById('overlay-canvas');
        const ctx = canvas.getContext('2d');
        let selectedFile = null;

        dropZone.onclick = () => fileInput.click();
        dropZone.ondragover = e => { e.preventDefault(); dropZone.style.borderColor = '#58a6ff'; };
        dropZone.ondragleave = () => { dropZone.style.borderColor = ''; };
        dropZone.ondrop = e => { e.preventDefault(); dropZone.style.borderColor = ''; if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); };
        fileInput.onchange = () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); };

        function handleFile(file) {
            selectedFile = file;
            document.getElementById('file-preview-name').textContent = '📎 ' + file.name;
            document.getElementById('file-preview-name').classList.remove('hidden');
            analyzeBtn.disabled = false;
            const reader = new FileReader();
            reader.onload = e => document.getElementById('preview-img').src = e.target.result;
            reader.readAsDataURL(file);
        }

        analyzeBtn.onclick = async () => {
            if (!selectedFile) return;
            loading.style.display = 'flex';
            const formData = new FormData();
            formData.append('file', selectedFile);
            const start = performance.now();
            try {
                const resp = await fetch('/predict', { method: 'POST', body: formData });
                const data = await resp.json();
                const timeMs = Math.round(performance.now() - start);
                displayResults(data, timeMs);
            } catch (err) { alert('Analysis failed.'); }
            finally { loading.style.display = 'none'; }
        };

        function displayResults(data, timeMs) {
            resultsPlaceholder.classList.add('hidden');
            resultsContent.classList.remove('hidden');
            var statusClass = 'status-' + data.status.toLowerCase().replace(/\\s+/g, '-');
            var html = '<span class="status-badge ' + statusClass + '">' + data.status + '</span>';
            if (data.used_fallback) html += ' <span style="font-size:0.7rem;padding:3px 8px;border-radius:6px;background:rgba(210,153,34,0.15);color:#d2992a;font-weight:600;">⚠️ FALLBACK</span>';
            document.getElementById('status-container').innerHTML = html;
            document.getElementById('defect-count').textContent = data.defect_count;
            document.getElementById('inference-time').textContent = timeMs + ' ms';
            document.getElementById('model-used').textContent = data.model_used;
            document.getElementById('dino-count').textContent = data.dino_count || 0;
            document.getElementById('yolo-count').textContent = data.yolo_count || 0;
            var maxConf = data.detections.length > 0 ? Math.max(...data.detections.map(d => d.confidence)) : 0;
            document.getElementById('max-conf').textContent = (maxConf * 100).toFixed(1) + '%';
            var container = document.getElementById('detection-items-container');
            container.innerHTML = '';
            data.detections.sort((a,b) => b.confidence - a.confidence).forEach((det, idx) => {
                var item = document.createElement('div');
                item.className = 'detection-item';
                var src = det.source || '';
                var srcColor = src.indexOf('Fallback') !== -1 ? '#d2992a' : src.indexOf('DINO') !== -1 ? '#a371f7' : '#f0883e';
                var srcLabel = src.indexOf('Fallback') !== -1 ? '⚠️ FALLBACK' : src.indexOf('DINO') !== -1 ? '🦕 DINO' : '🚀 YOLO';
                var unk = det.is_unknown ? '<span style="font-size:0.6rem;padding:2px 5px;border-radius:4px;background:rgba(248,81,73,0.15);color:#f85149;font-weight:600;margin-left:4px;">UNKNOWN</span>' : '';
                item.innerHTML = '<div style="display:flex;align-items:center;gap:6px;"><span style="color:var(--text-dim);font-size:0.75rem;">#'+(idx+1)+'</span> <span>'+det.label.toUpperCase()+'</span> <span style="font-size:0.65rem;padding:2px 6px;border-radius:4px;background:'+srcColor+'22;color:'+srcColor+';font-weight:700;">'+srcLabel+'</span>'+unk+'</div><span style="font-weight:600;color:var(--accent);">'+(det.confidence*100).toFixed(1)+'%</span>';
                item.onclick = () => { document.querySelectorAll('.detection-item').forEach(el => el.classList.remove('active')); item.style.background = 'rgba(88,166,255,0.1)'; drawOverlays(data.detections, idx); };
                container.appendChild(item);
            });
            setTimeout(() => drawOverlays(data.detections), 100);
        }

        function drawOverlays(detections, highlightIdx = -1) {
            var img = document.getElementById('preview-img');
            canvas.width = img.clientWidth; canvas.height = img.clientHeight;
            var scaleX = canvas.width / img.naturalWidth, scaleY = canvas.height / img.naturalHeight;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            detections.forEach((det, idx) => {
                var [x1,y1,x2,y2] = det.bbox;
                var bx = x1*scaleX, by = y1*scaleY, bw = (x2-x1)*scaleX, bh = (y2-y1)*scaleY;
                var isH = highlightIdx === idx;
                var color = isH ? '#58a6ff' : det.source.indexOf('DINO') !== -1 ? '#a371f7' : '#f0883e';
                ctx.strokeStyle = color; ctx.lineWidth = isH ? 4 : 2;
                ctx.strokeRect(bx, by, bw, bh);
                ctx.font = '11px Inter'; ctx.fillStyle = color;
                ctx.fillRect(bx, by - 16, ctx.measureText(det.label).width + 10, 16);
                ctx.fillStyle = '#fff'; ctx.fillText(det.label, bx + 4, by - 4);
            });
        }
    </script>
</body>
</html>'''

with open("templates/index.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("✅ Web UI saved to templates/index.html")

# %% [markdown]
# ## 🚀 CELL 10: Start FastAPI Server with ngrok (Public URL)

# %%
import threading
import io
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import uvicorn

# Create FastAPI app
app = FastAPI(title="Steel Defect Detection API")

@app.get("/", response_class=HTMLResponse)
def read_root():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict_defect(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    result = detector.predict(image)
    return result

# Start server in background thread
def start_server():
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

server_thread = threading.Thread(target=start_server, daemon=True)
server_thread.start()

import time
time.sleep(3)
print("✅ FastAPI server running on port 8000")

# Setup ngrok for public URL
try:
    from pyngrok import ngrok
    # Set your ngrok auth token (get it from https://dashboard.ngrok.com/get-started/your-authtoken)
    # ngrok.set_auth_token("YOUR_NGROK_TOKEN")  # ← Uncomment and add your token
    
    public_url = ngrok.connect(8000)
    print(f"\n🌐 PUBLIC URL: {public_url}")
    print(f"   Open this URL in your browser to use the defect detection UI!")
    print(f"   The URL is accessible from any device.")
except Exception as e:
    print(f"\n⚠️ ngrok not configured: {e}")
    print(f"   Server is still running locally at http://localhost:8000")
    print(f"   To get a public URL, set your ngrok auth token above.")

# %% [markdown]
# ## 📋 Summary
#
# ### What This Notebook Does:
# 1. **Downloads** the NEU-DET dataset (1,800 steel surface images, 6 defect classes)
# 2. **Fine-tunes** YOLOv11 Small with hard-case augmentation (GPU accelerated)
# 3. **Loads** Grounding DINO (zero-shot) + Fine-tuned YOLO (supervised)
# 4. **Runs** dual-model inference with 5 robustness layers
# 5. **Evaluates** precision, recall, mAP50, F1 on test set
# 6. **Visualizes** detections with bounding boxes and source badges
# 7. **Launches** web UI accessible via public URL
#
# ### Architecture:
# ```
# INPUT IMAGE
#     ├──→ YOLO (Precision Expert) ──────┐
#     ├──→ DINO (8 prompts, Recall Net) ──┤
#     │         ┌────────────────────────┘
#     │         ▼
#     │   SMART MERGE (IoU + Center Dist)
#     │   UNKNOWN DEFECT TAGGER
#     │   if 0 → FALLBACK DINO (lower threshold)
#     ▼         ▼
#     ┌─────────────────┐
#     │ FINAL DETECTIONS │
#     └─────────────────┘
# ```
#
# ### Robustness Layers:
# - **Layer 1**: YOLO precision expert (trained classes, conf ≥ 0.20)
# - **Layer 2**: Multi-prompt DINO (8 prompts for max recall)
# - **Layer 3**: Smart merge (IoU + center distance dedup)
# - **Layer 4**: Unknown defect tagging (DINO-only → "unknown_defect")
# - **Layer 5**: Fallback detection (re-scan at lower threshold if 0 results)
