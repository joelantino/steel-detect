"""
Maximum Precision Fine-Tuning with Hard-Case Augmentation

Strategy:
  - Resume from best available weights
  - Aggressive augmentation to simulate real failures (blur, noise, low contrast)
  - Multi-scale training for small defect detection
  - AdamW + Cosine LR for smooth convergence
  - Label smoothing for calibration
"""
from ultralytics import YOLO
import os


def train_maximum_precision():
    # Use best available weights as starting point
    prev_best = "runs/detect/steel_defect_high_acc/weights/best.pt"
    precision_best = "runs/detect/steel_precision_boost/weights/best.pt"
    max_best = "runs/detect/steel_max_precision/weights/best.pt"

    if os.path.exists(max_best):
        print(f"✅ Resuming from max-precision weights: {max_best}")
        model = YOLO(max_best)
    elif os.path.exists(precision_best):
        print(f"✅ Resuming from precision-boosted weights: {precision_best}")
        model = YOLO(precision_best)
    elif os.path.exists(prev_best):
        print(f"✅ Resuming from high-acc weights: {prev_best}")
        model = YOLO(prev_best)
    else:
        print("🆕 Starting fresh with YOLOv11 Small model")
        model = YOLO("yolo11s.pt")

    data_path = os.path.join(os.getcwd(), "NEU-DET-1", "data.yaml")

    print("=" * 60)
    print("  🔥 MAXIMUM PRECISION TRAINING")
    print("  Target: 94% Precision | 0.92 mAP50")
    print("  Resolution: 640px | Epochs: 100")
    print("  Hard-case augmentation: ENABLED")
    print("=" * 60)

    results = model.train(
        data=data_path,
        epochs=100,
        imgsz=640,
        batch=4,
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

        # ============================================
        # HARD-CASE AUGMENTATION (simulate real failures)
        # ============================================
        augment=True,
        mosaic=1.0,
        copy_paste=0.1,
        mixup=0.15,

        # Geometric transforms
        degrees=20,           # Rotation ±20°
        translate=0.1,
        scale=0.5,            # Multi-scale: 50-150%
        shear=5.0,
        flipud=0.3,
        fliplr=0.5,

        # Color/lighting transforms (simulate lighting changes)
        hsv_h=0.015,          # Hue variation
        hsv_s=0.7,            # Heavy saturation variation
        hsv_v=0.4,            # Heavy brightness variation ±40%

        # Noise/blur simulation
        erasing=0.2,          # Random erasing (simulates occlusion)

        # Training control
        patience=20,
        device="cpu",
        exist_ok=True,

        optimizer="AdamW",
        iou=0.5,
        save_period=10,
    )

    print("\n" + "=" * 60)
    print("  ✅ TRAINING COMPLETE")
    print(f"  Best model: {results.save_dir}/weights/best.pt")
    print("=" * 60)

    # Auto-evaluate
    print("\n📊 Running final evaluation...")
    best_model = YOLO(os.path.join(str(results.save_dir), "weights", "best.pt"))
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


if __name__ == "__main__":
    train_maximum_precision()
