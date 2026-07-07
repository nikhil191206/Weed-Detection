"""
yolov11_train_optimized.py — Week 3, Proposed Model Baseline
Nikhil Shah | Weed Detection Project

Optimizations:
  - yolo11s.pt (small) — 9.4M params vs nano's 2.6M
  - imgsz=640 — fast training, still high quality
  - 250 epochs, patience=75
  - mixup=0.15, copy_paste=0.1 — stronger augmentation
  - lrf=0.005 — finer LR decay
  - close_mosaic=20 — stable final epochs
  - degrees=5, flipud=0.1, shear=2.0 — field variation

Expected runtime: ~12-15 hours on RTX 2050

Run: python model/yolov11_train_optimized.py
"""

import os
import json
import shutil
import time
from ultralytics import YOLO

# ── PATHS ─────────────────────────────────────────────────────────────────────
YAML_PATH   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v2\data.yaml"
PROJECT     = r"C:\Users\nikhi\Desktop\WEED\runs"
RESULTS_DIR = r"C:\Users\nikhi\Desktop\WEED\results\yolov11_optimized"
RUN_NAME    = "yolov11_optimized"


def train():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    model = YOLO("yolo11s.pt")

    print("Starting optimized YOLOv11s training...")
    print(f"Model:    yolo11s (9.4M params)")
    print(f"Dataset:  14,247 images (augmented, balanced)")
    print(f"Epochs:   250 | Batch: 8 | ImgSz: 640")
    print(f"Extras:   mixup=0.15 | copy_paste=0.1 | lrf=0.005 | patience=75")
    print("-" * 55)

    start = time.time()

    model.train(
        data=YAML_PATH,
        epochs=250,
        imgsz=640,             # fast + quality balance
        batch=8,               # safe for 4GB VRAM
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.005,             # lower final LR → finer convergence
        cos_lr=True,
        warmup_epochs=5,       # slower warmup for larger model
        patience=75,           # more patience on harder dataset
        device=0,
        workers=4,
        project=PROJECT,
        name=RUN_NAME,
        exist_ok=True,
        save=True,
        save_period=25,        # checkpoint every 25 epochs
        val=True,
        plots=True,
        amp=True,              # mixed precision — saves VRAM
        cache=False,
        # ── Augmentation ──────────────────────────────────────────
        mosaic=1.0,            # mosaic augmentation
        mixup=0.15,            # blend two images
        copy_paste=0.1,        # copy weed objects across images
        close_mosaic=20,       # disable mosaic last 20 epochs
        hsv_h=0.015,
        hsv_s=0.8,             # stronger saturation — field lighting
        hsv_v=0.5,             # stronger brightness — shadows
        fliplr=0.5,
        flipud=0.1,            # slight vertical flip
        degrees=5.0,           # small rotation — handheld camera
        translate=0.1,
        scale=0.5,
        shear=2.0,             # slight shear
    )

    train_time = (time.time() - start) / 60
    print(f"\n✓ Training complete in {train_time:.1f} minutes ({train_time/60:.1f} hours)")

    # ── EVALUATE ON TEST SET ──────────────────────────────────────────────────
    print("\nEvaluating on test set...")
    test_results = model.val(
        data=YAML_PATH,
        split="test",
        device=0,
        verbose=True
    )

    map50     = float(test_results.box.map50)
    map50_95  = float(test_results.box.map)
    precision = float(test_results.box.mp)
    recall    = float(test_results.box.mr)
    f1        = 2 * (precision * recall) / (precision + recall + 1e-8)

    print(f"\n{'='*50}")
    print(f"YOLOv11s Optimized — Test Results")
    print(f"{'='*50}")
    print(f"mAP50:     {map50:.4f} ({map50*100:.2f}%)")
    print(f"mAP50-95:  {map50_95:.4f} ({map50_95*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"{'='*50}")

    # ── SAVE RESULTS ──────────────────────────────────────────────────────────
    results_dict = {
        "model": "YOLOv11s optimized",
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "train_time_mins": round(train_time, 1),
        "config": {
            "model": "yolo11s",
            "epochs": 250,
            "imgsz": 640,
            "batch": 8,
            "optimizer": "AdamW",
            "lr0": 0.001,
            "lrf": 0.005,
            "patience": 75,
            "mixup": 0.15,
            "copy_paste": 0.1,
            "close_mosaic": 20,
        },
        "dataset": "augmented 14,247 images, balanced classes"
    }
    with open(os.path.join(RESULTS_DIR, "results_summary.json"), "w") as f:
        json.dump(results_dict, f, indent=2)
    print("✓ Saved results_summary.json")

    # Copy plots
    run_dir = os.path.join(PROJECT, RUN_NAME)
    plots = [
        "results.png", "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png", "F1_curve.png",
        "P_curve.png", "R_curve.png",
        "val_batch0_pred.jpg", "val_batch1_pred.jpg",
    ]
    for plot in plots:
        src = os.path.join(run_dir, plot)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, plot))
            print(f"✓ Saved {plot}")

    for w in ["best.pt", "last.pt"]:
        src = os.path.join(run_dir, "weights", w)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, f"yolov11_{w}"))
            print(f"✓ Saved yolov11_{w}")

    print(f"\n✓ All results saved to: {RESULTS_DIR}")


# ── WINDOWS MULTIPROCESSING FIX ───────────────────────────────────────────────
if __name__ == '__main__':
    train()