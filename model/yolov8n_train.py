"""
yolov8n_train.py — Week 2, Baseline 2
Nikhil Shah | Weed Detection Project

Run: python model/yolov8n_train.py
"""

import os
import json
import shutil
import time
import yaml
from ultralytics import YOLO

# ── PATHS ─────────────────────────────────────────────────────────────────────
DATASET_PATH = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset"
RESULTS_DIR  = r"C:\Users\nikhi\Desktop\WEED\results\yolov8n"
YAML_PATH    = os.path.join(DATASET_PATH, "data.yaml")
RUN_DIR      = r"C:\Users\nikhi\Desktop\WEED\runs\yolov8n_weed"


def write_yaml():
    data_yaml = {
        "path": DATASET_PATH,
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc": 9,
        "names": {
            0: "chinee_apple",
            1: "lantana",
            2: "parkinsonia",
            3: "parthenium",
            4: "prickly_acacia",
            5: "rubber_vine",
            6: "siam_weed",
            7: "snake_weed",
            8: "weed"
        }
    }
    with open(YAML_PATH, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    print(f"✓ data.yaml written to: {YAML_PATH}")


def train():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_yaml()

    model = YOLO("yolov8n.pt")

    print("\nStarting YOLOv8n training on RTX 2050...")
    print(f"Dataset:  {DATASET_PATH}")
    print(f"Epochs:   250 | Batch: 8 | Image size: 640")
    print(f"Extras:   mixup=0.1 | label_smoothing=0.1 | warmup_epochs=5")
    print("-" * 55)

    start_time = time.time()

    results = model.train(
        data=YAML_PATH,
        epochs=250,
        imgsz=640,
        batch=8,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,           # cosine LR scheduler
        patience=50,           # early stopping
        mixup=0.1,             # helps with class confusion between similar species
        label_smoothing=0.1,   # handles noisy SAM-generated labels
        warmup_epochs=5,       # slower warmup — SAM boxes aren't perfect
        device=0,
        workers=4,
        project=r"C:\Users\nikhi\Desktop\WEED\runs",
        name="yolov8n_weed",
        exist_ok=True,
        save=True,
        save_period=25,        # checkpoint every 25 epochs
        val=True,
        plots=True,
        verbose=True,
        cache=False,
        amp=True,              # mixed precision — saves VRAM
    )

    train_time = (time.time() - start_time) / 60
    print(f"\n✓ Training complete in {train_time:.1f} minutes")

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

    print(f"\n{'='*45}")
    print(f"YOLOv8n — Test Results")
    print(f"{'='*45}")
    print(f"mAP50:     {map50:.4f} ({map50*100:.2f}%)")
    print(f"mAP50-95:  {map50_95:.4f} ({map50_95*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"{'='*45}")

    # ── SAVE RESULTS ──────────────────────────────────────────────────────────
    results_dict = {
        "model": "YOLOv8n",
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "train_time_mins": round(train_time, 1),
        "batch_size": 8,
        "image_size": 640,
        "optimizer": "AdamW",
        "extras": "mixup=0.1, label_smoothing=0.1, warmup_epochs=5"
    }
    with open(os.path.join(RESULTS_DIR, "results_summary.json"), "w") as f:
        json.dump(results_dict, f, indent=2)
    print("✓ Saved results_summary.json")

    # Copy plots
    plots = [
        "results.png", "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png", "F1_curve.png",
        "P_curve.png", "R_curve.png",
        "val_batch0_pred.jpg", "val_batch1_pred.jpg",
    ]
    for plot in plots:
        src = os.path.join(RUN_DIR, plot)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, plot))
            print(f"✓ Saved {plot}")

    # Copy weights
    for w in ["best.pt", "last.pt"]:
        src = os.path.join(RUN_DIR, "weights", w)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, f"yolov8n_{w}"))
            print(f"✓ Saved yolov8n_{w}")

    print(f"\n✓ All results saved to: {RESULTS_DIR}")


# ── WINDOWS MULTIPROCESSING FIX ───────────────────────────────────────────────
if __name__ == '__main__':
    train()