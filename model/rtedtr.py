import os, json, shutil, time
from ultralytics import RTDETR

YAML_PATH   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\data.yaml"
PROJECT     = r"C:\Users\nikhi\Desktop\WEED\runs"
RESULTS_DIR = r"C:\Users\nikhi\Desktop\WEED\results\rtdetr"
os.makedirs(RESULTS_DIR, exist_ok=True)

def train():
    model = RTDETR('rtdetr-l.pt')

    print("Starting RT-DETR-L training...")
    print("Dataset:  10,417 images | 15 classes | all manual annotations")
    print("Epochs:   150 | Batch: 4 | ImgSz: 640")
    print("-" * 55)

    start = time.time()

    model.train(
        data=YAML_PATH,
        epochs=100,
        imgsz=640,
        batch=2,               # RT-DETR needs more memory than YOLO
        optimizer="AdamW",
        lr0=0.0001,            # RT-DETR trains best with lower LR
        lrf=0.0001,
        warmup_epochs=5,
        patience=30,
        device=0,
        workers=4,
        project=PROJECT,
        name="rtdetr_weed",
        exist_ok=True,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        amp=True,
    )

    train_time = (time.time() - start) / 60
    print(f"\n✓ Training complete in {train_time:.1f} mins ({train_time/60:.1f} hrs)")

    # Evaluate
    test_results = model.val(data=YAML_PATH, split="test", device=0, verbose=True)

    map50     = float(test_results.box.map50)
    map50_95  = float(test_results.box.map)
    precision = float(test_results.box.mp)
    recall    = float(test_results.box.mr)
    f1        = 2 * (precision * recall) / (precision + recall + 1e-8)

    print(f"\n{'='*50}")
    print(f"RT-DETR-L — Final Test Results")
    print(f"{'='*50}")
    print(f"mAP50:     {map50:.4f} ({map50*100:.2f}%)")
    print(f"mAP50-95:  {map50_95:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"{'='*50}")

    json.dump({
        "model": "RT-DETR-L",
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "train_time_mins": round(train_time, 1),
        "dataset": "CottonWeedDet12 + Cotton8 + Weed2 (10,417 images, 15 classes)",
        "config": {"epochs": 150, "batch": 4, "imgsz": 640, "lr0": 0.0001}
    }, open(os.path.join(RESULTS_DIR, "results_summary.json"), "w"), indent=2)

    run_dir = os.path.join(PROJECT, "rtdetr_weed")
    for f in ["results.png", "confusion_matrix.png",
              "confusion_matrix_normalized.png",
              "PR_curve.png", "F1_curve.png",
              "val_batch0_pred.jpg"]:
        src = os.path.join(run_dir, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, f))
            print(f"✓ Saved {f}")

    for w in ["best.pt", "last.pt"]:
        src = os.path.join(run_dir, "weights", w)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, f"rtdetr_{w}"))
            print(f"✓ Saved rtdetr_{w}")

    print(f"\n✓ All results saved to: {RESULTS_DIR}")

if __name__ == '__main__':
    train()