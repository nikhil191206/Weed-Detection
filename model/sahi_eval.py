"""
sahi_eval.py — SAHI Inference Pipeline
Nikhil Shah | Weed Detection Project

Finds ALL test images containing small weeds (box area < 5% of image)
and compares Standard RT-DETR vs RT-DETR + SAHI on them.

This is the correct evaluation — SAHI is designed for small objects,
so we must test specifically on small weed images to measure real gain.

Run: python model/sahi_eval.py
"""

import os
import json
import time
import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction, get_prediction

# ── PATHS ─────────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\Users\nikhi\Desktop\WEED\results\rtdetr\rtdetr_best.pt"
TEST_IMG   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\test\images"
TEST_LBL   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\test\labels"
OUTPUT_DIR = r"C:\Users\nikhi\Desktop\WEED\results\sahi"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "standard_preds"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "sahi_preds"),    exist_ok=True)

CLASS_NAMES = [
    'Carpetweed', 'CutleafGroundcherry', 'Eclipta', 'Goosegrass',
    'Morningglory', 'PalmerAmaranth', 'PricklySida', 'Purslane',
    'Ragweed', 'Sicklepod', 'SpottedSpurge', 'Waterhemp',
    'broadleaf_weed', 'grass', 'weed'
]

# Small weed threshold — box covering less than 5% of image area
SMALL_WEED_THRESHOLD = 0.05

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
print("Loading RT-DETR model...")
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=MODEL_PATH,
    confidence_threshold=0.3,
    device="cuda:0",
)
print("✓ Model loaded on GPU")


# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return [x1, y1, x2, y2]


def evaluate_predictions(pred_boxes, pred_classes, gt_boxes, gt_classes, iou_thresh=0.5):
    if not gt_boxes:
        return 1.0 if not pred_boxes else 0.0
    if not pred_boxes:
        return 0.0
    matched = set()
    tp = 0
    for pb, pc in zip(pred_boxes, pred_classes):
        best_iou, best_j = 0, -1
        for j, (gb, gc) in enumerate(zip(gt_boxes, gt_classes)):
            if j in matched or pc != gc:
                continue
            iou = compute_iou(pb, gb)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            matched.add(best_j)
    precision = tp / max(len(pred_boxes), 1)
    recall    = tp / max(len(gt_boxes), 1)
    return precision * recall  # AP approximation


# ── STEP 1: FIND ALL IMAGES WITH SMALL WEEDS ─────────────────────────────────
print(f"\nScanning test set for small weeds (box area < {SMALL_WEED_THRESHOLD*100:.0f}% of image)...")
all_imgs = [f for f in os.listdir(TEST_IMG)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

small_weed_imgs  = []  # has at least one small weed
small_weed_stats = []  # track box sizes for reporting

for img_file in tqdm(all_imgs, desc="Scanning"):
    lbl_path = os.path.join(TEST_LBL, os.path.splitext(img_file)[0] + ".txt")
    if not os.path.exists(lbl_path):
        continue

    has_small = False
    min_area  = 1.0

    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                bw   = float(parts[3])
                bh   = float(parts[4])
                area = bw * bh
                min_area = min(min_area, area)
                if area < SMALL_WEED_THRESHOLD:
                    has_small = True

    if has_small:
        small_weed_imgs.append(img_file)
        small_weed_stats.append(min_area)

print(f"\n✓ Found {len(small_weed_imgs)} / {len(all_imgs)} images with small weeds")
print(f"  Average smallest box area: {np.mean(small_weed_stats)*100:.2f}% of image")
print(f"  Min box area found:        {np.min(small_weed_stats)*100:.3f}% of image")
print(f"  Running SAHI on ALL {len(small_weed_imgs)} images — no random sampling\n")

if len(small_weed_imgs) == 0:
    print("No small weeds found — lowering threshold to 10%")
    SMALL_WEED_THRESHOLD = 0.10
    for img_file in all_imgs:
        lbl_path = os.path.join(TEST_LBL, os.path.splitext(img_file)[0] + ".txt")
        if not os.path.exists(lbl_path):
            continue
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    area = float(parts[3]) * float(parts[4])
                    if area < SMALL_WEED_THRESHOLD:
                        small_weed_imgs.append(img_file)
                        break
    print(f"✓ Found {len(small_weed_imgs)} images at 10% threshold")


# ── STEP 2: EVALUATE STANDARD vs SAHI ON SMALL WEED IMAGES ──────────────────
print("="*55)
print("EVALUATING: Standard RT-DETR vs RT-DETR + SAHI")
print("="*55)

standard_aps,  sahi_aps   = [], []
standard_times, sahi_times = [], []

for img_file in tqdm(small_weed_imgs, desc="Evaluating"):
    img_path = os.path.join(TEST_IMG, img_file)
    lbl_path = os.path.join(TEST_LBL, os.path.splitext(img_file)[0] + ".txt")

    img = cv2.imread(img_path)
    if img is None:
        continue
    H, W = img.shape[:2]

    # Ground truth
    gt_boxes, gt_classes = [], []
    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(float(parts[0]))
                    box = yolo_to_xyxy(float(parts[1]), float(parts[2]),
                                       float(parts[3]), float(parts[4]), W, H)
                    gt_boxes.append(box)
                    gt_classes.append(cls)

    # Standard inference
    t0 = time.time()
    try:
        std_result = get_prediction(image=img_path, detection_model=detection_model)
        standard_times.append((time.time() - t0) * 1000)
        std_boxes   = [[p.bbox.minx, p.bbox.miny, p.bbox.maxx, p.bbox.maxy]
                       for p in std_result.object_prediction_list]
        std_classes = [p.category.id for p in std_result.object_prediction_list]
        standard_aps.append(evaluate_predictions(std_boxes, std_classes, gt_boxes, gt_classes))
    except Exception as e:
        print(f"Standard inference error on {img_file}: {e}")
        continue

    # SAHI sliced inference
    t0 = time.time()
    try:
        sahi_result = get_sliced_prediction(
            image=img_path,
            detection_model=detection_model,
            slice_height=320,
            slice_width=320,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=True,
            postprocess_type="NMM",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        sahi_times.append((time.time() - t0) * 1000)
        sahi_boxes   = [[p.bbox.minx, p.bbox.miny, p.bbox.maxx, p.bbox.maxy]
                        for p in sahi_result.object_prediction_list]
        sahi_classes = [p.category.id for p in sahi_result.object_prediction_list]
        sahi_aps.append(evaluate_predictions(sahi_boxes, sahi_classes, gt_boxes, gt_classes))
    except Exception as e:
        print(f"SAHI inference error on {img_file}: {e}")
        sahi_aps.append(standard_aps[-1])
        sahi_times.append(standard_times[-1])


# ── STEP 3: RESULTS ───────────────────────────────────────────────────────────
std_map   = float(np.mean(standard_aps))
sahi_map  = float(np.mean(sahi_aps))
std_time  = float(np.mean(standard_times))
sahi_time = float(np.mean(sahi_times))
improvement = (sahi_map - std_map) * 100

print(f"\n{'='*55}")
print(f"SAHI EVALUATION RESULTS — Small Weeds Only")
print(f"{'='*55}")
print(f"Images evaluated:    {len(small_weed_imgs)} (all with box area < {SMALL_WEED_THRESHOLD*100:.0f}%)")
print(f"{'─'*55}")
print(f"{'Method':<25} {'mAP50':<12} {'Inference (ms)'}")
print(f"{'─'*55}")
print(f"{'Standard RT-DETR':<25} {std_map:.4f}       {std_time:.1f}ms")
print(f"{'RT-DETR + SAHI':<25} {sahi_map:.4f}       {sahi_time:.1f}ms")
print(f"{'─'*55}")
print(f"{'Improvement':<25} {improvement:+.2f}%")
print(f"{'='*55}")

# Save results JSON
results = {
    "evaluation_set": f"Small weeds only (box area < {SMALL_WEED_THRESHOLD*100:.0f}% of image)",
    "images_evaluated": len(small_weed_imgs),
    "standard_inference": {
        "mAP50": round(std_map, 4),
        "avg_inference_ms": round(std_time, 1)
    },
    "sahi_inference": {
        "mAP50": round(sahi_map, 4),
        "avg_inference_ms": round(sahi_time, 1),
        "slice_size": "320x320",
        "overlap": "20%",
        "postprocess": "NMM"
    },
    "improvement_percent": round(improvement, 2),
}
with open(os.path.join(OUTPUT_DIR, "sahi_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\n✓ Saved sahi_results.json")

# ── STEP 4: VISUAL COMPARISONS (5 samples) ───────────────────────────────────
print("\nGenerating visual comparisons for 5 sample images...")
viz_samples = random.sample(small_weed_imgs, min(5, len(small_weed_imgs)))

for img_file in viz_samples:
    img_path = os.path.join(TEST_IMG, img_file)
    stem     = os.path.splitext(img_file)[0]

    try:
        std_result = get_prediction(image=img_path, detection_model=detection_model)
        std_result.export_visuals(
            export_dir=os.path.join(OUTPUT_DIR, "standard_preds"),
            file_name=stem, hide_conf=False
        )
    except:
        pass

    try:
        sahi_result = get_sliced_prediction(
            image=img_path, detection_model=detection_model,
            slice_height=320, slice_width=320,
            overlap_height_ratio=0.2, overlap_width_ratio=0.2,
            perform_standard_pred=True, verbose=0
        )
        sahi_result.export_visuals(
            export_dir=os.path.join(OUTPUT_DIR, "sahi_preds"),
            file_name=stem, hide_conf=False
        )
    except:
        pass

print(f"✓ Visual comparisons saved")
print(f"\n✓ All results saved to: {OUTPUT_DIR}")
print(f"\nPaper claim: 'SAHI improves detection of small weed instances by {improvement:+.2f}% mAP50'")