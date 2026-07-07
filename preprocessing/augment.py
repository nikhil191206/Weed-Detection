"""
augment.py — Targeted augmentation for underrepresented classes
Nikhil Shah | Weed Detection Project

Augments CutleafGroundcherry, Goosegrass, Sicklepod to 500 boxes each.
Skips classes already at target.
Bounding boxes transform with images automatically.

Run: python preprocessing/augment.py
"""

import os
import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm
import random

TRAIN_IMG = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\train\images"
TRAIN_LBL = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\train\labels"

# Target 500 boxes per rare class
AUGMENT_TARGETS = {
    1: 500,   # CutleafGroundcherry
    3: 500,   # Goosegrass
    9: 500,   # Sicklepod
}

CLASS_NAMES = [
    'Carpetweed', 'CutleafGroundcherry', 'Eclipta', 'Goosegrass',
    'Morningglory', 'PalmerAmaranth', 'PricklySida', 'Purslane',
    'Ragweed', 'Sicklepod', 'SpottedSpurge', 'Waterhemp',
    'broadleaf_weed', 'grass', 'weed'
]

transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(p=0.4),
    A.GaussNoise(p=0.3),
    A.Blur(blur_limit=3, p=0.2),
    A.Affine(translate_percent=0.1, scale=(0.8, 1.2),
             rotate=(-15, 15), p=0.5),
], bbox_params=A.BboxParams(
    format='yolo',
    label_fields=['class_labels'],
    min_visibility=0.3
))


def count_class_boxes(class_id):
    """Count how many boxes exist for a given class ID."""
    count = 0
    for lbl_file in os.listdir(TRAIN_LBL):
        path = os.path.join(TRAIN_LBL, lbl_file)
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    if int(float(parts[0])) == class_id:
                        count += 1
    return count


def find_images_for_class(class_id):
    """Find all images containing at least one box of the given class."""
    result = []
    for lbl_file in os.listdir(TRAIN_LBL):
        path = os.path.join(TRAIN_LBL, lbl_file)
        with open(path) as f:
            lines = f.readlines()
        has_class = any(
            len(l.strip().split()) >= 5 and
            int(float(l.strip().split()[0])) == class_id
            for l in lines if l.strip()
        )
        if has_class:
            stem = os.path.splitext(lbl_file)[0]
            for ext in ['.jpg', '.jpeg', '.png']:
                img_path = os.path.join(TRAIN_IMG, stem + ext)
                if os.path.exists(img_path):
                    result.append((img_path, path))
                    break
    return result


aug_count = 0

for class_id, target in AUGMENT_TARGETS.items():
    current = count_class_boxes(class_id)
    needed  = target - current
    print(f"\n{CLASS_NAMES[class_id]}: {current} boxes → target {target} (need {needed} more)")

    if needed <= 0:
        print(f"  ✓ Already at target, skipping")
        continue

    images = find_images_for_class(class_id)
    if not images:
        print(f"  [!] No images found for class {class_id}, skipping")
        continue

    print(f"  Found {len(images)} source images to augment from")

    generated = 0
    attempts  = 0
    max_attempts = needed * 5  # avoid infinite loop

    pbar = tqdm(total=needed, desc=f"  Augmenting {CLASS_NAMES[class_id]}")

    while generated < needed and attempts < max_attempts:
        attempts += 1
        img_path, lbl_path = random.choice(images)

        # Load image
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Load labels
        with open(lbl_path) as f:
            lines = f.readlines()

        bboxes, class_labels = [], []
        for line in lines:
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                continue
            cls = int(float(parts[0]))   # ← handles both '1' and '1.0'
            cx  = max(0.001, min(0.999, float(parts[1])))
            cy  = max(0.001, min(0.999, float(parts[2])))
            bw  = max(0.001, min(0.999, float(parts[3])))
            bh  = max(0.001, min(0.999, float(parts[4])))
            bboxes.append([cx, cy, bw, bh])
            class_labels.append(cls)

        if not bboxes:
            continue

        try:
            result = transform(image=img, bboxes=bboxes, class_labels=class_labels)
        except Exception as e:
            continue

        if not result['bboxes']:
            continue

        # Save augmented image + label
        stem    = f"aug_{class_id}_{aug_count:06d}"
        out_img = os.path.join(TRAIN_IMG, stem + ".jpg")
        out_lbl = os.path.join(TRAIN_LBL, stem + ".txt")

        out_arr = cv2.cvtColor(result['image'], cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_img, out_arr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        with open(out_lbl, 'w') as f:
            for cls, bbox in zip(result['class_labels'], result['bboxes']):
                f.write(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

        aug_count += 1
        generated += 1
        pbar.update(1)

    pbar.close()
    print(f"  ✓ Generated {generated} new images for {CLASS_NAMES[class_id]}")

print(f"\n{'='*50}")
print(f"✓ Total augmented images created: {aug_count}")
print(f"✓ New train image count: {len(os.listdir(TRAIN_IMG))}")
print(f"✓ New train label count: {len(os.listdir(TRAIN_LBL))}")
print(f"{'='*50}")
print("\nDataset ready for RT-DETR training.")