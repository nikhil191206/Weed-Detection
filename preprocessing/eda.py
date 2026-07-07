"""
eda_v3.py — EDA for final_dataset_v3 (Clean Weed Datasets)
Nikhil Shah | Weed Detection Project

Generates:
  1. Class distribution bar chart
  2. Sample image grid (one per class)
  3. Image size distribution
  4. Pixel intensity histogram
  5. Bounding box size distribution
  6. Class imbalance summary

Run: python preprocessing/eda_v3.py
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from PIL import Image
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
DATASET    = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3"
TRAIN_IMG  = os.path.join(DATASET, "train", "images")
TRAIN_LBL  = os.path.join(DATASET, "train", "labels")
VAL_IMG    = os.path.join(DATASET, "val",   "images")
TEST_IMG   = os.path.join(DATASET, "test",  "images")
OUTPUT_DIR = os.path.join(DATASET, "eda_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    'Carpetweed', 'CutleafGroundcherry', 'Eclipta', 'Goosegrass',
    'Morningglory', 'PalmerAmaranth', 'PricklySida', 'Purslane',
    'Ragweed', 'Sicklepod', 'SpottedSpurge', 'Waterhemp',
    'broadleaf_weed', 'grass', 'weed'
]
NC = len(CLASS_NAMES)


# ── 1. DATASET SUMMARY ────────────────────────────────────────────────────────
def print_summary():
    print("=" * 55)
    print("DATASET SUMMARY — final_dataset_v3")
    print("=" * 55)
    total = 0
    for split, path in [("Train", TRAIN_IMG), ("Val", VAL_IMG), ("Test", TEST_IMG)]:
        n = len([f for f in os.listdir(path)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        total += n
        print(f"  {split:5s} → {n:5d} images")
    print(f"  {'Total':5s} → {total:5d} images")
    print("=" * 55 + "\n")


# ── 2. CLASS DISTRIBUTION ─────────────────────────────────────────────────────
def plot_class_distribution():
    print("[→] Reading class distribution...")
    counts = {i: 0 for i in range(NC)}
    empty = 0

    for f in tqdm(os.listdir(TRAIN_LBL), desc="  Reading labels"):
        path = os.path.join(TRAIN_LBL, f)
        with open(path) as file:
            lines = file.readlines()
        if not lines:
            empty += 1
            continue
        for line in lines:
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                cls = int(parts[0])
                if cls in counts:
                    counts[cls] += 1

    print(f"\n  Background images (empty labels): {empty}")
    print(f"  Total bounding boxes: {sum(counts.values())}")
    print(f"\n  Per-class box counts:")
    for i, name in enumerate(CLASS_NAMES):
        bar = "█" * (counts[i] // 100)
        print(f"  {i:2d} {name:25s}: {counts[i]:5d}  {bar}")

    # Imbalance stats
    vals = list(counts.values())
    min_c = min(vals)
    max_c = max(vals)
    print(f"\n  Most common:  {CLASS_NAMES[vals.index(max_c)]} ({max_c})")
    print(f"  Rarest:       {CLASS_NAMES[vals.index(min_c)]} ({min_c})")
    print(f"  Imbalance:    {max_c / max(min_c, 1):.1f}x\n")

    # Plot
    fig, ax = plt.subplots(figsize=(16, 6))
    colors = sns.color_palette("viridis", NC)
    bars = ax.bar(CLASS_NAMES, [counts[i] for i in range(NC)],
                  color=colors, edgecolor='white', linewidth=0.8)
    ax.set_title("Class Distribution — Training Set (final_dataset_v3)",
                 fontsize=14, fontweight='bold')
    ax.set_xlabel("Weed Class")
    ax.set_ylabel("Number of Bounding Boxes")
    plt.xticks(rotation=35, ha='right')
    for bar, i in zip(bars, range(NC)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                str(counts[i]), ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "class_distribution.png")
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"  [✓] Saved → {out}\n")
    return counts


# ── 3. SAMPLE IMAGE GRID ──────────────────────────────────────────────────────
def plot_sample_grid():
    print("[→] Building sample image grid...")

    # Find one image per class
    class_to_img = {i: None for i in range(NC)}
    label_files  = [f for f in os.listdir(TRAIN_LBL) if f.endswith(".txt")]

    for lbl_file in label_files:
        if all(v is not None for v in class_to_img.values()):
            break
        path = os.path.join(TRAIN_LBL, lbl_file)
        with open(path) as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                continue
            cls = int(parts[0])
            if cls < NC and class_to_img[cls] is None:
                stem = os.path.splitext(lbl_file)[0]
                for ext in [".jpg", ".jpeg", ".png"]:
                    img_path = os.path.join(TRAIN_IMG, stem + ext)
                    if os.path.exists(img_path):
                        class_to_img[cls] = (img_path, line.strip())
                        break

    # Plot 3x5 grid
    fig, axes = plt.subplots(3, 5, figsize=(18, 12))
    axes = axes.flatten()

    for i in range(NC):
        ax = axes[i]
        if class_to_img[i]:
            img_path, lbl_line = class_to_img[i]
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            ax.imshow(img)

            # Draw bounding box
            parts = lbl_line.split()
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = (cx - w/2) * W
            y1 = (cy - h/2) * H
            rect = patches.Rectangle((x1, y1), w*W, h*H,
                                      linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
            ax.set_title(f"{CLASS_NAMES[i]}\n(class {i})", fontsize=8, fontweight='bold')
        else:
            ax.text(0.5, 0.5, "No sample", ha='center', va='center')
            ax.set_title(CLASS_NAMES[i], fontsize=8)
        ax.axis('off')

    plt.suptitle("Sample Images — One Per Class (final_dataset_v3)",
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "sample_grid.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  [✓] Saved → {out}\n")


# ── 4. IMAGE SIZE DISTRIBUTION ────────────────────────────────────────────────
def plot_image_sizes():
    print("[→] Reading image sizes (1000 random samples)...")
    all_imgs = [f for f in os.listdir(TRAIN_IMG)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    sample = random.sample(all_imgs, min(1000, len(all_imgs)))

    widths, heights = [], []
    for f in tqdm(sample, desc="  Reading sizes"):
        try:
            img = Image.open(os.path.join(TRAIN_IMG, f))
            widths.append(img.width)
            heights.append(img.height)
        except:
            pass

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(widths,  bins=30, color='steelblue', edgecolor='white')
    axes[0].set_title("Image Width Distribution")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")
    axes[1].hist(heights, bins=30, color='coral', edgecolor='white')
    axes[1].set_title("Image Height Distribution")
    axes[1].set_xlabel("Height (px)")
    plt.suptitle("Image Size Distribution (1000 random samples)", fontweight='bold')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "image_size_distribution.png")
    plt.savefig(out, dpi=150)
    plt.show()

    print(f"  Width  — Mean: {np.mean(widths):.0f}px | Min: {min(widths)}px | Max: {max(widths)}px")
    print(f"  Height — Mean: {np.mean(heights):.0f}px | Min: {min(heights)}px | Max: {max(heights)}px")
    print(f"  [✓] Saved → {out}\n")


# ── 5. PIXEL INTENSITY HISTOGRAM ──────────────────────────────────────────────
def plot_pixel_intensity():
    print("[→] Reading pixel intensities (200 random samples)...")
    all_imgs = [f for f in os.listdir(TRAIN_IMG)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    sample = random.sample(all_imgs, min(200, len(all_imgs)))

    r_vals, g_vals, b_vals = [], [], []
    for f in tqdm(sample, desc="  Reading pixels"):
        try:
            img = Image.open(os.path.join(TRAIN_IMG, f)).convert("RGB").resize((64, 64))
            arr = np.array(img)
            r_vals.extend(arr[:, :, 0].flatten().tolist())
            g_vals.extend(arr[:, :, 1].flatten().tolist())
            b_vals.extend(arr[:, :, 2].flatten().tolist())
        except:
            pass

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(r_vals, bins=50, color='red',   alpha=0.5, label='Red',   density=True)
    ax.hist(g_vals, bins=50, color='green', alpha=0.5, label='Green', density=True)
    ax.hist(b_vals, bins=50, color='blue',  alpha=0.5, label='Blue',  density=True)
    ax.set_title("Pixel Intensity Distribution (200 random samples)", fontweight='bold')
    ax.set_xlabel("Pixel Value (0-255)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "pixel_intensity.png")
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"  [✓] Saved → {out}\n")


# ── 6. BOUNDING BOX SIZE DISTRIBUTION ────────────────────────────────────────
def plot_bbox_distribution():
    print("[→] Reading bounding box sizes...")
    label_files = [f for f in os.listdir(TRAIN_LBL) if f.endswith(".txt")]
    sample = random.sample(label_files, min(3000, len(label_files)))

    widths, heights, areas = [], [], []
    for f in tqdm(sample, desc="  Reading boxes"):
        path = os.path.join(TRAIN_LBL, f)
        with open(path) as file:
            for line in file:
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    w, h = float(parts[3]), float(parts[4])
                    widths.append(w)
                    heights.append(h)
                    areas.append(w * h)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(widths,  bins=40, color='steelblue', edgecolor='white')
    axes[0].set_title("Box Width Distribution (normalized)")
    axes[0].set_xlabel("Width (0-1)")
    axes[1].hist(heights, bins=40, color='coral', edgecolor='white')
    axes[1].set_title("Box Height Distribution (normalized)")
    axes[1].set_xlabel("Height (0-1)")
    axes[2].hist(areas,   bins=40, color='green', alpha=0.7, edgecolor='white')
    axes[2].set_title("Box Area Distribution (normalized)")
    axes[2].set_xlabel("Area (0-1)")
    plt.suptitle("Bounding Box Size Distribution (3000 random samples)", fontweight='bold')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "bbox_distribution.png")
    plt.savefig(out, dpi=150)
    plt.show()

    print(f"  Avg box width:  {np.mean(widths):.3f} ({np.mean(widths)*100:.1f}% of image)")
    print(f"  Avg box height: {np.mean(heights):.3f} ({np.mean(heights)*100:.1f}% of image)")
    print(f"  Avg box area:   {np.mean(areas):.3f} ({np.mean(areas)*100:.1f}% of image)")
    print(f"  Tight boxes (<10% area): {sum(1 for a in areas if a < 0.1)} ({sum(1 for a in areas if a < 0.1)/len(areas)*100:.1f}%)")
    print(f"  Large boxes (>40% area): {sum(1 for a in areas if a > 0.4)} ({sum(1 for a in areas if a > 0.4)/len(areas)*100:.1f}%)")
    print(f"  [✓] Saved → {out}\n")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print_summary()
    counts = plot_class_distribution()
    plot_sample_grid()
    plot_image_sizes()
    plot_pixel_intensity()
    plot_bbox_distribution()

    print("=" * 55)
    print("EDA COMPLETE")
    print(f"All charts saved to: {OUTPUT_DIR}")
    print("=" * 55)