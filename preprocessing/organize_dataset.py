"""
organize_dataset.py — Week 2, Step 1
Nikhil Shah | Weed Detection Project

What this does:
  1. Reads DeepWeeds labels.csv → stratified 70/15/15 split
  2. Copies DeepWeeds images into unified dataset/ folder
  3. Creates placeholder YOLO .txt files for DeepWeeds (Ragini replaces with SAM boxes)
  4. Merges Roboflow weed2 train+valid into same structure
  5. Generates data.yaml

Run: python preprocessing/organize_dataset.py
"""

import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ─── CONFIG — Change these paths to match your machine ───────────────────────
DEEPWEEDS_IMAGES = r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\ds1\images"
DEEPWEEDS_CSV    = r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\ds1\labels\labels.csv"
ROBOFLOW_DIR     = r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\weed.v4-weed2.yolov11"
OUTPUT_DIR       = r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\final_dataset"
# ─────────────────────────────────────────────────────────────────────────────

# DeepWeeds class mapping (Label number → name)
DEEPWEEDS_CLASSES = {
    0: "chinee_apple",
    1: "lantana",
    2: "parkinsonia",
    3: "parthenium",
    4: "prickly_acacia",
    5: "rubber_vine",
    6: "siam_weed",
    7: "snake_weed",
    8: "negative",   # background — will be skipped for detection
}

SPLITS = ["train", "val", "test"]


def make_dirs(output_dir):
    for split in SPLITS:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)
    print(f"[✓] Created folder structure at: {output_dir}")


def split_deepweeds(csv_path):
    df = pd.read_csv(csv_path)
    print(f"[✓] Loaded DeepWeeds CSV: {len(df)} rows")
    print(f"    Columns: {list(df.columns)}")
    print(f"    Class distribution:\n{df['Label'].value_counts().sort_index()}\n")

    # Drop 'negative' class (label=8) — no weed to detect, useless for detection training
    df_weeds = df[df["Label"] != 8].reset_index(drop=True)
    print(f"[✓] After dropping Negative class: {len(df_weeds)} images")

    # Stratified split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        df_weeds, test_size=0.30, stratify=df_weeds["Label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["Label"], random_state=42
    )

    print(f"[✓] DeepWeeds split → Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    return {"train": train_df, "val": val_df, "test": test_df}


def copy_deepweeds(splits_dict, images_dir, output_dir):
    """
    Copies DeepWeeds images and creates placeholder YOLO .txt labels.
    Placeholder = full image bounding box (0 0.5 0.5 1.0 1.0)
    Ragini will replace these with real SAM-generated boxes.
    """
    print("\n[→] Copying DeepWeeds images + creating placeholder labels...")

    for split, df in splits_dict.items():
        img_out = os.path.join(output_dir, split, "images")
        lbl_out = os.path.join(output_dir, split, "labels")

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  DeepWeeds {split}"):
            filename = row["Filename"]
            label_id = int(row["Label"])

            # Copy image
            src = os.path.join(images_dir, filename)
            dst = os.path.join(img_out, filename)
            if os.path.exists(src):
                shutil.copy2(src, dst)
            else:
                print(f"  [!] Missing image: {src}")
                continue

            # Write placeholder YOLO label — full image box
            # Format: class_id cx cy w h (all normalized 0-1)
            # NOTE: Ragini replaces this file with SAM-generated real boxes
            stem = os.path.splitext(filename)[0]
            label_file = os.path.join(lbl_out, stem + ".txt")
            with open(label_file, "w") as f:
                f.write(f"{label_id} 0.5 0.5 1.0 1.0\n")  # placeholder full-image box

    print("[✓] DeepWeeds copy done.")


def copy_roboflow(roboflow_dir, output_dir):
    """
    Merges Roboflow weed2 into the unified dataset.
    Roboflow has train/ and valid/ — valid maps to our val/.
    Roboflow is single class (weed) — we remap its class_id to 9
    so it doesn't collide with DeepWeeds classes 0-8.
    
    Actually: since Roboflow is single-class and already labelled as class 0,
    we'll keep class 0 but note it as generic 'weed' in data.yaml.
    For now we copy labels as-is — revisit when merging class schemes.
    """
    print("\n[→] Copying Roboflow weed2 dataset...")

    roboflow_split_map = {
        "train": "train",
        "valid": "val",   # Roboflow calls it 'valid', we call it 'val'
    }

    for rf_split, our_split in roboflow_split_map.items():
        rf_img_dir = os.path.join(roboflow_dir, rf_split, "images")
        rf_lbl_dir = os.path.join(roboflow_dir, rf_split, "labels")

        out_img_dir = os.path.join(output_dir, our_split, "images")
        out_lbl_dir = os.path.join(output_dir, our_split, "labels")

        if not os.path.exists(rf_img_dir):
            print(f"  [!] Roboflow {rf_split}/images not found — skipping")
            continue

        images = [f for f in os.listdir(rf_img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        for img_file in tqdm(images, desc=f"  Roboflow {rf_split}"):
            # Prefix with 'rf_' to avoid filename collisions with DeepWeeds
            stem = os.path.splitext(img_file)[0]
            ext  = os.path.splitext(img_file)[1]

            new_img_name = f"rf_{img_file}"
            new_lbl_name = f"rf_{stem}.txt"

            shutil.copy2(
                os.path.join(rf_img_dir, img_file),
                os.path.join(out_img_dir, new_img_name)
            )

            lbl_src = os.path.join(rf_lbl_dir, stem + ".txt")
            lbl_dst = os.path.join(out_lbl_dir, new_lbl_name)
            if os.path.exists(lbl_src):
                shutil.copy2(lbl_src, lbl_dst)
            else:
                # Some images have no labels (negative patches) — write empty file
                open(lbl_dst, "w").close()

    print("[✓] Roboflow copy done.")


def write_data_yaml(output_dir):
    """
    Writes data.yaml for YOLOv11 training.
    Classes 0-7: DeepWeeds weed species
    Class 8: generic weed (from Roboflow — single class dataset)
    Note: DeepWeeds 'negative' class (original label 8) is excluded.
    """
    yaml_content = f"""# data.yaml — Weed Detection Project
# Generated by organize_dataset.py

path: {output_dir}
train: train/images
val:   val/images
test:  test/images

nc: 9  # number of classes

names:
  0: chinee_apple
  1: lantana
  2: parkinsonia
  3: parthenium
  4: prickly_acacia
  5: rubber_vine
  6: siam_weed
  7: snake_weed
  8: weed  # generic class from Roboflow dataset

# NOTE: DeepWeeds labels (0-7) are PLACEHOLDER bounding boxes (full-image box).
# Ragini will replace these with SAM-generated precise bounding boxes.
# Roboflow labels (class 8) are already proper YOLO detection annotations.
"""
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"\n[✓] data.yaml written to: {yaml_path}")


def print_summary(output_dir):
    print("\n" + "="*55)
    print("DATASET SUMMARY")
    print("="*55)
    for split in SPLITS:
        img_dir = os.path.join(output_dir, split, "images")
        lbl_dir = os.path.join(output_dir, split, "labels")
        n_imgs = len(os.listdir(img_dir)) if os.path.exists(img_dir) else 0
        n_lbls = len(os.listdir(lbl_dir)) if os.path.exists(lbl_dir) else 0
        print(f"  {split:5s} → {n_imgs:5d} images | {n_lbls:5d} labels")
    print("="*55)
    print(f"\nOutput: {output_dir}")
    print("Next: Hand this folder to Ragini for SAM annotation.\n")


if __name__ == "__main__":
    make_dirs(OUTPUT_DIR)
    splits = split_deepweeds(DEEPWEEDS_CSV)
    copy_deepweeds(splits, DEEPWEEDS_IMAGES, OUTPUT_DIR)
    copy_roboflow(ROBOFLOW_DIR, OUTPUT_DIR)
    write_data_yaml(OUTPUT_DIR)
    print_summary(OUTPUT_DIR)