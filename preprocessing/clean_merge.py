"""
merge_clean_datasets.py
Merges CottonWeedDet12 + Cotton-8 + Weed2 into final_dataset_v3
Drops non-weed classes (cotton stages, crop)
Remaps all class IDs to unified 15-class scheme

Run: python preprocessing/merge_clean_datasets.py
"""

import os
import shutil
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
COTTONWEED12 = r"C:\Users\nikhi\Desktop\WEED\dataset\CottonWeedDet12.v1i.yolov11"
COTTON8      = r"C:\Users\nikhi\Desktop\WEED\dataset\cotton 8.v3i.yolov11"
WEED2        = r"C:\Users\nikhi\Desktop\WEED\dataset\weed.v4-weed2.yolov11"
OUTPUT       = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3"

# ── CLASS MAPPINGS ─────────────────────────────────────────────────────────────
# CottonWeedDet12: classes 0-11 → keep as 0-11 (no remapping needed)
COTTONWEED12_MAP = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6,
                    7:7, 8:8, 9:9, 10:10, 11:11}

# Cotton-8: keep only broadleaf weed(0)→12, grass(4)→13
# Drop: cotton stage 1(1), cotton stage 2(2), cotton stage 3(3)
COTTON8_MAP = {0: 12, 4: 13}  # only these two kept

# Weed2: keep only weed(1)→14, drop crop(0)
WEED2_MAP = {1: 14}

# ── UNIFIED CLASS NAMES ────────────────────────────────────────────────────────
CLASS_NAMES = [
    'Carpetweed',           # 0
    'CutleafGroundcherry',  # 1
    'Eclipta',              # 2
    'Goosegrass',           # 3
    'Morningglory',         # 4
    'PalmerAmaranth',       # 5
    'PricklySida',          # 6
    'Purslane',             # 7
    'Ragweed',              # 8
    'Sicklepod',            # 9
    'SpottedSpurge',        # 10
    'Waterhemp',            # 11
    'broadleaf_weed',       # 12
    'grass',                # 13
    'weed',                 # 14
]

SPLITS = ['train', 'val', 'test']


def make_dirs():
    for split in SPLITS:
        os.makedirs(os.path.join(OUTPUT, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT, split, 'labels'), exist_ok=True)
    print(f"✓ Created output structure at: {OUTPUT}")


def copy_dataset(src_root, class_map, prefix, split_map=None):
    """
    src_root:   root folder of source dataset
    class_map:  dict of {old_class_id: new_class_id}
    prefix:     filename prefix to avoid collisions
    split_map:  rename splits e.g. {'valid': 'val'}
    """
    if split_map is None:
        split_map = {'train': 'train', 'valid': 'val', 'test': 'test'}

    total_copied = 0
    total_dropped = 0

    for src_split, dst_split in split_map.items():
        src_img_dir = os.path.join(src_root, src_split, 'images')
        src_lbl_dir = os.path.join(src_root, src_split, 'labels')
        dst_img_dir = os.path.join(OUTPUT, dst_split, 'images')
        dst_lbl_dir = os.path.join(OUTPUT, dst_split, 'labels')

        if not os.path.exists(src_img_dir):
            print(f"  [!] {src_split}/images not found in {src_root} — skipping")
            continue

        images = [f for f in os.listdir(src_img_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        for img_file in tqdm(images, desc=f"  {prefix} {src_split}"):
            stem = os.path.splitext(img_file)[0]
            ext  = os.path.splitext(img_file)[1]

            new_img = f"{prefix}{img_file}"
            new_lbl = f"{prefix}{stem}.txt"

            # Copy image
            shutil.copy2(
                os.path.join(src_img_dir, img_file),
                os.path.join(dst_img_dir, new_img)
            )

            # Process label file
            lbl_src = os.path.join(src_lbl_dir, stem + '.txt')
            lbl_dst = os.path.join(dst_lbl_dir, new_lbl)

            if not os.path.exists(lbl_src):
                open(lbl_dst, 'w').close()
                continue

            with open(lbl_src) as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts or len(parts) < 5:
                    continue
                old_cls = int(parts[0])
                if old_cls in class_map:
                    parts[0] = str(class_map[old_cls])
                    new_lines.append(' '.join(parts) + '\n')
                    total_copied += 1
                else:
                    total_dropped += 1  # drop non-weed classes

            with open(lbl_dst, 'w') as f:
                f.writelines(new_lines)

    print(f"  ✓ {prefix}: {total_copied} boxes kept, {total_dropped} dropped")


def write_yaml():
    yaml_content = f"""# data.yaml — Clean Weed Detection Dataset v3
# Sources: CottonWeedDet12 + Cotton-8 + Weed2 Roboflow
# All manual annotations, no SAM boxes

path: {OUTPUT}
train: train/images
val:   val/images
test:  test/images

nc: {len(CLASS_NAMES)}

names:
"""
    for i, name in enumerate(CLASS_NAMES):
        yaml_content += f"  {i}: {name}\n"

    yaml_path = os.path.join(OUTPUT, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"✓ data.yaml written: {len(CLASS_NAMES)} classes")


def print_summary():
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    for split in SPLITS:
        img_dir = os.path.join(OUTPUT, split, 'images')
        lbl_dir = os.path.join(OUTPUT, split, 'labels')
        n_img = len(os.listdir(img_dir)) if os.path.exists(img_dir) else 0
        n_lbl = len(os.listdir(lbl_dir)) if os.path.exists(lbl_dir) else 0
        print(f"  {split:5s} → {n_img:5d} images | {n_lbl:5d} labels")
    print("="*50)
    print(f"\nClasses: {len(CLASS_NAMES)}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i:2d}: {name}")


if __name__ == '__main__':
    print("Merging clean weed datasets...")
    print("Dropping: cotton stages, crop class\n")

    make_dirs()

    # CottonWeedDet12 — has train/valid/test
    print("\n[1/3] CottonWeedDet12 (12 species, 5,648 images)")
    copy_dataset(
        COTTONWEED12,
        COTTONWEED12_MAP,
        prefix='cwd_',
        split_map={'train': 'train', 'valid': 'val', 'test': 'test'}
    )

    # Cotton-8 — has train/valid/test
    print("\n[2/3] Cotton-8 (broadleaf + grass, ~4,440 images)")
    copy_dataset(
        COTTON8,
        COTTON8_MAP,
        prefix='c8_',
        split_map={'train': 'train', 'valid': 'val', 'test': 'test'}
    )

    # Weed2 — has train/valid only
    print("\n[3/3] Weed2 Roboflow (generic weed, ~2,788 images)")
    copy_dataset(
        WEED2,
        WEED2_MAP,
        prefix='w2_',
        split_map={'train': 'train', 'valid': 'val'}
    )

    write_yaml()
    print_summary()

    print("\n✓ All done! Ready for RT-DETR training.")
    print(f"Dataset: {OUTPUT}")