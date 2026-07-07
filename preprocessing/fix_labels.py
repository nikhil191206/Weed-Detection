import os
from tqdm import tqdm

SPLITS_LBLS = [
    r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\final_dataset\train\labels",
    r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\final_dataset\val\labels",
    r"C:\Users\nikhi\OneDrive\Desktop\WEED\dataset\final_dataset\test\labels",
]

for labels_dir in SPLITS_LBLS:
    fixed, deleted, skipped = 0, 0, 0
    split = labels_dir.split(os.sep)[-2]

    for lbl_file in tqdm(os.listdir(labels_dir), desc=f"Fixing {split}"):
        if not lbl_file.startswith("rf_"):
            continue

        path = os.path.join(labels_dir, lbl_file)
        with open(path) as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "1":        # weed → remap to 8
                parts[0] = "8"
                new_lines.append(" ".join(parts) + "\n")
            elif parts[0] == "0":      # crop → skip/discard
                deleted += 1

        if new_lines:
            with open(path, "w") as f:
                f.writelines(new_lines)
            fixed += 1
        else:
            # File only had crop labels — write empty file
            open(path, "w").close()
            skipped += 1

    print(f"  {split}: {fixed} remapped | {deleted} crop lines removed | {skipped} empty files")

print("\nDone — Roboflow labels remapped 1→8, crop labels removed")