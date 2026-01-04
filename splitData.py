import os
import random
import shutil
from pathlib import Path

# INPUT FOLDERS (your annotated images + labels)
IMAGES = Path("/Users/camgham/Downloads/project-1-at-2025-12-14-04-50-b458ae5f/images")
LABELS = Path("/Users/camgham/Downloads/project-1-at-2025-12-14-04-50-b458ae5f/labels")

# OUTPUT YOLO DATASET FOLDER
OUT = Path("/Users/camgham/Documents/third_dataset_yolo")
(OUT / "images/train").mkdir(parents=True, exist_ok=True)
(OUT / "images/val").mkdir(parents=True, exist_ok=True)
(OUT / "labels/train").mkdir(parents=True, exist_ok=True)
(OUT / "labels/val").mkdir(parents=True, exist_ok=True)

# SPLIT RATIO
VAL_SPLIT = 0.2

files = [f for f in IMAGES.iterdir() if f.suffix.lower() in [".jpg", ".png", ".jpeg"]]
random.shuffle(files)

val_count = int(len(files) * VAL_SPLIT)
val_files = set(files[:val_count])

for img_path in files:
    lbl_path = LABELS / (img_path.stem + ".txt")
    if not lbl_path.exists():
        print("❌ Missing label for:", img_path.name)
        continue
    
    subset = "val" if img_path in val_files else "train"
    
    shutil.copy(img_path, OUT / f"images/{subset}" / img_path.name)
    shutil.copy(lbl_path, OUT / f"labels/{subset}" / (img_path.stem + ".txt"))

print("✅ Dataset prepared!")
