import numpy as np
from pathlib import Path
from PIL import Image

mask_dir = Path(r"C:\Users\HP\Downloads\PB_training_dataSet_shp_file\PB_training_dataSet_shp_file\dataset\train\masks")
counts = {0: 0, 1: 0, 2: 0, 3: 0}
total = 0
for f in mask_dir.glob("*.tif"):
    vals = np.unique(np.array(Image.open(f)))
    for v in vals:
        if v in counts:
            counts[v] += 1
    total += 1

print(f"Total tiles : {total}")
print(f"BG tiles    : {counts[0]} ({counts[0]/total*100:.1f}%)")
print(f"Building    : {counts[1]} ({counts[1]/total*100:.1f}%)")
print(f"Road        : {counts[2]} ({counts[2]/total*100:.1f}%)")
print(f"Water       : {counts[3]} ({counts[3]/total*100:.1f}%)")