import sys, io, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
import numpy as np
import shutil
from pathlib import Path
from shapely.geometry import box
import warnings
from collections import Counter, defaultdict

warnings.filterwarnings("ignore", category=FutureWarning)

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR   = Path(r"C:\Users\HP\Downloads\PB_training_dataSet_shp_file\PB_training_dataSet_shp_file")
OUT_DIR    = BASE_DIR / "output"
IMG_DIR    = OUT_DIR / "images"
MASK_DIR   = OUT_DIR / "masks"
DATASET_DIR = BASE_DIR / "dataset"

SHP_DIRS = [
    Path(r"C:\Users\HP\Downloads\PB_training_dataSet_shp_file\PB_training_dataSet_shp_file\shp-file"),
    Path(r"C:\Users\HP\Downloads\CG_shp-file\shp-file")
]

TIF_DIRS = [
    Path(r"C:\Users\HP\Downloads\PB_training_dataSet_shp_file\PB_training_dataSet_shp_file"),
    Path(r"C:\Users\HP\Downloads\CG_Training_dataSet_2\Training_dataSet_2"),
    Path(r"C:\Users\HP\Downloads\CG_Training_dataSet_3\Training_dataSet_3")
]

TILE_SIZE       = 512
MIN_FILL        = 0.10
KEEP_EMPTY_FRAC = 0.07
VAL_FRAC        = 0.20
SEED            = 42

CLASS_MAP = {
    "Built_Up_Area_typ": 1,
    "Built_Up_Area_type": 1, 
    "Road":              2,
    "Water_Body":        3,
}
NUM_CLASSES = 4
CLASS_NAMES = {0: "background", 1: "building", 2: "road", 3: "water"}
# ────────────────────────────────────────────────────────────────────

def load_vectors(shp_dirs: list[Path], class_map: dict) -> gpd.GeoDataFrame:
    frames = []
    for shp_dir in shp_dirs:
        if not shp_dir.exists():
            print(f"  [WARN] {shp_dir} not found")
            continue
        for layer, cls_id in class_map.items():
            shp_path = shp_dir / f"{layer}.shp"
            if not shp_path.exists():
                continue
            gdf = gpd.read_file(shp_path)
            gdf["class_id"] = cls_id
            gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
            frames.append(gdf[["geometry", "class_id"]])
            print(f"  Loaded {layer}.shp from {shp_dir.parent.name} -> class {cls_id} ({len(gdf)} polygons)")
    if not frames:
        raise RuntimeError("No vector layers loaded. Check CLASS_MAP and shapefile paths.")
    combined = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(combined, geometry="geometry")

def rasterize_mask(gdf_clipped: gpd.GeoDataFrame, transform, width: int, height: int) -> np.ndarray:
    if gdf_clipped.empty:
        return np.zeros((height, width), dtype=np.uint8)
    shapes = list(zip(gdf_clipped.geometry, gdf_clipped.class_id))
    return rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8, all_touched=True)

def tile_raster(tif_path: Path, vectors: gpd.GeoDataFrame, tile_size: int, img_dir: Path, mask_dir: Path, min_fill: float) -> list[dict]:
    records = []
    stem = tif_path.stem

    with rasterio.open(tif_path) as src:
        n_cols = src.width  // tile_size
        n_rows = src.height // tile_size
        print(f"  Tiling {tif_path.name} ({src.width}x{src.height}) -> {n_cols}x{n_rows} = {n_cols * n_rows} tiles")

        for row_idx in range(n_rows):
            for col_idx in range(n_cols):
                window = Window(col_off=col_idx * tile_size, row_off=row_idx * tile_size, width=tile_size, height=tile_size)
                tile_transform = src.window_transform(window)
                tile_img = src.read(window=window)

                if tile_img.max() == 0:
                    continue
                valid_frac = np.count_nonzero(tile_img[0]) / (tile_size * tile_size)
                if valid_frac < min_fill:
                    continue

                tile_bounds = rasterio.windows.bounds(window, src.transform)
                tile_box = box(*tile_bounds)

                gdf_clip = vectors[vectors.geometry.intersects(tile_box)].copy()
                if not gdf_clip.empty:
                    gdf_clip = gpd.clip(gdf_clip, tile_box)

                mask = rasterize_mask(gdf_clip, tile_transform, tile_size, tile_size)
                tile_name = f"{stem}_r{row_idx:04d}_c{col_idx:04d}"

                img_profile = src.profile.copy()
                img_profile.update(width=tile_size, height=tile_size, transform=tile_transform, driver="GTiff")
                img_path = img_dir / f"{tile_name}.tif"
                with rasterio.open(img_path, "w", **img_profile) as dst:
                    dst.write(tile_img)

                mask_profile = img_profile.copy()
                mask_profile.update(count=1, dtype="uint8", nodata=0)
                mask_path = mask_dir / f"{tile_name}_mask.tif"
                with rasterio.open(mask_path, "w", **mask_profile) as dst:
                    dst.write(mask[np.newaxis, :, :])

                records.append({"source_tif": tif_path.name, "tile_name": tile_name, "row": row_idx, "col": col_idx, "has_labels": int(mask.max() > 0), "geometry": tile_box})
    return records

def scan_masks(mask_dir: Path) -> tuple[list, list, dict, dict]:
    empty_stems, labelled_stems = [], []
    pixel_counts: Counter = Counter()
    tile_class_ratios: dict[str, dict[int, float]] = {}
    
    masks = sorted(mask_dir.glob("*_mask.tif"))
    total = len(masks)
    print(f"\n  Scanning {total} masks ...")

    for i, mpath in enumerate(masks):
        stem = mpath.stem.replace("_mask", "")
        with rasterio.open(mpath) as src:
            arr = src.read(1)
            
        unique, counts = np.unique(arr, return_counts=True)
        tile_area = arr.size 
        
        ratios = {int(cls_id): float(cnt) / tile_area for cls_id, cnt in zip(unique, counts)}
        tile_class_ratios[stem] = ratios
        
        for cls_id, cnt in zip(unique, counts):
            pixel_counts[int(cls_id)] += int(cnt)
            
        fg_classes = [c for c in unique if c != 0]
        if len(fg_classes) == 0:
            empty_stems.append(stem)
        else:
            labelled_stems.append(stem)
            
        if (i + 1) % 5000 == 0 or i + 1 == total:
            print(f"    [{i+1:>6}/{total}] empty={len(empty_stems)} labelled={len(labelled_stems)}")
            
    return empty_stems, labelled_stems, dict(pixel_counts), tile_class_ratios

def classify_for_split(tile_class_ratios: dict) -> dict:
    """Classifies a tile primarily to ensure rare classes like water and building guarantee a proportional presence in val split."""
    split_bucket = {}
    for stem, ratios in tile_class_ratios.items():
        if ratios.get(3, 0) > 0:
            split_bucket[stem] = 3 # Prioritize water
        elif ratios.get(1, 0) > 0:
            split_bucket[stem] = 1 # Then building
        elif ratios.get(2, 0) > 0:
            split_bucket[stem] = 2 # Then road
        else:
            split_bucket[stem] = -1 # Background
    return split_bucket

def filter_empty(empty_stems: list[str], keep_frac: float, rng: random.Random) -> list[str]:
    n_keep = max(1, int(len(empty_stems) * keep_frac))
    kept = rng.sample(empty_stems, n_keep)
    print(f"  Empty tiles: {len(empty_stems)} total -> keeping {n_keep} ({keep_frac*100:.0f} %)")
    return kept

def stratified_split(stems: list[str], split_buckets: dict[str, int], val_frac: float, rng: random.Random) -> tuple[list[str], list[str]]:
    buckets: dict[int, list[str]] = defaultdict(list)
    for s in stems: buckets[split_buckets.get(s, -1)].append(s)
    train_stems, val_stems = [], []
    for cls_id in sorted(buckets.keys()):
        bucket = buckets[cls_id]
        rng.shuffle(bucket)
        n_val = max(1, int(len(bucket) * val_frac))
        val_stems.extend(bucket[:n_val])
        train_stems.extend(bucket[n_val:])
    return train_stems, val_stems

def compute_class_weights(pixel_counts: dict, num_classes: int) -> dict:
    total_px = sum(pixel_counts.values())
    freqs = [pixel_counts.get(c, 0) / total_px if total_px > 0 else 0.0 for c in range(num_classes)]
    median_freq = float(np.median([f for f in freqs if f > 0]))
    weights = {c: round(float(median_freq) / float(freqs[c]), 4) if freqs[c] > 0 else 0.0 for c in range(num_classes)}
    return weights

def copy_tiles_with_oversampling(stems_list: list, src_img: Path, src_mask: Path, dst_img: Path, dst_mask: Path) -> None:
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_mask.mkdir(parents=True, exist_ok=True)
    
    stem_counts = Counter(stems_list)
    for stem, count in stem_counts.items():
        img_src, msk_src = src_img / f"{stem}.tif", src_mask / f"{stem}_mask.tif"
        if img_src.exists() and msk_src.exists():
            # Guarantee the original copy exists
            shutil.copy2(img_src, dst_img / img_src.name)
            shutil.copy2(msk_src, dst_mask / msk_src.name)
            
            # Additional augments
            for i in range(1, count):
                aug_img_name = f"{stem}_aug{i}.tif"
                aug_msk_name = f"{stem}_aug{i}_mask.tif"
                shutil.copy2(img_src, dst_img / aug_img_name)
                shutil.copy2(msk_src, dst_mask / aug_msk_name)

def copy_tiles(stems: list, src_img: Path, src_mask: Path, dst_img: Path, dst_mask: Path) -> None:
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_mask.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        img_src, msk_src = src_img / f"{stem}.tif", src_mask / f"{stem}_mask.tif"
        if img_src.exists() and msk_src.exists():
            shutil.copy2(img_src, dst_img / img_src.name)
            shutil.copy2(msk_src, dst_mask / msk_src.name)

def main() -> None:
    rng = random.Random(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print("  MULTI-SOURCE 512x512 TILING & CURATION PIPELINE")
    print("  WITH CRITICAL ACCURACY LOGIC")
    print("=" * 60)

    # 1. Tiling Phase
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/6] Loading vector labels...")
    vectors = load_vectors(SHP_DIRS, CLASS_MAP)
    vectors.sindex

    print("\n[2/6] Standardized Tiling across sources...")
    all_records = []
    tif_files = []
    for d in TIF_DIRS:
        if d.exists(): tif_files.extend(list(d.glob("*.tif")))
    
    for tif in sorted(tif_files):
        records = tile_raster(tif, vectors, TILE_SIZE, IMG_DIR, MASK_DIR, MIN_FILL)
        all_records.extend(records)

    if all_records:
        from shapely.geometry import mapping
        gdf_index = gpd.GeoDataFrame(all_records, crs="EPSG:32643", geometry="geometry")
        gdf_index.to_file(OUT_DIR / "tile_index.gpkg", driver="GPKG")

    # 2. Curation Phase
    print("\n[3/6] Scanning masks & classifying...")
    empty, labelled, pixel_counts, tile_ratios = scan_masks(MASK_DIR)
    kept_empty = filter_empty(empty, KEEP_EMPTY_FRAC, rng)
    curated = labelled + kept_empty

    print("\n[4/6] Class-Balanced split...")
    split_buckets = classify_for_split(tile_ratios)
    train_stems, val_stems = stratified_split(curated, split_buckets, VAL_FRAC, rng)
    
    print("\n[5/6] Rare Class Oversampling & Hard-Negative Mining...")
    oversampled_train: list[str] = []
    total_oversampled: int = 0
    total_hard_neg: int = 0

    for stem in train_stems:
        oversampled_train.append(stem) # the original
        r = tile_ratios.get(stem, {})

        # Rare Class: >10% water or road
        if r.get(2, 0) > 0.10 or r.get(3, 0) > 0.10:
            oversampled_train.append(stem)
            oversampled_train.append(stem)
            total_oversampled += 1
        
        # Hard Negative: Sparse Road (<5%) but massive Background (>=80%) -> 'Kancha' road visual proxy
        elif 0 < r.get(2, 0) < 0.05 and r.get(0, 0) >= 0.80:
            oversampled_train.append(stem)
            total_hard_neg += 1
            
    print(f"      -> {total_oversampled} rare class tiles duplicated (3x)")
    print(f"      -> {total_hard_neg} hard-negative sparsely labeled road tiles duplicated (2x)")

    print(f"\n[6/6] Copying augmented tiles to {DATASET_DIR} ...")
    if DATASET_DIR.exists(): shutil.rmtree(DATASET_DIR)
    copy_tiles_with_oversampling(oversampled_train, IMG_DIR, MASK_DIR, DATASET_DIR / "train" / "images", DATASET_DIR / "train" / "masks")
    copy_tiles(val_stems, IMG_DIR, MASK_DIR, DATASET_DIR / "val" / "images", DATASET_DIR / "val" / "masks")

    weights = compute_class_weights(pixel_counts, NUM_CLASSES)
    weights_path = DATASET_DIR / "class_weights.json"
    
    with open(weights_path, "w") as f:
        json.dump({
            "class_names": CLASS_NAMES,
            "pixel_counts": pixel_counts,
            "weights": weights,
            "train_size_original": len(train_stems),
            "train_size_oversampled": len(oversampled_train),
            "val_size": len(val_stems),
            "kept_empty_tiles": len(kept_empty),
            "total_original_tiles": len(empty) + len(labelled),
        }, f, indent=2, default=str)

    print("\n" + "=" * 90)
    print("  AUDIT REPORT - UNIFIED DATASET (ADVANCED ACCURACY METRICS)")
    print("=" * 90)
    
    print(f"{'Class':<12} | {'Tr. Stems':<10} | {'Tr. (Aug)':<10} | {'Val Tiles':<10} | {'Weight':<8} | {'Px-to-Bg R.':<12} | {'Flag'}")
    print("-" * 90)
    
    total_px = sum(pixel_counts.values())
    bg_px = max(1, pixel_counts.get(0, 1)) # avoid dev zero
    
    # Train buckets for original stems
    t_cnts_orig: dict[int, int] = Counter(split_buckets.get(s, -1) for s in train_stems)
    # Train buckets for augmented stems
    t_cnts_aug: dict[int, int] = Counter(split_buckets.get(s, -1) for s in oversampled_train)
    v_cnts: dict[int, int] = Counter(split_buckets.get(s, -1) for s in val_stems)
    
    for c in range(-1, NUM_CLASSES):
        c_label = "Background" if c == -1 else CLASS_NAMES.get(c, f"Class {c}").title()
        
        t_orig = t_cnts_orig.get(c, 0)
        t_aug = t_cnts_aug.get(c, 0)
        v_cnt = v_cnts.get(c, 0)
        
        if (t_aug + v_cnt) == 0 and c != -1:
            continue
            
        weight_str = f"{weights.get(c, 0.0):.4f}" if c != -1 else "N/A"
        
        flag = ""
        px_to_bg = "N/A"
        if c != -1:
            ratio = pixel_counts.get(c, 0) / bg_px
            px_to_bg = f"{ratio:.4f}"
            
            pct_total = pixel_counts.get(c, 0) / (total_px + 1e-9)
            if pct_total < 0.01:
                flag = "<1% TOTAL PIXELS (WARN)"
        
        print(f"{c_label:<12} | {t_orig:<10} | {t_aug:<10} | {v_cnt:<10} | {weight_str:<8} | {px_to_bg:<12} | {flag}")

    print("-" * 90)
    print(f"Total Original Tiles : {len(curated)}")
    print(f"Total Physical Tiles : {len(oversampled_train) + len(val_stems)} (w/ Oversampling)")
    print(f"Total Pixels Scanned : {total_px:,}")
    print(f"Data Directory       : {DATASET_DIR}")
    print("=" * 90 + "\n")

if __name__ == "__main__":
    main()
