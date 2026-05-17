"""
512x512 Tiling Pipeline — MoPR Geospatial Intelligence Challenge
=================================================================
Slices each drone orthophoto (.tif) into 512x512 pixel tiles and
generates matching multi-class segmentation masks by rasterizing
the aligned shapefile vector labels.

Output structure
----------------
output/
  images/          ← RGB (or RGBA) tiles  as GeoTIFF
  masks/           ← single-band class masks as GeoTIFF
  tile_index.gpkg  ← OGC-compliant GeoPackage with tile footprints

Class map
---------
  0 = background
  1 = building / built-up area
  2 = road
  3 = water body
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.transform import from_bounds
import geopandas as gpd
import numpy as np
from pathlib import Path
from shapely.geometry import box
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
SHP_DIR    = BASE_DIR / "shp-file"
OUT_DIR    = BASE_DIR / "output"
IMG_DIR    = OUT_DIR / "images"
MASK_DIR   = OUT_DIR / "masks"

TILE_SIZE  = 512          # pixels
MIN_FILL   = 0.10         # skip tiles that are < 10 % valid data

# Feature-class → integer label mapping
# Adjust if you add more classes (e.g. railway, utility, bridge)
CLASS_MAP = {
    "Built_Up_Area_typ": 1,   # buildings
    "Road":              2,   # roads (polygon)
    "Water_Body":        2,   # water bodies (polygon) → change to 3 if you want separate class
}
# For the challenge you need: buildings=1, roads=2, water=3
# Update the right-hand values above as needed.
CLASS_MAP_DEFAULT = {
    "Built_Up_Area_typ": 1,
    "Road":              2,
    "Water_Body":        3,
}
CLASS_MAP = CLASS_MAP_DEFAULT        # using the 3-class map
# ────────────────────────────────────────────────────────────────────


def load_vectors(shp_dir: Path, class_map: dict) -> gpd.GeoDataFrame:
    """Load and merge relevant shapefiles with a 'class_id' column."""
    frames = []
    for layer, cls_id in class_map.items():
        shp_path = shp_dir / f"{layer}.shp"
        if not shp_path.exists():
            print(f"  [WARN] {shp_path.name} not found, skipping")
            continue
        gdf = gpd.read_file(shp_path)
        gdf["class_id"] = cls_id
        # Keep only polygon / multipolygon features (drop points/lines)
        gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
        frames.append(gdf[["geometry", "class_id"]])
        print(f"  Loaded {layer}.shp  ->  class {cls_id}  "
              f"({len(gdf)} polygons)")
    if not frames:
        raise RuntimeError("No vector layers loaded — check CLASS_MAP.")
    combined = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(combined, geometry="geometry")


def rasterize_mask(gdf_clipped: gpd.GeoDataFrame,
                   transform, width: int, height: int) -> np.ndarray:
    """Burn vector geometries into a (height, width) uint8 array."""
    if gdf_clipped.empty:
        return np.zeros((height, width), dtype=np.uint8)
    shapes = list(zip(gdf_clipped.geometry, gdf_clipped.class_id))
    return rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )


def tile_raster(tif_path: Path,
                vectors: gpd.GeoDataFrame,
                tile_size: int,
                img_dir: Path,
                mask_dir: Path,
                min_fill: float) -> list[dict]:
    """Slice a single raster into tiles and generate matching masks."""
    records = []
    stem = tif_path.stem

    with rasterio.open(tif_path) as src:
        n_cols = src.width  // tile_size
        n_rows = src.height // tile_size
        print(f"\n  Tiling {tif_path.name}  "
              f"({src.width}x{src.height})  ->  "
              f"{n_cols}x{n_rows} = {n_cols * n_rows} tiles")

        for row_idx in range(n_rows):
            for col_idx in range(n_cols):
                # ── window in pixel space ──
                window = Window(
                    col_off=col_idx * tile_size,
                    row_off=row_idx * tile_size,
                    width=tile_size,
                    height=tile_size,
                )
                tile_transform = src.window_transform(window)

                # ── read image tile ──
                tile_img = src.read(window=window)  # (bands, h, w)

                # skip mostly-nodata tiles
                if tile_img.max() == 0:
                    continue
                valid_frac = np.count_nonzero(
                    tile_img[0]) / (tile_size * tile_size)
                if valid_frac < min_fill:
                    continue

                # ── tile bounding box in CRS coords ──
                tile_bounds = rasterio.windows.bounds(window, src.transform)
                tile_box = box(*tile_bounds)

                # ── clip vectors to this tile ──
                gdf_clip = vectors[vectors.intersects(tile_box)].copy()
                if not gdf_clip.empty:
                    gdf_clip = gpd.clip(gdf_clip, tile_box)

                # ── rasterize mask ──
                mask = rasterize_mask(
                    gdf_clip, tile_transform, tile_size, tile_size)

                # ── filename ──
                tile_name = f"{stem}_r{row_idx:04d}_c{col_idx:04d}"

                # ── save image tile ──
                img_profile = src.profile.copy()
                img_profile.update(
                    width=tile_size,
                    height=tile_size,
                    transform=tile_transform,
                    driver="GTiff",
                )
                img_path = img_dir / f"{tile_name}.tif"
                with rasterio.open(img_path, "w", **img_profile) as dst:
                    dst.write(tile_img)

                # ── save mask tile ──
                mask_profile = img_profile.copy()
                mask_profile.update(count=1, dtype="uint8", nodata=0)
                mask_path = mask_dir / f"{tile_name}_mask.tif"
                with rasterio.open(mask_path, "w", **mask_profile) as dst:
                    dst.write(mask[np.newaxis, :, :])

                # ── record for tile index ──
                records.append({
                    "source_tif": tif_path.name,
                    "tile_name":  tile_name,
                    "row":        row_idx,
                    "col":        col_idx,
                    "has_labels": int(mask.max() > 0),
                    "geometry":   tile_box,
                })

    return records


def main() -> None:
    print("=" * 60)
    print("  512x512 TILING PIPELINE")
    print("=" * 60)

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    # ── load vectors ──
    print("\nLoading vector labels...")
    vectors = load_vectors(SHP_DIR, CLASS_MAP)
    print(f"  Total merged polygons: {len(vectors)}")

    # build spatial index for fast intersection queries
    vectors.sindex

    # ── tile each raster ──
    tif_files = sorted(BASE_DIR.glob("*.tif"))
    all_records = []

    for tif in tif_files:
        records = tile_raster(
            tif, vectors, TILE_SIZE, IMG_DIR, MASK_DIR, MIN_FILL)
        all_records.extend(records)
        print(f"  -> {len(records)} tiles saved for {tif.name}")

    # ── save tile index as OGC GeoPackage ──
    if all_records:
        from shapely.geometry import mapping
        gdf_index = gpd.GeoDataFrame(all_records,
                                      crs=f"EPSG:32643",
                                      geometry="geometry")
        gpkg_path = OUT_DIR / "tile_index.gpkg"
        gdf_index.to_file(gpkg_path, driver="GPKG")
        print(f"\nTile index saved to: {gpkg_path}")

    # ── summary ──
    print("\n" + "-" * 60)
    print(f"  Total tiles generated:   {len(all_records)}")
    labelled = sum(1 for r in all_records if r["has_labels"])
    print(f"  Tiles with label data:   {labelled}")
    print(f"  Tiles without labels:    {len(all_records) - labelled}")
    print(f"\n  Images:  {IMG_DIR}")
    print(f"  Masks:   {MASK_DIR}")
    print(f"  Index:   {OUT_DIR / 'tile_index.gpkg'}")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
