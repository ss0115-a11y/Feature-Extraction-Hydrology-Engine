"""
Tile Stitching Pipeline — MoPR Geospatial Intelligence
======================================================
Takes a directory of 512x512 predicted GeoTIFF tiles (_pred.tif)
and seamlessly merges them back into a massive, full-village orthomask
while rigorously preserving the OGC coordinate reference system (EPSG:32643).

Execution:
    python stitch.py
"""

import os
import glob
import rasterio
from rasterio.merge import merge
from pathlib import Path

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
PRED_DIR      = BASE_DIR / "predictions"
OUTPUT_DIR    = BASE_DIR / "final_outputs"
OUTPUT_TIF    = OUTPUT_DIR / "full_village_predicted.tif"
# ────────────────────────────────────────────────────────────────────

def stitch_tiles():
    print("=" * 60)
    print("  PHASE 6: FULL VILLAGE TILE STITCHING")
    print("=" * 60)

    # 1. Gather all predicted spatial tiles
    search_pattern = str(PRED_DIR / "*_pred.tif")
    dem_fps = glob.glob(search_pattern)

    if not dem_fps:
        print(f"ERROR: No predicted GeoTIFFs found in {PRED_DIR}. Run Phase 3 Inference first.")
        return

    print(f"Found {len(dem_fps)} prediction tiles.")
    print("Analyzing spatial bounds and computing merged transform matrix...")

    # 2. Open all tiles dynamically (Read-Only)
    src_files_to_mosaic = []
    for fp in dem_fps:
        try:
            src = rasterio.open(fp)
            src_files_to_mosaic.append(src)
        except Exception as e:
            print(f"Skipping corrupted tile {fp}: {e}")

    if not src_files_to_mosaic:
        print("ERROR: Could not open any tiles.")
        return

    # 3. Mathematically merge the arrays based on their geographic metadata coordinates
    print(f"Stitching tiles together (EPSG:{src_files_to_mosaic[0].crs.to_epsg()}). This may take a moment for large datasets...")
    mosaic, out_trans = merge(src_files_to_mosaic)

    # 4. Copy the OGC metadata from the first tile to inherit CRS and bands
    out_meta = src_files_to_mosaic[0].meta.copy()
    
    # 5. Update metadata with the massive merged dimensions
    out_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_trans,
        "compress": "lzw"  # Important: LZW compression keeps the massive output file small
    })

    # 6. Ensure output directory exists and save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Flushing massive array to disk...")
    with rasterio.open(OUTPUT_TIF, "w", **out_meta) as dest:
        dest.write(mosaic)

    # 7. Safely close all memory handles
    for src in src_files_to_mosaic:
        src.close()

    print("\nStitching complete!")
    print(f"Output saved to: {OUTPUT_TIF}")
    print(f"Final resolution: {mosaic.shape[2]} x {mosaic.shape[1]} pixels (W x H)")

if __name__ == "__main__":
    stitch_tiles()
