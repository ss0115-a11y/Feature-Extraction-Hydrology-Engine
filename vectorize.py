"""
Phase 4: Post-Processing & Vectorization — MoPR Geospatial Intelligence
=======================================================================
Converts raw raster prediction masks into clean, OGC-compliant, 
governance-ready vector polygons (GeoPackage).

Optimizations included for professional-grade GIS data:
1. Morphological Filters (cv2.morphologyEx): Cleans "salt-and-pepper" noise 
   and fills tiny holes in roads/buildings prior to vectorization.
2. Douglas-Peucker Simplification: Removes the jagged "staircase" effect 
   inherent to raster pixels, producing smooth lines.
3. Area Filtering: Discards microscopic polygons (e.g., < 20 sq meters) 
   that are clearly AI artifacts.
"""

import os
import cv2
import rasterio
import numpy as np
import geopandas as gpd
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from rasterio.features import shapes
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.validation import make_valid

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
PRED_DIR        = BASE_DIR / "predictions"
OUTPUT_GPKG     = BASE_DIR / "village_features.gpkg"
TARGET_CRS      = "EPSG:32643"

# Classes to vectorise (0 is Background and ignored)
CLASS_MAP = {
    1: "Building",
    2: "Road",
    3: "Water"
}

# Post-processing Parameters
MIN_AREA_SQM    = 15.0     # Discard polygons smaller than this (noise)
SIMPLIFY_TOL    = 0.5      # Douglas-Peucker tolerance (meters). Larger = straighter lines.
MORPH_KERNEL_SZ = 3        # Size of the cv2 kernel for Morphological Opening/Closing
# ────────────────────────────────────────────────────────────────────

def apply_morphological_filters(mask: np.ndarray) -> np.ndarray:
    """
    Cleans raw AI predictions using mathematical morphology.
    - Opening: Removes isolated "salt" noise (stray 1-pixel predictions).
    - Closing: Fills "pepper" noise (tiny holes inside solid buildings/roads).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_KERNEL_SZ, MORPH_KERNEL_SZ))
    
    # We process each class separately so morphological operations don't blend classes
    cleaned_mask = np.zeros_like(mask)
    
    for class_id in CLASS_MAP.keys():
        # Create binary mask for the specific class
        binary = np.asarray(mask == class_id, dtype=np.uint8)
        
        # 1. Opening: Erosion followed by Dilation (removes small isolated noise)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # 2. Closing: Dilation followed by Erosion (fills small holes inside polygons)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        # Re-assign to final mask
        cleaned_mask[closed == 1] = class_id
        
    return cleaned_mask

def vectorize_tile(tif_path: Path):
    """
    Reads a _pred.tif, cleans it, and extracts Shapely polygons.
    Returns a list of dicts with {'geometry': Polygon, 'class_id': int, 'class_name': str}
    """
    polygons = []
    
    with rasterio.open(tif_path) as src:
        mask = src.read(1)
        transform = src.transform
        
    # Apply Mathematical Morphology to clean the raster before vector extraction
    clean_mask = apply_morphological_filters(mask)
    
    # Extract geometries from connected pixel clusters
    # rasterio.features.shapes yields (geojson_geom, pixel_value)
    for geom, val in shapes(clean_mask, transform=transform):
        val = int(val)
        
        # Ignore Background
        if val not in CLASS_MAP:
            continue
            
        poly = shape(geom)
        
        # Fix invalid geometries (e.g., self-intersections bowties)
        if not poly.is_valid:
            poly = make_valid(poly)
            
        # Extract only Polygon/MultiPolygon components if make_valid created a GeometryCollection
        if poly.geom_type == 'GeometryCollection':
            polys = [geom for geom in poly.geoms if geom.geom_type in ('Polygon', 'MultiPolygon')]
            if not polys:
                continue
            poly = MultiPolygon(polys) if len(polys) > 1 else polys[0]
            
        # Final check
        if poly.geom_type not in ('Polygon', 'MultiPolygon'):
            continue
            
        # Optional: Further geometric regularisation could go here 
        # (e.g. enforcing 90-degree corners on buildings using Minimum Rotated Rectangles)
        # poly = poly.minimum_rotated_rectangle if val == 1 else poly
            
        polygons.append({
            'geometry': poly,
            'class_id': val,
            'class_name': CLASS_MAP[val],
            'source_tile': tif_path.name
        })
        
    return polygons

def main():
    print("=" * 60)
    print("  PHASE 4: POST-PROCESSING & VECTORIZATION")
    print("=" * 60)
    
    if not PRED_DIR.exists():
        print(f"ERROR: {PRED_DIR.name}/ not found. Run predict.py first.")
        return
        
    # Get all predicted TIF masks (raw outputs from model)
    pred_files = [f for f in PRED_DIR.glob("*_pred.tif")]
    if not pred_files:
        print(f"ERROR: No _pred.tif files found in {PRED_DIR.name}/")
        return
        
    print(f"Vectorizing {len(pred_files)} prediction tiles...")
    print(f"Applying: Morphological Smoothing | Area > {MIN_AREA_SQM}m² | DP Simplification Tol: {SIMPLIFY_TOL}m")
    
    all_features = []
    
    # Step 1: Raster to Vector Extraction
    for tif_path in tqdm(pred_files, desc="Extracting Polygons"):
        features = vectorize_tile(tif_path)
        all_features.extend(features)
        
    if not all_features:
        print("No foreground features found to vectorize.")
        return
        
    # Convert list of dicts to a GeoPandas DataFrame
    gdf = gpd.GeoDataFrame(all_features, crs=TARGET_CRS)
    
    print(f"\nRaw Polygons Extracted: {len(gdf):,}")

    # Step 2: Douglas-Peucker Boundary Regularization & Area Filtering
    print("Applying Douglas-Peucker Simplification and Area Filters...")
    
    # Calculate area (in CRS units; EPSG:32643 is meters)
    gdf['area_sqm'] = gdf.geometry.area
    
    # Filter out microscopic AI noise fragments
    gdf = gdf[gdf['area_sqm'] >= MIN_AREA_SQM].copy()
    
    # Simplify geometries (Douglas-Peucker native to Geopandas)
    # This turns jagged staircase pixels into smooth, continuous vector lines
    gdf['geometry'] = gdf.geometry.simplify(tolerance=SIMPLIFY_TOL, preserve_topology=True)
    
    print(f"Clean Polygons Remaining: {len(gdf):,}")

    # Step 3: OGC-Compliant Export to GeoPackage
    print(f"\nExporting to OGC Geopackage: {OUTPUT_GPKG.name}")
    
    # Save to Geopackage (Layer name 'predictions')
    # Automatically handles schema and spatial indexing
    gdf.to_file(OUTPUT_GPKG, driver="GPKG", layer="village_features")
    
    print("\nPhase 4 Complete!")
    print(f"Your governance-ready GIS vectors are available at:")
    print(f" -> {OUTPUT_GPKG}")
    print("\nYou can now drag this .gpkg directly into QGIS or ArcGIS to visualize the buildings, roads, and water alongside the original orthophoto.")

if __name__ == '__main__':
    main()
