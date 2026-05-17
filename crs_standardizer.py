import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import geopandas as gpd
import shutil
from pathlib import Path

# ---------- configuration ----------
SHP_DIRS = [
    Path(r"C:\Users\HP\Downloads\PB_training_dataSet_shp_file\PB_training_dataSet_shp_file\shp-file"),
    Path(r"C:\Users\HP\Downloads\CG_shp-file\shp-file")
]
TARGET_EPSG = 32643
# -----------------------------------

SHP_SIDECARS = [".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx", ".shp.xml"]

def get_shp_layers(shp_dir: Path) -> list[str]:
    """Return unique layer basenames (without extension)."""
    return sorted({p.stem for p in shp_dir.glob("*.shp") if p.is_file()})

def backup_layer(shp_dir: Path, backup_dir: Path, layer: str) -> None:
    """Copy all sidecar files for *layer* into *backup_dir*."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    for ext in SHP_SIDECARS:
        src = shp_dir / f"{layer}{ext}"
        if src.exists():
            shutil.copy2(src, backup_dir / src.name)

def reproject_layer(shp_dir: Path, layer: str, target_epsg: int) -> str:
    """Reproject a shapefile layer in-place. Returns status string."""
    shp_path = shp_dir / f"{layer}.shp"
    gdf = gpd.read_file(shp_path)
    src_epsg = gdf.crs.to_epsg() if gdf.crs else None

    if src_epsg == target_epsg:
        return f"SKIP  (already EPSG:{target_epsg})"

    gdf_reproj = gdf.to_crs(epsg=target_epsg)
    # Overwrite the original shapefile
    gdf_reproj.to_file(shp_path, driver="ESRI Shapefile")
    return f"OK    EPSG:{src_epsg} -> EPSG:{target_epsg}  ({len(gdf)} features)"

def main() -> None:
    print("=" * 60)
    print("  BATCH REPROJECTION -> EPSG:32643 (UTM 43N)")
    print("=" * 60)

    for shp_dir in SHP_DIRS:
        print(f"\nProcessing directory: {shp_dir}")
        if not shp_dir.exists():
            print(f"  [WARN] Directory not found: {shp_dir}")
            continue

        layers = get_shp_layers(shp_dir)
        print(f"  Found {len(layers)} shapefile layer(s)")
        
        backup_dir = shp_dir.parent / "backup_original_crs"

        for layer in layers:
            # 1. Backup originals
            backup_layer(shp_dir, backup_dir, layer)

            # 2. Reproject
            try:
                status = reproject_layer(shp_dir, layer, TARGET_EPSG)
            except Exception as e:
                status = f"ERROR: {e}"

            print(f"    {layer:<30s}  {status}")

        print(f"  Originals backed up to: {backup_dir}")

    print("\nDone.\n")

if __name__ == "__main__":
    main()
