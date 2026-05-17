"""
Batch Reprojection Script — MoPR Geospatial Intelligence Challenge
==================================================================
Reprojects all shapefiles in shp-file/ to match the raster CRS
(EPSG:32643 — WGS 84 / UTM zone 43N). Overwrites in-place after
backing up originals to shp-file/backup_3857/.
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import geopandas as gpd
import shutil
from pathlib import Path

# ---------- configuration ----------
BASE_DIR    = Path(__file__).resolve().parent
SHP_DIR     = BASE_DIR / "shp-file"
BACKUP_DIR  = SHP_DIR / "backup_3857"
TARGET_EPSG = 32643
# -----------------------------------

# Sidecar extensions that travel with a .shp file
SHP_SIDECARS = [".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx",
                ".shp.xml"]


def get_shp_layers(shp_dir: Path) -> list[str]:
    """Return unique layer basenames (without extension)."""
    return sorted({p.stem for p in shp_dir.glob("*.shp") if p.is_file()})


def backup_layer(shp_dir: Path, backup_dir: Path, layer: str) -> None:
    """Copy all sidecar files for *layer* into *backup_dir*."""
    backup_dir.mkdir(exist_ok=True)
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

    layers = get_shp_layers(SHP_DIR)
    print(f"\nFound {len(layers)} shapefile layer(s) in {SHP_DIR.name}/\n")

    for layer in layers:
        # 1. Backup originals
        backup_layer(SHP_DIR, BACKUP_DIR, layer)

        # 2. Reproject
        try:
            status = reproject_layer(SHP_DIR, layer, TARGET_EPSG)
        except Exception as e:
            status = f"ERROR: {e}"

        print(f"  {layer:<30s}  {status}")

    print(f"\nOriginals backed up to: {BACKUP_DIR}")
    print("Done.\n")


if __name__ == "__main__":
    main()
