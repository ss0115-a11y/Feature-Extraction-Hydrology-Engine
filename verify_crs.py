"""
CRS Verification Script — MoPR Geospatial Intelligence Challenge
=================================================================
Scans ALL raster imagery (.tif) and ALL shapefile layers (.shp) in
the Punjab training dataset and verifies that their Coordinate
Reference Systems (CRS) match. Produces a clear summary table.
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import rasterio
import geopandas as gpd
import os
import sys
from pathlib import Path

# ---------- configuration ----------
BASE_DIR   = Path(__file__).resolve().parent
SHP_DIR    = BASE_DIR / "shp-file"
RASTER_EXT = {".tif"}          # .ecw requires a licensed ERDAS driver; skip
VECTOR_EXT = {".shp"}
# -----------------------------------


def collect_files(directory: Path, extensions: set) -> list[Path]:
    """Return sorted list of files in *directory* matching *extensions*."""
    return sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in extensions and p.is_file()
    )


def get_raster_info(path: Path) -> dict:
    """Open a raster and return CRS + basic metadata."""
    with rasterio.open(path) as src:
        return {
            "crs":    src.crs,
            "epsg":   src.crs.to_epsg() if src.crs else None,
            "width":  src.width,
            "height": src.height,
            "bands":  src.count,
            "bounds": src.bounds,
            "res":    src.res,
        }


def get_vector_info(path: Path) -> dict:
    """Read a shapefile header and return CRS + basic metadata."""
    gdf = gpd.read_file(path)
    crs = gdf.crs
    return {
        "crs":       crs,
        "epsg":      crs.to_epsg() if crs else None,
        "features":  len(gdf),
        "geom_type": gdf.geom_type.unique().tolist(),
        "bounds":    gdf.total_bounds.tolist(),
    }


def main() -> None:
    print("=" * 70)
    print("  CRS VERIFICATION — Punjab Training Dataset")
    print("=" * 70)

    # ── 1. Rasters ─────────────────────────────────────────────────────
    raster_files = collect_files(BASE_DIR, RASTER_EXT)
    if not raster_files:
        print("\n[!] No .tif files found in", BASE_DIR)
    else:
        print(f"\n[RASTERS] Found {len(raster_files)} raster file(s):\n")

    raster_infos = {}
    for rf in raster_files:
        try:
            info = get_raster_info(rf)
            raster_infos[rf.name] = info
            print(f"  • {rf.name}")
            print(f"      CRS  : {info['crs']}  (EPSG:{info['epsg']})")
            print(f"      Size : {info['width']} x {info['height']} px, "
                  f"{info['bands']} band(s), res {info['res']}")
        except Exception as e:
            print(f"  [X] {rf.name}  ->  ERROR: {e}")

    # ── 2. Vectors ─────────────────────────────────────────────────────
    vector_files = collect_files(SHP_DIR, VECTOR_EXT)
    if not vector_files:
        print("\n[!] No .shp files found in", SHP_DIR)
    else:
        print(f"\n[VECTORS] Found {len(vector_files)} shapefile layer(s):\n")

    vector_infos = {}
    for vf in vector_files:
        try:
            info = get_vector_info(vf)
            vector_infos[vf.name] = info
            print(f"  • {vf.name}")
            print(f"      CRS      : {info['crs']}  (EPSG:{info['epsg']})")
            print(f"      Features : {info['features']}  |  "
                  f"Geometry : {', '.join(info['geom_type'])}")
        except Exception as e:
            print(f"  [X] {vf.name}  ->  ERROR: {e}")

    # ── 3. Cross-comparison ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  CROSS-CRS COMPARISON (every raster <-> every shapefile)")
    print("=" * 70 + "\n")

    if not raster_infos or not vector_infos:
        print("  Cannot compare — missing raster or vector data.\n")
        sys.exit(1)

    all_match   = True
    mismatches  = []

    for rname, rinfo in raster_infos.items():
        for vname, vinfo in vector_infos.items():
            r_epsg = rinfo["epsg"]
            v_epsg = vinfo["epsg"]

            if r_epsg is not None and v_epsg is not None:
                match = r_epsg == v_epsg
            else:
                # Fall back to full CRS object comparison
                match = rinfo["crs"] == vinfo["crs"]

            status = "[OK] MATCH" if match else "[!!] MISMATCH"
            print(f"  {rname:<40s}  <->  {vname:<30s}  {status}"
                  f"   (EPSG:{r_epsg} vs EPSG:{v_epsg})")

            if not match:
                all_match = False
                mismatches.append((rname, r_epsg, vname, v_epsg))

    # ── 4. Summary ─────────────────────────────────────────────────────
    print("\n" + "-" * 70)
    if all_match:
        print("  >>> ALL CRS values MATCH -- you are ready to generate "
              "training masks!")
    else:
        print(f"  [!] {len(mismatches)} MISMATCH(ES) detected. "
              "You must reproject before tiling.\n")
        for rn, re, vn, ve in mismatches:
            print(f"     * {rn} (EPSG:{re})  !=  {vn} (EPSG:{ve})")
        print("\n  Tip: use  gdf = gdf.to_crs(epsg=<target>)  or  "
              "gdalwarp -t_srs EPSG:<target>  to reproject.")
    print("-" * 70 + "\n")

    sys.exit(0 if all_match else 1)


if __name__ == "__main__":
    main()