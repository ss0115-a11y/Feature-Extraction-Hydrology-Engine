import sys
import shutil
import subprocess
import time
import struct
import os
from typing import Dict, Any
from pathlib import Path

def get_spatial_config(file_path) -> Dict[str, Any]:
    """Detect CRS type and return ALL pipeline parameters in native units."""
    # 1 degree latitude ~ 111,000 meters. So 1 meter ~ 0.000009 degrees.
    DEG_PER_METER = 0.000009
    try:
        with open(file_path, "rb") as f:
            f.seek(179)
            max_x = struct.unpack('<d', f.read(8))[0]
            min_x = struct.unpack('<d', f.read(8))[0]
        extent_x = max_x - min_x
        if extent_x < 360:
            print("  > Detected Lat/Lon (Geographic) coordinates.")
            return {
                "tile_size":        0.005,                # ~550m tile
                "thin_resolution":  DEG_PER_METER * 1.0,  # ~1m thinning grid
                "filter_radius":    DEG_PER_METER * 2.0,  # ~2m ground filter radius
                "grid_resolution":  DEG_PER_METER * 1.0,  # ~1m DTM cell size
            }
        else:
            print("  > Detected Projected (Metric) coordinates.")
            return {
                "tile_size":        500,
                "thin_resolution":  1.0,
                "filter_radius":    2.0,
                "grid_resolution":  1.0,
            }
    except Exception:
        return {"tile_size": 500, "thin_resolution": 1.0, "filter_radius": 2.0, "grid_resolution": 1.0}

def run_wbt(cmd_args, wd_path):
    cmd = ["whitebox_tools.exe", f"--wd={wd_path}"] + cmd_args
    print(f"    $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=wd_path)

def main():
    print("===================================================================")
    print("      ENTERPRISE TILING PIPELINE (WITH SPATIAL DECIMATION)         ")
    print("===================================================================")

    base_dir = Path(__file__).resolve().parent
    input_las = base_dir / "THANDALAM.las"
    wbt_exe = base_dir / "whitebox_tools.exe"
    
    sandbox_dir = Path.home() / "WBT_Hackathon_Sandbox"
    
    print("\n[INFO] --- STEP 1: Initializing Sandbox ---")
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir, ignore_errors=True)
        time.sleep(1)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    
    tiles_raw_dir = sandbox_dir / "tiles_raw"
    tiles_dtm_dir = sandbox_dir / "tiles_dtm"
    tiles_raw_dir.mkdir()
    tiles_dtm_dir.mkdir()

    print("  > Mapping Point Cloud into Sandbox...")
    sandbox_exe = sandbox_dir / "whitebox_tools.exe"
    sandbox_las = sandbox_dir / "THANDALAM.las"
    
    try:
        os.link(wbt_exe, sandbox_exe)
        os.link(input_las, sandbox_las)
    except OSError:
        shutil.copy2(wbt_exe, sandbox_exe)
        shutil.copy2(input_las, sandbox_las)

    if (base_dir / "plugins").exists():
        shutil.copytree(base_dir / "plugins", sandbox_dir / "plugins")

    print("\n[INFO] --- STEP 2: Tiling Phase (Spatial Chunking) ---")
    cfg = get_spatial_config(sandbox_las)
    print(f"  > Tile size:        {cfg['tile_size']}")
    print(f"  > Thin resolution:  {cfg['thin_resolution']}")
    print(f"  > Filter radius:    {cfg['filter_radius']}")
    print(f"  > Grid resolution:  {cfg['grid_resolution']}")
    
    run_wbt([
        "--run=LidarTile",
        "--input=THANDALAM.las",
        f"--width={cfg['tile_size']}",
        f"--height={cfg['tile_size']}"
    ], wd_path=sandbox_dir)
    
    print("  > Executing Search & Rescue for generated tiles...")
    chunk_count: int = 0
    all_las_files = [f for f in sandbox_dir.rglob("*") if f.suffix.lower() in ['.las', '.laz']]
    
    for f_path in all_las_files:
        if f_path.name.lower() != "thandalam.las":
            shutil.move(str(f_path), str(tiles_raw_dir / f_path.name))
            chunk_count = int(chunk_count + 1)
            print(f"    - Chunk {chunk_count}: {f_path.name}")
            
    if chunk_count == 0:
        print("\n[ERROR] Tiles vanished! Pipeline failed.")
        sys.exit(1)
        
    print(f"  > Successfully rescued {chunk_count} chunks.")

    print("\n[INFO] --- STEP 3: Processing Loop (Bare-Earth & DTM) ---")
    tiles = [f for f in tiles_raw_dir.glob("*") if f.suffix.lower() in ['.las', '.laz']]
    
    for i, tile in enumerate(tiles, start=1):
        print(f"\n  ► Processing Tile {i}/{chunk_count} [ {tile.name} ]")
        thinned_las = f"thinned_{tile.stem}.las"
        bare_earth_las = f"{tile.stem}_ground.las"
        dtm_tif = f"{tile.stem}_dtm.tif"
        
        # --- DECIMATION STEP ---
        print(f"    > Thinning point cloud (resolution={cfg['thin_resolution']})...")
        run_wbt([
            "--run=LidarThin",
            f"--input={tile.name}",
            f"--output={thinned_las}",
            f"--resolution={cfg['thin_resolution']}" 
        ], wd_path=tiles_raw_dir)

        # If the file was an empty ghost tile, LidarThin won't create an output. Skip it cleanly.
        if not (tiles_raw_dir / thinned_las).exists():
            print(f"  > [WARNING] Tile empty after thinning. Skipping...")
            continue

        # --- EXTRACT BARE EARTH (On the Thinned File) ---
        print(f"    > Extracting bare-earth points (radius={cfg['filter_radius']})...")
        run_wbt([
            "--run=LidarGroundPointFilter",
            f"--input={thinned_las}", 
            f"--output={bare_earth_las}",
            f"--radius={cfg['filter_radius']}" 
        ], wd_path=tiles_raw_dir)
        
        # --- GHOST TILE CHECK ---
        ground_file_path = tiles_raw_dir / bare_earth_las
        if not ground_file_path.exists():
            print(f"  > [WARNING] File not created. Skipping...")
            continue
            
        file_size_kb = os.path.getsize(ground_file_path) / 1024
        if file_size_kb < 5.0:
            print(f"  > [WARNING] Ghost Tile Detected ({file_size_kb:.2f} KB). Skipping triangulation...")
            continue
        
        # --- GRIDDING ---
        print(f"    > Rasterizing DTM via TIN Gridding (resolution={cfg['grid_resolution']})...")
        run_wbt([
            "--run=LidarTinGridding",
            f"--input={bare_earth_las}",
            f"--output={dtm_tif}",
            f"--resolution={cfg['grid_resolution']}",
            "--exclude_cls=0,1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18"
        ], wd_path=tiles_raw_dir)
        
        if (tiles_raw_dir / dtm_tif).exists():
            shutil.move(str(tiles_raw_dir / dtm_tif), str(tiles_dtm_dir / dtm_tif))

    print("\n[INFO] --- STEP 4: Mosaicking (Stitching DTMs) ---")
    dtm_files = [f.name for f in tiles_dtm_dir.glob("*.tif")]
    if not dtm_files:
        print("\n[ERROR] No DTMs generated across all tiles. Stitching aborted.")
        sys.exit(1)
        
    run_wbt([
        "--run=Mosaic",
        f"--inputs={','.join(dtm_files)}",
        "--output=final_dtm.tif"
    ], wd_path=tiles_dtm_dir)

    print("\n[INFO] --- STEP 5: Data Extraction & Cleanup ---")
    final_sandbox_dtm = tiles_dtm_dir / "final_dtm.tif"
    final_project_dtm = base_dir / "thandalam_dtm.tif"
    
    if final_sandbox_dtm.exists():
        shutil.copy2(final_sandbox_dtm, final_project_dtm)
        print(f"  > Master DTM safely delivered to: {final_project_dtm}")
    
    print("  > Cleaning up Sandbox...")
    shutil.rmtree(sandbox_dir, ignore_errors=True)
    print("  > Pipeline Complete! ✓")

if __name__ == "__main__":
    main()