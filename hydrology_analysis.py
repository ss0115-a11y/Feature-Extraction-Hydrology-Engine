"""
Problem Statement 2: Hydrology Analysis Pipeline
=================================================
Automated drainage network extraction using the WhiteboxTools library.
This script picks up exactly where `process_terrain.py` left off. It takes
the bare-earth DTM (`thandalam_dtm.tif`), removes digital sinkholes, 
calculates flow direction/accumulation, extracts the stream network, and 
creates a final vector Shapefile of the drainage system.

Dependencies:
    pip install whitebox

Usage:
    python hydrology_analysis.py
"""

import os
import sys
from pathlib import Path

try:
    import whitebox
except ImportError:
    print("[ERROR] 'whitebox' library not found. Install with: pip install whitebox")
    sys.exit(1)

# ─── CONFIGURATION ──────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
INPUT_DTM = BASE_DIR / "thandalam_dtm.tif"
OUTPUT_DIR = BASE_DIR / "Hydrology_Results"
# ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  HYDROLOGY ANALYSIS PIPELINE (WhiteboxTools)")
    print("=" * 70)

    # 1. Check if the input file exists
    if not INPUT_DTM.exists():
        print(f"[ERROR] Input DTM not found: {INPUT_DTM.name}")
        print("  Ensure that 'thandalam_dtm.tif' exists in the current directory.")
        return

    # 2. Setup the output environment
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory initialized at: {OUTPUT_DIR.name}/\n")

    # Initialize WhiteboxTools and suppress verbose terminal logs
    wbt = whitebox.WhiteboxTools()
    wbt.set_verbose_mode(False)
    
    # Optional but good practice: set the WBT working directory
    wbt.work_dir = str(OUTPUT_DIR)

    # Define absolute strings for all file paths as expected by WBT
    in_dtm      = str(INPUT_DTM)
    out_fill    = str(OUTPUT_DIR / "1_filled_dtm.tif")
    out_pointer = str(OUTPUT_DIR / "2_d8_pointer.tif")
    out_accum   = str(OUTPUT_DIR / "3_flow_accumulation.tif")
    out_streams = str(OUTPUT_DIR / "4_streams_raster.tif")
    out_vector  = str(OUTPUT_DIR / "5_Final_Drainage_Network.shp")

    # ─── 3. PIPELINE EXECUTION ──────────────────────────────────────

    # Step 1: Fill Depressions
    # Removes digital sinkholes so water can flow continuously.
    print("[1/5] Filling Depressions in DTM...")
    if wbt.fill_depressions(dem=in_dtm, output=out_fill):
        print("      -> Saved: 1_filled_dtm.tif")
    else:
        print("[ERROR] Failed to fill depressions.")
        return

    # Step 2: D8 Flow Pointer
    # Calculates the flow direction from each cell to its steepest downslope neighbor.
    print("[2/5] Calculating D8 Flow Pointer (Flow Direction)...")
    if wbt.d8_pointer(dem=out_fill, output=out_pointer):
        print("      -> Saved: 2_d8_pointer.tif")
    else:
        print("[ERROR] Failed to calculate D8 Flow Pointer.")
        return

    # Step 3: D8 Flow Accumulation
    # Accumulates flow down the drainage network. 
    # 'pntr=True' indicates the input is a flow pointer, not a raw DEM.
    # 'out_type="cells"' counts the number of upstream cells.
    print("[3/5] Calculating D8 Flow Accumulation...")
    if wbt.d8_flow_accumulation(input=out_pointer, output=out_accum, out_type="cells", pntr=True):
        print("      -> Saved: 3_flow_accumulation.tif")
    else:
        print("[ERROR] Failed to calculate D8 Flow Accumulation.")
        return

    # Step 4: Extract Streams
    # Extracts the drainage network using a specified accumulation threshold.
    # 1500 cells means a stream begins once 1500 upstream pixels drain into it.
    print("[4/5] Extracting Stream Network (threshold: 1500 cells)...")
    if wbt.extract_streams(flow_accum=out_accum, output=out_streams, threshold=1500.0):
        print("      -> Saved: 4_streams_raster.tif")
    else:
        print("[ERROR] Failed to extract streams.")
        return

    # Step 5: Raster Streams to Vector
    # Converts the raster grid of streams into a vector Shapefile.
    # Requires the D8 pointer to correctly route the vector lines downslope.
    print("[5/5] Converting Raster Streams to Vector Shapefile...")
    if wbt.raster_streams_to_vector(streams=out_streams, d8_pntr=out_pointer, output=out_vector):
        print("      -> Saved: 5_Final_Drainage_Network.shp")
    else:
        print("[ERROR] Failed to convert streams to vector.")
        return

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE!")
    print(f"  All intermediate and final files are saved in: {OUTPUT_DIR.name}/")
    print("  You can now drag '5_Final_Drainage_Network.shp' into QGIS.")
    print("=" * 70)

if __name__ == "__main__":
    main()
