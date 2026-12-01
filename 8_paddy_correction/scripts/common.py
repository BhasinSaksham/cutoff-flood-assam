"""Shared settings for the paddy correction (new work; reads the original project files, never writes them)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # repo root (works wherever you clone it)
OUT = ROOT / "8_paddy_correction"
REF = ROOT / "4_input_data" / "s1_pre_20260717.tif"          # reference 10 m grid (EPSG:32646)
AUX = ROOT / "4_input_data" / "aux_jrc_hand.tif"
MODELS = [ROOT / f"5_outputs/step4_trained_models/models/unet_seed{k}.pth" for k in range(5)]
FLOOD_BITS = ROOT / "5_outputs/step6_flood_maps/flood_bits.tif"
FLOOD_COUNT = ROOT / "5_outputs/step6_flood_maps/flood_count.tif"
DISTRICTS = ROOT / "5_outputs/step7_road_network/districts.gpkg"
BBOX = (93.90, 26.40, 95.30, 27.30)
THRESHOLD = 0.35; JRC_PERMANENT_PCT = 80; HAND_MAX_M = 15
VV_RANGE = (-30.0, 0.0); VH_RANGE = (-35.0, -5.0)
def load_aligned(name, chunk=1024):
    """Read inputs_past_radar/<name>.tif (dB x 100) and resample it onto the project grid with the measured
    offset field (outputs/shift_fields/<name>.npz, from shiftmap.py). Returns float32 dB, NaN = no data."""
    import numpy as np, rasterio
    from scipy.ndimage import map_coordinates
    from scipy.interpolate import RegularGridInterpolator
    z = np.load(OUT / f"outputs/shift_fields/{name}.npz")
    fy = RegularGridInterpolator((z["gy"], z["gx"]), z["dy"], bounds_error=False, fill_value=None)
    fx = RegularGridInterpolator((z["gy"], z["gx"]), z["dx"], bounds_error=False, fill_value=None)
    with rasterio.open(OUT / f"inputs_past_radar/{name}.tif") as d:
        raw = d.read().astype(np.float32)
    raw[raw == -32768] = np.nan
    raw /= 100.0
    _, H, W = raw.shape
    out = np.empty_like(raw)
    cols = np.arange(W, dtype=np.float32)
    for r0 in range(0, H, chunk):
        rows = np.arange(r0, min(r0 + chunk, H), dtype=np.float32)
        R, C = np.meshgrid(rows, cols, indexing="ij")
        q = np.stack([R.ravel(), C.ravel()], 1)
        rr = R + fy(q).reshape(R.shape); cc = C + fx(q).reshape(C.shape)
        for b in range(raw.shape[0]):
            out[b, r0:r0 + len(rows)] = map_coordinates(raw[b], [rr, cc], order=0, mode="constant", cval=np.nan)
    return out

# Same orbit as the 2026 pair (orbit 4, descending). (mid-July "before", late-July "after")
PAIRS = {2026: ("2026-07-17", "2026-07-29"),   # used only to calibrate and check the data source
         2022: ("2022-07-07", "2022-07-19"),   # no 31 Jul RTC scene; 10 days earlier in the season
         2023: ("2023-07-14", "2023-07-26"),
         2025: ("2025-07-15", "2025-07-27")}
