"""Step 2: make the Planetary Computer radar look like the Earth Engine radar the model was trained on.

Both sources have the SAME 2026 acquisitions (17 and 29 July, orbit 4). We match the value distribution of
each band (quantile mapping) using 17 July, then check the mapping on 29 July, which it has never seen.
Output: outputs/calibration.json (the mapping) and calibration numbers printed to the log.
"""
import json, os, sys
import numpy as np, rasterio
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, OUT, load_aligned

def load(path, step=7):
    with rasterio.open(path) as d:
        a = d.read()[:, ::step, ::step].astype(np.float32)
    a[a == -32768] = np.nan
    return a / 100.0                                   # dB

ee_pre = load(ROOT / "4_input_data/s1_pre_20260717.tif")
pc_pre = load_aligned("s1rtc_20260717")[:, ::7, ::7]   # offset-corrected onto the project grid (shiftmap.py)
ee_post = load(ROOT / "4_input_data/s1_post_20260729.tif")
pc_post = load_aligned("s1rtc_20260729")[:, ::7, ::7]

Q = np.linspace(0.001, 0.999, 999)
mapping, report = {}, {}
for b, name in enumerate(("VV", "VH")):
    ok = np.isfinite(ee_pre[b]) & np.isfinite(pc_pre[b])
    qe, qp = np.quantile(ee_pre[b][ok], Q), np.quantile(pc_pre[b][ok], Q)
    mapping[name] = {"pc_quantiles": qp.round(4).tolist(), "ee_quantiles": qe.round(4).tolist()}
    raw_diff = float(np.median(ee_pre[b][ok] - pc_pre[b][ok]))
    # Check on 29 July (not used to build the mapping)
    ok2 = np.isfinite(ee_post[b]) & np.isfinite(pc_post[b])
    mapped = np.interp(pc_post[b][ok2], qp, qe)
    e = ee_post[b][ok2]
    report[name] = {
        "median_EE_minus_PC_dB_17jul_raw": round(raw_diff, 3),
        "29jul_median_abs_diff_raw_dB": round(float(np.median(np.abs(e - pc_post[b][ok2]))), 3),
        "29jul_median_abs_diff_mapped_dB": round(float(np.median(np.abs(e - mapped))), 3),
        "29jul_corr_mapped": round(float(np.corrcoef(e, mapped)[0, 1]), 3),
        "29jul_quantiles_EE_p5_p50_p95": np.quantile(e, [.05, .5, .95]).round(2).tolist(),
        "29jul_quantiles_mapped_p5_p50_p95": np.quantile(mapped, [.05, .5, .95]).round(2).tolist(),
    }
json.dump({"method": "per-band quantile mapping, PC RTC dB -> EE sigma0 dB, fitted on 2026-07-17",
           "mapping": mapping, "check": report}, open(OUT / "outputs/calibration.json", "w"), indent=1)
print(json.dumps(report, indent=1))
