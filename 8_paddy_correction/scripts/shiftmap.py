"""Measure how far each downloaded radar image is offset from the project grid, across the whole scene.

Method: phase correlation (FFT) of VV in 1024 x 1024 px windows on a 900 px grid, against the Earth Engine
17 July 2026 image. Unreliable windows (weak peak, hills, missing data) are dropped, the rest are median-
smoothed and interpolated to every pixel. Output: outputs/shift_fields/<name>.npz with dy, dx fields on a
coarse grid (used by 03_predict.py to resample the image onto the project grid).
A pixel at project (row, col) is read from the downloaded image at (row + dy, col + dx).
"""
import os, sys, json, glob
import numpy as np, rasterio
from rasterio.windows import Window
from scipy.ndimage import median_filter
from scipy.interpolate import griddata
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, OUT

N, STEP = 1024, 900
ref = rasterio.open(ROOT / "4_input_data/s1_pre_20260717.tif")
H, W = ref.height, ref.width

def phase_corr(a, b):
    """shift (dy, dx) such that b[y+dy, x+dx] ~ a[y, x]; returns shift and peak strength"""
    win = np.outer(np.hanning(N), np.hanning(N))
    A = np.fft.fft2((a - a.mean()) * win); B = np.fft.fft2((b - b.mean()) * win)
    R = A.conj() * B; R /= np.abs(R) + 1e-9
    c = np.fft.ifft2(R).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    peak = c[iy, ix]
    def sub(cm, cp, c0):
        den = cm - 2 * c0 + cp
        return 0.0 if den == 0 else 0.5 * (cm - cp) / den
    dy = iy + sub(c[iy - 1, ix], c[(iy + 1) % N, ix], peak)
    dx = ix + sub(c[iy, ix - 1], c[iy, (ix + 1) % N], peak)
    dy = dy - N if dy > N / 2 else dy; dx = dx - N if dx > N / 2 else dx
    return dy, dx, peak

def measure(path):
    d = rasterio.open(path)
    pts, vals = [], []
    for r0 in range(0, H - N, STEP):
        for c0 in range(0, W - N, STEP):
            a = ref.read(1, window=Window(c0, r0, N, N)).astype(np.float32) / 100
            b = d.read(1, window=Window(c0, r0, N, N)).astype(np.float32) / 100
            if (a < -300).mean() > 0.05 or (b < -300).mean() > 0.05:
                continue
            dy, dx, peak = phase_corr(np.clip(a, -30, 0), np.clip(b, -30, 0))
            pts.append((r0 + N / 2, c0 + N / 2)); vals.append((dy, dx, peak))
    return np.array(pts), np.array(vals)

if __name__ == "__main__":
    os.makedirs(OUT / "outputs/shift_fields", exist_ok=True)
    summary = {}
    for f in sorted(glob.glob(str(OUT / "inputs_past_radar/s1rtc_*.tif"))):
        name = os.path.basename(f)[:-4]
        if "part" in name or os.path.exists(OUT / f"outputs/shift_fields/{name}.npz"):
            continue
        pts, v = measure(f)
        good = (v[:, 2] > 0.03) & (np.abs(v[:, 0]) < 15) & (np.abs(v[:, 1]) < 15)
        gy = np.arange(0, H + STEP, STEP); gx = np.arange(0, W + STEP, STEP)
        GY, GX = np.meshgrid(gy, gx, indexing="ij")
        fields = []
        for j in (0, 1):
            lin = griddata(pts[good], v[good, j], (GY, GX), method="linear")
            near = griddata(pts[good], v[good, j], (GY, GX), method="nearest")
            fields.append(median_filter(np.where(np.isnan(lin), near, lin), size=3))
        np.savez(OUT / f"outputs/shift_fields/{name}.npz", gy=gy, gx=gx, dy=fields[0], dx=fields[1],
                 pts=pts, vals=v, good=good)
        summary[name] = {"windows": int(len(v)), "reliable": int(good.sum()),
                         "dy_median": round(float(np.median(v[good, 0])), 2), "dx_median": round(float(np.median(v[good, 1])), 2),
                         "dx_range_p5_p95": np.percentile(v[good, 1], [5, 95]).round(1).tolist(),
                         "dy_range_p5_p95": np.percentile(v[good, 0], [5, 95]).round(1).tolist()}
        print(name, summary[name], flush=True)
    p = OUT / "outputs/shift_summary.json"
    old = json.load(open(p)) if p.exists() else {}
    old.update(summary); json.dump(old, open(p, "w"), indent=1)
