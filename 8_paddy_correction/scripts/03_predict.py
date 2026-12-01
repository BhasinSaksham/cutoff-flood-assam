"""Step 3: run the team's 5 trained U-Nets on each radar date, exactly as in step 6
(512 tiles, stride 448, centre-weighted blending, preprocess_sar, threshold 0.35).

Usage: python 03_predict.py s1rtc_20230714 s1rtc_20230726 ...   (files in inputs_past_radar/, converted with
calibration.json first). Output per date: outputs/pred/water_bits_<name>.tif (bit k = model k says water)
and outputs/pred/prob_mean_<name>.tif (mean probability x 250, 255 = no data).
"""
import json, os, sys, time
import numpy as np, rasterio, torch
import segmentation_models_pytorch as smp
sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, MODELS, THRESHOLD, VV_RANGE, VH_RANGE, load_aligned

TILE, STRIDE, BATCH = 512, 448, 8
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device", device, flush=True)
cal = json.load(open(OUT / "outputs/calibration.json"))["mapping"]

def preprocess_sar(img):          # identical to src/preprocess.py
    out = np.empty_like(img)
    for i, (lo, hi) in enumerate((VV_RANGE, VH_RANGE)):
        band = np.nan_to_num(img[i], nan=lo, posinf=hi, neginf=lo)
        out[i] = (np.clip(band, lo, hi) - lo) / (hi - lo)
    return out

models = []
for p in MODELS:
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=2, classes=1)
    m.load_state_dict(torch.load(p, map_location="cpu"))
    models.append(m.to(device).eval())

ramp = np.minimum(np.arange(TILE) + 1, np.arange(TILE)[::-1] + 1).astype(np.float32)
ramp = np.minimum(ramp / 64.0, 1.0) * 0.99 + 0.01
WEIGHT = np.outer(ramp, ramp)

def starts(n):
    s = list(range(0, max(n - TILE, 0) + 1, STRIDE))
    if s[-1] + TILE < n:
        s.append(n - TILE)
    return s

@torch.no_grad()
def predict_all(db, H, W):
    acc = np.zeros((len(models), H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    boxes = [(r, c) for r in starts(H) for c in starts(W)]
    t0 = time.time()
    for i in range(0, len(boxes), BATCH):
        chunk = boxes[i:i + BATCH]
        x = np.stack([preprocess_sar(db[:, r:r + TILE, c:c + TILE]) for r, c in chunk])
        xb = torch.from_numpy(x).to(device)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            probs = [torch.sigmoid(m(xb)[:, 0].float()).cpu().numpy() for m in models]
        for j, (r, c) in enumerate(chunk):
            for k in range(len(models)):
                acc[k, r:r + TILE, c:c + TILE] += probs[k][j] * WEIGHT
            wsum[r:r + TILE, c:c + TILE] += WEIGHT
        if (i // BATCH) % 25 == 0:
            print(f"  {i + len(chunk)}/{len(boxes)} tiles, {time.time() - t0:.0f} s", flush=True)
    acc /= wsum
    return acc

os.makedirs(OUT / "outputs/pred", exist_ok=True)
for name in sys.argv[1:]:
    with rasterio.open(OUT / "inputs_past_radar" / f"{name}.tif") as d:
        prof = d.profile
    db = load_aligned(name)                     # offset-corrected onto the project grid (shiftmap.py)
    nod = np.isnan(db).any(axis=0)
    for b, band in enumerate(("VV", "VH")):     # convert PC gamma0 -> EE-like sigma0 (step 2)
        db[b] = np.interp(db[b], cal[band]["pc_quantiles"], cal[band]["ee_quantiles"])
    db[:, nod] = np.nan
    H, W = nod.shape
    print(name, H, W, flush=True)
    P = predict_all(db, H, W)
    del db
    bits = np.zeros((H, W), np.uint8)
    for k in range(len(models)):
        bits |= ((P[k] > THRESHOLD).astype(np.uint8) << k)
    pm = np.round(P.mean(axis=0) * 250).astype(np.uint8)
    pm[nod] = 255
    bits[nod] = 0
    p1 = dict(prof, count=1, dtype="uint8", nodata=None, compress="DEFLATE", predictor=2)
    with rasterio.open(OUT / f"outputs/pred/water_bits_{name}.tif", "w", **p1) as o:
        o.write(bits, 1)
    with rasterio.open(OUT / f"outputs/pred/prob_mean_{name}.tif", "w", **dict(p1, nodata=255)) as o:
        o.write(pm, 1)
    with rasterio.open(OUT / f"outputs/pred/nodata_{name}.tif", "w", **dict(p1, predictor=1)) as o:
        o.write(nod.astype(np.uint8), 1)
    del P
    print("saved", name, flush=True)
print("PREDICT DONE")
