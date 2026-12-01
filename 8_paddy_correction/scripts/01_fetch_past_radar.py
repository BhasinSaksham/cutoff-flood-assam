"""Step 1: download Sentinel-1 radar (Planetary Computer 'sentinel-1-rtc', orbit 4 descending) for the
mid-July and late-July dates of past years, cut to the project's 10 m grid.

Output: inputs_past_radar/s1rtc_YYYYMMDD.tif, band 1 = VV, band 2 = VH, dB x 100 (int16), nodata -32768,
exactly the same grid as 4_input_data/s1_pre_20260717.tif (the source grid is the same UTM 46N 10 m grid,
so pixels are copied without resampling).
Note: these values are RTC gamma0 (terrain-flattened), not the Earth Engine sigma0 the model was trained on.
Step 2 converts them using the 2026 dates that exist in both sources.
"""
import os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio, pystac_client, planetary_computer as pc
from rasterio.windows import Window
sys.path.insert(0, os.path.dirname(__file__))
from common import REF, OUT, BBOX, PAIRS

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="8", GDAL_HTTP_RETRY_DELAY="3",
                  GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES")
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
ref = rasterio.open(REF)
H, W, T = ref.height, ref.width, ref.transform
BLK = 1024
local = threading.local()

def ds(href):
    cache = getattr(local, "cache", None)
    if cache is None:
        cache = local.cache = {}
    if href not in cache:
        cache[href] = rasterio.open(href)
    return cache[href]

def read_block(args):
    hrefs, r0, c0 = args
    h, w = min(BLK, H - r0), min(BLK, W - c0)
    out = np.full((2, h, w), -32768, np.int16)
    for bi in range(2):
        acc = np.full((h, w), np.nan, np.float32)
        for href in hrefs[bi]:
            d = ds(href)
            col = int(round((T.c - d.transform.c) / 10)) + c0
            row = int(round((d.transform.f - T.f) / 10)) + r0
            for attempt in range(5):
                try:
                    a = d.read(1, window=Window(col, row, w, h), boundless=True, fill_value=-32768).astype(np.float32)
                    break
                except Exception as e:
                    time.sleep(5); local.cache.pop(href, None); d = ds(href)
            else:
                raise RuntimeError(f"failed block {r0},{c0}")
            ok = (a > 0) & np.isnan(acc)
            acc[ok] = a[ok]
        good = ~np.isnan(acc)
        out[bi][good] = np.clip(np.round(1000 * np.log10(np.maximum(acc[good], 1e-6))), -32000, 32000).astype(np.int16)
    return r0, c0, out

def fetch(date):
    dst_path = OUT / "inputs_past_radar" / f"s1rtc_{date.replace('-', '')}.tif"
    if dst_path.exists():
        print("exists", dst_path.name); return
    items = list(cat.search(collections=["sentinel-1-rtc"], bbox=BBOX, datetime=date,
                            query={"sat:relative_orbit": {"eq": 4}, "sat:orbit_state": {"eq": "descending"}}).items())
    print(date, [i.id for i in items], flush=True)
    assert items, date
    for it in items:
        assert rasterio.open(it.assets["vv"].href).crs == ref.crs
    hrefs = ([i.assets["vv"].href for i in items], [i.assets["vh"].href for i in items])
    prof = dict(driver="GTiff", width=W, height=H, count=2, dtype="int16", crs=ref.crs, transform=T,
                nodata=-32768, compress="DEFLATE", predictor=2, tiled=True, blockxsize=512, blockysize=512)
    tmp = dst_path.with_suffix(".part.tif")
    tasks = [(hrefs, r, c) for r in range(0, H, BLK) for c in range(0, W, BLK)]
    t0 = time.time()
    with rasterio.open(tmp, "w", **prof) as dst, ThreadPoolExecutor(16) as ex:
        for n, (r0, c0, out) in enumerate(ex.map(read_block, tasks), 1):
            dst.write(out, window=Window(c0, r0, out.shape[2], out.shape[1]))
            if n % 20 == 0:
                print(f"  {date} {n}/{len(tasks)} blocks {time.time() - t0:.0f}s", flush=True)
    local.__dict__.clear()
    os.replace(tmp, dst_path)
    print("done", date, f"{time.time() - t0:.0f}s", flush=True)

for yr, (pre, post) in PAIRS.items():
    for d in (pre, post):
        fetch(d)
print("ALL DONE")
