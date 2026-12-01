"""Step 4: build the paddy / seasonal-water mask from past years and apply it to the 2026 flood map.

Rule:
  normal_late_july_water(year) = at least 3 of 5 models say water on the late-July date of that year
  paddy_years = in how many of the 3 past years (2022, 2023, 2025) that place was water in late July
  MAIN mask   = paddy_years >= 2   (normally water at this time of year -> paddy / seasonal water, not this flood)
Corrected flood (per model k) = original 2026 flood(k) AND NOT mask.
Sensitivity masks: all 3 years, any 1 year, and the stricter "became water mid->late July" (same 12-day
window) in >= 2 of 3 years, which turned out too strict because fields are flooded on different dates each year.

Also checks the data source: the same models on the Planetary-Computer copy of the 2026 pair should give
almost the same flood map as the original Earth Engine run.
"""
import json, os, sys
import numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.features import rasterize
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, OUT, AUX, FLOOD_BITS, FLOOD_COUNT, DISTRICTS, PAIRS, JRC_PERMANENT_PCT, HAND_MAX_M

P = OUT / "outputs"
def popcount(b):
    return sum(((b >> k) & 1) for k in range(5)).astype(np.uint8)
def rd(path):
    with rasterio.open(path) as d:
        return d.read(1)

with rasterio.open(FLOOD_BITS) as d:
    prof, H, W, T = d.profile, d.height, d.width, d.transform
    flood_bits = d.read(1)
flood_count = rd(FLOOD_COUNT)
with rasterio.open(AUX) as d:                       # aux grid is 1 px smaller; same origin
    aux = d.read()
jrc = np.full((H, W), 0, np.int16); hand = np.full((H, W), np.nan, np.float32)
jrc[:aux.shape[1], :aux.shape[2]] = aux[0]
h = aux[1].astype(np.float32); h[aux[1] == -32768] = np.nan
hand[:aux.shape[1], :aux.shape[2]] = h / 10.0
keep_aux = (jrc <= JRC_PERMANENT_PCT) & (np.nan_to_num(hand, nan=0.0) <= HAND_MAX_M)

def new_water_count(year):
    pre, post = (f"s1rtc_{d.replace('-', '')}" for d in PAIRS[year])
    bp, ba = rd(P / f"pred/water_bits_{pre}.tif"), rd(P / f"pred/water_bits_{post}.tif")
    valid = (rd(P / f"pred/nodata_{pre}.tif") == 0) & (rd(P / f"pred/nodata_{post}.tif") == 0)
    nb = (ba & ~bp) * (valid & keep_aux)
    return popcount(nb.astype(np.uint8)), valid

# --- district raster (pixel centres) ---
dist = gpd.read_file(DISTRICTS)
dcode = rasterize([(g, i + 1) for i, g in enumerate(dist.geometry)], out_shape=(H, W), transform=T, dtype="uint8")
names = dist.district.tolist()
PX = 100 / 1e6   # km2 per 10 m pixel
def areas(count):
    r = {}
    for i, n in enumerate(names, 1):
        m = dcode == i
        r[n] = {f">={v}": round(float(((count >= v) & m).sum() * PX), 1) for v in (5, 3, 1)}
    r["3 districts"] = {k: round(sum(r[n][k] for n in names), 1) for k in (">=5", ">=3", ">=1")}
    return r

# --- 1. data-source check on 2026 ---
c26, valid26 = new_water_count(2026)
a, b = flood_count >= 3, c26 >= 3
in_d = dcode > 0
check = {"IoU_majority_flood_EE_vs_PC_in_3_districts": round(float((a & b & in_d).sum() / max(((a | b) & in_d).sum(), 1)), 3),
         "area_EE_original": areas(flood_count)["3 districts"], "area_PC_copy": areas(c26)["3 districts"]}
print("2026 source check:", check, flush=True)

# --- 2. past years ---
seasonal, late, cover = {}, {}, {}
for yr in (2022, 2023, 2025):
    c, v = new_water_count(yr)
    seasonal[yr] = c >= 3
    post = f"s1rtc_{PAIRS[yr][1].replace('-', '')}"
    late[yr] = (popcount(rd(P / f"pred/water_bits_{post}.tif")) >= 3) & keep_aux & (rd(P / f"pred/nodata_{post}.tif") == 0)
    cover[yr] = round(float((v & in_d).sum() / in_d.sum()), 3)
    print(yr, "late-July water km2:", round(float((late[yr] & in_d).sum() * PX), 1),
          "| new water mid->late km2:", round(float((seasonal[yr] & in_d).sum() * PX), 1), "| coverage", cover[yr], flush=True)
paddy_years = sum(s.astype(np.uint8) for s in late.values())
new_years = sum(s.astype(np.uint8) for s in seasonal.values())
masks = {"MAIN_late_july_water_2of3": paddy_years >= 2, "late_july_water_all_3": paddy_years >= 3,
         "late_july_water_any_1": paddy_years >= 1, "strict_new_water_same_window_2of3": new_years >= 2}

p8 = dict(prof, count=1, dtype="uint8", compress="DEFLATE", predictor=2, nodata=None)
with rasterio.open(P / "paddy_years.tif", "w", **dict(p8, count=2)) as o:
    o.write(paddy_years, 1); o.write(new_years, 2)
    o.update_tags(1, meaning="band 1: number of past years (2022, 2023, 2025) with water on the late-July date (>=3 of 5 models)")
    o.update_tags(2, meaning="band 2: number of past years with NEW water between mid and late July (>=3 of 5 models)")

rows, fixed_main = [], None
base = areas(flood_count)
for n in names + ["3 districts"]:
    rows.append({"version": "original (no paddy fix)", "area": n, **{f"km2 {k} models": v for k, v in base[n].items()}})
for mname, mk in masks.items():
    fb = np.where(mk, 0, flood_bits).astype(np.uint8)
    fc = popcount(fb)
    ar = areas(fc)
    for n in names + ["3 districts"]:
        rows.append({"version": f"paddy fix {mname}", "area": n, **{f"km2 {k} models": v for k, v in ar[n].items()}})
    if mname.startswith("MAIN"):
        with rasterio.open(P / "flood_bits_paddyfix.tif", "w", **p8) as o:
            o.write(fb, 1)
        with rasterio.open(P / "flood_count_paddyfix.tif", "w", **p8) as o:
            o.write(fc, 1)
        fixed_main = fc
tab = pd.DataFrame(rows)
tab.to_csv(P / "compare_flood_area_by_district.csv", index=False)
print(tab.to_string(index=False), flush=True)

# --- 3. how much of the removed area is near the river vs inland, and paddy-like shape stats ---
removed = (flood_count >= 3) & masks["MAIN_late_july_water_2of3"]
json.dump({"source_check_2026": check, "past_year_coverage_of_3_districts": cover,
           "removed_majority_flood_km2_3_districts": round(float((removed & in_d).sum() * PX), 1),
           "removed_by_district_km2": {n: round(float((removed & (dcode == i)).sum() * PX), 1) for i, n in enumerate(names, 1)}},
          open(P / "paddy_summary.json", "w"), indent=1)
print("saved")
