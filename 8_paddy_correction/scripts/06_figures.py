"""Step 6: figures comparing the flood map and the cut-off result before and after the paddy fix."""
import os, sys, json
import numpy as np, pandas as pd, rasterio, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, OUT, FLOOD_COUNT, DISTRICTS

P, F = OUT / "outputs", OUT / "figures"
rd = lambda p: rasterio.open(p).read(1)
with rasterio.open(FLOOD_COUNT) as d:
    T = d.transform; fc0 = d.read(1)
fc1 = rd(P / "flood_count_paddyfix.tif")
py = rd(P / "paddy_years.tif")
dist = gpd.read_file(DISTRICTS)
S = 8   # show every 8th pixel (80 m)
ext = [T.c, T.c + T.a * fc0.shape[1], T.f + T.e * fc0.shape[0], T.f]

def panel(ax, img, cmap, title, vmax):
    ax.imshow(img[::S, ::S], cmap=cmap, extent=ext, vmin=0, vmax=vmax, interpolation="nearest")
    dist.boundary.plot(ax=ax, color="#333333", lw=0.8)
    ax.set_title(title, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
    xmin, ymin, xmax, ymax = dist.total_bounds
    ax.set_xlim(xmin - 3000, xmax + 3000); ax.set_ylim(ymin - 3000, ymax + 3000)

flood_cmap = ListedColormap(["#F4F4F2", "#F4F4F2", "#F4F4F2", "#E8A33D", "#D9573B", "#8C1C13"])
paddy_cmap = ListedColormap(["#F4F4F2", "#C9E3A5", "#5FA84B", "#1E6B30"])
fig, axs = plt.subplots(1, 3, figsize=(21, 8))
panel(axs[0], fc0, flood_cmap, "BEFORE fix: new flood (3-5 of 5 models agree)", 5)
panel(axs[1], py, paddy_cmap, "Normally water in late July (past years)\nlight 1, mid 2, dark 3 of 2022/2023/2025", 3)
panel(axs[2], fc1, flood_cmap, "AFTER fix: removed where water in late July in >=2 of 3 past years", 5)
for n, r in dist.iterrows():
    c = r.geometry.representative_point(); axs[0].annotate(r.district, (c.x, c.y), fontsize=11, ha="center")
plt.tight_layout(); plt.savefig(F / "1_flood_before_vs_after_paddy_fix.png", dpi=110); plt.close()

# Close-up: Titabor (south-west Jorhat), the main rice area the team suspected
x0, y0 = Transformer.from_crs(4326, 32646, always_xy=True).transform(94.20, 26.60)
c0, r0 = int((x0 - T.c) / T.a), int((y0 - T.f) / T.e)
half = 1000   # 20 x 20 km
win = (slice(max(r0 - half, 0), r0 + half), slice(max(c0 - half, 0), c0 + half))
with rasterio.open(ROOT / "4_input_data/s1_post_20260729.tif") as d:
    vv = d.read(1, window=((win[0].start, win[0].stop), (win[1].start, win[1].stop))).astype(np.float32) / 100
vv[vv < -40] = np.nan
fig, axs = plt.subplots(1, 4, figsize=(24, 6.4))
axs[0].imshow(vv, cmap="gray", vmin=-25, vmax=0); axs[0].set_title("29 July 2026 radar (VV): water is dark")
axs[1].imshow(fc0[win], cmap=flood_cmap, vmin=0, vmax=5, interpolation="nearest"); axs[1].set_title("BEFORE: new flood (>=3 of 5 models)")
axs[2].imshow(py[win], cmap=paddy_cmap, vmin=0, vmax=3, interpolation="nearest"); axs[2].set_title("Years (of 3) that were water in late July")
axs[3].imshow(fc1[win], cmap=flood_cmap, vmin=0, vmax=5, interpolation="nearest"); axs[3].set_title("AFTER paddy fix")
for a in axs: a.set_xticks([]); a.set_yticks([])
plt.suptitle("Close-up 20 x 20 km around Titabor (south-west Jorhat)", fontsize=14)
plt.tight_layout(); plt.savefig(F / "2_closeup_titabor_jorhat.png", dpi=100); plt.close()

# Bar charts: area by district vs ASDMA crop area, and people cut off
tab = pd.read_csv(P / "compare_flood_area_by_district.csv")
asd = pd.read_csv(ROOT / "2_code_github_repo/cutoff-flood/data/asdma/asdma_district_table.csv")
asd = asd[asd.report_date == "2026-07-29"].set_index("district")
names = ["Jorhat", "Sivasagar", "Charaideo"]
o = tab[tab.version == "original (no paddy fix)"].set_index("area")["km2 >=3 models"]
f = tab[tab.version == "paddy fix MAIN_late_july_water_2of3"].set_index("area")["km2 >=3 models"]
fig, axs = plt.subplots(1, 2, figsize=(16, 6))
x = np.arange(3); w = 0.27
axs[0].bar(x - w, [o[n] for n in names], w, label="Our flood, before fix", color="#D9573B")
axs[0].bar(x, [f[n] for n in names], w, label="Our flood, after paddy fix", color="#2F6EA6")
axs[0].bar(x + w, [asd.loc[n, "crop_area_ha"] / 100 for n in names], w, label="ASDMA crop area submerged (29 Jul)", color="#888888")
axs[0].set_xticks(x, names); axs[0].set_ylabel("km²"); axs[0].legend(); axs[0].set_title("Flood area by district (>=3 of 5 models)")
pc = pd.read_csv(P / "compare_people_cutoff.csv")
pc = pc[(pc.road_blockage_threshold_pct == 20) & (pc.measure == "Majority road flags")].set_index("district")
axs[1].bar(x - w / 2, [pc.loc[n, "cut_off_original"] for n in names], w, label="Before fix", color="#D9573B")
axs[1].bar(x + w / 2, [pc.loc[n, "cut_off_paddyfix_updated_dry_squares"] for n in names], w, label="After paddy fix", color="#2F6EA6")
axs[1].set_xticks(x, names); axs[1].set_ylabel("people"); axs[1].legend(); axs[1].set_title("People cut off (main rule: majority roads, >20%)")
plt.tight_layout(); plt.savefig(F / "3_district_comparison.png", dpi=110); plt.close()
print("figures saved")
