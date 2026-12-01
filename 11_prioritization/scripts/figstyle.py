"""Shared look for all prioritization figures: colours, background map (flood, roads, districts, facilities)."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from common import *

TIER_COL = {"1 ACT NOW": "#C62828", "2 VERIFY FIRST": "#F09000", "3 MONITOR": "#9AA89A"}
TIER_TXT = {"1 ACT NOW": "Act now (≥ 4.5 of 5 models agree)", "2 VERIFY FIRST": "Verify first (2.5–4.5 of 5)",
            "3 MONITOR": "Monitor (< 2.5 of 5)"}
FLOOD_COL, ROAD_COL, FAC_COL, OPEN_COL = "#8EC3EE", "#B9B9B9", "#1B7F3A", "#00A86B"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False})

_cache = {}
def districts():
    if "d" not in _cache: _cache["d"] = gpd.read_file(NET / "districts.gpkg")
    return _cache["d"]

def flood(step=8):
    """Majority flood (>=3 of 5 models) as a light-blue overlay, downsampled for plotting."""
    key = ("f", step)
    if key not in _cache:
        with rasterio.open(ROOT / "5_outputs/step6_flood_maps/flood_count.tif") as d:
            full = d.read(1)
            h, w = full.shape[0] // step * step, full.shape[1] // step * step
            wet = ((full >= 3) & (full <= 5))[:h, :w].reshape(h // step, step, w // step, step).mean((1, 3))
            a = np.where(wet >= 0.25, 3, 0)
            t = d.transform
        _cache[key] = (np.ma.masked_where(a < 3, a), (t.c, t.c + w * t.a, t.f + h * t.e, t.f))
    return _cache[key]

def roads(nodes, edges, classes=("trunk", "primary", "secondary", "tertiary"), blocked=None):
    e = edges[edges.cls.isin(classes)] if classes else edges
    if blocked is not None: e = e[blocked[e.index]]
    seg = np.stack([np.c_[nodes.x.values[e.iu], nodes.y.values[e.iu]], np.c_[nodes.x.values[e.iv], nodes.y.values[e.iv]]], 1)
    return seg

def basemap(ax, nodes=None, edges=None, extent=None, facilities=None, road_classes=("trunk", "primary", "secondary"), lw=0.4):
    f, ext = flood()
    ax.imshow(f, extent=ext, cmap=matplotlib.colors.ListedColormap([FLOOD_COL]), interpolation="nearest", zorder=1)
    if edges is not None:
        ax.add_collection(LineCollection(roads(nodes, edges, road_classes), colors=ROAD_COL, linewidths=lw, zorder=2))
    districts().boundary.plot(ax=ax, color="#555", lw=1.0, ls="--", zorder=3)
    if facilities is not None:
        ax.scatter(nodes.x.values[facilities], nodes.y.values[facilities], marker="+", s=40, c=FAC_COL, lw=1.4, zorder=6)
    if extent is None:
        b = districts().total_bounds; extent = (b[0] - 2000, b[2] + 2000, b[1] - 2000, b[3] + 2000)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); ax.set_xlabel(""); ax.set_ylabel("")
    for s in ax.spines.values(): s.set_visible(True); s.set_color("#999")
    return extent

def scalebar(ax, km=10, loc=(0.04, 0.04)):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    x = x0 + loc[0] * (x1 - x0); y = y0 + loc[1] * (y1 - y0)
    ax.plot([x, x + km * 1000], [y, y], color="k", lw=3, zorder=9)
    ax.text(x + km * 500, y + 0.012 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=9, zorder=9)

def legend_handles(extra=()):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(color=FLOOD_COL, label="Flood water (≥3 of 5 models)"),
         Line2D([], [], color=FAC_COL, marker="+", ls="", ms=9, mew=1.6, label="Health facility"),
         Line2D([], [], color="#555", ls="--", label="District boundary")]
    return h + list(extra)
