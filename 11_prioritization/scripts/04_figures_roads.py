"""Figures for the road-reopening plan (step B) and close-ups. All saved to figures/."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from scipy.sparse.csgraph import dijkstra
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from figstyle import *

nodes, edges, fac = load_network()
F = counted_facilities(fac); fn = np.unique(F.inode)
sq = gpd.read_file(OUT / "squares_priority.gpkg")
isl = gpd.read_file(OUT / "islands_priority.gpkg")
plan = pd.read_csv(OUT / "road_reopening_plan.csv")
curve = pd.read_csv(OUT / "road_reopening_curve.csv")
stretch = gpd.read_file(OUT / "road_reopening_stretches.gpkg")
blocked = edges.models_blocked_20pct.to_numpy() >= 3
L = np.maximum(edges.length.to_numpy(), 0.01)
total = int(sq.people[sq.group == "majority cut off"].sum())

# ---------- 8. Curve: people reconnected vs flooded road cleared ----------
fig, ax = plt.subplots(figsize=(11, 5.8))
for s, c, ls in [("people per metre (ours)", "#00A86B", "-"), ("biggest island first", "#777", "--")]:
    d = curve[curve.strategy == s]
    ax.plot(np.r_[0, d.cum_km_cleared], np.r_[0, d.cum_people_reconnected] / 1000, ls, color=c, lw=2.4, marker="o", ms=3.5,
            label=("Our plan: most people reconnected per metre of flooded road" if "ours" in s else "Naive: help the biggest island first"))
d = curve[curve.strategy == "people per metre (ours)"]
cm = d.flooded_metres_to_clear.cumsum().to_numpy()
lines = []
for n in (1, 5, 10, 20):
    r = d.iloc[n - 1]
    ax.scatter(r.cum_km_cleared, r.cum_people_reconnected / 1000, s=140, facecolor="none", edgecolor="k", lw=1.5, zorder=5)
    ax.annotate(str(n), (r.cum_km_cleared, r.cum_people_reconnected / 1000), xytext=(-14, 6), textcoords="offset points", fontsize=9, weight="bold")
    lines.append(f"after {n:>2} stretch{'es' if n > 1 else '  '}: {cm[n - 1]:>4,.0f} m cleared → {r.cum_people_reconnected:>6,} people")
ax.text(0.02, 0.97, chr(10).join(lines), transform=ax.transAxes, va="top", family="monospace", fontsize=9.5,
        bbox=dict(fc="white", ec="#00A86B"))
xmax = min(curve.cum_km_cleared.max(), d.cum_km_cleared.max() * 1.6)
ax.set_xlim(0, xmax)
ax.set_xlabel("total length of flooded road cleared / bridged (km)")
ax.set_ylabel("people reconnected to a health facility (thousands)")
ax.set_title(f"Which roads to reopen first: a few hundred metres reconnect tens of thousands  (cut off: {total:,})", loc="left")
ax.legend(loc="lower right"); ax.grid(alpha=0.3)
plt.savefig(FIG / "08_road_reopening_curve.png", bbox_inches="tight"); plt.close()

# ---------- 9. Map: the first 10 stretches to reopen ----------
fig, ax = plt.subplots(figsize=(13, 10))
basemap(ax, nodes, edges, facilities=fn)
cut = sq[sq.group == "majority cut off"]
ax.scatter(cut.geometry.x, cut.geometry.y, s=2, c="#C62828", alpha=0.35, lw=0, zorder=4)
for r in plan.head(10).itertuples():
    g = stretch[stretch.step == r.step]
    c = g.geometry.union_all().centroid
    ax.scatter(c.x, c.y, s=380, facecolor="white", edgecolor=OPEN_COL, lw=2.2, zorder=8)
    ax.text(c.x, c.y, str(r.step), ha="center", va="center", fontsize=10, weight="bold", zorder=9)
txt = "\n".join(f"{r.step:>2}. {r.flooded_metres_to_clear:>4} m  near {r.near:<16.16} → {r.people_reconnected:>6,} people" for r in plan.head(10).itertuples())
ax.text(0.985, 0.015, "Reopen first (flooded metres → people reconnected)\n" + txt, transform=ax.transAxes, ha="right", va="bottom",
        family="monospace", fontsize=8.6, bbox=dict(fc="white", ec="#999", alpha=0.95), zorder=10)
scalebar(ax)
ax.legend(handles=legend_handles([Line2D([], [], color="#C62828", marker="o", ls="", ms=5, alpha=0.6, label="Cut-off square (majority)"),
                                  Line2D([], [], color=OPEN_COL, marker="o", mfc="white", ls="", ms=11, mew=2, label="Flooded stretch to reopen (order)")]),
          loc="upper left", fontsize=9.5)
ax.set_title("The 10 flooded road stretches to reopen first", loc="left")
plt.savefig(FIG / "09_map_roads_to_reopen_first.png", bbox_inches="tight"); plt.close()

# ---------- 10. Fragility: how much flooded road separates each island from care? ----------
dist = dijkstra(graph(nodes, edges, np.where(blocked, L, L * 1e-4)), directed=False, indices=fn, min_only=True)
cs = cut.assign(cost=dist[cut.inode.to_numpy(int)]).groupby("island").agg(cost=("cost", "min"), people=("people", "sum"))
bins = [0, 10, 25, 50, 100, 250, 500, 1000, 1e9]
labels = ["<10 m", "10–25", "25–50", "50–100", "100–250", "250–500", "0.5–1 km", "> 1 km"]
cs["bin"] = pd.cut(cs.cost, bins, labels=labels, right=False)
h = cs.groupby("bin", observed=False).agg(islands=("people", "size"), people=("people", "sum"))
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(h.index.astype(str), h.people / 1000, color=["#00A86B"] * 3 + ["#8FD3B5"] * 2 + ["#ccc"] * 3)
for i, r in enumerate(h.itertuples()):
    ax.text(i, r.people / 1000 + 1, f"{r.people / 1000:.0f}k people\n{r.islands} islands", ha="center", fontsize=9)
ax.set_ylabel("people cut off (thousands)"); ax.set_xlabel("shortest length of flooded road between the island and any health facility")
share = cs.people[cs.cost < 50].sum() / cs.people.sum()
ax.set_title(f"{share:.0%} of cut-off people are separated from care by less than 50 m of flooded road", loc="left")
ax.set_ylim(0, h.people.max() / 1000 * 1.25)
plt.savefig(FIG / "10_how_much_flooded_road_separates_islands.png", bbox_inches="tight"); plt.close()
cs.to_csv(OUT / "island_flooded_metres_to_care.csv")

# ---------- 11/12. Close-ups ----------
def closeup(cx, cy, half, title, fname, steps=(), outline=None):
    ext = (cx - half, cx + half, cy - half, cy + half)
    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    with rasterio.open(ROOT / "5_outputs/step6_flood_maps/flood_count.tif") as d:
        w = from_bounds(ext[0], ext[2], ext[1], ext[3], d.transform)
        a = d.read(1, window=w, boundless=True, fill_value=0)
    ax.imshow(np.ma.masked_where(~((a >= 3) & (a <= 5)), a), extent=ext, cmap=matplotlib.colors.ListedColormap([FLOOD_COL]), zorder=1)
    x, y = nodes.x.values, nodes.y.values
    inside = ((x[edges.iu] > ext[0]) & (x[edges.iu] < ext[1]) & (y[edges.iu] > ext[2]) & (y[edges.iu] < ext[3]))
    for m, col, lw, z in [(inside & ~blocked, "#8C8C8C", 0.8, 2), (inside & blocked, "#D7191C", 1.8, 3)]:
        e = edges[m]
        ax.add_collection(LineCollection(np.stack([np.c_[x[e.iu], y[e.iu]], np.c_[x[e.iv], y[e.iv]]], 1), colors=col, linewidths=lw, zorder=z))
    s = sq[(sq.geometry.x > ext[0]) & (sq.geometry.x < ext[1]) & (sq.geometry.y > ext[2]) & (sq.geometry.y < ext[3])]
    col = s.group.map({"majority cut off": "#C62828", "cut off in 1-2 maps only": "#F09000", "not cut off": "#4C9BE8"})
    ax.scatter(s.geometry.x, s.geometry.y, s=np.clip(s.people / 3, 10, 600), c=col, alpha=0.75, edgecolor="k", lw=0.4, zorder=5)
    fi = fn[(x[fn] > ext[0]) & (x[fn] < ext[1]) & (y[fn] > ext[2]) & (y[fn] < ext[3])]
    ax.scatter(x[fi], y[fi], marker="P", s=160, c=FAC_COL, edgecolor="white", zorder=7)
    if outline is not None:
        gpd.GeoSeries([outline]).boundary.plot(ax=ax, color="#7A0000", lw=2.2, zorder=4)
    for st in steps:
        g = stretch[stretch.step == st]
        for geom in g.geometry: ax.plot(*geom.xy, color=OPEN_COL, lw=7, solid_capstyle="round", zorder=6, alpha=0.9)
        c = g.geometry.union_all().centroid
        ax.scatter(c.x, c.y, s=900, facecolor="none", edgecolor=OPEN_COL, lw=3, zorder=6)
        r = plan[plan.step == st].iloc[0]
        ax.annotate(f"Reopen {r.flooded_metres_to_clear} m here\n→ {r.people_reconnected:,} people reconnected",
                    (c.x, c.y), xytext=(c.x + 0.5 * (cx - c.x) + half * 0.05, c.y + 0.5 * (cy - c.y) + half * 0.1), fontsize=11, weight="bold", zorder=10,
                    bbox=dict(fc="white", ec=OPEN_COL), arrowprops=dict(arrowstyle="->", color=OPEN_COL, lw=2))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    scalebar(ax, km=1 if half < 5000 else 2)
    ax.legend(handles=[Patch(color=FLOOD_COL, label="Flood water (≥3 of 5 models)"),
                       Line2D([], [], color="#D7191C", lw=2, label="Road closed (flooded in ≥3 of 5 models)"),
                       Line2D([], [], color="#8C8C8C", lw=1, label="Road open"),
                       Line2D([], [], color=OPEN_COL, lw=6, label="Stretch to reopen"),
                       Line2D([], [], marker="o", ls="", color="#C62828", ms=9, label="Cut off (dot size = people)"),
                       Line2D([], [], marker="o", ls="", color="#F09000", ms=9, label="Cut off in 1–2 maps only"),
                       Line2D([], [], marker="o", ls="", color="#4C9BE8", ms=9, label="Still reachable"),
                       Line2D([], [], marker="P", ls="", color=FAC_COL, ms=11, label="Health facility")]
                      + ([Line2D([], [], color="#7A0000", lw=2.2, label="The priority island")] if outline is not None else []), loc="upper left", fontsize=9, framealpha=0.95)
    ax.set_title(title, loc="left")
    plt.savefig(FIG / fname, bbox_inches="tight"); plt.close()

g1 = stretch[stretch.step == 1].geometry.union_all().centroid
r1 = plan.iloc[0]
closeup(g1.x, g1.y, 3500, f"Close-up: {r1.flooded_metres_to_clear} m of flooded road cuts off {r1.people_reconnected:,} people (near {r1.near})",
        "11_closeup_first_road_to_reopen.png", steps=[1])
top = isl[isl.tier == "1 ACT NOW"].nsmallest(1, "rank_in_tier").iloc[0]
st = plan[plan.main_island == top.label].step.astype(int).tolist()[:1]
pts = [top.geometry] + [stretch[stretch.step == k].geometry.union_all() for k in st]
b = gpd.GeoSeries(pts).total_bounds
half = max(b[2] - b[0], b[3] - b[1]) / 2 + 1500
closeup((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, half,
        f"Priority #1 'Act now' island: {top.label}" + chr(10) + f"{int(top.people):,} people, cut off in 5 of 5 flood maps",
        "12_closeup_top_priority_island.png", steps=st, outline=top.geometry)
print("road figures saved")
