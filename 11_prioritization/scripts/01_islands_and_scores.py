"""Step A of the prioritization: from "which 500 m squares are cut off" to "which places should get help first".

1. Rebuild the step-8 road graph and re-check it reproduces step 8's saved results exactly.
2. ISLANDS: neighbouring squares that are cut off by the same flooded roads form one island
   (= a connected piece of the majority road network that contains no health facility).
   One boat, one medical camp or one road repair serves the whole island.
3. Per square: certainty p = (models that say "cut off") / 5, and vulnerable people
   (children under 5 + people over 60) from Meta's demographic maps, used as shares of the WorldPop count.
4. Score per island:  PRIORITY = sum over its squares of  p x (people + vulnerable people)
   i.e. "expected number of people cut off, with children under 5 and over-60s counted twice".
5. Tier per island from how sure we are:  ACT NOW (people-weighted p >= 0.9), VERIFY FIRST (0.5-0.9),
   MONITOR (< 0.5; includes squares cut off in only 1-2 of the 5 flood maps).
Outputs: outputs/squares_priority.gpkg, outputs/islands_priority.gpkg, outputs/priority_list_for_authorities.csv,
         outputs/tier_summary_by_district.csv, outputs/run_info_islands.json"""
import json
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely.geometry import box
from scipy.sparse.csgraph import connected_components, dijkstra
from pyproj import Transformer
from common import *

nodes, edges, fac = load_network()
F = counted_facilities(fac)
assert len(F) == 205, len(F)
units = gpd.read_file(RUN / "units_cutoff.gpkg").sort_values("unit_id").reset_index(drop=True)
assert len(units) == 17899
need = units.inode.to_numpy(int)
ok = ~units.no_road_access.to_numpy(bool)
eligible = ok & (units.snap_m.to_numpy() <= SNAP_MAX_M) & units.square_mostly_dry.to_numpy(bool)

share = np.stack([edges[f"share_model{k}"].to_numpy() for k in range(5)], 1)
blocked_k = share > 0.2
blocked_k[edges.is_bridge.to_numpy()] = False
blocked_maj = blocked_k.sum(1) >= 3
assert np.array_equal(blocked_k.sum(1), edges.models_blocked_20pct.to_numpy())
L = np.maximum(edges.length.to_numpy(), 0.01)

def comps(blocked):
    return connected_components(graph(nodes, edges, np.where(blocked, np.nan, L)), directed=False)[1]

def cut_off(lab):
    return ok & ~np.isin(lab[need], np.unique(lab[F.inode.to_numpy()]))

# ---- 1. reproduce step 8 -------------------------------------------------------------------------
lab_maj = comps(blocked_maj)
cut_maj = cut_off(lab_maj)
lab_k = [comps(blocked_k[:, k]) for k in range(5)]
cut_k = np.stack([cut_off(l) for l in lab_k], 1)
same_maj = (cut_maj[ok] == (units.majority_status_20[ok] == "cut off").to_numpy())
same_k = (cut_k.sum(1) == units.cutoff_models_20.to_numpy())
print(f"reproduces step 8: majority status {same_maj.mean():.4%} of squares, model counts {same_k.mean():.4%}")
assert same_maj.all() and same_k.all()
headline = int(units.people[eligible & cut_maj].sum())
print("people cut off (majority roads, eligible):", headline)
assert headline == 314899

# ---- 2. islands ----------------------------------------------------------------------------------
p = units.cutoff_models_20.to_numpy() / 5.0
lab_any = comps(blocked_k.any(1))                    # finest split: a road is closed if ANY model floods it
in_major = eligible & cut_maj
in_watch = eligible & ~cut_maj & (p > 0)
island = np.full(len(units), -1)
key_major = pd.factorize(lab_maj[need][in_major])[0]
island[in_major] = key_major
key_watch = pd.factorize(lab_any[need][in_watch])[0]
island[in_watch] = key_major.max() + 1 + key_watch
units["island"] = island
units["p_cutoff"] = p
units["group"] = np.where(in_major, "majority cut off", np.where(in_watch, "cut off in 1-2 maps only", "not cut off"))

# ---- 3. vulnerable people (shares from Meta HRSL 30 m, applied to WorldPop counts) ---------------
gx = np.floor(units.geometry.x.values / 500).astype(np.int64); gy = np.floor(units.geometry.y.values / 500).astype(np.int64)
key = pd.Series(np.arange(len(units)), index=gx * 10**7 + gy)
sums = {}
to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)
for layer in ["general", "children_under_five", "elderly_60_plus", "women_of_reproductive_age_15_49"]:
    with rasterio.open(INP / f"hrsl_{layer}.tif") as d:
        a = d.read(1); t = d.transform
    if layer == "general":
        rr, cc = np.nonzero(a > 0)
        lon = t.c + (cc + 0.5) * t.a; lat = t.f + (rr + 0.5) * t.e
        x, y = to_utm.transform(lon, lat)
        pos = key.reindex(np.floor(x / 500).astype(np.int64) * 10**7 + np.floor(y / 500).astype(np.int64)).to_numpy()
        hit = ~np.isnan(pos); pos = pos[hit].astype(int)
    sums[layer] = np.bincount(pos, weights=a[rr, cc][hit], minlength=len(units))
tot = sums["general"]
box_share = {k: sums[k].sum() / tot.sum() for k in sums}
for k, col in [("children_under_five", "share_under5"), ("elderly_60_plus", "share_over60"), ("women_of_reproductive_age_15_49", "share_women15_49")]:
    units[col] = np.where(tot > 5, sums[k] / np.maximum(tot, 1e-9), box_share[k]).clip(0, 1)
units["under5"] = units.people * units.share_under5
units["over60"] = units.people * units.share_over60
units["women15_49"] = units.people * units.share_women15_49
units["vulnerable"] = units.under5 + units.over60
units["expected_people"] = units.people * units.p_cutoff
units["priority_score"] = units.p_cutoff * (units.people + units.vulnerable)
print("study-box shares: under-5 %.1f%%, over-60 %.1f%%, women 15-49 %.1f%%" %
      tuple(100 * box_share[k] for k in ["children_under_five", "elderly_60_plus", "women_of_reproductive_age_15_49"]))

# nearest counted facility on a NORMAL (dry) day, for the action sheet
dist, pred, src = dijkstra(graph(nodes, edges, L), directed=False, indices=np.unique(F.inode), min_only=True, return_predecessors=True)
fac_name = F.drop_duplicates("inode").set_index("inode").name
units["nearest_facility_normal_day"] = fac_name.reindex(src[need]).fillna("unnamed facility").values
units["normal_route_km"] = units.normal_route_m / 1000

# ---- 4/5. island table ---------------------------------------------------------------------------
places = pd.read_csv(INP / "osm_places.csv")
px, py = to_utm.transform(places.lon.values, places.lat.values)
sq = units[units.island >= 0].copy()
sq["geometry"] = [box(i * 500, j * 500, i * 500 + 500, j * 500 + 500) for i, j in zip(gx[sq.index], gy[sq.index])]
w = sq.people.clip(lower=1e-9)
g = sq.assign(wx=sq.geometry.centroid.x * w, wy=sq.geometry.centroid.y * w, w=w, wroute=sq.normal_route_km.fillna(0) * w).groupby("island")
isl = pd.DataFrame({
    "group": g.group.first(), "squares": g.size(), "people": g.people.sum().round(),
    "expected_people": g.expected_people.sum().round(), "under5": g.under5.sum().round(), "over60": g.over60.sum().round(),
    "women15_49": g.women15_49.sum().round(), "priority_score": g.priority_score.sum().round(1),
    "district": g.apply(lambda d: d.groupby("district").people.sum().idxmax(), include_groups=False),
    "x": g.wx.sum() / g.w.sum(), "y": g.wy.sum() / g.w.sum(), "normal_route_km": (g.wroute.sum() / g.w.sum()).round(1),
    "nearest_facility_normal_day": g.apply(lambda d: d.groupby("nearest_facility_normal_day").people.sum().idxmax(), include_groups=False),
})
isl["certainty"] = (isl.expected_people / isl.people.clip(lower=1)).round(2)      # people-weighted p
isl["models_agree_avg"] = (isl.certainty * 5).round(1)
isl["tier"] = np.select([isl.certainty >= 0.9, isl.certainty >= 0.5], ["1 ACT NOW", "2 VERIFY FIRST"], "3 MONITOR")
d2 = (isl.x.values[:, None] - px[None]) ** 2 + (isl.y.values[:, None] - py[None]) ** 2
near = d2.argmin(1)
isl["near_place"] = places.name.values[near]
isl["near_place_km"] = (np.sqrt(d2[np.arange(len(isl)), near]) / 1000).round(1)
isl["label"] = np.where(isl.near_place_km <= 3, isl.near_place, "~" + isl.near_place_km.astype(str) + " km from " + isl.near_place)
lon, lat = Transformer.from_crs(EPSG, 4326, always_xy=True).transform(isl.x.values, isl.y.values)
isl["lat"], isl["lon"] = np.round(lat, 5), np.round(lon, 5)
isl = isl.sort_values(["tier", "priority_score"], ascending=[True, False])
isl["rank_overall"] = isl.priority_score.rank(ascending=False, method="first").astype(int)
isl["rank_in_tier"] = isl.groupby("tier").cumcount() + 1
geo = sq.dissolve("island").geometry
isl_g = gpd.GeoDataFrame(isl, geometry=geo.reindex(isl.index).values, crs=EPSG)
isl_g.index.name = "island_id"
isl_g.reset_index().to_file(OUT / "islands_priority.gpkg", driver="GPKG")
units.drop(columns=[]).to_file(OUT / "squares_priority.gpkg", driver="GPKG")

cols = ["tier", "rank_in_tier", "rank_overall", "label", "district", "people", "expected_people", "certainty", "models_agree_avg",
        "under5", "over60", "women15_49", "priority_score", "squares", "nearest_facility_normal_day", "normal_route_km", "lat", "lon"]
isl[cols].reset_index().rename(columns={"island": "island_id"}).to_csv(OUT / "priority_list_for_authorities.csv", index=False)
summary = isl.groupby(["tier", "district"]).agg(islands=("people", "size"), people=("people", "sum"),
                                                expected_people=("expected_people", "sum"), vulnerable=("under5", "sum")).reset_index()
summary["vulnerable"] = isl.groupby(["tier", "district"]).apply(lambda d: d.under5.sum() + d.over60.sum(), include_groups=False).values
summary.to_csv(OUT / "tier_summary_by_district.csv", index=False)
info = {"islands_total": int(len(isl)), "islands_by_tier": isl.tier.value_counts().sort_index().to_dict(),
        "people_by_tier": isl.groupby("tier").people.sum().round().astype(int).to_dict(),
        "majority_cut_off_people_check": headline, "watch_people": int(units.people[in_watch].sum()),
        "share_under5_box": round(box_share["children_under_five"], 4), "share_over60_box": round(box_share["elderly_60_plus"], 4),
        "facilities": len(F), "tier_rule": "people-weighted certainty >=0.9 ACT NOW, >=0.5 VERIFY FIRST, else MONITOR",
        "score": "sum over squares of p_cutoff * (people + under5 + over60)"}
json.dump(info, open(OUT / "run_info_islands.json", "w"), indent=1)
print(json.dumps(info, indent=1))
print(isl[cols].head(15).to_string())
