"""Step B of the prioritization: WHICH FLOODED ROAD STRETCH SHOULD BE CLEARED (or bridged by a boat/ferry
crossing) FIRST so that the most cut-off people regain a road route to a health facility?

Method (greedy, repeated):
  * Road graph = the majority-vote flood road map of step 8 (a road is closed if >= 3 of 5 models flood it).
  * Cost of a route = metres of CLOSED road it uses (dry road costs ~0).
  * One shortest-path search from all 205 facilities gives, for every cut-off island, the fewest metres of
    flooded road that separate it from care, and exactly which stretch that is.
  * Pick the island with the best  priority_score / flooded-metres-to-clear,  open that stretch,
    recompute who is reconnected (opening one stretch can free several islands at once), repeat.
Compared with a naive strategy: "help the biggest island first" (ignores how much road must be cleared).
Outputs: outputs/road_reopening_plan.csv, outputs/road_reopening_stretches.gpkg,
         outputs/road_reopening_curve.csv"""
import json
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import LineString
from scipy.sparse.csgraph import connected_components, dijkstra
from pyproj import Transformer
from common import *

STEPS = 60
nodes, edges, fac = load_network()
F = counted_facilities(fac); fnodes = np.unique(F.inode.to_numpy())
sq = gpd.read_file(OUT / "squares_priority.gpkg").sort_values("unit_id").reset_index(drop=True)
isl = pd.read_csv(OUT / "priority_list_for_authorities.csv").set_index("island_id")
need = sq.inode.to_numpy(int)
target = (sq.group == "majority cut off").to_numpy()
score = sq.priority_score.to_numpy(); people = sq.people.to_numpy()
L = np.maximum(edges.length.to_numpy(), 0.01)
blocked0 = edges.models_blocked_20pct.to_numpy() >= 3
a, b = np.minimum(edges.iu.values, edges.iv.values), np.maximum(edges.iu.values, edges.iv.values)
pair_edges = pd.Series(np.arange(len(edges))).groupby([a, b]).apply(list).to_dict()
NX, NY = nodes.x.to_numpy(), nodes.y.to_numpy()
to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
places = pd.read_csv(INP / "osm_places.csv")
px, py = Transformer.from_crs(4326, EPSG, always_xy=True).transform(places.lon.values, places.lat.values)

def still_cut(blocked):
    lab = connected_components(graph(nodes, edges, np.where(blocked, np.nan, L)), directed=False)[1]
    return target & ~np.isin(lab[need], np.unique(lab[fnodes])), lab

def run(strategy):
    blocked = blocked0.copy()
    cut, lab = still_cut(blocked)
    rows, opened_all = [], []
    cum_m = cum_people = cum_score = 0.0
    for step in range(1, STEPS + 1):
        if not cut.any(): break
        dist, pred, _ = dijkstra(graph(nodes, edges, np.where(blocked, L, L * 1e-4)), directed=False, indices=fnodes,
                                 min_only=True, return_predecessors=True)
        d = pd.DataFrame({"comp": lab[need][cut], "node": need[cut], "cost": dist[need][cut], "score": score[cut]})
        g = d.groupby("comp").agg(score=("score", "sum"), cost=("cost", "min"))
        g["ratio"] = g.score / g.cost.clip(lower=10)
        best = g.ratio.idxmax() if strategy == "people per metre (ours)" else g.score.idxmax()
        node = int(d[d.comp == best].sort_values("cost").node.iloc[0])
        opened = []
        while pred[node] >= 0:                                   # walk back to the facility
            u = int(pred[node]); key = (min(u, node), max(u, node))
            ids = [i for i in pair_edges[key] if blocked[i]]
            if ids and not any(not blocked[i] for i in pair_edges[key]):
                opened.append(min(ids, key=lambda i: L[i]))
            node = u
        blocked[opened] = False
        metres = float(L[opened].sum())
        new_cut, lab = still_cut(blocked)
        freed = cut & ~new_cut
        cut = new_cut
        cum_m += metres; cum_people += people[freed].sum(); cum_score += score[freed].sum()
        e = edges.iloc[opened]
        names = e.name[~e.name.isin(["nan", "None", ""])]
        mx, my = NX[np.r_[e.iu, e.iv]].mean(), NY[np.r_[e.iu, e.iv]].mean()
        k = ((px - mx) ** 2 + (py - my) ** 2).argmin()
        lon, lat = to_ll.transform(mx, my)
        islands_freed = sorted(set(sq.island[freed]))
        rows.append({"strategy": strategy, "step": step, "flooded_metres_to_clear": round(metres),
                     "road_segments": len(opened), "road_name": names.mode().iloc[0] if len(names) else "(unnamed road)",
                     "road_type": e.cls.mode().iloc[0] if len(e) else "",
                     "near": places.name.values[k], "near_km": round(float(np.hypot(px[k] - mx, py[k] - my)) / 1000, 1),
                     "people_reconnected": int(people[freed].sum()), "vulnerable_reconnected": int(sq.vulnerable[freed].sum()),
                     "islands_reconnected": len(islands_freed),
                     "main_island": isl.label.get(int(sq.island.to_numpy()[freed][np.argmax(people[freed])]), "") if freed.any() else "",
                     "people_per_100m": round(people[freed].sum() / max(metres, 1) * 100),
                     "cum_km_cleared": round(cum_m / 1000, 2), "cum_people_reconnected": int(cum_people),
                     "cum_priority_score": round(cum_score), "lat": round(lat, 5), "lon": round(lon, 5)})
        opened_all += [(step, i) for i in opened]
        print(strategy[:12], step, rows[-1]["flooded_metres_to_clear"], "m ->", rows[-1]["people_reconnected"], "people", flush=True)
    return pd.DataFrame(rows), opened_all

plan, opened = run("people per metre (ours)")
naive, _ = run("biggest island first")
total = int(people[target].sum())
plan.to_csv(OUT / "road_reopening_plan.csv", index=False)
pd.concat([plan, naive]).to_csv(OUT / "road_reopening_curve.csv", index=False)
geom = gpd.GeoDataFrame({"step": [s for s, _ in opened], "edge_id": edges.edge_id.values[[i for _, i in opened]],
                         "length_m": L[[i for _, i in opened]].round(1)},
                        geometry=[LineString([(NX[edges.iu[i]], NY[edges.iu[i]]), (NX[edges.iv[i]], NY[edges.iv[i]])]) for _, i in opened],
                        crs=EPSG)
geom.to_file(OUT / "road_reopening_stretches.gpkg", driver="GPKG")
for n in (5, 10, 20):
    for name, t in [("ours", plan), ("naive", naive)]:
        r = t.iloc[min(n, len(t)) - 1]
        print(f"{name}: first {n} stretches = {r.cum_km_cleared} km cleared -> {r.cum_people_reconnected} people ({r.cum_people_reconnected / total:.1%} of {total})")
json.dump({"majority_cut_off_people": total, "steps": STEPS,
           "ours_10": plan.iloc[9][["cum_km_cleared", "cum_people_reconnected"]].astype(float).to_dict(),
           "naive_10": naive.iloc[9][["cum_km_cleared", "cum_people_reconnected"]].astype(float).to_dict()},
          open(OUT / "run_info_roads.json", "w"), indent=1)
print(plan.head(12).drop(columns=["strategy"]).to_string(index=False))
