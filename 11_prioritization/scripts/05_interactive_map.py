"""Interactive web map for the presentation / authorities: outputs/priority_map.html (opens in any browser).
Islands coloured by tier (click for details), the first 20 road stretches to reopen, health facilities."""
import json
import numpy as np, pandas as pd, geopandas as gpd, folium
from folium.plugins import MiniMap
from common import *

TIER_COL = {"1 ACT NOW": "#C62828", "2 VERIFY FIRST": "#F09000", "3 MONITOR": "#8A9A8A"}
nodes, edges, fac = load_network()
F = counted_facilities(fac)
isl = gpd.read_file(OUT / "islands_priority.gpkg").to_crs(4326)
isl["geometry"] = isl.geometry.simplify(0.0003)
plan = pd.read_csv(OUT / "road_reopening_plan.csv")
stretch = gpd.read_file(OUT / "road_reopening_stretches.gpkg").to_crs(4326)
dist = gpd.read_file(NET / "districts.gpkg").to_crs(4326)

m = folium.Map(location=[26.85, 94.6], zoom_start=10, tiles=None, control_scale=True)
folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)
folium.TileLayer("Esri.WorldImagery", name="Satellite photo", show=False).add_to(m)
folium.GeoJson(dist, name="Districts", style_function=lambda f: {"color": "#444", "weight": 2, "dashArray": "6 4", "fill": False},
               tooltip=folium.GeoJsonTooltip(["district"])).add_to(m)

for tier, label in [("3 MONITOR", "Monitor (cut off in < 2.5 of 5 maps)"), ("2 VERIFY FIRST", "Verify first (2.5–4.5 of 5)"),
                    ("1 ACT NOW", "ACT NOW (≥ 4.5 of 5 maps agree)")]:
    g = isl[isl.tier == tier][["island_id", "tier", "rank_in_tier", "rank_overall", "label", "district", "people", "models_agree_avg",
                               "under5", "over60", "nearest_facility_normal_day", "normal_route_km", "priority_score", "geometry"]].copy()
    for c in ["people", "under5", "over60", "priority_score"]: g[c] = g[c].round().astype(int)
    folium.GeoJson(g, name=label, show=tier != "3 MONITOR",
                   style_function=lambda f, c=TIER_COL[tier]: {"color": c, "weight": 1, "fillColor": c, "fillOpacity": 0.55},
                   highlight_function=lambda f: {"weight": 3, "color": "#000"},
                   tooltip=folium.GeoJsonTooltip(["label", "people", "models_agree_avg"], aliases=["Place", "People", "Models agreeing (of 5)"]),
                   popup=folium.GeoJsonPopup(["tier", "rank_in_tier", "rank_overall", "label", "district", "people", "models_agree_avg", "under5",
                                              "over60", "nearest_facility_normal_day", "normal_route_km", "priority_score"],
                                             aliases=["Tier", "Rank in tier", "Overall rank", "Place", "District", "People", "Models agreeing (of 5)",
                                                      "Children under 5", "Over 60", "Usual health facility", "Usual route (km)", "Priority score"])).add_to(m)

roads = folium.FeatureGroup(name="Top 20 flooded road stretches to reopen", show=True)
for r in plan.head(20).itertuples():
    g = stretch[stretch.step == r.step]
    for geom in g.geometry:
        folium.PolyLine([(y, x) for x, y in geom.coords], color="#00A86B", weight=8, opacity=0.9).add_to(roads)
    c = g.geometry.union_all().centroid
    html = (f"<b>Reopen #{r.step}</b><br>{r.flooded_metres_to_clear} m of flooded {r.road_type} road ({r.road_name})<br>"
            f"near {r.near}<br><b>{r.people_reconnected:,} people reconnected</b> ({r.vulnerable_reconnected:,} children&lt;5 / over-60)")
    folium.Marker([c.y, c.x], tooltip=f"Reopen #{r.step}: {r.flooded_metres_to_clear} m → {r.people_reconnected:,} people", popup=folium.Popup(html, max_width=280),
                  icon=folium.DivIcon(html=f'<div style="background:#fff;border:3px solid #00A86B;border-radius:50%;width:26px;height:26px;'
                                           f'text-align:center;font:bold 12px/20px sans-serif">{r.step}</div>', icon_size=(26, 26), icon_anchor=(13, 13))).add_to(roads)
roads.add_to(m)

fg = folium.FeatureGroup(name="Health facilities (205)", show=True)
fx, fy = nodes.x.values[F.inode], nodes.y.values[F.inode]
lon, lat = gpd.GeoSeries(gpd.points_from_xy(fx, fy), crs=EPSG).to_crs(4326).pipe(lambda s: (s.x, s.y))
for n, k, x, y in zip(F.name.fillna("unnamed"), F.kind, lon, lat):
    folium.CircleMarker([y, x], radius=4, color="#1B7F3A", fill=True, fill_opacity=1, tooltip=f"{n} ({k})").add_to(fg)
fg.add_to(m)
folium.LayerControl(collapsed=False).add_to(m)
MiniMap(toggle_display=True).add_to(m)
m.get_root().html.add_child(folium.Element("""
<div style="position:fixed;bottom:18px;left:18px;z-index:9999;background:white;padding:10px 12px;border:1px solid #999;border-radius:6px;font:13px sans-serif;max-width:330px">
<b>Who should get help first? Assam flood, 29 July 2026</b><br>
<span style="color:#C62828">&#9632;</span> Act now: cut off in (almost) all 5 flood maps<br>
<span style="color:#F09000">&#9632;</span> Verify first: models disagree, check by phone/drone<br>
<span style="color:#8A9A8A">&#9632;</span> Monitor: cut off in only 1–2 maps<br>
<span style="color:#00A86B">&#9644;</span> Flooded road stretch to reopen first (numbered)<br>
<span style="color:#1B7F3A">&#9679;</span> Health facility<br>
<i>Click an area or a number for details.</i></div>"""))
m.save(str(OUT / "priority_map.html"))
print("saved", OUT / "priority_map.html", round((OUT / "priority_map.html").stat().st_size / 1e6, 1), "MB")
