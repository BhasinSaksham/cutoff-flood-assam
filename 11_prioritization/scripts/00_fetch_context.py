"""Download the two extra inputs the prioritization needs (public data, study box only):
1. Meta / CIESIN High Resolution Settlement Layer demographic maps (30 m): total, children under 5,
   elderly 60+, women of reproductive age 15-49. Used only as SHARES (e.g. % children in each 500 m
   square); the head-count itself stays WorldPop, exactly as in step 8.
2. OpenStreetMap place names (villages, hamlets, towns) so each cut-off "island" gets a name.
Output: inputs/hrsl_<layer>.tif, inputs/osm_places.csv"""
import json, urllib.request, urllib.parse
import numpy as np, rasterio
from rasterio.windows import from_bounds
from common import *

BOX = (93.85, 26.35, 95.35, 27.35)          # study box + margin (lon/lat)
LAYERS = ["general", "children_under_five", "elderly_60_plus", "women_of_reproductive_age_15_49"]
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
    for k in LAYERS:
        out = INP / f"hrsl_{k}.tif"
        if out.exists(): continue
        url = f"/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_{k}/hrsl_{k}-latest.vrt"
        with rasterio.open(url) as d:
            w = from_bounds(*BOX, d.transform)
            a = d.read(1, window=w, boundless=True, fill_value=0).astype(np.float32)
            a[~np.isfinite(a) | (a < 0)] = 0
            prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                        crs=d.crs, transform=d.window_transform(w), compress="deflate", predictor=3, tiled=True)
        with rasterio.open(out, "w", **prof) as o:
            o.write(a, 1)
        print(k, round(float(a.sum())), "people in box")

out = INP / "osm_places.csv"
if not out.exists():
    s, w_, n, e = BOX[1], BOX[0], BOX[3], BOX[2]
    q = f'[out:json][timeout:120];node["place"~"village|hamlet|town|city|suburb|neighbourhood|locality"]({s},{w_},{n},{e});out;'
    for server in ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
                   "https://overpass.kumi.systems/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]:
        try:
            req = urllib.request.Request(server, data=urllib.parse.urlencode({"data": q}).encode(),
                                         headers={"User-Agent": "cutoff-flood-student-project"})
            els = json.load(urllib.request.urlopen(req, timeout=180))["elements"]; break
        except Exception as ex:
            print(server, "failed:", ex)
    import pandas as pd
    pd.DataFrame([{"name": x["tags"].get("name:en") or x["tags"].get("name"), "place": x["tags"]["place"],
                   "lon": x["lon"], "lat": x["lat"]} for x in els if x.get("tags", {}).get("name")]).to_csv(out, index=False)
    print(len(els), "OSM places")
