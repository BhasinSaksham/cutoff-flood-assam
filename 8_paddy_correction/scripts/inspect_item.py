import pystac_client, planetary_computer as pc, rasterio
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
it = list(cat.search(collections=["sentinel-1-rtc"], bbox=(93.9,26.4,95.3,27.3), datetime="2023-07-14",
          query={"sat:relative_orbit": {"eq": 4}}).items())
for i in it:
    print(i.id, list(i.assets), i.properties.get("sat:orbit_state"))
    with rasterio.open(i.assets["vv"].href) as d:
        print(" ", d.crs, d.res, d.dtypes, d.nodata, d.shape, d.bounds, [o for o in d.overviews(1)][:3])
