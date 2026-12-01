"""Shared paths and loaders for the prioritization (new work; reads the original project files, never writes them)."""
from pathlib import Path
import sqlite3
from contextlib import closing
import numpy as np, pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]                 # D:/DL (or the cloned repo)
HERE = ROOT / "11_prioritization"
INP, OUT, FIG = HERE / "inputs", HERE / "outputs", HERE / "figures"
for p in (INP, OUT, FIG): p.mkdir(exist_ok=True)
NET = ROOT / "5_outputs/step7_road_network"
RUN = ROOT / "5_outputs/step8_cutoff_results"
EPSG = 32646
MAIN_THR_TAG = "20"           # a road is blocked if >20% of its 20 m strip is flooded (project main rule)
SNAP_MAX_M = 500


def select(path, sql):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return pd.read_sql_query(sql, db)


def load_network():
    """Road graph exactly as step 8 builds it: nodes, edges (with i/j node indices), facility nodes."""
    edges = select(NET / "network.gpkg", "select edge_id,u,v,cls,name,is_bridge,length from edges order by fid")
    nodes = select(NET / "network.gpkg", "select osmid,x,y from nodes order by fid").drop_duplicates("osmid").reset_index(drop=True)
    idx = pd.Series(np.arange(len(nodes)), index=nodes.osmid.values)
    for c in ("u", "v"):
        edges["i" + c] = idx.reindex(edges[c].values).values
    edges = edges.dropna(subset=["iu", "iv"]).astype({"iu": int, "iv": int, "is_bridge": bool}).reset_index(drop=True)
    flooded = pd.read_csv(RUN / "edges_flooded.csv")
    edges = edges.merge(flooded, on="edge_id", how="left", validate="1:1")
    assert edges.models_blocked_20pct.notna().all()
    fac = select(NET / "facilities.gpkg", "select name,kind,node,on_network from facilities order by fid")
    fac["inode"] = idx.reindex(fac.node.values).values
    return nodes, edges, fac


def graph(nodes, edges, weight):
    """Undirected sparse graph; weight = array per edge (np.nan = edge removed)."""
    keep = ~np.isnan(weight)
    a, b = np.minimum(edges.iu.values[keep], edges.iv.values[keep]), np.maximum(edges.iu.values[keep], edges.iv.values[keep])
    df = pd.DataFrame({"a": a, "b": b, "w": weight[keep]}).groupby(["a", "b"]).w.min().reset_index()
    m = sparse.coo_matrix((np.r_[df.w, df.w], (np.r_[df.a, df.b], np.r_[df.b, df.a])), shape=(len(nodes), len(nodes)))
    return m.tocsr()


def counted_facilities(fac):
    """The 205 facilities step 8 counted: hospital/clinic/centre/doctors on the network, minus dental,
    veterinary, pharmacy, diagnostic and eye-care (the filter that reproduces step 8's saved dry routes)."""
    f = fac[fac.kind.isin(["centre", "clinic", "doctors", "hospital"]) & fac.on_network.astype(bool) & fac.inode.notna()].copy()
    f = f[~f.name.fillna("").str.lower().str.contains("dental|veterin|pharmacy|diagnostic|eye care")]
    f["inode"] = f.inode.astype(int)
    return f
