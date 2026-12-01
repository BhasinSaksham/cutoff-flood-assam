from pathlib import Path
from contextlib import closing
from types import SimpleNamespace
import hashlib
import json
import os
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components, dijkstra

# PADDY CORRECTION RERUN (copy of validation/road_review/verify_population_rerun.py).
# Same routing code and checks; the "after" scenario is the paddy-corrected flood map instead of the
# 437-pixel road review. Reads the original project files, writes only into 8_paddy_correction/outputs.
import rasterio, geopandas as gpd
ROOT = Path(__file__).resolve().parents[2]   # repo root (works wherever you clone it)
work = ROOT/'8_paddy_correction'/'outputs'
run = ROOT/'5_outputs'/'step8_cutoff_results'
net = ROOT/'5_outputs'/'step7_road_network'
raster = ROOT/'5_outputs'/'step6_flood_maps'/'flood_bits.tif'
fixed_raster = work/'flood_bits_paddyfix.tif'
notebook = ROOT/'2_code_github_repo'/'cutoff-flood'/'notebooks'/'archive'/'05_access_routing'/'08_cutoff_villages_run.ipynb'
note = json.loads(notebook.read_text(encoding='utf-8-sig'))
cfg = json.loads((run/'run_info.json').read_text(encoding='utf-8'))
with rasterio.open(raster) as im:
    bits = im.read(1)
    dx,dy = im.transform.a, -im.transform.e
    ox,oy = im.transform.c, im.transform.f
    assert im.crs.to_epsg() == 32646
with rasterio.open(fixed_raster) as im:
    bits_fixed = im.read(1)
H,W = bits.shape

def select(path,sql):
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        return pd.read_sql_query(sql,db)

edges = select(net/'network.gpkg', 'select edge_id,u,v,is_bridge,length from edges order by fid')
nodes = select(net/'network.gpkg', 'select osmid,x,y from nodes order by fid').drop_duplicates('osmid').reset_index(drop=True)
facilities = select(net/'facilities.gpkg', 'select name,kind,node,on_network from facilities order by fid')
units = select(run/'units_cutoff.gpkg', 'select people,district,unit_id,inode,snap_m,no_road_access,normal_route_m,cutoff_models_10,cutoff_models_20,cutoff_models_40,majority_status_10,majority_status_20,majority_status_40,square_mostly_dry from units_cutoff order by unit_id')
assert len(units)==cfg['units'] and units.people.sum()==cfg['people']
idx = pd.Series(np.arange(len(nodes)),index=nodes.osmid.values)
for column in ('u','v'):
    edges['i'+column] = idx.reindex(edges[column].values).values
edges = edges.dropna(subset=['iu','iv']).astype({'iu':int,'iv':int,'is_bridge':bool})
NX,NY = nodes.x.values,nodes.y.values
N_MODELS = 5
config = SimpleNamespace(ROAD_BUFFER_M=cfg['strip_width_m'],STRIP_SAMPLE_M=cfg['strip_sample_m'])
MAIN_THR = cfg['main_threshold']

class Inverse:
    def __mul__(self, xy):
        x,y = xy
        return (x-ox)/dx,(oy-y)/dy

inv = Inverse()
def cell(i):
    return ''.join(note['cells'][i]['source'])
graph_source = cell(7).split('\nt0 = time.time()',1)[0]
exec(compile(graph_source,'step8-routing','exec'))
needed = units.inode.to_numpy(dtype=int)
assert units.unit_id.tolist()==list(range(len(units)))
has_length = units.normal_route_m.notna().to_numpy()
eligible = (units.snap_m<=cfg['snap_max_m']).to_numpy() & units.square_mostly_dry.to_numpy(dtype=bool)
ok = ~units.no_road_access.astype(bool).to_numpy()
target = units.normal_route_m.to_numpy()[has_length] - units.snap_m.to_numpy()[has_length]
max_route = float(target.max())+1
target_by_node = pd.DataFrame({'node':needed[has_length], 'target':target}).groupby('node').target.max()
original_graph = make_graph_min()
dry_graph = original_graph.tocoo()
virtual = len(nodes)
aux = sparse.coo_matrix((np.r_[dry_graph.data,max_route-target_by_node.to_numpy()],
                         (np.r_[dry_graph.row,np.full(len(target_by_node),virtual)],
                          np.r_[dry_graph.col,target_by_node.index.to_numpy()])),
                         shape=(virtual+1,virtual+1)).tocsr()
tests = dijkstra(aux,directed=True,indices=virtual)
facilities['inode']=idx.reindex(facilities.node.values).values
candidate_types = facilities.kind.isin(cfg['facility_kinds']) & facilities.on_network.astype(bool) & facilities.inode.notna()
cand = facilities.loc[candidate_types].copy()
cand.inode=cand.inode.astype(int)
cand['allowed'] = tests[cand.inode.to_numpy()] >= max_route-.001
print('Excluded by original dry distances:',cand.loc[~cand.allowed,'name'].to_list(),flush=True)
print('Remaining facility candidates:',cand.allowed.sum(),'expected',cfg['facilities_counted'],flush=True)

roads_file = work/'road_shares_original_vs_paddyfix.npz'
if roads_file.exists():
    with np.load(roads_file) as saved:
        assert np.array_equal(edges.edge_id,saved['edge_id'])
        before,after = saved['before'],saved['after']
else:
    road_code = cell(13)
    source = 'def flooded_share'+road_code.split('def flooded_share',1)[1].split('\nt0 = time.time()',1)[0]
    exec(compile(source,'step8-road-sampling','exec'))
    before = flooded_share(edges,bits)
    after = flooded_share(edges,bits_fixed)
    for shares in (before,after):
        shares[edges.is_bridge.to_numpy()] = 0
    np.savez_compressed(roads_file,edge_id=edges.edge_id.to_numpy(),before=before,after=after)
del bits, bits_fixed
assert (after<=before).all()
saved_roads = pd.read_csv(run/'edges_flooded.csv')

# Mostly-dry squares recomputed as in step 8 (cell 17), for the original and the corrected flood map.
geom = gpd.read_file(run/'units_cutoff.gpkg').sort_values('unit_id').reset_index(drop=True)
gx = np.floor(geom.geometry.x.values/500).astype(np.int64); gy = np.floor(geom.geometry.y.values/500).astype(np.int64)
key_units = pd.Series(np.arange(len(units)), index=gx*10**7+gy)
assert key_units.index.is_unique
def mostly_dry(count_path):
    with rasterio.open(count_path) as f:
        fc = f.read(1); ftr = f.transform
    xs = ftr.c + (np.arange(fc.shape[1]) + 0.5) * ftr.a
    gx_col = np.floor(xs / 500).astype(np.int64)
    wet = np.zeros(len(units)); tot = np.zeros(len(units))
    for r0 in range(0, fc.shape[0], 500):
        blk = fc[r0:r0 + 500]
        ys = ftr.f + (np.arange(r0, r0 + len(blk)) + 0.5) * ftr.e
        keys = (gx_col[None, :] * 10**7 + np.floor(ys / 500).astype(np.int64)[:, None]).ravel()
        pos = key_units.reindex(keys).values
        m = ~np.isnan(pos); pos = pos[m].astype(int)
        tot += np.bincount(pos, minlength=len(units))
        wet += np.bincount(pos, weights=(blk.ravel()[m] >= 3), minlength=len(units))
    share = np.where(tot > 0, wet / np.maximum(tot, 1), 0).round(3)
    return share < 0.25
dry_orig = mostly_dry(ROOT/'5_outputs'/'step6_flood_maps'/'flood_count.tif')
assert np.array_equal(dry_orig, units.square_mostly_dry.to_numpy(dtype=bool)), 'mostly-dry not reproduced'
dry_fixed = mostly_dry(work/'flood_count_paddyfix.tif')
print('Mostly-dry squares reproduced; after paddy fix', int(dry_fixed.sum()-dry_orig.sum()), 'more squares are mostly dry', flush=True)
assert np.array_equal(edges.edge_id,saved_roads.edge_id)
rounded = np.column_stack([saved_roads[f'share_model{k}'] for k in range(N_MODELS)])
assert np.allclose(before,rounded,rtol=0,atol=.000501)
assert np.array_equal((before>MAIN_THR).sum(axis=1),saved_roads.models_blocked_20pct)
print('All saved road flags and blocked shares reproduced',flush=True)

def components(flags):
    return connected_components(make_graph_min(flags),directed=False,return_labels=True)[1]

def reached(groups, source_nodes):
    return np.isin(groups[needed],groups[source_nodes])

threshold_data = []
for threshold in cfg['thresholds']:
    a,b = before>threshold,after>threshold
    a_major,b_major = a.sum(axis=1)>=3,b.sum(axis=1)>=3
    a_group = components(a_major)
    tag = str(round(threshold*100))
    unreachable_groups = a_group[needed[ok & (units['majority_status_'+tag].to_numpy()=='cut off')]]
    cand['allowed'] &= ~np.isin(a_group[cand.inode.to_numpy()],unreachable_groups)
    print(tag,'remaining candidates after baseline majority routes',cand.allowed.sum(),flush=True)
    threshold_data.append((threshold,a,b,a_major,b_major,a_group))

allowed = cand[cand.allowed].copy().reset_index(drop=True)
source_count = cfg['facilities_counted']
removals = len(allowed)-source_count
source_nodes = allowed.inode.to_numpy()
assert removals >= 0

# Each possible list of 205 facilities must reproduce the exported classifications.
# Test whether the review results depend on any of the unresolved facility choices.
n_graph = []
def membership(groups):
    entries = {}
    for i,g in enumerate(groups[source_nodes]):
        entries.setdefault(g,[]).append(i)
    return {int(g):tuple(v) for g,v in entries.items()}

terms = {}
nvars = len(allowed)
terms[(tuple())] = -1
def term(group):
    global nvars
    if group not in terms:
        terms[group] = nvars
        nvars += 1
    return terms[group]

constraints = {}
def constrain(items,low,high):
    key = tuple(sorted((i,coef) for i,coef in items.items() if coef))
    if key in constraints:
        oldlo,oldhi = constraints[key]
        low,high = max(low,oldlo),min(high,oldhi)
    assert low<=high
    constraints[key] = low,high

def term_ids(groups):
    members = membership(groups)
    return np.array([term(members.get(int(g),tuple())) for g in groups[needed]])

constrain(dict.fromkeys(range(len(allowed)),1),source_count,source_count)
for threshold,a,b,a_major,b_major,a_group in threshold_data:
    tag = str(round(threshold*100))
    old_maj = term_ids(a_group)
    new_maj = term_ids(components(b_major))
    old_m = np.stack([term_ids(components(a[:,k])) for k in range(N_MODELS)],axis=1)
    new_m = np.stack([term_ids(components(b[:,k])) for k in range(N_MODELS)],axis=1)
    for term_id,accessible in zip(old_maj[ok],units.loc[ok,'majority_status_'+tag]!='cut off'):
        constrain({term_id:1} if term_id>=0 else {},int(accessible),int(accessible))
    for ids,cut in zip(old_m[ok],units.loc[ok,'cutoff_models_'+tag]):
        indices, counts = np.unique(ids[ids>=0],return_counts=True)
        constrain(dict(zip(indices,counts)),5-int(cut),5-int(cut))
    n_graph.append((new_maj,new_m))
for members,v in terms.items():
    if v < 0:
        continue
    constrain({**dict.fromkeys(members,1),v:-1},0,np.inf)
    constrain({**dict.fromkeys(members,1),v:-len(members)},-np.inf,0)

def solve(objective):
    i,j,v = [],[],[]
    lb,ub = [],[]
    for row,(key,(lo,hi)) in enumerate(constraints.items()):
        for col,value in key:
            i.append(row)
            j.append(col)
            v.append(value)
        lb.append(lo)
        ub.append(hi)
    matrix = sparse.coo_matrix((v,(i,j)),shape=(len(lb),nvars)).tocsc()
    return milp(objective,integrality=np.ones(nvars),bounds=Bounds(np.zeros(nvars),np.ones(nvars)),
                constraints=LinearConstraint(matrix,lb,ub),options={'time_limit':25})

# Check the facility name filter against both candidate constraints and dry distances.
# The feasible set used to certify the counts does not depend on this guessed filter.
name = allowed.name.fillna('').str.lower()
fit = ~name.str.contains('dental|veterin|pharmacy|diagnostic|eye care')
if fit.sum()==source_count:
    fac = allowed[fit].copy()
    dry_distance = dist_to_care()[needed[has_length]]
    matches_dry = np.max(np.abs(dry_distance-target))<.001
else:
    matches_dry = False
print('Name filter matches saved dry routes:',matches_dry,flush=True)
if not matches_dry:
    candidate = solve(np.zeros(nvars))
    assert candidate.success, candidate.message
    for tries in range(removals+1):
        active = candidate.x[:len(allowed)]>.5
        fac = allowed[active].copy()
        dry_distance = dist_to_care()[needed[has_length]]
        mismatched = np.abs(dry_distance-target)>.001
        if not mismatched.any():
            break
        assert (dry_distance[mismatched]>target[mismatched]).all()
        for node, distance in set(zip(needed[has_length][mismatched],target[mismatched])):
            lengths = dijkstra(original_graph,directed=False,indices=node,limit=distance+.001)[source_nodes]
            ops = np.flatnonzero(np.abs(lengths-distance)<.001)
            assert len(ops)
            constrain(dict.fromkeys(ops,1),1,np.inf)
        candidate = solve(np.zeros(nvars))
        assert candidate.success,candidate.message
assert len(fac)==source_count
delta = np.abs(dist_to_care()[needed[has_length]]-target)
print('Dry routes matching:',(delta<.001).sum(),'of',len(delta),flush=True)
assert delta.max()<.001
facility_nodes = fac.inode.to_numpy()
chosen=np.isin(source_nodes,facility_nodes)
# Back the status of each after-scenario component that contains a counted origin.
needed_terms = set()
eligible_new = (units.snap_m<=cfg['snap_max_m']).to_numpy() & dry_fixed
for new_maj,new_m in n_graph:
    needed_terms.update(new_maj[eligible|eligible_new].tolist())
    needed_terms.update(new_m[eligible|eligible_new].ravel().tolist())
ambiguous = []
for members,v in terms.items():
    if v not in needed_terms or v<0:
        continue
    reachable = chosen[list(members)].any()
    if reachable and len(members)>removals:
        continue
    objective = np.zeros(nvars)
    objective[v] = 1 if reachable else -1
    alternative = solve(objective)
    assert alternative.success,alternative.message
    if (alternative.x[v]>.5) != reachable:
        ambiguous.append((members,v))
print('Reviewed components with candidate-dependent reachability:',len(ambiguous),flush=True)
# Paddy rerun: report instead of stopping. The facility list used (name filter) reproduces every saved
# dry route; count the people whose result could differ under another equally consistent facility list.
amb_terms = {v for _,v in ambiguous}
amb_people = 0
for new_maj,new_m in n_graph:
    hit = np.isin(new_maj,list(amb_terms)) | np.isin(new_m,list(amb_terms)).any(axis=1)
    amb_people = max(amb_people, int(units.people[(eligible|eligible_new) & hit].sum()))
print('Facility candidates involved:', [allowed.name[list(m)].tolist() for m,_ in ambiguous],
      '| people whose status could depend on that choice (max over thresholds):', amb_people, flush=True)
baseline_table = pd.read_csv(run/'sensitivity_road_threshold_and_snap.csv')
results = []
for threshold,a,b,a_major,b_major,a_group in threshold_data:
    tag = str(round(threshold*100))
    a_maj_cut = ~reached(a_group,facility_nodes)
    b_maj_cut = ~reached(components(b_major),facility_nodes)
    a_cut = np.stack([~reached(components(a[:,k]),facility_nodes) for k in range(N_MODELS)],axis=1)
    b_cut = np.stack([~reached(components(b[:,k]),facility_nodes) for k in range(N_MODELS)],axis=1)
    assert np.array_equal(a_maj_cut[ok],units.loc[ok,'majority_status_'+tag]=='cut off')
    assert np.array_equal(a_cut.sum(axis=1)*ok,units['cutoff_models_'+tag])
    assert not (b_cut&~a_cut).any()
    use = baseline_table[(baseline_table.iloc[:,0]==cfg['snap_max_m'])&(baseline_table.iloc[:,1]==f'{threshold:.0%}')].iloc[0]
    assert int(units.people[eligible & a_maj_cut].sum())==use['cut off, majority map']
    assert int(units.people[eligible & a_cut.all(axis=1)].sum())==use['cut off, all 5 models']
    assert int(units.people[eligible & a_cut.any(axis=1)].sum())==use['cut off, any model']
    for measure,old,new in [
        ('Majority road flags',a_maj_cut,b_maj_cut),
        ('Cut off in all five models',a_cut.all(axis=1),b_cut.all(axis=1)),
        ('Cut off in at least one model',a_cut.any(axis=1),b_cut.any(axis=1)),
        ('Cut off in at least three models',a_cut.sum(axis=1)>=3,b_cut.sum(axis=1)>=3),
    ]:
        assert not (new&~old).any()
        for district in [*sorted(units.district.unique()),'Total']:
            d = (units.district==district).to_numpy() if district!='Total' else np.ones(len(units),bool)
            m, m2 = eligible & d, eligible_new & d
            results.append({'road_blockage_threshold_pct':round(threshold*100),'district':district,'measure':measure,
                            'eligible_people_original':int(units.people[m].sum()),
                            'cut_off_original':int(units.people[m&old].sum()),
                            'cut_off_paddyfix_same_squares':int(units.people[m&new].sum()),
                            'eligible_people_paddyfix':int(units.people[m2].sum()),
                            'cut_off_paddyfix_updated_dry_squares':int(units.people[m2&new].sum()),
                            'squares_reconnected':int((m&old&~new).sum())})
    print('Original route classifications match at',tag+'%; majority road flags:',a_major.sum(),b_major.sum(),flush=True)
result = pd.DataFrame(results)
pd.set_option('display.width', 250)
print(result[result.road_blockage_threshold_pct==20].to_string(index=False))
print(result[result.district=='Total'].to_string(index=False))
result.to_csv(work/'compare_people_cutoff.csv',index=False)
np.savez_compressed(work/'unit_status_paddyfix.npz', unit_id=units.unit_id.to_numpy(), dry_fixed=dry_fixed,
                    **{f'cut_models_{round(t*100)}': np.stack([~reached(components(b[:,k]),facility_nodes) for k in range(N_MODELS)],1).sum(1)
                       for t,a,b,am,bm,ag in threshold_data},
                    **{f'cut_majority_{round(t*100)}': ~reached(components(bm),facility_nodes) for t,a,b,am,bm,ag in threshold_data})
print('ROUTING DONE')

