from pathlib import Path
from contextlib import closing
from collections import defaultdict, Counter
from zipfile import ZipFile
import sqlite3, shutil, csv, struct, tempfile, json, hashlib, os
import numpy as np
import pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
source_dir = Path(__file__).resolve().parent
repo = source_dir.parents[1]
project = Path(os.environ.get('CUTOFF_PROJECT_DIR', repo/'data'/'raw')).resolve()
work = Path(os.environ.get('CUTOFF_REVIEW_DIR', source_dir)).resolve()
work.mkdir(parents=True, exist_ok=True)
def rings(data):
    flags = data[3]
    assert data[:2]==b'GP' and struct.unpack_from('<i',data,4)[0]==32646
    pos=8+[0,32,48,48,64][(flags>>1)&7]
    def parse(pos):
        endian = '<' if data[pos] else '>'
        typ,ct=struct.unpack_from(endian+'II',data,pos+1)
        pos+=9
        if typ==3:
            all_rings=[]
            for j in range(ct):
                k=struct.unpack_from(endian+'I',data,pos)[0]
                pos+=4
                all_rings.append(np.frombuffer(data,dtype=endian+'f8',count=k*2,offset=pos).reshape(k,2))
                pos+=k*16
            return [all_rings],pos
        if typ in (4,5,6,7):
            out=[]
            for j in range(ct):
                items,pos=parse(pos)
                out+=items
            return out,pos
        if typ==1:
            return [],pos+12
        if typ==2:
            return [],pos+ct*16
        raise ValueError(typ)
    result,end=parse(pos)
    assert end==len(data)
    return result
def raster_ring(pts,xs,ys):
    left,right=pts[:-1],pts[1:]
    out=np.zeros((len(ys),len(xs)),bool)
    for row,y in enumerate(ys):
        active=(left[:,1]>y)!=(right[:,1]>y)
        a,b=left[active],right[active]
        cuts=a[:,0]+(b[:,0]-a[:,0])*(y-a[:,1])/(b[:,1]-a[:,1])
        out[row]=((xs[:,None]<cuts).sum(axis=1)%2)==1
    return out
def raster_parts(parts,xs,ys):
    out=np.zeros((len(ys),len(xs)),bool)
    for r in parts:
        if not r: continue
        within=raster_ring(r[0],xs,ys)
        for hole in r[1:]:
            within &= ~raster_ring(hole,xs,ys)
        out |= within
    return out
audit_dir = source_dir/'audit'
with (audit_dir/'road_status_scenario.csv').open(encoding='utf-8', newline='') as f:
    road_audit={int(r['edge_id']):r for r in csv.DictReader(f)}
with (audit_dir/'road_overlap_26_tiles.csv').open(encoding='utf-8', newline='') as f:
    tile_audit={int(r['tile_id']):r for r in csv.DictReader(f) if r['tile_id']!='TOTAL'}
tiles_path = repo/'labelling'/'labelling_package'/'tiles.gpkg'
with closing(sqlite3.connect(tiles_path.as_uri()+'?mode=ro',uri=True)) as db:
    tiles=list(db.execute('select tile_id,geom from tiles'))
label_path = source_dir.parent/'visual_labels'/'visual_labels.gpkg'
with closing(sqlite3.connect(label_path.as_uri()+'?mode=ro',uri=True)) as db:
    labs=defaultdict(list)
    for i,l,g in db.execute('select tile_id,label,geom from labels'):
        labs[i].append((l,rings(g)))
raster_file=project/'results'/'outputs'/'flood_bits.tif'
def load_raster(path):
    with Image.open(path) as im:
        return np.array(im), (im.tag_v2[33550],im.tag_v2[33922],im.tag_v2[34735])
bits,tags=load_raster(raster_file)
pr,t2=load_raster(raster_file.with_name('prob_post_mean.tif'))
assert tags==t2 and tags[0][:2]==(10.0,10.0) and 32646 in tags[2]
ox,oy=tags[1][3:5]
H,W=bits.shape
counts=np.array([n.bit_count() for n in range(256)],np.uint8)
patches={}
for i,g in tiles:
    minx,maxx,miny,maxy=struct.unpack_from('<4d',g,8)
    c0,r0,c1,r1=map(round,((minx-ox)/10,(oy-maxy)/10,(maxx-ox)/10,(oy-miny)/10))
    assert c1-c0==r1-r0==100
    xs=ox+(np.arange(c0,c1)+.5)*10
    ys=oy-(np.arange(r0,r1)+.5)*10
    masks={k:raster_parts([p for l,ps in labs[i] if l==k for p in ps],xs,ys) for k in (-1,0,1)}
    certain_dry=(~masks[1]|masks[0])&~masks[-1]
    disputed=(counts[bits[r0:r1,c0:c1]]>=3)&certain_dry&(pr[r0:r1,c0:c1]!=255)
    assert disputed.sum()==int(tile_audit[i]['new_flood_model_only_pixels_3plus_votes'])
    patches[i]=(r0,c0,xs,ys,disputed)
del pr
pixel_set=set()
edge_ids=sorted(road_audit)
with tempfile.TemporaryDirectory(dir=work) as td:
    net = project/'cutoff_network'/'cutoff_network'/'network.gpkg'
    if not net.is_file():
        net = Path(td)/'network.gpkg'
        with ZipFile(project/'cutoff_network.zip') as z:
            with z.open('cutoff_network/network.gpkg') as archive_file, net.open('wb') as network_file:
                shutil.copyfileobj(archive_file, network_file)
    with closing(sqlite3.connect(net.as_uri()+'?mode=ro',uri=True)) as db:
        ph=','.join('?' for _ in edge_ids)
        for edge,g,bridge in db.execute(f'select edge_id,geom,is_bridge from strips where edge_id in ({ph})',edge_ids):
            assert not bridge
            parts=rings(g)
            n=0
            for tile_id in map(int,road_audit[edge]['affected_tiles'].split(';')):
                r0,c0,xs,ys,disputed=patches[tile_id]
                yy,xx=np.where(disputed&raster_parts(parts,xs,ys))
                n+=len(yy)
                pixel_set.update(zip((yy+r0).tolist(),(xx+c0).tolist()))
            assert n==int(road_audit[edge]['excluded_disputed_cells']),(edge,n,road_audit[edge])
        nodes=pd.read_sql_query('select osmid,x,y from nodes order by fid',db).drop_duplicates('osmid').reset_index(drop=True)
        edges=pd.read_sql_query('select edge_id,u,v,is_bridge,length from edges order by fid',db)
assert len(pixel_set)==437,len(pixel_set)
indices=pd.Series(np.arange(len(nodes)),index=nodes.osmid.values)
edges['iu']=indices.reindex(edges.u.values).values
edges['iv']=indices.reindex(edges.v.values).values
edges=edges.dropna(subset=['iu','iv']).astype({'iu':int,'iv':int})
NX,NY=nodes.x.values,nodes.y.values
N_MODELS=5
class Config:
    STRIP_SAMPLE_M=5
    ROAD_BUFFER_M=20
config=Config()
def inv(x,y):
    return (x-ox)/10,(oy-y)/10
class InverseTransform:
    def __mul__(self,xy):
        return inv(*xy)
inv_calc=inv
class InverseTransform:
    def __mul__(self,xy):
        return inv_calc(*xy)
inv=InverseTransform()
def flooded_share(e, bits_img, chunk=50_000):
    """(len(e), N_MODELS) array: share of each stretch's strip points flooded, per model."""
    step = config.STRIP_SAMPLE_M
    half = config.ROAD_BUFFER_M / 2
    offsets = np.arange(-half + step / 2, half, step)      # e.g. -7.5, -2.5, 2.5, 7.5
    out = np.zeros((len(e), N_MODELS), dtype=np.float32)
    x0, y0 = NX[e.iu.values], NY[e.iu.values]
    x1, y1 = NX[e.iv.values], NY[e.iv.values]
    for s in range(0, len(e), chunk):
        sl = slice(s, s + chunk)
        ax, ay, bx, by = x0[sl], y0[sl], x1[sl], y1[sl]
        ln = np.hypot(bx - ax, by - ay)
        nx_, ny_ = np.where(ln > 0, -(by - ay) / np.maximum(ln, 1e-9), 0), np.where(ln > 0, (bx - ax) / np.maximum(ln, 1e-9), 0)
        n_along = np.maximum(np.ceil(ln / step).astype(int), 1) + 1
        eid = np.repeat(np.arange(len(ax)), n_along)
        start = np.repeat(np.cumsum(n_along) - n_along, n_along)
        t = (np.arange(len(eid)) - start) / np.maximum(np.repeat(n_along, n_along) - 1, 1)
        cnt = np.zeros(len(ax)); acc = np.zeros((len(ax), N_MODELS))
        for d in offsets:
            x = ax[eid] + t * (bx - ax)[eid] + d * nx_[eid]
            y = ay[eid] + t * (by - ay)[eid] + d * ny_[eid]
            col, row = inv * (x, y)
            row, col = np.floor(row).astype(int), np.floor(col).astype(int)
            inside = (row >= 0) & (row < H) & (col >= 0) & (col < W)
            v = np.zeros(len(x), dtype=np.uint8)
            v[inside] = bits_img[row[inside], col[inside]]
            for k in range(N_MODELS):
                acc[:, k] += np.bincount(eid, weights=(v >> k) & 1, minlength=len(ax))
            cnt += np.bincount(eid, minlength=len(ax))
        out[sl] = acc / cnt[:, None]
    return out

original_share=flooded_share(edges,bits)
rs,cs=np.array(sorted(pixel_set)).T
bits[rs,cs]=0
new_share=flooded_share(edges,bits)
assert (new_share<=original_share).all()
for s in (original_share,new_share):
    s[edges.is_bridge.astype(bool).values]=0
for thr in (.1,.2,.4):
    before=(original_share>thr).sum(1)>=3
    after=(new_share>thr).sum(1)>=3
    reopened=before&~after
    print(thr,'blocked',before.sum(),after.sum(),'reopened',reopened.sum(),'km',edges.length[reopened].sum()/1000,'old-audit overlap',edges.edge_id[reopened].isin(edge_ids).sum())
    if thr==.2:
        print('audited subset',before[edges.edge_id.isin(edge_ids)].sum(),after[edges.edge_id.isin(edge_ids)].sum())
    for k in range(N_MODELS):
        print(' ',k,((original_share[:,k]>thr)&(new_share[:,k]<=thr)).sum())
meta={'pixels':sorted(pixel_set),'sha256':hashlib.file_digest(raster_file.open('rb'),'sha256').hexdigest(),'shape':[H,W]}
(work/'verified_mask.json').write_text(json.dumps(meta),encoding='utf-8')
