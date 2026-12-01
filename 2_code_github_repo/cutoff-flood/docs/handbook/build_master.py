from pathlib import Path
from functools import lru_cache
from xml.sax.saxutils import escape
import csv,re,math,json,os
import numpy as np
from PIL import Image,ImageFont, ImageDraw
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype':42,'pdf.compression':6,'axes.unicode_minus':False})
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle,FancyArrowPatch

WORK=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('CUTOFF_PROJECT_DIR', WORK.parents[1]/'data'/'raw')).resolve()
RUN=PROJECT/'cutoff_results_run1-20261128T145708Z-1-001'/'cutoff_results_run1'
OUTPUT_DIR=Path(os.environ.get('CUTOFF_HANDBOOK_OUT', WORK/'rendered')).resolve()
OUT=OUTPUT_DIR/'CUTOFF_Master_Viva_Handbook.pdf'
QA=OUTPUT_DIR/'pages'
QA.mkdir(parents=True, exist_ok=True)
W,H=612,792
L,R=59,553
CW=R-L
INK='#191f25'; BLACK='#000000'; SECOND='#465461'; MUTED='#4b5e6d'
TEAL='#105b61'; LINE='#d7e0e4'; LIGHT='#eff5f6'; WHITE='#ffffff'; DARK='#163842'
FONT_DIR=Path(os.environ.get('CUTOFF_FONT_DIR', r'C:\Windows\Fonts'))
families={'body':'arial.ttf','bold':'arialbd.ttf','italic':'ariali.ttf','mono':'consola.ttf','serif':'georgia.ttf'}
FONTS={k:FontProperties(fname=str(FONT_DIR/v)) for k,v in families.items()}
images={
 'training':PROJECT/'results'/'outputs'/'figures'/'training_curves.png',
 'overview':PROJECT/'results'/'outputs'/'figures'/'overview.png',
 'reliability':PROJECT/'results'/'outputs'/'figures'/'reliability_test.png',
 'route':RUN/'figures'/'cutoff_map.png',
 'dispute':PROJECT/'cutoff_water_disagreement_review.png',
}
SECTIONS=['Project rationale','Remote sensing and data','Deep learning foundations','Training implementation','Evaluation and uncertainty','Assam flood mapping','Road access and population','Validation and sensitivity','Literature and method choices','Viva practice','Code sources and reference terms','Detailed result exhibits']

@lru_cache(maxsize=None)
def face(key,size):
    return ImageFont.truetype(str(FONT_DIR/families[key]),round(size*4))

def measure(s,key,size):
    return face(key,size).getlength(s)/4

def wrap(s,key,size,width):
    all_lines=[]
    for paragraph in s.split('\n'):
        line=''
        for word in paragraph.split():
            proposal=' '.join(x for x in (line,word) if x)
            if measure(proposal,key,size)<=width:
                line=proposal
                continue
            if line:
                all_lines.append(line)
                line=''
            while measure(word,key,size)>width:
                n=max(1,min(len(word)-1,int(len(word)*width/measure(word,key,size))))
                while measure(word[:n],key,size)>width and n>1:
                    n-=1
                cut=max([word.rfind(sep,0,n) for sep in ('/','-','_')]+[-1])
                if cut>=n//2: n=cut+1
                all_lines.append(word[:n])
                word=word[n:]
            line=word
        if line: all_lines.append(line)
    return all_lines or ['']

def txt(fig,x,y,s,size=11,key='body',color=INK,align='left',url=None):
    t=fig.text(x/W,1-y/H,s,fontproperties=FONTS[key],fontsize=size,color=color,ha=align,va='top',parse_math=False)
    if url: t.set_url(url)
    return t

def rect(fig,x,y,w,h,fill,edge=None,lw=.35):
    pt=Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,facecolor=fill,edgecolor=edge,linewidth=lw)
    fig.add_artist(pt)
    return pt

def fig_blank():
    return Figure(figsize=(W/72,H/72),dpi=110,facecolor=WHITE)

def footer(fig,page,section):
    txt(fig,L,755,'CUTOFF   /   '+section,8.1,'bold',MUTED)
    txt(fig,R,755,str(page),9,'bold',TEAL,'right')

def para(fig,x,y,text,size=11.4,width=CW,key='body',lead=None,color=INK,url=None,draw=True):
    lead=lead or size*1.36
    lines=wrap(text,key,size,width)
    if draw:
        for i,l in enumerate(lines):
            txt(fig,x,y+i*lead,l,size,key,color,url=url)
    return y+len(lines)*lead

def isnum(s):
    return bool(re.fullmatch(r'[0-9,.%+–−± /]+|—',s))

def table(fig,y,rows,scale,draw):
    n=len(rows[0])
    assert n>1 and all(len(r)==n for r in rows),rows[:2]
    size=9.1*scale
    pad=7
    lead=size*1.30
    scores=[]
    for j in range(n):
        vals=[measure(r[j],'body',size) for r in rows[1:]]
        maxlen=max(measure(rows[0][j],'bold',size),np.percentile(vals,75) if vals else 20)
        scores.append(math.sqrt(min(300,max(30,maxlen))))
    if n==2:
        widths=[CW*.28,CW*.72]
    else:
        widths=[CW*s/sum(scores) for s in scores]
    for i,row in enumerate(rows):
        key='bold' if i==0 else 'body'
        lines=[wrap(x,key,size,widths[j]-2*pad) for j,x in enumerate(row)]
        rh=max(len(l) for l in lines)*lead+11*scale
        x=L
        for j,ls in enumerate(lines):
            ww=widths[j]
            if draw:
                rect(fig,x,y,ww,rh,DARK if i==0 else ('#f0f5f6' if i%2==0 else WHITE),LINE)
                align='right' if i and isnum(row[j]) else 'left'
                for k,line in enumerate(ls):
                    txt(fig,x+ww-pad if align=='right' else x+pad,y+5.5+(rh-11*scale-lead*len(ls))/2+k*lead,line,size,key,WHITE if i==0 else INK,align)
            x+=ww
        y+=rh
    return y+13

@lru_cache(maxsize=None)
def picture(key):
    with Image.open(images[key]) as im:
        return np.array(im.convert('RGB'))

def show_picture(fig,y,key,cap,s,draw):
    im=picture(key)
    h,w=im.shape[:2]; prop=w/h
    maxh={'reliability':274,'overview':190,'training':216,'route':338,'dispute':364}[key]*s
    dh=min(maxh,CW/prop); dw=dh*prop
    if draw:
        ax=fig.add_axes([(.5*W-dw/2)/W,1-(y+dh)/H,dw/W,dh/H])
        ax.imshow(im); ax.set_axis_off()
    return para(fig,L,y+dh+9,cap,9.25*s,CW,'italic',12.5*s,SECOND,draw=draw)+12

def body(fig,y,blocks,scale,draw):
    i=0
    while i<len(blocks):
        a=blocks[i]
        if a.startswith('|'):
            rows=[]
            while i<len(blocks) and blocks[i].startswith('|'):
                rows.append([x.strip() for x in blocks[i][1:].split('|')])
                i+=1
            y=table(fig,y+2,rows,scale,draw)
            continue
        if a.startswith('## '):
            y=para(fig,L,y+2,a[3:],12.1*scale,CW,'bold',15*scale,BLACK,draw=draw)+5
        elif a.startswith('! '):
            y=para(fig,L+9,y,a[2:],10.7*scale,CW-9,'body',14*scale,TEAL,draw=draw)+5
        elif a.startswith('> '):
            y=para(fig,L,y+5,a[2:],10.9*scale,CW,'italic',14.2*scale,TEAL,draw=draw)+8
        elif a.startswith('@'):
            key,cap=a[1:].split('|',1)
            y=show_picture(fig,y+4,key,cap,scale,draw)
        elif a.startswith('+ '):
            desc,url=a[2:].split(' | ',1)
            y=para(fig,L,y,desc,10.6*scale,CW,'body',14.1*scale,INK,draw=draw)
            y=para(fig,L+8,y+1,url,8.5*scale,CW-8,'body',11.2*scale,TEAL,url=url,draw=draw)+10
        elif a.strip():
            y=para(fig,L,y,a,11.5*scale,CW,'body',15.6*scale,INK,draw=draw)+9.2*scale
        i+=1
    return y

def get_pages():
    pages=[]
    for idx,path in enumerate(sorted(WORK.glob('[0-9][0-9]_*.txt'))):
        s=path.read_text(encoding='utf-8-sig')
        if path.name.startswith('04_'):
            s=s.replace('VH to [−35, 0]','VH to [−35, −5]').replace('17/35 ≈ 0.486','17/30 ≈ 0.567')
            s=s.replace('The label file is loaded through clean_label and the resulting values include −1, 0 and 1.', 'The project notes say invalid radar inputs are filled at the lower clip before scaling, and the shared clean_label helper retains −1, 0 and 1. Label values outside that set become −1.')
            s=s.replace('a usable vegetation-water decision rule','a usable water segmentation rule')
        if path.name.startswith('11_'):
            s=s.replace('county-scale scope','district-scale scope')
        if '% benchmark' in s:
            with (PROJECT/'results'/'outputs'/'results_all.csv').open(encoding='utf-8',newline='') as f:
                rows=list(csv.DictReader(f))
            s=s.replace('% benchmark','\n'.join('| '+' | '.join([r['split'].capitalize()+' / '+r['method'].replace('threshold baseline','VV Otsu'),*[f"{float(r[k]):.4f}" if r[k] else '—' for k in ('IoU','Dice','Precision','Recall','ECE')]]) for r in rows))
        for code in re.split(r'(?m)^# ',s)[1:]:
            head,*lines=code.splitlines()
            pages.append((SECTIONS[idx],head,[l.strip() for l in lines if l.strip()]))
    return pages

def page(fig,page_num,section,title,blocks):
    txt(fig,L,45,section.upper(),9.0,'bold',TEAL)
    y=para(fig,L,66,title,24,CW,'bold',29,BLACK)+16
    scales=(1.0,.98,.96,.94,.92,.90)
    for s in scales:
        end=body(fig,y,blocks,s,False)
        if end<729: break
    if end>=729:
        raise RuntimeError(f'Overflow p{page_num} {title} at {end:.2f}')
    y2=body(fig,y,blocks,s,True)
    assert abs(y2-end)<1e-8
    footer(fig,page_num,section)
    return (end,s)

def cover(fig):
    txt(fig,L,88,'AI3001   /   DEEP LEARNING',10.3,'bold',TEAL)
    y=para(fig,L,141,'CUTOFF',62,CW,'bold',69,BLACK)+15
    y=para(fig,L,y,'Master Viva Handbook',31,CW,'bold',38,BLACK)+19
    y=para(fig,L,y,'Flood mapping and road access to health care in Upper Assam',15,CW,'body',22,INK)+27
    y=para(fig,L,y,'A guide for the full project team, from a radar pixel and a loss function to a population estimate.',12.5,CW,'body',18.5,MUTED)+14
    y=para(fig,L,y,'Charaideo, Jorhat and Sivasagar   /   July 2026 flood',11.1,CW,'bold',17,TEAL)+19
    y=para(fig,L,y,'The modeled majority-road estimate was 314,899 people. The targeted review scenario reduced it to 313,745. The sections that follow show exactly how the project reached those numbers and what they mean.',12.1,CW,'body',18.5,INK)+22
    txt(fig,L,693,'Project reference and exam preparation',9.4,'bold',MUTED)


def cheat_sheet(fig):
    txt(fig,L,42,'VIVA QUICK REFERENCE',9.0,'bold',TEAL)
    txt(fig,L,61,'CUTOFF at a glance',25.0,'bold',BLACK)
    subtitle=('July 2026 • Charaideo, Jorhat and Sivasagar, Assam. '
              'Question: which mostly dry population squares lose every modeled road route to health care?')
    para(fig,L,96,subtitle,10.1,CW,'body',13.4,INK)
    txt(fig,L,128,'Radar  →  water segmentation  →  new flood  →  road flags  →  shortest paths  →  population',9.65,'bold',TEAL)
    rect(fig,L,146,CW,.6,LINE)

    left=[
      ('Datasets and inputs',[
        ('Training','Sen1Floods11 expert SAR masks. 446 chips at 512 × 512.'),
        ('Split','252 train / 89 validation / 90 test / 15 Bolivia holdout.'),
        ('Assam radar','Sentinel-1D GRD, descending orbit 4. 17 July before, 29 July during.'),
        ('Bands','VV co-polarized, VH cross-polarized. Radar works through cloud. Calm water often looks dark.'),
        ('Grid','10 m pixels (100 m²), WGS 84 / UTM 46N (EPSG:32646).'),
        ('Permanent water','JRC Global Surface Water occurrence.'),
        ('Terrain','MERIT Hydro HAND, height above nearest drainage.'),
        ('People','WorldPop 2020 India constrained, grouped into 500 m squares. Open Buildings was used in the earlier cluster experiment.'),
        ('Roads and care','OpenStreetMap. 530,940 nodes; 538,703 edges; 205 counted facilities.'),
        ('Local checks','26 QGIS review tiles. ASDMA reports give event context.'),
      ]),
      ('Deep learning',[
        ('Task','Binary semantic segmentation. Water 1, dry 0, ignore −1.'),
        ('Model','U-Net, ImageNet-pretrained ResNet-34 encoder. Two bands in, one logit per pixel out.'),
        ('Activation','Sigmoid converts the logit to a water score.'),
        ('Loss','Masked binary cross-entropy (BCE) + 1 − soft Dice. BCE = pixel penalty. Dice = overlap. Pilot used BCE only.'),
        ('Train','5 seeds (0–4), 50 epochs each, batches of 8. AdamW, LR 0.0003, decay 0.0001, cosine schedule. Flips and 90° turns.'),
        ('Selection','Best validation IoU checkpoint per seed. Ensemble probability cutoff 0.35 chosen on validation.'),
        ('Baseline','Otsu threshold on VV, fitted on training data.'),
      ]),
      ('Benchmark results',[
        ('Test','Water IoU 0.6974 vs Otsu 0.3339. Dice 0.8217.'),
        ('Bolivia','IoU 0.6676 vs Otsu 0.5600. ECE 0.0228 ensemble vs 0.0410 mean member.'),
        ('Metrics','IoU = TP/(TP+FP+FN). Precision = TP/(TP+FP). Recall = TP/(TP+FN). ECE measures calibration.'),
      ]),
    ]
    right=[
      ('Flood mapping',[
        ('Preprocess','Convert dB, clip and scale VV [−30, 0] and VH [−35, −5] to [0, 1]. Align on the same grid.'),
        ('Inference','512-pixel windows, stride 448, 64-pixel overlap. Blend probabilities before thresholding.'),
        ('New flood','Each seed: 29 July score >0.35 and 17 July score ≤0.35. Both dates valid; JRC ≤80%, HAND ≤15 m.'),
        ('Water check','water29_bits omits before-date subtraction but keeps the JRC and HAND filters.'),
        ('Area','Three districts, all 5 / at least 3 / at least 1 vote: 178 / 348 / 670 km².'),
      ]),
      ('Road access',[
        ('Road rule','20 m strip, about 5 m along and across. Block if >20% of samples flood. Tagged bridges exempt.'),
        ('Route','Multi-source Dijkstra, edge length in metres. Cut off = no remaining road path to a counted facility.'),
        ('Count','500 m squares, <25% majority-flooded, within 500 m of a junction connected to care before flooding.'),
        ('Denominator','2,213,930 estimated residents; 1,367,333 eligible. About 735,000 outside normal access limit.'),
        ('Three majorities','Vote on pixels for area, on edge flags before routing, or on each square’s five route outcomes.'),
      ]),
      ('Assam results and interpretation',[
        ('Access','314,899 cut off on majority-road graph. Per-model routing: 167,805 in all 5, 348,640 in ≥3, 507,722 in any.'),
        ('Visual check','26 tiles. Three-vote IoU 0.280, precision 28.1%, recall 98.9% against the visual labels.'),
        ('Road review','437 disputed pixels set dry → 92 fewer flagged edges → 313,745 cut off (1,154 fewer across 10 squares; −0.37%).'),
        ('Thresholds','At 10%, 20%, 40% road blockage: 436,700 / 314,899 / 178,844 people in the majority-road scenario.'),
        ('Caveat','Five votes measure agreement. Road access is modeled. Actual passability and independent Assam accuracy remain unverified.'),
      ]),
    ]

    right.append(('Why train outside Assam?',[
        ('Choice','Sen1Floods11 has expert SAR masks and established splits. The Assam review tiles were too limited for local training and independent testing.'),
        ('Alternatives','Assam-only training or fine-tuning needs local labels. Pseudo-labels can copy errors. Otsu was our simpler baseline. See page 85.'),
    ]))

    size=9.25
    leading=11.55
    column=(CW-20)/2
    def section(x,y,title,rows):
        txt(fig,x,y,title,11.15,'bold',BLACK)
        y+=17
        for label,answer in rows:
            prefix=label+'  '
            prefix_width=measure(prefix,'bold',size)
            words=answer.split()
            first=''
            while words and measure((first+' '+words[0]).strip(),'body',size)<=column-prefix_width:
                first=(first+' '+words.pop(0)).strip()
            txt(fig,x,y,label,size,'bold',TEAL)
            if first:
                txt(fig,x+prefix_width,y,first,size,'body',INK)
            y+=leading
            if words:
                y=para(fig,x,y,' '.join(words),size,column,'body',leading,INK)
            y+=2.25
        return y+5.5
    ends=[]
    for x,groups in ((L,left),(L+column+20,right)):
        y=158
        for name,rows in groups:
            y=section(x,y,name,rows)
        ends.append(y)
    print('Cheat sheet column ends',ends,flush=True)
    assert max(ends)<737,ends
    footer(fig,2,'Viva quick reference')



def toc(fig,n,list_rows):
    txt(fig,L,45,'NAVIGATION',9,'bold',TEAL)
    txt(fig,L,66,'Contents',24,'bold',BLACK)
    y=113
    last=''
    for section,title,pn in list_rows:
        if last!=section:
            y+=6
            txt(fig,L,y,section,10.1,'bold',TEAL)
            y+=16
            last=section
        txt(fig,L+12,y,title,9.65,'body',INK)
        txt(fig,R,y,str(pn),9.65,'bold',INK,'right')
        y+=14.6
    if y>731:
        raise RuntimeError(f'TOC overflow: {n} {y}')
    footer(fig,n,'Contents')
    return y

pages=get_pages()
front=6
jump=[32,34,len(pages)-66]
ends=[]
info={'Title':'CUTOFF Master Viva Handbook','Subject':'July 2026 Assam flood mapping and road access to health care','Author':'CUTOFF project study handbook','Keywords':'Assam, Sentinel-1, flood mapping, U-Net, BCE, Dice, uncertainty, viva'}
with PdfPages(OUT,metadata=info) as output:
    def emit(fig,i):
        output.savefig(fig)
        fig.savefig(QA/f'{i:03d}.png',dpi=100)
        fig.clear()
    f=fig_blank();cover(f);emit(f,1)
    f=fig_blank();cheat_sheet(f);emit(f,2)
    f=fig_blank()
    ends.append((3,*page(f,3,'STUDY GUIDE','How to use this handbook',[
        'Read the project question and the worked loss example first. Then use the contents to follow the data through training, map production and population routing. The viva practice part turns the most technical choices into short spoken answers.',
        '## Follow the four operations',
        '| Stage | Input | Output',
        '| Learn water | Expert-labelled radar chips | Five probability models',
        '| Detect change | Two Sentinel-1 dates plus JRC and HAND | Five new-flood scenarios',
        '| Estimate access | Flood rasters, roads, facilities and population squares | Per-model routes and population cutoff',
        '| Test the decision | Visual labels and selected road pixels | Agreement and sensitivity figures',
        '## What to memorize',
        'Learn the difference between a loss, a metric and a threshold. Memorize the definition of water IoU and the exact logic of the flood rule. Then explain why voting over edges gives a different question from voting over already computed routes.',
        '## How to find the source',
        'The appendix separates project evidence references beginning with P from research references beginning with R. The notebook guide points to the cells where each method can be inspected. The papers and official product pages link to publisher or data sources.',
        '> Each number in the viva needs a label, a denominator and a scope. Say whether it describes benchmark pixels, Assam visual agreement, road flags or population squares.'
    ])));emit(f,3)
    k=0
    for n,size in enumerate(jump,4):
        f=fig_blank()
        front_links = [("Start here","CUTOFF at a glance",2),("Start here","How to use this handbook",3)] if n==4 else []
        toc(f,n,front_links+[(sec,title,front+i+1) for i,(sec,title,_) in enumerate(pages[k:k+size],k)])
        emit(f,n)
        k+=size
    for i,(sec,title,blocks) in enumerate(pages,front+1):
        f=fig_blank()
        ends.append((i,*page(f,i,sec,title,blocks)))
        emit(f,i)
print(OUT,len(pages)+front,OUT.stat().st_size)
print('Lowest content scale and ending coordinates',min(x[2] for x in ends),min(x[1] for x in ends),max(x[1] for x in ends))
(OUTPUT_DIR/'layout.json').write_text(json.dumps(ends),encoding='utf-8')
# Contact sheets for every page in the same render pass.
for row_start in range(1,len(pages)+front+1,12):
    previews=[QA/f'{n:03d}.png' for n in range(row_start,min(row_start+12,len(pages)+front+1))]
    contact=Image.new('RGB',(796,778),'#cbd4dc')
    d=ImageDraw.Draw(contact)
    for i,img in enumerate(previews):
        with Image.open(img) as src:
            src.thumbnail((183,226))
            x=12+i%4*196; y=12+i//4*254
            contact.paste(src,(x,y))
            d.text((x,y+229),img.stem,fill='#163842')
    contact.save(OUTPUT_DIR/f'qa_{row_start:03d}.png')
