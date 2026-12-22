"""Full Train cross-sections. Only finalized labels enter the screening statistics."""
from array import array
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import math
import struct
import time
from src.stdlib_io import RAW,OUT,CACHE,WORKERS,SPLITS,validate,load,dump,table,raw_fp,filehash,commit
from src.panel import mapfile,BAR,LABEL,PANEL,panel_fp
from src.stdlib_math import NA,average_ranks,mean,std,quantile,pearson_corr

MINE=CACHE/'mining'
METRIC=struct.Struct('<6d')

def mine_fp():
    return dict(panel_fp(),panel=filehash(PANEL/'manifest.json'),mining=filehash(Path(__file__)),
                train=list(SPLITS['Train']))

def universe(bars):
    threshold=quantile([r[3] for r in bars if r[3]>0],.1)
    return ([i for i,r in enumerate(bars) if r[4] and r[3]>threshold],
            [i for i,r in enumerate(bars) if r[5]])

class Reader:
    def __init__(self):
        self.meta=load(RAW/'meta.json')
        self.days=self.meta['days']
        self.codes=self.meta['codes']
        self.n=len(self.codes)
        self.families=load(PANEL/'families.json')
        self.names=list(self.families)
        self.row=struct.Struct('<'+str(len(self.names))+'f')
        self.x,self.b,self.y=[mapfile(PANEL/k) for k in ('factors.bin','eod.bin','labels.bin')]
        self.segments={k:(self.days.index(a),self.days.index(b)) for k,(a,b) in SPLITS.items()}

    def bars(self,d):
        n=BAR.size*self.n
        return list(BAR.iter_unpack(self.b[d*n:(d+1)*n]))

    def labels(self,d):
        n=LABEL.size*self.n
        return list(LABEL.iter_unpack(self.y[d*n:(d+1)*n]))

    def benchmark(self,d,h=1):
        data=self.meta['index']['sh000905']
        return data[self.days[d+h+1]][0]/data[self.days[d+1]][0]-1

def ranked(x):
    # Double average ranks are exact integers including ties.
    n=len(x)
    order=sorted(range(n),key=x.__getitem__)
    r=[0]*n
    i=0
    while i<n:
        j=i+1
        v=x[order[i]]
        while j<n and x[order[j]]==v:
            j+=1
        if j==i+1:
            r[order[i]]=2*j
        else:
            for k in range(i,j):
                r[order[k]]=i+j+1
        i=j
    return r,order

def rank_ic(xrank,order,y,yr):
    if yr is not None:
        keep,yr=yr
        n=len(keep)
        if n!=len(xrank):
            xrank=ranked([xrank[i] for i in keep])[0]
        center=n*(n+1)**2
        den=(math.sumprod(xrank,xrank)-center)*(math.sumprod(yr,yr)-center)
        return (math.sumprod(xrank,yr)-center)/math.sqrt(den) if den>0 else NA
    ids=[i for i in order if math.isfinite(y[i])]
    if len(ids)<3:
        return NA
    a=average_ranks([xrank[i] for i in ids])
    return pearson_corr(a,average_ranks([y[i] for i in ids]))

def init():
    global reader
    reader=Reader()

def mine_day(d):
    r=reader
    end=r.segments['Train'][1]
    ids,_=universe(r.bars(d))
    n=len(ids)
    assert n>0
    lab=r.labels(d)
    yy=[[lab[i][j] for i in ids] if d+h+1<=end else [] for j,h in enumerate((1,5))]
    yr=[]
    for y in yy:
        keep=[i for i,v in enumerate(y) if math.isfinite(v)]
        yr.append((keep,ranked([y[i] for i in keep])[0]))
    cols=zip(*(r.row.unpack_from(r.x,(d*r.n+i)*r.row.size) for i in ids))
    bench=r.benchmark(d) if yy[0] else NA
    with (MINE/f'{d}.bin').open('wb') as f:
        f.write(struct.pack('<I',n))
        for col in cols:
            valid=None if all(map(math.isfinite,col)) else [i for i,v in enumerate(col) if math.isfinite(v)]
            x=col if valid is None else [col[i] for i in valid]
            ranks,order=ranked(x)
            if valid is not None:
                full=[0]*n
                for i,v in zip(valid,ranks):
                    full[i]=v
                ranks=full
                order=[valid[i] for i in order]
            ic=[rank_ic(ranks,order,y,rv if valid is None else None) if y else NA for y,rv in zip(yy,yr)]
            high=low=NA
            if yy[0]:
                k=max(1,len(order)//5)
                high=mean([yy[0][i] for i in order[-k:] if math.isfinite(yy[0][i])])-bench
                low=mean([yy[0][i] for i in order[:k] if math.isfinite(yy[0][i])])-bench
            f.write(METRIC.pack(len(x),n,*ic,high,low))
            array('H',ranks).tofile(f)

def read_stats(d):
    with (MINE/f'{d}.bin').open('rb') as f:
        n,=struct.unpack('<I',f.read(4))
        data=f.read()
    return [METRIC.unpack_from(data,i) for i in range(0,len(data),METRIC.size+2*n)]

def history(r):
    a,b=r.segments['Train']
    return list(zip(*(read_stats(d) for d in range(a,b+1))))

def screen(r,hist):
    results=[]
    for name,seq in zip(r.names,hist):
        row=dict(name=name,family=r.families[name],coverage=sum(x[0] for x in seq)/sum(x[1] for x in seq))
        for j,h in enumerate((1,5)):
            vals=[s[2+j] for s in seq]
            clean=[x for x in vals if math.isfinite(x)]
            ic=mean(clean)
            blocks=[mean([x for x in vals[k*len(vals)//8:(k+1)*len(vals)//8] if math.isfinite(x)]) for k in range(8)]
            row.update({f'ic{h}':ic,f't{h}':ic/std(clean)*math.sqrt(len(clean)) if std(clean) else NA,
                        f'blocks{h}':sum(x*ic>0 for x in blocks),f'days{h}':len(clean)})
        row['sign']=1 if row['ic1']>0 else -1
        row['pass_train']=row['coverage']>=.7 and abs(row['t1'])>=3 and row['blocks1']>=6
        results.append(row)
    return results

def corr_chunk(args):
    days,idx=args
    m=len(idx)
    ss=[0.]*(m*m)
    counts=[0]*(m*m)
    for d in days:
        with (MINE/f'{d}.bin').open('rb') as f:
            n,=struct.unpack('<I',f.read(4))
            data=f.read()
        cols=[]
        for i in idx:
            start=i*(METRIC.size+n*2)+METRIC.size
            v=memoryview(data)[start:start+n*2].cast('H').tolist()
            # Median-rank imputation is neutral in the centered rank vector.
            center=n+1 if 0 not in v else 1+sum(x!=0 for x in v)
            a=[x-center if x else 0 for x in v]
            norm=math.sqrt(math.sumprod(a,a))
            if norm:
                for j,(b,bnorm) in enumerate(cols):
                    if bnorm:
                        k=len(cols)*m+j
                        ss[k]+=math.sumprod(a,b)/(norm*bnorm)
                        counts[k]+=1
            cols.append((a,norm))
    return ss,counts

def select(r,hist):
    rows=screen(r,hist)
    ranked_ids=sorted([i for i,x in enumerate(rows) if x['pass_train']],key=lambda i:-abs(rows[i]['t1']))
    # Greedy selection can stop as soon as all twelve slots are filled.
    # Expand the prefix when needed. No candidate can displace an earlier pick.
    count=min(len(ranked_ids),48)
    while True:
        winners=prefix_selection(r,rows,ranked_ids[:count])
        if len(winners)==12 or count==len(ranked_ids):
            break
        count=min(2*count,len(ranked_ids))
    assert winners
    for x in rows:
        x.setdefault('max_abs_corr','')
        x['selected']=x in winners
    table(OUT/'all_candidates.csv',rows)
    table(OUT/'selected_factors.csv',winners)
    dump(MINE/'selected.json',winners)
    print('chosen',[x['name'] for x in winners],flush=True)

def prefix_selection(r,rows,idx):
    m=len(idx)
    print('correlation prefix',m,flush=True)
    a,b=r.segments['Train']
    chunks=[(range(i,min(i+32,b+1)),idx) for i in range(a,b+1,32)]
    with ProcessPoolExecutor(WORKERS) as ex:
        parts=list(ex.map(corr_chunk,chunks))
    totals=[sum(t) for t in zip(*(p[0] for p in parts))]
    counts=[sum(t) for t in zip(*(p[1] for p in parts))]
    chosen=[]
    family=Counter()
    for j,i in enumerate(idx):
        row=rows[i]
        cor=max((abs(totals[j*m+k]/counts[j*m+k]) if counts[j*m+k] else 1. for k in chosen),default=0.)
        if family[row['family']]<3 and cor<.7:
            row['max_abs_corr']=cor
            chosen.append(j)
            family[row['family']]+=1
        if len(chosen)==12:
            break
    return [rows[idx[j]] for j in chosen]

def mine():
    t=time.time()
    validate(RAW,raw_fp())
    validate(PANEL,panel_fp())
    r=Reader()
    fp=mine_fp()
    MINE.mkdir(exist_ok=True)
    a,b=r.segments['Train']
    with ProcessPoolExecutor(WORKERS,initializer=init) as ex:
        for j,_ in enumerate(ex.map(mine_day,range(a,b+1),chunksize=4)):
            if j%100==0:
                print('IC',j,time.time()-t,flush=True)
    select(r,history(r))
    assert fp==mine_fp()
    commit(MINE,fp)
    print('mining complete',time.time()-t,flush=True)

if __name__=='__main__':
    mine()