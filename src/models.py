"""Train-only centered regression and point-in-time rolling combination weights."""
import math
import struct
from concurrent.futures import ProcessPoolExecutor
from src.stdlib_io import WORKERS,OUT,load,table,dump
from src.stdlib_math import mean,std,ridge_moments,NA,spearman_corr
from src.mining import MINE,Reader,universe
from src.execution import POOLS,simulate

CHOICES=['equal']+[f'{method}_h{h}' for h in (1,5) for method in ('icir120','icir240','ridge')]

def normalized(values,sign):
    ok=[v for v in values if math.isfinite(v)]
    if not ok:
        return [0.]*len(values)
    m=mean(ok)
    s=std(ok,0)
    if not s:
        return [0.]*len(values)
    return [sign*max(-4.,min(4.,(v-m)/s)) if math.isfinite(v) else 0. for v in values]

def init():
    global reader,selected,extract,signs
    reader=Reader()
    selected=load(MINE/'selected.json')
    signs=[x['sign'] for x in selected]
    order=[reader.names.index(x['name']) for x in selected]
    # Unpack only the selected columns from each factor row, in sorted byte order.
    positions=sorted(order)
    last=0
    fmt='<'
    for j in positions:
        fmt+=str((j-last)*4)+'xf'
        last=j+1
    extract=(struct.Struct(fmt),[positions.index(j) for j in order])

def columns(d,ids):
    fmt,order=extract
    r=reader
    cols=list(zip(*(fmt.unpack_from(r.x,(d*r.n+i)*r.row.size) for i in ids)))
    return [cols[j] for j in order]

def calc_day(args):
    d,stop=args
    ids,_=universe(reader.bars(d))
    lab=reader.labels(d)
    x=columns(d,ids)
    start,end=reader.segments['Train']
    result={}
    for j,h in enumerate((1,5)):
        if d+h+1>stop:
            continue
        y=[lab[i][j] for i in ids]
        indices=[i for i,v in enumerate(y) if math.isfinite(v)]
        ics=[]
        for c,sign in zip(x,signs):
            ok=[i for i in indices if math.isfinite(c[i])]
            ics.append(sign*spearman_corr([c[i] for i in ok],[y[i] for i in ok]) if len(ok)>2 else NA)
        sample=None
        if start<=d and d+h+1<=end:
            z=[normalized(c,s) for c,s in zip(x,signs)]
            xx=[[c[i] for i in indices] for c in z]
            yy=[y[i] for i in indices]
            sample=([math.sumprod(a,b) for a in xx for b in xx]+[math.sumprod(a,yy) for a in xx]
                    +list(map(sum,xx))+[sum(yy),len(yy)])
        result[h]=(ics,sample)
    return d,result

def observations(a,b):
    with ProcessPoolExecutor(WORKERS,initializer=init) as ex:
        return dict(ex.map(calc_day,((d,b) for d in range(a,b+1)),chunksize=6))

def fit(obs,p):
    ridge={}
    for h in (1,5):
        rows=[day[h][1] for day in obs.values() if h in day and day[h][1]]
        sums=list(map(math.fsum,zip(*rows)))
        xx=[sums[j*p:(j+1)*p] for j in range(p)]
        xy,sx=sums[-2*p-2:-p-2],sums[-p-2:-2]
        sy,n=sums[-2:]
        alpha=.01*n
        w,b=ridge_moments(xx,xy,sx,sy,n,alpha)
        ridge[f'ridge_h{h}']=dict(w=w,intercept=b,n=n,alpha=alpha)
    return ridge

def weights(choice,d,obs,ridge,p):
    if choice=='equal':
        return [1/p]*p
    if choice.startswith('ridge'):
        return ridge[choice]['w']
    method,target=choice.split('_h')
    w,h=int(method[4:]),int(target)
    last=d-h-1
    rows=[obs[i][h][0] for i in range(last-w+1,last+1) if i in obs and h in obs[i]]
    raw=[]
    for col in zip(*rows):
        vals=[v for v in col if math.isfinite(v)]
        s=std(vals)
        raw.append(max(0.,mean(vals)/s) if len(vals)>=w//2 and s>0 else 0.)
    total=sum(raw)
    return [v/total for v in raw] if total else [1/p]*p

def score_day(args):
    d,ws,pools,quant=args
    universes=universe(reader.bars(d))
    lab=reader.labels(d) if quant else None
    out={}
    for pool,ids in zip(POOLS,universes):
        if pool not in pools:
            continue
        if not ids:
            out[pool]=[([],[]) for _ in ws]
            continue
        cols=[normalized(c,s) for c,s in zip(columns(d,ids),signs)]
        rows=list(zip(*cols))
        result=[]
        for w in ws:
            scores=[math.sumprod(row,w) for row in rows]
            ranked=[ids[i] for i in sorted(range(len(ids)),key=scores.__getitem__,reverse=True)]
            q=[]
            if quant:
                for g in range(5):
                    block=ranked[g*len(ids)//5:(g+1)*len(ids)//5]
                    q.append(mean([lab[i][0] for i in block if math.isfinite(lab[i][0])]))
            result.append((ranked[:POOLS[pool]*3],q))
        out[pool]=result
    return out

def scoring(r,seg,choices,pools,obs,ridge,p,quant=False):
    a,b=r.segments[seg]
    matrix=[[weights(c,d,obs,ridge,p) for c in choices] for d in range(a,b)]
    jobs=((d,w,pools,quant and d+2<=b) for d,w in enumerate(matrix,a))
    with ProcessPoolExecutor(WORKERS,initializer=init) as ex:
        results=list(ex.map(score_day,jobs,chunksize=6))
    return results,matrix

def lock(r):
    winners=load(MINE/'selected.json')
    p=len(winners)
    a=r.segments['Train'][0]
    b=r.segments['Val'][1]
    obs=observations(a-246,b)
    ridge=fit(obs,p)
    result,_=scoring(r,'Val',CHOICES,['all'],obs,ridge,p)
    rows=[]
    for j,c in enumerate(CHOICES):
        ranks=[x['all'][j][0] for x in result]
        rows.append(dict(model=c,**simulate(r,'Val','all','buffer',10,ranks,False)))
    table(OUT/'validation.csv',rows)
    choice=max(rows,key=lambda v:v['ir'])['model']
    cfg=dict(choice=choice,selection='Val all buffer 10bps maximum net IR',configs=len(rows),
             factors=[x['name'] for x in winners],signs=[x['sign'] for x in winners],ridge=ridge)
    dump(OUT/'locked.json',cfg)
    print('locked',choice,flush=True)
    return obs,cfg

def final_ranks(r,obs,cfg):
    assert load(OUT/'locked.json')==cfg
    last=r.segments['Val'][1]
    obs.update(observations(last-5,r.segments['Holdout'][1]))
    ranks={}
    quantiles=[]
    audit=[]
    for seg,(a,b) in r.segments.items():
        result,ws=scoring(r,seg,[cfg['choice']],POOLS,obs,cfg['ridge'],len(cfg['factors']),True)
        for d,(w,) in enumerate(ws,a):
            audit.append(dict(segment=seg,date=r.days[d],**dict(zip(cfg['factors'],w))))
        for pool in POOLS:
            ranks[seg,pool]=[x[pool][0][0] for x in result]
            for j in range(5):
                v=[x[pool][0][1][j] for x in result[:-1] if math.isfinite(x[pool][0][1][j])]
                quantiles.append(dict(segment=seg,pool=pool,group=j+1,days=len(v),mean_open_return=mean(v)))
    table(OUT/'weights.csv',audit)
    table(OUT/'quantiles.csv',quantiles)
    return ranks