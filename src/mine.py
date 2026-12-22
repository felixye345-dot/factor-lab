from base import *
from panel import get,axes_dates
from factors import generate,catalog
import pandas as pd
from scipy.stats import spearmanr
from time import perf_counter
TRAIN=SPLITS['Train'][1]
WORK=C/'mining'
def rank(d):
    return d.select(((pl.col('x').rank().over('d')-.5)/pl.col('x').count().over('d')).alias('r'))['r'].to_numpy().astype('f')
def grouped(i,x):
    return pl.DataFrame({'d':i,'x':x},nan_to_null=True)
def stats(s):
    n=np.isfinite(s).sum()
    m=np.nanmean(s,dtype='d')
    v=np.nanstd(s,ddof=1,dtype='d')
    return float(m),float(m/v),float(m/v*np.sqrt(n))
def evaluate(i,j,d,names,x,seq,name,family,formula):
    df=d.with_columns(pl.Series('x',x,nan_to_null=True))
    ic=df.group_by('d').agg(*[pl.corr('x',h,method=m).alias(m+h) for h in ['y1','y5'] for m in ['pearson','spearman']]).sort('d')
    row=dict(seq=seq,name=name,family=family,formula=formula,coverage=float(np.isfinite(x).mean()))
    for h in ['1','5']:
        for m,k in [('pearson','IC'),('spearman','RankIC')]:
            a,b,t=stats(ic[m+'y'+h].to_numpy())
            row.update({k+h:a,k+'IR'+h:b,k+'_t'+h:t})
    sign=1 if row['RankIC1']>=0 else -1
    row['sign']=sign
    # Discrete free-float fractions can tie across whole quantiles. Break
    # those ties by ticker only for portfolio diagnostics, never for IC.
    if 'float_share' in name:
        r=df.select((pl.col('x').rank(method='ordinal').over('d')-.5)/pl.col('x').count().over('d')).to_series().to_numpy()
    else: r=rank(df)
    if sign<0: r=1-r
    long=np.zeros(names,dtype=bool)
    long[i,j]=r>=.90
    row['turnover']=float((long[1:]&~long[:-1]).sum()/max(1,long[1:].sum()))
    y=d['y1'].to_numpy()
    valid=np.isfinite(r)&np.isfinite(y)
    a=i[valid]*5+np.minimum(4,(r[valid]*5).astype('i'))
    size=names[0]*5
    count=np.bincount(a,minlength=size)
    q=(np.bincount(a,weights=y[valid],minlength=size)/np.where(count,count,np.nan)).reshape(-1,5)
    avg=np.nanmean(q,axis=0)
    row['monotonicity']=float(spearmanr(np.arange(5),avg).statistic)
    row.update({f'Q{k+1}':float(val) for k,val in enumerate(avg)})
    row['stable_years']=int(sum(np.nanmean(a)*sign>0 for a in np.array_split(ic['spearmany1'].to_numpy(),8)))
    np.save(WORK/f'{seq}.npy',x)
    np.save(WORK/f'spread{seq}.npy',q[:,-1]-q[:,0])
    return row
def train_data():
    days=axes_dates()
    start,end=np.searchsorted(days,[20140101,TRAIN+1])
    mask=get('universe_all_dyn',TRAIN)[start:]
    i,j=(x.astype('i') for x in np.nonzero(mask))
    data={'d':i}
    for h in [1,5]:
        y=get(f'ret_{h}d_exec',TRAIN)[start:][i,j]
        y[i>=len(mask)-h]=np.nan
        data[f'y{h}']=y
    return start,mask.shape,i,j,pl.DataFrame(data,nan_to_null=True)
def mine():
    WORK.mkdir(exist_ok=True)
    start,shape,i,j,d=train_data()
    print('train',shape,len(i),flush=True)
    rows=[]
    t=perf_counter()
    ids=[n for n in range(1,len(list(catalog()))+1) if not (WORK/f'{n}.json').exists()]
    for seq,name,family,formula,v in generate(TRAIN,ids):
        x=v[start:][i,j].astype('f')
        row=evaluate(i,j,d,shape,x,seq,name,family,formula)
        save(WORK/f'{seq}.json',{k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()})
        if seq%5==0 or seq==1: print(seq,name,round(row['RankIC1'],5),int(perf_counter()-t),flush=True)
    for n in range(1,len(list(catalog()))+1): rows.append(json.loads((WORK/f'{n}.json').read_text()))
    pd.DataFrame(rows).to_csv(O/'all_candidates.csv',index=False)
if __name__=='__main__': mine()
