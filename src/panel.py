from base import *
from align import WHITE
import pyarrow.parquet as pq
import pandas as pd
P=C/'panels'
START=20130101
def axes():
    dates=pl.read_parquet(C/'indices.parquet')['date'].to_numpy()
    return dates[dates>=START],np.array(sorted(p.stem for p in DAY.glob('*.csv')))
def get(k,end=END):
    return np.load(P/(k+'.npy'),mmap_mode='r')[:np.searchsorted(axes_dates(),end,side='right')]
from functools import cache
@cache
def axes_dates(): return axes()[0]
def whitelist(fields):
    if set(fields)-WHITE: raise ValueError(f'forbidden inputs: {set(fields)-WHITE}')
def intraday(x):
    x=np.where(x>0,x,np.nan)
    r=x[:,1:]/x[:,:-1]-1
    dev=r.std(1)
    v=np.arange(x.shape[1],dtype=float)
    v-=v.mean()
    spread=x.max(1)-x.min(1)
    with np.errstate(invalid='ignore',divide='ignore'):
        return dict(vol_path=dev,skew_path=((r-r.mean(1)[:,None])**3).mean(1)/dev**3,
            downside=np.sqrt((np.minimum(0,r)**2).mean(1)),
            draw_path=(x/np.maximum.accumulate(x,axis=1)-1).min(1),
            slope_path=(x@v)/(v@v)/x[:,0],
            position=(x[:,-1]-x.min(1))/spread,
            path_range=spread/x[:,0],efficiency=(x[:,-1]-x[:,0])/np.abs(np.diff(x,axis=1)).sum(1))
FIELDS=['open_t','pre_close_t','0930','1030','1130','1305','1400','1430']+[t+'_lag1' for t in
    ['hfq_close','close','pre_close','high','low','amount','volume','circ_mv','total_mv','large_buy','large_sell','inst_buy','inst_sell','small_buy','small_sell','mid_buy','mid_sell','sh000905_close']]
MASKS=['universe_all_dyn','universe_zz500']
def convert(file,cols):
    dates,codes=axes()
    buffers={}
    for n,b in enumerate(pq.ParquetFile(C/(file+'.parquet')).iter_batches(batch_size=100000,columns=KEY+cols)):
        df=pl.from_arrow(b).filter(pl.col('date')>=START)
        if not len(df): continue
        i=np.searchsorted(dates,df['date'].to_numpy())
        j=np.searchsorted(codes,df['code'].to_numpy())
        assert (dates[i]==df['date'].to_numpy()).all()
        if file=='features_1430':
            data=intraday(df.select(VISIBLE).to_numpy(order='c'))
            names=FIELDS+MASKS
        else: data,names={},cols
        for k in names: data[k]=df[k].to_numpy()
        for k,a in data.items():
            if k not in buffers:
                dtype=bool if a.dtype==bool else np.float64 if k in ['hfq','1435','close','1430','hfq_close_lag1'] else np.float32
                buf=np.lib.format.open_memmap(P/(k+'.npy'),mode='w+',dtype=dtype,shape=(len(dates),len(codes)))
                buf[:]=False if dtype==bool else np.nan
                buffers[k]=buf
            buffers[k][i,j]=a
        if n%30==0: print(file,n,flush=True)
    for v in buffers.values(): v.flush()
if __name__=='__main__':
    P.mkdir(exist_ok=True)
    whitelist(FIELDS+VISIBLE)
    convert('features_1430',list(dict.fromkeys(FIELDS+VISIBLE+MASKS)))
    convert('labels',['ret_1d_exec','ret_5d_exec'])
    convert('execution',['hfq','1435','close','can_buy_1435','can_sell_1435'])
