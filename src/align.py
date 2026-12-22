from normalize import FLOW,MEM,PRICES
from base import *
import pyarrow.parquet as pq
from contextlib import ExitStack

DAILY=PRICES+['hfq_'+t for t in PRICES]+['volume','amount','circ_mv','total_mv','is_st','sw1']+FLOW+MEM
NOW=['open','pre_close']+VISIBLE
IND=[i+'_'+k for i in ['sh000001','sh000905','sh000300','sh000852'] for k in ['open','high','low','close','amount','volume']]
WHITE=set(['open_t','pre_close_t']+VISIBLE+['hfq_'+t for t in NOW]+[t+'_lag1' for t in DAILY+IND])
def limit_pct(code,date,st):
    return (pl.when(code.str.starts_with('bj')).then(30)
        .when(code.str.starts_with('sh68')|(code.str.starts_with('sz30')&(date>=20200824))).then(20)
        .when(st).then(5).otherwise(10))
def limits(d):
    c=pl.col
    pct=limit_pct(c('code'),c('date'),c('is_st'))
    cents=(c('pre_close')*100).round(0).cast(pl.Int64)
    def bound(sign): return ((cents*(100+sign*pct)+50)//100)/100
    d=d.with_columns(bound(1).alias('up'),bound(-1).alias('down'))
    live=(c('1435')>0)&(c('volume')>0)&(c('pre_close')>0)
    return d.with_columns((live&(c('1435')<c('up')-1e-4)).fill_null(False).alias('can_buy_1435'),
        (live&(c('1435')>c('down')+1e-4)).fill_null(False).alias('can_sell_1435'),
        ((c('1430')>c('down')+1e-4)&(c('volume')>0)).fill_null(False).alias('sell30'))
def build(d,idx):
    c=pl.col
    d=limits(d.with_columns(pl.col('date').cum_count().over('code').alias('age')).filter(c('date')>=20070104)
        .join(idx.select('date','i'),on='date',how='inner',maintain_order='left'))
    key=['code','i']
    lag=d.select('code',(c('i')+1).alias('i'),'age',*[c(k).alias(k+'_lag1') for k in DAILY])
    current=d.select(*key,*NOW,*['hfq_'+k for k in NOW]).rename({'open':'open_t','pre_close':'pre_close_t'})
    f=lag.join(current,on=key,how='full',coalesce=True).join(idx,on='i',how='inner').filter(c('date')>=20100104)
    eligible=(~c('is_st_lag1'))&(c('volume_lag1')>0)&(c('age')>=60)
    f=f.with_columns((eligible&(c('amount_lag1')>=c('p10'))).fill_null(False).alias('universe_all_dyn'),
        (eligible&c('zz500_lag1')).fill_null(False).alias('universe_zz500')).select(*KEY,*sorted(WHITE),'universe_all_dyn','universe_zz500').sort(KEY)
    y=d.select(*key,'date','can_buy_1435','can_sell_1435','hfq_1435')
    for h in (1,5):
        nxt=d.select('code',(c('i')-h).alias('i'),'sell30','hfq_1430','can_sell_1435')
        y=y.join(nxt,on=key,how='left',suffix='_next').with_columns(
            c('sell30').is_null().alias(f'missing_{h}d'),
            c('can_sell_1435_next').fill_null(False).alias(f'can_sell_{h}d_1435'),
            c('sell30').fill_null(False).alias(f'can_sell_{h}d_1430'),
            pl.when(c('can_buy_1435')&c('sell30')&(c('hfq_1435')>0)).then(c('hfq_1430')/c('hfq_1435')-1).alias(f'ret_{h}d_exec')
        ).drop('sell30','hfq_1430','can_sell_1435_next')
    y=y.drop('hfq_1435','i').filter(c('date')>=20100104).sort(KEY)
    e=d.filter(c('date')>=20100104).select(*KEY,'hfq','close','1435','1430','up','down','can_buy_1435','can_sell_1435')
    return f,y,e
def main():
    paths=sorted((C/'standard').glob('*.parquet'))
    assert len(paths)==121
    a=pl.scan_parquet(paths).filter((pl.col('date')>=20070104)&(pl.col('volume')>0)).group_by('date').agg(
        pl.col('amount').quantile(.10,interpolation='linear').alias('p10')).collect()
    idx=pl.read_parquet(C/'indices.parquet').join(a,on='date',how='left').sort('date').select('date',
        *[pl.col(t).shift(1).alias(t+'_lag1') for t in IND],pl.col('p10').shift(1)).with_row_index('i').with_columns(pl.col('i').cast(pl.Int32))
    with ExitStack() as stack:
        writers={}
        for j,path in enumerate(paths):
            d=pl.read_parquet(path,columns=list(dict.fromkeys(KEY+DAILY+NOW+['hfq_'+k for k in NOW]+['hfq','hfq_1435','1435'])))
            for k,v in zip(['features_1430','labels','execution'],build(d,idx)):
                t=v.to_arrow()
                if not j: writers[k]=stack.enter_context(pq.ParquetWriter(C/(k+'.parquet'),t.schema,compression='zstd',compression_level=1))
                writers[k].write_table(t)
            if j%10==0: print(j,flush=True)
    g=pl.scan_parquet(C/'features_1430.parquet').filter(pl.col('date')>=20140101).group_by('date').agg(
        pl.col('zz500_lag1','universe_all_dyn','universe_zz500').sum(),pl.col('1430').count().alias('prices')).sort('date').collect()
    g.write_csv(O/'universe.csv')
    print(g.mean(),g.min())
if __name__=='__main__': main()
