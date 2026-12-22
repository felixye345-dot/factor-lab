from base import *
import io, re, sys
from concurrent.futures import ProcessPoolExecutor
from itertools import batched

FLOW=[a+'_'+b for a in ['mid','large','small','inst'] for b in ['buy','sell']]
MEM=['hs300','sz50','zz500','zz1000','zz2000','cyb']
PRICES=['open','high','low','close','pre_close']
NUM=PRICES+['volume','amount','circ_mv','total_mv','profit','cashflow','equity','assets','liability','profit_q']+FLOW
COLS=['code','name','date']+NUM+MEM+['sw1','sw2','sw3','d0935','d0945','d0955']
def read_files(paths,minute):
    lines=io.BytesIO()
    for p in paths:
        s=p.read_bytes().decode('gb18030')
        if minute:
            i=s.index('交易日期,股票代码,')
            head,body=s[i:].split('\n',1)
            assert [x.zfill(4) for x in head.strip().split(',')[2:]]==BARS,p
            if '/' in body[:12]:
                body=re.sub(r'(?m)^(\d{4})/(\d+)/(\d+),',lambda m:f'{m[1]}-{int(m[2]):02}-{int(m[3]):02},',body)
        else:
            _,head,body=s.split('\n',2)
            assert len(head.split(','))==len(COLS) and head.startswith('股票代码,股票名称,交易日期'),p
        lines.write(body.rstrip().encode()+b'\n')
    names=['date','code']+BARS if minute else COLS
    schema={k:pl.String if k in ['date','name','code','sw1','sw2','sw3']+MEM else pl.Float64 for k in names}
    f=pl.read_csv(lines.getvalue(),has_header=False,schema=schema,null_values=['nan','NaN','None'])
    f=f.with_columns(pl.col('date').str.replace_all('-','').cast(pl.Int32)).sort(KEY)
    assert f.select(pl.struct(KEY).n_unique()).item()==len(f)
    assert set(f['code'].unique())=={p.stem for p in paths}
    return f

def adjust(d):
    prev=pl.col('close').shift().over('code')
    pre=pl.col('pre_close')
    return d.with_columns(pl.when((prev>0)&(pre>0)).then(prev/pre).otherwise(1.).alias('jump')).with_columns(
        pl.col('jump').cum_prod().over('code').alias('hfq'))

def batch(args):
    i,paths=args
    dst=C/'standard'/f'{i:03}.parquet'
    info=C/'audit'/f'{i:03}.json'
    if info.exists() and dst.exists(): return json.loads(info.read_text())
    d=adjust(read_files(paths,False))
    mp=[MIN/p.name for p in paths if (MIN/p.name).exists()]
    m=read_files(mp,True)
    stats=dict(daily=len(d),minute=len(m),cut_minute=m.filter(pl.col('date')<=END).height,
        extreme=d.filter((pl.col('jump')>1.5)|(pl.col('jump')<0.67)).height,
        st=d.filter(pl.col('name').str.contains('ST'))['code'].n_unique(),
        delist=d.filter(pl.col('name').str.contains('退'))['code'].n_unique(),
        change=d.group_by('code').agg(pl.col('sw1').drop_nulls().n_unique()).filter(pl.col('sw1')>1).height)
    for k,n in [('sz002245',3910),('sz002397',3833)]:
        if (MIN/(k+'.csv')) in mp:
            stats[k]=m.filter(pl.col('code')==k).height
            assert stats[k]==n
    x=d.filter(pl.col('date')<=END).join(m,on=KEY,how='left',maintain_order='left')
    stats['matched']=x['1430'].is_not_null().sum()
    for t in ['0935','0945','0955']:
        diff=(x[t]-x['d'+t]).abs().drop_nulls()
        stats[t]=len(diff)
        stats[t+'_diff']=(diff>1e-6).sum()
        stats[t+'_max']=diff.max() or 0
    x=x.with_columns([(pl.col(t)*pl.col('hfq')).alias('hfq_'+t) for t in PRICES+BARS]+
        [(pl.col(t)=='Y').fill_null(False).alias(t) for t in MEM]+
        [pl.col('name').str.contains('ST|退').fill_null(True).alias('is_st')])
    x.write_parquet(dst,compression='zstd',compression_level=1)
    save(info,stats)
    return stats

def calendar():
    f=None
    for ix in ['sh000001','sh000905','sh000300','sh000852']:
        g=pl.read_csv(IDX/(ix+'.csv')).drop('index_code').rename({'candle_end_time':'date'}).with_columns(
            pl.col('date').str.slice(0,10).str.replace_all('-','').cast(pl.Int32)).filter(pl.col('date')<=END).sort('date')
        g=g.rename({k:ix+'_'+k for k in g.columns if k!='date'})
        if f is None: f=g
        else:
            assert f['date'].equals(g['date'])
            f=f.join(g,on='date',maintain_order='left')
    assert f['date'][-1]==END and f['date'].n_unique()==len(f)
    f.write_parquet(C/'indices.parquet')
    print('calendar',len(f),f['date'][0],f['date'][-1],flush=True)

if __name__=='__main__':
    calendar()
    for st in ['standard','audit']: (C/st).mkdir(exist_ok=True)
    ps=sorted(DAY.glob('*.csv'))
    assert len(ps)==5792
    extra=read_files([p for p in MIN.glob('*.csv') if not (DAY/p.name).exists()],True)
    print('extra',len(extra),extra['date'].min())
    assert extra['date'].min()>END
    os.environ['POLARS_MAX_THREADS']='2'
    total={'minute':len(extra)}
    with ProcessPoolExecutor(5) as pool:
        for i,s in enumerate(pool.map(batch,enumerate(batched(ps,48)),buffersize=9)):
            for k,v in s.items(): total[k]=max(total.get(k,0),v) if k.endswith('_max') else total.get(k,0)+v
            if i%5==0: print(i,total['daily'],flush=True)
    save(O/'normalization.json',total)
    print(total)
