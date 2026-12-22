from select_model import inputs,score
from broker import *
from scipy.stats import skew,kurtosis,norm
import pyarrow as pa
import pyarrow.parquet as pq

def dsr(r,multiple):
    n=multiple['N_total']
    sr=r.mean()/r.std(ddof=1)
    sk=skew(r,bias=False)
    ku=kurtosis(r,fisher=False,bias=False)
    sr0=multiple['sigma_sr']*((1-np.euler_gamma)*norm.ppf(1-1/n)+np.euler_gamma*norm.ppf(1-1/(n*np.e)))
    prob=norm.cdf((sr-sr0)*np.sqrt(len(r)-1)/np.sqrt(1-sk*sr+(ku-1)*sr*sr/4))
    return dict(DSR=prob,skew=sk,kurtosis=ku,daily_sr=sr,null_sr=sr0)
def quantiles(signal,split,pool):
    a,b=SPLITS[split]
    days,_=axes()
    lo,hi=np.searchsorted(days,[a,b+1])
    s=signal[lo:hi-1]
    i,j=np.where(np.isfinite(s))
    f=pl.DataFrame(dict(date=days[lo:hi-1][i],x=s[i,j],y=get('ret_1d_exec',b)[lo:hi-1][i,j]),nan_to_null=True)
    g=f.with_columns((((pl.col('x').rank().over('date')-.5)/pl.len().over('date')*5).floor()+1).cast(pl.Int32).alias('q'))
    q=g.group_by('date','q').agg(pl.col('y').mean()).to_pandas().pivot(index='date',columns='q',values='y')
    q.columns=[f'Q{k}' for k in q.columns]
    q['spread']=q.Q5-q.Q1
    q['split']=split
    q['pool']=pool
    return q.reset_index()
def signals(pool):
    lock=json.loads((O/'locked.json').read_text())
    selected=pd.read_csv(O/'selected_factors.csv',index_col='seq')
    assert selected.index.tolist()==lock['ids'] and selected.sign.tolist()==lock['signs']
    dates=axes()[0]
    w=pd.read_csv(O/'weights.csv',index_col='date')
    assert w.columns.tolist()==selected.name.tolist() and w.index[-1]==lock['freeze']
    weights=w.reindex(dates,method='ffill').to_numpy()
    np.testing.assert_allclose(weights[-1],lock['weights'],atol=1e-12)
    return score(inputs(selected,END,pool,False),weights)
def main():
    rows,curves,layers=[],[],[]
    multiple=json.loads((O/'multiple.json').read_text())
    for pool in POOLS:
        path=C/f'score_{pool}.npy'
        if not path.exists(): np.save(path,signals(pool))
        signal=np.load(path,mmap_mode='r')
        for split in SPLITS:
            layers.append(quantiles(signal,split,pool))
            for row,d,log in run(signal,split,pool):
                row.update(dsr(np.diff(np.r_[1.,d.nav])/np.r_[1.,d.nav.to_numpy()[:-1]],multiple))
                rows.append(row)
                curves.append(d)
                f=pd.DataFrame.from_records(log,columns='date code side shares price hfq commission stamp transfer slippage'.split())
                f['run']=row['run']
                f.to_parquet(C/(row['run']+'.parquet'),index=False)
                print(row['run'],len(f),flush=True)
    pd.DataFrame(rows).to_csv(O/'backtest_summary.csv',index=False)
    pd.concat(curves).to_parquet(O/'daily.parquet',index=False)
    pd.concat(layers).to_csv(O/'quantiles.csv',index=False)
    with pq.ParquetWriter(O/'trades.parquet',pq.read_schema(C/(rows[0]['run']+'.parquet')),compression='zstd') as writer:
        for row in rows: writer.write_table(pq.read_table(C/(row['run']+'.parquet')))
if __name__=='__main__': main()
