from panel import axes,get
from base import *
import pandas as pd
import pyarrow.parquet as pq
def reconcile():
    dates,codes=axes()
    daily=pd.read_parquet(O/'daily.parquet')
    trades=pq.ParquetFile(O/'trades.parquet')
    results=[]
    assert trades.num_row_groups==daily.run.nunique()==48
    for k in range(trades.num_row_groups):
        df=trades.read_row_group(k).to_pandas()
        key=df.run.iloc[0]
        assert df.run.nunique()==1
        d=daily[daily.run==key]
        start=np.searchsorted(dates,d.date.iloc[0])
        end=start+len(d)
        i=np.searchsorted(d.date.to_numpy(),df.date.to_numpy())
        j=np.searchsorted(codes,df.code.to_numpy())
        side,q,p,adj=[df[c].to_numpy() for c in ['side','shares','price','hfq']]
        amt=p*q
        np.testing.assert_allclose(p,get('1435')[start:end][i,j])
        np.testing.assert_allclose(adj,get('hfq')[start:end][i,j])
        assert np.where(side>0,get('can_buy_1435')[start:end][i,j],get('can_sell_1435')[start:end][i,j]).all()
        fee=(np.maximum(5,amt*2.5e-4)+amt*(int(key.split('_')[-1])*1e-4+
             np.where(df.date>=20220429,1e-5,2e-5)+(side<0)*np.where(df.date>=20230828,5e-4,1e-3)))
        np.testing.assert_allclose(fee,df[['commission','stamp','transfer','slippage']].sum(axis=1),rtol=1e-12)
        cash=1e7-np.bincount(i,weights=amt*side+fee,minlength=len(d)).cumsum()
        stock=np.zeros((len(d),len(codes)))
        np.add.at(stock,(i,j),q*side/adj)
        np.cumsum(stock,axis=0,out=stock)
        assert stock.min()>-1e-6
        sold=side<0
        assert (i[sold]>0).all()
        assert (stock[i[sold]-1,j[sold]]+1e-6>=q[sold]/adj[sold]).all()
        marks=pd.DataFrame(get('close')[start:end]*get('hfq')[start:end]).ffill().to_numpy()
        mv=np.nansum(marks*stock,axis=1)
        error=np.max(np.abs((cash+mv)/1e7-d.nav.to_numpy()))
        results.append(dict(run=key,trades=len(df),max_nav_error=error,max_cash_error=abs(cash-d.cash).max(),
            max_value_error=abs(mv-d.mv).max()))
        assert error<1e-8,(key,error)
    r=pd.DataFrame(results)
    assert r.run.nunique()==48
    return r
if __name__=='__main__':
    r=reconcile()
    r.to_csv(O/'reconciliation.csv',index=False)
    print(r.sum(numeric_only=True),r.max(numeric_only=True))
