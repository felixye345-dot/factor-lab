import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import *
import pytest
from normalize import read_files,adjust
from align import limits,WHITE,build,IND
from panel import whitelist,intraday,get,axes,MASKS
from factors import seed,transform,catalog
from select_model import causal_weights
from broker import simulate,costs,sellable,target
from reconcile import reconcile

def test_5min_anomaly_files():
    for code,n in [('sz002245',3910),('sz002397',3833)]:
        f=read_files([MIN/(code+'.csv')],True)
        assert len(f)==n and f.columns[2:]==BARS and f['date'].is_sorted()
        assert f['date'].min()>=20100104 and f['date'].max()==20260205
def test_whitelist_isolation():
    labels=set(pl.read_parquet_schema(C/'labels.parquet'))-set(KEY)
    fields=set(pl.read_parquet_schema(C/'features_1430.parquet'))-set(KEY)-set(MASKS)
    assert fields==WHITE and not fields&labels
    assert len(VISIBLE)==43 and VISIBLE[-1]=='1430'
    for k in labels|set(BARS[43:])|{'hfq_1435','high','low','close','volume','amount','inst_buy','sh000905_close','predicted_return','theoretical_return','impact_rate','report_date'}:
        with pytest.raises(ValueError): whitelist([k])
    with pytest.raises(ValueError): seed('ret_1d_exec',lambda k:None)
    with pytest.raises(ValueError): transform(None,'eval',1)

def test_prefix_invariance():
    # Full production factor library on a real panel spanning a split.
    cut=185
    def read(k): return get(k)[:245,1200:1264]
    for name,_,_,k,op,w in catalog():
        full=transform(seed(k,read),op,w)
        short=transform(seed(k,lambda f:read(f)[:cut]),op,w)
        np.testing.assert_array_equal(full[:cut],short,err_msg=name)
    ic=np.random.default_rng(2).normal(size=(245,8))
    np.testing.assert_array_equal(causal_weights(ic)[:cut],causal_weights(ic[:cut]))

def test_future_perturbation():
    raw=pl.read_parquet(C/'standard/000.parquet').filter(pl.col('code')=='bj920000')
    idx=pl.read_parquet(C/'indices.parquet').with_row_index('i').with_columns(pl.col('i').cast(pl.Int32),pl.lit(0.).alias('p10'))
    idx=idx.select('date','i','p10',*[pl.col(k).shift().alias(k+'_lag1') for k in IND])
    assert len(raw)>20
    cut=raw['date'][len(raw)//2]
    fields=['open','close','high','low','pre_close','volume']+BARS
    def calc(d):
        a=adjust(d).with_columns(*[(pl.col(k)*pl.col('hfq')).alias('hfq_'+k) for k in fields if k!='volume'])
        f,y,_=build(a,idx)
        return f.filter(pl.col('date')<=cut),y
    a,_=calc(raw)
    for scale in [.5,1.5]:
        perturbed=raw.with_columns(*[pl.when(pl.col('date')>cut if k not in BARS[43:] else pl.col('date')>=cut)
                .then(pl.col(k)*scale).otherwise(pl.col(k)).alias(k) for k in fields])
        b,_=calc(perturbed)
        assert a.equals(b)
        for k,x in intraday(a.select(VISIBLE).to_numpy()).items():
            np.testing.assert_array_equal(x,intraday(b.select(VISIBLE).to_numpy())[k])
        ic=np.random.default_rng(123).normal(size=(260,5))
        w=causal_weights(ic)
        ic[178:]*=scale
        np.testing.assert_array_equal(w[:180],causal_weights(ic)[:180])
def test_hfq_continuity():
    x=adjust(read_files([DAY/'sz000001.csv'],False))
    p=x['close'].to_numpy()
    pre=x['pre_close'].to_numpy()[1:]
    a=p*x['hfq'].to_numpy()
    m=(p[:-1]/pre>1.4)&(np.abs(p[1:]/pre-1)<.12)
    assert m.any()
    np.testing.assert_allclose((a[1:]/a[:-1])[m],(p[1:]/pre)[m],rtol=1e-12)
    assert ((p[1:]/p[:-1])[m]<.8).any()
def test_t1_and_limit_rules():
    assert sellable(1500,1000,True)==500 and sellable(1000,1000,True)==0
    assert sellable(1000,0,False)==0
    dates=[20200821,20200824,20200825,20200826,20200827,20200828,20200831]
    sample=pl.DataFrame(dict(code=['sz300001']*2+['sh600000','sh688001','bj920000','sh600001','sh600002'],
        date=dates,is_st=[False,False,True,True,False,False,False],pre_close=[10.]*6+[10.05],
        volume=[100]*5+[0,100],**{'1435':[11.,8.,10.5,12.,7.,10.,11.06],'1430':[10.]*7}))
    s=limits(sample)
    assert s['up'].to_list()==[11.,12.,10.5,12.,13.,11.,11.06]
    assert s['can_buy_1435'].to_list()==[False,True,False,False,True,False,False]
    assert s['can_sell_1435'].to_list()==[True,False,True,True,False,False,True]
    for date,stamp,transfer in [(20150731,100,2),(20150801,100,2),(20220428,100,2),(20220429,100,1),(20230827,100,1),(20230828,50,1)]:
        np.testing.assert_allclose(costs(date,-1,100000,10),[25,stamp,transfer,100])
        assert costs(date,1,1000,0)[0:2]==(5.,0.)
    a=np.ones((5,1))
    m={'hfq':a,'close':a*10,'1435':a*10,'can_buy_1435':np.array([[0],[1],[1],[0],[1]],bool),
       'can_sell_1435':np.array([[1],[1],[0],[0],[1]],bool)}
    days=np.array(dates[:5])
    d,log=simulate(days,['A'],m,[[0],[0],[],[],[]],0,1,True,10)
    assert d.holdings.tolist()==[0,1,1,1,0] and len(log)==2
    assert abs(d.cash.iloc[-1]+sum(sum(t[6:]) for t in log)-1e7)<1e-6
    assert target([1,0,2],{0:1},1,True)==[0]
def test_market_calendar():
    dates,codes=axes()
    assert ((dates>20211215)&(dates<20220101)).sum()>=10
    assert ((dates>20231215)&(dates<20240101)).sum()>=10
    for h in [1,5]:
        ret=get(f'ret_{h}d_exec')
        a=get('hfq')
        y=get('1430')[h:,:300]*a[h:,:300]/(get('1435')[:-h,:300]*a[:-h,:300])-1
        valid=np.isfinite(ret[:-h,:300])
        assert valid.sum()>10000 and not np.isfinite(ret[-h:]).any()
        np.testing.assert_allclose(y[valid],ret[:-h,:300][valid],atol=1e-7)
        assert not np.isfinite(ret[:-h,:300][~np.isfinite(a[h:,:300])]).any()
def test_pnl_reconciliation():
    r=reconcile()
    assert r.max_nav_error.max()<1e-8
