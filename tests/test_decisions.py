from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import *
from factors import catalog
from panel import axes
from broker import simulate
import pandas as pd

def test_adjusted_units_and_suspended_stock():
    days=[20240102,20240103,20240104,20240105]
    prices=np.array([[10.],[np.nan],[5.],[5.]])
    m={'hfq':np.array([[1.],[np.nan],[2.],[2.]]),'close':prices,'1435':prices,
       'can_buy_1435':prices>0,'can_sell_1435':np.array([[1],[0],[0],[1]],bool)}
    d,t=simulate(days,['A'],m,[[0],[],[],[]],0,1,True,0)
    np.testing.assert_allclose(d.gross,1)
    assert d.stale.iloc[1]>0 and d.stale.iloc[-1]==0 and t[0][3]*2==t[-1][3]
    assert d.blocked_sell.sum()==2
def test_frozen_decisions():
    a=pd.read_csv(O/'all_candidates.csv')
    lock=json.loads((O/'locked.json').read_text())
    assert len(a)==len(list(catalog()))==a.seq.nunique()
    assert a.formula.notna().all() and a.reason.notna().all()
    chosen=a[a.reason=='selected']
    assert set(chosen.seq)==set(lock['ids']) and chosen.coverage.min()>=.70
    assert (np.sign(chosen.RankIC1)==chosen.sign).all()
    c=pd.read_csv(O/'correlations.csv',index_col=0).to_numpy()
    assert np.max(abs(c-np.eye(len(chosen))))<.7
    w=pd.read_csv(O/'weights.csv')
    assert w.date.max()==lock['freeze']<SPLITS['Holdout'][0]
    v=pd.read_csv(O/'validation.csv')
    assert (v.split=='Val').all() and lock['method']==v.loc[v.nav_sharpe.idxmax(),'method']
    for k in ('all','zz500'):
        signal=np.load(C/f'score_{k}.npy',mmap_mode='r')
        assert signal.shape==tuple(map(len,axes()))
    b=pd.read_csv(O/'backtest_summary.csv')
    assert b.run.nunique()==len(b)==48
    assert np.isfinite(b.select_dtypes('number')).all().all()
    assert (b.gross_return>=b.nav_return).all()
    np.testing.assert_allclose(b.gross_return-b.nav_return,b[['commission','stamp','transfer','slippage']].sum(axis=1)/1e7,atol=1e-11)


def test_real_signal_and_weights_are_causal():
    from factors import seed,transform
    from panel import get
    from select_model import causal_weights,daily_ic,rank,grouped,score
    spec=list(catalog())
    lock=json.loads((O/'locked.json').read_text())
    t=240
    sample=np.s_[:300,1100:1500]
    mask=get('universe_all_dyn')[sample]
    i,j=np.nonzero(mask)
    assert len(i)>20000
    def calc(scale):
        def read(k):
            x=get(k)[sample].copy()
            x[t+1:,::2]*=scale
            return x
        y=get('ret_1d_exec')[sample].copy()
        y[t-1:,::2]*=scale
        z,ic=[],[]
        for seq,sign in zip(lock['ids'],lock['signs']):
            _,_,_,k,op,w=spec[seq-1]
            v=transform(seed(k,read),op,w)[i,j].astype('f')*sign
            z.append(rank(grouped(i,v))-.5)
            ic.append(daily_ic(i,v,y[i,j],len(mask)))
        z=np.column_stack(z)
        weights=causal_weights(np.column_stack(ic))
        ok=np.isfinite(z).sum(1)>=7
        signal=score((np.nan_to_num(z),i,j,mask.shape,ok,None,None),weights)
        return signal,weights
    a,b=calc(1.)
    assert np.isfinite(a[:t]).any() and b[t].std()>0
    for scale in [.5,1.5]:
        x,y=calc(scale)
        np.testing.assert_array_equal(a[:t+1],x[:t+1])
        np.testing.assert_array_equal(b[:t+1],y[:t+1])
        assert not np.allclose(x[t+1:],a[t+1:],equal_nan=True)
