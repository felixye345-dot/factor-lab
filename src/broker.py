from base import *
from panel import axes,get
import pandas as pd
from functools import cache
CASH=10_000_000.
POOLS={'all':('universe_all_dyn',50),'zz500':('universe_zz500',30)}
def costs(day,side,value,bps):
    return (max(5.,value*.00025),value*(.001 if day<20230828 else .0005) if side<0 else 0.,
            value*(.00002 if day<20220429 else .00001), value*bps/10000.)
def sellable(held,new_today,can_sell):
    return max(0,held-new_today) if can_sell else 0
def target(order,held,n,buffer):
    if not buffer: return list(order[:n])
    chosen=[int(j) for j in order[:3*n] if j in held]
    retained=set(chosen)
    for j in order:
        if len(chosen)>=n: break
        if j not in retained: chosen.append(int(j))
    return chosen
@cache
def market(end):
    days,codes=axes()
    days=days[days<=end]
    m={k:get(k,end) for k in ['hfq','1435','close','can_buy_1435','can_sell_1435']}
    idx=pd.read_parquet(C/'indices.parquet').set_index('date').loc[days]
    return days,codes,m,idx
def sorted_orders(score,lo,hi):
    return [np.flatnonzero(np.isfinite(row))[np.argsort(-row[np.isfinite(row)],kind='stable')] for row in score[lo:hi]]
def simulate(days,codes,m,orders,lo,n,buffer,bps,record=True):
    # Units are raw shares divided by the cumulative adjustment multiplier.
    units,marks={},{}
    cash=CASH
    total_cost=0.
    log=[]
    daily=[]
    for t,order in enumerate(orders,lo):
        day=int(days[t])
        px=m['1435'][t]
        a=m['hfq'][t]
        close=m['close'][t]
        buy=m['can_buy_1435'][t]
        sell=m['can_sell_1435'][t]
        want=target(order,units,n,buffer)
        desired=set(want)
        for j in units:
            if px[j]>0: marks[j]=px[j]*a[j]
        before=cash+sum(q*marks[j] for j,q in units.items())
        budget=before/n
        blocked_buy=blocked_sell=0
        fees=[0.]*4
        notional=0.
        bought={}
        def fill(j,side,q):
            nonlocal cash,notional
            value=q*px[j]
            parts=costs(day,side,value,bps)
            debit=side*value+sum(parts)
            if side>0 and debit>cash+1e-7: return False
            cash-=debit
            notional+=value
            for b,cost in enumerate(parts): fees[b]+=cost
            units[j]=units.get(j,0.)+side*q/a[j]
            if side>0: bought[j]=bought.get(j,0.)+q
            if units[j]<1e-9:
                del units[j]
                marks.pop(j,None)
            else: marks[j]=a[j]*px[j]
            if record: log.append((day,codes[j],side,q,px[j],a[j],*parts))
            return True
        for j in list(units):
            if j in desired and buffer: continue
            if not sell[j]:
                if j not in desired: blocked_sell+=1
                continue
            shares=units[j]*a[j]
            free=sellable(shares,bought.get(j,0),sell[j])
            q=free if j not in desired else min(free,max(0.,(shares-budget/px[j])//100*100))
            if q>1e-7: fill(j,-1,q)
        for j in want:
            if buffer and j in units: continue
            if not buy[j]:
                blocked_buy+=1
                continue
            extra=(.00002 if day<20220429 else .00001)+bps/10000.
            affordable=min(cash/(1+extra+.00025),(cash-5)/(1+extra))
            q=min(budget/px[j]-units.get(j,0.)*a[j],affordable/px[j])//100*100
            if q>=100:
                if not fill(j,1,q): raise ArithmeticError('cash shortfall')
        assert cash>=-1e-6
        stale=0.
        for j,q in units.items():
            if close[j]>0: marks[j]=a[j]*close[j]
            else: stale+=q*marks[j]
        mv=sum(q*marks[j] for j,q in units.items())
        total_cost+=sum(fees)
        daily.append((day,cash,mv,(mv+cash)/CASH,(mv+cash+total_cost)/CASH,
                      notional/(2*before),*fees,len(units),blocked_buy,blocked_sell,stale))
    daily=pd.DataFrame(daily,columns='date cash mv nav gross turnover commission stamp transfer slippage holdings blocked_buy blocked_sell stale'.split())
    return daily,log
def risk(nav):
    a=np.r_[1.,nav]
    r=a[1:]/a[:-1]-1
    return (a[-1]-1,a[-1]**(252/len(r))-1,r.mean()/r.std(ddof=1)*np.sqrt(252) if r.std()>0 else 0.,
            (a/np.maximum.accumulate(a)-1).min(),r.std(ddof=1)*np.sqrt(252))
def summary(d,idx):
    res={}
    for k in ['nav','gross']:
        res.update({k+'_'+a:b for a,b in zip(['return','annual','sharpe','mdd','vol'],risk(d[k]))})
    for k in ['sh000905','sh000300','sh000852']:
        v=idx.loc[d.date,k+'_close'].to_numpy()
        d[k]=v/v[0]
        res[k]=v[-1]/v[0]-1
        res['excess_'+k]=res['nav_return']-res[k]
        res['gross_excess_'+k]=res['gross_return']-res[k]
    for k in ['commission','stamp','transfer','slippage','blocked_buy','blocked_sell']: res[k]=d[k].sum()
    res.update(turnover=d.turnover.mean(),stale_end=d.stale.iloc[-1],max_stale=d.stale.max(),days=len(d))
    return res
def run(score,split,pool,trial=False):
    start,end=SPLITS[split]
    days,codes,m,idx=market(end)
    lo=np.searchsorted(days,start)
    orders=sorted_orders(score,lo,len(days))
    for buf in ([True] if trial else [False,True]):
        for bps in ([10] if trial else [10,0,5,20]):
            d,log=simulate(days,codes,m,orders,lo,POOLS[pool][1],buf,bps,not trial)
            key=f'{split}_{pool}_{"buffer" if buf else "daily"}_{bps}'
            row=dict(run=key,split=split,pool=pool,mode='buffer' if buf else 'daily',bps=bps,**summary(d,idx))
            d['run']=key
            yield row,d,log
