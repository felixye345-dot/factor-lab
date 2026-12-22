"""Factor expressions consume only the EOD columns. No forward labels here."""
import math
from src.stdlib_math import NA,safe_div,safe_log,ts_delta

def moments(x,w):
    # Rebase sums at fixed intervals to bound cancellation without using future rows.
    a,b,n=0.,0.,0
    m,s=[NA]*len(x),[NA]*len(x)
    for i,v in enumerate(x):
        if math.isfinite(v):
            a+=v
            b+=v*v
            n+=1
        if i>=w:
            u=x[i-w]
            if math.isfinite(u):
                a-=u
                b-=u*u
                n-=1
        if n==w:
            if i%128==0:
                r=x[i+1-w:i+1]
                a,b=sum(r),math.sumprod(r,r)
            m[i]=a/w
            d=b-a*a/w
            s[i]=math.sqrt(d/(w-1)) if d>1e-12*abs(b) else 0.
    return m,s

def diff(a,b):
    return [x-y for x,y in zip(a,b)]

def ratio(a,b):
    return [safe_div(x,y) for x,y in zip(a,b)]

def ret(a,w):
    return [safe_div(x,a[i-w])-1 if i>=w else NA for i,x in enumerate(a)]

def joint(x,y,w):
    mx,sx=moments(x,w)
    my,sy=moments(y,w)
    xy=moments([a*b for a,b in zip(x,y)],w)[0]
    cov=[(c-a*b)*w/(w-1) for a,b,c in zip(mx,my,xy)]
    return cov,sx,sy

def factors(r,idx):
    c,o,h,l,vol,amt,mv=[r[k] for k in ('close','open','high','low','volume','amount','circ_mv')]
    prices=[p*a for p,a in zip(c,r['hfq'])]
    index=[idx[d] for d in r['day']]
    data={}
    families={}
    def add(f,name,x):
        data[name]=x
        families[name]=f
    for w in (1,3,5,10,20,60):
        add('return','ret_'+str(w),ret(prices,w))
    add('return','mom_20_5',[safe_div(a+1,b+1)-1 for a,b in zip(data['ret_20'],data['ret_5'])])
    rng=diff(h,l)
    add('candle','overnight_ret',diff(ratio(o,r['pre_close']),[1]*len(c)))
    add('candle','intraday_ret',ratio(diff(c,o),o))
    add('candle','close_pos',ratio(diff(c,l),rng))
    add('candle','upper_shadow',ratio(diff(h,list(map(max,c,o))),rng))
    add('candle','lower_shadow',ratio(diff(list(map(min,c,o)),l),rng))
    add('candle','body_ratio',ratio(list(map(abs,diff(c,o))),rng))
    add('candle','amplitude',ratio(rng,r['pre_close']))
    x=data['ret_1']
    for w in (5,20,60):
        add('risk','vol_'+str(w),moments(x,w)[1])
    add('risk','parkinson_20',[math.sqrt(max(v,0)/(4*math.log(2))) for v in moments([safe_log(t)**2 for t in ratio(h,l)],20)[0]])
    add('risk','downside_vol_20',[math.sqrt(max(v,0)) for v in moments([min(t,0)**2 for t in x],20)[0]])
    def drawdown(z):
        peak=z[0]
        dd=0.
        for v in z:
            if v>peak:
                peak=v
            elif peak>0:
                dd=min(dd,v/peak-1)
        return dd
    add('risk','max_dd_20',[drawdown(prices[i-19:i+1]) if i>=19 else NA for i in range(len(c))])
    add('liquidity','turnover_proxy',ratio(amt,mv))
    add('liquidity','amihud_20',moments(ratio([abs(v)*1e8 for v in x],amt),20)[0])
    add('liquidity','vol_ratio_5_20',ratio(moments(vol,5)[0],moments(vol,20)[0]))
    ma,sa=moments(amt,20)
    add('liquidity','amt_zscore_20',ratio(diff(amt,ma),sa))
    for w in (10,20):
        cov,sx,sy=joint(prices,vol,w)
        add('liquidity','pv_corr_'+str(w),[safe_div(v,a*b) for v,a,b in zip(cov,sx,sy)])
    add('liquidity','log_circ_mv',list(map(safe_log,mv)))
    add('liquidity','log_amount_20',list(map(safe_log,ma)))
    for name in ('inst','large','mid','retail'):
        flow=ratio([v*10000 for v in diff(r[name+'_buy'],r[name+'_sell'])],amt)
        add('flow',name+'_net',flow)
        for w in (5,20):
            add('flow',name+'_net_'+str(w),moments(flow,w)[0])
    for w in (5,20):
        add('relative','excess_ret_'+str(w),diff(data['ret_'+str(w)],ret(index,w)))
    for w in (60,20):
        cov,sx,sy=joint(x,ret(index,1),w)
        if w==60:
            add('relative','beta_60',[safe_div(v,b*b) for v,b in zip(cov,sy)])
        else:
            add('relative','idio_vol_20',[math.sqrt(max(a*a-safe_div(v,b)**2,0)) for v,a,b in zip(cov,sx,sy)])
    # 24 inputs x 4 operators. Use 10-day means to avoid duplicating flow seeds.
    for name in ('ret_1 ret_5 ret_20 mom_20_5 overnight_ret intraday_ret close_pos amplitude '
                 'vol_5 vol_20 downside_vol_20 max_dd_20 turnover_proxy amihud_20 vol_ratio_5_20 pv_corr_10 '
                 'inst_net large_net mid_net retail_net excess_ret_5 excess_ret_20 beta_60 idio_vol_20').split():
        z=data[name]
        m,s=moments(z,10)
        for op,v in [('mean',m),('std',s),('delta',ts_delta(z,10)),('zscore',ratio(diff(z,m),s))]:
            add(families[name],f'ts_{op}({name},10)',v)
    for a,b,op in [('overnight_ret','intraday_ret','-'),('upper_shadow','lower_shadow','-'),
                   ('inst_net','retail_net','-'),('vol_5','vol_60','/'),('ret_20','vol_20','/'),
                   ('excess_ret_20','idio_vol_20','/'),('turnover_proxy','amplitude','/')]:
        add(families[a],a+op+b,(diff if op=='-' else ratio)(data[a],data[b]))
    return data,families