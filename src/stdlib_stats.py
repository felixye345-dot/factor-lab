"""Performance and multiple-testing diagnostics, using daily arithmetic returns."""
import itertools
import math
from src.stdlib_math import (mean,std,skew_unbiased,kurtosis_raw_unbiased,norm_cdf,norm_ppf,average_ranks)

def sharpe(x):
    s=std(x)
    return mean(x)/s if s>0 else 0.

def deflated_sharpe_ratio(sr,skew,kurt,T,N,sr_std):
    if T<4 or N<1:
        raise ValueError((T,N))
    gamma=.5772156649015329
    threshold=sr_std*((1-gamma)*norm_ppf(1-1/N)+gamma*norm_ppf(1-1/(N*math.e))) if N>1 else 0.
    var=1-skew*sr+(kurt-1)*sr*sr/4
    return norm_cdf((sr-threshold)*math.sqrt((T-1)/var))

def cscv_pbo(series,S=10):
    n=len(series[0])
    if n<S*2 or S%2 or len(series)<2 or any(len(x)!=n for x in series):
        raise ValueError('CSCV dimensions')
    cuts=[i*n//S for i in range(S+1)]
    stats=[]
    for x in series:
        chunks=[x[a:b] for a,b in zip(cuts,cuts[1:])]
        stats.append([(sum(v),math.sumprod(v,v)) for v in chunks])
    def score(ss,ids):
        k=sum(cuts[i+1]-cuts[i] for i in ids)
        m=sum(ss[i][0] for i in ids)/k
        var=(sum(ss[i][1] for i in ids)-k*m*m)/(k-1)
        return m/math.sqrt(var) if var>0 else 0.
    probs=[]
    for train in itertools.combinations(range(S),S//2):
        test=sorted(set(range(S))-set(train))
        ins=[score(ss,train) for ss in stats]
        outs=[score(ss,test) for ss in stats]
        ranks=average_ranks(outs)
        best=max(ins)
        probs.append(mean([float(r/(len(series)+1)<=.5) for v,r in zip(ins,ranks) if v==best]))
    return dict(S=S,splits=len(probs),pbo=mean(probs))

def diagnostic(names,series,configs):
    scores=list(map(sharpe,series))
    i=scores.index(max(scores))
    x=series[i]
    n=len(scores)
    args=scores[i],skew_unbiased(x),kurtosis_raw_unbiased(x),len(x)
    return dict(best=names[i],T=len(x),N=n,validation_configs=configs,N_adjusted=n+configs,
                daily_sr=args[0],skew=args[1],raw_kurtosis=args[2],sr_std=std(scores),
                dsr=deflated_sharpe_ratio(*args,n,std(scores)),
                dsr_adjusted=deflated_sharpe_ratio(*args,n+configs,std(scores)),**cscv_pbo(series))

def multiple(r,hist,configs):
    names,spreads,longs=[],[],[]
    for name,seq in zip(r.names,hist):
        hi=[x[4] if math.isfinite(x[4]) else 0. for x in seq[:-2]]
        lo=[x[5] if math.isfinite(x[5]) else 0. for x in seq[:-2]]
        names.extend([name+' high',name+' low'])
        spreads.extend([[a-b for a,b in zip(hi,lo)],[b-a for a,b in zip(hi,lo)]])
        longs.extend([hi,lo])
    return dict(N_total=len(hist),mirror=diagnostic(names,spreads,configs),
                long_excess=diagnostic(names,longs,configs))

def perf(returns,benchmark,turnovers):
    nav,peak,dd=1.,1.,0.
    for v in returns:
        nav*=1+v
        peak=max(nav,peak)
        dd=min(dd,nav/peak-1)
    ann=nav**(252/len(returns))-1
    bench=math.prod(1+v for v in benchmark)-1
    active=[x-y for x,y in zip(returns,benchmark,strict=True)]
    return dict(cumulative=nav-1,annual=ann,vol=std(returns)*math.sqrt(252),
                sharpe=sharpe(returns)*math.sqrt(252),max_dd=dd,calmar=ann/-dd if dd else None,
                turnover=mean(turnovers),benchmark=bench,excess=nav-1-bench,ir=sharpe(active)*math.sqrt(252))