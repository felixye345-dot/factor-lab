from panel import FIELDS,whitelist,get,axes_dates
import numpy as np

PATH={'vol_path':'std(r)','skew_path':'skew(r)','downside':'rms(min(r,0))','draw_path':'min(p/cummax(p)-1)',
      'slope_path':'ols_slope(p)/0930','position':'(1430-min(p))/range(p)','path_range':'range(p)/0930',
      'efficiency':'(1430-0930)/sum(abs(diff(p)))'}
RATIOS={'morning':('1030','0930'),'afternoon':('1430','1030'),'late':('1430','1305'),
        'day':('1430','pre_close_t'),'from_open':('1430','open_t'),'gap':('open_t','pre_close_t'),
        'noon':('1305','1130'),'last30':('1430','1400'),'lag_ret':('close_lag1','pre_close_lag1'),
        'turn':('amount_lag1','circ_mv_lag1'),'float_share':('circ_mv_lag1','total_mv_lag1')}
FLOW_NAMES=['inst','large','small','mid']
EXTRA={'amplitude':'(high_lag1-low_lag1)/pre_close_lag1','size':'log(circ_mv_lag1)',
       'amihud':'abs(lag_ret)*1e8/amount_lag1','vol_ratio':'volume_lag1/mean20(volume_lag1)',
       'amount_spike':'amount_lag1/mean20(amount_lag1)','risk20':'std20(lag_ret)',
       'px_vol_corr':'corr20(lag_ret,volume_lag1)','relative':'lag_ret-delta_pct1(sh000905_close_lag1)',
       'beta':'cov60(lag_ret,index_ret)/var60(index_ret)'}
SEEDS={**RATIOS,**PATH,**EXTRA,**{k:f'({k}_buy_lag1-{k}_sell_lag1)*10000/amount_lag1' for k in FLOW_NAMES},
       **{f'mom{w}':f'delta_pct{w}(hfq_close_lag1)' for w in [5,10,20,60]}}
BASE=['morning','afternoon','late','day','from_open','gap','noon','last30','lag_ret','turn','float_share','amplitude','size','vol_path','position']
OPS=[(op,w) for w in [5,20,60] for op in ['mean','std','delta']]+[('zscore',20)]
def catalog():
    for k,v in SEEDS.items():
        if k in RATIOS: v='/'.join(v)+('' if k in ['turn','float_share'] else '-1')
        yield k,'seed',v,k,None,0
        if k in BASE:
            for op,w in OPS:
                yield f'{op}{w}_{k}','expression',f'ts_{op}({v},{w})',k,op,w
def shift(x,w):
    z=np.full_like(x,np.nan)
    z[w:]=x[:-w]
    return z
def div(a,b):
    with np.errstate(divide='ignore',invalid='ignore'):
        r=a/b
    return np.where(np.isfinite(r),r,np.nan)
def rolling_sum(x,w):
    s=np.cumsum(x,axis=0,dtype='d')
    s[w:]=s[w:]-s[:-w]
    return s
def moments(x,w,std=True):
    valid=np.isfinite(x)
    n=rolling_sum(valid,w)
    n[n<max(2,int(.8*w))]=np.nan
    a=np.where(valid,x,0.).astype('d',copy=False)
    m=rolling_sum(a,w)/n
    if not std: return m
    return m,np.sqrt(np.maximum(0,rolling_sum(a*a,w)/n-m*m))
def transform(x,op,w):
    if op is None: return x
    if op=='delta': return x-shift(x,w)
    if op=='mean': return moments(x,w,False)
    if op not in ['std','zscore']: raise ValueError(op)
    m,s=moments(x,w)
    return s if op=='std' else div(x-m,s)
def seed(k,read):
    if k not in SEEDS: raise ValueError(k)
    def f(key):
        whitelist([key])
        return read(key)
    def lag(key): return f(key+'_lag1')
    if k in PATH: return read(k)
    if k in RATIOS:
        a,b=RATIOS[k]
        return div(f(a),f(b))-(0 if k in ['turn','float_share'] else 1)
    if k in FLOW_NAMES: return div((lag(k+'_buy')-lag(k+'_sell'))*10000.,lag('amount'))
    if k=='size': return np.log(np.maximum(lag('circ_mv'),1.))
    if k=='amplitude': return div(lag('high')-lag('low'),lag('pre_close'))
    if k.startswith('mom'):
        a=lag('hfq_close')
        return div(a,shift(a,int(k[3:])))-1
    if k in ['vol_ratio','amount_spike']:
        a=lag('volume' if k=='vol_ratio' else 'amount')
        return div(a,moments(a,20,False))
    r=seed('lag_ret',read)
    if k=='amihud': return div(abs(r)*1e8,lag('amount'))
    if k=='risk20': return moments(r,20)[1]
    index=lag('sh000905_close')
    y=div(index,shift(index,1))-1
    if k=='relative': return r-y
    w=60 if k=='beta' else 20
    if k=='px_vol_corr': y=lag('volume')
    valid=np.isfinite(r)&np.isfinite(y)
    x=np.where(valid,r,np.nan).astype('d')
    y=np.where(valid,y,np.nan).astype('d')
    mx,sx=moments(x,w)
    my,sy=moments(y,w)
    return div(moments(x*y,w,False)-mx*my,sy*(sy if k=='beta' else sx))
def generate(end,ids=None):
    last=None
    for i,(name,family,formula,k,op,w) in enumerate(catalog(),1):
        if ids is not None and i not in ids: continue
        if last!=k:
            a=seed(k,lambda field:get(field,end))
            last=k
        yield i,name,family,formula,transform(a,op,w)
