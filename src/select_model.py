from mine import *
from broker import run,POOLS
from itertools import combinations
from scipy.stats import rankdata
from functools import lru_cache
from panel import axes

def select():
    tab=pd.read_csv(O/'all_candidates.csv').set_index('seq')
    tab['reason']='capacity'
    tab['max_corr']=np.nan
    tab['priority']=tab.RankICIR1.abs()
    keep=[]
    _,_,i,j,d=train_data()
    corr=np.eye(10)
    for seq,row in tab.sort_values('priority',ascending=False,kind='stable').iterrows():
        if row.coverage<.7: tab.loc[seq,'reason']='coverage'; continue
        if row.stable_years<6 or abs(row.RankIC_t1)<3: tab.loc[seq,'reason']='stability'; continue
        if len(keep)>=10: continue
        if keep:
            f=pl.DataFrame({'d':i,'x':np.load(WORK/f'{seq}.npy')*int(row.sign),
                **{str(k):np.load(WORK/f'{k}.npy')*int(tab.loc[k,'sign']) for k in keep}},nan_to_null=True)
            rs=f.group_by('d').agg(*[pl.corr('x',str(k),method='spearman').alias(str(k)) for k in keep]).drop('d').to_numpy()
            v=np.nanmean(rs,axis=0,dtype='d')
            tab.loc[seq,'max_corr']=abs(v).max()
            if abs(v).max()>=.70: tab.loc[seq,'reason']='redundant'; continue
            corr[len(keep),:len(keep)]=corr[:len(keep),len(keep)]=v
        keep.append(seq)
        tab.loc[seq,'reason']='selected'
        print('selected',seq,row['name'],flush=True)
    tab.to_csv(O/'all_candidates.csv')
    selected=tab.loc[keep]
    selected.to_csv(O/'selected_factors.csv')
    pd.DataFrame(corr[:len(keep),:len(keep)],index=selected.name,columns=selected.name).to_csv(O/'correlations.csv')
    return selected

def pbo(tab):
    # Include both polarities to avoid pre-selecting the direction using the OOS slices.
    a=np.column_stack([np.load(WORK/f'spread{k}.npy') for k in tab.seq])
    valid=np.isfinite(a).all(axis=1)
    a=a[valid]
    a=np.c_[a,-a]
    pieces=np.array_split(a,10)
    logits=[]
    for ix in combinations(range(10),5):
        def sr(inside):
            x=np.concatenate([p for i,p in enumerate(pieces) if (i in ix)==inside])
            return x.mean(0)/x.std(0,ddof=1)
        train,test=sr(True),sr(False)
        q=rankdata(test)[np.argmax(train)]/(a.shape[1]+1)
        logits.append(np.log(q/(1-q)))
    np.savetxt(O/'pbo_logits.csv',logits,header='logit',comments='')
    return dict(N_total=len(tab),S=10,samples=len(a),paths=len(logits),PBO=float(np.mean(np.array(logits)<=0)),
        sigma_sr=float((a.mean(0)/a.std(0,ddof=1)).std(ddof=1)))

def daily_ic(i,x,y,n):
    f=pl.DataFrame({'d':i,'x':x,'y':y},nan_to_null=True)
    z=f.group_by('d').agg(pl.corr('x','y',method='spearman').alias('ic'))
    out=np.full(n,np.nan)
    out[z['d'].to_numpy()]=z['ic'].to_numpy()
    return out
def causal_weights(ic,w=120,h=1):
    z=pd.DataFrame(ic).shift(h+1).rolling(w,min_periods=w//2)
    weights=(z.mean()/z.std()).clip(lower=0).to_numpy()
    weights=np.nan_to_num(weights,nan=0.,posinf=0.)
    weights[weights.sum(1)==0]=1.
    return weights/weights.sum(1,keepdims=True)
def inputs(selected,end,pool,with_ic):
    mask=get(POOLS[pool][0],end)
    i,j=(x.astype('i') for x in np.nonzero(mask))
    z=np.empty((len(i),len(selected)),dtype='f')
    if with_ic:
        y=get('ret_1d_exec',end)[i,j]
        y[i>=len(mask)-1]=np.nan
        ic=np.empty((len(mask),len(selected)))
    else: y=ic=None
    for seq,_,_,_,v in generate(end,selected.index):
        k=selected.index.get_loc(seq)
        x=v[i,j].astype('f')*int(selected.loc[seq,'sign'])
        z[:,k]=rank(grouped(i,x))-.5
        if with_ic: ic[:,k]=daily_ic(i,x,y,len(mask))
    usable=(np.isfinite(z).sum(1)>=len(selected)*.7)&(get('1430',end)[i,j]>0)
    z[~np.isfinite(z)]=0.
    return z,i,j,mask.shape,usable,ic,y
def score(data,weights):
    z,i,j,shape,ok,_,_=data
    values=np.zeros(len(i),dtype='d')
    for k in range(z.shape[1]): values+=z[:,k]*weights[i,k]
    out=np.full(shape,np.nan,dtype='f')
    out[i[ok],j[ok]]=values[ok]
    return out
def fit(selected):
    end=SPLITS['Val'][1]
    data=inputs(selected,end,'all',True)
    z,i,j,shape,ok,ic,y=data
    dates=axes_dates()[:shape[0]]
    use=ok&(dates[i]>=20140101)&(i<np.searchsorted(dates,TRAIN))&np.isfinite(y)
    X=z[use].astype('d')
    Y=y[use].astype('d')
    ridge=np.linalg.solve(X.T@X+len(X)*.01*np.eye(X.shape[1]),X.T@(Y-Y.mean()))
    ridge/=np.abs(ridge).sum()
    methods={'equal':np.ones(ic.shape)/len(selected),'icir120':causal_weights(ic),
             'icir240':causal_weights(ic,240),'ridge':np.tile(ridge,(len(ic),1))}
    trials=[]
    for method,w in methods.items():
        row,_,_=next(run(score(data,w),'Val','all',True))
        trials.append(dict(method=method,**row))
        print(method,row['nav_sharpe'],flush=True)
    best=max(trials,key=lambda r:r['nav_sharpe'])['method']
    pd.DataFrame(trials).to_csv(O/'validation.csv',index=False)
    weights=methods[best]
    pd.DataFrame(weights,index=dates,columns=selected.name).to_csv(O/'weights.csv',index_label='date')
    save(O/'locked.json',dict(method=best,freeze=int(dates[-1]),ids=selected.index.tolist(),
        signs=selected.sign.tolist(),weights=weights[-1].tolist(),ridge=ridge.tolist(),
        selection='Val net Sharpe, all buffer 10bps',buffer_multiple=3,top=[50,30],ridge_penalty=.01))
if __name__=='__main__':
    assert not (O/'locked.json').exists(),'model already locked'
    selected=select()
    save(O/'multiple.json',pbo(pd.read_csv(O/'all_candidates.csv')))
    fit(selected)
