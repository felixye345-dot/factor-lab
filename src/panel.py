"""Day-major memory maps. EOD and labels have separate files and builders."""
import math
import mmap
import struct
import time
from decimal import Decimal
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from src.stdlib_io import (CACHE,RAW,WORKERS,load,dump,validate,commit,raw_fp,stock,filehash,digest)
from src.stdlib_math import NA,round_half_up_2
from src.features import factors

PANEL=CACHE/'panel'
BAR=struct.Struct('<ddddBB')
LABEL=struct.Struct('<ddBB')

def panel_fp():
    return dict(raw_fp(),upstream=filehash(RAW/'manifest.json'),
                builder=digest([filehash(Path(__file__).with_name(x+'.py')) for x in ('features','panel','stdlib_math')]))

def bounds(code,date,st,pre):
    pct=30 if code.startswith('bj') else 20 if code.startswith('sh688') or (
        code.startswith('sz30') and date>='2020-08-24') else 5 if st else 10
    # Input prices are stated in cents. Integer numerators avoid binary half-cent drift.
    price=Decimal(str(pre))
    return tuple(round_half_up_2(price*p/100) for p in (100+pct,100-pct))

def tradable(code,date,st,pre,o,vol):
    if not (o>0 and vol>0 and pre>0):
        return False,False
    up,dn=bounds(code,date,st,pre)
    return o<up-1e-4,o>dn+1e-4

def targets(d,opens):
    a=opens.get(d+1,NA)
    return tuple(opens.get(d+h+1,NA)/a-1 if a>0 else NA for h in (1,5))

def mapfile(p,write=False):
    with p.open('r+b' if write else 'rb') as f:
        return mmap.mmap(f.fileno(),0,access=mmap.ACCESS_WRITE if write else mmap.ACCESS_READ)

def init_worker(n,days,idx,nf):
    global N,D,I,F,fac,bar,lab
    N,D,I=n,days,idx
    F=struct.Struct('<'+str(nf)+'f')
    fac,bar,lab=[mapfile(PANEL/k,True) for k in ('factors.bin','eod.bin','labels.bin')]

def build_one(pair):
    sid,code=pair
    r=stock(code)
    values,_=factors(r,I)
    opens={d:o*a for d,o,a in zip(r['day'],r['open'],r['hfq']) if o>0}
    flags={d:tradable(code,D[d],st,p,o,v) for d,st,p,o,v in zip(r['day'],r['st'],r['pre_close'],r['open'],r['volume'])}
    for i,(d,row) in enumerate(zip(r['day'],zip(*values.values(),strict=True),strict=True)):
        offset=d*N+sid
        F.pack_into(fac,offset*F.size,*row)
        live=r['volume'][i]>0 and r['amount'][i]>0
        eligible=live and not r['st'][i] and not r['exit'][i] and r['age'][i]>=60
        BAR.pack_into(bar,offset*BAR.size,r['open'][i],r['close'][i],r['ratio'][i],
                      r['amount'][i] if live else 0.,eligible,eligible and bool(r['member'][i]&4))
        LABEL.pack_into(lab,offset*LABEL.size,*targets(d,opens),*flags.get(d+1,(False,False)))
        # First day after a suspension still has a valid open for selling existing positions.
        if d and d-1 not in flags:
            LABEL.pack_into(lab,(offset-N)*LABEL.size,NA,NA,*flags[d])

def build():
    t=time.time()
    validate(RAW,raw_fp())
    fp=panel_fp()
    meta=load(RAW/'meta.json')
    codes,days=meta['codes'],meta['days']
    idx=[meta['index']['sh000905'][d][3] for d in days]
    _,families=factors(stock(codes[0]),idx)
    PANEL.mkdir(exist_ok=True)
    dump(PANEL/'families.json',families)
    n=len(codes)
    for k,size in [('factors',len(families)*4),('eod',BAR.size),('labels',LABEL.size)]:
        with (PANEL/(k+'.bin')).open('wb') as f:
            f.seek(size*n*len(days)-1)
            f.write(bytes(1))
    with ProcessPoolExecutor(WORKERS,initializer=init_worker,initargs=(n,days,idx,len(families))) as ex:
        for j,_ in enumerate(ex.map(build_one,enumerate(codes),chunksize=4)):
            if j%400==0:
                print('features',len(families),j,time.time()-t,flush=True)
    assert fp==panel_fp()
    commit(PANEL,fp)
    print('panel complete',time.time()-t,flush=True)

if __name__=='__main__':
    build()