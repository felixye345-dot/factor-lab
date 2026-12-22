"""Independent raw CSV price extraction and ledger replay. No engine calls."""
import csv
import math
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from src.stdlib_io import (CACHE,RAW,OUT,STOCK,WORKERS,commit,validate,fingerprint,load,table,
                           digest,filehash,raw_fp)
from src.panel import mapfile

PRICES=CACHE/'replay'
QUOTE=struct.Struct('<ddd')
INITIAL=10000000.

def price_fp():
    return dict(fingerprint(dict(date_hash=digest(load(RAW/'meta.json')['days']),
                                 code_hash=digest(load(RAW/'meta.json')['codes']))),
                source=filehash(Path(__file__)))

def setup(days):
    global dates
    dates={date:i for i,date in enumerate(days)}

def quotes(code):
    data=bytearray(len(dates)*QUOTE.size)
    with (STOCK/(code+'.csv')).open(encoding='gb18030',newline='') as f:
        next(f)
        reader=csv.DictReader(f)
        for row in reader:
            date=row['交易日期']
            if date in dates and row['收盘价']:
                QUOTE.pack_into(data,dates[date]*QUOTE.size,float(row['开盘价'] or 0),
                                float(row['收盘价']),float(row['前收盘价'] or 0))
    return data

def build_prices():
    t=time.time()
    validate(RAW,raw_fp())
    fp=price_fp()
    PRICES.mkdir(exist_ok=True)
    m=load(RAW/'meta.json')
    with (PRICES/'prices.bin').open('wb') as f, ProcessPoolExecutor(10,initializer=setup,initargs=(m['days'],)) as ex:
        for i,data in enumerate(ex.map(quotes,m['codes'],chunksize=5,buffersize=40)):
            f.write(data)
            if i%1000==0:
                print('raw prices',i,time.time()-t,flush=True)
    assert fp==price_fp()
    commit(PRICES,fp)
    print('price audit complete',time.time()-t,flush=True)

def init_replay():
    global prices,code_id,day_id
    prices=mapfile(PRICES/'prices.bin')
    m=load(RAW/'meta.json')
    code_id={k:i for i,k in enumerate(m['codes'])}
    day_id={k:i for i,k in enumerate(m['days'])}

def replay(name):
    qty={}
    marks={}
    bought={}
    cash=INITIAL
    cash_err=nav_err=0.
    star=nonint=fills=actions=days=0
    with (OUT/f'trades_{name}.csv').open(newline='') as tf,(OUT/f'nav_{name}.csv').open(newline='') as nf:
        trades=csv.reader(tf)
        next(trades)
        event=next(trades,None)
        for state in csv.DictReader(nf):
            date=state['date']
            d=day_id[date]
            def quote(i):
                return QUOTE.unpack_from(prices,(i*len(day_id)+d)*QUOTE.size)
            while event and event[0]==date:
                _,code,side,units,*amounts=event
                symbol=code_id[code]
                op,close,pre=quote(symbol)
                price,comm,trans,tax,slip,ratio,rem=map(float,amounts)
                nonint+=int(not units.isdecimal())
                n=int(units)
                assert type(n) is int
                if side=='A':
                    old=qty[symbol]
                    assert math.isclose(pre,price,abs_tol=1e-8)
                    assert math.isclose(marks[symbol]/pre,ratio,rel_tol=1e-12)
                    assert n==math.floor(old*ratio)
                    assert abs(old*marks[symbol]-n*pre-rem)<1e-6
                    if n:
                        qty[symbol]=n
                    else:
                        del qty[symbol]
                    cash+=rem
                    actions+=1
                else:
                    assert op==price and price>0 and n>0
                    value=n*price
                    cash-=comm+trans+tax+slip
                    if side=='B':
                        star+=int(code.startswith('sh688') and n<200)
                        assert n%100==0 and symbol not in qty
                        cash-=value
                        bought[symbol]=d
                        qty[symbol]=n
                    else:
                        assert side=='S' and bought[symbol]<d and qty.pop(symbol)==n
                        cash+=value
                    fills+=1
                event=next(trades,None)
            assert cash>=-1e-5
            for i in qty:
                close=quote(i)[1]
                if close>0:
                    marks[i]=close
            assert digest(sorted(qty.items()))==state['holdings']
            value=(cash+sum(q*marks[i] for i,q in qty.items()))/INITIAL
            cash_err=max(cash_err,abs(cash-float(state['cash'])))
            nav_err=max(nav_err,abs(value-float(state['nav'])))
            days+=1
        assert event is None
    assert nav_err<1e-8 and cash_err<.01 and star==nonint==0
    return dict(name=name,days=days,trades=fills,actions=actions,max_cash_error=cash_err,
                max_nav_error=nav_err,star_under_200=star,non_integer=nonint)

def reconcile():
    validate(PRICES,price_fp())
    with (OUT/'backtest_summary.csv').open(encoding='utf-8-sig') as f:
        summary=list(csv.DictReader(f))
    with ProcessPoolExecutor(WORKERS,initializer=init_replay) as ex:
        rows=list(ex.map(replay,[r['name'] for r in summary]))
    for x,y in zip(rows,summary,strict=True):
        assert all(x[k]==int(y[k]) for k in ('days','trades','actions'))
    table(OUT/'reconciliation.csv',rows)
    print('replay',len(rows),max(x['max_nav_error'] for x in rows),flush=True)
    return rows

if __name__=='__main__':
    build_prices()