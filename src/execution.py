"""Cash account. Quantities and corporate actions are posted before closing marks."""
import csv
import math
from contextlib import ExitStack
from src.stdlib_io import OUT,BENCH,digest
from src.mining import Reader
from src.panel import BAR,LABEL

CASH=10_000_000.
POOLS={'all':50,'zz500':30}
FREQ=('daily','buffer','weekly_5d')
SLIPS=(0,5,10,20)
TRADE_FIELDS='date code action qty price commission transfer stamp slip ratio cash_in_lieu'.split()
NAV_FIELDS='date cash nav holdings turnover gross_nav stale'.split()

def fee(amount,date,sell,bps):
    return (max(5.,amount*.00025),amount*(.00002 if date<'2022-04-29' else .00001),
            amount*(.001 if date<'2023-08-28' else .0005) if sell else 0.,amount*bps/10000)

def adjust(q,ratio,pre):
    n=math.floor(q*ratio)
    return n,(q*ratio-n)*pre

def buy_lot(code,q):
    n=int(q//100)*100
    return n if n>=(200 if code.startswith('sh688') else 100) else 0

def sellable(last_buy,d,can_sell):
    return can_sell and last_buy<d

def targets(ranking,held,k,buffer):
    picks=[i for i in ranking[:3*k] if i in held] if buffer else []
    for i in ranking[:k]:
        if len(picks)>=k:
            break
        if i not in picks:
            picks.append(i)
    return picks

class Account:
    def __init__(self,bps,writer=None):
        self.bps=bps
        self.writer=writer
        self.cash=self.value=CASH
        self.qty={}
        self.last={}
        self.mark={}
        self.costs=[0.]*4
        self.trades=self.star=self.non_int=self.actions=self.blocked_sell=self.blocked_buy=0
        self.max_stale=0

    def fill(self,date,d,i,code,side,q,o):
        self.non_int+=int(type(q) is not int)
        self.star+=int(side=='B' and code.startswith('sh688') and q<200)
        assert type(q) is int and q>0 and not self.star
        amount=q*o
        fees=fee(amount,date,side=='S',self.bps) if self.bps is not None else (0.,)*4
        if side=='B':
            assert i not in self.qty and buy_lot(code,q)==q
            self.qty[i]=q
            self.last[i]=d
            self.cash-=amount+sum(fees)
        else:
            assert self.last[i]<d and q==self.qty.pop(i)
            self.cash+=amount-sum(fees)
        assert self.cash>=-1e-6
        for j,v in enumerate(fees):
            self.costs[j]+=v
        if self.writer:
            self.writer.writerow((date,code,side,q,o,*fees,1.,0.))
        self.trades+=1
        return amount

    def day(self,r,d,rank,k,mode):
        date=r.days[d]
        before=self.value
        volume=0.
        def bar(i):
            return BAR.unpack_from(r.b,(d*r.n+i)*BAR.size)
        def flags(i):
            return LABEL.unpack_from(r.y,((d-1)*r.n+i)*LABEL.size)[2:]
        for i,q in list(self.qty.items()):
            _,close,ratio,*_=bar(i)
            if close>0 and abs(ratio-1)>1e-6:
                pre=self.mark[i]/ratio
                new,rem=adjust(q,ratio,pre)
                self.cash+=rem
                if new:
                    self.qty[i]=new
                else:
                    del self.qty[i]
                if self.writer:
                    self.writer.writerow((date,r.codes[i],'A',new,pre,0.,0.,0.,0.,ratio,rem))
                self.actions+=1
        if rank is not None:
            picks=targets(rank,self.qty,k,mode=='buffer')
            for i,q in list(self.qty.items()):
                if i in picks:
                    continue
                if sellable(self.last[i],d,flags(i)[1]):
                    volume+=self.fill(date,d,i,r.codes[i],'S',q,bar(i)[0])
                else:
                    self.blocked_sell+=1
            for i in picks:
                if len(self.qty)>=k:
                    break
                if i in self.qty:
                    continue
                if not flags(i)[0]:
                    self.blocked_buy+=1
                    continue
                code=r.codes[i]
                o=bar(i)[0]
                q=buy_lot(code,min(before/k,self.cash)/o)
                while q and self.bps is not None and q*o+sum(fee(q*o,date,False,self.bps))>self.cash:
                    q=buy_lot(code,q-100)
                if q:
                    volume+=self.fill(date,d,i,code,'B',q,o)
        stale=0
        for i,q in self.qty.items():
            assert type(q) is int and q>0
            close=bar(i)[1]
            if close>0:
                self.mark[i]=close
            else:
                stale+=1
        self.max_stale=max(stale,self.max_stale)
        self.value=self.cash+math.fsum(q*self.mark[i] for i,q in self.qty.items())
        return self.value/before-1,volume/(2*before),stale

def benchmarks(r,seg):
    a,b=r.segments[seg]
    result={}
    for code in BENCH:
        c=[r.meta['index'][code][r.days[i]][3] for i in range(a,b+1)]
        result[code]=[0.]+[y/x-1 for x,y in zip(c,c[1:])]
    return result

def simulate(r,seg,pool,mode,bps,ranks,save):
    from src.stdlib_stats import perf
    name=f'{seg}_{pool}_{mode}_{bps}'
    a,b=r.segments[seg]
    k=POOLS[pool]
    ret,turn=[],[]
    with ExitStack() as stack:
        def writer(path,fields):
            w=csv.writer(stack.enter_context(path.open('w',newline='',encoding='utf-8')))
            w.writerow(fields)
            return w
        account=Account(bps,writer(OUT/f'trades_{name}.csv',TRADE_FIELDS) if save else None)
        gross=Account(None)
        if save:
            nav=writer(OUT/f'nav_{name}.csv',NAV_FIELDS)
        for d in range(a,b+1):
            trade=d>a and (mode!='weekly_5d' or (d-a-1)%5==0)
            ranking=ranks[d-a-1] if trade else None
            v,t,stale=account.day(r,d,ranking,k,mode)
            ret.append(v)
            turn.append(t)
            if save:
                gross.day(r,d,ranking,k,mode)
                nav.writerow([r.days[d],account.cash,account.value/CASH,digest(sorted(account.qty.items())),
                              t,gross.value/CASH,stale])
    benchmark=benchmarks(r,seg)
    row=dict(name=name,segment=seg,pool=pool,frequency=mode,bps=bps,days=len(ret),
             **perf(ret,benchmark[BENCH[0]],turn))
    if save:
        row.update(gross=gross.value/CASH-1)
    for code,x in benchmark.items():
        row[code]=math.prod(1+v for v in x)-1
        row['excess_'+code]=row['cumulative']-row[code]
    row.update(zip(['commission','transfer','stamp','slip'],account.costs))
    row.update(trades=account.trades,actions=account.actions,star_under_200=account.star,
               non_int=account.non_int,blocked_sell=account.blocked_sell,blocked_buy=account.blocked_buy,
               max_stale=account.max_stale)
    return row

def run_account(args):
    return simulate(Reader(),*args,True)