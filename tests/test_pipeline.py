import csv
import math
import unittest
from unittest.mock import patch
from src.audit import audit
from src.stdlib_io import FIELDS,RAW,OUT,load,stock,validate,raw_fp,SPLITS
from src.stdlib_math import (norm_cdf,norm_ppf,average_ranks,spearman_corr,ridge_fit_predict,
    kurtosis_raw_unbiased,round_half_up_2,ts_corr,ts_rank,ts_delta,ts_mean,ts_zscore,ts_std,
    ts_max,ts_min,ts_skew,mad,median,winsorize_mad,skew_unbiased,solve_linear_system)
from src.features import factors
from src.models import weights,normalized
from src.mining import Reader,universe,read_stats
from src.panel import bounds,tradable,targets
from src.execution import sellable,buy_lot,fee,adjust
from src.replay import reconcile
from src.stdlib_stats import cscv_pbo,deflated_sharpe_ratio,perf

class PipelineTests(unittest.TestCase):
    def test_zero_third_party_imports(self):
        self.assertEqual(audit()['violations'],[])

    def test_stdlib_math_accuracy(self):
        for prob in [1e-15,1e-8,.001,.02425,.1,.25,.5,.98,.9999999]:
            self.assertLess(abs(norm_cdf(norm_ppf(prob))-prob),1e-11)
        for z,q in [(1.959963984540054,.975),(-3.090232306167813,.001),(-6.361340902404056,1e-10)]:
            self.assertLess(abs(norm_ppf(q)-z),1e-12)
        self.assertEqual(average_ranks([4,2,2,9]),[3,1.5,1.5,4])
        self.assertAlmostEqual(spearman_corr([1,1,2],[3,2,1]),-math.sqrt(.75))
        self.assertEqual(solve_linear_system([[0,1],[2,1]],[2,6]),[2.,2.])
        self.assertEqual(ridge_fit_predict([[1],[2],[3]],[3,5,7],[[4]],2),[7.])
        self.assertAlmostEqual(kurtosis_raw_unbiased([1,2,3,4,5]),1.8)
        self.assertAlmostEqual(skew_unbiased([1,2,3,4]),0)
        self.assertEqual(round_half_up_2(2.675),2.68)
        self.assertEqual(round_half_up_2(-1.005),-1.01)
        x=[1,2,3,4,5]
        self.assertEqual((median(x),mad(x)),(3,1))
        self.assertLess(winsorize_mad([1,2,3,4,100])[-1],10)
        self.assertEqual([f(x,3)[-1] for f in (ts_mean,ts_std,ts_delta,ts_max,ts_min,ts_zscore,ts_rank,ts_skew)],
                         [4,1,3,5,3,1,1,0])
        self.assertAlmostEqual(ts_corr(x,x,3)[-1],1)

    def test_whitelist_isolation(self):
        allowed=set('day age st exit member sw1 open high low close pre_close volume amount circ_mv total_mv hfq ratio'.split())
        allowed.update(a+'_'+b for a in ('mid','inst','large','retail') for b in ('buy','sell'))
        self.assertEqual(set(FIELDS),allowed)
        self.assertEqual(set(stock('sz000001')),allowed)
        self.assertFalse(any('ret_1d_open' in k or 'ret_5d_open' in k for k in load(RAW/'meta.json')['info']))

    def compare_features(self,perturb):
        sample=stock('sz000001')
        meta=load(RAW/'meta.json')
        idx=[meta['index']['sh000905'][d][3] for d in meta['days']]
        r={k:v[:160] for k,v in sample.items()}
        original,_=factors(r,idx)
        if perturb:
            for name in ('open','high','low','close','amount','volume','hfq','mid_buy'):
                for i in range(120,160):
                    r[name][i]*=1.75
            for d in r['day'][120:]:
                idx[d]*=.2
        else:
            r={k:v[:120] for k,v in r.items()}
        revised,_=factors(r,idx)
        self.assertEqual(len(original),len(revised))
        for k,x in original.items():
            self.assertTrue(all(a==b or math.isnan(a) and math.isnan(b)
                                for a,b in zip(x[:120],revised[k][:120],strict=True)),k)
        if perturb:
            self.assertNotEqual(original['ret_1'][120],revised['ret_1'][120])

    def test_prefix_invariance(self):
        self.compare_features(False)

    def test_future_perturbation(self):
        self.compare_features(True)
        for h in (1,5):
            for w in (120,240):
                d=300
                c=f'icir{w}_h{h}'
                obs={i:{h:([1+i%3,2+i%5],None)} for i in range(400)}
                prior=weights(c,d,obs,{},2)
                last=d-h-1
                partial={i:v for i,v in obs.items() if i<=last}
                self.assertEqual(prior,weights(c,d,partial,{},2))
                for i in range(last+1,400):
                    obs[i][h]=([-1e4,1e3],None)
                self.assertEqual(prior,weights(c,d,obs,{},2))
                obs[last][h]=([-1e4,1e3],None)
                self.assertNotEqual(prior,weights(c,d,obs,{},2))

    def test_calendar_and_embargo(self):
        one,five=targets(10,{11:10,13:12,16:11})
        self.assertTrue(math.isnan(one))
        self.assertAlmostEqual(five,.1)
        self.assertTrue(all(math.isnan(v) for v in targets(10,{12:10,16:11})))
        days=load(RAW/'meta.json')['days']
        spans=list(SPLITS.values())
        for a,b in zip(spans,spans[1:]):
            self.assertGreaterEqual(days.index(b[0])-days.index(a[1])-1,10)

    def test_hfq_and_integer_shares(self):
        r=stock('sz000001')
        events=0
        for j in range(1,len(r['close'])):
            old,pre=r['close'][j-1],r['pre_close'][j]
            if abs(old/pre-1)>1e-6:
                self.assertAlmostEqual(r['hfq'][j]*pre,r['hfq'][j-1]*old,places=9)
                n,cash=adjust(2237,old/pre,pre)
                self.assertIs(type(n),int)
                self.assertTrue(0<=cash<pre)
                self.assertAlmostEqual(n*pre+cash,2237*old,places=7)
                events+=1
        self.assertGreater(events,0)

    def test_t1_star_lot_and_limit_rules(self):
        self.assertFalse(sellable(3,3,True))
        self.assertTrue(sellable(3,4,True))
        self.assertFalse(sellable(3,4,False))
        self.assertEqual([buy_lot('sh688010',v) for v in (100,199,200,299,300)],[0,0,200,200,300])
        for code,day,st,pct in [('sh600000','2025-01-02',0,10),('sz000001','2025-01-02',1,5),
            ('sz300001','2020-08-21',0,10),('sz300001','2020-08-21',1,5),('sz300001','2020-08-24',1,20),
            ('sh688001','2025-01-02',1,20),('bj920000','2025-01-02',0,30)]:
            args=code,day,st,100
            self.assertEqual(bounds(*args),(100+pct,100-pct))
            self.assertEqual(tradable(*args,100+pct,1),(False,True))
            self.assertEqual(tradable(*args,100-pct,1),(True,False))
            self.assertEqual(tradable(*args,100,0),(False,False))
            self.assertEqual(tradable(*args,0,1),(False,False))
        self.assertEqual(bounds('sh600000','2020-01-01',0,10.05),(11.06,9.05))
        self.assertEqual(fee(100000,'2022-04-28',True,10),(25,2,100,100))
        self.assertEqual(fee(100000,'2022-04-29',True,0),(25,1,100,0))
        self.assertEqual(fee(100000,'2023-08-25',True,0)[2],100)
        self.assertEqual(fee(100000,'2023-08-28',True,0)[2],50)
        self.assertEqual(fee(1000,'2023-08-28',False,5),(5,.01,0,.5))

    def test_cache_fingerprint_rejects_stale(self):
        fp=raw_fp()
        with self.assertRaises(ValueError):
            validate(RAW,dict(fp,config_sha256='tamper'))
        manifest=load(RAW/'manifest.json')
        manifest['fingerprint']['config_sha256']='invalid'
        with patch('src.stdlib_io.load',return_value=manifest),self.assertRaises(ValueError):
            validate(RAW,fp)
        bad=load(RAW/'manifest.json')
        next(iter(bad['files'].values()))[1]='0'*64
        with patch('src.stdlib_io.load',return_value=bad),self.assertRaises(ValueError):
            validate(RAW,fp)

    def test_statistics(self):
        x=[1.,2.,3.,4.]*10
        self.assertEqual(cscv_pbo([x,[-v for v in x]]),dict(S=10,splits=252,pbo=0.))
        self.assertEqual(deflated_sharpe_ratio(0,0,3,100,1,.1),.5)
        self.assertLess(deflated_sharpe_ratio(0,0,3,100,15,.1),.5)
        p=perf([0,.1,-.1],[0,0,0],[0,.1,.2])
        self.assertAlmostEqual(p['cumulative'],-.01)
        self.assertAlmostEqual(p['max_dd'],-.1)

    def test_cached_ic_against_direct_spearman(self):
        r=Reader()
        for d in (r.segments['Train'][0],r.segments['Train'][1]-7):
            ids,_=universe(r.bars(d))
            y=r.labels(d)
            saved=read_stats(d)
            for name in ('overnight_ret','mid_net_5','ts_zscore(idio_vol_20,10)'):
                j=r.names.index(name)
                x=[r.row.unpack_from(r.x,(d*r.n+i)*r.row.size)[j] for i in ids]
                for k in (0,1):
                    ok=[(v,y[i][k]) for i,v in zip(ids,x) if math.isfinite(v) and math.isfinite(y[i][k])]
                    self.assertAlmostEqual(spearman_corr(*zip(*ok)),saved[j][2+k],places=11)
        self.assertEqual(normalized([1,1,math.nan],1),[0.,0.,0.])

    def test_lock_and_training_fences(self):
        with (OUT/'validation.csv').open(encoding='utf-8-sig') as f:
            models=list(csv.DictReader(f))
        cfg=load(OUT/'locked.json')
        self.assertEqual(cfg['choice'],max(models,key=lambda x:float(x['ir']))['model'])
        r=Reader()
        last=r.segments['Train'][1]
        self.assertTrue(all(math.isnan(x[2]) and math.isnan(x[3]) for x in read_stats(last-1)))
        self.assertTrue(all(math.isnan(x[3]) for x in read_stats(last-5)))
        self.assertTrue(any(math.isfinite(x[3]) for x in read_stats(last-6)))
        with (OUT/'selected_factors.csv').open(encoding='utf-8-sig') as f:
            selected=list(csv.DictReader(f))
        self.assertEqual(cfg['factors'],[x['name'] for x in selected])
        self.assertTrue(all(float(x['max_abs_corr'])<.7 for x in selected))
        self.assertTrue(all(sum(y['family']==x['family'] for y in selected)<=3 for x in selected))

    def test_cross_section_signal_invariance(self):
        meta=load(RAW/'meta.json')
        index=[meta['index']['sh000905'][d][3] for d in meta['days']]
        cfg=load(OUT/'locked.json')
        w=cfg['ridge']['ridge_h5']['w']
        samples=[stock(code) for code in ('sz000001','sh600000','sh600519','sz000333')]
        end=meta['days'].index('2025-07-01')
        def signals(mode):
            panel=[]
            for j,r in enumerate(samples):
                ids=[i for i,d in enumerate(r['day']) if end-170<=d<=end+(0 if mode=='prefix' else 20)]
                block={k:[v[i] for i in ids] for k,v in r.items()}
                if mode=='changed':
                    for i,d in enumerate(block['day']):
                        if d>end:
                            for field in ('close','low','high','open','amount','inst_buy','volume'):
                                block[field][i]*=1.8+j
                x,_=factors(block,index)
                panel.append({d:[x[k][i] for k in cfg['factors']] for i,d in enumerate(block['day'])})
            common=set.intersection(*(set(p) for p in panel))
            scores=[]
            for d in sorted(common):
                if end-30<=d<=end:
                    cols=[normalized(c,s) for c,s in zip(zip(*(p[d] for p in panel)),cfg['signs'])]
                    scores.append([math.sumprod(row,w) for row in zip(*cols)])
            return scores
        original=signals('all')
        self.assertGreater(len(original),20)
        self.assertGreater(max(original[-1]),min(original[-1]))
        self.assertEqual(original,signals('prefix'))
        self.assertEqual(original,signals('changed'))

    def test_all_trade_costs(self):
        with (OUT/'backtest_summary.csv').open(encoding='utf-8-sig') as f:
            accounts=list(csv.DictReader(f))
        for account in accounts:
            totals=[0.]*4
            with (OUT/('trades_'+account['name']+'.csv')).open() as f:
                data=csv.reader(f)
                next(data)
                for date,code,side,q,p,comm,transfer,tax,slip,ratio,rem in data:
                    actual=list(map(float,(comm,transfer,tax,slip)))
                    if side=='A':
                        self.assertEqual(sum(actual),0.)
                        continue
                    amount=int(q)*float(p)
                    expected=[max(5,amount/4000),amount/(50000 if date<'2022-04-29' else 100000),
                              amount/(1000 if date<'2023-08-28' else 2000) if side=='S' else 0.,
                              amount*int(account['bps'])/10000]
                    for i,(a,b) in enumerate(zip(actual,expected)):
                        if not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10):
                            self.fail((account['name'],date,code,side,a,b))
                        totals[i]+=a
            for k,v in zip(('commission','transfer','stamp','slip'),totals):
                self.assertAlmostEqual(float(account[k]),v,places=7)

    def test_pnl_reconciliation(self):
        rows=reconcile()
        self.assertEqual(len({x['name'] for x in rows}),72)
        self.assertLess(max(x['max_nav_error'] for x in rows),1e-8)
        self.assertEqual(sum(x['star_under_200']+x['non_integer'] for x in rows),0)
        with (OUT/'backtest_summary.csv').open(encoding='utf-8-sig') as f:
            self.assertTrue(all(int(x['trades'])>0 for x in csv.DictReader(f)))