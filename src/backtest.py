"""Lock before evaluating Holdout. Save all 72 account paths and trade journals."""
import csv
import time
from itertools import islice
from concurrent.futures import ProcessPoolExecutor
from src.stdlib_io import (OUT,RAW,SPLITS,WORKERS,validate,raw_fp,dump,load,table)
from src.panel import PANEL,panel_fp
from src.mining import MINE,mine_fp,Reader,history
from src.models import CHOICES,lock,final_ranks
from src.execution import run_account,POOLS,FREQ,SLIPS
from src.stdlib_stats import multiple
from src.replay import reconcile

def run():
    t=time.time()
    validate(RAW,raw_fp())
    validate(PANEL,panel_fp())
    validate(MINE,mine_fp())
    r=Reader()
    print('validated',time.time()-t,flush=True)
    diagnostics=multiple(r,history(r),len(CHOICES))
    dump(OUT/'multiple.json',diagnostics)
    print('diagnostics',time.time()-t,flush=True)
    obs,cfg=lock(r)
    print('validation',time.time()-t,flush=True)
    ranks=final_ranks(r,obs,cfg)
    print('rankings',time.time()-t,flush=True)
    jobs=[(s,p,f,b,ranks[s,p]) for s in SPLITS for p in POOLS for f in FREQ for b in SLIPS]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows=list(ex.map(run_account,jobs))
    table(OUT/'backtest_summary.csv',rows)
    assert len(rows)==72 and all(row['non_int']==row['star_under_200']==0 for row in rows)
    val=next(x for x in rows if x['name']=='Val_all_buffer_10')
    with (OUT/'validation.csv').open(encoding='utf-8-sig') as f:
        best=next(x for x in csv.DictReader(f) if x['model']==cfg['choice'])
    assert val['cumulative']==float(best['cumulative'])
    with (OUT/'trades_Holdout_all_buffer_10.csv').open() as f,(OUT/'trades_sample.csv').open('w') as g:
        g.writelines(islice(f,201))
    print('accounts complete',time.time()-t,flush=True)
    reconcile()
    print('backtest complete',time.time()-t,flush=True)

if __name__=='__main__':
    run()