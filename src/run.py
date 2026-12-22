"""Isolate the interpreter, then run stages in dependency order."""
import sys
import time
from src.stdlib_io import OUT,dump,filehash,build_raw
from src.panel import build
from src.mining import mine
from src.replay import build_prices
from src.backtest import run
from src.report import render

def runtime_check():
    if not (sys.flags.no_site and sys.flags.no_user_site and sys.flags.ignore_environment
            and sys.flags.dont_write_bytecode and __debug__):
        raise RuntimeError('Run with python -s -E -B -S -m src.run')
    unexpected=[k for k in sys.modules if k.partition('.')[0] not in
                sys.stdlib_module_names | {'src','__main__','__mp_main__'}]
    if unexpected:
        raise RuntimeError(unexpected)
    return sorted(sys.modules)

def pipeline(reuse=False):
    start=time.perf_counter()
    runtime_check()
    phases=[] if reuse else [build_raw,build,mine,build_prices]
    timings={}
    for fn in phases+[run,render]:
        t=time.perf_counter()
        fn()
        timings[fn.__module__]=time.perf_counter()-t
        runtime_check()
    evidence={p.name:filehash(p) for p in OUT.iterdir() if p.suffix in ('.csv','.svg','.md') or p.name in
              ('locked.json','multiple.json','libraries_ast_audit.json','source_before.json','source_after.json')}
    dump(OUT/'runtime.json',dict(flags=str(sys.flags),modules=runtime_check(),stages_seconds=timings,
                                elapsed_seconds=time.perf_counter()-start,reuse=reuse,sha256=evidence))
    print('pipeline complete',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    pipeline('--reuse' in sys.argv)