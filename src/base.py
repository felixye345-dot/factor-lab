import os, json, hashlib
from pathlib import Path
import numpy as np
if np._core._multiarray_umath.__cpu_features__.get("X86_V3"):
    os.environ.setdefault("POLARS_SKIP_CPU_CHECK","1")
os.environ.setdefault("POLARS_MAX_THREADS","6")
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
D=ROOT.parent/'data-center'
C=ROOT/'data_cache'
O=ROOT/'outputs'
DAY=D/'stock-trading-data-pro'
MIN=D/'stock-5min'
IDX=D/'stock-main-index-data'
END=20260116
SPLITS={'Train':(20140101,20211215),'Val':(20220101,20231215),'Holdout':(20240101,END)}
BARS=[f'{i//60:02}{i%60:02}' for i in [*range(570,691,5),*range(785,896,5)]]
VISIBLE=BARS[:43]
KEY=['code','date']
def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def snapshot():
    h=hashlib.sha256()
    n=size=0
    for root,dirs,files in os.walk(D,onerror=lambda e: (_ for _ in ()).throw(e)):
        dirs.sort()
        for f in sorted(files):
            p=Path(root)/f
            s=p.stat()
            h.update(f'{p.relative_to(D)}|{s.st_size}|{s.st_mtime_ns}\n'.encode())
            n+=1
            size+=s.st_size
    return dict(files=n,bytes=size,metadata_sha256=h.hexdigest())
if __name__=='__main__':
    a=snapshot()
    print(a)
    dest=O/'source_before.json'
    if not dest.exists(): save(dest,a)
    else:
        save(O/'source_after.json',a)
        assert a==json.loads(dest.read_text())
