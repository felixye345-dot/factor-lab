"""Read-only inputs. Each cache stage is committed by a matching manifest."""
import csv
import hashlib
import json
import os
import struct
import sys
import time
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'data-center'
STOCK = SOURCE / 'stock-trading-data-pro'
INDEX = SOURCE / 'stock-main-index-data'
OUT = ROOT / 'outputs'
CACHE = ROOT / 'data_cache'
RAW = CACHE / 'features_eod'
START, END = '2012-01-01', '2026-01-16'
WORKERS = 16
SPLITS = {'Train': ('2014-01-02','2021-12-15'), 'Val': ('2022-01-04','2023-12-15'),
          'Holdout': ('2024-01-02',END)}
FIELDS = ('day age st exit member sw1 open high low close pre_close volume amount circ_mv total_mv '
          'mid_buy mid_sell large_buy large_sell retail_buy retail_sell inst_buy inst_sell hfq ratio').split()
TYPES = 'i'*6 + 'd'*19
BENCH = ['sh000905','sh000300','sh000852']

def dump(p,obj):
    p.write_text(json.dumps(obj, ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def table(p,rows,keys=None):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def filehash(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def inventory(root):
    # Metadata only, including protected directories. Never follow directory symlinks.
    entries=[]
    def visit(path,prefix):
        with os.scandir(path) as files:
            for entry in files:
                name=prefix+entry.name
                if entry.is_dir(follow_symlinks=False):
                    visit(entry.path,name+'/')
                else:
                    st=entry.stat(follow_symlinks=False)
                    entries.append((name,st.st_size,st.st_mtime_ns))
    visit(root,'')
    return dict(path=str(root),files=len(entries),bytes=sum(x[1] for x in entries),
                metadata_sha256=digest(sorted(entries)))

def snapshot():
    return {p.name:inventory(p) for p in (SOURCE,ROOT.parent/'factor-lab')}

def fingerprint(config):
    return dict(sources=[inventory(p) for p in (STOCK,INDEX)],config_sha256=digest(config),
                config=config,byteorder=sys.byteorder)

def commit(folder,fp):
    files={p.name:[p.stat().st_size,filehash(p)] for p in folder.iterdir()
           if p.is_file() and p.name!='manifest.json'}
    dump(folder/'manifest.json',dict(fingerprint=fp,files=files))

def validate(folder,fp):
    m=load(folder/'manifest.json')
    if m['fingerprint']!=fp or not m['files']:
        raise ValueError(f'Stale cache fingerprint: {folder}')
    for name,(size,h) in m['files'].items():
        p=folder/name
        if p.stat().st_size!=size or filehash(p)!=h:
            raise ValueError(f'Corrupt cache: {name}')
    return m

def raw_fp():
    return fingerprint(dict(start=START,end=END,fields=FIELDS,io=filehash(Path(__file__))))

def read_index(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f))[1:]
    return p.stem,{r[0]:list(map(float,r[1:7])) for r in rows if START<=r[0]<=END}

def init_raw(days):
    global calendar
    calendar={d:i for i,d in enumerate(days)}

def parse(p):
    cols=[array(t) for t in TYPES]
    sectors={}
    prev=0
    hfq=1.
    events=[]
    count=0
    with p.open(encoding='gb18030',newline='') as f:
        next(f)
        reader=csv.reader(f)
        header=next(reader)
        assert header[3:12]==['开盘价','最高价','最低价','收盘价','前收盘价','成交量','成交额','流通市值','总市值']
        assert header[18:26]==[a+'资金'+b+'额' for a in ('中户','大户','散户','机构') for b in ('买入','卖出')]
        assert header[28]=='中证500成分股' and header[32]=='新版申万一级行业名称'
        for count,r in enumerate(reader,1):
            date=r[2]
            if not r[6]:
                print('missing close',p.stem,date,flush=True)
                continue
            close=float(r[6])
            if date<START or date>END:
                prev=close
                continue
            d=calendar[date]
            if cols[0] and cols[0][-1]>=d:
                raise ValueError((p,date))
            pre=float(r[7] or 0)
            ratio=prev/pre if prev>0 and pre>0 else 1.
            hfq*=ratio
            if abs(ratio-1)>1e-6 or pre<=0:
                events.append((date,p.stem,prev,pre,ratio,hfq,abs(ratio-1)>.2 or pre<=0))
            name=r[1].upper()
            member=sum(1<<j for j,x in enumerate(r[26:32]) if x=='Y')
            vals=[d,count,int('ST' in name),int('退' in name),member,sectors.setdefault(r[32],len(sectors))]
            vals.extend(float(x or 'nan') for x in r[3:12]+r[18:26])
            vals.extend((hfq,ratio))
            for col,x in zip(cols,vals,strict=True):
                col.append(x)
            prev=close
    with (RAW/(p.stem+'.bin')).open('wb') as f:
        f.write(struct.pack('<I',len(cols[0])))
        for c in cols:
            c.tofile(f)
    return p.stem,count,len(cols[0]),list(sectors),events

def stock(code):
    with (RAW/(code+'.bin')).open('rb') as f:
        n,=struct.unpack('<I',f.read(4))
        data={}
        for name,t in zip(FIELDS,TYPES,strict=True):
            a=array(t)
            a.fromfile(f,n)
            data[name]=a
    return data

def build_raw():
    t=time.time()
    OUT.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True,parents=True)
    if not (OUT/'source_before.json').exists():
        dump(OUT/'source_before.json',snapshot())
    assert load(OUT/'source_before.json')==snapshot()
    fp=raw_fp()
    print('snapshot',fp,flush=True)
    paths=sorted(STOCK.glob('*.csv'))
    with ProcessPoolExecutor(6) as ex:
        indexes=dict(ex.map(read_index,sorted(INDEX.glob('*.csv'))))
    days=sorted(indexes['sh000001'])
    assert days[-1]==END and all(set(days)<=indexes[k].keys() for k in BENCH)
    info={}
    with ProcessPoolExecutor(WORKERS,initializer=init_raw,initargs=(days,)) as ex, (OUT/'hfq_events.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['day','code','prev','pre_close','ratio','hfq','large_or_invalid'])
        for i,(code,n,k,sectors,events) in enumerate(ex.map(parse,paths,chunksize=5)):
            info[code]=[n,k,sectors]
            w.writerows(events)
            if i%500==0:
                print(i,code,time.time()-t,flush=True)
    dump(RAW/'meta.json',dict(codes=list(info),days=days,index=indexes,info=info))
    assert fp==raw_fp()
    commit(RAW,fp)
    print('raw complete',len(days),sum(x[0] for x in info.values()),time.time()-t,flush=True)

if __name__=='__main__':
    build_raw()
