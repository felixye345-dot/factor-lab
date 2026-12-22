import ast,sys
from importlib.metadata import distributions
from base import *
def libraries():
    local={p.stem for p in (ROOT/'src').glob('*.py')}
    names=set()
    for folder in ['src','tests']:
        for p in (ROOT/folder).rglob('*.py'):
            for node in ast.walk(ast.parse(p.read_text(encoding='utf8'))):
                if isinstance(node,ast.Import): names.update(n.name.split('.')[0] for n in node.names)
                elif isinstance(node,ast.ImportFrom): names.add(node.module.split('.')[0])
    installed=sorted([d.metadata['Name']+'=='+d.version for d in distributions()],key=str.lower)
    (ROOT/'requirements-freeze.txt').write_text('\n'.join(installed)+'\n',encoding='utf8')
    result={'python':sys.version,'installed':installed,'standard':sorted(names&sys.stdlib_module_names),
            'third_party':sorted(names-local-sys.stdlib_module_names)}
    print(result)
    save(O/'libraries.json',result)
def data_audit():
    c=pl.col
    d=pl.scan_parquet(C/'standard/*.parquet')
    d.filter((c('jump')>1.5)|(c('jump')<.67)).select('code','date','jump','pre_close','close').collect().write_csv(O/'hfq_events.csv')
    d.filter(c('date')>=20100101).group_by((c('date')//10000).alias('year')).agg(
        *[(c(k).sub(c('d'+k)).abs()>1e-6).mean().alias(k) for k in ['0935','0945','0955']],
        (c('1435')>c('high')+.005).sum().alias('above'),(c('1435')<c('low')-.005).sum().alias('below')
    ).sort('year').collect().write_csv(O/'snapshots_by_year.csv')
    d.filter((c('1435')>c('high')+.005)|(c('1435')<c('low')-.005)).select(*KEY,'low','high','1435').collect().write_csv(O/'price_exceptions.csv')
    y=pl.scan_parquet(C/'labels.parquet')
    f=pl.scan_parquet(C/'features_1430.parquet')
    info=y.select(pl.len(),c('ret_1d_exec','ret_5d_exec').count(),c('missing_1d','missing_5d').sum()).collect().row(0,named=True)
    info['feature_rows']=f.select(pl.len()).collect().item()
    info['no_minute_files']=sum(not (MIN/p.name).exists() for p in DAY.glob('*.csv'))
    info['minute_only_files']=sum(not (DAY/p.name).exists() for p in MIN.glob('*.csv'))
    save(O/'coverage.json',info)
    print(info)
if __name__=='__main__':
    libraries()
    data_audit()
