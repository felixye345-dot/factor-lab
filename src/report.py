"""Generate the numerical report from the published evidence, never from fixture metrics."""
import csv
from collections import Counter
import xml.etree.ElementTree as ET
from src.stdlib_io import RAW,OUT,SPLITS,BENCH,load,dump,snapshot
from src.stdlib_svg import charts
from src.audit import audit

def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def pct(v):
    return f'{float(v):+.2%}'

def render():
    meta=load(RAW/'meta.json')
    m=load(OUT/'multiple.json')
    lock=load(OUT/'locked.json')
    rows=read('backtest_summary')
    selected=read('selected_factors')
    ranked=read('all_candidates')
    recon=read('reconciliation')
    val=read('validation')
    events=read('hfq_events')
    libs=audit()
    dump(OUT/'libraries_ast_audit.json',libs)
    assert not libs['violations']
    after=snapshot()
    dump(OUT/'source_after.json',after)
    assert after==load(OUT/'source_before.json')
    assert len(rows)==len(recon)==72
    assert len(set(x['name'] for x in rows))==72
    assert len(selected)==len(lock['factors'])<=12 and max(Counter(x['family'] for x in selected).values())<=3
    assert all(float(x['max_abs_corr'])<.7 and x['pass_train']=='True' for x in selected)
    assert all(float(x['max_nav_error'])<1e-8 and int(x['star_under_200'])==int(x['non_integer'])==0 for x in recon)
    assert lock['choice']==max(val,key=lambda x:float(x['ir']))['model']
    assert m['N_total']==len(ranked) and m['long_excess']['splits']==m['mirror']['splits']==252
    charts()
    for filename in ('equity_curves.svg','quantile_returns.svg'):
        ET.parse(OUT/filename)
    lines=[]
    def add(s=''):
        lines.append(s)
    def header(items):
        add()
        add('| '+' | '.join(items)+' |')
        add('|'+'---|'*len(items))
    def row(*items):
        add('| '+' | '.join(map(str,items))+' |')
    def section(s):
        add()
        add('## '+s)
        add()
    add('# A 股日频因子实验 · 收盘信号与下一交易日开盘成交')
    add()
    main=[x for x in rows if x['segment']=='Holdout' and x['bps']=='10']
    best=max(main,key=lambda x:float(x['excess']))
    add(f"验证期按全市场缓冲账户 10 bp 扣费 IR 在 {len(val)} 种模型中选定 **{lock['choice']}**。"
        f"留出期主滑点下 {sum(float(x['cumulative'])>0 for x in main)}/{len(main)} 个账户净盈利，"
        f"{sum(float(x['excess'])>0 for x in main)}/{len(main)} 个跑赢中证 500。"
        f"其中相对表现最高的是 {best['pool']} / {best['frequency']}，净收益 {pct(best['cumulative'])}，"
        f"同期中证 500 为 {pct(best['benchmark'])}，相差 {float(best['excess'])*100:+.2f} 个百分点。此排序仅用于事后描述。")
    add()
    add('留出期在此前 14:30 至 14:35 实验中已经查看。本次更换信号与成交时点，属于回顾性对比验证。训练期使用同段定号、筛选和拟合，验证期参与选型，两段均不可当作独立外样本。')
    add()
    add('![主池净值与回撤](equity_curves.svg)')
    section('数据、时间与边界')
    days=meta['days']
    add(f"只读日线 {len(meta['codes']):,} 股、{sum(x[0] for x in meta['info'].values()):,} 行，"
        f"指数 {len(meta['index'])} 个。按上证综指日历，从 {days[0]} 至 {days[-1]} 共 {len(days):,} 日，"
        f"保留 {sum(x[1] for x in meta['info'].values()):,} 条日线。前向累乘前日收盘与当日前收比值，"
        f"复权审计记录 {len(events):,} 条，其中偏离 1 超过 20% 或前收异常 {sum(x['large_or_invalid']=='True' for x in events):,} 条。")
    add()
    add('逐日保留历史 ST 与退市记录。主池剔除 ST、退市字样、记录不足 60 日、无成交及全市场有成交股票成交额最低一成。对照池要求当日中证 500 标记，沿用前四项条件。无历史权重，两池均以等额开仓。未用财务简表、分钟快照或加工库。资金流与成分标记按当日收盘后已知处理，未单独核实供应商发布时间和历史修订。')
    add()
    prev=None
    for seg,(a,b) in SPLITS.items():
        gap=str(days.index(a)-days.index(prev)-1)+' 日隔离' if prev else '此前预热'
        add(f"- {seg} 从 {a} 至 {b}，{days.index(b)-days.index(a)+1} 个交易日，{gap}。")
        prev=b
    add()
    add('单股因子按有记录行滚动，复权价仅向前累乘。标签按交易所日历从 T+1 开盘到 T+2 或 T+6 开盘，缺失端点留空。分段统计仅用段内实现的标签。分组收益和 IC 属理论信号检验，未做开盘可成交性筛选。')
    section('候选与合成')
    add(f"共 {len(ranked)} 项，{sum(x['pass_train']=='True' for x in ranked)} 项通过初筛，保留 {len(selected)} 项。"
        "按训练期 1 日 RankIC 定号，覆盖率至少 70%，八个连续区块至少六块同向，普通 |t| 至少 3。"
        "按 |t| 降序，截面平均秩居中、缺失赋中性秩，逐日相关取均值后绝对值低于 0.70，每家族最多三项。5 日重叠收益的普通 t 未做 Newey–West 修正。")
    header(['因子','家族','方向','覆盖','IC1','t1','IC5','t5','同向块','最大相关'])
    for x in selected:
        row(x['name'],x['family'],x['sign'],pct(x['coverage']),*(f'{float(x[k]):.4f}' for k in ('ic1','t1','ic5','t5')),x['blocks1'],f"{float(x['max_abs_corr']):.3f}")
    add()
    add('各池独立标准化，极值截至 ±4 个标准差，缺失贡献为零。ICIR 用主池已实现的定向 IC，窗口 120 或 240，1 日目标最晚 T−2，5 日最晚 T−6。负权截零，全零时等权。岭回归含截距，仅拟合训练期，L2 系数为有效样本数的 1%。所有调仓频率共用锁定模型。')
    header(['验证方案','净收益','最大回撤','年化夏普','IR','日均单边换手'])
    for x in val:
        row(x['model'],pct(x['cumulative']),pct(x['max_dd']),f"{float(x['sharpe']):.3f}",f"{float(x['ir']):.3f}",pct(x['turnover']))
    add()
    add('![因子分层](quantile_returns.svg)')
    section('多重检验')
    add('训练期 1 日理论分组收益，逐因子取最高和最低五分位，缺失组合日计零超额。对称价差同时测试正反方向，存在镜像依赖。单向检验分别以高组或低组做多减去同期中证 500 开盘收益，不含交易成本。CSCV 分十个连续块，按日夏普选样本内最优者，样本外排名处于下半区计失败。')
    header(['试验集','最优候选','天数','N','加验证配置后 N','日夏普','夏普横截面标准差','DSR','调整 DSR','PBO','切分'])
    for k in ('mirror','long_excess'):
        x=m[k]
        row(k,x['best'],x['T'],x['N'],x['N_adjusted'],f"{x['daily_sr']:.5f}",f"{x['sr_std']:.5f}",pct(x['dsr']),pct(x['dsr_adjusted']),pct(x['pbo']),x['splits'])
    add()
    add(f"DSR 用样本偏度与无偏原始峰度。以全部方向数作为独立试验数的保守代理，另加 {len(val)} 个验证配置进行敏感性分析，沿用候选夏普标准差。候选彼此相关，未估计真实独立次数。此处衡量单因子搜索，不能当作最终组合扣费后显著性。")
    section('撮合及完整账户结果')
    add('每段首日以 1,000 万元现金开始，首个信号次日开盘执行，末日收盘估值，不强平。全市场 50 只、成分池 30 只。每日检查目标名单，缓冲保留排名前三倍内的旧仓，每五日模式首笔后每五个交易日检查一次。持有期间不重置权重。先卖后买，受阻卖单保留至下次调仓检查，买入失败留现金，不用未来可成交性补位。以前日权益除以目标只数确定预算，按实际开盘价折股，假设可以按开盘价完成预算撮合。')
    add()
    add('个股缺开盘、非正开盘或无当日成交时禁买卖。主板 10%、ST 5%，创业板 2020-08-24 起 20%，此前同主板，科创板 20%，北交所 30%。按原价四舍五入至分，开盘触上限禁买、触下限禁卖。采用任务规定的简化制度，未单独模拟无涨跌幅特殊交易日。成交量仅作事后成交过滤，不能确认开盘排队顺序。')
    add()
    add('买入按 100 股递增，科创板至少 200 股，卖出一次清仓，禁止当天卖新仓。除权时股数向下取整，余量按原始前收返现，相当于近似现金分红再投整股。无报价沿用最近收盘，未单独模拟退市清算、冲击容量或开盘竞价排队。')
    add()
    add('佣金双边万 2.5、单笔至少 5 元，印花税仅卖方自 2023-08-28 由千一降至万五。双向过户费自 2022-04-29 由十万分之二降至十万分之一，2015-08-01 以前为近似。滑点另按成交额单边计。毛账户独立零费运行，资金和取整会引起路径差异。')
    add()
    add('累计收益、年化收益、年化波动、零无风险年化夏普和 IR 均按收盘净值日收益计算，年化 252 日。超额为两段累计收益之差，IR 使用逐日算术差。单边换手为成交额合计除以前日权益的两倍。各指数用首末日收盘价，含首日零收益。')
    for seg in SPLITS:
        group=[x for x in rows if x['segment']==seg]
        add()
        add('### '+seg)
        add()
        add(' · '.join(f"{name} {pct(group[0][k])}" for name,k in zip(('中证500','沪深300','中证1000'),BENCH)))
        header(['池','调仓','bp','毛累计','净累计','年化','波动','夏普','最大回撤','Calmar','换手','超额百分点','IR','最大沿用旧价数'])
        for x in group:
            row(x['pool'],x['frequency'],x['bps'],*(pct(x[k]) for k in ('gross','cumulative','annual','vol')),
                f"{float(x['sharpe']):.2f}",pct(x['max_dd']),f"{float(x['calmar']):.2f}" if x['calmar'] else '—',
                pct(x['turnover']),f"{100*float(x['excess']):+.2f}",f"{float(x['ir']):.2f}",x['max_stale'])
    section('审计')
    add(f"独立读取原始行情并重放 {len(recon)} 个账户，合计 {sum(int(x['trades']) for x in recon):,} 笔成交、{sum(int(x['actions']) for x in recon):,} 条公司行为。"
        f"最大净值绝对误差 {max(float(x['max_nav_error']) for x in recon):.3e}，最大现金差 {max(float(x['max_cash_error']) for x in recon):.3e} 元。"
        f"科创板不足 200 股买入 {sum(int(x['star_under_200']) for x in recon)} 笔，非整数成交 {sum(int(x['non_integer']) for x in recon)} 笔。")
    add()
    add(f"AST 检查 {len(libs['files'])} 个源文件，违规 {len(libs['violations'])} 项。两个保护目录前后相对文件名、文件大小、修改时间的汇总指纹一致，未做全部文件内容逐字节比较。缓存按源目录元数据、参数、上游版本及各缓存文件 SHA-256 验证。")
    add()
    add('直接导入的标准库模块为 '+', '.join(libs['imports'])+'。')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('verified report',len(rows),len(selected),libs['imports'])

if __name__=='__main__':
    render()