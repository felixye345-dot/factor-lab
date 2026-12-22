from base import *
import pandas as pd

def read(name): return pd.read_csv(O/(name+'.csv'))
def obj(name): return json.loads((O/(name+'.json')).read_text(encoding='utf8'))
def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(map(str,row))+' |' for row in rows])
def pct(x): return f'{x:.2%}'
def report():
    s=read('backtest_summary')
    a=read('all_candidates')
    v=read('validation')
    u=read('universe')
    sel=read('selected_factors')
    rec=read('reconciliation')
    m=obj('multiple')
    lock=obj('locked')
    norm=obj('normalization')
    cov=obj('coverage')
    assert obj('source_before')==obj('source_after')
    bad=pl.read_csv(O/'price_exceptions.csv').with_columns(pl.col('date').cast(pl.Int64))
    trades=pl.scan_parquet(O/'trades.parquet')
    hit=trades.join(bad.lazy(),on=KEY,how='inner').collect()
    hit.write_csv(O/'exception_trades.csv')
    print('price exception trades',len(hit))
    b=s[s.bps==10]
    main=b[(b.pool=='all')&(b['mode']=='buffer')]
    h=main[main.split=='Holdout'].iloc[0]
    z=b[(b.pool=='zz500')&(b['mode']=='buffer')&(b.split=='Holdout')].iloc[0]
    fast=b[(b.pool=='all')&(b['mode']=='daily')&(b.split=='Holdout')].iloc[0]
    scenario=s[(s.split=='Holdout')&(s['mode']=='buffer')].pivot(index='pool',columns='bps',values='nav_return')
    q=read('quantiles')
    layer=q[q.pool=='all'].groupby('split')[['Q1','Q2','Q3','Q4','Q5','spread']].mean()*252
    fees=['commission','stamp','transfer','slippage']
    out=f"""# A 股 14:30 选股与 14:35 成交研究

**结论**　验证期四个配置扣费后夏普均为负。按预定标准锁定 {lock['method']}，盲测全市场缓冲组合累计毛收益 {pct(h.gross_return)}，净收益 {pct(h.nav_return)}，中证 500 同期 {pct(h.sh000905)}，相差 {h.excess_sh000905*100:+.2f} 个百分点。中证 500 池缓冲组合净收益 {pct(z.nav_return)}。本轮未建立稳健的扣费后超额证据。

## 1　从交易流水看成本

每段从 1,000 万元现金独立起算，表中为累计收益。主档单边 10 bp，超额为净收益减中证 500 价格指数收益。基准从段首收盘到段末收盘，组合首日含 14:35 至收盘，存在小段时间差。年化按 252 日，夏普无风险利率取零。毛收益按相同持仓与成交累计加回显式成本，不模拟省下费用的再投资。

{table(['区间','池','调仓','毛收益','净收益','年化净收益','净夏普','净最大回撤','中证500','超额/百分点','日均单边换手'],[[r.split,r.pool,r.mode,pct(r.gross_return),pct(r.nav_return),pct(r.nav_annual),f'{r.nav_sharpe:.2f}',pct(r.nav_mdd),pct(r.sh000905),f'{100*r.excess_sh000905:+.2f}',pct(r.turnover)] for r in b.itertuples()])}

![净值与回撤](equity_curves.png)

全市场盲测的日均单边换手从 {pct(fast.turnover)} 降到 {pct(h.turnover)}。缓冲策略四类成本合计 {h[fees].sum()/1e4:.2f} 万元，占初始资金 {pct(h[fees].sum()/1e7)}。下表按万元列出主池缓冲组合成本，基准列为累计收益。完整 48 组结果含两档策略、两个池、四档滑点以及相对三个指数的超额，见 [汇总](backtest_summary.csv)。

{table(['区间','佣金','印花税','过户费','滑点','沪深300','中证1000','DSR'],[[r.split,*[f'{getattr(r,k)/1e4:.2f}' for k in fees],pct(r.sh000300),pct(r.sh000852),f'{r.DSR:.3g}'] for r in main.itertuples()])}

**去掉滑点也无法追上基准。** 盲测缓冲组合的累计净收益如下，各档单独按现金约束成交，路径会随滑点改变。零滑点仍扣佣金、税和过户费。

{table(['股票池','0 bp','5 bp','10 bp','20 bp'],[[k,*[pct(x) for x in scenario.loc[k]]] for k in scenario.index])}

![成本敏感性](cost_sensitivity.png)

## 2　选因子和锁定配置

训练期 2014-01-02 至 2021-12-15，共 1,938 日。验证期 2022-01-04 至 2023-12-15，共 474 日。盲测 2024-01-02 至 2026-01-16，共 495 日。按上证综指对齐三只基准，隔离带分别 12 和 10 日，不计入业绩。2010 年起保留分时对齐底表，2013 年用于滚动预热。标签在每段末按期限截断。训练期使用自身数据选因子和回归，训练表现属样本内。

[候选审计](all_candidates.csv) 共 {len(a)} 项，其中 36 个种子和 150 个确定性表达式。路径 p 取 09:30 至 14:30 共 43 点，r 为相邻简单收益，vol_path 是 r 的总体标准差。时间序列均值和标准差要求窗口内至少 80% 有效，delta 按市场日相减。按训练 1 日 RankIC 定号，覆盖率至少 70%，八个连续等长区块中至少六块同向，绝对普通 t 值至少 3。按绝对 RankICIR 顺序，以定向后日截面 Spearman 均值绝对值低于 0.70 贪心保留 10 项。ICIR 未年化，t 值未校正自相关，5 日标签重叠。单因子换手统计高分十分组新增占比。流通占比家族分组并列按代码排序，IC 用平均秩。稳定性列 stable_years 实际为八个等长时间块的通过数。

{table(['入选因子','定号','原始 RankIC 1日','5日','覆盖','定向后权重'],[[r['name'],int(r.sign),f'{r.RankIC1:.4f}',f'{r.RankIC5:.4f}',pct(r.coverage),f'{w:+.4f}'] for (_,r),w in zip(sel.iterrows(),lock['weights'])])}

十项里七项来自同一日内波动路径，相关阈值无法消除共同风险。合成用池内百分位减 0.5，缺失补中性，至少七项有效且须有 14:30 价格。Ridge 在训练期以中心化一日标签拟合，均方损失惩罚系数 0.01，系数按绝对值之和归一。注意定向后仍可出现负回归系数。滚动权重仅用截至 t−2 的已实现 1 日 IC，截负归零，缺乏信号时等权。以下对比按验证期全市场缓冲、10 bp 净夏普选择。盲测未重估，见 [锁定记录](locked.json)。

{table(['合成','验证净收益','验证净夏普','日换手'],[[r.method,pct(r.nav_return),f'{r.nav_sharpe:.3f}',pct(r.turnover)] for r in v.itertuples()])}

![分组](quantile_returns.png)

盲测中，最低分组按日均收益乘 252 得 {pct(layer.loc['Holdout','Q1'])}，最高分组为 {pct(layer.loc['Holdout','Q5'])}，低于第二组的 {pct(layer.loc['Holdout','Q2'])}。高减低为正，但高分端缺少单调性，无法据此推断集中买入前 50 只有优势。

分组按信号排序，收益只在有效的一日执行标签上求均值。高减低为研究用差值。不可买和未来不可卖样本被排除会引起条件选择偏差，真实持仓可能被锁住，标签终点也比调仓早 5 分钟。分组收益不能代替可交易组合。

![相关矩阵](factor_corr_heatmap.png)

## 3　多重检验与对账

训练期 {m['samples']} 个共同有效日，每个候选的高减低收益同时考虑正反向，CSCV 将其分为 {m['S']} 个连续块，枚举 {m['paths']} 种对半切法，按样本内夏普优胜者在另一半排名落入下半区的比例得到 PBO {pct(m['PBO'])}。这只检验毛分组排序，未计交易成本。DSR 用 {m['N_total']} 个候选、训练双向价差日夏普标准差 {m['sigma_sr']:.5f}、各账户净日收益偏度和非超额峰度估计；盲测主策略 DSR 为 {h.DSR:.4g}。以 PBO < 50% 和 DSR ≥ 95% 作描述性门槛。因子相关、价差与多头账户的差异及四个配置的额外选择均限制解释，PBO 低不保证净盈利。

独立从 [流水](trades.parquet) 重算 {int(rec.trades.sum()):,} 笔交易的价格、费用、现金和复权单位，按收盘重估后核对 48 条逐日净值。最大绝对误差 {rec.max_nav_error.max():.3g}。各账户见 [独立对账](reconciliation.csv)。每日费用无重复扣减。

## 4　数据与执行限制

本轮 PBO 低于门槛，主策略 DSR 未通过。11 项自动化测试覆盖前缀、扰动、费用、复权、持仓延续和逐日对账等，不能消除原始数据的历史修订风险。下述越界成交均为验证期 2023-08-03 卖出 bj920808，快照 52.80 元、日线最低 52.90 元，盲测无命中。

- 原始日线 5,792 股、{norm['daily']:,} 行，含历史 ST {norm['st']} 股、名称曾含退 {norm['delist']} 股。5,733 份分时共 {norm['minute']:,} 行。异常文件 sz002245、sz002397 分别为 {norm['sz002245']} 和 {norm['sz002397']} 行。8 个仅分时代码起于截止日后，67 个日线代码无分时文件。原始日线按股向前累乘上一有效收盘价与本日前收价之比，无效比值不更新。[跳变记录](hfq_events.csv) 共 {norm['extreme']:,} 个比值在 [0.67, 1.50] 外，含送转等真实事件，未倒乘未来信息。
- 交易日历从 2007 年起，选股与行业、指数和日线量价资金流严格取市场 T−1，缺行则不入池。日线财务简表仅在原始标准化层保留，不进入特征；未用财报 PIT 或 processed_data。{norm['change']} 股申万一级有多个非空值，存在变更但无法证明完整历史时点可得，未做行业中性化。
- 上市满 60 个有记录交易日，前日有量，剔除前日 ST 和退市整理。主池再剔除前日有量市场成交额最低一成，日均 {u.universe_all_dyn.mean():.1f} 股。中证500 采用前日 Y 标记独立建池，无额外流动性分位过滤，原标记日均 {u.zz500_lag1.mean():.1f} 股，合格日均 {u.universe_zz500.mean():.1f} 股，最低 {u.universe_zz500.min()} 股，受停牌和源数据覆盖限制，无历史权重。
- 特征 {cov['feature_rows']:,} 行，保留昨日有记录、今日缺行的占位。标签 {cov['len']:,} 行，从本日复权 14:35 至市场 T+1、T+5 的复权 14:30，分别有效 {cov['ret_1d_exec']:,} 和 {cov['ret_5d_exec']:,}。缺行、不可买或终点 14:30 不可卖均为空，另存终点 14:35 标记。分时和日线早盘字段以差值大于 1e-6 为不一致，原因未证实，信号统一取分时。84 条 14:35 超出当日日线高低点的快照未用盘后信息回删，涉及 {len(hit)} 笔场景成交，见 [异常成交](exception_trades.csv)。

{table(['时点','可比行','差异行','比例','最大价差/元'],[[k,norm[k],norm[k+'_diff'],pct(norm[k+'_diff']/norm[k]),f"{norm[k+'_max']:.2f}"] for k in ['0935','0945','0955']])}

- 主池 Top 50、对照 Top 30，按信号排名，14:35 按预算换算股数。每日版等权调仓，缓冲版保留排名前三倍持股数内的旧仓、不再平衡旧仓，补足名额。买单按 100 股取整，统一手数简化了各板块最小申报差异。不可买留现金，卖出先于买入，T+1，停牌和跌停延续至可卖，持仓按复权单位折算，送转和分红近似再投，可能有零碎份额。无收盘价沿用最近估值，不强制清零或期末清仓。48 个账户期末最大缺价残余 {s.stale_end.max()/1e4:.2f} 万元，存在减值风险。
- 用原价与当日状态模拟涨跌停，前收按分四舍五入，主板普通 10%、ST 5%，创业板 2020-08-24 起 20%，此前同主板，科创 20%、北交 30%。缺快照、非正价格或日成交量为零不能成交。当日量仅用于事后可执行性判断。无盘口、队列、分时量、容量和真实冲击模型。佣金双向万 2.5、每笔最低 5 元；卖出印花税 2023-08-28 起千一降为万五；双向过户费 2022-04-29 起十万二降至十万一，2015-08-01 前近似十万二。滑点为双边各自按成交额扣减。
- 在独立干净项目副本使用已有锁定环境执行 run.ps1，需同级只读 data-center。现有目录可执行 .venv\\Scripts\\pytest.exe -q 复验，无需重跑盲测。版本与 AST 见 [库清单](libraries.json)。源目录前后按相对路径、字节数和修改时间核对，未做逐字节内容哈希。
"""
    (O/'report.md').write_text(out,encoding='utf8')
if __name__=='__main__': report()
