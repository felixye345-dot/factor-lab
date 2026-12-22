"""Render portable, self-contained SVGs from account outputs."""
import csv
from html import escape
from src.stdlib_io import OUT,RAW,load

COLORS=['#00796B','#2856AD','#C75B18','#586478']
MODES=['daily','buffer','weekly_5d','sh000905']
LABELS=['每日','三倍排名缓冲','每五日','中证 500']

def start(title,sub,h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{h}" viewBox="0 0 1120 {h}">',
            '<style>text{font-family:"Microsoft YaHei",sans-serif;fill:#203449;font-size:15px}.title{font-size:26px;font-weight:bold}.axis{font-size:13px;fill:#52687B}</style>',
            '<rect width="100%" height="100%" fill="#FAFCFF"/>',
            f'<text x="60" y="48" class="title">{escape(title)}</text>',
            f'<text x="60" y="81">{escape(sub)}</text>']

def finish(svg,path):
    path.write_text('\n'.join(svg+['</svg>']),encoding='utf-8')

def drawdown(values):
    peak=1.
    out=[]
    for v in values:
        peak=max(peak,v)
        out.append(v/peak-1)
    return out

def plot(svg,series,top,height,title,pct=False):
    lo=min(min(x) for x in series)
    hi=max(max(x) for x in series)
    padding=max(.001,(hi-lo)*.04)
    lo-=padding
    hi+=padding
    svg.append(f'<text x="60" y="{top-15}">{title}</text>')
    for i in range(5):
        val=hi-(hi-lo)*i/4
        y=top+height*i/4
        label=f'{val:.1%}' if pct else f'{val:.2f}'
        svg.append(f'<path d="M115 {y}H1050" stroke="#DAE3ED"/><text x="102" y="{y+5}" class="axis" text-anchor="end">{label}</text>')
    for c,line in zip(COLORS,series):
        points=' '.join(f'{115+935*i/(len(line)-1):.2f},{top+height*(hi-v)/(hi-lo):.2f}' for i,v in enumerate(line))
        svg.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.9" points="{points}"/>')

def charts():
    m=load(RAW/'meta.json')
    series=[]
    for mode in MODES[:3]:
        with (OUT/f'nav_Holdout_all_{mode}_10.csv').open() as f:
            rows=list(csv.DictReader(f))
        series.append([float(x['nav']) for x in rows])
    dates=[x['date'] for x in rows]
    index=[m['index']['sh000905'][d][3] for d in dates]
    series.append([v/index[0] for v in index])
    svg=start('全市场 Top 50  |  留出期净值与回撤','收盘生成信号，次日开盘撮合  ·  单边滑点 10 bp  ·  回顾性验证',790)
    for i,(label,c) in enumerate(zip(LABELS,COLORS)):
        x=115+233*i
        svg.append(f'<path d="M{x} 116h25" stroke="{c}" stroke-width="4"/><text x="{x+34}" y="121">{label}  {series[i][-1]-1:+.1%}</text>')
    plot(svg,series,175,290,'收盘净值')
    plot(svg,list(map(drawdown,series)),530,185,'相对历史峰值回撤',True)
    for i in range(5):
        svg.append(f'<text x="{115+935*i/4}" y="749" text-anchor="middle" class="axis">{dates[(len(dates)-1)*i//4]}</text>')
    finish(svg,OUT/'equity_curves.svg')
    with (OUT/'quantiles.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    svg=start('因子分层  |  次日开盘至再下一开盘','全市场动态池  ·  等权毛收益日均值（bp）  ·  Q1 为最高分组，未模拟可成交性和费用',540)
    groups=['Train','Val','Holdout']
    values=[[float(r['mean_open_return'])*10000 for r in data if r['segment']==s and r['pool']=='all'] for s in groups]
    lo=min(0,min(map(min,values)))
    hi=max(0,max(map(max,values)))
    scale=260/(hi-lo or 1)
    zero=190+hi*scale
    svg.append(f'<path d="M65 {zero}H1055" stroke="#7F93A6"/>')
    for j,(s,line) in enumerate(zip(groups,values)):
        svg.append(f'<rect x="{92+j*212}" y="115" width="20" height="12" fill="{COLORS[j]}"/><text x="{124+j*212}" y="127">{s}</text>')
        for i,val in enumerate(line):
            x=96+194*i+45*j
            y=zero-scale*val
            svg.append(f'<rect x="{x}" y="{min(zero,y)}" width="39" height="{abs(y-zero)}" fill="{COLORS[j]}"/>')
            svg.append(f'<text class="axis" x="{x+19.5}" y="{y-9 if val>=0 else y+18}" text-anchor="middle">{val:.1f}</text>')
    for i in range(5):
        svg.append(f'<text x="{160+194*i}" y="505" text-anchor="middle">Q{i+1}</text>')
    finish(svg,OUT/'quantile_returns.svg')