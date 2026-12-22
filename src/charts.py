from base import *
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

BLUE,RED,GOLD,DARK='#146d87','#bf5942','#b28539','#142e42'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
    'text.color':DARK,'axes.labelcolor':DARK,'axes.edgecolor':'#c6d4da','axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','xtick.color':DARK,'ytick.color':DARK,'font.size':10})
def savefig(name):
    plt.savefig(O/(name+'.png'),dpi=150,bbox_inches='tight',facecolor='white')
    plt.close()
def frame(ax,pct=True):
    ax.grid(axis='y',alpha=.20)
    ax.set_axisbelow(True)
    if pct: ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
def charts():
    d=pd.read_parquet(O/'daily.parquet')
    fig,axes=plt.subplots(3,1,figsize=(12,7.6),height_ratios=[2,1,1],sharex=True)
    fig.suptitle('全市场组合   /   单边滑点 10 bp，分段独立建仓',x=.075,ha='left',fontsize=16,fontweight='bold')
    offset=0
    ticks,labels=[],[]
    for split in SPLITS:
        for mode,color in [('daily',RED),('buffer',BLUE)]:
            f=d[d.run==f'{split}_all_{mode}_10']
            nav=f.nav.to_numpy()
            ix=np.arange(len(f))+offset
            bm=f.sh000905.to_numpy()
            for ax,v in zip(axes,[nav,nav-bm,nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1]):
                ax.plot(ix,v,color=color,lw=1.1)
        axes[0].plot(ix,bm,color=GOLD,lw=1)
        for ax in axes:
            if offset: ax.axvline(offset,ls='--',lw=.9,color=DARK,alpha=.65)
        axes[0].text(ix.mean(),1.02,split,transform=axes[0].get_xaxis_transform(),ha='center')
        for i in np.flatnonzero(np.diff(f.date.to_numpy()//10000,prepend=0)):
            ticks.append(offset+i)
            labels.append(str(f.date.iloc[i]//10000))
        offset+=len(f)
    for ax,label in zip(axes,['净值','累计收益差 vs 中证500','回撤']):
        frame(ax,ax!=axes[0])
        ax.set_ylabel(label)
        ax.margins(x=.005)
    axes[0].legend([Line2D([],[],color=c) for c in [RED,BLUE,GOLD]],['每日调仓','缓冲调仓','中证500'],ncol=3,loc='upper right')
    axes[-1].set_xticks(ticks,labels)
    fig.subplots_adjust(hspace=.12,top=.89)
    savefig('equity_curves')
    q=pd.read_csv(O/'quantiles.csv')
    q=q[q.pool=='all'].groupby('split')[['Q1','Q2','Q3','Q4','Q5','spread']].mean()*252
    fig,axes=plt.subplots(1,3,figsize=(11,4),sharey=True)
    for ax,split in zip(axes,SPLITS):
        ax.bar(['Q1','Q2','Q3','Q4','Q5','5−1'],q.loc[split],color=['#94aaba']*4+[BLUE,GOLD])
        ax.set_title(split)
        frame(ax)
        ax.axhline(0,lw=.7,color=DARK)
    fig.suptitle('全市场信号分层   /   固定一日标签均值 × 252，未扣费，Q5 为高分组',fontsize=14,fontweight='bold',y=1.05)
    savefig('quantile_returns')
    cor=pd.read_csv(O/'correlations.csv',index_col=0)
    fig,ax=plt.subplots(figsize=(8.8,7.2))
    im=ax.imshow(cor,cmap='RdBu_r',vmin=-1,vmax=1)
    fig.colorbar(im,ax=ax,shrink=.8)
    for i,row in enumerate(cor.values):
        for j,v in enumerate(row): ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.55 else DARK)
    ax.set_xticks(range(len(cor)),cor.columns,rotation=40,ha='right')
    ax.set_yticks(range(len(cor)),cor.index)
    ax.set_title('训练期   /   定向后日截面 Spearman 相关均值',pad=16)
    savefig('factor_corr_heatmap')
    s=pd.read_csv(O/'backtest_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    for ax,split in zip(axes,SPLITS):
        for pool,ls in [('all','-'),('zz500','--')]:
            for mode,color in [('buffer',BLUE),('daily',RED)]:
                f=s[(s.pool==pool)&(s['mode']==mode)&(s.split==split)].sort_values('bps')
                ax.plot(f.bps,f.nav_annual,ls=ls,marker='o',ms=4,color=color,
                    label=('全市场' if pool=='all' else '中证500池')+('缓冲' if mode=='buffer' else '日调'))
        ax.set_title(split)
        ax.set_xticks([0,5,10,20])
        ax.set_xlabel('单边滑点 (bp)')
        frame(ax)
    fig.suptitle('滑点敏感性   /   扣费后年化收益率',fontsize=14,fontweight='bold',y=1.06)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,bbox_to_anchor=(.5,-.16))
    fig.tight_layout()
    savefig('cost_sensitivity')
if __name__=='__main__': charts()
