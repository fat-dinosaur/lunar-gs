"""E049 station diagnostic. Requires NumPy, Matplotlib, Microsoft YaHei or Noto Sans SC."""
from pathlib import Path
import argparse
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from source import extract,sensitivity,write,KEYS,INITS,MODES,STRATA

INK='#1B2E3F'
MUTE='#566A79'
GRID='#DFE6EA'
BLUE='#126893'
ORANGE='#BD552B'
VIOLET='#75558D'
LAB=['A  30°','A  270°','B  30°','B  270°','C  30°','C  270°']
def style():
    family=next(x for x in ['Microsoft YaHei','Noto Sans SC']
                    if x in {v.name for v in font_manager.fontManager.ttflist})
    mpl.rcParams.update({'font.family':[family,'DejaVu Sans'],'axes.spines.right':False,
        'axes.spines.top':False,'axes.spines.left':False,'axes.linewidth':.55,
        'axes.edgecolor':'#96A5AC','axes.labelpad':4,'xtick.color':MUTE,'ytick.color':INK,
        'text.color':INK,'axes.labelcolor':INK,'font.size':7,'axes.labelsize':7.1,
        'xtick.labelsize':6.55,'ytick.labelsize':6.75,'legend.frameon':False,
        'svg.fonttype':'none','svg.hashsalt':'E049','pdf.fonttype':42,'ps.fonttype':42,
        'lines.solid_capstyle':'round'})
def layout(ax,letter,title,limits,ticks):
    ax.set_axisbelow(True)
    ax.set_xlim(*limits)
    ax.set_ylim(5.54,-.54)
    ax.set_xticks(ticks)
    ax.set_yticks(range(6),LAB)
    ax.tick_params(length=0,pad=3.5)
    ax.grid(axis='x',lw=.45,color=GRID)
    ax.axvline(0,color=MUTE,lw=.7)
    for i in (1.5,3.5):
        ax.axhline(i,color=GRID,lw=.55)
    ax.text(-.185,1.1,letter,fontsize=10,va='center',weight='bold',transform=ax.transAxes)
    ax.text(0,1.1,title,fontsize=8.1,va='center',weight='bold',transform=ax.transAxes)
def legend(ax,items):
    ax.legend(handles=[Line2D([],[],color=c,lw=0,marker=m,mfc=fill,markersize=4.5,label=s,mew=.85)
               for c,m,fill,s in items],loc='lower left',bbox_to_anchor=(-.02,1.155),
               borderaxespad=0,ncol=len(items),fontsize=6.9,handlelength=1,handletextpad=.45,
               columnspacing=1.55)
def draw(rows,out,preview):
    style()
    fig,axes=plt.subplots(2,2,figsize=(183/25.4,132/25.4))
    fig.subplots_adjust(left=.115,right=.974,top=.861,bottom=.092,wspace=.34,hspace=.74)
    t={(r['source'],r['mode'],r['key']):r for r in rows}
    for j,i in enumerate(INITS):
        label=('原双目','单灯修正')[j]
        a,b=axes[:,j]
        layout(a,'ab'[j],label+'起点 · 深度读出',(-6.2,43),[-5,0,10,20,30,40])
        layout(b,'cd'[j],label+'起点 · M 的分层贡献',(-3.75,16.1),[-3,0,3,6,9,12,15])
        for y,key in enumerate(KEYS):
            z=t[i,'zero',key]['all']
            m=t[i,'M',key]['all']
            lo,hi=min(z,m),max(z,m)
            a.plot([lo,hi],[y-.095 if z<=m else y+.095,y+.095 if z<=m else y-.095],
                   color=MUTE,lw=.8)
            a.scatter(z,y-.095,s=17,marker='o',facecolor='white',edgecolor=MUTE,lw=.95,zorder=4)
            a.scatter(m,y+.095,s=15,marker='D',color=BLUE,lw=0,zorder=5)
            a.text(max(1.6,hi+1.35),y,f'{m:+.2f}',fontsize=6.6,color=BLUE,va='center',bbox=dict(boxstyle='square,pad=.04',fc='white',ec='none'))
            for k,(s,c) in enumerate(zip(STRATA,(BLUE,ORANGE,VIOLET))):
                v=t[i,'M',key][s]
                off=y+(k-1)*.20
                b.plot([0,v],[off,off],color=c,lw=1.)
                b.scatter(v,off,s=12,marker=('o','s','D')[k],color=c,lw=0,zorder=4)
        a.set_xlabel('相对中心初值的 MAE 变化（mm）')
        b.set_xlabel('分层对 MAE 变化的贡献（mm）')
    legend(axes[0,0],[(MUTE,'o','white','未训练的读出'),(BLUE,'D',BLUE,'双序训练 M')])
    legend(axes[0,1],[(MUTE,'o','white','未训练的读出'),(BLUE,'D',BLUE,'双序训练 M')])
    for a in axes[1,:]:
        legend(a,[(BLUE,'o',BLUE,'原细层'),(ORANGE,'s',ORANGE,'原中间层'),(VIOLET,'D',VIOLET,'原大错')])
    if preview:
        fig.savefig(out/'preview.png',dpi=180)
    else:
        fig.savefig(out/'read.png',dpi=345)
        fig.savefig(out/'read.svg',metadata={'Date':None})
        svg=out/'read.svg'
        svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text('utf8').splitlines()),
                       encoding='utf8',newline='\n')
        fig.savefig(out/'read.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True)
    rows=extract()
    write(args.out/'paired.csv',rows)
    write(args.out/'weighting.csv',sensitivity(rows))
    draw(rows,args.out,args.preview)
