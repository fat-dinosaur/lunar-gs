"""E043 paired evidence. Python 3.12, Matplotlib 3.10, Noto Sans SC or Microsoft YaHei."""
import argparse
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
import numpy as np
from source import load

HOME=Path(__file__).resolve().parent
INK='#1A2C3C'
NEAR='#126391'
FAR='#BA542F'
MID='#6D548D'
MUTE='#55646E'
GRID='#DEE6EB'
S=list(range(43001,43009))
C={'N':NEAR,'R':FAR,'M':MID}

def style():
    choices=['Microsoft YaHei','Noto Sans SC']
    font=next(f for f in choices if f in {v.name for v in font_manager.fontManager.ttflist})
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],
        'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
        'axes.edgecolor':'#92A3AF','axes.linewidth':.6,'axes.labelpad':3,
        'xtick.color':MUTE,'ytick.color':MUTE,'text.color':INK,'axes.labelcolor':INK,
        'font.size':7.2,'axes.labelsize':7.2,'xtick.labelsize':6.7,'ytick.labelsize':6.7,
        'legend.frameon':False,'svg.fonttype':'none','svg.hashsalt':'E043',
        'pdf.fonttype':42,'ps.fonttype':42,'lines.solid_capstyle':'round'})

def header(ax,label,text):
    ax.text(-.15,1.10,label,fontsize=10,fontweight='bold',transform=ax.transAxes,va='center')
    ax.text(.0,1.10,text,fontsize=8.1,transform=ax.transAxes,va='center',weight='bold')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=3)

def profiles(ax,j,letter,title):
    header(ax,letter,title)
    band=np.genfromtxt(HOME/'bands.csv',delimiter=',',names=True)
    subset=band[band['case']==j]
    assert list(np.unique(subset['seed']))==S and len(subset)==400
    x=subset['dx'].reshape(8,50)
    assert np.all(x==x[0])
    for field,color,ls,lw in [('initial_analytic','#868F96',(0,(2.2,2)),1.05),('reference',INK,'-',1.18),
                              ('near_first',NEAR,'-',1.15),('far_first',FAR,'-',1.15)]:
        y=subset[field].reshape(8,50).mean(0)
        assert y.min()>-.27 and y.max()<1.95
        ax.plot(x[0],y,color=color,ls=ls,lw=lw)
    ax.set(ylim=(1.96,-.28),xlim=(-24.5,24.5),yticks=[0,.6,1.2,1.8],xticks=[-20,-10,0,10,20])
    ax.grid(axis='y',color=GRID,lw=.55)
    ax.set_xlabel('相对坑心的水平位置（像素）')
    ax.set_ylabel('相对平地的深度（m）')

def residuals(t,j,m):
    out=[]
    for s in S:
        def one(i):
            r=t[s,i,m,160]
            return 1000*(float(r['center_depth'])-float(r['target']))
        out.append([one(j),one(j+2)])
    a=np.array(out)
    assert (a[:,0]<0).all() and (a[:,1]>0).all()
    return a

def diff(ax,t):
    header(ax,'c','哪一边更难纠正？')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,lw=.55)
    ax.axhline(0,lw=.85,color=MUTE)
    for j,x in [(0,0.),(3,2.7)]:
        d=[]
        for m in ('N','R'):
            e=residuals(t,j,m)
            d.append(np.abs(e[:,1])-np.abs(e[:,0]))
        d=np.array(d)
        assert (d[0]>0).all() and (d[1]<0).all()
        xx=[x,x+1.2]
        for pair in d.T:
            ax.plot(xx,pair,lw=.7,c='#AABBCA',zorder=2)
        for xi,di,c in zip(xx,d,[NEAR,FAR]):
            ax.scatter(np.full(8,xi),di,s=12,color='white',edgecolor=c,lw=.72,zorder=4)
            ax.plot([xi-.18,xi+.18],[di.mean()]*2,lw=1.55,c=c,zorder=5)
        ax.text(x+.6,345,'平地' if not j else '凹坑',ha='center',size=7.1,weight='bold')
    ax.set(xticks=[0,1.2,2.7,3.9],xticklabels=['近先','远先']*2,yticks=[-300,-150,0,150,300],
           xlim=(-.44,4.34),ylim=(-385,410))
    ax.set_ylabel('偏深组误差 − 偏浅组误差（mm）')
    ax.set_xlabel('每条线连接同一种纹理，短横线为均值')

def bias(ax,t):
    header(ax,'d','偏向改变，平均误差也会降低吗？')
    ax.axvline(0,color=MUTE,lw=.75,zorder=0)
    for j,o in [(0,3.5),(3,0.)]:
        for i,m in enumerate(['N','R','M']):
            y=o+2-i
            r=residuals(t,j,m)
            x=r.mean(0)
            ax.plot(x,[y,y],c=C[m],lw=1.4)
            ax.scatter(x,[y,y],s=12,c=C[m],zorder=3)
            ax.scatter([x.mean()],[y],c='white',ec=C[m],lw=.8,s=15,marker='D',zorder=4)
            ax.text(440,y,'%.0f'%np.abs(r).mean(),va='center',ha='right',fontsize=7.2,color=INK)
    ax.text(450,6.22,'两端 MAE',ha='right',color=MUTE,size=6.6)
    ax.set(yticks=[5.5,4.5,3.5,2,1,0],yticklabels=['平地  近先','远先','双序','凹坑  近先','远先','双序'],
           xlim=(-355,465),ylim=(-.6,6.85),xticks=[-300,-150,0,150,300])
    ax.set_xlabel('两端的有符号残差（mm），菱形为中点')

def plot(out):
    style()
    fig=plt.figure(figsize=(183/25.4,138/25.4))
    fig.text(.022,.958,'高斯合成顺序影响偏深与偏浅初值的纠正难度',fontsize=12.3,weight='bold',va='center')
    fig.text(.975,.958,'E043    /    针孔双目模拟    /    8 种新纹理',ha='right',color=MUTE,va='center',size=7)
    handles=[Line2D([],[],color=c,ls=ls,lw=1.45,label=k) for k,c,ls in [
       ('参考曲面',INK,'-'),('初始曲面','#868F96',(0,(2.2,2))),('近先训练',NEAR,'-'),('远先训练',FAR,'-')]]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.076,.925),ncol=4,
               borderaxespad=0.,handlelength=2.,columnspacing=1.7)
    fig.text(.974,.901,'上排统一用近先顺序读出地形',ha='right',va='center',size=7,color=MUTE)
    ax=[fig.add_axes([x,y,.37,h]) for y,h in ((.58,.246),(.14,.269)) for x in (.092,.595)]
    profiles(ax[0],3,'a','从偏浅 0.6 m 的初值开始')
    profiles(ax[1],5,'b','从偏深 0.6 m 的初值开始')
    t=load()
    diff(ax[2],t)
    bias(ax[3],t)
    fig.text(.022,.025,'上排取穿过坑心的 4 行剖面，跨纹理平均。下排按原高斯分组测深。双序指两种合成顺序的损失等权平均。',size=6.7,color=MUTE)
    fig.canvas.draw()
    bb=fig.get_tightbbox(fig.canvas.get_renderer())
    assert bb.x0>=-.01 and bb.y0>=-.01 and bb.x1<=fig.get_figwidth()+.01 and bb.y1<=fig.get_figheight()+.01,bb
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'order.png',dpi=295,metadata={'Software':'E043'})
    fig.savefig(out/'order.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/'order.svg',metadata={'Date':None})
    svg=out/'order.svg'
    svg.write_text('\n'.join(l.rstrip() for l in svg.read_text('utf8').splitlines())+'\n','utf8',newline='\n')
    print('bounds inches',bb.bounds)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    plot(p.parse_args().folder)
