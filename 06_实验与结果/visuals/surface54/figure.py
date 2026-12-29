"""E054: fitted kernels, readout mechanism and paired data. No image or range files."""
from pathlib import Path
import argparse
import csv
import importlib.util
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

PROJECT=Path(__file__).resolve().parents[3]
ORDER=['A_30','A_270','B_30','B_270','C_30','C_270']
INK,MUTE,RULE='#142F40','#486373','#DBE5E8'
BLUE,ORANGE,TEAL='#195A87','#BD4E26','#087A71'

def records():
    path=PROJECT/'06_实验与结果/records/E054/trials.csv'
    with path.open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['layer']=='fine']
    table={(r['mode'],r['pair']):r for r in rows}
    assert len(table)==len(rows)
    def series(key,mode):
        return np.array([float(table[mode,p][key]) for p in ORDER])
    n=series('n','AS')
    assert n.sum()==897069 and all(np.array_equal(n,series('n',m)) for m,p in table)
    count=series('beyond','AS')
    assert count.sum()==1789 and not series('beyond','AL').any()
    err={m:1e3*series('mae',m) for m,p in table}
    delta=err['AS']-err['AL']
    assert np.all(delta>0)
    print('Pair-weighted improvement, mm',delta.mean())
    print('Pooled improvement, mm',delta@n/n.sum())
    print('Pooled net improvement divided by counted beyond, mm',delta@n/count.sum())
    print('Share of B 30 in paired and pooled change',delta[2]/delta.sum(),n[2]*delta[2]/(n@delta))
    print('Leave B 30 out, mm',np.delete(delta,2).mean())
    for k,tag in enumerate(ORDER):
        print(tag,int(n[k]),int(count[k]),*[round(err[m][k],5) for m in ('IP','AS','AL')])
    return err,count

def style():
    font=next(name for name in ['Microsoft YaHei','Noto Sans SC','Noto Sans CJK SC']
              if name in {v.name for v in font_manager.fontManager.ttflist})
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.5,
        'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#91A9AD',
        'xtick.color':MUTE,'ytick.color':INK,'font.size':7.0,'axes.labelsize':7.0,
        'xtick.labelsize':6.6,'ytick.labelsize':6.8,'legend.frameon':False,
        'svg.fonttype':'none','svg.hashsalt':'surface54','pdf.fonttype':42,
        'lines.solid_capstyle':'round','lines.linewidth':1.0})

def load_bank():
    spec=importlib.util.spec_from_file_location('surface54', PROJECT/'05_算法代码/local_plane/surface54.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w,_=mod.bank()
    np.testing.assert_allclose([mod.ess(row) for row in w],mod.ess(w[0]),rtol=1e-10)
    return w,mod.ess(w[0])

def heading(fig,x,y,a,title):
    fig.text(x,y,a,size=9.4,weight='bold',va='baseline')
    fig.text(x+.03,y,title,size=8.3,weight='bold',va='baseline')

def kernels(fig):
    w,ess=load_bank()
    cm=LinearSegmentedColormap.from_list('Gauss',['#F5F9FA','#83C0CB','#0A486B'])
    for x,i,t in [(.055,0,'圆核'),(.249,2,'椭圆核 · 45°')]:
        ax=fig.add_axes([x,.635,.16,.224])
        obj=ax.imshow(w[i].reshape(7,7),vmin=0,vmax=1,cmap=cm,interpolation='nearest')
        ax.set_xticks(np.arange(6)+.5,minor=True)
        ax.set_yticks(np.arange(6)+.5,minor=True)
        ax.grid(which='minor',color='white',lw=.55)
        ax.tick_params(which='both',length=0,labelbottom=False,labelleft=False)
        ax.spines['bottom'].set_visible(False)
        ax.set_title(t,size=7.2,pad=4)
    cbar=fig.colorbar(obj,cax=fig.add_axes([.079,.603,.301,.016]),orientation='horizontal',ticks=[0,.5,1])
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0,pad=2)
    fig.text(.229,.525,f'相对权重  ·  两核有效样本量均为 {ess:.1f}',ha='center',size=6.9,color=MUTE)

def scheme(fig):
    ax=fig.add_axes([.550,.609,.41,.269])
    ax.axhspan(-.8,.8,color='#E4F3EE')
    ax.axhline(0,ls='--',color='#70968E',lw=.6)
    ax.axvline(0,ls=':',color=MUTE,lw=.7)
    for i,d,s in ((-1,.00,.15),(0,.6,.13),(1,3.6,.15)):
        x=np.array([min(i,0)-.25,max(i,0)+.25])
        ax.plot(x,d+(x-i)*s,color=BLUE,lw=1.2)
        ax.scatter(i,d,color=BLUE,s=16,zorder=4)
        ax.scatter(0,d-i*s,edgecolor=BLUE,facecolor='white',s=13,lw=.8,zorder=5)
    ax.scatter(0,1.4,c=ORANGE,s=22,marker='D',zorder=5)
    ax.scatter(0,.8,c=TEAL,s=18,marker='s',zorder=5)
    ax.annotate('合成 1.4',(.02,1.4),(.39,2.16),color=ORANGE,
                arrowprops=dict(arrowstyle='-',lw=.7,color=ORANGE))
    ax.annotate('限幅 0.8',(.04,.8),(.5,.86),color=TEAL,
                arrowprops=dict(arrowstyle='-',lw=.7,color=TEAL))
    ax.text(-1.22,2.94,'三条切线在本格\n给出三个候选值',size=6.9,color=BLUE,va='top')
    ax.text(-1.22,-.58,'允许带',color=TEAL,fontsize=6.6)
    ax.set(xlim=(-1.36,1.36),ylim=(-1,4.1),yticks=[0,1,2,3,4])
    ax.set_xticks([-1,0,1],['左邻','本格','右邻'])
    ax.tick_params(length=0,pad=3)
    ax.set_ylabel('相对本格初值的视差 / px')
    ax.spines['left'].set_visible(True)
    fig.text(.758,.525,'图解算例  ·  只画一行，三个候选等权',ha='center',size=6.9,color=MUTE)

def outcomes(fig,err,count):
    a=fig.add_axes([.1,.135,.323,.26])
    markers=[('P','o',BLUE,'本格'),('S','D',ORANGE,'合成'),('L','s',TEAL,'限幅')]
    for i,arm in enumerate('IAB'):
        xx=[err[arm+m].mean() for m,_,_,_ in markers]
        a.plot([min(xx),max(xx)],[i]*2,c='#ADBDC4',lw=1.1)
        for j,(_,shape,c,_) in enumerate(markers):
            a.scatter(xx[j],i,marker=shape,c=c,s=18,lw=.45,edgecolor='white',zorder=3)
            a.text(xx[j],i+(-.23 if j==0 else .23),f'{xx[j]:.2f}',ha='center',va='center',
                   size=6.3,color=c)
    a.set(yticks=[0,1,2],yticklabels=['圆核','自选','双边'],xlim=(14.45,17.73),
          ylim=(2.55,-.55),xticks=[15,16,17],xlabel='六对等权平均绝对误差 / mm')
    a.legend(handles=[Line2D([],[],marker=s,color=c,label=l,ls='none',ms=4) for _,s,c,l in markers],
             loc='lower center',bbox_to_anchor=(.5,1.002),ncol=3,borderaxespad=0,
             handletextpad=.18,columnspacing=1.1,fontsize=6.8)
    b=fig.add_axes([.579,.135,.284,.26])
    x,y=err['AS'],err['AL']
    yy=np.arange(6)
    b.hlines(yy,y,x,color='#ADBDC4',lw=1.2)
    b.scatter(x,yy,marker='D',facecolor='none',edgecolor=ORANGE,s=24,zorder=2,lw=.8)
    b.scatter(y,yy,marker='s',c=TEAL,lw=0,s=10,zorder=3)
    b.set(yticks=yy,yticklabels=[k.replace('_','  ')+'°' for k in ORDER],ylim=(5.5,-.5),
          xlim=(4,42),xticks=[5,10,20,30,40],xlabel='每对平均绝对误差 / mm')
    b.text(1.097,1.06,'越幅数',ha='center',size=6.65,transform=b.transAxes)
    b.text(.5,1.06,'自选形状  ·  合成与限幅读数',ha='center',size=6.8,transform=b.transAxes)
    for i,n in enumerate(count):
        b.text(1.097,i,str(int(n)),ha='center',va='center',color=MUTE,
               transform=b.get_yaxis_transform(),size=6.7)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=RULE,lw=.55)
        ax.tick_params(length=0,pad=3)
    fig.text(.49,.021,'NASA Ames POLAR 地形 11  ·  地面实拍与配准扫描对照  ·  原细层 897,069 条  ·  误差越小越好',
             color=MUTE,fontsize=6.75,ha='center')

def main(dest):
    style()
    dest.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(183/25.4,133/25.4))
    heading(fig,.022,.939,'a','拟合时，像素权重如何分配？')
    heading(fig,.48,.939,'b','读数时，相邻面元如何影响本格？')
    heading(fig,.022,.463,'c','三种拟合均受益于最终限幅')
    heading(fig,.48,.463,'d','B 机位 30° 下的差值最大')
    kernels(fig)
    scheme(fig)
    outcomes(fig,*records())
    for ext in ('svg','png','pdf'):
        fig.savefig(dest/('surface54.'+ext),dpi=320,metadata={'Date':None} if ext=='svg' else {})
    svg=dest/'surface54.svg'
    svg.write_text(''.join(k.rstrip()+'\n' for k in svg.read_text('utf8').splitlines()),'utf8',newline='\n')
    fig.savefig(dest/'preview.png',dpi=155)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    main(p.parse_args().dest)
