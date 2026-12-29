"""E056. Different tolerances can reverse a comparison on the very same predictions."""
from pathlib import Path
import argparse
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PROJECT=Path(__file__).resolve().parents[3]
ORDER=['A_30','A_270','B_30','B_270','C_30','C_270']
INK,MUTE,RULE='#142F40','#486373','#DBE5E8'
BLUE,ORANGE,TEAL='#195A87','#BD4E26','#087A71'

def style():
    font=next(name for name in ['Microsoft YaHei','Noto Sans SC','Noto Sans CJK SC']
              if name in {v.name for v in font_manager.fontManager.ttflist})
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.5,
        'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#91A9AD',
        'xtick.color':MUTE,'ytick.color':INK,'font.size':7.0,'axes.labelsize':7.0,
        'xtick.labelsize':6.6,'ytick.labelsize':6.8,'legend.frameon':False,
        'svg.fonttype':'none','svg.hashsalt':'ray56','pdf.fonttype':42,
        'lines.solid_capstyle':'round','lines.linewidth':1.0})

def heading(fig,x,y,a,title):
    fig.text(x,y,a,size=9.4,weight='bold',va='baseline')
    fig.text(x+.03,y,title,size=8.3,weight='bold',va='baseline')

def records():
    path=PROJECT/'06_实验与结果/records/E056/trials.csv'
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    def subset(layer,mode):
        sel=[r for r in rows if r['layer']==layer and r['mode']==mode]
        assert len(sel)==(6 if layer=='gross' else 1)
        return np.array([sum(int(r[k]) for r in sel) for k in ('n','one','meter')])
    methods=['old','C','Z','T','X']
    data=np.array([subset('gross',mode) for mode in methods])
    assert (data[:,0]==60121).all() and tuple(data[3])==(60121,14059,33040)
    order=sorted([r for r in rows if r['layer'].startswith('blob_')
                  and 'inside' not in r['layer'] and r['mode']=='T'],
                 key=lambda r:(ORDER.index(r['pair']),int(r['layer'].split('_')[1])))
    blobs=np.array([subset(r['layer'],'T') for r in order])
    assert blobs.shape==(5,3) and tuple(blobs.sum(axis=0))==(34650,9877,22353)
    for name,a in [('All',data),('Blocks',blobs)]:
        print(name,a,100*a[:,1:]/a[:,:1])
    return data,blobs

def panel(fig,left,title,rows,labels,width):
    a=fig.add_axes([left,.20,width,.51])
    a.set(ylim=(4.52,-.52),yticks=np.arange(5),yticklabels=labels,
          xlim=(-1,101),xticks=np.arange(0,101,20),xlabel='至少一个候选达标的比例 / %')
    a.xaxis.labelpad=5
    a.tick_params(length=0,pad=4)
    a.grid(axis='x',lw=.5,color=RULE)
    a.set_axisbelow(True)
    a.spines['bottom'].set_visible(False)
    for i,(den,n,m) in enumerate(rows):
        x,y=100*n/den,100*m/den
        a.plot((x,y),(i,i),lw=1.1,color='#A8BDC5')
        for pos,count,clr,mark,above in [(x,n,BLUE,'o',True),(y,m,ORANGE,'D',False)]:
            a.plot(pos,i,mark,ms=4.8,mec='white',mew=.55,color=clr)
            a.annotate(f'{count:,}',(pos,i),xytext=(0,5.5 if above else -5.5),
                       ha='center',va='bottom' if above else 'top',textcoords='offset points',
                       color=clr,fontsize=6.5)
    a.set_title(title,pad=6,color=MUTE,size=6.8)
    for t in a.get_yticklabels():
        t.set_fontsize(6.65)

def main(dest):
    style()
    dest.mkdir(parents=True,exist_ok=True)
    data,b=records()
    fig=plt.figure(figsize=(183/25.4,113/25.4))
    heading(fig,.026,.928,'a','看视差和看深度，方法排序会改变')
    heading(fig,.518,.928,'b','同一种搜索在五个大块上表现不同')
    legend=[Line2D([0],[0],marker=m,color=c,ls='none',ms=4.4,label=l)
            for m,c,l in [('o',BLUE,'视差相差 ≤ 1 px'),('D',ORANGE,'光轴深度相差 ≤ 1 m')]]
    fig.legend(handles=legend,ncol=2,loc='center',bbox_to_anchor=(.5,.855),fontsize=7.6)
    panel(fig,.131,'全部原超米位置  ·  各行均为 60,121 条',data,
          ['原两候选','二值匹配','三值与梯度','再加斜率 T','错行对照 X'],.333)
    labs=['A 30° ①','A 30° ②','A 270°','B 270°','C 270°']
    panel(fig,.62,'搜索 T  ·  按机位和灯位分块',b,
          [f'{k}\n{n:,} 条' for k,n in zip(labs,b[:,0])],.333)
    fig.text(.5,.061,'标记旁为命中条数，判据分别计算。判断时允许查看参考，实际算法还要自己选择。',ha='center',color=INK,size=7.2)
    fig.text(.5,.018,'NASA Ames POLAR 地形 11  ·  地面实拍  ·  与配准扫描比较  ·  两种照明共享场地',ha='center',color=MUTE,size=6.7)
    for ext in ('svg','png','pdf'):
        fig.savefig(dest/('ray56.'+ext),dpi=320,metadata={'Date':None} if ext=='svg' else {})
    svg=dest/'ray56.svg'
    svg.write_text(''.join(k.rstrip()+'\n' for k in svg.read_text('utf8').splitlines()),'utf8',newline='\n')
    fig.savefig(dest/'preview.png',dpi=155)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    main(p.parse_args().dest)
