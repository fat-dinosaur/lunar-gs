"""A single plate with common depths, signed errors, paired profiles and real ellipsoids."""
import io
import warnings
from itertools import combinations
import numpy as np
from matplotlib import pyplot as plt, font_manager, colors
from matplotlib.patches import Rectangle
from source395 import CREDIT, LABELS, SITES, require, CROP
from render395 import B, RAMP, render, scene

INK='#102e43'
MUTED='#405a6d'
TEAL='#006962'
ORANGE='#bf4716'
BLUE='#244c9a'
LINE='#c3d1d9'
NOREF='#ff61ae'
ABSENT='#d6dfe4'
DEPTH=['#261751','#234d89','#2587ad','#2bb9ad','#8bd899','#f7e888']
CLASSES=['#edf0f4',NOREF,'#148677','#ecc969','#b44218','#514793',ABSENT]
W,H=246,313
COL=[6,65.7,125.3,185]
WIDTH=55


def error_map(d):
    z=d['pred']['nearest60']
    diff=z-d['ref']
    h=~d['old']
    a=np.zeros(z.shape,dtype=int)
    a[h]=3
    a[h & ~np.isfinite(z)]=6
    a[h & (abs(diff)<=10)]=2
    a[h & (diff<-100)]=4
    a[h & (diff>100)]=5
    a[~np.isfinite(d['ref'])]=1
    return a


def make(data):
    warnings.filterwarnings('error','Glyph .* missing')
    fonts={f.name for f in font_manager.fontManager.ttflist}
    cjk=next(k for k in ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC') if k in fonts)
    plt.rcParams.update({'font.family':[cjk,'DejaVu Sans'],'svg.fonttype':'none',
                         'svg.hashsalt':'R395','image.composite_image':False})
    fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=180)
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')

    def txt(x,y,s,fs=7.5,col=INK,b=False,ha='left',**kwargs):
        ax.text(x,y,s,fontsize=fs,color=col,weight='bold' if b else 'normal',
                va='center',ha=ha,zorder=10,parse_math=False,**kwargs)

    def line(x,y,u,v,c=LINE,w=.55,style='-'):
        ax.plot([x,u],[y,v],color=c,lw=w,ls=style,zorder=4,solid_capstyle='butt')

    def img(a,x,y,w,h,**kwargs):
        ax.imshow(a,extent=[x,x+w,y+h,y],origin='upper',aspect='auto',interpolation='nearest',
                  zorder=2,**kwargs)

    def swatch(x,y,c,s):
        ax.add_patch(Rectangle((x,y-1.24),3.2,2.48,ec='none',fc=c,zorder=5))
        txt(x+4.6,y,s,7.05,MUTED)

    def header(y,letter,title):
        txt(6,y,letter,11,TEAL,True)
        txt(13,y,title,9.6,INK,True)

    def pins(x,y):
        for k,i in enumerate(data['sites']):
            r,c=divmod(i,512)
            u=x+WIDTH*(c+.5)/512
            v=y+WIDTH*(r+.5)/512
            dx,dy=[(-5,4),(5,-3.4),(-6,3.7),(-6,-3.5)][k]
            line(u,v,u+dx,v+dy,'white',1.7)
            line(u,v,u+dx,v+dy,INK,.8)
            ax.plot(u,v,'o',ms=3.5,mec=INK,mew=.6,mfc='white',zorder=7)
            txt(u+dx,v+dy,'ABCD'[k],6.8,'white',True,'center',
                bbox=dict(boxstyle='circle,pad=.12',fc=INK,ec='white',lw=.45))

    pred,ref,sites,tables=[data[k] for k in ('pred','ref','sites','tables')]
    pts=tables['points']
    edges=tables['edges']
    gray=data['gray'][0][CROP]
    h=pts['nearest60','H']
    txt(6,7.2,'双目匹配留下的空白，高斯场补对了多少？',14.2,INK,True)
    txt(240,7.8,'Middlebury 2014   /   Adirondack-perfect   ·   首对开发图',8.5,TEAL,True,'right')
    txt(6,15.3,'原空白中有左参考的 145,316 点，最近补全的高斯场全部作答。训练 60 步后，轴深误差在 10 mm 内的有',8.6)
    txt(240,15.3,f"{int(h['ok10']):,} 点  /  {100*float(h['rate10']):.3f}%",10.2,ORANGE,True,'right')
    line(6,20,240,20)
    header(25,'a','同一左眼裁片的深度与误差')
    txt(88,25,'轴深 Z / m',7.5,MUTED)
    dc=colors.LinearSegmentedColormap.from_list('axial',DEPTH)
    img(np.arange(256)[None,:],110,23.6,47,2.7,cmap=dc)
    txt(108.5,25,'≤1.5',7,MUTED,False,'right')
    txt(158,25,'≥3.1',7,MUTED)
    swatch(174,25,ABSENT,'预测未答')
    swatch(207,25,NOREF,'参考缺测')
    for j,(key,title,caption) in enumerate([
            ('gray','左眼实拍 · 原生灰度','全图列 1184–1695，行 802–1185'),
            ('ref','左参考 · 结构光参与','有效 195,696 点，缺测 912 点'),
            ('sparse','原生匹配 · SGBM','原答 50,836 点，空白 145,772 点'),
            ('error','最近场 60 步 · 原空白误差',f"其中 {int(h['below100']):,} 点偏近超过 100 mm"),
            ('nearest','最近拷贝 · 不渲染',''),
            ('linear','同行线性插值 · 不渲染',''),
            ('nearest0','最近场 · 初始合成',''),
            ('nearest60','最近场 · 60 步合成','')]):
        x=COL[j%4]
        y=36 if j<4 else 96
        txt(x,y-4.3,title,7.95,INK,True)
        if key=='gray':
            img(gray,x,y,WIDTH,WIDTH*.75,cmap='gray',vmin=0,vmax=255)
            pins(x,y)
        elif key=='error':
            img(error_map(data),x,y,WIDTH,WIDTH*.75,cmap=colors.ListedColormap(CLASSES),vmin=0,vmax=6)
            pins(x,y)
        else:
            values=ref if key=='ref' else pred[key]
            cm=dc.copy()
            cm.set_bad(NOREF if key=='ref' else ABSENT)
            img(values/1000,x,y,WIDTH,WIDTH*.75,cmap=cm,vmin=1.5,vmax=3.1)
        if caption:
            txt(x,y+44.65,caption,6.98,MUTED)
        else:
            count=int(pts[key,'H']['ok10'])
            txt(x,y+44.9,f"空白达标 {count:,} 点",8.2,TEAL,True)
            txt(x+WIDTH,y+44.9,f"{count/145316:.2%}",7.6,TEAL,False,'right')
    txt(6,86.4,'右上图',7.25,INK,True)
    for x,i,s in [(19,4,'偏近超过 100 mm'),(54,5,'偏远超过 100 mm'),(90,3,'绝对误差 >10 至 100 mm'),
                  (138,2,'达标 ≤10 mm'),(168,0,'原答'),(185,1,'缺参考')]:
        swatch(x,86.4,CLASSES[i],s)
    txt(240,86.4,'均相对左参考',6.95,MUTED,False,'right')
    txt(6,146.6,'原空白中 456 点缺参考，另列不判。结构光参与配准，左参考精度有限。深度色阶两端饱和。场按透射贡献归一合成轴深，累计 α ≥ 0.5 才算作答。',7.5,MUTED)
    line(6,151,240,151)

    header(156,'b','沿同一行检查局部结构')
    for x,col,style,name in [(85,INK,'-','左参考'),(115,BLUE,'--','最近拷贝'),(148,ORANGE,'-','最近场 60 步')]:
        line(x,156,x+6,156,col,1.4,style)
        txt(x+7,156,name,7.25,col)
    txt(240,156,'轴深 Z / m，向上更远',7.2,MUTED,False,'right')
    for k,id_ in enumerate(sites):
        row,col=divmod(id_,512)
        start=min(416,max(col-48,0))
        x=COL[k]
        txt(x,162.6,'ABCD'[k]+'   '+SITES[k],7.95,INK,True)
        txt(x+WIDTH,162.6,'行 '+str(802+row),6.95,MUTED,False,'right')
        img(gray[row-9:row+10,start:start+96],x,166,55,55*19/96,cmap='gray',vmin=0,vmax=255)
        def xp(i):
            return x+(i-start+.5)*55/96
        def yp(z):
            return 179+(3100-z)*.015
        line(x,171.45,x+55,171.45,'white',.5,'--')
        for val in (1600,2300,3000):
            line(x,yp(val),x+55,yp(val),'#cad7dc')
            if k==0:
                txt(x-.5,yp(val),f'{val/1000:.1f}',6.25,MUTED,False,'right')
        idx=np.arange(start,start+96)
        for at in ([col,col+4] if k==3 else [col]):
            line(xp(at),166,xp(at),203,'#107e7f',.8,':')
        for Z,co,ls,lw in [(ref,INK,'-',1.2),(pred['nearest'],BLUE,'--',1.25),
                            (pred['nearest60'],ORANGE,'-',.85)]:
            vals=Z[row,idx]
            ax.plot(xp(idx),yp(vals),lw=lw,c=co,ls=ls,zorder=6)
            for at in ([col,col+4] if k==3 else [col]):
                ax.plot(xp(at),yp(Z[row,at]),'o',ms=3.35,mfc=co,mec='white',mew=.45,zorder=8)
        txt(x,205.5,str(start+1184),6.6,MUTED)
        txt(x+55,205.5,str(start+1279)+' px',6.6,MUTED,False,'right')
        if k<3:
            value=pred['nearest60'].flat[id_]-ref.flat[id_]
            text=f'标线处偏差 {value:+,.1f} mm'
        else:
            g=lambda z: z.flat[id_+4]-z.flat[id_]
            text=f"横四 {g(ref):+.1f} → {g(pred['nearest60']):+.1f} mm"
        txt(x+27.5,211,text,7.55,INK,True,'center')
    txt(6,217.3,'A–C 按原空白末场绝对误差取下中位，C 限超过 100 mm。D 为高对比判反例，横四为同一行右移 4 px 后的轴深减原轴深。参考缺测处断线。',7.25,MUTED)
    line(6,221.3,240,221.3)
    header(226.8,'c','B 处的三轴椭球')
    txt(120.7,226.8,'固定 11 × 11 个初始位置，橙边为所选核',7.1,MUTED,False,'right')
    groups,centre,span,limits=scene(data,sites[1])
    for j,(key,group) in enumerate(groups.items()):
        x=COL[j]
        txt(x,233,['0 步 · 拷贝后初始化','60 步 · 优化后'][j],7.7,INK,True)
        rgb,count=render(group,centre,span,limits)
        require(count>0,'occluded anchor')
        img(rgb,x,236,55,55/1.4)
        line(x+36,272,x+36+55/span,272,INK,1.15)
        txt(x+37+55/span,272,'1 mm',6.5)
        for m in range(3):
            dx,dy=B[:2,m]
            line(x+5,241,x+5+4*dx,241+4*dy,INK,.85)
            txt(x+5+6.5*dx,241+6.5*dy,'XYZ'[m],5.6,INK,True,'center')
    txt(6,279.6,'中心轴深',6.9,MUTED)
    txt(28,279.6,str(int(limits[0])),6.9,MUTED,False,'right')
    img(np.arange(256)[None,:],30,278.5,40,2.2,cmap=colors.LinearSegmentedColormap.from_list('micro',RAMP/255))
    txt(72,279.6,str(int(limits[1]))+' mm',6.9,MUTED)
    txt(6,285.5,'斜视正交，三轴同比例。仅画 121 / 196,608 核的 1σ 面，按最近交点遮挡。',7.05,MUTED)
    txt(6,290.1,'颜色与明暗帮助辨形。此图不做真实透明度合成，不能用核中心代替表面。',7.05,MUTED)
    header_x=126
    txt(header_x,226.8,'d',11,TEAL,True)
    txt(133,226.8,'抹平或判反减少，幅度误差仍可增大',9.5,INK,True)
    txt(126,233.2,'两端原来都无答，且都有参考。下表两个分母不同。',7.4,MUTED)
    for xx,ss in [(126,'方法'),(198,'抹平或判反 / 352'),(240,'封顶均损 / mm')]:
        txt(xx,240,ss,7.2,MUTED,False,'left' if xx==126 else 'right')
    line(126,243,240,243)
    for k,key in enumerate(('nearest','nearest0','nearest60','linear','row','row60')):
        y=246.7+k*5.45
        entry=edges[key,'HH']
        txt(126,y,LABELS[key],7.25,INK,key=='nearest60')
        txt(198,y,entry['flat_reverse'],7.55,INK,key=='nearest60','right')
        txt(240,y,f"{float(entry['cap100']):.3f}",7.55,INK,key=='nearest60','right')
    line(126,277,240,277)
    txt(126,281,'中列只数参考起伏超过 10 mm 且预测为零或反号的对。',7.2,MUTED)
    txt(126,285.6,'右列对全部 136,920 对求高差绝对误差均值，每对封顶 100 mm。',7.2,MUTED)
    txt(126,290.2,'高斯场未通过 R391 的联合保护。单对开发结果不推及其他景。',7.2,INK,True)
    line(6,294,240,294)
    for k,credit in enumerate(CREDIT):
        txt(6,298+k*5.1,credit,7.1,MUTED)
    fig.canvas.draw()
    boxes=[(t.get_text(),t.get_window_extent()) for t in ax.texts]
    overlap=[(s,t) for (s,b),(t,d) in combinations(boxes,2) if b.overlaps(d)]
    require(not overlap,str(overlap))
    require(all(fig.bbox.contains(*p) for _,b in boxes for p in b.get_points()),'outside')
    return fig


def products(data):
    fig=make(data)
    for name,dpi in [('preview.png',132),('main.png',350),('main.svg',300)]:
        buffer=io.BytesIO()
        fig.savefig(buffer,format=name.split('.')[-1],dpi=dpi,metadata={'Date':None} if name.endswith('svg') else {})
        yield name,buffer.getvalue()
    plt.close(fig)
