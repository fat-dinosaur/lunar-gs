"""Print companion to viewer.js. Equal orthographic scales at all saved times."""
from base64 import b64decode
from io import BytesIO
from itertools import combinations
import warnings

import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Rectangle
from field import require, rotate

INK, NOTE, RED, LINE = '#142f40', '#455f72', '#bd441a', '#c6d3db'
W = 183
CMAP = LinearSegmentedColormap.from_list('depth', ['#405fc5','#288cb8','#27c0b3','#badb92','#ffe49b'])
T = np.linspace(0, 2*np.pi, 49)


def basis():
    c, s, a, b = np.cos(-.36), np.sin(-.36), np.cos(-.59), np.sin(-.59)
    B = np.array([[c, 0, -s], [b*s, a, b*c], [a*s, -b, a*c]])
    require(np.allclose(B@B.T, np.eye(3)) and np.linalg.det(B)>0, 'basis')
    return B


def projected(o, origin):
    B = basis()
    v = B @ (np.asarray(o['p'])-origin) * 1000
    axes = B @ rotate(o['q']) * (1000*np.array(o['s']))
    # The left singular vectors and singular values of the first two rows
    # are the directions and radii of the exact orthographic silhouette.
    U, radii, _ = np.linalg.svd(axes[:2, :], full_matrices=False)
    angle = np.degrees(np.arctan2(*U[::-1, 0]))
    return v, axes[:2, :], radii, angle


def length(limit):
    base = 10.**np.floor(np.log10(limit))
    return max(q*base for q in (1, 2, 5) if q*base <= limit)


def comparison(pack):
    warnings.filterwarnings('error', 'Glyph .* missing')
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next(k for k in ('Microsoft YaHei','Noto Sans SC','Noto Sans CJK SC') if k in names)
    plt.rcParams.update({'font.family': [font,'DejaVu Sans']})
    frames, focus = pack['frames'], pack['focus']
    polar = pack['kind']=='polar'
    # If many times are supplied the PNG is a three-time extract.
    indices = sorted({0, len(frames)//2, len(frames)-1})
    width = 174/len(indices)
    H = 163 if polar else 139
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=230)
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
    ax.axis('off')

    def text(x,y,label,size=7.2,col=INK,bold=False,ha='left'):
        ax.text(x,y,label,fontsize=size,color=col,weight='bold' if bold else 'normal',
                ha=ha,va='center',zorder=9,parse_math=False)

    def line(x,y,u,v,c=LINE,w=.6):
        ax.plot([x,u],[y,v],color=c,lw=w,solid_capstyle='butt',zorder=5)

    items = [{o['id']:o for o in f['items']} for f in frames]
    groups = [[id_ for id_ in f['near']] for f in frames]
    family = [[id_ for id_,o in d.items() if id_==focus or o['parent']==focus] for d in items]
    geom = [{k:projected(d[k], np.array(pack['pivot'])) for k in set(g+fam)}
            for d,g,fam in zip(items,groups,family)]
    levels = sorted(o[k]['p'][2] for o,g in zip(items,groups) for k in g)
    lo, hi = (levels[int(p*(len(levels)-1))] for p in (.02, .98))

    def fit(ids, height, recenter=False):
        # Both rows keep one camera and one physical scale over time.
        lower, upper = np.full(2,np.inf),np.full(2,-np.inf)
        for d, keys in zip(geom,ids):
            for k in keys:
                p, A, _, _ = d[k]
                r = np.linalg.norm(A,axis=1)
                lower = np.minimum(lower,p[:2]-r)
                upper = np.maximum(upper,p[:2]+r)
        shift = (lower+upper)/2 if recenter else np.zeros(2)
        extent = np.maximum(shift-lower,upper-shift)
        return min((width-(28 if recenter else 6))/2/extent[0],height/2/extent[1]),shift

    def draw(i,keys,x,y,factor,detail):
        d = geom[i]
        for k in sorted(keys, key=lambda k:(k in family[i],-d[k][0][2])):
            o = items[i][k]
            p,A,r,angle = d[k]
            at = [x,y]+factor*(p[:2]-(offset if detail else 0))
            picked = k in family[i]
            col = CMAP((o['p'][2]-lo)/(hi-lo) if hi>lo else .5)
            patch = Ellipse(at, *(2*factor*r),angle=angle,
                            facecolor=(*col[:3], .72),edgecolor=RED if picked else '#25455c',
                            lw=.95 if picked else .35,zorder=2)
            ax.add_patch(patch)
            for j in range(3):
                circle = A[:,[(j+1)%3,(j+2)%3]] @ [np.cos(T),np.sin(T)]
                ax.plot(*(at[:, None]+factor*circle),lw=.55 if detail else .3,
                        color=INK if detail else 'white',alpha=.74,zorder=2)
        if not keys:
            text(x,y,'此期样本无该核及直接子核',7,NOTE,ha='center')

    def ruler(x,y,factor):
        mm = length(13/factor)
        line(x,y,x+mm*factor,y,INK,1.35)
        text(x+mm*factor+1.6,y,f'{mm:g} mm',6.8)

    title = {'polar':'A 站 30° 立体照片拟合的三轴高斯场','demo':'三轴高斯场 · 合成自测，未训练',
             'model':'三轴高斯场 · 外部快照'}[pack['kind']]
    text(3,5.2,title,11.2,bold=True)
    text(180,5.2,'NASA Ames POLAR T11   /   E062' if polar else '几何示意',7.8,NOTE,True,'right')
    text(3,11.7,'同一正交视角，三轴同比例。外轮廓为 1σ 椭球，内线为三主截面。颜色表示左相机轴深 Z，超界用端色。',7.35,NOTE)
    line(3,16,180,16)
    text(3,21,'a   固定初始锚点，逐期取最近邻',8.6,bold=True)
    text(112,21,'Z (m)',7,NOTE)
    for j in range(60):
        ax.add_patch(Rectangle((135+j*.52,19.8),.54,2.4,lw=0,fc=CMAP((j+.5)/60)))
    text(133,21,f'{lo:.3f}',6.8,NOTE,ha='right')
    text(168,21,f'{hi:.3f}',6.8,NOTE)
    fac,_ = fit(groups,43)
    big,offset = fit(family,26,True)
    for col,i in enumerate(indices):
        x = 4.5+(col+.5)*width
        f = frames[i]
        label = f['label'] if len(f['label']) <= 7 else f['label'][:6]+'…'
        text(x,28,f"{label}   {len(groups[i])} / {f['n']:,} 核",7.65,bold=True,ha='center')
        draw(i,groups[i],x,53,fac,False)
        if col:
            line(x-width/2,26,x-width/2,75)
        draw(i,family[i],x,103,big,True)
        if 0 < len(family[i]) <= 2 and all(len(k) <= 6 for k in family[i]):
            for j,k in enumerate(sorted(family[i],key=lambda k:geom[i][k][0][0])):
                v = geom[i][k][0]
                cx,cy = [x,103]+big*(v[:2]-offset)
                sign = 1 if j or len(family[i]) == 1 else -1
                tx,ty = x+sign*(width/2-9), 103+np.clip(cy-103,-7,7)
                line(cx,cy,tx-sign*6.3,ty,RED,.7)
                ax.plot(cx,cy,'o',ms=2.7,mec='white',mew=.5,mfc=RED,zorder=8)
                text(tx,ty,'#'+k,6.9,RED,True,'center')
        elif family[i]:
            text(x+6,120,f'{len(family[i])} 个相关核',7.1,RED,True,'center')
        if polar:
            views = f['views']
            im = np.frombuffer(b64decode(views['image']),np.uint8).reshape(views['height'],views['width'])
            ax.imshow(im,cmap='gray',vmin=0,vmax=255,extent=[x-28,x+28,147.8,131],
                      aspect='auto',interpolation='nearest')
            cam = pack['camera']
            pos = np.array([items[i][k]['p'] for k in groups[i]])
            uv = pos[:,:2]/pos[:,2:]*[cam['fx'],cam['fy']]+[cam['cx']+.5,cam['cy']+.5]
            page = [x-28,131]+uv*[56/cam['width'],16.8/cam['height']]
            ax.add_patch(Rectangle(page.min(0),*np.ptp(page,axis=0),fill=False,
                                   ec='#ffc05f',lw=.72,zorder=6))
    ruler(4,77,fac)
    line(3,80,180,80)
    text(3,85,'b   橙边追踪初始核 #'+focus+' 与样本内直接子核',8.45,bold=True)
    text(180,85,f'同视角，比例为 a 的 {big/fac:.2f} 倍',7.2,NOTE,ha='right')
    ruler(4,120,big)
    if polar:
        line(3,124,180,124)
        text(3,127.5,'c   同一训练窗的左眼模型亮度输出',8.2,bold=True)
        text(180,127.5,'固定 0–1 灰阶，橙框为 a 中各中心投影的包围框',7.1,NOTE,ha='right')
    text(3,H-10,'抽样位置可变，局部进出不等于增删。ID 和父核信息来自各期快照。核宽不表示测量误差。',7.3)
    text(3,H-4.5,'几何轮廓未模拟遮挡或透明度合成。轴深是左相机前向坐标，不能当作地形高程。',7.15,NOTE)
    fig.canvas.draw()
    boxes = [(t.get_text(),t.get_window_extent()) for t in fig.findobj(plt.Text)
             if t.get_visible() and t.get_text()]
    overlap = [(a,c) for (a,b),(c,d) in combinations(boxes,2) if b.overlaps(d)]
    require(not overlap, str(overlap))
    require(all(fig.bbox.contains(*p) for _,b in boxes for p in b.get_points()), 'caption bounds')
    output = BytesIO()
    fig.savefig(output,format='png',dpi=200)
    plt.close(fig)
    return output.getvalue()
