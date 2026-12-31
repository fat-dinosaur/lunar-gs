"""Chinese print plate. All external images and derived geometry stay local."""
import io
from itertools import combinations
import warnings

import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import distance_transform_edt

from surface import basis, layout, paint, LOW, HIGH, ORI, RAMP
from evidence import require

INK, NOTE, RULE = '#102f47', '#385768', '#b6c9d1'
TEAL, FIRE, GOLD = '#00716f', '#b54510', '#ffb442'
W,H = 198,250
COL = (5,69,133)
FONT = ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC')


def figure(scene, uv, windows, a, marks):
    warnings.filterwarnings('error', 'Glyph .* missing')
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next(k for k in FONT if k in available)
    plt.rcParams.update({'font.family':[family,'DejaVu Sans'], 'svg.fonttype':'none',
                         'svg.hashsalt':'R379','pdf.fonttype':42,'image.composite_image':False})
    fig = plt.figure(figsize=(W/25.4,H/25.4),dpi=210)
    ax = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')

    def txt(x,y,s,fs=7.3,c=INK,b=False,ha='left'):
        ax.text(x,y,s,ha=ha,va='center',fontsize=fs,color=c,
                weight='bold' if b else 'normal',zorder=12,parse_math=False)

    def rule(x,y,u,v,c=RULE,w=.55,style='-'):
        ax.plot([x,u],[y,v],color=c,lw=w,ls=style,zorder=6,solid_capstyle='butt')

    def image(data,x,y,w,h,**kwargs):
        ax.imshow(data,extent=[x,x+w,y+h,y],origin='upper',aspect='auto',
                  interpolation='nearest',zorder=1,**kwargs)

    def head(y,key,title):
        txt(5,y,key,10.4,TEAL,True)
        txt(11,y,title,9,INK,True)

    def bar(x,y,mm,scale,color):
        rule(x,y,x+mm*scale,y,color,1.35)
        txt(x+mm*scale+1.6,y,f'{mm} mm',6.6,color)

    def triangle(B,x,y):
        for i,c in enumerate(('#7b4423','#00716f','#215492')):
            dx,dy = B[:2,i]
            rule(x,y,x+6*dx,y+6*dy,c,1.0)
            txt(x+9*dx,y+9*dy,'XYZ'[i],6.4,c,True,'center')

    e = a['examples']
    first,second,still,undo = [v['id'] for v in e]
    txt(5,7,'两幅照片，哪些高斯核真正换了位置？',13.2,INK,True)
    txt(193,7,'E073  →  E076     /     T11   A_30',8.7,TEAL,True,'right')
    txt(5,14.6,'NASA Ames POLAR 地面仿月台架实拍。两眼都参与训练。这里比较模型自身的变化，未检验地形精度。',7.65,NOTE)
    rule(5,19,193,19)

    head(24.5,'a','实拍双目局部')
    txt(112,24.5,'每眼 96 × 72 px   ·   校正全图坐标由 0 起',7.0,NOTE,False,'right')
    for k,(u,v,p) in enumerate(windows):
        x,y,w = 5+55*k,29,52
        image(p,x,y,w,.75*w,cmap='gray',vmin=0,vmax=1)
        point = uv['base'][k,marks[0]]+[326,408]
        back = uv['base'][k,marks[3]]+[326,408]
        for pt,mark,clr in ((point,'o',GOLD),(back,'s','#cbfff8')):
            xx,yy = [x,y]+(pt-[u,v]+.5)*w/96
            for col,lw in [(INK,1.8),(clr,1.0)]:
                ax.plot(xx,yy,marker=mark,mfc='none',mec=col,ms=8.8,mew=lw,zorder=9)
        txt(x+2,y+3.2,('左眼','右眼')[k],7.3,'white',True)
        rule(x+2,y+35.5,x+2+20*w/96,y+35.5,'white',1.4)
        txt(x+14.4,y+35.5,'20 px',6.8,'white',True)
        txt(x,72.2,f'#{first} 原投影 ({point[0]:.2f}, {point[1]:.2f}) px',6.95)
    txt(5,77.4,f'圆圈 #{first}    方框 #{undo}    标记为更新前三维中心的投影，不代表照片中的实物边界。',6.85,NOTE)
    txt(119,24.5,'一次重定位如何筛选 13,580 个核',8.45,INK,True)
    for k,(n,label,extra) in enumerate([(a['no_photo_pass'],'保留原位','未进入比较，或未通过照片判据'),
                                           (a['returned'],'撤回提议','通过照片判据，重算遮挡后撤回'),
                                           (a['moved'],'实际改写','中心和三维形状一起更新')]):
        c = FIRE if k==2 else INK
        t = 34.5+14*k
        txt(119,t,f'{n:,}',11,c,True)
        txt(139,t,label,8.15,c,True)
        txt(139,t+5.4,extra,6.95,NOTE)
        if k<2:
            rule(119,t+9,193,t+9)
    txt(119,74.5,f"实际改写 {100*a['moved']/a['full']:.3f}%   ·   预案预计至少改写 1%",7.3,FIRE,True)
    rule(5,82,193,82)

    head(87.5,'b','同一邻域的 27 个核')
    txt(60,87.5,f'橙边标出 #{first} 可见部分',7.25,FIRE,True)
    txt(120,87.5,'中心轴深 Z',7,NOTE)
    cmap = LinearSegmentedColormap.from_list('z', RAMP/255)
    txt(144.5,87.5,f'{LOW:.2f}',6.8,NOTE,False,'right')
    image(np.arange(256)[None,:],146,86.3,33,2.4,cmap=cmap)
    txt(180.5,87.5,f'{HIGH:.2f} m',6.8,NOTE)
    B = basis(*ORI)
    center,span = layout(scene,B,1.4)
    unit = 60/span
    stages = ['base','volume0','volume30']
    vis = []
    for k,(name,label) in enumerate(zip(stages,['更新前  ·  E073 终场','第 0 步  ·  主臂 volume 写回','第 30 步  ·  双目训练后'])):
        x,y = COL[k],99
        txt(x,94.4,label,7.9,INK,True)
        rgb,owner = paint(scene[name],B,center,span)
        mask = owner==0
        vis.append(int(mask.sum()))
        if mask.any():
            rim = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
            rgb[(rim>0)&(rim<5)] = [255,179,54]
            rgb[(rim>0)&(rim<1.5)] = [125,54,9]
        image(rgb,x,y,60,60/1.4)
        if not k:
            triangle(B,x+6,y+6.7)
        bar(x+37,y+39.3,20,unit,INK)
    require(min(vis)>0,'anchor occluded; revise label, not sample')
    txt(5,146.3,f'固定距 #{first} 原中心最近的 27 核，只有 #{first} 与 #{second} 在第 0 步改写。左相机 X 向右、Y 向下、Z 向前，三轴同比例。',7.25,NOTE)
    txt(5,151.2,'斜视正交，按组内 1σ 等值面最近交点遮挡，明暗仅作立体显示。'
        f"第 0 步 #{first} 右眼投影右移 {a['anchor']['right_shift_px']:.2f} px，轴深增加 {a['anchor']['depth_shift_mm']:.2f} mm。",7.25,NOTE)

    rule(5,155.4,193,155.4)
    head(161,'c',f'单独看 #{first} 的三根半轴')
    txt(66,161,'与 b 同视角，版面放大 2 倍',7,NOTE)
    rule(129,161,136,161,INK,.9,'--')
    txt(137.5,161,'同期 keep 轮廓',7,NOTE)
    rule(164,161,171,161,FIRE,1.2)
    txt(172.5,161,'主臂轮廓',7,NOTE)
    scale = 2*unit
    for k,name in enumerate(stages):
        x,y = COL[k],178
        o = scene[name][0]
        def oval(obj, ref=False):
            p = [x+26,y]+scale*(B@obj['p'])[:2]
            A = scale*(B@obj['L'])[:2]
            U,S,_ = np.linalg.svd(A,full_matrices=False)
            angle = np.degrees(np.arctan2(U[1,0],U[0,0]))
            ax.add_patch(Ellipse(p,2*S[0],2*S[1],angle=angle,
                         ec=INK if ref else (TEAL if not k else FIRE),lw=.92,ls='--' if ref else '-',
                         fc='none' if ref else ('#d6eeed' if not k else '#ffdfbd'),
                         zorder=5 if ref else 3))
            if not ref:
                for j in range(3):
                    rule(*(p-A[:,j]),*(p+A[:,j]),('#813817','#00645a','#354096')[j],1.1)
            ax.plot(*p,'o',ms=3.5,mfc=INK if ref or not k else FIRE,mec='white',mew=.5,zorder=9)
        oval(o)
        if k:
            oval(scene[('keep0','keep30')[k-1]][0],True)
        axes_text=' / '.join(f'{d:.2f}' for d in np.linalg.norm(o['L'],axis=0))
        txt(x+30,192.2,axes_text+' mm',7.2,INK,True,'center')
        if not k:
            bar(x,167,10,scale,INK)
        else:
            value=e[0]['centre_gap_mm'][('0','30')[k-1]]['keep']
            txt(x,167,f'三维中心距 {value:.3f} mm',7.25,FIRE,True)
    txt(5,197.4,'三根半轴按存档顺序列出。图上标尺量斜视投影长度，三维中心距按空间坐标计算。轴长和不透明度都不表示误差。',7.2,NOTE)
    rule(5,202,193,202)

    head(207.3,'d','同址对照')
    txt(29,207.3,'三维中心距相对同期 keep（跳过重定位）',7.15,NOTE)
    txt(115,207.3,'图像对手能复现这次改写吗？',8.5,INK,True)
    for x,s in zip([5,24,62,87],['核编号','重定位决定','0 步 / mm','30 步 / mm']):
        txt(x,214,s,7.0,NOTE)
    rule(5,217,109,217)
    for k,(r,label) in enumerate(zip(e,['改写 · 位移中位项','改写 · 同组','保留 · 象限不一致','撤回 · 组外最近'])):
        y = 220.7+k*5.55
        txt(5,y,'#'+str(r['id']),7.25,INK,True)
        txt(24,y,label,7.25)
        for j,t in enumerate(('0','30')):
            txt((74.5,102)[j],y,f"{r['centre_gap_mm'][t]['keep']:.3f}",7.35,INK,True,'right')
    v=e[0]['centre_gap_mm']['30']
    for k,t in enumerate(['第 0 步，图像对手 image 与主臂全场参数、双眼',
                          '输出逐值相同。不能归因于体积独有信息。',
                          f'第 30 步，#{first} 与 image 中心相距',
                          f"{v['image']*1000:.3f} µm，与重复训练 repeat 相距",
                          f"{v['repeat']*1000:.3f} µm。两次同起点训练也有漂移。"]):
        txt(115,215+k*5.5,t,7.2,INK if k<2 else NOTE,k==1)
    rule(5,241,193,241)
    txt(5,245.6,'第 30 步的中心差包含后续训练作用，keep 也继续训练。微米数值只表示模型参数差异，不代表实物测量精度。',7.15,NOTE)

    fig.canvas.draw()
    boxes = [(t.get_text(),t.get_window_extent()) for t in ax.texts]
    overlap = [(s,t) for (s,b),(t,d) in combinations(boxes,2) if b.overlaps(d)]
    require(not overlap, str(overlap))
    require(all(fig.bbox.contains(*p) for _,b in boxes for p in b.get_points()),'text outside page')
    return fig, dict(visible_pixels_840x600=vis, ortho_span_mm=span, angles_deg=ORI)


def products(fig):
    for name, fmt, dpi in [('preview.png','png',150),('main.png','png',380),('main.svg','svg',320)]:
        stream = io.BytesIO()
        fig.savefig(stream,format=fmt,dpi=dpi,metadata={'Date':None} if fmt=='svg' else {})
        yield name, stream.getvalue()
    plt.close(fig)
