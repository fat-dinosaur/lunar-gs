"""Read the frozen R210 aperture layout, masks and weights. Draw in mm."""
import argparse
from csv import writer
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import combinations
import json
import os
from pathlib import Path
import warnings

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "reviews/R210"
for lib in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
    os.environ[lib + "_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = str(HERE.parents[2] / "local/whole-pixels/mpl")
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

warnings.filterwarnings("error", "Glyph .* missing")
W, H = 183, 153
INK, MID, HAIR = "#112f42", "#415d6a", "#b9c9cf"
TEAL, RUST, BLUE = "#00685f", "#ac461c", "#085b88"
COLOURS = ["#f2f7f8", "#b8dedd", "#69b2b5", "#287e8d", "#093851"]
CHECKS = {
    "field.json": "6d89686941aa0ecfd4a0e7e209948bf5674dc8307bc0e7b64ea7f36d89e0d20a",
    "certificate.json": "4d37778feba3f20474ab05a610cb689c6300980db45ded3db4f019a244445612",
    "weights.json": "c0df9ea458af7e929f32838743bb00fea8a22569b09337bdd50b6c32bff45a90",
    "decision.py": "e3a65c3d1325a78639fde31d495bdaf146e42772e3ebcdbf94ef97d583dea84a",
    "PROOF.md": "1771e54af9898af9e2aad12fb934137a220ae1ce8042c5ec4aa5ca87d67c8e64",
    "NEGATIVE.md": "69f1851c5d4453a5c7b6d1a06c04ffbbb5fdd38e3c9886e08ef7544721ffde37",
}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def archive():
    data = {}
    for name, ref in CHECKS.items():
        raw = (SRC/name).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == ref, name)
        if name.endswith(".json"):
            data[name] = json.loads(raw)
    f = data["field.json"]
    cert = data["certificate.json"]
    mid = cert["middle"]
    step = Decimal(f["step_m"])
    size = f["end"] - f["start"] + 1
    require((f["start"], f["end"], f["views"]) == (-202, 202, 3), "extent")
    require(f["worst"]["spread_ppb"] == 1040431479, "counterexample")
    require(Decimal(mid["grid"]["step"]) == step == Decimal(".30"), "pitch")
    require(size * size * f["views"] == 492075, "field")
    lo = mid["grid"]["mid"] - mid["grid"]["count"]//2
    hi = mid["grid"]["mid"] + mid["grid"]["count"]//2
    require((lo, hi) == (56, 150), "aperture")
    require(all(Decimal(r["log_slack"][0]) > Decimal(".000144")
                for r in mid["pairs"].values()), "paired margins")
    require([float(cert[k]["grid"]["lam"]) for k in ("original", "middle")] == [.3,.5], "designs")
    require([round(float(cert[k]["sun3"][2][0]),4) for k in ("original","middle")]
            == [.4994,.4891], "lighting")
    w = data["weights.json"]["middle"]
    a = np.array([w["flat_W"], w["flat_E"]], dtype=np.int64)
    require(a.shape == (2,3,95) and a.size == 570 and a.min() >= 0, "columns")
    columns = np.array([np.arange(-hi,-lo+1), np.arange(lo,hi+1)])
    out = StringIO()
    csv = writer(out, lineterminator="\n")
    csv.writerow(["strip","view","row","column","centre_m","HO_integer_weight"])
    for i in range(2):
        for j in range(3):
            for col,value in zip(columns[i], a[i,j], strict=True):
                csv.writerow(["WE"[i],j+1,0,int(col),str(step*int(col)),int(value)])
    return a, columns, out.getvalue().encode("ascii")


def ax(x,y,w,h):
    return plt.gcf().add_axes([x/W,1-(y+h)/H,w/W,h/H])


def text(x,y,t,size=7.6,colour=INK,bold=False,align="left"):
    plt.gcf().text(x/W,1-y/H,t,fontsize=size,ha=align,va="center",
                   weight="bold" if bold else "normal",color=colour)


def rule(x,y,u,v,colour=HAIR,lw=.6):
    f = plt.gcf()
    f.add_artist(Line2D([x/W,u/W],[1-y/H,1-v/H],color=colour,lw=lw,
                        transform=f.transFigure,solid_capstyle="butt"))


def top():
    text(3,5.4,"改变第三景的视向和光照，能否区分凸起、平地和凹坑？",11.8,INK,True)
    text(180,5.4,"R210    人工成像",8,BLUE,True,"right")
    text(3,12,"三景共用 405 × 405 方格，格距与边长均为 0.30 m。每个积分读数取自然对数后，允许误差 ±0.01。",7.9,MID)
    rule(3,16,180,16)
    text(3,21,"a",10,INK,True)
    text(10,21,"三个已知候选面",8.8,INK,True)
    panel = ax(11.5,29,66,20)
    p = np.linspace(-60.75,60.75,501)
    h = 2*np.exp(-p*p/2048)
    for y,c in ((h,BLUE),(-h,RUST)):
        panel.fill_between(p,0,y,color=c,alpha=.09)
        panel.plot(p,y,color=c,lw=1.3)
    panel.axhline(0,color=MID,lw=1)
    panel.set(xlim=(-60.75,60.75),ylim=(-2.4,2.4),xticks=[-60,0,60],yticks=[-2,0,2])
    panel.spines["left"].set_visible(False)
    panel.tick_params(axis="y",length=0)
    text(4.8,26,"高程 (m)",7.2,MID)
    for y,t,c in [(31,"凸",BLUE),(39,"平",MID),(47,"凹",RUST)]:
        text(79.5,y,t,7.4,c,True)
    text(44.5,58.3,"沿基线的中心剖面 (m)    竖向约放大 7.7 倍",7.2,MID,False,"center")
    rule(90,19,90,61)
    text(94,21,"b",10,INK,True)
    text(101,21,"第三景在两旧视向之间的位置",8.8,INK,True)
    text(137,28,"λ 表示视线斜率的插值比例",7.5,MID,False,"center")
    panel = ax(100,30,75,17)
    panel.set(xlim=(-.04,1.04),ylim=(-1,1))
    panel.axis("off")
    panel.plot([0,1],[0,0],color=HAIR,lw=1.5)
    for xx,c,t,marker,y in [(0,INK,"旧景 1","o",.54),(.3,RUST,"0.30","D",.54),
                             (.5,TEAL,"0.50","s",.54),(1,INK,"旧景 2","o",.54)]:
        panel.plot(xx,0,color=c,marker=marker,ms=5.5,mec="white",mew=.45)
        panel.text(xx,y,t,color=c,ha="center",va="center",size=7.7,weight="bold")
    text(137,46,"太阳方向的竖直分量也从约 0.4994 变为 0.4891",7.5,MID,False,"center")
    text(137,54,"材料可随地面位置变化，同一候选跨景共享。",7.6,INK,False,"center")
    text(137,59,"两组结果都依赖精确共格。",7.6,INK,False,"center")


def masks(columns):
    rule(3,63,180,63)
    for k,(start,c,label,result,total,condition,info) in enumerate([
        (3,RUST,"λ = 0.30","凸与平可以同像","492,075 项","三景全部方格","三幅增益全已知"),
        (94,TEAL,"λ = 0.50","能分清凸、平、凹","570 项","三景中心行各 190 格","只知前两幅增益比")]):
        text(start,68,"cd"[k],10,INK,True)
        text(start+7,68,label,8.6,c,True)
        text(start+30,68,result,8.7,INK,True)
        p = ax(start+2,73,30,30)
        p.set(xlim=(-202.5,202.5),ylim=(-202.5,202.5),xticks=[],yticks=[],aspect="equal")
        p.set_facecolor("#f9e4d5" if not k else "#eef3f5")
        for sp in p.spines.values():
            sp.set_visible(True)
            sp.set_color(c if not k else HAIR)
        for a in np.arange(-157.5,202,45):
            p.axhline(a,lw=.28,color="#eac0a7" if not k else "#d8e2e6")
            p.axvline(a,lw=.28,color="#eac0a7" if not k else "#d8e2e6")
        if k:
            for row in columns:
                p.add_patch(Rectangle((row[0]-.5,-.5),len(row),1,fc=c,ec="none"))
                p.plot([row[0]-.5,row[-1]+.5],[0,0],color=c,lw=1.65,solid_capstyle="butt")
        text(start+36,78,total,12.2,c,True)
        text(start+36,85.5,condition,7.8,INK,True)
        text(start+36,91.4,info,7.6,MID)
        text(start+36,98.2,("全图仍有相容反例","最小余量 > 0.000144")[k],7.35,INK)
    rule(90,66,90,103)
    text(3,107.1,"c、d 各画一景，方框边长 121.5 m。每隔 45 格画一条辅助线。d 的中心行加粗标记，实际宽度仅一格。",7.05,MID)


def bands(a,columns):
    rule(3,111,180,111)
    text(3,116,"e",10,INK,True)
    text(10,116,"570 个读数如何加权",8.7,INK,True)
    text(53,116,"以凸起和平地的比较为例",7.6,MID)
    text(122,116,"相对权重",7.2,MID)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("ocean",COLOURS)
    key = ax(142,114.6,31,2.8)
    key.pcolormesh(np.linspace(0,1,128)[None,:],cmap=cmap,vmin=0,vmax=1,rasterized=False)
    key.set_axis_off()
    text(140.3,116,"0",7.1,MID,False,"right")
    text(174.6,116,"1",7.1,MID)
    for i,x in enumerate([14,101]):
        p = ax(x,121,77,14)
        p.pcolormesh(np.arange(96)-.5,np.arange(4)-.5,a[i]/a.max(),
                     cmap=cmap,vmin=0,vmax=1,shading="flat",rasterized=False)
        p.set(xlim=(-.5,94.5),ylim=(2.5,-.5),yticks=[0,1,2],yticklabels=["景 1","景 2","景 3"],
              xticks=[0,47,94],xticklabels=[str(t).replace("-","−") for t in columns[i,[0,47,94]]])
        p.tick_params(length=0,pad=2.8)
        for sp in p.spines.values():
            sp.set_visible(False)
        for y in [.5,1.5]:
            p.axhline(y,lw=.7,color="white")
    text(96.5,144.1,"基线方向列号    每侧 95 列，三景共用位置。颜色按六行共同最大权重归一。",7.35,MID,False,"center")
    text(3,150,"这里比较两个指定设计的最坏情形。未证明 570 项最少，也不能据此推断真实月面高程精度。",7.45,INK)


def render():
    mpl.rcParams.update({"font.family":["Liberation Sans","Arial","Microsoft YaHei"],
                         "font.size":7.1,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.6,"axes.edgecolor":MID,"xtick.color":MID,"ytick.color":MID,
                         "xtick.major.size":2.5,"xtick.major.width":.6,"xtick.major.pad":1.7,
                         "text.color":INK,"svg.hashsalt":"whole210","svg.fonttype":"none",
                         "pdf.fonttype":42})
    a,columns,csv = archive()
    fig = plt.figure(figsize=(W/25.4,H/25.4),dpi=150,facecolor="white")
    top()
    masks(columns)
    bands(a,columns)
    fig.canvas.draw()
    spans = [(t.get_text(),t.get_window_extent()) for t in fig.findobj(plt.Text)
             if t.get_visible() and t.get_text()]
    overlap = [(a,c) for (a,b),(c,d) in combinations(spans,2) if b.overlaps(d)]
    outside = [a for a,b in spans if not all(fig.bbox.contains(*x) for x in b.get_points())]
    print(len(spans), "labels, overlaps",overlap,"outside",outside)
    require(not overlap and not outside,"layout")
    yield "weights210.csv",csv
    for ext in ("svg","png"):
        buf=BytesIO()
        fig.savefig(buf,format=ext,dpi=300,metadata={"Date":None} if ext=="svg" else {})
        raw=buf.getvalue()
        if ext=="svg":
            require(b"<text " in raw and b"<image " not in raw,"editable vector file")
            raw=b"\n".join(line.rstrip() for line in raw.splitlines())+b"\n"
        yield "whole_pixels."+ext,raw
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for name,raw in render():
        out=HERE/name
        if args.check:
            saved=out.read_bytes()
            if name.endswith((".svg",".csv")):
                saved=saved.replace(b"\r\n",b"\n")
            require(saved==raw,name)
        else:
            out.write_bytes(raw)
        print(name,sha256(raw).hexdigest())
