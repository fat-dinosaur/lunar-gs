"""E000 image plate + quant. Show identical nadir data, unlike relief and
angle-specific ideal errors. Publish the PNG, keep editable SVG and PDF locally.
All data come from the reviewed E000 records. No inference output is depicted.
"""
from pathlib import Path
import csv
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"05_算法代码/src"))
from lunargs.records import config, RECORDS, verify_record
from lunargs.scene import Patch


def main():
    cfg = config("E000")
    record = RECORDS/"E000"
    verify_record(record)
    with (record/"trials.csv").open(encoding="utf8",newline="") as f:
        data=list(csv.DictReader(f))
    p=Patch.make(cfg, 17, 8)
    mpl.rcParams.update({"font.size":7.5, "font.family":"sans-serif",
                         "font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
                         "axes.linewidth":.65,"xtick.major.width":.65,"ytick.major.width":.65,
                         "axes.spines.right":False,"axes.spines.top":False,
                         "svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False})
    fig=plt.figure(figsize=(183/25.4, 88/25.4))
    gs=fig.add_gridspec(2,2,width_ratios=(.9,1.42),height_ratios=(1.12, .93),
                        left=.084,right=.976,top=.875,bottom=.158,hspace=.61,wspace=.34)
    sub=gs[0,0].subgridspec(1,2,wspace=.085)
    colors=["#2A617E","#AA5423","#167B69"]
    for i, (k,label) in enumerate(zip("PM",["Crater","Flat mimic"])):
        a=fig.add_subplot(sub[0,i])
        a.imshow(p.render(k,0), cmap="gray", vmin=.14,vmax=.53,interpolation="nearest")
        a.axis("off")
        a.set_title(label,fontsize=8,pad=3)
        if not i:
            a.text(-.34,1.08,"a",weight="bold",transform=a.transAxes,fontsize=10)
        a.plot([4,14],[57,57],lw=2,color="black")
        a.plot([4,14],[57,57],lw=1.2,color="white")
        a.text(16,57,"5 m",va="center",fontsize=6.5,color="white",
               bbox=dict(boxstyle="round,pad=.08",fc="black",ec="none",alpha=.65))
    b=fig.add_subplot(gs[1,0])
    x=(np.arange(p.n)-(p.n-1)/2)*p.gsd
    h=p.ground("P")[p.n//2]
    b.plot(x,h,color=colors[0],lw=1.45, label="Crater")
    b.plot(x,x*0,ls=(0,(3,2)),color=colors[1],lw=1.25,label="Flat mimic")
    b.set(xlim=(-10,10),ylim=(-1.15,.24),yticks=[-1,-.5,0],
          xlabel="Distance (m)",ylabel="Height (m)")
    b.set_title("True cross-section",loc="left",fontsize=8,pad=6)
    b.text(-.24,1.09,"b",weight="bold",transform=b.transAxes,fontsize=10)
    c=fig.add_subplot(gs[:,1])
    c.text(-.16,1.04,"c",weight="bold",transform=c.transAxes,fontsize=10)
    c.set_title("Best possible discrimination with known templates",
                fontsize=8,loc="left",pad=9)
    angles=np.array(cfg["half_angles_deg"])
    for j,d in enumerate(cfg["diameter_m"]):
        values = np.array([[float(r["optimal_error"]) for r in data
                            if float(r["diameter_m"])==d and float(r["half_angle_deg"])==a]
                           for a in angles])
        lo,m,hi=np.quantile(values,[.25,.5,.75],axis=1)
        c.fill_between(2*angles,lo,hi,color=colors[j],alpha=.19,linewidth=0)
        c.plot(2*angles,m,marker=["o","s","^"][j],ms=3.6,lw=1.3,markeredgewidth=.35,
               markeredgecolor="white",color=colors[j],label=f"{d} m diameter",clip_on=False)
    c.set_xscale("symlog",base=2,linthresh=1,linscale=.58)
    c.set(xticks=angles*2,xticklabels=["0","0.5","1","2","4","8","16","32"],
          xlim=(-.05,34),ylim=(-.004,.522),xlabel="Angle between views (degrees)",
          ylabel="Minimum error probability")
    c.yaxis.set_major_formatter(PercentFormatter(1))
    c.legend(loc="lower left",bbox_to_anchor=(.01,.022),fontsize=7)
    c.set_axisbelow(True)
    c.grid(axis="y",color="#dce1e6",linewidth=.5)
    out=ROOT/"local/04_训练输出/E000/graphics"
    out.mkdir(exist_ok=True,parents=True)
    for ext in ("pdf","svg","png"):
        fig.savefig(out/f"observability.{ext}",dpi=360,facecolor="white")
    fig.savefig(Path(__file__).with_name("observability.png"),dpi=250)
    plt.close(fig)


if __name__=="__main__":
    main()
