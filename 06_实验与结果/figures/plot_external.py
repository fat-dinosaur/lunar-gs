"""LROC vs LALT. Show residuals, the scale of method differences and every registered shift."""
import csv
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from plot_depth import BLUE, RED, INK, GRID, MUTED, plt, theme, save, verify_record, read_json, RECORDS

DAY=("20080312","20080326","20080629")
SHORT=("12 Mar","26 Mar","29 Jun")


def title(ax,letter,main,x=-.18,y=1.11):
    ax.text(x,y,letter,transform=ax.transAxes,weight="bold",fontsize=10)
    ax.text(0.,y,main,transform=ax.transAxes,weight="bold",fontsize=8)


def make():
    folder=RECORDS/"E007"
    verify_record(folder)
    q=read_json(folder/"summary.json")
    with (folder/"trials.csv").open(encoding="utf8",newline="") as src:
        pts=[r for r in csv.DictReader(src) if r["method"]=="gs"]
    assert len(pts)==154
    theme()
    fig=plt.figure(figsize=(183/25.4,135/25.4))
    a=fig.add_axes([.098,.558,.447,.349])
    b=fig.add_axes([.693,.558,.282,.349])
    c=fig.add_axes([.145,.130,.830,.248])
    title(a,"a","Gaussian height minus LALT reading",-.174)
    a.set(ylabel="Radial difference (m)",ylim=(-156,66),yticks=(-120,-80,-40,0,40),xlim=(-2,161))
    a.grid(axis="y",color=GRID,lw=.48)
    a.axhline(0,color=MUTED,lw=.6)
    midpoint=[]
    offset=0
    for k,day in enumerate(DAY):
        rows=[r for r in pts if r["id"].startswith(day)]
        y=np.array([float(r["residual_m"]) if r["residual_m"] else np.nan for r in rows])
        x=offset+np.arange(len(y))
        keep=np.array([r["guard40"]=="True" for r in rows])
        ok=np.isfinite(y)
        assert (int(ok.sum()),int(keep.sum()))==(q["point"]["n"][day],q["protected"]["point"]["n"][day])
        assert abs(np.nanmean(abs(y))-q["point"]["by_pass"][day]["gs"]["mae_m"])<1.e-8
        if offset:
            a.axvline(offset-2,color=MUTED,lw=.6,linestyle=":")
        a.scatter(x[keep],y[keep],s=6,c=BLUE,edgecolors="none",label="Full support" if not k else None)
        other=ok&~keep
        a.scatter(x[other],y[other],s=12,marker="o",facecolors="none",edgecolors=RED,lw=.8,
                  label="Nominal only" if not k else None)
        a.scatter(x[~ok],np.full(sum(~ok),-148.),marker="|",s=20,c=INK,lw=.75,
                  label="Missing" if not k else None)
        midpoint.append((x[0]+x[-1])/2)
        offset+=len(y)+3
    a.set_xticks(midpoint,[lab+f"  {q['point']['n'][d]}/{q['coverage'][d]['planned']}"
                            for lab,d in zip(SHORT,DAY)])
    a.tick_params(axis="x",length=0,pad=4,labelsize=7.0)
    a.legend(loc="lower left",bbox_to_anchor=(.015,.103),labelspacing=.37,borderpad=.3,
             frameon=True,edgecolor="none",facecolor="white",framealpha=1.,
             borderaxespad=0,handletextpad=.35,handlelength=1,fontsize=6.8)
    title(b,"b","MAE relative to Gaussian",-.31)
    b.set_xlim(-8,10)
    b.set_xticks([-8,-4,0,4,8])
    b.set_xlabel("Control − Gaussian (mm)")
    b.axvline(0,ymax=.81,lw=.6,color=INK)
    b.set_yticks([3,2,1,0],["Stereo","Prior","Inverse","Joint"])
    b.set_ylim(-.55,4.35)
    b.tick_params(axis="y",length=0)
    b.grid(axis="x",color=GRID,lw=.48)
    for y,name in zip((3,2,1,0),("stereo","prior","inverse","joint")):
        for part,dy,color,marker,lab in [(q,.095,MUTED,"o","Nominal, 135"),(q["protected"],-.095,BLUE,"^","Full, 131")]:
            x=1000*part["point"]["equal_pass_gain_m"][name]
            b.plot([0,x],[y+dy,y+dy],lw=.95,color=color)
            b.plot(x,y+dy,marker,lw=0,mec=color,mfc=color,ms=3.7,label=lab if y==3 else None)
    b.legend(loc="upper center",ncol=2,fontsize=6.65,handletextpad=.3,handlelength=.9,
             frameon=True,edgecolor="none",facecolor="white",framealpha=1.,
             borderaxespad=.18,columnspacing=.65)
    title(c,"c","Inverse minus Gaussian MAE over all registered footprint positions (mm)",-.151,1.28)
    val=1000*np.array([q["sensitivity"]["pressure_"+kind][d]["gain_m"]["inverse"]
                       for kind in ("point","edge") for d in ("20","40","60")])
    assert val.shape==(6,17) and np.isfinite(val).all()
    cm=LinearSegmentedColormap.from_list("gain",["#AC401D","#F5F6F4","#0B7284"])
    c.imshow(val,aspect="auto",interpolation="nearest",cmap=cm,norm=TwoSlopeNorm(0,-19,19))
    for i in range(6):
        for j in range(17):
            v=val[i,j]
            label=f"{v:.1f}".replace("-","−")
            if abs(v)<.05:
                label="+ε" if v>=0 else "−ε"
            c.text(j,i,label,ha="center",va="center",fontsize=6.25,
                   weight="bold" if v<0 else "normal",color="white" if abs(v)>=11.4 else (RED if v<0 else INK))
    c.set_yticks(range(6),["Point  20 m","40 m","60 m","Pair  20 m","40 m","60 m"])
    dirs=["E","SE","S","SW","W","NW","N","NE"]
    c.set_xticks(range(17),["0"]+dirs*2)
    c.tick_params(axis="both",length=0,pad=4,labelsize=6.9)
    for spine in c.spines.values():
        spine.set_visible(False)
    for x in (.5,8.5):
        c.axvline(x,color="white",lw=2)
    c.axhline(2.5,color="white",lw=2)
    for j in (1,4):
        c.add_patch(Rectangle((-.46,j-.45),.92,.9,lw=.8,edgecolor=INK,facecolor="none"))
    for j,txt in ((0,"Base"),(4.5,"10 m shift"),(12.5,"50 m shift")):
        c.text(j,1.06,txt,ha="center",fontsize=7,transform=c.get_xaxis_transform())
    fig.text(.145,.031,"Negative values favour inverse matching.   Positive values favour Gaussian.   |ε| < 0.05 mm.",
             fontsize=7,color=INK)
    save(fig,"external","E007")


if __name__=="__main__":
    make()
