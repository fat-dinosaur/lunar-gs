"""Certified directions, interval tightening and estimator gains for E018."""
import csv
import json
from hashlib import sha256

from plot_depth import RECORDS, BLUE, INK, GRID, RED, MUTED, label, np, plt, save, theme, verify_record


def main():
    p = RECORDS/"E018"
    verify_record(p)
    s = (p/"summary.json").read_bytes()
    if sha256(s).hexdigest() != "abc424cb4e62659d36cefb757de68e217a0182ec9edb70c87f1597ba0d8b7dd8":
        raise RuntimeError("summary mismatch")
    with (p/"trials.csv").open(encoding="ascii",newline="") as f:
        rows = list(csv.DictReader(f))
    def col(k):
        return np.array([float(r[k]) for r in rows])
    t = json.loads(s)["strata"]
    labels = ["Step","Segments","Crater","Mixed","Weak","Flat"]
    nums = [t["8-10-"+k.lower()]["intervals"]["joint"]["directions"] for k in labels]
    if len(rows)!=64 or any(t["8-10-"+k.lower()]["n"]!=384 for k in labels):
        raise RuntimeError("strata mismatch")
    theme()
    fig, (a,b,c) = plt.subplots(1,3,figsize=(183/25.4,78/25.4),
                                gridspec_kw=dict(width_ratios=(.84,1,1)))
    fig.subplots_adjust(left=.092,right=.978,bottom=.255,top=.832,wspace=.51)
    for ax,tag,title in ((a,"a","Direction certified"), (b,"b","Width reduction"),
                         (c,"c","GS error reduction")):
        label(ax,tag,title,-.32 if ax is a else -.245)
        for x in ax.texts:
            x.set_y(1.12)
    y = np.arange(6)[::-1]
    a.set(xticks=[0,128,256,384],xlim=(0,384),ylim=(-.6,5.6),xlabel="Windows per texture")
    a.set_yticks(y,labels)
    a.tick_params(axis="y",length=0)
    a.spines["left"].set_visible(False)
    a.barh(y,[384]*6,color=GRID,height=.6)
    a.barh(y,nums,color=BLUE,height=.6)
    for j,n in zip(y,nums):
        a.text(max(16,n-12),j,str(n),color="white" if n else INK,weight="bold",
               ha="right" if n else "left",va="center")
    x = np.sort(1000*np.minimum.reduce([col(k+"_minus_joint") for k in ["cone","chord","dual"]]))
    b.set(xticks=[1,16,32,48,64],xlim=(-1,66),ylim=(0,6),xlabel="Groups, ranked by gain",
          ylabel="vs best single bound ($10^{-3}$ px)")
    b.axhline(1,c=MUTED,lw=.9,ls="--")
    b.scatter(np.arange(1,65),x,s=10,color=np.where(x>=1,BLUE,RED),lw=0)
    b.text(2,1.5,"Gate",color=MUTED,fontsize=7)
    u=1000*col("bspline_fit_p_minus_gs_fit_p")
    v=1000*col("mid_minus_gs_fit_p")
    c.set(xticks=[-.5,0,.5,1],xlim=(-.58,1.33),ylim=(-3.2,2.05),yticks=[-3,-2,-1,0,1,2],
          xlabel="vs B-spline ($10^{-3}$ px)",ylabel="vs midpoint (10$10^{-3}$ px)")
    c.fill_between([1,1.33],1,2.05,color="#C4DDDA")
    for z,colr,style in ((0,GRID,"-"),(1,MUTED,"--")):
        c.axhline(z,color=colr,lw=.8,ls=style)
        c.axvline(z,color=colr,lw=.8,ls=style)
    c.scatter(u,v,s=14,fc=RED,ec="white",lw=.4,zorder=3)
    for ax,s in [(a,"1,394 / 1,536 strong"),(b,"59 / 64 clear the gate"),(c,"0 / 64 enter the upper box")]:
        ax.text(.5,-.352,s,ha="center",weight="bold",fontsize=7,transform=ax.transAxes)
    save(fig,"motion","E018")


if __name__=="__main__":
    main()
