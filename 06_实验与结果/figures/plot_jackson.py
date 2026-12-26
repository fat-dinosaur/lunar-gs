"""E014-C official primary comparison and supplemental leave-one-orbit diagnostics."""
import csv
from hashlib import sha256
from plot_depth import RECORDS, BLUE, RED, GRID, INK, MUTED, label, np, plt, save, theme


def table(name, pin):
    p = RECORDS.parent/"reviews"/"R057"/(name+".csv")
    if sha256(p.read_bytes()).hexdigest() != pin:
        raise RuntimeError(name)
    with p.open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def main():
    orbits = table("orbits", "1b0041cf23f52aff7f873106267bb0ae00a25cb18531aef4771981d7cb7ac119")
    pairs = {r["pair"]:r for r in table(
        "pairs", "4c4f4e11d0ad9689af1d78ecf382ac49fb1862e37f4339e94b47050937d37cdc")}
    key = "common6:gs-prior"
    rows = [r for r in orbits if r["pair"]==key]
    if len(rows)!=16 or sum(int(r["n"]) for r in rows)!=2163:
        raise RuntimeError("different scene population")
    def vec(k):
        return np.array([float(r[k]) for r in rows])
    theme()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(183/25.4,97/25.4),
                            gridspec_kw=dict(width_ratios=(.74,1.1,1.02)))
    fig.subplots_adjust(top=.824,bottom=.202,left=.083,right=.983,wspace=.35)
    for ax,k,title,left in ((a,"a","Coverage",-.335),(b,"b","GS versus prior",-.18),
                            (c,"c","Leave one orbit out",-.18)):
        label(ax,k,title,left)
        for t in ax.texts:
            t.set_y(1.15)
    y=np.arange(16)[::-1]
    for ax in (a,b,c):
        ax.set(ylim=(-.65,15.65))
        ax.set_yticks(y, [r["orbit"] for r in rows] if ax is a else [])
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.hlines(y,*((0,100) if ax is a else (-4,4) if ax is b else (-3,25)),
                  lw=.5,color=GRID,zorder=0)
    a.set(xlim=(0,100),xticks=[0,50,100],xlabel="Original weight (%)",ylabel="LOLA orbit")
    a.axvline(50,c=MUTED,lw=.75,ls="--")
    a.barh(y,vec("coverage")*100,height=.52,color="#657F91")
    a.text(.48,-.295,f'Weighted total   {float(pairs[key]["coverage"])*100:.2f}%',
           transform=a.transAxes,ha="center",weight="bold",fontsize=7)
    b.axvline(0,c=INK,lw=.6)
    b.set(xlim=(-4,4),xticks=[-4,-2,0,2,4],xlabel="Contribution to gain (mm)")
    for k,sgn,col in [("minus_mm",-1,RED),("plus_mm",1,BLUE)]:
        b.barh(y,sgn*vec(k),height=.52,color=col)
    b.plot(vec("contribution_mm"),y,"o",c=INK,ms=3,mec="white",mew=.3)
    b.text(.5,-.295,f'Net gain   +{vec("contribution_mm").sum():.3f} mm',
           transform=b.transAxes,ha="center",weight="bold",fontsize=7)
    other=[r for r in orbits if r["pair"]=="common:p_gs-traditional"]
    if [r["orbit"] for r in other]!=[r["orbit"] for r in rows]:
        raise RuntimeError("orbit mismatch")
    gain=np.array([-float(r["loo_mm"]) for r in other])
    c.axvline(0,c=INK,lw=.65)
    c.axvline(10,c=MUTED,lw=.8,ls="--")
    c.scatter(vec("loo_mm"),y,c=np.where(vec("loo_mm")<0,RED,BLUE),s=15,zorder=3)
    c.plot(gain,y,"D",ms=3.8,color=INK)
    c.set(xlim=(-3,25),xticks=[0,10,20],xlabel="Remaining gain (mm)")
    c.text(.51,-.295,"4 of 16 GS gains turn negative",transform=c.transAxes,
           ha="center",weight="bold",fontsize=7)
    for ax,x,t,col in ((b,.24,"Loss",RED),(b,.76,"Gain",BLUE),
                       (c,.12,"GS vs prior",BLUE),(c,.76,"Plane vs gated GS",INK)):
        ax.text(x,1.04,t,color=col,ha="center",weight="bold",fontsize=7,transform=ax.transAxes)
    save(fig,"jackson","E014")


if __name__=="__main__":
    main()
