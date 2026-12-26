"""E025 figure. Split two-loss gains from regressions and show the group denominator.

Uses the official report, not the later morphology diagnostic. Nominal, midpoint
and stress share 64 draws within each terrain. Counts do not imply independent
replicates across panels. A stop counts neither as a gain nor as a regression.
"""
from plot_depth import (BLUE, RED, INK, GRID, MUTED, RECORDS, read_json, verify_record,
                        theme, np, plt, label, save)


def figure():
    src = RECORDS/"E025"
    verify_record(src)
    j = read_json(src/"summary.json")
    assert (j["n"], j["scenes"]) == (64, 768)
    det = j["details"]
    theme()
    fig = plt.figure(figsize=(183/25.4, 96/25.4))
    a, b, c = [fig.add_axes(x) for x in ((.168,.24,.198,.566),(.438,.24,.198,.566),
                                          (.778,.24,.193,.566))]
    methods = [("wiener","DCT shrinkage"),("gs_coarse","Broad Gaussian"),
               ("paired","Nominal split"),("guard","Full interval"),
               ("calibrated","Screened Gauss."),("control","Screened tent")]
    for ax, regime, letter, head in [(a,"nominal","a","Nominal noise"),
                                     (b,"stress","b","Stress noise")]:
        label(ax,letter,head,-.16)
        ax.axvline(0., lw=.65, color=INK)
        for i,(m,_) in enumerate(methods):
            row = det[regime]["all"][m]
            assert row["n"] == 256
            for field,sign,col in (("worse",-1,RED),("useful",1,BLUE)):
                v = row[field]
                ax.barh(i, sign*v, height=.59, color=col, linewidth=0)
                inside = v >= 110
                ha = "left" if (sign>0) != inside else "right"
                ax.text(sign*(v+(-10 if inside else 9)), i, str(v), ha=ha, va="center",
                        color="white" if inside else col, fontsize=7.0, weight="bold")
        ax.set(xlim=(-269,269), ylim=(5.55,-.55), xticks=[-256,-128,0,128,256],
               xticklabels=["256","128","0","128","256"], xlabel="Scenes (of 256)")
        ax.set_yticks(range(6), [n if ax is a else "" for _,n in methods])
        ax.tick_params(axis="y",length=0,pad=5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color=GRID,lw=.55)
        ax.tick_params(axis="x",labelsize=6.4)
        for x,txt,color in [(.24,"Regression",RED),(.76,"Gain",BLUE)]:
            ax.text(x,1.008,txt,ha="center",color=color,transform=ax.transAxes,fontsize=7)
    label(c,"c","Screened Gaussian",-.17)
    c.text(0,1.008,"Stress noise",color=MUTED,transform=c.transAxes,fontsize=7)
    names=["Smooth","Crater","Scarp","Rough"]
    for i,fam in enumerate(("smooth","crater","rim","rough")):
        rec=det["stress"][fam]["calibrated"]
        assert rec["n"] == 64 and rec["worse"] == 0 and rec["action"] >= rec["useful"]
        c.barh(i,64,color=GRID,height=.54)
        c.barh(i,rec["action"],color=MUTED,height=.54)
        c.barh(i,rec["useful"],color=BLUE,height=.54)
        c.text(rec["action"]+2,i,f'{rec["useful"]} / {rec["action"]}',va="center",fontsize=7)
    c.set(xlim=(0,64),ylim=(3.72,-.72),xticks=[0,16,32,48,64],xlabel="Scenes (of 64)")
    c.set_yticks(range(4),names)
    c.tick_params(axis="y",length=0)
    c.spines["left"].set_visible(False)
    c.text(.5,.018,"Gains / updates",ha="center",color=INK,transform=c.transAxes,fontsize=7)
    fig.text(.044,.028,"Gain requires both losses to fall by at least 1% and more than "
             r"$10^{-8}$ m². A rise above $10^{-10}$ m² in either loss is a regression.",
             color=MUTED,fontsize=6.9)
    save(fig,"risk25","E025_figures")


if __name__ == "__main__":
    figure()
