"""EIMMARTA D5 losses, grouped by orbit. Keep coverage on the same row as effects."""
from plot_depth import BLUE, RED, INK, GRID, MUTED, label, np, plt, RECORDS, save, theme, verify_record
import csv

def main():
    data = RECORDS.parent/"replication/E022/settlement"
    verify_record(RECORDS/"E022")
    with (data/"strata.csv").open(encoding="utf-8") as f:
        table = {(int(r["orbit"]), r["mask"], r["method"]): r for r in csv.DictReader(f)
                 if r["kind"] == "same" and r["readout"] == "disc"}
    obs = sorted(set(k[0] for k in table))
    def col(method, mask="common", v="service5"):
        return np.array([float(table[o, mask, method][v]) for o in obs])
    weight = 100 * col("gs", v="coverage")
    gain = (col("prior","common6")-col("gs","common6"))*1000
    gain4 = np.array([(col(m)-col("traditional"))*1000 for m in ("gs","prior","p_gs","stereo")])
    assert len(obs)==13 and abs(weight.mean()-100*2453/2912)<1.e-9
    assert abs(gain.mean()-1.14062373886)<1.e-8 and np.min(gain4)>10
    assert np.allclose(gain4.mean(1),[31.963,33.104,32.632,43.937],atol=.0006,rtol=0.)
    print(gain.min(), gain.max(), gain4.min(), gain4.max())
    theme()
    fig=plt.figure(figsize=(183/25.4,95/25.4))
    a,b,c=fig.subplots(1,3,gridspec_kw={"width_ratios":[.82,1.1,1.48]})
    fig.subplots_adjust(left=.093,right=.978,top=.814,bottom=.195,wspace=.31)
    label(a,"a","D5 coverage",-.335)
    label(b,"b","GS vs prior",-.2)
    label(c,"c","Robust plane vs four methods",-.15)
    y=np.arange(13)
    for ax in (a,b,c):
        ax.spines["left"].set_visible(False)
        ax.set_ylim(13.92,-.72)
        ax.set_yticks([])
        for j in y[::2]:
            ax.axhspan(j-.50,j+.50,color="#f1f5f6",lw=0,zorder=-3)
        ax.axhline(12.75,c=GRID,lw=.8,zorder=-3)
    a.set_yticks([*y,13.35],[*map(str,obs),"Mean"],fontsize=7)
    a.get_yticklabels()[-1].set_weight("bold")
    a.tick_params(axis="y",length=0,pad=4)
    a.set_xlim(0,102)
    a.set_xticks([0,25,50,75,100])
    a.barh(y,100,color=GRID,height=.47)
    a.barh(y,weight,color=MUTED,height=.47)
    a.barh([13.35],[weight.mean()],height=.47,color=INK)
    a.set_xlabel("Eligible weight (%)")
    a.text(.88,.022,f"{weight.mean():.1f}",transform=a.transAxes,ha="left",fontsize=6.8,weight="bold")
    end=max(15,5*np.ceil(np.max(np.abs(gain))/5))
    b.set_xlim(-end-1,end+1)
    b.axvline(0,color=INK,lw=.65)
    b.axvline(10,color=MUTED,lw=.65,ls="--")
    for j,v in enumerate(gain):
        color=BLUE if v>=0 else RED
        b.plot([0,v],[j,j],lw=1.1,color=color)
        b.plot(v,j,"o",ms=4,color=color)
    b.plot(gain.mean(),13.35,"D",ms=4.1,color=INK)
    b.text(-2.2,13.35,"+1.14",va="center",ha="right",fontsize=6.9,weight="bold")
    b.set_xlabel("Loss reduction (mm)")
    c.set_xlim(0,10*np.ceil(gain4.max()/10)+1)
    c.axvline(10,color=MUTED,lw=.65,ls="--")
    for j,vec in enumerate(gain4.T):
        c.plot([vec.min(),vec.max()],[j,j],color=MUTED,lw=1.1)
    for h, (style, name, colr, dy) in enumerate(zip(("o","s","^","D"),
            ("GS","Prior","Gated GS","Stereo"),(BLUE,"#95712b","#785185",RED),(-.14,-.04,.13,.04))):
        c.plot(gain4[h],y+dy,style,ms=3.8,c=colr,mec="white",mew=.35,label=name)
        c.plot(gain4[h].mean(),13.35+dy,style,ms=4.5,c=colr,mec="white",mew=.35)
    c.set_xlabel("Loss reduction (mm)")
    c.legend(ncol=4,loc="lower center",bbox_to_anchor=(.50,1.00),handlelength=.72,
             handletextpad=.23,columnspacing=.70,fontsize=6.35,borderaxespad=0.)
    fig.text(.084,.829,"Orbit",fontsize=6.8,color=MUTED,ha="right")
    fig.text(.093,.027,"Positive values favour the named estimator. Dashed lines mark the 10 mm criterion for the orbit mean.",fontsize=6.7,color=MUTED)
    save(fig,"eimmart","E022")

if __name__=="__main__":
    main()
