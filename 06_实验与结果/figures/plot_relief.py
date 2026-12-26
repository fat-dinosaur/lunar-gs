"""E019 registered evidence and R068 retrospective diagnostics."""
import csv
from hashlib import sha256
from plot_depth import RECORDS, BLUE, INK, GRID, RED, MUTED, label, np, plt, save, theme, verify_record


def read(path, pin):
    if sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("table changed")
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def main():
    d = RECORDS/"E019"
    verify_record(d)
    g = read(d/"trials.csv","c67d4df770221bdb91cd4f1c6d195d49f84c61e6205c63780f31e9214078d464")
    rows = read(RECORDS.parent/"replication/E019/receipts/trials.csv",
                "93dcff04b6b404a62d7b07865c2b44bda5dec051daaf83b977c6e9eb17623439")
    eg = read(RECORDS.parent/"reviews/R068/groups.csv",
              "cbd7d24f6405e40174695ddc2b6027dee7d8e473b99a746bd79659ce088bfa22")
    p = [r for r in rows if r["method"]=="soft" and r["level"][0] in "ab"]
    def ratio(k):
        return np.array([int(r[k+"_num"])/int(r[k+"_den"]) for r in p])
    x,y = ratio("recovery"),ratio("cert")
    lost=(x>=.25)&(y<.25)
    if len(p)!=256 or lost.sum()!=27 or np.any(x<y) or len(g)!=len(eg) or len(g)!=64:
        raise ValueError("denominator")
    theme()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(183/25.4,79/25.4),
                              gridspec_kw=dict(width_ratios=(1.19,1,1)))
    fig.subplots_adjust(left=.085,right=.987,top=.803,bottom=.262,wspace=.5)
    for ax,k,name in ((a,"a","Individual scenes"),(b,"b","Registered test"),(c,"c","Follow-up analysis")):
        label(ax,k,name,-.26 if ax is a else -.27)
        for u in ax.texts:
            u.set_y(1.224)
    a.set(xlim=(0,.8),ylim=(0,.8),xticks=[0,.25,.5,.75],yticks=[0,.25,.5,.75],
          xlabel="Realized recovery",ylabel="Certified minimum")
    a.fill_between([.25,.8],0,.25,color="#F7EDE7")
    a.plot([0,.8],[0,.8],color=GRID,lw=1)
    a.axhline(.25,ls="--",c=MUTED,lw=.7)
    a.axvline(.25,ls="--",c=MUTED,lw=.7)
    a.scatter(x,y,c=np.where(lost,RED,BLUE),s=9,lw=.25,edgecolor="white",alpha=.9,zorder=3)
    a.text(.6,.11,"27 gaps",ha="center",color=RED,weight="bold")
    a.text(.5,1.077,"Soft prior   ·   256 scenes",ha="center",transform=a.transAxes,fontsize=7)
    def count(rows,k):
        return sum(int(t[k]) for t in rows)
    values = [count(g,k) for k in ("trend_joint","soft_joint","soft_actual","registered_joint")]
    exp = [count(eg,k) for k in ("box","holes_joint","shift_fixed","shift_joint")]
    for ax,v,names,desc in ((b,values,["Trend","Soft","Soft¹","Exact²"],"Four scenes required per group"),
                            (c,exp,["Box","Holes","Shift³","Refit"],"Shared camera offsets")):
        yb=np.arange(4)
        ax.set(ylim=(0,68),xlim=(-.57,3.57),ylabel="Groups meeting criterion",
               yticks=[0,16,32,48,64])
        ax.set_xticks(yb,names,fontsize=6.8)
        ax.bar(yb,v,width=.64,color=[MUTED,BLUE,MUTED,MUTED] if ax is b else [MUTED]*3+[RED])
        ax.axhline(48,c=INK,ls="--",lw=.7)
        for i,h in enumerate(v):
            ax.text(i,h-5.6,str(h),va="center",ha="center",color="white",weight="bold")
        ax.text(.5,1.077,desc,transform=ax.transAxes,ha="center",fontsize=7)
    for ax,s in ((a,"Diagonal marks equality"),(b,"¹ Actual only    ² Template family"),
                 (c,"³ Original map, tighter bound")):
        ax.text(.5,-.338,s,transform=ax.transAxes,fontsize=7,ha="center")
    save(fig,"relief","E019")


if __name__=="__main__":
    main()
