"""E009 predeclared gates; E010 paired costs and conditional risk, never pooled."""
import csv
from pathlib import Path
import sys
from plot_depth import (BLUE, RED, GRID, INK, MUTED, ROOT, RECORDS, np, plt, label, save,
                        theme, read_json, verify_record)

R = RECORDS.parent/"replication"
sys.path.insert(0,str(R))
from tabular import restore, check


def rows(p):
    with p.open(encoding="ascii",newline="") as f:
        return list(csv.DictReader(f))


def proof9():
    ref=RECORDS/"E009"
    verify_record(ref)
    data=rows(ref/"trials.csv")
    d=read_json(ref/"summary.json")["paired"]
    fig,(a,b)=plt.subplots(1,2,figsize=(183/25.4,76/25.4),gridspec_kw={"width_ratios":[1.18,1]})
    fig.subplots_adjust(left=.132,right=.971,top=.826,bottom=.20,wspace=.49)
    label(a,"a","Passed each condition",-.31)
    label(b,"b","Paired error reduction",-.285)
    items=["L","J","abs_P","abs_M","abs_F","MAE"]
    tick=["Pair (L)","Mean (J)","Pit","Mimic","Backdrop","Map MAE"]
    y=np.arange(6)[::-1]
    for ax in (a,b):
        ax.set_yticks(y,tick)
        ax.set_ylim(-.55,5.6)
        ax.grid(axis="x",color=GRID,lw=.5)
    for mode,delta,col,marker in [("default",.14,BLUE,"o"),("marginal",-.14,RED,"s")]:
        for i,k in zip(y,items):
            key=mode+"_"+k
            n=sum(key not in r["failure"].split("|") for r in data)
            a.hlines(i+delta,0,n,lw=1,color=col)
            a.plot(n,i+delta,marker=marker,color=col,ms=4)
            a.text(n+1.35,i+delta,str(n),color=col,fontsize=6.6,va="center")
            lo,hi=np.array(d[key]["interval"])*1000
            b.hlines(i+delta,lo,hi,color=col,lw=1.2)
            b.plot(d[key]["mean"]*1000,i+delta,marker=marker,color=col,ms=4)
    a.set(xlim=(0,45),xticks=[0,10,20,30,40],xlabel="Terrain blocks (out of 40)")
    b.axvline(0,color=INK,lw=.65)
    b.set(xlim=(-24,24),xticks=[-20,-10,0,10,20],xlabel="Inverse − layered (mm)")
    b.scatter([20,10,-10,-10,-10,-10],y,s=22,color=INK,marker="|",lw=1.3)
    handles=[a.plot([],[],c=c,marker=m,ls="none",label=t)[0]
             for c,m,t in [(BLUE,"o","Default"),(RED,"s","Eight settings"),(INK,"|","Minimum gain (b)")]]
    fig.legend(handles=handles,ncol=3,bbox_to_anchor=(.54,.003),loc="lower center",
               borderaxespad=0,handletextpad=.05,columnspacing=2.6)
    save(fig,"gates","E009")


def costs():
    ref=RECORDS/"E010"
    verify_record(ref)
    path=R/"E010"
    tables=restore(path/"raw_tables",read_json(path/"raw_summary.json")["table_sha256"])
    case={}
    for r in csv.DictReader(tables["cases.csv"].decode("ascii").splitlines()):
        if r["kind"]=="pit" and r["method"] in ("gs","normalized"):
            case[int(r["seed"]),r["angle_deg"],r["init"],r["method"],r["side"]]=float(r["mae_m"])*1000
    sample=rows(ref/"trials.csv")
    angles=["0","37","90"]
    start=["zero","plus","minus"]
    def field(name,scale=1.e3):
        return np.array([float(r[name])*scale for r in sample])
    def diff(s,a,z,k):
        def loss(m):
            return case[int(s["seed"]),a,z,m,k]
        return loss("normalized")-loss("gs")
    def span(side):
        return np.array([[[diff(r,a,z,side) for a in angles] for z in start] for r in sample])
    plane,pit=map(span,("plane","pit"))
    worst=field("worst_pit_increase_m")
    check(np.max(np.abs(worst-pit.max(axis=(1,2))))<1.e-10, "pit sign")
    print("pit mm",pit.min(),pit.mean(),pit.max(),(pit>0).sum())
    print("plane mm",plane.min(),plane.mean(),plane.max(),(plane>0).sum())
    print("per-start mean",plane.mean(axis=(0,2)),pit.mean(axis=(0,2)))
    theme()
    fig,axes=plt.subplots(2,2,figsize=(183/25.4,134/25.4))
    fig.subplots_adjust(left=.106,right=.97,top=.92,bottom=.106,wspace=.37,hspace=.63)
    a,b,c,d=axes.flat
    label(a,"a","False relief on a flat surface",-.21)
    label(b,"b","Signal along the true height change",-.19)
    label(c,"c","Cost on simulated pits",-.21)
    label(d,"d","Ranking depends on the test mix",-.19)
    ys=np.arange(1,97)
    for k,col,m,txt in [("control_shift_m",MUTED,"^","Integer shift"),("phase_shift_m",RED,"s","Fractional shift"),
                         ("min_flat_gap_m",BLUE,"o","Removing layers")]:
        v=field(k)
        a.plot(np.sort(v),ys,marker=m,c=col,ms=2.2,lw=1,label=txt)
    a.set(xscale="log",xlim=(5.e-5,30),ylim=(0,100),yticks=[0,24,48,72,96],
          xlabel="Magnitude (mm, log scale)",ylabel="Cumulative phase count")
    a.legend(loc="upper left",bbox_to_anchor=(.215,.96),fontsize=6.5,handlelength=1.2)
    a.grid(axis="x",color=GRID,lw=.55)
    for k,col,m,txt in [("max_abs_weak",RED,"s","Weak, maximum |gain|"),
                         ("min_strong",BLUE,"o","Strong, minimum gain")]:
        b.plot(np.sort(field(k,1)),ys,marker=m,c=col,ms=2.4,lw=1,label=txt)
    b.legend(loc="upper center",bbox_to_anchor=(.465,.98),fontsize=6.5,handlelength=1.)
    b.set(xlim=(-.04,.7),xticks=[0,.2,.4,.6],ylim=(0,100),yticks=[0,24,48,72,96],
          xlabel="Projected gain (1 = correct response)",ylabel="Cumulative phase count")
    for x in (.1,.5):
        b.axvline(x,color=MUTED,lw=.65,ls="--")
    colors=(BLUE,RED,"#68528D")
    for j,(col,name) in enumerate(zip(colors,("Zero","Positive","Negative"))):
        m="os^"[j]
        for i in range(3):
            x=i+.2*(j-1)
            v=pit[:,j,i]
            c.vlines(x,v.min(),v.max(),color=col,lw=1.3)
            c.scatter(x,v.mean(),marker=m,color=col,s=20)
        x=np.linspace(0.,1,101)
        f,g=plane[:,j].mean(),pit[:,j].mean()
        d.plot(x,f*(1-x)+g*x,c=col,marker=m,markevery=[0,50,100],ms=4,lw=1.4,label=name)
        print(start[j],"break-even",f/(f-g),"balanced",(f+g)/2)
    c.set(xlim=(-.5,2.5),ylim=(-.3,10.5),xticks=[0,1,2],xticklabels=["0°","37°","90°"],
          xlabel="Stereo direction",ylabel="Change in pit MAE (mm)")
    c.axhline(0,color=INK,lw=.65)
    c.grid(axis="y",color=GRID,lw=.5)
    d.axhline(0,color=INK,lw=.65)
    d.axvline(.5,color=MUTED,lw=.6,ls="--")
    d.set(xlim=(-.04,1.04),ylim=(-14.7,9),xticks=[0,.25,.5,.75,1],xlabel="Fraction of pits",
          ylabel="Change in mixed MAE (mm)")
    d.grid(axis="y",color=GRID,lw=.5)
    d.text(.025,.92,"Layered better",transform=d.transAxes,fontsize=6.7)
    d.text(.58,.07,"Layer-free better",transform=d.transAxes,fontsize=6.7)
    h,l=d.get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",bbox_to_anchor=(.535,.003),ncol=3,
               borderaxespad=0,handletextpad=.5,columnspacing=2.2)
    save(fig,"twins","E010")


if __name__=="__main__":
    theme()
    proof9()
    costs()
