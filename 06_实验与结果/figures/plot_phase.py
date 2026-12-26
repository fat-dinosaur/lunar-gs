"""E015. A high local convergence order cannot guarantee the sign of a height step."""
import csv
from hashlib import sha256
from plot_depth import BLUE,RED,GRID,INK,MUTED,ROOT,RECORDS,np,plt,label,save,theme,read_json

def verified(p,h):
    if sha256(p.read_bytes()).hexdigest()!=h:
        raise ValueError(p.name)


def main():
    root=RECORDS.parent/"replication/E015/pressure"
    verified(root/"receipt.json","3fa8242658ca35b441370042a20b7ca904d5ff93388e860813df98dbd33dcd50")
    verified(root/"grid.csv",read_json(root/"receipt.json")["outputs"]["grid.csv"])
    with (root/"grid.csv").open(encoding="ascii",newline="") as f:
        rows=[x for x in csv.DictReader(f) if x["quantity"]=="response"]
    report=RECORDS.parent/"reviews/R044/pressure.txt"
    verified(report,"3bd1def57acb11cd24f262fe09ac9b4a3d8444d726c8dc2502f5454aef9a2042")
    data=report.read_text(encoding="utf-8").splitlines()
    state=None
    steps={}
    for line in data:
        t=line.split()
        if line.startswith("h n "):
            state=(float(t[2]),int(t[3]))
        elif line.startswith("both first J"):
            steps[state]=float(t[8])*1000
        elif line.startswith("120 None nodes/negative"):
            steps["signed"]=float(t[-1])*1000
        elif line.startswith("spline J0/flip"):
            steps["spline"]=float(t[-1])*1000
    def curve(method,part="center"):
        return np.array([float(x["rmse"]) for x in rows if x["method"]==method and x["group"]==part])
    theme()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(183/25.4,71/25.4),gridspec_kw={"width_ratios":[1,.90,1.1]})
    fig.subplots_adjust(left=.069,right=.978,bottom=.23,top=.825,wspace=.67)
    label(a,"a","Local order",-.255)
    label(b,"b","Sampling matters",-.36)
    label(c,"c","A single height step",-.355)
    X=np.arange(2,12)
    a.axvspan(1.75,5.05,color="#EAF2F4")
    a.axhline(3,color=MUTED,lw=.7,ls=(0,(3,2)))
    for name,tag,col,m in (("positive","9 moments",BLUE,"o"),("center2","2 moments",RED,"s")):
        seq=curve(name)
        a.plot(X,np.log2(seq[:-1]/seq[1:]),marker=m,ms=3,color=col,lw=1.1,label=tag)
    a.set(ylim=(2.35,4.14),xlim=(1.75,11.28),xticks=[2,5,8,11],yticks=[2.5,3,3.5,4])
    a.set_xlabel(r"Refinement  $k$   ($h=2^{-k}$ m)")
    a.set_ylabel("Order of response error")
    a.legend(loc="lower left",fontsize=6.7,handlelength=1.1,borderpad=.18)
    names=["positive","short","center2","cubic2","spline"]
    y=np.arange(5)[::-1]
    for i,n in zip(y,names):
        end=[curve(n,p)[4]*1e7 for p in ("center","area")]
        b.plot(end,[i]*2,c="#9EADB7",lw=1,zorder=0)
    for p,word,col,m in (("center","Point",BLUE,"o"),("area","Area",RED,"s")):
        b.plot([curve(n,p)[4]*1e7 for n in names],y,ls="none",marker=m,c=col,label=word)
    b.set(xlim=(-.1,4.2),xticks=[0,2,4],ylim=(-1.4,4.6))
    b.set_yticks(y,["9 mom.","Short","2 mom.","Cubic","Ray B"])
    b.tick_params(axis="y",length=0,pad=3)
    b.grid(axis="x",color=GRID,lw=.6)
    b.set_xlabel(r"RMSE  ($10^{-7}$)")
    b.legend(loc="lower center",ncol=2,fontsize=6.4,handletextpad=.3,columnspacing=.7,
             handlelength=.7,borderpad=.1)
    c.axvline(10,color=INK,lw=.85,ls=(0,(3,2)))
    c.axvline(0,color=INK,lw=.68)
    values=np.array([steps[(.5,3)],steps[(.5,13)],steps["spline"],steps["signed"],steps[(.25,3)]])
    c.barh(y,values,color=[RED if v<0 else BLUE for v in values],height=.48)
    c.set_yticks(y,["9 mom.","13 × 13","Ray B","Sinc","Half h"])
    c.tick_params(axis="y",length=0,pad=3)
    c.set(xlim=(-9,11.2),xticks=[-5,0,5,10],ylim=(-1.4,4.6))
    c.set_xlabel("Estimated step (mm)")
    for i,v in zip(y,values):
        c.text(.55 if v<0 else -.55,i,f"{v:+.2f}".replace("-","−"),
               ha="left" if v<0 else "right",va="center",size=6.8)
    c.text(9.4,-1.08,"Truth  +10",ha="right",fontsize=6.7)
    save(fig,"phase","E015")


if __name__=="__main__":
    main()
