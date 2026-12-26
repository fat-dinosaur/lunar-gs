"""E026. A global group tally overstates practical utility on the same relief.

Show predeclared tests and the post hoc joint diagnostic separately. All
curves and bars are counts, with no independence assumption across scenes.
"""
import sys
from pathlib import Path
from plot_depth import BLUE, RED, INK, GRID, MUTED, theme, np, plt, label, save

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"replication/E026"))
from diagnostics import build
from archive26 import HERE, records


def plot():
    data=build()
    if data!=records.read_json(HERE/"diagnostics.json"):
        raise ValueError("mismatch")
    d=data["results"]
    theme()
    fig=plt.figure(figsize=(183/25.4,91/25.4))
    a=fig.add_axes([.15,.225,.332,.574])
    b=fig.add_axes([.612,.225,.364,.574])
    label(a,"a","Group criteria",-.19)
    label(b,"b","Full-data update by terrain",-.18)
    methods=("calibrated","full","gs_coarse")
    rows=("useful","central","shape","joint")
    for j,(name,col) in enumerate(zip(methods,(MUTED,BLUE,"#A58252"))):
        counts=[d[name]["votes"][k] for k in rows]
        for k,v in enumerate(counts):
            y=k+(j-1)*.237
            a.barh(y,v,color=col,height=.203,lw=0)
            a.text(v+1.35,y,str(v),ha="left",va="center",color=col,fontsize=7,weight="bold")
    a.set(yticks=range(4),yticklabels=["Global","With centre","With shape","Same scenes*"],
          xticks=[0,16,32,48,64],xlim=(0,72),ylim=(3.49,-.5),xlabel="Passing groups (of 64)")
    a.axhline(2.5,lw=.7,ls=(0,(3,3)),color=MUTED)
    a.grid(axis="x",color=GRID,lw=.5)
    for x,c,t in [(0,MUTED,"Split"),(.20,BLUE,"Full data"),(.53,"#896731","Broad Gaussian")]:
        a.text(x,1.006,t,transform=a.transAxes,color=c,fontsize=6.95,weight="bold")
    fams=("crater","rim","rough")
    for j,(fam,name) in enumerate(zip(fams,("Crater","Scarp","Rough"))):
        count=d["full"]["by_family"][fam]
        n=count["useful"]
        i=count["joint"]
        loss=count["attenuation"]
        assert i+loss<=n
        b.barh(j,128,color="#E8ECEF",height=.51)
        for x,w,c in ((0,i,BLUE),(i,n-i-loss,"#8396A8"),(n-loss,loss,RED)):
            b.barh(j,w,left=x,color=c,height=.51)
            if w>=12:
                b.text(x+w/2,j,str(w),color="white",fontsize=7,weight="bold",ha="center",va="center")
        b.text(n+3,j,f"{n} gains",va="center",ha="left",color=INK,fontsize=7)
        b.text(0,j-.375,f"{name}   {i} joint, {loss} attenuated",va="center",ha="left",fontsize=7.2)
    b.set(xlim=(0,128),ylim=(2.49,-.67),xticks=[0,32,64,96,128],yticks=[],
          xlabel="Scenes (of 128 per terrain)")
    for x,c,t in [(0,BLUE,"Joint"),(.21,"#536779","Other gains"),(.60,RED,"Attenuated")]:
        b.text(x,1.006,t,transform=b.transAxes,color=c,fontsize=6.95,weight="bold")
    for ax in (a,b):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=5)
    fig.text(.037,.034,"* Post hoc. At least two of six scenes must meet both centre and shape criteria in the same scene pair.",
             fontsize=7,color=MUTED)
    save(fig,"relief26","E026_figures")


if __name__=="__main__":
    plot()
