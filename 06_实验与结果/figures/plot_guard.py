"""E011 formal experiment. No retrospective estimator enters this figure."""
import csv

from plot_depth import BLUE, GRID, INK, MUTED, RED, RECORDS, np, plt, save, theme, verify_record


def draw():
    folder = RECORDS/"E011"
    verify_record(folder)
    def rows(name):
        with (folder/name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))
    levels = {(r["scenes"],r["method"]):r for r in rows("aggregate.csv")}
    checks = rows("tests.csv")
    if len(checks)!=64 or len(levels)!=60:
        raise ValueError("denominator")
    def col(field):
        return np.array([float(r[field]) for r in checks])
    theme()
    fig = plt.figure(figsize=(183/25.4,116/25.4))
    a,b,c,d = fig.subplots(2,2).ravel()
    fig.subplots_adjust(left=.146,right=.969,top=.913,bottom=.102,wspace=.52,hspace=.8)
    def title(ax, letter, text):
        ax.text(-.103, 1.138, letter, weight="bold", fontsize=10, transform=ax.transAxes)
        ax.text(0, 1.138, text, weight="bold", fontsize=8.1, transform=ax.transAxes)
    title(a,"a","Paired pits and hills")
    title(b,"b","Movement by scene type")
    title(c,"c","Mean error in strong texture")
    title(d,"d","Local harm in strong texture")
    order = np.argsort(col("improvement_m"))
    ix = np.arange(1,65)
    for field,style,color,tag,target in [
            ("improvement_m","o",BLUE,"vs. start",25),("increment_m","^",RED,"vs. one box",5)]:
        y = 1000*col(field)[order]
        a.scatter(ix, y, s=7, c=color, marker=style, lw=0, label=tag)
        a.axhline(target, lw=.7, ls=(0,(3,2)), c=color)
        a.text(66, target+1, str(target), fontsize=6.7, va="center", c=color)
    a.set(xlim=(0,65),ylim=(0,118),xticks=[1,16,32,48,64],yticks=[0,25,50,75,100],
          ylabel="MAE decrease  (mm)",xlabel="Group ranked by gain over start")
    a.legend(loc="upper left", ncol=2, bbox_to_anchor=(-.04,1.055),
             handletextpad=.25, columnspacing=.5, borderpad=.1)
    types = ["pit","hill","mid","weak","grey","null","up","down"]
    for j,key in enumerate(types):
        y = 7-j
        v = 100*float(levels[key,"guard"]["motion"])
        b.barh(y,v,height=.52,color=BLUE)
        b.text(v+.65,y,f"{v:.1f}" if v else "0", va="center", fontsize=6.8)
    h = 100*col("motion")
    b.plot([h.min(),h.max()],[7.92]*2,lw=1.2,c=INK,marker="|",ms=4)
    b.plot(h.mean(),7.92,marker="D",color=INK,ms=3.6)
    b.text(.55,7.92,"Pair range",va="center",fontsize=6.8)
    b.axvline(8, color=MUTED, ls=(0,(3,2)), lw=.7, ymax=.86)
    b.set(xlim=(0,29),xticks=[0,8,16,24],yticks=range(7,-1,-1),
          yticklabels=["Pit","Hill","Medium","Weak","Flat tone","Correct start","Twin +","Twin −"],
          ylim=(-.63,8.53),xlabel="Cells moved by guard  (%)")
    methods = ["initial","proposal","half","loose","single","guard"]
    tags = ["Start","Full GS","Half GS","Loose","One box","Guard"]
    for j, method in enumerate(methods):
        r = levels["strong",method]
        mae = float(r["mae_m"])
        damage = int(r["harmed"])
        if int(r["cells"])!=139392:
            raise ValueError("support")
        y = 5-j
        color = RED if damage else BLUE if method in ("single","guard") else MUTED
        c.plot([0,mae],[y,y],color=color,lw=1)
        c.scatter(mae,y,s=18,color=color)
        c.text(mae+.012,y,f"{mae:.3f}",fontsize=6.8,va="center")
        fraction = 100*damage/139392
        d.barh(y,fraction,height=.43,color=color)
        d.text(fraction+.23,y,format(damage,","),va="center",fontsize=6.8,color=color)
    for ax in (c,d):
        ax.set(yticks=range(5,-1,-1),yticklabels=tags,ylim=(-.6,5.65))
        ax.grid(axis="x", lw=.5, color=GRID)
    c.set(xlim=(0,.381),xticks=[0,.1,.2,.3],xlabel="Height MAE  (m)")
    d.set(xlim=(0,9.6),xticks=[0,2,4,6,8],xlabel="Cells worse than at start  (%)")
    save(fig,"guard","E011")


if __name__ == "__main__":
    draw()
