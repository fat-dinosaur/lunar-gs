"""封存候选后的人工包诊断。真值只计分，不入模型和候选。"""
import json
import sources as s
from sources import np,check

SEAL="e224058b88ee1fad25fdde6d87c898ce8acd3a1220b4d7f75affced22c9c82ca"
TRUTH=("82ca4420df1173c117f0266c1d6a8ebda85dea81eee2c85bd335c2cd1cc4bb45",
       "57eb0a5dd76074a44f1c1bd299f65ec7a4c71d1cfdf9c0b3a9886a0c2584d088",
       "3e213a6198d06a359f6f01aef3557d3069162f9b0d6159a8c95e1a839266cdcb")


def load(root,n,lon,lat):
    check(n in (1,2,3),"开发包")
    path=root/"local/lalt_sim/dev"/str(n)/"truth.npz"
    check(s.digest(path)==TRUTH[n-1],"开发包真值散列")
    with np.load(path,allow_pickle=False) as t:
        check(t["lon_E"]==lon and t["lat_N"]==lat and t["spacing_m"]==2,"格点不同")
        h=t["height_m"]
        check(h.shape==(97,97) and np.isfinite(h).all(),"形状")
        return h,float(t["row_bias_px"])


def signed(views,images,truth,bias):
    import dense,sweep
    e,y=dense.grid()
    ray=views[0].grid.radial(e,y)
    q=[v.project(ray,truth) for v in views]
    left=images[0].sample(q[0])
    result=[]
    for b in (bias,-bias,0.):
        right=images[1].sample(q[1],b)
        result.append(float(sweep.correlation(left,right)))
    return result


def stats(n,k,pred,truth):
    ok=np.isfinite(pred)
    x=abs(pred[ok]-truth[ok])
    delta=np.where(ok,pred-truth,np.nan)
    diff=np.concatenate([np.diff(delta,axis=i).ravel() for i in (0,1)])
    edges=diff[np.isfinite(diff)]
    return dict(dev=n,mask=k,count=int(ok.sum()),lost=int(ok.size-ok.sum()),
                mae=float(x.mean()) if x.size else None,
                p95=float(np.percentile(x,95)) if x.size else None,
                gt2=int((x>2).sum()),gt5=int((x>5).sum()),edges=len(edges),
                edge_mae=float(abs(edges).mean()) if len(edges) else None)


def dev(root,n,models,record):
    import geometry,dense
    lon,lat,images=s.sample(root,n)
    views=geometry.build(models,lon,lat)
    q=record["balanced"]["refined"][0]
    a=dense.initial(views,images,q["height_m"],q["bias_px"])
    check(s.fields(a)==record["dense"],"未复现稠密输入")
    truth,b=load(root,n,lon,lat)
    ref,raw,score,gap,good=a["plane"],a["raw"],a["peak"],a["gap"],a["stereo"]
    coeff=a["plane_offset_es"].copy()
    coeff[0]+=q["height_m"]
    ok=np.isfinite(raw)
    level=np.isfinite(score)
    valid=np.isfinite(good)
    exact=np.isfinite(a["images"]).all(0)
    grid=np.stack(dense.grid(),-1)
    projected=grid[None]+a["slopes"]*a["residual_init_m"][None,...,None]
    inside=np.all(abs(projected)<=96,axis=(0,3))
    usable=inside&valid&exact
    high=(score>=.45)&(gap>=.05)
    masks=dict(full=raw,confident=np.where(high,raw,np.nan),others=np.where(~high,raw,np.nan),
               stereo=good,plane=ref,usable_center=np.where(usable,good,np.nan),
               common_raw=np.where(valid,raw,np.nan),common_plane=np.where(valid,ref,np.nan))
    rows=[stats(n,k,pred,truth) for k,pred in masks.items()]
    info=dict(dev=n,height_center_m=truth[48,48],bias_injected_px=b,
              zncc_plus_minus_zero=signed(views,images,truth,b),
              min_truth=float(truth.min()),max_truth=float(truth.max()),
              fit_center_es=coeff.tolist(),peak_finite=int(level.sum()),
              invalid_raw_finite_peak=int((~ok & level).sum()),
              missing_pair_images=int((~exact).sum()),stereo_outside_grid=int((valid&~inside).sum()),
              mean_peak=np.mean(score[ok]),mean_gap=np.mean(gap[ok]),
              max_abs_truth_residual_m=np.max(abs(truth-ref)))
    for k in ("intensity","balanced"):
        match=record[k]["refined"][0]
        info[k]=dict(status=record[k]["status"],height_minus_center_m=match["height_m"]-truth[48,48],
                     bias_minus_injected_px=match["bias_px"]-b,score=match["score"],
                     gap=record[k]["gap"],n=record[k]["n_evaluated"])
    return views,truth,coeff,rows,info


def header(modules):
    path=s.HERE/"candidates.json"
    check(s.digest(path)==SEAL,"候选散列")
    config=json.loads(path.read_bytes())
    check(config["inputs"]["modules"]==modules,"版本不符")
    for name,h in config["inputs"]["code"].items():
        check(s.digest(s.HERE/name)==h,name)
    return config["dev"]
