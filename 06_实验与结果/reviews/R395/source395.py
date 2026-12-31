"""R395. Only the sealed first-pair arrays; the PFM reader seeks individual core rows."""
from pathlib import Path
import csv
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
sys.path.insert(0, str(PUB/'R391'))
import audit391 as r
from audit391 import FB, F, BM, CX, CY, DELTA, SHAPE, CROP, require
sys.path.insert(0, str(PUB/'R335'))
from field import rotate
STAGES = ['initial', 'final']
LABELS = {'sparse':'原生匹配', 'nearest':'最近拷贝', 'linear':'同行线性插值',
          'nearest0':'最近场 0 步', 'nearest60':'最近场 60 步',
          'row':'同行拷贝', 'row0':'同行场 0 步', 'row60':'同行场 60 步',
          'repeat60':'最近场重复 60 步'}
SITES = ['达标组中位', '全部空白中位', '大误差组中位', '高对比横四反例']
CREDIT = [
    'Middlebury Stereo 2014 · Adirondack-perfect   |   Daniel Scharstein, Heiko Hirschmüller, York Kitajima, Greg Krathwohl, Nera Nešić, Xi Wang, Porter Westling.',
    'High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth. GCPR 2014, LNCS 8753, 31–42. DOI 10.1007/978-3-319-11752-2_3.',
    '图像、标定及左视差来自 Middlebury。站方允许使用与发表图像、视差图，要求引用相应论文。vision.middlebury.edu/stereo/data/  ·  本图仅供本机查阅。']


def reference(root):
    receipt = r.read(r.HERE/'receipt.json')
    p = r.plain(root/'R391'/'disp0.pfm')
    require(p.stat().st_size == receipt['bytes'] == 22901783, 'size')
    d = np.empty(SHAPE)
    with p.open('rb', buffering=0) as f:
        require(f.read(23)==b'Pf\n2880 1988\n-0.003922\n', 'header')
        for y in range(384):
            f.seek(23+4*((1987-802-y)*2880+1184))
            d[y] = np.frombuffer(f.read(512*4), dtype='<f4')
    require(np.isposinf(d).sum()==912 and np.all(d+DELTA>0), 'reference mask')
    d[np.isposinf(d)] = np.nan
    ref = r.read(r.HERE/'tables/decision.json')['reference']
    require(r.digest(d)==ref['crop_sha256']=='c567bd95479e621d80545da52ffdd0df1993b417e06e68a4ce17d84f47f06f6e',
            'approved reference core')
    return FB/(d+DELTA)


def x4(a):
    return a[:, 4:]-a[:, :-4]


def summary_checks(methods, ref, masks):
    reports = {}
    for kind in ['points','edges']:
        table = {}
        with (r.HERE/'tables'/(kind+'.csv')).open(encoding='utf8') as stream:
            for row in csv.DictReader(stream):
                if row['gate']=='half':
                    table[row['method'],row['group']]=row
        reports[kind] = table
        q = ref if kind=='points' else x4(ref)
        for group,mask in masks[kind].items():
            valid = mask & np.isfinite(q)
            for method,v in methods.items():
                z = v if kind=='points' else x4(v)
                ok = valid & np.isfinite(z)
                err = abs(z[ok]-q[ok])
                loss = (np.minimum(err,100).sum()+100*(valid&~ok).sum())/valid.sum()
                rec = table[method,group]
                checks = dict(N=mask.sum(), ref=valid.sum(), no_ref=(mask&~valid).sum(), both=ok.sum(),
                              lost=(valid&~ok).sum(), ok10=(err<=10).sum(), cap100=loss,
                              below100=(z[ok]-q[ok]<-100).sum(), above100=(z[ok]-q[ok]>100).sum())
                if kind=='edges':
                    large = valid & (abs(q)>10)
                    checks.update(relief_gt10=large.sum(), relief_missing=(large&~ok).sum(),
                                  flat_reverse=(large & ok & (q*z<=0)).sum())
                for key,n in checks.items():
                    require(abs(float(rec[key])-n)<1e-8, (method,group,key))
    return reports


def select(z, ref, masks):
    def median(mask,values):
        ix = np.flatnonzero(mask)
        if not len(ix):
            return None
        j = ix[np.lexsort((ix, values.flat[ix]))[(len(ix)-1)//2]]
        y,x = divmod(int(j), mask.shape[1])
        return y*512+x
    h = masks['points']['H'] & np.isfinite(ref) & np.isfinite(z)
    err = abs(z-ref)
    points = [median(h&m,err) for m in (err<=10,h,err>100)]
    g,t = x4(ref), x4(z)
    bad = masks['edges']['contrast'] & (abs(g)>10) & (g*t<=0)
    points.append(median(bad,abs(g)))
    require(points==[117980,31618,38216,171443], 'empty or changed group; do not substitute')
    return points


def extract(root):
    model=root/'R387'
    src, _, _, camera = r.packages(root)
    native, _, _ = r.calibration(src,camera,model)
    providers, linear, _ = r.reconstruct(native)
    direct = {k:r.copy_d(native,providers[k]) for k in ('sparse','nearest','row')}
    direct['linear'] = linear
    pred = {k:FB/(d+DELTA) for k,d in direct.items()}
    sealed = r.read(r.HERE/'seal.json')['predictions_mm']['half']
    fields,alpha={},{}
    for arm in ('nearest','row','repeat'):
        folder = model/arm
        require(np.array_equal(r.load(folder/'providers.npz',['source'])['source'], providers[arm]),'sources')
        for stage,suffix in zip(STAGES,('0','60')):
            key=arm+suffix
            if key not in LABELS:
                continue
            face=r.load(folder/(stage+'_left.npz'),['alpha','z'])
            cover=face['alpha'][CROP].copy()
            pred[key]=r.view_z(cover,face['z'][CROP],'half')
            if arm=='nearest':
                alpha[key]=cover
                f=r.load(folder/(stage+'.npz'))
                r.physical(f,np.arange(native.size),r.load(folder/(stage+'_params.npz')))
                fields[key]=f
    for key,z in pred.items():
        require(r.digest(z)==sealed[key]['sha256'], key+' locked depth')
    gray=src['gray8']
    high=abs(x4(gray[0][CROP].astype(float)))>=40
    old=np.isfinite(native)
    masks={'points':dict(all=np.ones(SHAPE,bool),H=~old,O=old),
           'edges':dict(all=np.ones_like(high),contrast=high,HH=~(old[:,4:]|old[:,:-4]),
                        OO=old[:,4:]&old[:,:-4])}
    ref=reference(root)
    tables=summary_checks(pred, ref, masks)
    sites=select(pred['nearest60'],ref,masks)
    return dict(gray=gray, pred=pred, ref=ref, tables=tables, sites=sites, old=old,
                fields=fields, alpha=alpha, donor=providers['nearest'])


def project(p):
    x,y,z=p
    return [F*x/z+CX, F*(x-BM)/z+CX+DELTA, F*y/z+CY+768]


def local(data, key, focus):
    f=data['fields'][key]
    y,x=divmod(focus,512)
    ids=[focus]+[j*512+i for j in range(max(y-5,0),min(y+6,384))
                 for i in range(max(x-5,0),min(x+6,512)) if i!=x or j!=y]
    require(len(ids)==121, 'neighbourhood')
    anchor=data['fields']['nearest0']['xyz'][focus].astype(float)
    group=[]
    for k in ids:
        q=f['quat'][k].astype(float)
        p=f['xyz'][k].astype(float)
        L=rotate(q/np.linalg.norm(q))*f['scale'][k].astype(float)*1000
        group.append(dict(id=k,p=(p-anchor)*1000,L=L,z=float(p[2]),xyz=(p*1000).tolist(),
                          q=(q/np.linalg.norm(q)).tolist(),uv=project(p),alpha=float(f['alpha'][k]),
                          donor=int(data['donor'].flat[k]),gray=float(f['gray'][k])))
    return group
