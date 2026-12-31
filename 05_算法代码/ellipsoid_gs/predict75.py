"""E075 无参考预测。独占新目录，重放只读。所有路径由调用者显式提供。"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[key] = '1'
os.environ['OPENCV_OPENCL_RUNTIME'] = 'disabled'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import sys
import time
from pathlib import Path
import cv2
import numpy as np
import scipy

import predict74 as old
from predict74 import HERE, ROOT, REC, REV, PROTO, sha, load, check, save
import predict75_fields as geom
import predict75_match as matcher

LOCK = REC/'E075/predictions.json'
ARCH = REV/'R372'
PRIOR = REC/'E074/predictions.json'


def configuration():
    paths = [HERE/k for k in ('predict75.py','predict75_fields.py','predict75_match.py',
                              'match74.py','patch75.py','orbit75.py','lift74.py','field.py','predict74.py')]
    paths += [REV/'R368'/k for k in ('build.py','audit.py','replay.py','PLAN.md','results.json')]
    paths += [REV/'R358/pilot.py',REV/'R358/receipt.json',REC/'E073/predictions.json',
              REC/'E073/starts.json',PRIOR,PROTO/'E075.json',PROTO/'E075_同像椭球.md',
              ARCH/'PLAN.md',ARCH/'test75.py']
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    return dict(schema='E075.1',code=code,python=sys.version.split()[0],
                opencv=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__,
                threads=1,device='cpu',stage='prediction_only',shape=list(old.SHAPE),
                arms={k:dict(slope=s,policy=m) for k,s,m in matcher.ARMS},
                reasons=list(old.match.REASONS),sample_pixels=256,seed=364)


def npz(path):
    with np.load(path,allow_pickle=False) as obj:
        return dict(obj)


class Run:
    def __init__(self, out, readonly=False):
        self.out = out
        self.readonly = readonly
        self.config = configuration()
        self.files,self.seconds,self.origins,self.counts = {},{},{},{}
        self.work = 'inputs'

    def timed(self, key, func, *args):
        start = time.perf_counter()
        result = func(*args)
        self.seconds[key] = round(time.perf_counter()-start,6)
        return result

    def store(self, name, data):
        path = self.out/(name+'.npz')
        start = time.perf_counter()
        if self.readonly:
            digest = sha(path)
            check(old.signature(**data)==digest,'replay '+name)
        else:
            with path.open('xb') as f:
                np.savez(f,**data)
            digest = sha(path)
        self.files[path.relative_to(self.out).as_posix()] = digest
        self.seconds['io_'+name] = round(time.perf_counter()-start,6)
        return digest

    def register(self, tag, expected):
        path = self.external/tag
        check(sha(path)==expected, 'R368 fingerprint '+tag)
        self.origins['R368'][tag] = expected

    def inputs(self, image, zer, previous, external):
        self.external = external
        check(sha(previous/'predictions.json')==sha(PRIOR), 'E074 lock')
        s = load(PRIOR)
        for p in ('match74.py','predict74.py','lift74.py'):
            rel = (HERE/p).relative_to(ROOT).as_posix()
            check(self.config['code'][rel]==s['config']['code'][rel],p)
        old.frozen_reference(True)
        check(sha(image)==s['config']['photo'],'image')
        self.origins = {'photo':sha(image),'E074':{'predictions.json':sha(PRIOR)},
                        'E073':{},'R368':{}}
        for k in ['common_bank','original','zer']+[name+suffix for name in matcher.CONTROL.values()
                                                    for suffix in ('','_trace','_samples')]:
            file = k+'.npz'
            expected = s['files'][file]
            check(sha(previous/file)==expected,'E074 fingerprint '+file)
            self.origins['E074'][file] = expected
        locked = load(REC/'E073/predictions.json')['files']
        for k,f in old.FROZEN.items():
            digest = sha(zer/f)
            check(digest==locked['zer/'+f]==s['info']['source'][k], 'E073 fingerprint '+k)
            self.origins['E073'][f] = digest
        r = load(REV/'R368/results.json')
        check(r['same_image_checks'] and r['source']==self.origins['E073']['adaptive/final.npz']
              and r['settings']==self.origins['E073']['settings.json']
              and r['lift_source']==sha(HERE/'lift74.py'),'orbit provenance')
        for name in geom.orbit.ARMS:
            for key,f in [('field_sha256','final.npz'),('maps_sha256','lift.npz')]:
                self.register(name+'/'+f,r['arms'][name][key])
        return s

    def run(self,image,zer,previous,external):
        start = time.perf_counter()
        prior = self.timed('identity_inputs',self.inputs,image,zer,previous,external)
        cam = load(zer/'settings.json')['camera']
        self.work = 'bank'
        p,slopes = matcher.bank(image,zer,cam,self.timed,self.store)
        for file in ('common_bank.npz','original.npz','zer.npz'):
            check(self.files[file]==prior['files'][file],'E074 bank '+file)
        print('shared bank',p.usable.sum((0,1)).tolist(),flush=True)
        self.work = 'geometry'
        if not self.readonly:
            (self.out/'median').mkdir()
        fields,maps = geom.all_fields(zer,external,self.out,self.register,self.store,self.timed)
        slopes.update(maps)
        if not self.readonly:
            save(self.out/'geometry.json',fields)
        else:
            check(load(self.out/'geometry.json')==fields,'geometry replay')
        self.files['geometry.json'] = sha(self.out/'geometry.json')
        disabled = [name for name,row in fields.items() if not row['passed']]
        check(not (set(disabled)-{'median'}),'non-median identity failure')
        for key,name,policy in matcher.ARMS:
            if name in disabled:
                continue
            self.work = key
            self.counts[key] = matcher.predict(key,name,policy,p,slopes[name],prior,
                                                self.timed,self.store)
            print(key,self.counts[key]['samples'],self.seconds['match_'+key],flush=True)
        self.work = 'report'
        gate,contrasts = self.timed('change',matcher.contrasts,self.out,p.candidates,p.usable,self.counts)
        check(configuration()==self.config,'code drift')
        for group,base in [('E073',zer),('E074',previous),('R368',external)]:
            for f,h in self.origins[group].items():
                check(sha(base/f)==h,'upstream changed '+f)
        check(self.origins['photo']==sha(image),'image drift')
        check(old.inventory(self.out,'predictions.json')==self.files,'unexpected artifact')
        data = dict(config=self.config,inputs=self.origins,files=self.files,counts=self.counts,
                    geometry=fields,disabled=disabled,prediction_one=gate,contrasts=contrasts,
                    identity={k:matcher.CONTROL[k] for k in matcher.CONTROL})
        if self.readonly:
            frozen = load(self.out/'predictions.json')
            for k,value in data.items():
                check(frozen[k]==value,'replay metadata '+k)
        else:
            data.update(seconds=self.seconds,elapsed_seconds=round(time.perf_counter()-start,6),
                        peak_mib=old.pilot.peak_mib())
            save(self.out/'predictions.json',data)
        print('prediction_one',gate,'lock',sha(self.out/'predictions.json'),flush=True)


def verify(out):
    path = out/'predictions.json'
    if LOCK.is_file():
        check(sha(path)==sha(LOCK),'public seal')
    record = load(path)
    check(record['config']['code']==configuration()['code'],'code drift')
    check(old.inventory(out,'predictions.json')==record['files'],'files')
    check(record['geometry']==load(out/'geometry.json'),'geometry')
    bank = npz(out/'common_bank.npz')
    prior = load(PRIOR)
    for f in ('common_bank.npz','original.npz','zer.npz'):
        check(record['files'][f]==prior['files'][f],f)
    for k,ref in matcher.CONTROL.items():
        for suffix in ('.npz','_trace.npz','_samples.npz'):
            check(record['files'][k+suffix]==prior['files'][ref+suffix],k+suffix)
    expected = {k for k,name,_ in matcher.ARMS if name not in record['disabled']}
    check(set(record['counts'])==expected,'arm list')
    gate,pairs = matcher.contrasts(out,bank['bank'],bank['usable'],record['counts'])
    check(gate==record['prediction_one'] and pairs==record['contrasts'],'changed summary')
    print('verified',len(expected),'arms',len(record['files']),'files',gate)


def main():
    if not __debug__:
        raise ValueError('asserts required')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if len(sys.argv)==3 and sys.argv[1]=='verify':
        verify(Path(sys.argv[2]))
        return
    if len(sys.argv)!=7 or sys.argv[1] not in ('generate','replay'):
        raise SystemExit('generate|replay A30 ZER E074 R368 ROOT | verify ROOT')
    image,zer,previous,external,out = map(Path,sys.argv[2:])
    replay = sys.argv[1]=='replay'
    if replay:
        verify(out)
    else:
        out.mkdir(parents=True,exist_ok=False)
    op = Run(out,replay)
    try:
        op.run(image,zer,previous,external)
    except Exception as err:
        if not replay:
            save(out/'failure.json',dict(stage=op.work,error=type(err).__name__,
                 config=op.config,checked=op.origins,completed=op.files))
        raise


if __name__ == '__main__':
    main()
