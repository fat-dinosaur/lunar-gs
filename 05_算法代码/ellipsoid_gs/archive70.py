"""Six separate development fits. Read only frozen predictions when opening the survey."""
from pathlib import Path
import sys
import shutil
import numpy as np
from archive_field import HERE, ROOT, REC, CHALLENGE, load, save, sha, need, manifest, write, read

sys.path[:0]=[str(CHALLENGE),str(CHALLENGE.parent/'R278')]
from score333 import assemble, fields, LABELS
from geometry333 import bands, validity, summary, edges4
from terrain278 import masks

VIEWS=tuple(a+'_'+b for a in 'ABC' for b in ('30','270'))
NAMES=('SGBM','D','G','U','F')
LAYERS=('main','fine','edge','nonfine','outside','tt')
HOME=REC/'E070'


def layer_stats(scene,z,alpha,name,view):
    _,states=validity(z,alpha,scene.fb)
    ok=states['original' if alpha is None else 'positive']
    err=np.abs(z.astype(float)-scene.z)
    ans=[]
    for tag,w in bands().items():
        region=scene.domains(w)
        main=region['main']
        fine=scene.fine & main
        areas=dict(main=main,fine=fine,nonfine=main & ~fine,outside=region['outside'],tt=region['tt'])
        metrics={k:summary(err,ok,m) for k,m in areas.items()}
        metrics['edge']=edges4(z,scene.z,ok,fine)
        for key in LAYERS:
            t=metrics[key]
            row=dict(view=view,method=name,band='b'+tag,layer=key)
            for f in ('n','answered','missing','fail','capped_mm','conditional_mae_mm','complete_mae_mm'):
                row[f]=t[f]
            if alpha is not None and key in areas:
                row['half']=int((states['half'] & areas[key]).sum())
            ans.append(row)
    return ans


def measure(polar,run):
    lock=load(HOME/'predictions.json')
    need(sha(HOME/'predictions.json')==sha(run/'predictions.json'),'batch')
    need(all(sha(run/k)==h for k,h in lock['files'].items()),'field lock')
    need(all(sha(CHALLENGE.parent/'R278'/k)==h for k,h in LABELS.items()),'fixed terrain')
    info=load(REC/'E042/predictions.json')['views']
    scores=load(REC/'E042/scores.json')
    output=[]
    for view in VIEWS:
        h=info[view]
        station=view[0]
        need(lock['config']['views'][view]['input']==h['input_sha256'],'training pair')
        pair=fields(polar/'run/inputs'/(view+'.npz'),h['input_sha256'],
                    ('left','right','valid_left','valid_right','K','baseline_m'))
        prior=fields(polar/'run/predictions'/(view+'.npz'),h['prediction_sha256'],('disparity_px',))
        ref=fields(polar/'eval'/(station+'.npz'),scores[station]['reference_sha256'],
                   ('q','depth_m','disparity_px'))
        scene=assemble(pair,prior,ref,masks(station)['lower'])
        root=run/view
        with np.load(root/'prior.npz',allow_pickle=False) as obs:
            eligible=scene.s & scene.vl
            eligible[:,:368]=False  # same valid-left support as train70.acquire
            need(np.array_equal(obs['raw'],np.where(eligible,scene.original,0.)),'same stereo solve')
            need(not (bands()['pooled'] & scene.s & ~eligible).any(),'support loss inside test')
            gate=obs['gate'].astype(float)
            need(np.isfinite(gate).all() and ((gate>=0) & (gate<=1)).all() and not gate[~eligible].any(),'weights')
        output.extend(layer_stats(scene,scene.start,None,'SGBM',view))
        for m in ('D','G','U','F'):
            path=root/'F.npz' if m=='F' else root/m/'final_view.npz'
            with np.load(path,allow_pickle=False) as f:
                z,alpha=f['z'].astype(float),f['alpha']
            if m=='D':
                dz,da=z,alpha
            if m=='F':
                check=dz.copy()
                use=(gate>0)&(dz>0)&(da>0)&(da<=1)
                check[use]=dz[use]+gate[use]*(scene.start[use]-dz[use])
                need(np.allclose(check,z,atol=1.e-9,rtol=0.) and np.array_equal(da,alpha),'fusion')
            output.extend(layer_stats(scene,z,alpha,m,view))
    return output


def decide(rows):
    table={(r['view'],r['method'],r['band'],r['layer']):r for r in rows}
    need(len(table)==len(rows)==len(VIEWS)*len(NAMES)*3*len(LAYERS),'rows')
    out={}
    for v in VIEWS:
        out[v]={}
        for m in NAMES:
            result={}
            for key in LAYERS:
                a,b,c=[table[v,m,band,key] for band in ('b480','b672','bpooled')]
                for col in ('n','missing','answered','fail'):
                    need(a[col]+b[col]==c[col],'split totals')
                for obj in (a,b,c):
                    need(obj['n']==table[v,'SGBM',obj['band'],key]['n'],'same addresses')
                    need(0<=obj['missing']<=obj['fail']<=obj['n'] and obj['answered']+obj['missing']==obj['n'],'budget')
                    if obj['n']:
                        need(0<=obj['capped_mm']<=1000.00001,'loss')
                n=c['n']
                if n:
                    need(abs(c['capped_mm']*n-sum(r['n']*r.get('capped_mm',0.) for r in (a,b)))<.0001,'mean')
                result[key]=c.get('capped_mm')
                result[key+'_n']=n
                if key=='main':
                    result.update(fail=c['fail'],failure=c['fail']/n if n else None,
                                  half=c.get('half'),answered=c['answered'],mae=c.get('complete_mae_mm'))
            need(result['fine_n']+result['nonfine_n']==result['main_n'] and
                 result['main_n']+result['outside_n']==result['tt_n'],'layers')
            out[v][m]=result
    if any(out[v]['D'][k+'_n']==0 for v in VIEWS[1:] for k in LAYERS):
        return dict(split='development',cases=out,available=False,passed=False,vs_fusion=False)
    means={m:{key:sum(out[v][m][key] for v in VIEWS[1:])/5 for key in (*LAYERS,'failure')} for m in NAMES}
    g,d,f=(means[m] for m in ('G','D','F'))
    wins=sum(out[v]['G']['fine']<out[v]['D']['fine'] for v in VIEWS[1:])
    check=dict(point=g['fine']<=.95*d['fine'],edge=g['edge']<=.95*d['edge'],
               main=g['main']<=1.02*d['main'],fail=g['failure']<=d['failure']+.005,
               outside=g['outside']<=1.02*d['outside'],stable=wins>=4)
    fusion=dict(nonfine=g['nonfine']<=.98*f['nonfine'],edge=g['edge']<=f['edge'],fail=g['failure']<=f['failure'])
    return dict(split='development',cases=out,means=means,available=True,gates=check,
                passed=all(check.values()),wins=wins,versus=fusion,vs_fusion=all(fusion.values()))


def archive(polar,run,dest):
    rows=measure(polar,run)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',decide(read(dest/'trials.csv')))
    paths=[HERE/'archive70.py',HERE/'archive_field.py',HOME/'predictions.json',REC/'E042/scores.json',
           CHALLENGE/'PLAN.md',CHALLENGE/'score333.py',CHALLENGE/'geometry333.py',
           HERE.parent/'stereo_gs/archive49.py',HERE.parent/'local_plane/archive50.py']
    paths.extend(CHALLENGE.parent/'R278'/k for k in LABELS)
    manifest('E070','observation',load(HOME/'predictions.json')['config']['code'],paths,dest,len(rows),
             dict(registration='4159f213',implementation='a31f963d',frozen='234123fa',scope='T11 six development views'))


if __name__=='__main__':
    args=sys.argv[1:]
    if len(args)==4 and args[0]=='archive':
        archive(*map(Path,args[1:]))
    elif len(args)==2 and args[0]=='replay':
        dest=Path(args[1])
        obj=decide(read(HOME/'trials.csv'))
        need(obj==load(HOME/'summary.json'),'replay')
        dest.mkdir(parents=True)
        shutil.copyfile(HOME/'trials.csv',dest/'trials.csv')
        save(dest/'summary.json',obj)
    else:
        raise SystemExit('archive POLAR RUN NEW_DIR | replay NEW_DIR')
