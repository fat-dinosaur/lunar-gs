"""Extract measured field statistics from the independent evaluator. CPU-only table replay."""
from pathlib import Path
import sys
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/'stereo_gs'),str(HERE.parent/'local_plane')]
from lock49 import REC, load, save, need, sha
from archive49 import read
from archive50 import manifest, write

CHALLENGE=REC.parent/'reviews/R333'
E62=('fixed','photo','axis','adaptive')
E63=('solid','sheet','both_solid','both_sheet')
PHASE=('init','mid','final')
INFO={'E062':('4fd002ac','48e5c1ad','8ca222eb'),'E063':('375bfefd','61fd18a5','f0fa3f0a')}


def mapping(study):
    if study=='E062':
        return {'init':('adaptive','init'),**{m+suffix:(m,p) for m in E62
                for p,suffix in [('mid','60'),('final','')]}}
    if study=='E063':
        return {m+'_'+p:(m+'/adaptive',p) for m in E63 for p in PHASE}
    raise ValueError(study)


def hashes(study):
    d=load(REC/study/'predictions.json')['files']
    return {m:d[f'{sub}/{phase}_view.npz'] for m,(sub,phase) in mapping(study).items()}


def field_table(study,root,report):
    need(sha(root/'predictions.json')==sha(REC/study/'predictions.json'),'forecast lock')
    lock=load(root/'predictions.json')
    need(all(sha(root/k)==h for k,h in lock['files'].items()),'cloud or view mismatch')
    need(report['checked_external_seal'] and report['prediction_sha256']==hashes(study),'scoring seal')
    need(all(sha(CHALLENGE/k)==h for k,h in report['evaluator_sha256'].items()),'scoring code')
    rows=[]
    for key in ('SGBM',*mapping(study)):
        obj=report['methods'][key]
        modes=['original'] if key=='SGBM' else ['positive','half']
        extra={}
        if key!='SGBM':
            sub,phase=mapping(study)[key]
            data=load(root/sub/'stats.json')
            stage=data['phases'][phase]
            x=stage['shape']
            changes=data['changes'][:PHASE.index(phase)]
            extra=dict(count=x['count'],variance_min=x['min_variance'],aspect_p50=x['ratio'][1],
                       psnr_L=stage['photo'][0]['psnr'],psnr_R=stage['photo'][1]['psnr'],
                       alpha_avg=x['alpha'],gray_avg=x['gray'],L1_main=obj['left_fit']['main']['capped'],
                       rotation_deg=stage['movement']['rotation_deg'],
                       reload_left_mm=stage['reload']['0z'][1]*1000,
                       reload_right_mm=stage['reload']['1z'][1]*1000,
                       split=sum(r['split'] for r in changes),pruned=sum(r['removed'] for r in changes),
                       initial_count=data['phases']['init']['shape']['count'])
            for i,z in enumerate(x['axis_mm'][1]):
                extra['s'+str(i)+'_mm']=z
            for i,z in enumerate(stage['movement']['scale']):
                extra['axis'+str(i)+'_move_mm']=1000*z
        for mode in modes:
            for band,a in obj[mode]['depth'].items():
                base=dict(method=key,support=mode,band='row'+band,**extra)
                for label,t in [('main',a['main']),('fine',a['by_start']['fine']),('coarse',a['by_start']['coarse']),
                                ('q',a['q']),('outside',a['outside']),('x4',a['x4']['main']),('x4f',a['x4']['fine'])]:
                    for stat in ('n','answered','fail','missing','capped_mm','complete_mae_mm',
                                 'conditional_mae_mm','conditional_p95_mm'):
                        base[label+'_'+stat]=t[stat]
                rows.append(base)
    return rows


def summary(study,rows):
    source={'SGBM',*mapping(study)}
    table={(r['method'],r['support'],r['band']):r for r in rows}
    need(len(table)==len(rows)==(2*len(source)-1)*3,'table size')
    output={}
    for k in sorted(source):
        core='original' if k=='SGBM' else 'positive'
        g=table[k,core,'rowpooled']
        for mode in ([core] if k=='SGBM' else [core,'half']):
            a,b,c=[table[k,mode,j] for j in ('row480','row672','rowpooled')]
            for prefix in ('main','fine','coarse','outside','q','x4','x4f'):
                n=prefix+'_n'
                for j in (n,prefix+'_answered',prefix+'_fail',prefix+'_missing'):
                    need(c[j]==a[j]+b[j] and c[n]==table['SGBM','original','rowpooled'][n],'support')
                for r in (a,b,c):
                    need(0<=r[prefix+'_missing']<=r[prefix+'_fail']<=r[n] and
                         r[prefix+'_answered']+r[prefix+'_missing']==r[n],'count')
                    if r[n]:
                        need(0<=r[prefix+'_capped_mm']<=1000.000001,'bounded error')
                        need((r[prefix+'_missing']==0)==(prefix+'_complete_mae_mm' in r),'complete')
                if c[n]:
                    x=prefix+'_capped_mm'
                    need(abs(c[x]*c[n]-sum(r.get(x,0)*r[n] for r in (a,b)))<1.e-4,'weighted mean')
        out={j:g.get(j) for j in ('main_n','main_fail','main_missing','main_capped_mm','main_complete_mae_mm',
                                    'fine_n','fine_capped_mm','x4f_n','x4f_capped_mm','outside_n','outside_fail')}
        if k!='SGBM':
            out.update({j:g[j] for j in ('psnr_L','psnr_R','count','split','pruned','rotation_deg','aspect_p50')})
            need(0<g['variance_min'] and 0<g['aspect_p50']<=1 and
                 g['count']==g['initial_count']+g['split']-g['pruned'],'field')
            half=table[k,'half','rowpooled']
            out.update(half_answered=half['main_answered'],half_capped_mm=half['main_capped_mm'])
            need(out['half_answered']<=g['main_answered'],'nested coverage')
        output[k]=out
    gates={}
    if study=='E062':
        r=output['adaptive']
        for key in ('fixed','axis','photo'):
            t=output[key]
            gates[key]=(r['main_missing']==t['main_missing']==0 and
                        r['main_complete_mae_mm']<=.98*t['main_complete_mae_mm'] and
                        r['main_fail']<=t['main_fail'] and r['x4f_capped_mm']<=t['x4f_capped_mm'] and
                        r['half_answered']>=t['half_answered'])
        gates['fine']=all(r[f]<=output['SGBM'][f] for f in ('fine_capped_mm','x4f_capped_mm'))
    else:
        for p in ('init','final'):
            for group in ('','both_'):
                r,t=(output[group+j+'_'+p] for j in ('solid','sheet'))
                if group:
                    need(r['count']==t['count'],'equal roots')
                gates[(group or 'native_')+p]=(r['main_capped_mm']<=.98*t['main_capped_mm'] and
                   r['main_fail']<=t['main_fail'] and r['x4f_capped_mm']<=t['x4f_capped_mm'] and
                   r['half_answered']>=t['half_answered'])
    return dict(split='development',cases=output,gates=gates,passed=all(gates.values()))


def archive(study,run,report,dest):
    rows=field_table(study,run,load(report))
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',summary(study,read(dest/'trials.csv')))
    code=load(REC/'E062/predictions.json')['config']['code']
    paths=[HERE/'archive_field.py',HERE/('archive'+study[-2:]+'.py'),
           HERE.parent/'stereo_gs/archive49.py',HERE.parent/'stereo_gs/lock49.py',
           HERE.parent/'local_plane/archive50.py',REC/study/'predictions.json',REC/'E042/scores.json',
           CHALLENGE/'geometry333.py',CHALLENGE/'score333.py',CHALLENGE/'PLAN.md']
    paths.extend(CHALLENGE.parent/'R278'/s for s in ('reader1.json','reader2.json','terrain278.py'))
    if study=='E063':
        code=load(REC/study/'starts.json')['code']
        paths.append(REC/study/'starts.json')
    a,b,c=INFO[study]
    manifest(study,'observation',code,paths,dest,len(rows),
             dict(registration=a,implementation=b,frozen=c,assessment='R333',scope='T11_A_30'))


def main(study):
    home=REC/study
    args=sys.argv[1:]
    if len(args)==2 and args[0]=='replay':
        dest=Path(args[1])
        obj=summary(study,read(home/'trials.csv'))
        need(obj==load(home/'summary.json'),'inconsistent field scores')
        dest.mkdir(parents=True)
        shutil.copyfile(home/'trials.csv',dest/'trials.csv')
        save(dest/'summary.json',obj)
    elif len(args)==4 and args[0]=='archive':
        archive(study,*map(Path,args[1:]))
    elif len(args)==4 and args[0]=='score':
        sys.path.insert(0,str(CHALLENGE))
        from score333 import batch
        polar,run,target=map(Path,args[1:])
        need(not target.exists(),'new scoring output only')
        files={m:run/s/(p+'_view.npz') for m,(s,p) in mapping(study).items()}
        save(target,batch(polar,files,hashes(study)))
    else:
        raise SystemExit('score POLAR RUN OUTPUT | archive RUN SCORES NEW_DIR | replay NEW_DIR')
