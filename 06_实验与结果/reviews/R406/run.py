"""R406. CPU-only sealed shape transfer. No matching, training or geometry scoring."""
from pathlib import Path
import sys
import json
import shutil
import gc
from time import perf_counter

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'R401'
sys.path[:0] = [str(PRIOR),str(HERE/'audit')]
import work82 as w
from work82 import evidence as ev, np, need, read, make, field, api
import lock82
import shape86 as model
import shape86_read as measure
from check import check

SIDES = ('left','right')
FAMILIES = ('free','no_anchor')
LIMIT = 1.8*2**30
FREEZE = HERE/'freeze.json'


def document():
    frozen = lock82.require_lock()
    paths = [HERE/name for name in ('PLAN.md','run.py','synthetic.py','synthetic.json',
             'audit/check.py','audit/scenes.py','audit/SCENES.md','audit/REVIEW.md',
             'verify.py','full.py','full.json','LOCK.md')]
    paths += [w.CODE/name for name in ('shape86.py','shape86_read.py')]
    paths += [PRIOR/'manifest.json',PRIOR/'lock.json']
    return dict(study='R406',base='25555da0',parent=frozen,roles=list(model.ORDER),
                psf=.30, lf_sha256={p.relative_to(w.ROOT).as_posix():lock82.digest(p) for p in paths})


def safe_file(path, digest):
    need(path.is_file() and not path.is_symlink() and not path.parent.is_symlink()
         and ev.sha(path)==digest, 'input digest '+path.name)


def load_inputs(root):
    # Whitelist only. No R384 proposals, no peak reconstruction, no evaluation.
    parent = root/'R401'
    p = ev.load(PRIOR/'manifest.json')
    need(ev.load(parent/'manifest.json')==p and p['study']=='R401' and
         p['freeze_sha256']==lock82.require_lock(),'manifest mismatch')
    files = ['camera.json','native.npz']
    files += [role+'/'+name for role in FAMILIES for name in
              ('direct.npz','seed.npz','main_left.npz','main_right.npz')]
    pins = {n:p['files'][n] for n in files}
    for name,digest in pins.items():
        safe_file(parent/name,digest)
    support = HERE.parent/'R384/support.json'
    need(ev.sha(support)==ev.INDEX,'R384 index')
    record = ev.load(support)['inputs']
    bundle = root/'R384/inputs.npz'
    safe_file(bundle,record['sha256'])
    prior = ev.load(parent/'camera.json')
    need(record['sha256']==prior['input_hashes']['inputs'],'gray provenance')
    a = ev.selected(bundle,record,('gray8','rig','core','origins'))
    rig,orig = a['rig'],a['origins']
    np.testing.assert_allclose(orig,[[-210.,768.],[-.941,768.]],rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(rig,[3312.,432.,4161.221,4161.221,1655.077,216.186,.176252],
                               rtol=0.,atol=1.e-10)
    k = api.Stereo(**prior['camera'])
    need(k==api.Stereo(2880,432,rig[2],rig[3],rig[4]+orig[0,0],rig[5],rig[6],
                       rig[4]+orig[1,0]),'calibration')
    need(tuple(prior['core'])==tuple(a['core']+[-210,0,-210,0])==w.CORE,'core')
    native = ev.unpack(parent/'native.npz')
    old = ev.decode(native['code16'])
    need(np.array_equal(old,native['D'],equal_nan=True) and np.isfinite(old).sum()==50836,'O')
    data = make.Input(k,w.CORE,a['gray8'],old,-202,1166)
    data.check()
    loss,prior_mask = data.masks()
    need(np.array_equal(loss,native['loss']) and np.array_equal(prior_mask,native['old'])
         and list(loss.sum((1,2)))==[196608,724608],'fixed support')
    return data,dict(R401=pins,R384_inputs=record['sha256'])


def family(role):
    return 'no_anchor' if role.startswith('no_anchor') else 'free'


def source_pair(data, parent, name):
    state = field.read(parent/name/'seed.npz')
    direct = ev.unpack(parent/name/'direct.npz')
    k = data.camera
    k.inspect(state)
    n = data.old.size
    o = np.isfinite(data.old)
    need(np.array_equal(state['id'],np.arange(n,dtype=np.int64)) and
         np.array_equal(state['born'],(~o).ravel()) and (state['parent']==-1).all(),
         'root topology')
    need(np.array_equal(direct['D'][o],data.old[o]) and
         np.array_equal(state['gray'],(data.gray[0][data.cut].astype(float).ravel()+.5)/256) and
         (state['alpha']==.96).all(),'identity')
    data.legal(direct['D'])
    y,x = np.indices(o.shape)
    goal = np.column_stack((x.ravel()+data.core[0],y.ravel()+data.core[1],direct['D'].ravel()))
    np.testing.assert_allclose(k.chart(state['xyz']),goal,atol=1.e-8,rtol=0.)
    return state,direct


def timing(start):
    t = perf_counter()-start
    need(t<900 and w.peak()<LIMIT,'budget')
    return t


def one(data,base,params,choices,role,folder,context,parent=None):
    """Writes direct centre table, complete field, physical audit and native CPU readouts."""
    start = perf_counter()
    k = data.camera
    loss,prior,cells = context
    h = cells['H']
    folder.mkdir()
    proposal,goal = model.propose(data,params,base,role,choices)
    widths = np.tile(model.BRIDGE,(len(base['id']),1)) if role=='bridge' else choices.get(role)
    updated = measure.params_after(params,role,h,widths)
    need(all(np.array_equal(updated[key],params[key]) for key in ('D','z','source')),'direct changed')
    ev.pack(folder/'seed.npz',**proposal)
    ev.pack(folder/'direct.npz',**updated)
    state = field.read(folder/'seed.npz')
    need(all(state[key].tobytes()==proposal[key].tobytes() for key in field.KEYS),'reload')
    del proposal
    k.inspect(state)
    proof = check(k,base,state,goal)
    proof['factor'] = measure.native_check(k,state,updated,goal)
    stats = measure.shape_change(base,state,goal)
    del goal
    record = dict(parent=family(role),audit=proof,shape=stats,views={})
    for e,side in enumerate(SIDES):
        view,detail = read.render(k,state,e,loss[e],variance=.30)
        if parent is not None and role in FAMILIES:
            original = ev.unpack(parent/role/('main_'+side+'.npz'))
            need(all(np.array_equal(view[n],original[n]) for n in ('image','z','alpha','mass')),
                 'same CPU readout required')
            del original
        ev.pack(folder/('main_'+side+'.npz'),**view)
        detail['photo'] = w.light(data.gray[e],view,loss[e],prior[e])
        detail['proxy'] = measure.diagnostics(data,base,state,e,view,loss[e])
        detail['mix'] = measure.interference(k,state,e,loss[e],model.targets(k,base,e))
        mass = detail['mix']
        need(0<=mass['foreign_mass']<=mass['target_mass']+1.e-4,'mixture')
        if e==0:
            record['center'] = w.displacement(data,cells,updated,view)
        record['views'][side]=detail
        del view
    record['seconds']=perf_counter()-start
    record['peak_bytes']=w.peak()
    w.save_json(folder/'check.json',record)
    return record


def files(root):
    return {p.relative_to(root).as_posix():ev.sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def generate(root):
    need(root.name=='通用立体开发' and not root.is_symlink() and not root.is_junction(),'root')
    need(document()==ev.load(FREEZE),'algorithm freeze drift')
    need(not (HERE/'manifest.json').exists() and not (HERE/'failure.json').exists(),'already run')
    parent = root/'R401'
    out = root/'R406'
    out.mkdir(exist_ok=False)
    start = perf_counter()
    phase = 'fingerprints'
    try:
        data, pins = load_inputs(root)
        for n in ('camera.json','native.npz'):
            shutil.copyfile(parent/n,out/n)
            safe_file(out/n,pins['R401'][n])
        context = (*data.masks(),w.domains(data))
        base,params = source_pair(data,parent,'free')
        other,alternative = source_pair(data,parent,'no_anchor')
        o = context[2]['O'].ravel()
        need(all(np.array_equal(base[k][o],other[k][o]) for k in field.KEYS),'cross-family O')
        phase = 'single replacement'
        begin = perf_counter()
        choices,setup = model.optimise(data,base)
        setup['seconds'] = perf_counter()-begin
        ev.pack(out/'widths.npz',**choices)
        timing(start)
        report = dict(study='R406',source=pins,freeze_sha256=ev.sha(FREEZE),
                      selection=setup,roles={},mask_pixels=context[0].sum((1,2)).tolist())
        for role in model.ORDER:
            phase = role
            gc.collect()
            state,p = (base,params) if family(role)=='free' else (other,alternative)
            report['roles'][role] = one(data,state,p,choices,role,out/role,context,parent)
            print('sealed',role,round(timing(start),2),'s', w.peak(),'B',flush=True)
        phase='seal'
        need(document()==ev.load(FREEZE),'source changed during run')
        report.update(peak_bytes=w.peak(),seconds_before_hash=timing(start))
        w.save_json(out/'outcome.json',report)
        inventory=files(out)
        manifest=dict(study='R406',freeze_sha256=ev.sha(FREEZE),files=inventory,
                      total_seconds_to_manifest=timing(start))
        w.save_json(out/'manifest.json',manifest)
        print('sealed manifest',ev.sha(out/'manifest.json'),flush=True)
    except Exception as error:
        w.save_json(out/'failure.json',dict(study='R406',stage=phase,kind=type(error).__name__,
                                          seconds=perf_counter()-start,peak_bytes=w.peak()))
        raise


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='--freeze':
        w.save_json(FREEZE,document())
    elif len(sys.argv)==3 and sys.argv[1]=='--once':
        generate(Path(sys.argv[2]).resolve(strict=True))
    else:
        raise SystemExit('usage: --freeze | --once PARENT')
