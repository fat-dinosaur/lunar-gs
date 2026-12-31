"""Hash and contract checks only. Never invokes matching, fitting, training or scoring."""
from pathlib import Path
import sys
import run as a
from run import ev, np, w, model, field, need, HERE, FREEZE


def verify(root):
    need(root.name=='R406' and not root.is_symlink(),'R406 only')
    doc = ev.load(HERE/'manifest.json')
    need(ev.sha(root/'manifest.json')==ev.sha(HERE/'manifest.json') and
         doc['freeze_sha256']==ev.sha(FREEZE) and a.document()==ev.load(FREEZE),'lock')
    names = {'camera.json','native.npz','outcome.json','widths.npz'}
    names.update(role+'/'+obj for role in model.ORDER for obj in (
        'seed.npz','direct.npz','main_left.npz','main_right.npz','check.json'))
    need(set(doc['files'])==names,'sealed scope')
    need(a.files(root)=={**doc['files'],'manifest.json':ev.sha(HERE/'manifest.json')},'inventory')
    need(ev.sha(root/'outcome.json')==ev.sha(HERE/'outcome.json'),'summary')
    report = ev.load(root/'outcome.json')
    pins = ev.load(a.PRIOR/'manifest.json')['files']
    need(all(pins[n]==v for n,v in report['source']['R401'].items()),'parent')
    for obj in ('camera.json','native.npz'):
        need(doc['files'][obj]==pins[obj],'fixed inputs')
    k = a.api.Stereo(**ev.load(root/'camera.json')['camera'])
    native = ev.unpack(root/'native.npz')
    verified = ev.decode(native['code16'])
    o = np.isfinite(verified)
    need(np.array_equal(verified,native['D'],equal_nan=True) and o.sum()==50836,'old')
    mask,prior = ev.masks(k,verified)
    need(np.array_equal(mask,native['loss']) and np.array_equal(prior,native['old']),'domain')
    width = ev.unpack(root/'widths.npz')
    for role in model.ORDER:
        family = a.family(role)
        base = field.read(root/family/'seed.npz')
        state = field.read(root/role/'seed.npz')
        need(k.inspect(state)['kernels']==196608 and np.array_equal(base['id'],np.arange(196608))
             and np.array_equal(state['born'],(~o).ravel()),'physical')
        h = state['born']==1
        for key in field.KEYS:
            keep = ~h if key in ('scale','quat') else np.ones_like(h)
            need(state[key].dtype==base[key].dtype and
                 state[key][keep].tobytes()==base[key][keep].tobytes(),'frozen '+key)
        if role in ('narrow','no_anchor_narrow'):
            need(np.array_equal(state['scale'][h],base['scale'][h]*.16),'uniform')
        p = ev.unpack(root/role/'direct.npz')
        raw = ev.unpack(root/family/'direct.npz')
        for n in ('z','D','source'):
            need(np.array_equal(p[n],raw[n]),'same centre')
        stats = report['roles'][role]
        need(stats==ev.load(root/role/'check.json'),'checks')
        if role in width:
            need(np.array_equal(width[role][h,0],p['sx'][~o]) and
                 np.array_equal(width[role][h,2],p['sy'][~o]),'width')
        for e, side in enumerate(a.SIDES):
            key = 'main_'+side+'.npz'
            v = ev.unpack(root/role/key)
            need(set(v)=={'mass','z','image','alpha'} and len(v['mass'])==196608,'view')
            need(np.array_equal(v['z']>0.,v['alpha']>1.e-6),'answered')
            need(abs(v['mass'].sum()-v['alpha'][mask[e]].sum())<1.e-4,'mass')
            need(int((mask[e]&(v['alpha']>=.5)).sum()) ==
                 stats['views'][side]['photo']['fixed']['half'],'coverage')
        print('checked',role,flush=True)
    print('verified',len(names),'objects',ev.sha(root/'manifest.json'))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
