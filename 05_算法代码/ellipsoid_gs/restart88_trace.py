"""Stream one frame per run. All comparisons are between saved observations."""
from restart88 import *


def frames(path):
    f = np.load(path,mmap_mode='r',allow_pickle=False)
    need(f.dtype==np.float32 and f.shape==(61,N,12) and f.flags.c_contiguous,'trace header')
    offset = f.offset
    del f
    with path.open('rb') as stream:
        stream.seek(offset)
        for _ in range(61):
            yield np.fromfile(stream,dtype=np.float32,count=N*12).reshape(N,12)
        need(not stream.read(1),'trailing bytes')


def stack(path):
    d = data(path)
    return np.column_stack([d[k] for k in PARAM])


def jobs(root,out,job,fb):
    pre = root/origin(job)
    s0 = stack(pre/'initial_params.npz')
    a,b = where(root,job)
    h = [data(p/'history.npz') for p in (a,b)]
    for d in h:
        need(np.array_equal(d['step'],np.arange(1,61)) and d['diagnostics'].shape==(60,16)
             and np.isfinite(d['diagnostics']).all(),'history')
    y,z = [d['diagnostics'] for d in h]
    initial = data(pre/'initial.npz',('born','id','xyz'))
    old = initial['born']==0
    far = initial['xyz'][:,2]>=10
    first = {}
    def log(key,step):
        first.setdefault(key,int(step))
    for i,key in enumerate(('loss_L','loss_R','grad_p','grad_q','grad_s','grad_a','grad_c','grad_d')):
        ids = np.flatnonzero(y[:,i]!=z[:,i])
        if len(ids):
            log(key,int(ids[0])+1)
    seq = []
    split = (0,3,7,10,11,12)
    first_id = np.full((N,3),-1,'i2')
    for j,(r,s) in enumerate(zip(frames(a/'states.npy'),frames(b/'states.npy'),strict=True)):
        for state in (r,s):
            need(np.isfinite(state).all() and (state[:,2]>0).all(),'nonfinite')
            if job=='gray':
                need(np.array_equal(s0[:,:-1],state[:,:-1]),'gray')
            if job not in BASE and job!='gray':
                need(np.array_equal(s0[old],state[old]),'fixed O')
        if j==0:
            need(np.array_equal(s0,r) and np.array_equal(s0,s),'origin mismatch')
        if j==60:
            need(np.array_equal(r,stack(a/'final_params.npz')) and
                 np.array_equal(s,stack(b/'final_params.npz')),'end mismatch')
        gap = abs(r-s)
        changed = gap.max(1)>0
        beyond = (gap>5.e-6)&(gap>5.e-6+4*np.maximum(np.spacing(abs(r)),np.spacing(abs(s))))
        br = beyond.any(1)
        delta = gap[:,2]
        depth = 1000.*fb*abs(1./r[:,2].astype(float)-1./s[:,2].astype(float))
        for col,cond in enumerate((changed,br,depth>1)):
            first_id[(first_id[:,col]<0)&cond,col] = j
        for key,cond in [('any',changed),('scale',br),('D01',delta>.01),('z1mm',depth>1),
                         ('z100mm',depth>100),('z1m',depth>1000)]:
            if cond.any():
                log(key,j)
        maxima = gap.max(0)
        col = beyond.any(0)
        for i,key in enumerate(('u','v','D','q','s','a','c')):
            sl = (0,1,2,slice(3,7),slice(7,10),10,11)[i]
            if maxima[sl].any():
                log('raw_'+key,j)
            if col[sl].any():
                log('tol_'+key,j)
        row = dict(step=j,n=int(changed.sum()),above=int(br.sum()),D01=int((delta>.01).sum()),
                   z1mm=int((depth>1).sum()),z1m=int((depth>1000).sum()),max_z_mm=float(depth.max()),
                   mean_z_mm=float(depth.mean()),max_D=float(delta.max()),max_blocks=maxima.tolist(),
                   far_above=int((far&br).sum()),O_above=int((old&br).sum()))
        if job in ('photo','mix','group'):
            row['groups'] = [int((gap[:,i:k]!=0).any(1).sum()) for i,k in zip(split,split[1:])]
            row['above_blocks'] = [int(beyond[:,i:k].any(1).sum()) for i,k in zip(split,split[1:])]
            row['changed_max_O'] = float(depth[old].max())
            row['changed_max_H'] = float(depth[~old].max())
            row['log_diff'] = (y[j-1,:8]-z[j-1,:8]).tolist() if j else []
            row['max_uR'] = float(abs((r[:,0].astype(float)-s[:,0])-(r[:,2].astype(float)-s[:,2])).max())
            row['max_z_row'] = int(np.argmax(depth))
        seq.append(row)
    with (out/(job+'_first.npz')).open('xb') as f:
        np.savez(f,first=first_id)
    save(out/(job+'_steps.json'),seq)
    report = dict(first=first,end=seq[-1],n_far=int(far.sum()),max_init_m=float(initial['xyz'][:,2].max()),
                  last_photo_left=[float(w[-1,0]) for w in (y,z)],last_photo_right=[float(w[-1,1]) for w in (y,z)])
    print(job,first.get('any'),first.get('scale'),first.get('D01'),first.get('z1mm'),
          first.get('z1m'),seq[-1]['max_z_mm'],report['max_init_m'],flush=True)
    return report


def main(root,out):
    need(load(out/'identity.json')['seal']==PIN,'identity')
    k = camera(root)
    summary = {j:jobs(root,out,j,k['fx']*k['base']) for j in
               ('photo','mix','group')+tuple(x for x in JOBS if x not in ('photo','mix','group'))}
    save(out/'steps.json',summary)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
