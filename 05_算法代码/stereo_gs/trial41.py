"""Development-only optimization. Keep scoring and updates separate."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scene41 import K, ARMS, masks, surface, stereo, starting, train_targets, self_test
from render41 import load_graphdeco, cuda, cameras, Cloud, calibrated_loss, matrix
from score41 import score

CONFIG=dict(steps=160, lr_position_m=.009375, lr_logit_color=.045, lr_logit_opacity=.035,
            lr_log_scale=.008, lr_rotation=.005, start_opacity=.68,
            scale_px=[.70,.70,.32], checkpoints=[0,1,10,40,80,160],
            loss='masked stereo MSE black background', aa=False, motion=['free','fixed'])

def to_numpy(t):
    return t.detach().cpu().numpy().copy()

def fit(cams,images,z_start,mode,steps=160):
    photos=cuda(images)
    valid=cuda(train_targets())
    cloud=Cloud(cuda(starting(z_start)),photos[0],cuda(z_start/K.fx))
    if mode=='fixed':
        cloud.x.requires_grad_(False)
    opt=cloud.adam(CONFIG['lr_position_m'])
    init_diagnostic={}
    losses=[]
    for it in range(steps+1):
        opt.zero_grad(set_to_none=True)
        loss=calibrated_loss(cloud,cams,photos,valid)
        losses.append(loss.detach())
        if it<steps:
            loss.backward()
        if it==0 and mode!='fixed':
            grad=cloud.x.grad[:,2].view(K.height,K.width)
            init_diagnostic={'grad_z':to_numpy(grad)}
        if it in CONFIG['checkpoints'] or it==steps:
            with torch.no_grad():
                z,a,h=cloud.read(cams[0])
                pos=cloud.x.reshape(K.height,K.width,3)
                delta=(cloud.x-cloud.initial).view_as(pos)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite image loss')
                yield it, dict(mse=float(loss),psnr=float(-10*torch.log10(loss)),
                            move_xyz=float(delta.norm(dim=-1).mean()),
                            move_xy=float(delta[:,:,:2].norm(dim=-1).mean()),
                            move_z=float(delta[:,:,2].abs().mean()),
                            mean_opacity=float(cloud.a.sigmoid().mean()),
                            mean_sigma=float(cloud.s.exp().mean())), dict(z=to_numpy(z),a=to_numpy(a),
                            harmonic=to_numpy(h),pos=to_numpy(pos),**(init_diagnostic if it==0 else {}),
                            **({'history':to_numpy(torch.stack(losses))} if it==steps else {}))
        if it<steps:
            opt.step()

def one(cams,seed,amp,init,mode,folder,steps):
    z0=surface(*K.grid(),init)
    images=stereo(seed,amp)
    # Training has no access to score, masks, amplitude or identification labels.
    snapshots=list(fit(cams,images,z0,mode,steps))
    rows=[]
    common=np.logical_and.reduce([state['a']>=.1 for _,_,state in snapshots])
    for t,stats,d in snapshots:
        base=dict(seed=seed,amp=amp,init=init,mode=mode,step=t)
        metrics=score(d['z'],d['a'],d['harmonic'],d['pos'],amp)
        metrics['common_error']=score(d['z'],np.where(common,d['a'],0),d['harmonic'],d['pos'],amp).get('error')
        if 'grad_z' in d:
            m=masks()
            stats['descent_core_rim']=float(d['grad_z'][m['rim']].mean()-d['grad_z'][m['core']].mean())
        if t==1:
            stats['step_core_rim']=metrics['center_depth']-rows[0]['center_depth']
        rows.append({**base,**stats,**metrics})
    if folder:
        np.savez_compressed(folder/'state.npz',**{f'{k}_{t}':arr for t,_,d in snapshots for k,arr in d.items()})
        (folder/'trace.json').write_text(json.dumps(rows,allow_nan=False,indent=1)+'\n','utf8')
    return rows

def check(cams):
    self_test()
    for i,eye in enumerate((0.,K.base)):
        _,P,_,_=matrix(K,eye)
        u,v=K.grid()
        z=surface(u,v,1.2)
        xyz=K.xyz(u,v,z)
        p=xyz@P[:,:3].T+P[:,3]
        np.testing.assert_allclose((p[:,:,0]/p[:,:,3]+1)*K.width/2-.5,u-eye*K.fx/z,atol=1.e-11)
        np.testing.assert_allclose((p[:,:,1]/p[:,:,3]+1)*K.height/2-.5,v,atol=1.e-11)
    # Same-coordinate marker on an all-equal depth sheet: verify the GPU pixel convention.
    y,x=47,80
    onept=Cloud(cuda(K.xyz(x,y,np.array(30.))[None]),cuda([.5]),cuda([.3125]))
    with torch.no_grad():
        for i,c in enumerate(cams):
            z,a,h=onept.read(c)
            assert int(a.argmax())==y*K.width+x-i*32
            assert float(abs(z[a>.1]-30).max())<1.e-4
    for m in CONFIG['motion']:
        r=one(cams,41000,1.2,.6,m,None,10)
        print('smoke',m,[(s['step'],round(s['mse'],7),round(s['depth'],5)) for s in r],flush=True)
        assert r[-1]['mse']<r[0]['mse']
        assert (r[-1]['move_xyz']==0)==(m=='fixed')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--only',type=int,choices=[41001,41002,41003,41004])
    args=ap.parse_args()
    gs=load_graphdeco()
    cams=cameras(K,gs)
    if args.smoke:
        check(cams)
        return
    if not args.out:
        ap.error('Set --out to a fresh local directory')
    root=args.out
    root.mkdir(exist_ok=False,parents=True)
    info=dict(config=CONFIG, python=sys.version,torch=torch.__version__,device=torch.cuda.get_device_name(0),
              code={p.name:hashlib.sha256(p.read_text('utf8').encode()).hexdigest()
                    for p in Path(__file__).parent.glob('*.py')})
    (root/'settings.json').write_text(json.dumps(info,indent=1)+'\n','utf8')
    for seed in ([args.only] if args.only else list(range(41001,41005))):
        for i,(amp,init) in enumerate(ARMS):
            for mode in CONFIG['motion']:
                key=f'{seed}-{i}-{mode}'
                name=root/key
                name.mkdir()
                t=time.perf_counter()
                try:
                    rows=one(cams,seed,amp,init,mode,name,CONFIG['steps'])
                except Exception as error:
                    (name/'failure.txt').write_text(str(error),'utf8')
                    raise
                print(key,'%.2fs'%(time.perf_counter()-t),'%.5f->%.5f'%(rows[0].get('error',-1),rows[-1].get('error',-1)),flush=True)
    print('peak MiB',torch.cuda.max_memory_allocated()/2**20)

if __name__=='__main__':
    main()
