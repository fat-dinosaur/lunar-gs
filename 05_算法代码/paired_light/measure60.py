"""Station-first evaluation shared by E060 and later image-only stereo trials."""
import sys
from pathlib import Path
import numpy as np
from score59 import AREAS,AXES,STATIONS,LIGHT,REC,HOME,TOPS,crop,extract,layers,load,save,need,masks,open_file
from trial59 import signature as upstream59
from trial60 import ALL,DIRECT,CLASSIC,signature

ZONES=('small','mid','severe')

class Reference:
    """Reference and the frozen decision support. Never imported by a predictor."""
    def __init__(self,base,e59,station,fb):
        self.fb=fb
        self.s=station
        self.core=extract(e59,station)
        with open_file(base/'eval'/(station+'.npz'),
                load(REC/'E042/scores.json')[station]['reference_sha256']) as rec:
            self.q=crop(rec['q']).astype(bool)
            self.dt=crop(rec['disparity_px']).astype(float)
            self.zt=crop(rec['depth_m']).astype(float)
        labels=masks(station)
        self.areas={'full':self.q,'lower':self.q&crop(labels['lower']),'upper':self.q&crop(labels['upper'])}
        self.d,self.z,self.cls,self.pc=[],[],[],[]
        for j,label in enumerate(LIGHT):
            k=station+'_'+label
            d=self.core['d'+str(j)]
            self.d.append(d)
            with open_file(base/'run/predictions'/(k+'.npz'),
                    load(REC/'E044/predictions.json')['views'][k]['sgbm_sha256']) as rec:
                need(np.array_equal(d,crop(rec['disparity_px']),equal_nan=True),'raw')
                z=crop(rec['depth_m']).astype(float)
                self.z.append(z)
                self.cls.append(layers(d,z,self.dt,self.zt))
        self.union=(self.cls[0]!=3)|(self.cls[1]!=3)
        for j in (0,1):
            self.pc.append(abs(self.metres(self.core['p'+str(j)])-self.zt))
        self.edge=((self.d[0]>=64)&(self.d[0]<=65))|((self.d[1]>=64)&(self.d[1]<=65))

    def metres(self,d):
        z=self.fb/d.astype(float)
        for raw,old in zip(self.d,self.z,strict=True):
            z=np.where(d==raw,old,z)
        return z

    def stats(self,name,native,fallback,common):
        """Retain native, global complete-case and fixed-denominator coverage."""
        have=np.isfinite(native)
        d=np.where(have,native,fallback)
        need(np.all(d[self.q&self.union]>0),'missing fallback')
        z=self.metres(d)
        err=z-self.zt
        ae=abs(err)
        final=layers(d,z,self.dt,self.zt)
        bad=final==2
        rows=[]
        for key,area in self.areas.items():
            for j,tag in enumerate((*LIGHT,'U')):
                a=area&(self.union if j==2 else self.cls[j]!=3)
                n=int(a.sum())
                r=dict(pair=self.s+'_'+tag,area=key,method=name,n=n)
                for p,mask in (('',a),('native_',a&have),('common_',a&common)):
                    if p:
                        r[p+'n']=int(mask.sum())
                    need(mask.any(),'empty support')
                    r[p+'gross']=int(bad[mask].sum())
                    r[p+'mae_mm']=float(1000*ae[mask].mean())
                r['edge_n']=int(self.edge[a].sum())
                r['edge_gross']=int(bad[a&self.edge].sum())
                r['fine']=int((final[a]==0).sum())
                if j<2:
                    fine=a&(self.cls[j]==0)
                    gross=a&(self.cls[j]==2)
                    r.update(n_f=int(fine.sum()),n_g=int(gross.sum()),fine_bad=int(bad[fine].sum()),
                            keep_bad=int(bad[gross].sum()),gross_fine=int((final[gross]==0).sum()),
                            new_bad=int(bad[a&~gross].sum()),mae_f_mm=float(1000*ae[fine].mean()),
                            pc_mm=float(1000*self.pc[j][fine].mean()))
                    for zone,mask in zip(ZONES,(ae<=.1,(ae>.1)&(ae<=1),ae>1),strict=True):
                        r[zone+'_n']=int(mask[fine].sum())
                        sub=mask&fine
                        r[zone+'_delta']=float(1000*(ae[sub]-self.pc[j][sub]).sum()/r['n_f'])
                    for k,(axis,step) in AXES.items():
                        begin=[slice(None)]*3
                        end=begin.copy()
                        begin[axis]=slice(None,-step)
                        end[axis]=slice(step,None)
                        lo,hi=tuple(begin),tuple(end)
                        use=fine[lo]&fine[hi]
                        gaps=err[hi][use]-err[lo][use]
                        r[k+'_mm']=float(abs(gaps).mean()*1000)
                        r[k+'_n']=len(gaps)
                rows.append(r)
        return rows

def run60(base,e59,run,out):
    need(not out.exists(),'new result only')
    lock=load(REC/'E060/predictions.json')
    need(signature(run)==lock and upstream59(e59)==load(HOME/'predictions.json'),'locks')
    rows=[]
    for s in STATIONS:
        ref=Reference(base,e59,s,lock['stations'][s]['fb'])
        data=extract(run,s)
        need(set(data)==set(ALL),'arm set')
        common=ref.union.copy()
        for k,v in data.items():
            common&=np.isfinite(v)
            if k not in CLASSIC:
                need(np.isfinite(v[ref.union]).all(),'support '+k)
        for name in ALL:
            rows+=ref.stats(name,data[name],data['M'],common)
        print(s,len(rows),flush=True)
        del ref,data
    save(out,dict(rows=rows))

if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('POLAR E059_RUN E060_RUN NEW_SCORES')
    run60(*map(Path,sys.argv[1:]))
