"""Local 1-sigma surfaces. Ray intersections here are not DGR outputs."""
import json
import sys
import numpy as np
from source395 import PUB, r, FB, DELTA, LABELS, local, require
sys.path.insert(0, str(PUB/'R379'))
import surface as sf

B = sf.basis(65,28)
BG = '#f1f5f7'
RAMP = sf.RAMP


def scene(data,focus):
    groups={k:local(data,k,focus) for k in data['fields']}
    center,span=sf.layout(groups,B,1.4)
    z=[v['z'] for group in groups.values() for v in group]
    lo,hi=np.floor(min(z)*1000),np.ceil(max(z)*1000)
    return groups,center,span,[lo,hi]


def render(group, center, span, limits):
    sf.LOW,sf.HIGH=np.array(limits)/1000
    rgb,owner=sf.paint(group,B,center,span)
    from scipy.ndimage import binary_erosion
    visible=owner==0
    edge=visible & ~binary_erosion(visible,iterations=3)
    rgb[edge]=[255,155,24]
    return rgb,int(visible.sum())


def audit(data):
    import hashlib
    ray=[]
    checks=[]
    for i in data['sites']:
        groups,center,span,lim=scene(data,i)
        pixels=[]
        for key,group in groups.items():
            q=group[0]
            A=B@q['L']
            M=A@A.T
            rho=np.sqrt(np.linalg.eigvalsh(M[:2,:2]))[::-1]
            h=1/np.linalg.norm(np.linalg.solve(A,[0,0,1]))
            ur=q['uv'][0]-FB/q['xyz'][2]+DELTA
            # Original full-image uL, v, uR, axial Z, projected axes and half-thickness.
            values=[q['uv'][0],q['uv'][2],ur,q['xyz'][2],*rho,h]
            ray.append([format(x,'.8f') for x in values])
            require(abs(ur-q['uv'][1])<1e-9, 'right camera')
            pixels.append(render(group,center,span,lim)[1])
        checks.append(dict(root=i, shown=len(group), visible_anchor_pixels=pixels))
    table=data['tables']
    result={}
    for key in LABELS:
        pt=table['points'][key,'H']
        edge=table['edges'][key,'HH']
        result[key]=dict(H_both=int(pt['both']),H_pass=int(pt['ok10']),
                         HH_cap100_mm=round(float(edge['cap100']),6),
                         HH_sign_unanswered=int(edge['relief_missing']),HH_flat_reverse=int(edge['flat_reverse']))
    return dict(manifest=r.MAN, core=r.read(r.HERE/'tables/decision.json')['reference']['crop_sha256'],
                index=r.INDEX, sample=checks, half_gate=result,
                geometry_sha256=hashlib.sha256(json.dumps(ray,separators=(',',':')).encode()).hexdigest()),ray
