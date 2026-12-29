"""E069 repeatable comparisons, including equal-mass displacement controls."""
from archive_adapter import run

ARMS=('D','G','U','S','B','H','T')


def decide(rows):
    d,g=rows['D'],rows['G']
    joint={}
    for arm in ARMS:
        r=rows[arm]
        support=(r['half_answered']>=.99*d['half_answered'] and
                 r['main_n']-r['main_missing']>=.99*(d['main_n']-d['main_missing']))
        joint[arm]=support and r['fine_capped_mm']<=14.5 and r['x4f_capped_mm']<=5.2 and r['main_fail']<=5800
    primary=(g['fine_capped_mm']<=.9*d['fine_capped_mm'] and g['x4f_capped_mm']<=d['x4f_capped_mm'] and
             g['main_fail']<=1.05*d['main_fail'] and g['half_answered']>=.99*d['half_answered'])
    controls={}
    for key in ('U','S'):
        r=rows[key]
        controls[key]=(g['fine_capped_mm']<=r['fine_capped_mm'] and g['main_fail']<=r['main_fail'] and
                       (g['fine_capped_mm']<=.95*r['fine_capped_mm'] or g['main_fail']<=.95*r['main_fail']))
    return dict(split='development',cases=rows,joint=joint,primary=primary,spatial=controls,
                any_joint=any(joint.values()),spatial_supported=all(controls.values()))


if __name__=='__main__':
    data={m+s:(m,p) for m in ARMS for p,s in [('mid','60'),('final','')]}
    run('E069',data,('11fb8e4e','a0a7b706','685e3635'),decide)
