"""E068. Joint gain and method-selection tests on the final states only."""
from archive_adapter import run


def decide(rows):
    d=rows['D']
    joint={}
    for name in ARMS:
        r=rows[name]
        support=(r['half_answered']>=.99*d['half_answered'] and
                 r['main_n']-r['main_missing']>=.99*(d['main_n']-d['main_missing']))
        joint[name]=support and r['fine_capped_mm']<=14.5 and r['x4f_capped_mm']<=5.2 and r['main_fail']<=5800

    def better(a,b):
        x,y=rows[a],rows[b]
        return (x['fine_capped_mm']<=.95*y['fine_capped_mm'] and x['x4f_capped_mm']<=.95*y['x4f_capped_mm']
                and x['main_fail']<=1.05*y['main_fail'] and x['half_answered']>=.99*y['half_answered'])
    n=rows['N']
    forecast=dict(fine=14.1<=n['fine_capped_mm']<=15.3,x4=3.1<=n['x4f_capped_mm']<=3.9,
                  errors=5150<=n['main_fail']<=5550,psnr=33.5<=n['psnr_L']<=36.)
    return dict(split='development',cases=rows,joint=joint,any_joint=any(joint.values()),
                forecast=forecast,K_vs_J=better('K','J'),N_vs_K=better('N','K'),N_vs_H=better('N','H'))


ARMS=('D','N','H','L','U','Z','X','K','J')
if __name__=='__main__':
    data={m+s:(m,p) for m in ARMS for p,s in [('mid','60'),('final','')]}
    run('E068',data,('99562319','6b0bb15f','8f19a7e0'),decide)
