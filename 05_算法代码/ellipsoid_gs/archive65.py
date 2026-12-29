"""E065. Registered comparisons of the factorial loss arms."""
from archive_adapter import run


def decide(rows):
    base=rows['D']
    primary,better={},{}
    for key in ARMS:
        r=rows[key]
        support=(r['half_answered']>=.99*base['half_answered'] and
                 r['main_n']-r['main_missing']>=.99*(base['main_n']-base['main_missing']))
        primary[key]=support and r['fine_capped_mm']<=14.5 and r['x4f_capped_mm']<=5.2 and r['main_fail']<=5800
        better[key]=(support and r['fine_capped_mm']<=.95*base['fine_capped_mm'] and
                     r['x4f_capped_mm']<=base['x4f_capped_mm'] and r['main_fail']<=base['main_fail'] and
                     r['main_capped_mm']<=base['main_capped_mm'] and r['main_missing']<=base['main_missing'])
    x,y=rows['PDSA'],rows['DT']
    forecast=(x['fine_capped_mm']<=14.8 and x['x4f_capped_mm']<=4.2 and
              x['main_fail']<=5350 and x['main_capped_mm']<=105)
    refuted=(x['fine_capped_mm']>16 or x['x4f_capped_mm']>4.7 or x['main_fail']>5600)
    thickness=(3.8<=y['x4f_capped_mm']<=4.3 and y['fine_capped_mm']>=15.5)
    return dict(split='development',cases=rows,joint=primary,better=better,any_joint=any(primary.values()),
                forecast=forecast,refuted=refuted,thickness_forecast=thickness)


ARMS=('D','DT','DP','PDSA')
if __name__=='__main__':
    data={m+s:(m,p) for m in ARMS for p,s in [('mid','60'),('final','')]}
    run('E065',data,('1f6eca9c','f1a9c52b','7dc73820'),decide)
