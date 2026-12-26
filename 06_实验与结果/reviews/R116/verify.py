"""Check only the rational inequalities in PRODUCT.md, using exact integers."""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import re

if not __debug__:
    raise RuntimeError("Use this arithmetic check with assertions enabled.")

doc=Path(__file__).resolve().with_name('PRODUCT.md').read_text(encoding='utf8')
lowers=tuple(map(int,re.findall(r'\d+',next(line for line in doc.splitlines() if line.strip().startswith('3968')))))
assert len(lowers)==7 and all(m**3*n**4<=10**12 for n,m in enumerate(lowers,2))
assert sum(lowers)==11310 and F(9,20)+F(sum(lowers),120000)>F(54,100)
assert F(108,1000)-F(108,1000)**2/2>F(102,1000)
limits=[F(-2446,1000),F(361,100),F(165,100),F(13,10)]
rows=[s for s in doc.splitlines() if s.startswith('| ') and '1000000' in s]
assert len(rows)==4
for i,row in enumerate(rows,1):
    index,x,sm,rem=row.strip('| ').split(' | ')
    arr=tuple(map(int,x.split(', ')))
    assert i==int(index) and sum(arr)==int(sm) and len(arr)==8
    for n,v in enumerate(arr,1):
        assert (v-1)**3*n**(2*i)<10**18<=v**3*n**(2*i)
    r=F(2*i,3)
    tail=F(1,4**i)*(8/(r-1)-F(1,2)+r/64)
    assert tail==F(rem.strip('$'))
    assert F(int(sm),10**6)+tail<limits[i-1]
z,a,b,c=limits
assert z/4+a/32+b/192+c/768==F(-93773,192000)<F(-488,1000)
assert a+b/4+c/12<F(4131,1000)
assert sum(F(488,1000)**i/factorial(i) for i in range(6))*F(614,1000)>1
assert 4*sum((F(1,2)**(2*j+1)+F(1,3)**(2*j+1))*(-1)**j/(2*j+1) for j in range(9)) < F(31416,10000)
assert (3*F(31416,10000)/2)**2<F(2811,1000)**3
assert F(1818,1000)**3>6
for gamma,bound,margin,target in ((85,343349843,997657,F(49,100)),(102,325793093,282907,F(464,1000))):
    r=F(1818*614,10**6)+(z+F((250-gamma)*4131,10**6))/F(2811,1000)
    assert r==F(bound,702750000) and target-r==F(margin,702750000)
print('7 lower + 32 upper cube bounds, 4 Euler tails, exp, pi, D, A, 2 margins verified.')
