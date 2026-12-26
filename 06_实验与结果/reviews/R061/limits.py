"""Closed-form first-frame asymptotics and constants. Diagnostic rounding only."""
import json
from math import sin, sqrt, pi, exp
from pathlib import Path


here = Path(__file__).resolve().parent
obs = json.loads((here/"oblique.json").read_bytes())
q = 4*pi/5
a = 0.00018
sigma = 0.75
phi = lambda x:exp(-x*x/2)/sqrt(2*pi)
M = 2*phi(1)/sigma**2
T = (phi(0)+4*phi(sqrt(3)))/sigma**3
coeff = []
for s in (1,-1):
    g = (1+2*s)*sin(q)
    h,k = -g/5,3*g/5
    A = q*(2*pi-q)+(2*q-2*pi)*h
    B = q*(2*pi-q)+s*(2*q-2*pi)*k
    C = s*q*h+q*k-s*q*q
    coeff.append((3*A-3*B-8*C)/(2*sqrt(10)))
small = a*sqrt(sum(b*b for b in coeff)/2)
large = sqrt(2)*a*sin(q)
sample = obs["original"][-1]
if (abs(sample["true_min_over_t"][0]/small-1)>1e-13 or
        abs(sample["true_cond"][0]*sample["t"]**2-(large/small)**2)>1e-14):
    raise ArithmeticError("leading coefficient disagreement")
print(dict(M=M,T=T,coarse=sqrt(5)*M,linear=sqrt(2.5)/(pi*sigma**2),quadratic=5*T/12))
print(dict(nu_e=coeff,small=small,large=large,condition_prefactor=(large/small)**2))
print(dict(cancellation_limit=0.0003*q*(2*pi-q)/(2*sqrt(2)),
           frame_rms_at_upper=sqrt(5)*a*sin(q)/32,
           possible_noise_overlap_at_upper=2*a*sin(q)/32))
