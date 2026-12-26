"""Optional cross-check via actual two-frame Fourier synthesis. Not part of the proof."""
import json
from pathlib import Path

import mpmath as mp


def run():
    mp.mp.dps = 190
    here = Path(__file__).resolve().parent
    book = json.loads((here/"intervals.json").read_bytes())
    raw = json.loads((here/"witness.json").read_bytes())
    S,Q = int(book["scale"]),int(book["witness_scale"])
    excess = model = amplitude = mp.mpf(0)
    for row,w in zip(book["rows"],raw,strict=True):
        r = row["r"]
        first = [mp.mpf(0)]*(2*r+1)
        second = first.copy()
        grad,cost = 0,0
        z = [mp.mpf(k)/Q for k in w["z"]]
        if w["mu"] is None:
            nu = [1/(x*mp.fprod((x*x-y*y) for y in z if x!=y)) for x in z]
            norm = mp.fsum(map(abs,nu))
            mu = [y/norm for y in nu]
            eps = mp.mpf(0)
        else:
            mu = [mp.mpf(y)/int(row["normalizer"]) for y in w["mu"]]
            eps = {"critical":mp.tan(mp.pi/8)**(2*r),"2^-10":mp.mpf(2)**(-10),
                   "2^-28":mp.mpf(2)**(-28)}[w["eps"]]
        for x,y in zip(z,mu,strict=True):
            omega = 2*mp.asin(x/mp.sqrt(2))
            H = mp.exp(-9*omega**2/32)*mp.sinc(omega/2)
            c = x*y/(5*H*mp.sin(omega)*mp.cos(omega/8))
            cost += abs(c)
            # Raw f+ = 1/2 + c sin(omega(x-1/8)), f- = 1/2 - c sin(omega(x+1/8)).
            a = -1j*c*mp.exp(-1j*omega/8)
            b = +1j*c*mp.exp(+1j*omega/8)
            grad += H*(1j*omega*a).real
            for frame,d in ((first,0),(second,mp.mpf(1)/4)):
                delta = H*(a*mp.exp(1j*omega*d)-b*mp.exp(-1j*omega*d))/2
                phase = mp.exp(-1j*r*omega)
                step = mp.exp(1j*omega)
                for i in range(2*r+1):
                    frame[i] += (phase*delta).real
                    phase *= step
        if not int(row["lo"])<=grad*S<=int(row["hi"]):
            raise ValueError("derivative outside enclosure")
        amplitude = max(amplitude,cost)
        model = max(model,max(abs(u-v) for u,v in zip(first,second,strict=True)))
        excess = max(excess,max(map(abs,first+second))-eps)
    if amplitude>=mp.mpf(".5") or max(excess,model)>mp.mpf("1e-170"):
        raise ValueError("two-frame diagnostic failed")
    print("Two-frame checks",len(raw),"largest radiance budget",mp.nstr(amplitude,16),
          "identity error",mp.nstr(model,5),"noise excess",mp.nstr(excess,5))


if __name__=="__main__":
    run()
