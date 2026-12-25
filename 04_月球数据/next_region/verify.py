"""Independent support check and edge construction for accepted geometry only."""
from screen import need,K as KM
from fractions import Fraction
from collections import defaultdict
from geometry import pairs,R
import math
import numpy as np
from shapely import points,distance,contains_xy


def az_verify(r,b,ws,data):
    # Exp map using a 3-D orthogonal basis rather than geometry.endpoint().
    t=np.arange(-85,86)
    a=85*np.ones_like(t)
    x,y=np.r_[a,-a,t,t],np.r_[t,t,a,-a]
    theta=np.hypot(x,y)/R
    cos=np.cos(theta)
    fx,fy=x*np.sinc(theta/np.pi)/R,y*np.sinc(theta/np.pi)/R
    min_m=math.inf
    max_spot=0.
    for w in ws:
        lon,lat=map(math.radians,[w.lon,w.lat])
        ce,se,cn,sn=math.cos(lon),math.sin(lon),math.cos(lat),math.sin(lat)
        triad=np.array([[ce*cn,se*cn,sn],[-se,ce,0],[-ce*sn,-se*sn,cn]])
        xx,yy,zz=triad.T @ np.array([cos,fx,fy])
        m=np.rad2deg(np.arctan2(yy,xx))%360
        n=np.rad2deg(np.arctan2(zz,np.hypot(xx,yy)))
        e=(m-r["x"])*KM*math.cos(math.radians(r["y"]))
        h=(n-r["y"])*KM
        poly=b["inner"]
        need(contains_xy(poly,e,h).all(),"170m perimeter")
        d=float(distance(poly.boundary,points(e,h)).min())*1000
        # ||D(exp)|| <= 1 here. Map distortion bounded by cosine ratio over 121 m.
        upper=math.radians(abs(w.lat))+121/R
        safety=.5*max(1.,math.cos(math.radians(r["y"]))/math.cos(upper))
        need(d>safety+1e-6,"uncertified edge")
        min_m=min(min_m,d-safety)
        for p in w.spots(data):
            l,f=map(math.radians,[p.lon,p.lat])
            u,i,j=triad @ np.array([math.cos(f)*math.cos(l),math.cos(f)*math.sin(l),math.sin(f)])
            mult=R/np.sinc(math.atan2(math.hypot(i,j),u)/math.pi)
            max_spot=max(max_spot,float(max(abs(i),abs(j))*mult))
    need(max_spot<=75,"point extent")
    return dict(perimeter_lower_m=round(min_m-1e-5,5),max_abs_axis_m=round(max_spot,6))


def export(data,ws):
    centers=[]
    spots=[]
    classes={"same":defaultdict(dict),"cross":defaultdict(dict)}
    used=set()
    for w in sorted(ws,key=lambda v:(v.orbit,v.north)):
        pts=w.spots(data)
        centers.append(dict(window=w.key,orbit=w.orbit,first_seq=w.first,frames=w.length,
                            lon_e=w.lon,lat_n=w.lat,east_m=w.east,north_m=w.north,
                            move_m=w.move,multi=w.merit[0],closed=w.merit[1],triangles=w.merit[2],
                            same=w.merit[3],cross=w.merit[5]))
        for p in pts:
            f=data[w.orbit][p.rec]
            key=f"{w.orbit}/{f.met}/{f.tick}/{p.s}"
            need(key not in used,"spot reused")
            used.add(key)
            spots.append(dict(window=w.key,local_id=p.key,clock_key=key,utc=f.utc,lon_e=p.lon,lat_n=p.lat))
        for a,b,d,az,k in pairs(pts):
            cls="same" if a.rec==b.rec else "cross"
            gr=classes[cls][w.orbit].setdefault(w.key,{})
            gr.setdefault((a.rec,b.rec),{}).setdefault(k,[]).append((a,b,d,az))
    edges=[]
    for name,by_orbit in classes.items():
        need(set(by_orbit)==set(data),"absent class")
        for o,by_win in by_orbit.items():
            total=Fraction(0)
            for win,groups in by_win.items():
                for g,bins in groups.items():
                    for k,entries in bins.items():
                        den=len(data)*len(by_win)*len(groups)*len(bins)*len(entries)
                        for a,b,d,az in entries:
                            total+=Fraction(1,den)
                            edges.append(dict(kind=name,window=win,a=a.key,b=b.key,distance_m=d,
                                              azimuth_mod180=az,bin15=k,weight_denominator=den))
            need(total==Fraction(1,len(data)),"class weight")
    return centers,spots,edges
