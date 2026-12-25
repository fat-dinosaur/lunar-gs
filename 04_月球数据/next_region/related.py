"""Resolve additional observation ids to whole camera orbits from their new public catalog pages."""
from scenes import VIEW,request
from catalog import need,EXCLUDED
import re


def extra(r,online):
    resolved={}
    unknown=[]
    for obs in sorted(set(r["exclude_observations"].split("|"))-{r["image1"],r["image2"]}):
        pid=obs+"LC"
        try:
            page=request(pid+".html",VIEW+pid,online)
            d={k:v for k,v in re.findall(rb"<td>([^<]+)</th>\s*<td[^>]*>([^<]*)</td>",page)
               if k in (b"Product",b"Orbit number")}
            need(d[b"Product"]==(obs+"LE").encode(),"wrong related observation")
            resolved[obs]=int(d[b"Orbit number"])
        except Exception:
            unknown.append(obs)
    return resolved,unknown,sorted(set(resolved.values()) & EXCLUDED)
