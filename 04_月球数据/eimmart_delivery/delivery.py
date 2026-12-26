"""No file operations, discovery, grants, score, or debug outputs."""
import struct

from .registry import Registry, digest, need


def extract(packets,eligible,*,registry):
    """Caller must establish single use and provenance, and bind prereg before packet access."""
    need(type(registry) is Registry and len(registry.windows)==364 and len(registry.points)==3374
         and len(registry.edges)==13827,"prereg_required")
    need(type(packets) is dict and type(eligible) is dict,"mapping_type")
    blocks,mask=packets.copy(),eligible.copy()
    need(all(type(k) is str and type(v) is bool for k,v in mask.items())
         and mask.keys()=={p.local_id for p in registry.points},"eligibility")
    need(all(type(k) is str and type(v) is bytes for k,v in blocks.items())
         and blocks.keys()=={name for name,_,_ in registry.windows},"window_set")
    for name,n,token in registry.windows:
        block=blocks[name]
        need(len(block)==n and digest(block)==token,"packet_integrity")

    # Full horizontal batch first, including every excluded key.
    for p in registry.points:
        raw=blocks[p.window]
        pos=p.base+40*p.slot
        need(struct.unpack_from("<iI",raw,p.base)==(p.met,p.tick),"clock_identity")
        lon,lat=struct.unpack_from("<ii",raw,pos)
        need(lon!=-2**31 and lon%3_600_000_000==p.lon and lat==p.lat,"position_identity")
        need(struct.unpack_from("<I",raw,pos+36)==(p.flag,) and
             struct.unpack_from("<H",raw,p.base+240)==(p.angle,),"quality_identity")

    # Only caller-eligible slots. No float subtraction or cross-window reference.
    anchors,values,rows={},[],[]
    for p in registry.points:
        v,relative,why=None,None,"prediction_missing"
        if mask[p.local_id]:
            code,=struct.unpack_from("<i",blocks[p.window],p.base+40*p.slot+8)
            if code>0:
                v=code
                relative=code-anchors.setdefault(p.window,code)
                why=""
            else:
                why="radius_missing" if code==-1 else "radius_nonpositive"
        values.append(v)
        rows.append(dict(window=p.window,local_id=p.local_id,relative_mm=relative,reason=why))
    for i,j in registry.edges:
        a,b=rows[i]["relative_mm"],rows[j]["relative_mm"]
        need((a is None)==(values[i] is None) and (b is None)==(values[j] is None),"missing_endpoint")
        if a is not None and b is not None:
            need(b-a==values[j]-values[i],"edge_invariant")
    return rows
