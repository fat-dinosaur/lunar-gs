"""E022 only. The fixed-order three-pass arithmetic follows the original E020 byte contract."""
from threading import Lock
import struct

from .chain import frozen_mask
from .source import digest,need


class _Bound:
    __slots__=("_roster","_mask_sha","_target","_once")

    def __init__(self,roster,mask_sha,target):
        self._roster,self._mask_sha,self._target=roster,mask_sha,target
        self._once=Lock()

    @property
    def target_sha256(self):
        return self._target

    def extract(self,packets,eligible):
        return extract(packets,eligible,registry=self)


def extract(packets,eligible,*,registry):
    """A failed attempt is terminal as well. There is no durable lock in this component."""
    need(type(registry) is _Bound and registry._once.acquire(False),"unbound_or_spent")
    permit=registry
    registry=permit._roster
    mask,actual=frozen_mask(registry,eligible)
    need(actual==permit._mask_sha,"changed_mask")
    need(type(packets) is dict,"mapping_type")
    blocks=packets.copy()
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
