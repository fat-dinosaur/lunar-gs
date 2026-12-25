"""Serial, bounded PDS downloads confined to the nominated records. Opaque body I/O."""
import json
import re
import time
from freeze import CACHE, FMT, contract, need, sha

LOG = CACHE/"requests.jsonl"


class NoMultipart(Exception):
    pass


def put(name,body):
    path = CACHE/name
    need(path.parent==CACHE and not path.exists() and not path.is_symlink(),"cache path conflict")
    with path.open("xb") as f:
        f.write(body)


def multipart(content_type,buf,ranges,size):
    """Locate only MIME headers. Advance over all payloads by exact precommitted lengths."""
    match = re.search(r'boundary="?([A-Za-z0-9_.=<>-]+)',content_type,re.I)
    need(match is not None,"boundary")
    marker = b"--"+match[1].encode("ascii")
    pos = 2 if buf.startswith(b"\r\n") else 0
    out = []
    for start,end in ranges:
        need(buf.startswith(marker+b"\r\n",pos),"part marker")
        pos += len(marker)+2
        h = buf.find(b"\r\n\r\n",pos,pos+1024)
        need(h>=0,"MIME header")
        fields = re.findall(rb"(?im)^content-range[ \t]*:[ \t]*bytes\s+(\d+)-(\d+)/(\d+)\s*$",buf[pos:h])
        need(len(fields)==1 and tuple(map(int,fields[0]))==(start,end,size),"wrong multipart range")
        pos = h+4
        n = end-start+1
        out.append(buf[pos:pos+n])
        pos += n
        need(buf.startswith(b"\r\n",pos),"part length")
        pos += 2
    need(buf[pos:] in (marker+b"--",marker+b"--\r\n",marker+b"--\r\n\r\n"),"multipart end")
    return out


class PDS:
    def __init__(self):
        import requests
        self.http = requests.Session()
        self.http.headers.update({"Accept-Encoding":"identity","User-Agent":"LunarRDRMetadata/1.0"})
        windows,_,kernels = contract()
        self.allowed = {FMT:set()}
        for k in kernels.values():
            self.allowed[k["url"]] = set()
        for w in windows:
            url = kernels[w["orbit"]]["url"][:-4]+".dat"
            self.allowed.setdefault(url,set()).add((w["byte_start"],w["byte_end"]))
        CACHE.mkdir(exist_ok=True,parents=True)
        need(CACHE.resolve()==CACHE and not LOG.is_symlink(),"unexpected cache location")

    def get(self,url,ranges=(),size=0):
        need(url in self.allowed and bool(ranges)==bool(self.allowed[url]),"not authorized")
        need(len(set(ranges))==len(ranges) and set(ranges)<=self.allowed[url],"unlisted interval")
        multi = len(ranges)>1
        hdr = {}
        if ranges:
            hdr["Range"] = "bytes="+",".join(f"{a}-{b}" for a,b in ranges)
        limit = sum(b-a+1 for a,b in ranges) if ranges else 64000
        if multi:
            limit += 1024*len(ranges)+256
        log = [json.loads(s) for s in LOG.read_text("utf8").splitlines()] if LOG.exists() else []
        need(sum(s["charge"] for s in log)+limit<400_000_000,"network budget")
        if log:
            time.sleep(max(0.,log[-1]["end"]+1.4-time.time()))
        rec = dict(start=time.time(),url=url,ranges=ranges,status=0,charge=limit)
        try:
            with self.http.get(url,headers=hdr,stream=True,timeout=(12,45),allow_redirects=False) as r:
                status = rec["status"] = r.status_code
                ct = rec["content_type"] = r.headers.get("Content-Type","")
                cr = rec["content_range"] = r.headers.get("Content-Range","")
                rec["etag"] = r.headers.get("ETag","")
                rec["modified"] = r.headers.get("Last-Modified","")
                if multi and (status in (200,400,416,501) or
                              (status==206 and not ct.lower().startswith("multipart/byteranges"))):
                    raise NoMultipart
                need(status==(206 if ranges else 200),f"HTTP {status}")
                need(r.headers.get("Content-Encoding","identity")=="identity","encoded payload")
                if ranges and not multi:
                    a,b = ranges[0]
                    need(cr==f"bytes {a}-{b}/{size}","wrong range")
                length = int(r.headers.get("Content-Length",0))
                need(0<=length<=limit,"oversize")
                data = r.raw.read(limit+1,decode_content=False)
                need(0<len(data)<=limit and (not length or len(data)==length),"bad body length")
                rec["charge"] = len(data)
                if multi:
                    result = multipart(ct,data,ranges,size)
                else:
                    need(not ranges or len(data)==limit,"truncated")
                    result = [data]
                rec["payload_sha256"] = [sha(x) for x in result]
                return result
        finally:
            rec["end"] = time.time()
            with LOG.open("a",encoding="utf8") as f:
                f.write(json.dumps(rec)+"\n")


def metadata():
    client = PDS()
    _,_,kernels = contract()
    for url in [FMT]+[k["url"] for k in kernels.values()]:
        name = url.rsplit("/",1)[1]
        if not (CACHE/name).exists():
            data, = client.get(url)
            need(url==FMT or data.startswith(b"PDS_VERSION_ID"),"not a label")
            put(name,data)
            print(name,len(data))


if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument("--metadata",action="store_true",required=True)
    a.parse_args()
    metadata()
