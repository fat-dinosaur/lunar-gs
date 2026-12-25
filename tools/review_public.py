"""Inspect all reachable new commit trees, not just the last checkout.

Heuristics only. No network calls. Report only object and path, never a match.
"""
import argparse
import re
from pathlib import Path, PurePosixPath
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]
PATH = re.compile(
    r"(?i)(^|/)(local|raw|checkpoints|outputs|build|\.ssh|\.env(?:\..*)?|\.git-credentials|\.netrc|"
    r"node_modules|id_(?:rsa|ed25519)|__pycache__)(/|$)|"
    r"\.(pem|key|pfx|p12|zip|tar|7z|pdf|docx?|pptx?|xlsx?|tiff?|img|cub|npy|npz|dat|"
    r"spk|bsp|bc|pt|pth|ckpt|safetensors|bin|exe|pyc|bundle|dmp|db|sqlite)$")
SENSITIVE = re.compile(
    rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{24,}"
    rb"|sk-(?:proj-)?[A-Za-z0-9_-]{30,}|wxid_[a-z0-9]{8,}"
    rb"|(?i:[A-Z]:[\\/]Users[\\/]|/Users/[^/ \[\]\\\n]+/|@(?:mail2[.]sysu[.]edu[.]cn|qq[.]com))"
    rb"|01a[0-9a-f]{5}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}")
EXCEPTIONS = {".env.example"}


def git(*args):
    return subprocess.run(["git", "-C", str(BASE), *args], check=True,
                          stdout=subprocess.PIPE).stdout


def scan(start, end, *, noreply=False):
    with subprocess.Popen(["git","-C",str(BASE),"cat-file","--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as blobs:
        try:
            return inspect_range(start,end,noreply,blobs)
        finally:
            blobs.stdin.close()


def inspect_range(start,end,noreply,blobs):
    # rev-parse --verify turns arbitrary revision text into fixed hexadecimal IDs.
    def resolve(r):
        return git("rev-parse","--verify","--end-of-options",r+"^{commit}").strip().decode()
    last = resolve(end)
    revs = [last] if not start else git("rev-list",f"{resolve(start)}..{last}").decode().split()
    seen, warnings = set(), set()
    for rev in revs:
        meta=git("show","-s","--format=%ae%n%ce%n%B",rev)
        if SENSITIVE.search(meta):
            warnings.add((rev[:9],"sensitive commit metadata"))
        if noreply and any(not v.lower().endswith(b"@users.noreply.github.com")
                           for v in meta.splitlines()[:2]):
            warnings.add((rev[:9],"non-noreply commit identity"))
        for line in git("ls-tree","-rlz",rev).split(b"\0"):
            if not line:
                continue
            head,name = line.split(b"\t",1)
            path=name.decode("utf-8")
            mode,typ,oid,size=head.split()
            if mode not in (b"100644", b"100755") or (path not in EXCEPTIONS and PATH.search(path)):
                warnings.add((rev[:9],path+" [private path or non-regular file]"))
                continue
            if int(size)>2_000_000:
                warnings.add((rev[:9],path+" [oversize]"))
                continue
            key = oid, PurePosixPath(path).suffix.lower()
            if key in seen:
                continue
            seen.add(key)
            blobs.stdin.write(oid+b"\n")
            blobs.stdin.flush()
            got,kind,n = blobs.stdout.readline().split()
            if got!=oid or kind!=b"blob" or n!=size:
                raise ValueError("unexpected git output")
            body = blobs.stdout.read(int(n))
            if len(body)!=int(n) or blobs.stdout.read(1)!=b"\n":
                raise EOFError("short blob")
            if SENSITIVE.search(body):
                warnings.add((rev[:9],path+" [review content]"))
            if b"\0" in body and key[1] not in {".png",".jpg",".jpeg"}:
                warnings.add((rev[:9],path+" [unclassified binary]"))
    print("Reviewed",len(revs),"commits,",len(seen),"objects,",len(warnings),"flags")
    for rev,msg in sorted(warnings):
        print(rev,msg)
    return int(bool(warnings))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--since",help="exclusive base (e.g. origin/main), default HEAD tree only")
    p.add_argument("--end",default="HEAD")
    p.add_argument("--noreply",action="store_true",help="require GitHub noreply authors and committers")
    a=p.parse_args()
    sys.exit(scan(a.since,a.end,noreply=a.noreply))
