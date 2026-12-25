"""Release and reconstruct small plain-text CSV shards with one header per part.

These archives carry the score tables, not the private ledgers or raw images.
"""
import hashlib
import json
from pathlib import Path
import re

LIMIT = 1_400_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def put(path, data):
    check(not path.is_symlink(), "symlink")
    if path.exists():
        check(path.read_bytes()==data, "existing file differs: "+path.name)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def safe(name):
    check(isinstance(name,str) and re.fullmatch("[a-z][a-z_0-9]*[.]csv", name), "table name")


def release(source, folder, approved):
    """Explicit allowlist of already-scored CSVs with expected byte digests."""
    inventory = {}
    for name in sorted(approved):
        safe(name)
        raw = (source/name).read_bytes()
        check(digest(raw)==approved[name], "unapproved "+name)
        check(b"\r" not in raw and raw.endswith(b"\n"),"expected LF")
        lines = raw.splitlines(keepends=True)
        check(len(lines)>1 and b'"' not in raw, "expected unquoted scalar tables")
        head = lines[0]
        parts,chunk = [],bytearray(head)
        def emit():
            filename = f"{name[:-4]}_{len(parts)+1:02d}.csv"
            check(len(head)<len(chunk)<=LIMIT, filename)
            put(folder/filename,chunk)
            parts.append(dict(name=filename,rows=chunk.count(b"\n")-1,sha256=digest(chunk)))
        for row in lines[1:]:
            if len(chunk)+len(row)>LIMIT:
                emit()
                chunk = bytearray(head)
            chunk.extend(row)
        emit()
        inventory[name] = dict(rows=len(lines)-1,sha256=digest(raw),parts=parts)
    data = json.dumps(inventory,sort_keys=True,indent=2).encode("ascii")+b"\n"
    put(folder/"tables.json",data)
    restore(folder,approved)
    return digest(data)


def restore(folder, approved, out=None):
    table = json.loads((folder/"tables.json").read_bytes())
    check(set(table)==set(approved), "different inventory")
    found = {"tables.json"}
    files = {}
    for t, expected in approved.items():
        safe(t)
        entry = table[t]
        chunks = []
        for i,p in enumerate(entry["parts"],1):
            name=f"{t[:-4]}_{i:02d}.csv"
            check(name==p["name"] and name not in found, "part name")
            found.add(name)
            path = folder/name
            check(path.is_file() and not path.is_symlink() and path.stat().st_size<=LIMIT, "part")
            raw = path.read_bytes()
            check(digest(raw)==p["sha256"] and raw.count(b"\n")==1+p["rows"],name)
            header, sep, body = raw.partition(b"\n")
            check(sep and body.endswith(b"\n") and b"\r" not in raw, "newlines")
            if not chunks:
                head = header+sep
                chunks.append(head)
            check(header+sep==head,"column drift")
            chunks.append(body)
        raw = b"".join(chunks)
        check(digest(raw)==expected==entry["sha256"] and raw.count(b"\n")==1+entry["rows"],t)
        files[t] = raw
    check({p.name for p in folder.iterdir()}==found,"foreign parts")
    if out is not None:
        for name,data in files.items():
            put(out/name,data)
    return files
