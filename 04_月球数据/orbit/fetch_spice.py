"""按 kernels.csv 下载或离线校验 18 个内核。支持大文件分段和断点续传。"""
import argparse
import csv
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "local" / "orbit"
BLOCK = 4*1024*1024


def check(path, item):
    if path.stat().st_size != int(item["bytes"]):
        raise ValueError(f"内核大小不符 {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"内核 SHA-256 不符 {path}")


def download(path, item):
    import requests

    size = int(item["bytes"])
    tmp = path.with_suffix(path.suffix+".part")
    pos = tmp.stat().st_size if tmp.exists() else 0
    if pos > size or (size <= BLOCK and 0 < pos < size):
        raise ValueError(f"请先检查残缺文件 {tmp}")
    sources = [item["url"]]
    if item["solution"] == "grail":
        sources.append("https://imbrium.mit.edu/LRORS/DATA/SPK/"+path.name.upper())
    with requests.Session() as session:
        while pos < size:
            end = min(pos+BLOCK, size)-1
            headers = {"Accept-Encoding": "identity"}
            if size > BLOCK:
                headers["Range"] = f"bytes={pos}-{end}"
            for attempt in range(9):
                try:
                    url = sources[attempt % len(sources)]
                    with session.get(url, headers=headers, stream=True, timeout=(12, 45)) as r:
                        r.raise_for_status()
                        if size > BLOCK:
                            if (r.status_code != 206 or
                                    r.headers.get("Content-Range") != f"bytes {pos}-{end}/{size}"):
                                raise ValueError(f"服务器未按要求返回字节区间 {url}")
                        elif r.status_code != 200:
                            raise ValueError(f"响应状态 {r.status_code}，期望 200")
                        data = r.content
                    if len(data) != end-pos+1:
                        raise ValueError("分块长度不符")
                    break
                except (requests.RequestException, ValueError):
                    if attempt == 8:
                        raise
                    time.sleep(min(1.5**attempt, 12))
            with tmp.open("ab") as f:
                f.write(data)
            pos = end+1
            if size > BLOCK:
                print(path.name, pos, "/", size, flush=True)
    check(tmp, item)
    tmp.rename(path)


def inventory(cache=CACHE, fetch=False, jobs=1):
    with (HERE/"kernels.csv").open(encoding="utf-8", newline="") as f:
        items = list(csv.DictReader(f))
    if len(items) != len({row["filename"] for row in items}) or len(items) != 18:
        raise ValueError("内核清单缺项或重复")
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)

    def one(item):
        if Path(item["filename"]).name != item["filename"]:
            raise ValueError("清单仅允许内核文件名")
        path = cache/item["filename"]
        if path.exists() or not fetch:
            check(path, item)
        else:
            download(path, item)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, items))
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--fetch", action="store_true", help="缺文件才下载，默认只做离线检查")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    items = inventory(args.cache, args.fetch, args.jobs)
    print(len(items), "kernels OK", sum(int(row["bytes"]) for row in items), "bytes")
