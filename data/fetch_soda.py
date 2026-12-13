"""Download the full SODA dataset (Kim et al., EMNLP 2023; CC BY 4.0) as Parquet.

Source:  https://huggingface.co/datasets/allenai/soda  (1,486,896 dialogues, 856 MB)
Output:  data/soda/raw/<split>-<n>.parquet   (git-ignored; rebuild with this script)

Run:     python -m data.fetch_soda            (or: python -m data.fetch_soda 16  for 16 connections)

Each file is cut into byte ranges that download in parallel, so a slow single connection is not the limit.
Every range is saved on its own and resumed if the connection drops; run the command again to continue.
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

RAW = Path(__file__).parent / "soda" / "raw"
BASE = "https://huggingface.co/datasets/allenai/soda/resolve/refs%2Fconvert%2Fparquet/default"
# (split, part, size in bytes) as listed by the Hugging Face dataset API:
#   https://huggingface.co/api/datasets/allenai/soda/tree/refs%2Fconvert%2Fparquet/default/<split>
# Hugging Face re-converts the dataset now and then; if a download fails with 404, update this list from that API.
FILES = [("train", 0, 688771672), ("validation", 0, 82869716), ("test", 0, 84204550)]
CHUNK = 16 << 20                                   # 16 MiB per range
WORKERS = 8

_lock = threading.Lock()
_done = 0                                          # bytes on disk, across all files


def parquet_files():
    """Local Parquet paths in a fixed order, so document ids are reproducible."""
    return [RAW / f"{split}-{part}.parquet" for split, part, _ in FILES]


def _add(n):
    global _done
    with _lock:
        _done += n


def fetch_range(url, path, start, end):
    """Download bytes [start, end] (inclusive) into path, resuming what is already there."""
    want = end - start + 1
    for attempt in range(50):
        have = path.stat().st_size if path.exists() else 0
        if have >= want:
            return
        try:
            with requests.get(url, stream=True, timeout=(15, 60),
                              headers={"Range": f"bytes={start + have}-{end}"}) as r:
                if r.status_code in (404, 416):    # the file moved or shrank: retrying cannot help
                    raise IOError(f"{path.name}: {r.status_code} for {url}. Hugging Face has changed the "
                                  "Parquet files; update FILES in data/fetch_soda.py from the API URL noted there.")
                r.raise_for_status()
                if r.status_code != 206:           # the server ignored the range: appending would corrupt the file
                    raise requests.RequestException(f"expected 206 Partial Content, got {r.status_code}")
                with path.open("ab") as f:
                    for block in r.iter_content(1 << 16):
                        f.write(block)
                        _add(len(block))
        except requests.RequestException as e:
            time.sleep(min(2 ** attempt, 30))
            if attempt % 5 == 4:
                print(f"\n  retrying {path.name}: {e}", flush=True)
    raise IOError(f"{path.name}: gave up after repeated failures; run the command again to resume")


def plan(split, part, size):
    """The ranges still needed for one file. A .part file from an earlier version is kept as the first bytes."""
    target = RAW / f"{split}-{part}.parquet"
    if target.exists() and target.stat().st_size == size:
        return target, 0, []
    prefix = RAW / f"{split}-{part}.part"
    have = min(prefix.stat().st_size, size) if prefix.exists() else 0
    ranges = []
    for i, start in enumerate(range(have, size, CHUNK)):
        end = min(start + CHUNK, size) - 1
        ranges.append((RAW / f"{split}-{part}.c{start:010d}", start, end))
    return target, have, ranges


def assemble(target, size, ranges):
    prefix = target.with_suffix(".part")
    with prefix.open("ab") as out:
        for path, _, _ in ranges:
            out.write(path.read_bytes())
    if prefix.stat().st_size != size:
        raise IOError(f"{target.name}: expected {size} bytes, got {prefix.stat().st_size}")
    prefix.replace(target)
    for path, _, _ in ranges:
        path.unlink()


def progress(total, stop):
    start, first = time.time(), _done
    while not stop.wait(1):
        rate = (_done - first) / max(time.time() - start, 1e-9)
        left = (total - _done) / rate if rate else float("inf")
        eta = f"{left / 60:.1f} min" if left != float("inf") else "?"
        print(f"\r  {_done / 2**20:7.1f} / {total / 2**20:.1f} MiB   {rate / 2**20:5.2f} MiB/s   eta {eta}   ",
              end="", flush=True)


def main(workers=WORKERS):
    global _done
    RAW.mkdir(parents=True, exist_ok=True)
    total = sum(size for _, _, size in FILES)
    jobs = []
    for split, part, size in FILES:
        target, have, ranges = plan(split, part, size)
        if not ranges:
            if not target.exists():                # a finished .part from an earlier run
                assemble(target, size, [])
            print(f"  have {target.name}")
            _done += size
            continue
        _done += have + sum(p.stat().st_size for p, _, _ in ranges if p.exists())
        jobs.append((target, size, ranges, f"{BASE}/{split}/{part:04d}.parquet"))

    stop = threading.Event()
    threading.Thread(target=progress, args=(total, stop), daemon=True).start()
    try:
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(fetch_range, url, p, s, e): target
                       for target, _, ranges, url in jobs for p, s, e in ranges}
            for f in as_completed(futures):
                f.result()
    finally:
        stop.set()
    print()
    for target, size, ranges, _ in jobs:
        assemble(target, size, ranges)
        print(f"  got  {target.name}")
    print(f"Saved {len(FILES)} files to {RAW}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else WORKERS)
