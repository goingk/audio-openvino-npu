import concurrent.futures
import hashlib
import os
from pathlib import Path
import sys
import time
import urllib.request


URL = "https://storage.openvinotoolkit.org/dependencies/thirdparty/windows/npu_compiler/npu_compiler_vcl_windows_2026-8_5_0-c044760.zip"
EXPECTED_SHA256 = "5f5833ea4bacb1450d70225f0b85e8741aaa212f68b05c00657f225ed26a5276"
WORKERS = 12


def content_length():
    request = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "Codex"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def fetch_part(index, start, end, parts_dir):
    path = parts_dir / f"part-{index:02d}"
    expected = end - start + 1
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                URL,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Codex",
                },
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(f"unexpected HTTP status {response.status}")
                data = response.read()
            if len(data) != expected:
                raise RuntimeError(f"expected {expected} bytes, received {len(data)}")
            path.write_bytes(data)
            return index, len(data)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def main():
    out = Path(sys.argv[1])
    parts_dir = out.parent / (out.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    size = content_length()
    bounds = []
    for index in range(WORKERS):
        start = size * index // WORKERS
        end = size * (index + 1) // WORKERS - 1
        bounds.append((index, start, end))
    print(f"downloading {size} bytes in {WORKERS} ranges", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch_part, i, start, end, parts_dir) for i, start, end in bounds]
        for future in concurrent.futures.as_completed(futures):
            index, length = future.result()
            print(f"part {index:02d}: {length} bytes", flush=True)
    digest = hashlib.sha256()
    with out.open("wb") as target:
        for index in range(WORKERS):
            with (parts_dir / f"part-{index:02d}").open("rb") as source:
                while True:
                    block = source.read(8 * 1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
                    target.write(block)
    actual = digest.hexdigest()
    if actual != EXPECTED_SHA256:
        raise SystemExit(f"SHA256 mismatch: {actual}")
    print(f"SHA256 verified: {actual}", flush=True)


if __name__ == "__main__":
    main()
