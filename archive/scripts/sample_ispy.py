"""Download a bounded, CRC-checked subset of the public BreastDCEDL I-SPY1 ZIP."""
import argparse
import io
import json
import re
import struct
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

from project_data import DATA, save_json

URL = "https://zenodo.org/records/17274053/files/BreastDCEDL_spy1.zip?download=1"
SIZE = 2998069624
TAIL = 1048576
LIMIT = 400_000_000


def chunk(start, end):
    if not 0 <= start < end <= SIZE or end-start > LIMIT:
        raise ValueError("Invalid byte range")
    request = Request(URL, headers={"Range": f"bytes={start}-{end-1}",
                                    "User-Agent": "tumor-spread-prediction/0.1"})
    with urlopen(request, timeout=120) as r:
        if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
            raise ValueError("Range unavailable, refusing full archive")
        data = r.read(end-start)
        if len(data) != end-start:
            raise ValueError("Truncated download")
        return data


def unpack(info, data, start):
    offset = info.header_offset + SIZE - TAIL - start
    if data[offset:offset+4] != b"PK\x03\x04" or info.file_size > 64_000_000:
        raise ValueError("Unexpected ZIP entry")
    name, extra = struct.unpack_from("<HH", data, offset+26)
    pos = offset+30
    if data[pos:pos+name] != info.filename.encode():
        raise ValueError("ZIP name mismatch")
    pos += name + extra
    payload = data[pos:pos+info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompressobj(-15).decompress(payload, info.file_size+1)
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError("Invalid ZIP checksum")
    return payload


def selection(batch):
    exclude = set()
    for name, count in (("sample", 10), ("holdout", 8), ("expand", 16), ("confirm", 12),
                        ("audit", 12), ("scratch", None)):
        directory = DATA / "raw" / ("breastdcedl_ispy_" + name)
        if name == batch:
            return directory, count, exclude
        previous = json.loads((directory / "source.json").read_text())["cases"]
        if len(set(previous)) != count or len(previous) != count or exclude.intersection(previous):
            raise ValueError("Invalid previous pilot split")
        exclude.update(previous)
    raise ValueError("Unknown batch")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    parser.set_defaults(batch="sample")
    for name in ("holdout", "expand", "confirm", "audit", "scratch"):
        group.add_argument("--" + name, action="store_const", const=name, dest="batch")
    args = parser.parse_args()
    directory, n, exclude = selection(args.batch)
    directory.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(io.BytesIO(chunk(SIZE-TAIL, SIZE))) as archive:
        entries = {}
        for item in archive.infolist():
            match = re.fullmatch(r".*/(ISPY1_[0-9]+)_spy1_vis1_(acq0|acq1|mask)\.nii\.gz", item.filename)
            if match:
                key, phase = match.groups()
                entries.setdefault(key, {})[phase] = item
    ids = [k for k, v in entries.items() if len(v) == 3 and k not in exclude][:n]
    if n is None:
        n = len(ids)
        if not n or sum(i.file_size for k in ids for i in entries[k].values()) > 2_000_000_000:
            raise ValueError("Unexpected scratch dataset size")
    if len(ids) != n:
        raise ValueError("Incomplete pilot selection")
    source = directory / "source.json"
    if source.exists() and json.loads(source.read_text())["cases"] != ids:
        raise ValueError("Archive selection changed, refusing to replace the pilot split")
    total = TAIL
    for phases in (("mask",), ("acq0", "acq1")):
        files = [(entries[k][p], directory / f"{k}_{p}.nii.gz") for k in ids for p in phases]
        files = [(x, f) for x, f in files if not f.exists() or zlib.crc32(f.read_bytes()) != x.CRC]
        files.sort(key=lambda pair: pair[0].header_offset)
        while files:
            start = files[0][0].header_offset + SIZE - TAIL
            batch = []
            while files:
                item = files[0][0]
                stop = min(SIZE, item.header_offset + SIZE - TAIL + item.compress_size + 1024)
                if batch and stop-start > (100_000_000 if args.batch == "scratch" else LIMIT):
                    break
                end = stop
                batch.append(files.pop(0))
            total += end-start
            if total > (SIZE + TAIL if args.batch == "scratch" else LIMIT):
                raise ValueError("Sample exceeds download budget")
            print(f"Requesting {end-start} bytes for {len(batch)} files", flush=True)
            for attempt in range(5):
                time.sleep(3 * 2**attempt)
                try:
                    data = chunk(start, end)
                    break
                except (OSError, ValueError) as err:
                    print(err, flush=True)
                    if attempt == 4:
                        raise
            for info, dest in batch:
                dest.write_bytes(unpack(info, data, start))
    save_json(source, {"url": URL, "cases": ids, "bytes_this_run": total})
    if exclude:
        manifest = DATA / "manifests/pilot_ids.json"
        save_json(manifest, sorted(set(json.loads(manifest.read_text())) | set(ids)))
    print(f"Validated {n} studies")


if __name__ == "__main__":
    main()
