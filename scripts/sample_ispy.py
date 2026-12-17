"""Download a bounded, CRC-checked subset of the public BreastDCEDL I-SPY1 ZIP."""
import io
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


def main():
    directory = DATA / "raw/breastdcedl_ispy_sample"
    directory.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(io.BytesIO(chunk(SIZE-TAIL, SIZE))) as archive:
        entries = {}
        for item in archive.infolist():
            match = re.fullmatch(r".*/(ISPY1_[0-9]+)_spy1_vis1_(acq0|acq1|mask)\.nii\.gz", item.filename)
            if match:
                key, phase = match.groups()
                entries.setdefault(key, {})[phase] = item
    ids = [k for k, v in entries.items() if len(v) == 3][:10]
    if len(ids) != 10:
        raise ValueError("Expected ten complete studies")
    total = TAIL
    for phases in (("mask",), ("acq0", "acq1")):
        files = [(entries[k][p], directory / f"{k}_{p}.nii.gz") for k in ids for p in phases]
        files = [(x, f) for x, f in files if not f.exists() or zlib.crc32(f.read_bytes()) != x.CRC]
        if not files:
            continue
        start = min(i.header_offset for i, _ in files) + SIZE - TAIL
        end = min(SIZE, max(i.header_offset+i.compress_size for i, _ in files) + SIZE - TAIL + 1024)
        total += end-start
        if total > LIMIT:
            raise ValueError("Sample exceeds 400 MB")
        print(f"Requesting {end-start} bytes", flush=True)
        time.sleep(3)
        data = chunk(start, end)
        for info, dest in files:
            dest.write_bytes(unpack(info, data, start))
    save_json(directory / "source.json", {"url": URL, "cases": ids, "bytes_this_run": total})
    print("Validated ten studies")


if __name__ == "__main__":
    main()
