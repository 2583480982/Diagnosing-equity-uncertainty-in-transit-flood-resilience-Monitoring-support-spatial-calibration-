"""Fetch NYC ACS five-year detailed tables from the official Census Summary File.

The files are national, GEO_ID-sorted, pipe-delimited files. HTTP byte ranges
locate and retrieve the NY geographic block. We retain all published columns
for NYC's five counties, including margins of error, without an API key.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import time
import zipfile

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import requests

from stage1_download import OUT, sha256, write_json, request


YEARS = (2021, 2023, 2024)
TABLES = ("B01001", "B17001", "B18101", "B14001", "B23025", "B08301", "B08201", "B19001", "C17002", "B25044")
COUNTIES = ("005", "047", "061", "081", "085")
CENSUS = "https://www2.census.gov"
PROBE = 32 * 1024
CHUNK = 4 * 1024 * 1024


def ranged(session, url, start, end):
    for attempt in range(5):
        try:
            response = session.get(url, headers={"Range": f"bytes={start}-{end}",
                                                   "Accept-Encoding": "identity"}, timeout=(15, 120))
            response.raise_for_status()
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status_code != 206 or match is None:
                raise ValueError(f"Census did not honor a byte range for {url}: {response.status_code}")
            begin, finish, total = map(int, match.groups())
            if begin != start or finish != min(end, total - 1) or len(response.content) != finish - begin + 1:
                raise ValueError(f"Unexpected Content-Range for {url}: {match.group()}")
            return response.content, total
        except requests.RequestException as error:
            if attempt == 4:
                raise
            print(f"Retry Census {url} ({type(error).__name__})", flush=True)
            time.sleep(min(60, 2 ** (attempt + 2)))


def ny_slice(session, url, prefix, total):
    lower = (prefix + "36").encode()
    upper = (prefix + "37").encode()
    lo, hi = 0, total - 1
    # Find an interval containing the first row at or above the target prefix.
    while hi - lo > PROBE:
        mid = (lo + hi) // 2
        data, _ = ranged(session, url, mid, min(total - 1, mid + PROBE - 1))
        lines = data.splitlines()[1:-1]
        if not lines:
            raise ValueError(f"No complete row within Census probe: {url}")
        key = lines[0].split(b"|", 1)[0]
        if key < lower:
            lo = mid
        else:
            hi = mid
    start = max(0, lo - 2 * PROBE)
    data = bytearray()
    offset = start
    while offset < total:
        finish = min(total - 1, offset + CHUNK - 1)
        piece, _ = ranged(session, url, offset, finish)
        data.extend(piece)
        offset = finish + 1
        lines = data.splitlines()
        if offset < total and not data.endswith((b"\n", b"\r")):
            lines = lines[:-1]
        if start:
            lines = lines[1:]
        if lines and lines[-1].split(b"|", 1)[0] >= upper:
            break
    keys = [line.split(b"|", 1)[0] for line in lines]
    if not keys or keys[0] >= lower or (offset < total and keys[-1] < upper):
        raise ValueError(f"Byte slice does not bracket NY geography: {url}")
    if keys != sorted(keys):
        raise ValueError(f"Unexpected geographic ordering in Census file: {url}")
    wanted = tuple((prefix + "36" + county).encode() for county in COUNTIES)
    return [line for line, key in zip(lines, keys) if key.startswith(wanted)], (start, offset - 1)


def saved_ok(path):
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return False
    info = json.loads(meta.read_text(encoding="utf-8"))
    return (path.stat().st_size == info["size_bytes"] and sha256(path) == info["sha256"]
            and pq.ParquetFile(path).metadata.num_rows == info["rows"])


def get_table(year, table):
    out = OUT / "acs" / str(year) / f"{table}.parquet"
    if saved_ok(out):
        return f"SKIP ACS {year} {table}"
    url = f"{CENSUS}/programs-surveys/acs/summary_file/{year}/table-based-SF/data/5YRData/acsdt5y{year}-{table.lower()}.dat"
    with requests.Session() as session:
        initial, total = ranged(session, url, 0, PROBE - 1)
        header = initial.splitlines()[0]
        if not header.startswith(b"GEO_ID|"):
            raise ValueError(f"Unexpected ACS header {url}")
        records, bounds = ny_slice(session, url, "1500000US", total)
        geography = "block_group"
        if not records:
            records, bounds = ny_slice(session, url, "1400000US", total)
            geography = "tract"
        if not records:
            raise ValueError(f"No NYC records for {year} {table}")
    frame = pd.read_csv(io.BytesIO(b"\n".join([header, *records])), sep="|", dtype="string", keep_default_na=False)
    frame.insert(1, "GEOID", frame["GEO_ID"].str.split("US").str[1])
    if frame["GEOID"].duplicated().any():
        raise ValueError(f"Duplicate geography in {year} {table}")
    frame = frame.replace("", pd.NA)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".parquet.part")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(out)
    metadata_url = f"https://api.census.gov/data/{year}/acs/acs5/groups/{table}.json"
    metadata = request(metadata_url).json()
    write_json(out.with_name(f"{table}_variables.json"), metadata)
    write_json(out.with_suffix(".json"), {
        "source": url, "metadata_source": metadata_url, "year": year, "table": table,
        "geography": geography, "source_total_bytes": total,
        "ny_byte_range": list(bounds), "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(frame), "size_bytes": out.stat().st_size, "sha256": sha256(out),
        "columns": list(frame.columns), "counties": list(COUNTIES),
        "note": "Original E (estimate) and M (margin of error) fields preserved; blank values remain missing.",
    })
    return f"OK ACS {year} {table}: {len(frame):,} {geography} records ({bounds[1] - bounds[0] + 1:,} source bytes)"


def get_boundary(year):
    out = OUT / "acs" / str(year) / "nyc_block_groups.geoparquet"
    if saved_ok(out):
        return f"SKIP TIGER/Line {year}"
    archive = out.with_name(f"tl_{year}_36_bg.zip")
    url = f"{CENSUS}/geo/tiger/TIGER{year}/BG/{archive.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(".zip.part")
        with requests.get(url, timeout=(20, 150), stream=True) as response:
            response.raise_for_status()
            with temporary.open("wb") as file:
                for chunk in response.iter_content(1024 * 1024):
                    file.write(chunk)
        with zipfile.ZipFile(temporary) as z:
            if z.testzip() is not None:
                raise ValueError(f"ZIP checksum error: {url}")
        temporary.replace(archive)
    unpacked = out.parent / "tiger_ny_state"
    unpacked.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if not member.is_dir() and Path(member.filename).name == member.filename:
                target = unpacked / member.filename
                target.write_bytes(z.read(member))
    shape = unpacked / f"tl_{year}_36_bg.shp"
    frame = gpd.read_file(shape)
    frame = frame[frame["COUNTYFP"].isin(COUNTIES)].copy()
    if frame.empty or frame.crs is None or frame["GEOID"].duplicated().any():
        raise ValueError(f"Unexpected NYC boundary data for {year}")
    temporary = out.with_suffix(".geoparquet.part")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(out)
    write_json(out.with_suffix(".json"), {
        "source": url, "year": year, "rows": len(frame), "size_bytes": out.stat().st_size,
        "sha256": sha256(out), "source_archive_sha256": sha256(archive),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "crs": str(frame.crs),
        "invalid_geometries": int((~frame.geometry.is_valid).sum()), "counties": list(COUNTIES),
    })
    return f"OK TIGER/Line {year}: {len(frame):,} NYC block groups"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    args = parser.parse_args()
    jobs = [(get_boundary, (year,)) for year in args.years]
    jobs += [(get_table, (year, table)) for table in TABLES for year in args.years]
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(func, *params): params for func, params in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                print(f"[{index}/{len(jobs)}] {future.result()}", flush=True)
            except Exception as error:
                print(f"[{index}/{len(jobs)}] FAILED {futures[future]}: {error}", flush=True)
                failures.append(futures[future])
    print(f"Finished ACS: {len(jobs) - len(failures)}/{len(jobs)} downloads verified", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
