"""Download the analysis windows from NYC and NY State public Socrata data.

Daily subway and weekly 311 partitions are independently resumable. Each
partition is checked against the API count before it is published as Parquet.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import uuid

import pandas as pd
import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "stage1"
CITY = "https://data.cityofnewyork.us"
STATE = "https://data.ny.gov"


@dataclass(frozen=True)
class Event:
    id: str
    shock_start: date
    shock_end: date  # inclusive, NYC local date
    focus_day: date
    acs_year: int

    @property
    def start(self):
        return self.shock_start - timedelta(days=28)

    @property
    def end(self):
        return self.shock_end + timedelta(days=8)  # exclusive


EVENTS = (
    Event("2021-09-01_ida", date(2021, 9, 1), date(2021, 9, 2), date(2021, 9, 1), 2021),
    Event("2023-09-29_ophelia", date(2023, 9, 28), date(2023, 9, 29), date(2023, 9, 29), 2023),
    Event("2024-08-18_storm", date(2024, 8, 18), date(2024, 8, 18), date(2024, 8, 18), 2024),
    Event("2025-07-14_storm", date(2025, 7, 14), date(2025, 7, 14), date(2025, 7, 14), 2024),
)

MTA_COLUMNS = (
    "transit_timestamp,transit_mode,station_complex_id,station_complex,borough,"
    "payment_method,fare_class_category,ridership,transfers,latitude,longitude"
)
REQUEST_COLUMNS = (
    "unique_key,created_date,closed_date,agency,complaint_type,descriptor,"
    "location_type,incident_zip,borough,latitude,longitude,status,open_data_channel_type"
)
ALERT_COLUMNS = "alert_id,event_id,update_number,date,agency,status_label,affected,header,description"
CMS = {
    2022: {"household": "dt3g-khpi", "person": "7qdz-u9hr", "day": "5njs-bq3c", "trip": "x5mc-2gmi"},
    2024: {"household": "5mb3-padx", "person": "i2im-iqtt", "day": "naav-ygga", "trip": "wgnh-qwsg"},
}
PAGE_SIZE = 100_000


def date_range(start, end, step=1):
    while start < end:
        stop = min(start + timedelta(days=step), end)
        yield start, stop
        start = stop


def date_filter(field, start, end):
    return f"{field} >= '{start}T00:00:00' and {field} < '{end}T00:00:00'"


def request(url, params=None):
    for attempt in range(5):
        try:
            response = requests.get(url, params=params, timeout=(15, 150))
            if response.status_code in (429, 500, 502, 503, 504):
                response.raise_for_status()
            if not response.ok:
                raise ValueError(f"HTTP {response.status_code}: {response.text[:400]}")
            return response
        except (requests.RequestException, TimeoutError) as error:
            if attempt == 4:
                raise
            delay = min(60, 2 ** (attempt + 2))
            print(f"Retry {attempt + 1} in {delay}s: {url} ({type(error).__name__})", flush=True)
            time.sleep(delay)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_metadata(domain, dataset):
    path = OUT / "metadata" / "sources" / f"{dataset}.json"
    if path.exists():
        return
    data = request(f"{domain}/api/views/{dataset}.json").json()
    write_json(path, data)


def download_attachment(domain, dataset, attachment):
    filename = attachment["filename"]
    if Path(filename).name != filename:
        raise ValueError(f"Unsafe attachment filename: {filename}")
    output = OUT / "metadata" / "documents" / dataset / filename
    manifest = output.with_suffix(output.suffix + ".json")
    if output.exists() and manifest.exists() and sha256(output) == json.loads(manifest.read_text(encoding="utf-8"))["sha256"]:
        return f"SKIP {output.relative_to(OUT)}"
    url = f"{domain}/api/views/{dataset}/files/{attachment['assetId']}"
    response = request(url, {"download": "true", "filename": filename})
    content = response.content
    if not (content.startswith(b"%PDF-") if output.suffix.lower() == ".pdf" else content.startswith(b"PK")):
        raise ValueError(f"Unexpected attachment format for {filename}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(output)
    write_json(manifest, {"source": response.url, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                          "sha256": sha256(output), "size_bytes": len(content)})
    return f"OK {output.relative_to(OUT)} ({len(content):,} bytes)"


def count(domain, dataset, where=None):
    params = {"$select": "count(*) as n"}
    if where:
        params["$where"] = where
    return int(request(f"{domain}/resource/{dataset}.json", params).json()[0]["n"])


def normalize(frame, kind):
    frame = frame.replace("", pd.NA)
    if kind == "mta_ridership":
        numeric = ["ridership", "transfers", "latitude", "longitude"]
        timestamps = ["transit_timestamp"]
    elif kind == "nyc311":
        numeric = ["latitude", "longitude"]
        timestamps = ["created_date", "closed_date"]
    elif kind == "mta_alerts":
        numeric = ["update_number"]
        timestamps = ["date"]
    else:
        numeric, timestamps = [], []
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
    for column in timestamps:
        frame[column] = pd.to_datetime(frame[column], errors="raise")
    return frame


def download_partition(domain, dataset, kind, relative, where=None, select=None, order=None, expected=None):
    output = OUT / relative
    metadata = output.with_suffix(".json")
    params = {"$order": order or ":id"}
    if where:
        params["$where"] = where
    if select:
        params["$select"] = select
    source = f"{domain}/resource/{dataset}.csv"
    if output.exists() and metadata.exists():
        info = json.loads(metadata.read_text(encoding="utf-8"))
        if (info["source"] == source and info["query"] == params
                and output.stat().st_size == info["size_bytes"]
                and pq.ParquetFile(output).metadata.num_rows == info["rows"]
                and sha256(output) == info["sha256"]):
            return f"SKIP {relative}: {info['rows']:,}"
    if expected is None:
        expected = count(domain, dataset, where)
    pages = []
    for offset in range(0, max(expected, 1), PAGE_SIZE):
        query = dict(params, **{"$limit": PAGE_SIZE, "$offset": offset})
        response = request(source, query)
        frame = pd.read_csv(io.BytesIO(response.content), dtype="string", keep_default_na=False)
        if len(frame) != min(PAGE_SIZE, max(0, expected - offset)):
            raise ValueError(f"{relative}: expected {min(PAGE_SIZE, max(0, expected - offset))} rows, got {len(frame)} at offset {offset}")
        pages.append(frame)
    frame = normalize(pd.concat(pages, ignore_index=True), kind)
    if len(frame) != expected:
        raise ValueError(f"{relative}: expected {expected} rows, got {len(frame)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".parquet.part")
    frame.to_parquet(temporary, index=False, compression="zstd")
    if pq.ParquetFile(temporary).metadata.num_rows != expected:
        raise ValueError(f"Parquet row count mismatch: {relative}")
    temporary.replace(output)
    write_json(metadata, {
        "dataset_id": dataset, "source": source, "query": params,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(frame), "size_bytes": output.stat().st_size,
        "sha256": sha256(output), "columns": list(frame.columns),
        "types": {column: str(dtype) for column, dtype in frame.dtypes.items()},
    })
    return f"OK {relative}: {len(frame):,} rows ({output.stat().st_size:,} bytes)"


def mta_job(event, day, end, expected):
    dataset = "5wq4-mkjj" if day.year >= 2025 else "wujg-7c2s"
    where = f"{date_filter('transit_timestamp', day, end)} and transit_mode='subway'"
    # Source station and timestamp rows are retained separately for all fare classes.
    return download_partition(STATE, dataset, "mta_ridership",
                              f"mta_ridership/{event.id}/{day}.parquet", where, MTA_COLUMNS,
                              "transit_timestamp,station_complex_id,payment_method,fare_class_category,:id", expected)


def mta_counts(event):
    dataset = "5wq4-mkjj" if event.start.year >= 2025 else "wujg-7c2s"
    path = OUT / "metadata" / "mta_counts" / f"{event.id}.json"
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    else:
        where = f"{date_filter('transit_timestamp', event.start, event.end)} and transit_mode='subway'"
        query = {"$select": "date_trunc_ymd(transit_timestamp) as day,count(*) as n",
                 "$where": where, "$group": "day", "$order": "day", "$limit": 1000}
        rows = request(f"{STATE}/resource/{dataset}.json", query).json()
        write_json(path, {"source": f"{STATE}/resource/{dataset}.json", "query": query,
                          "downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "rows": rows})
    result = {date.fromisoformat(row["day"][:10]): int(row["n"]) for row in rows}
    expected_days = {start for start, _ in date_range(event.start, event.end)}
    if set(result) != expected_days:
        raise ValueError(f"{event.id}: missing days in MTA count response: {expected_days - set(result)}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["mta", "other", "cms", "docs"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    write_json(OUT / "metadata" / "event_windows.json", [{
        "event_id": e.id, "window_start_local": str(e.start), "shock_start_local": str(e.shock_start),
        "shock_end_local_inclusive": str(e.shock_end), "window_end_local_exclusive": str(e.end),
        "focus_day_local": str(e.focus_day), "acs_vintage": e.acs_year, "timezone": "America/New_York",
    } for e in EVENTS])
    jobs = []
    if args.task == "mta":
        for dataset in ["wujg-7c2s", "5wq4-mkjj"]:
            source_metadata(STATE, dataset)
        for event in EVENTS:
            counts = mta_counts(event)
            # Prioritize the shock day so spatial matching can start immediately.
            partitions = list(date_range(event.start, event.end))
            partitions.sort(key=lambda pair: (pair[0] != event.focus_day, pair[0]))
            jobs.extend((mta_job, (event, day, end, counts[day])) for day, end in partitions)
        jobs.sort(key=lambda job: job[1][1] != job[1][0].focus_day)
    elif args.task == "other":
        for dataset in ["erm2-nwe9", *CMS[2022].values()]:
            source_metadata(CITY, dataset)
        for dataset in ["7kct-peq7", "i9wp-a4ja"]:
            source_metadata(STATE, dataset)
        for table, dataset in CMS[2022].items():
            jobs.append((download_partition, (CITY, dataset, "cms", f"cms/2022/{table}.parquet")))
        jobs.append((download_partition, (STATE, "i9wp-a4ja", "station_entrances", "mta_entrances/2024.parquet")))
        for event in EVENTS:
            jobs.append((download_partition, (STATE, "7kct-peq7", "mta_alerts", f"mta_alerts/{event.id}.parquet",
                         date_filter("date", event.start, event.end), ALERT_COLUMNS, "date,alert_id,update_number,:id")))
            for start, end in date_range(event.start, event.end, 7):
                jobs.append((download_partition, (CITY, "erm2-nwe9", "nyc311", f"nyc311/{event.id}/{start}.parquet",
                             date_filter("created_date", start, end), REQUEST_COLUMNS, "unique_key,:id")))
    elif args.task == "cms":
        for year, tables in CMS.items():
            for table, dataset in tables.items():
                source_metadata(CITY, dataset)
                jobs.append((download_partition, (CITY, dataset, "cms", f"cms/{year}/{table}.parquet")))
        source_metadata(CITY, "sx7h-iavd")
        jobs.append((download_partition, (CITY, "sx7h-iavd", "cms_zones", "cms/zones.parquet")))
    else:
        sources = [(CITY, dataset) for dataset in ("dt3g-khpi", "5mb3-padx", "sx7h-iavd", "erm2-nwe9")]
        sources += [(STATE, dataset) for dataset in ("wujg-7c2s", "5wq4-mkjj", "7kct-peq7", "i9wp-a4ja")]
        for domain, dataset in sources:
            source_metadata(domain, dataset)
            info = json.loads((OUT / "metadata" / "sources" / f"{dataset}.json").read_text(encoding="utf-8"))
            for attachment in info.get("metadata", {}).get("attachments", []):
                if Path(attachment["filename"]).suffix.lower() in (".pdf", ".xlsx"):
                    jobs.append((download_attachment, (domain, dataset, attachment)))
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(func, *params): params for func, params in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                print(f"[{index}/{len(jobs)}] {future.result()}", flush=True)
            except Exception as error:
                print(f"[{index}/{len(jobs)}] FAILED {futures[future]}: {error}", flush=True)
                failures.append(str(error))
    print(f"Finished {args.task}: {len(jobs) - len(failures)}/{len(jobs)} partitions verified", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
