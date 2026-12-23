"""Audit stage-one data completeness, geography keys, and cross-table links."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import openpyxl

from stage1_download import ROOT, OUT, EVENTS, date_range, sha256, write_json
from stage1_acs import YEARS, TABLES


LOGS = ROOT / "logs"
SPATIAL = OUT / "spatial"
MTA_KEY = ["transit_timestamp", "station_complex_id", "payment_method", "fare_class_category"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_file(path):
    metadata = load_json(path.with_suffix(".json"))
    rows = pq.ParquetFile(path).metadata.num_rows
    if rows != metadata["rows"] or path.stat().st_size != metadata["size_bytes"] or sha256(path) != metadata["sha256"]:
        raise ValueError(f"Manifest mismatch: {path}")
    return {"file": str(path.relative_to(ROOT)), "rows": rows, "size_bytes": path.stat().st_size,
            "sha256": metadata["sha256"], "source": metadata["source"],
            "downloaded_at_utc": metadata["downloaded_at_utc"]}


def key_set(frame, columns):
    return set(frame[columns].itertuples(index=False, name=None))


def assert_unique(frame, columns, label):
    if frame[columns].isna().any(axis=1).any() or frame.duplicated(columns).any():
        raise ValueError(f"Missing or duplicate key: {label}")


def audit_event(event, inventory):
    mta_frames = []
    meta = load_json(OUT / "metadata" / "mta_counts" / f"{event.id}.json")
    expected = {row["day"][:10]: int(row["n"]) for row in meta["rows"]}
    all_fares = []
    dates = list(date_range(event.start, event.end))
    for day, _ in dates:
        path = OUT / "mta_ridership" / event.id / f"{day}.parquet"
        info = verified_file(path)
        inventory.append(info)
        if info["rows"] != expected[str(day)]:
            raise ValueError(f"MTA count mismatch: {path}")
        frame = pd.read_parquet(path)
        assert_unique(frame, MTA_KEY, str(path))
        if (frame.transit_timestamp.dt.date.astype(str) != str(day)).any() or (frame.transit_mode != "subway").any():
            raise ValueError(f"MTA time/mode outside download scope: {path}")
        if frame[["ridership", "latitude", "longitude"]].isna().any().any() or (frame.ridership < 0).any():
            raise ValueError(f"Unexpected MTA measurement values: {path}")
        # The official transfer estimate contains a few negative values.
        # Keep them as supplied for provenance and flag them in the audit.
        mta_frames.append({"date": str(day), "rows": len(frame), "stations": frame.station_complex_id.nunique(), "entries": frame.ridership.sum(),
                           "negative_transfer_rows": int(frame.transfers.lt(0).sum()),
                           "missing_transfer_rows": int(frame.transfers.isna().sum()),
                           "transfer_gt_ridership_rows": int(frame.transfers.gt(frame.ridership).sum())})
        fares = frame.groupby(["fare_class_category", "payment_method"], dropna=False).agg(rows=("ridership", "size"), entries=("ridership", "sum")).reset_index()
        all_fares.append(fares)
    fares = pd.concat(all_fares).groupby(["fare_class_category", "payment_method"], as_index=False)[["rows", "entries"]].sum()
    fares.insert(0, "event_id", event.id)
    mta = pd.DataFrame(mta_frames)
    mta.insert(0, "event_id", event.id)
    requests = []
    for start, end in date_range(event.start, event.end, 7):
        path = OUT / "nyc311" / event.id / f"{start}.parquet"
        inventory.append(verified_file(path))
        frame = pd.read_parquet(path)
        if frame.created_date.isna().any() or (frame.created_date < pd.Timestamp(start)).any() or (frame.created_date >= pd.Timestamp(end)).any():
            raise ValueError(f"311 date outside partition: {path}")
        requests.append(frame)
    request_rows = pd.concat(requests, ignore_index=True)
    assert_unique(request_rows, ["unique_key"], f"311 {event.id}")
    alert_path = OUT / "mta_alerts" / f"{event.id}.parquet"
    inventory.append(verified_file(alert_path))
    alerts = pd.read_parquet(alert_path)
    if alerts.date.isna().any() or (alerts.date < pd.Timestamp(event.start)).any() or (alerts.date >= pd.Timestamp(event.end)).any():
        raise ValueError(f"Service alert date outside window: {event.id}")
    requests_matched = pd.read_parquet(SPATIAL / "311_nearest_station" / f"{event.id}.parquet")
    if set(request_rows.unique_key) != set(requests_matched.unique_key) or len(request_rows) != len(requests_matched):
        raise ValueError(f"311 nearest-station linkage loses or duplicates source rows: {event.id}")
    focus = mta.loc[mta.date == str(event.focus_day)].iloc[0]
    subtotal = {"event_id": event.id, "days": len(mta), "mta_rows": int(mta.rows.sum()),
                "focus_day_mta_rows": int(focus.rows), "focus_day_mta_stations": int(focus.stations),
                "311_rows": len(request_rows), "311_with_valid_location": int(requests_matched.has_valid_location.sum()),
                "311_within_1000m": int(requests_matched.within_1000m.sum()), "service_alert_rows": len(alerts),
                "subway_alert_rows": int(alerts.agency.eq("NYCT Subway").sum()),
                "alert_event_ids": int(alerts.event_id.nunique()), "alert_duplicate_ids": int(alerts.alert_id.duplicated().sum()),
                "negative_transfer_rows": int(mta.negative_transfer_rows.sum()), "missing_transfer_rows": int(mta.missing_transfer_rows.sum()),
                "transfer_gt_ridership_rows": int(mta.transfer_gt_ridership_rows.sum())}
    return subtotal, fares, mta


def audit_acs(inventory):
    records = []
    dictionary = []
    for year in YEARS:
        folder = OUT / "acs" / str(year)
        boundary = folder / "nyc_block_groups.geoparquet"
        inventory.append(verified_file(boundary))
        ids = set(pd.read_parquet(boundary, columns=["GEOID"]).GEOID)
        for table in TABLES:
            path = folder / f"{table}.parquet"
            inventory.append(verified_file(path))
            meta = load_json(path.with_suffix(".json"))
            frame = pd.read_parquet(path)
            assert_unique(frame, ["GEOID"], f"ACS {year} {table}")
            reference = ids if meta["geography"] == "block_group" else {value[:11] for value in ids}
            if set(frame.GEOID) != reference:
                raise ValueError(f"ACS/TIGER identifiers disagree: {year} {table}")
            variables = load_json(path.with_name(f"{table}_variables.json"))["variables"]
            for column in frame.columns:
                if column in ("GEOID", "GEO_ID"):
                    continue
                suffix = column.rsplit("_", 1)[1]
                name = f"{table}_{suffix[1:]}{suffix[0]}"
                var = variables.get(name, {})
                dictionary.append({"year": year, "table": table, "local_column": column, "api_variable": name,
                                   "label": var.get("label", ""), "concept": var.get("concept", ""), "geography": meta["geography"]})
            records.append({"year": year, "table": table, "geography": meta["geography"], "rows": len(frame), "geography_keys_match": True})
    pd.DataFrame(dictionary).to_csv(OUT / "metadata" / "acs_field_dictionary.csv", index=False, encoding="utf-8-sig")
    return records


def audit_cms(inventory):
    summary = []
    for year in (2022, 2024):
        tables = {}
        for table in ("household", "person", "day", "trip"):
            path = OUT / "cms" / str(year) / f"{table}.parquet"
            inventory.append(verified_file(path))
            tables[table] = pd.read_parquet(path)
        household, person, day, trip = (tables[name] for name in ("household", "person", "day", "trip"))
        hh_key, person_key, day_key, trip_key = ["hh_id"], ["hh_id", "person_id"], ["hh_id", "person_id", "day_id"], ["hh_id", "person_id", "day_id", "trip_id"]
        for frame, key, label in [(household, hh_key, "household"), (person, person_key, "person"), (day, day_key, "day"), (trip, trip_key, "trip")]:
            assert_unique(frame, key, f"CMS {year} {label}")
        orphan = key_set(person, hh_key) - key_set(household, hh_key)
        summary.append({"year": year, **{name: len(frame) for name, frame in tables.items()},
                        "person_household_ids_without_household": len(orphan),
                        "person_rows_without_household": int((~person.hh_id.isin(household.hh_id)).sum()),
                        "day_person_keys_without_person": len(key_set(day, person_key) - key_set(person, person_key)),
                        "trip_day_keys_without_day": len(key_set(trip, day_key) - key_set(day, day_key))})
    inventory.append(verified_file(OUT / "cms" / "zones.parquet"))
    return summary


def cms_zone_codebook():
    zone_names = set(pd.read_parquet(OUT / "cms" / "zones.parquet").cms_zone)
    files = {
        2022: OUT / "metadata/documents/dt3g-khpi/Citywide_Mobility_Survey-_Relational-Datasets-Collections_Final.xlsx",
        2024: OUT / "metadata/documents/5mb3-padx/Citywide_Mobility_Survey-_Datasets-Collections_2024.xlsx",
    }
    rows = []
    for year, path in files.items():
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for row in workbook["Column Information"].iter_rows(values_only=True):
            if len(row) < 3 or not isinstance(row[1], str) or "cms_zone" not in row[1]:
                continue
            for cell in row[2:]:
                if not isinstance(cell, str) or not re.search(r"^1\s*-", cell.strip()):
                    continue
                for line in cell.splitlines():
                    match = re.fullmatch(r"\s*(\d+)\s*-\s*(.+?)\s*", line)
                    if match:
                        code, label = match.groups()
                        name = "Upper Manhattan" if label == "Northern Manhattan" else label
                        rows.append({"year": year, "table": row[0], "field": row[1], "code": code,
                                     "official_label": label, "spatial_zone_name": name if name in zone_names else None,
                                     "source_file": str(path.relative_to(ROOT))})
        workbook.close()
    pd.DataFrame(rows).to_csv(OUT / "metadata" / "cms_zone_codebook.csv", index=False, encoding="utf-8-sig")


def audit_spatial():
    station = pd.read_parquet(SPATIAL / "station_roster.parquet")
    assert_unique(station, ["event_id", "station_complex_id"], "station roster")
    coverage = pd.read_parquet(SPATIAL / "sensor_event_coverage.parquet")
    assert_unique(coverage, ["event_id", "window", "sensor_id"], "sensor coverage")
    matches = pd.read_parquet(SPATIAL / "station_event_flood_matches.parquet")
    assert_unique(matches, ["event_id", "window", "station_complex_id"], "station flood match")
    if len(matches) != len(station) * 2 or not coverage.coverage_fraction.between(0, 1).all():
        raise ValueError("Missing station window or invalid coverage fraction")
    pairs = pd.read_parquet(SPATIAL / "station_sensor_pairs_1km.parquet")
    assert_unique(pairs, ["event_id", "window", "station_complex_id", "sensor_id"], "station sensor pairs")
    if not pairs.distance_m.between(0, 1000).all():
        raise ValueError("Station-sensor pair distance outside 1 km")
    summaries = []
    for filename, geoid, prefix in [("station_block_group_catchments.parquet", "GEOID", "bg"),
                                    ("station_tract_catchments.parquet", "tract_geoid", "tract")]:
        frame = pd.read_parquet(SPATIAL / filename)
        assert_unique(frame, ["event_id", "station_complex_id", geoid], filename)
        if key_set(frame, ["event_id", "station_complex_id"]) != key_set(station, ["event_id", "station_complex_id"]):
            raise ValueError(f"Station coverage incomplete: {filename}")
        for radius in (300, 500, 800, 1000):
            if not frame[f"{prefix}_area_share_{radius}m"].between(0, 1).all():
                raise ValueError(f"Invalid area shares: {filename}")
        summaries.append({"file": filename, "rows": len(frame)})
    center = pd.read_parquet(SPATIAL / "station_center_block_group.parquet")
    zone = pd.read_parquet(SPATIAL / "station_cms_zone.parquet")
    if key_set(center, ["event_id", "station_complex_id"]) != key_set(station, ["event_id", "station_complex_id"]) or key_set(zone, ["event_id", "station_complex_id"]) != key_set(station, ["event_id", "station_complex_id"]):
        raise ValueError("Station center geography join loses stations")
    manifest = load_json(SPATIAL / "spatial_manifest.json")
    for filename, checksum in manifest["outputs"].items():
        if sha256(ROOT / filename) != checksum:
            raise ValueError(f"Spatial checksum mismatch: {filename}")
    return {"roster_rows": len(station), "sensor_coverage_rows": len(coverage), "station_window_rows": len(matches),
            "station_sensor_pair_rows": len(pairs), "station_center_without_bg": int(center.GEOID.isna().sum()),
            "station_center_without_cms_zone": int(zone.cms_zone.isna().sum()),
            "station_centers_on_multiple_bg": int(center.ambiguous_boundary_match.sum()), "catchments": summaries}


def main():
    inventory, summary, fares, daily = [], [], [], []
    for event in EVENTS:
        result, fare, day = audit_event(event, inventory)
        summary.append(result)
        fares.append(fare)
        daily.append(day)
        print(event.id, result, flush=True)
    acs = audit_acs(inventory)
    cms = audit_cms(inventory)
    cms_zone_codebook()
    inventory.append(verified_file(OUT / "mta_entrances" / "2024.parquet"))
    spatial = audit_spatial()
    pd.DataFrame(inventory).to_csv(OUT / "metadata" / "download_inventory.csv", index=False, encoding="utf-8-sig")
    pd.concat(fares).to_csv(OUT / "metadata" / "fare_categories_by_event.csv", index=False, encoding="utf-8-sig")
    pd.concat(daily).to_csv(OUT / "metadata" / "mta_daily_inventory.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT / "metadata" / "event_data_summary.csv", index=False, encoding="utf-8-sig")
    write_json(LOGS / "stage1_validation.json", {
        "validated_utc": datetime.now(timezone.utc).isoformat(), "verified_data_files": len(inventory),
        "events": summary, "acs": acs, "cms": cms, "spatial": spatial,
        "scope": "Downloaded source partitions validated by manifest hashes, API row counts, time ranges, and primary/geographic keys. CMS orphan keys reported without silent deletion.",
        "status": "pass_with_reported_source_limitations",
    })
    print("CMS reference integrity:", cms, flush=True)
    print("Spatial audit:", spatial, flush=True)
    print(f"Verified {len(inventory)} source-derived data files", flush=True)


if __name__ == "__main__":
    main()
