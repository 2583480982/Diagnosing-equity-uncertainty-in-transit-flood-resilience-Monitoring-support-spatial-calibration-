"""Match event-specific subway stations to OTTER-NYC, census areas, and 311."""

from datetime import timedelta
from pathlib import Path
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pyproj import Transformer
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import shapely

from stage1_download import ROOT, OUT, EVENTS, date_range, sha256, write_json


SPATIAL = OUT / "spatial"
CRS = "EPSG:32618"  # UTM zone 18N, metres, suitable for NYC
RADII = (300, 500, 800, 1000)
COORDINATES = ("station_complex_id", "station_complex", "borough", "latitude", "longitude")
TRANSFORM = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)


def xy(frame, latitude="latitude", longitude="longitude"):
    return np.column_stack(TRANSFORM.transform(frame[longitude].to_numpy(dtype=float), frame[latitude].to_numpy(dtype=float)))


def read_source(name):
    files = list((ROOT / "data").glob(f"0*/0*/{name}"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one existing OTTER-NYC source for {name}, got {files}")
    return files[0]


def write_frame(frame, name):
    path = SPATIAL / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    frame.to_parquet(temp, index=False, compression="zstd")
    temp.replace(path)
    print(f"Wrote {name}: {len(frame):,} rows", flush=True)
    return path


def stations_for_event(event):
    parts = []
    for day, _ in date_range(event.start, event.end):
        path = OUT / "mta_ridership" / event.id / f"{day}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path, columns=list(COORDINATES)).drop_duplicates()
        frame["day"] = str(day)
        parts.append(frame)
    daily = pd.concat(parts, ignore_index=True)
    fields = list(COORDINATES)
    bad = daily[fields].isna().any(axis=1) | ~daily.latitude.between(40.45, 40.95) | ~daily.longitude.between(-74.30, -73.65)
    if bad.any():
        raise ValueError(f"{event.id} contains {bad.sum()} missing or implausible subway coordinates")
    votes = daily.groupby(fields, dropna=False).size().rename("days_with_location").reset_index()
    # Distinct coordinate/name combinations are audited; choose the most frequent
    # in the event window, including stations lacking a record on the shock day.
    votes = votes.sort_values(["station_complex_id", "days_with_location", "station_complex", "latitude", "longitude"],
                              ascending=[True, False, True, True, True])
    roster = votes.drop_duplicates("station_complex_id").copy()
    variation = daily.drop_duplicates(["station_complex_id", "latitude", "longitude"]).groupby("station_complex_id").size()
    roster["distinct_coordinate_pairs"] = roster.station_complex_id.map(variation)
    roster["observed_focus_day"] = roster.station_complex_id.isin(daily.loc[daily.day == str(event.focus_day), "station_complex_id"])
    shock_dates = {str(day) for day, _ in date_range(event.shock_start, event.shock_end + timedelta(days=1))}
    roster["observed_shock_period"] = roster.station_complex_id.isin(daily.loc[daily.day.isin(shock_dates), "station_complex_id"])
    roster.insert(0, "event_id", event.id)
    votes.insert(0, "event_id", event.id)
    return roster.reset_index(drop=True), votes


def utc_interval(start, end):
    return (pd.Timestamp(start, tz="America/New_York").tz_convert("UTC"),
            pd.Timestamp(end, tz="America/New_York").tz_convert("UTC"))


def coverage(catalog, observations, qc_minutes, qc_summary, label, start, end, event):
    a, b = utc_interval(start, end)
    minute_count = int((b - a).total_seconds() / 60)
    selected = observations[(observations.time >= a) & (observations.time < b)].copy()
    if selected.duplicated(["slug", "time"]).any():
        raise ValueError(f"Duplicate sensor-minute record in {event.id}")
    selected.loc[selected.depth_proc_mm < 0, "depth_proc_mm"] = np.nan
    stats = selected.groupby("slug").agg(
        grid_minutes=("time", "size"), valid_minutes=("depth_proc_mm", "count"),
        positive_minutes=("depth_proc_mm", lambda x: (x > 0).sum()),
        peak_processed_mm=("depth_proc_mm", "max"),
    )
    q = qc_minutes[(qc_minutes.timestamp >= a) & (qc_minutes.timestamp < b)]
    q_peaks = q.groupby("sensor_id").agg(qc_record_count=("water_depth_mm", "size"), qc_peak_mm=("water_depth_mm", "max"))
    overlapping = qc_summary[(qc_summary.start_time < b) & (qc_summary.end_time >= a)]
    event_counts = overlapping.groupby("sensor_id").event_id.nunique().rename("qc_event_count")
    result = catalog.merge(stats, left_on="sensor_id", right_index=True, how="left", validate="one_to_one")
    result = result.merge(q_peaks, left_on="sensor_id", right_index=True, how="left", validate="one_to_one")
    result = result.merge(event_counts, left_on="sensor_id", right_index=True, how="left", validate="one_to_one")
    for col in ("grid_minutes", "valid_minutes", "positive_minutes", "qc_record_count", "qc_event_count"):
        result[col] = result[col].fillna(0).astype(int)
    result["window_minutes"] = minute_count
    result["coverage_fraction"] = result.valid_minutes / minute_count
    result["has_valid_observation"] = result.valid_minutes > 0
    result["coverage_at_least_75pct"] = result.coverage_fraction >= 0.75
    result["has_qc_flood"] = result.qc_peak_mm > 0
    result["qc_minor_plus"] = result.qc_peak_mm >= 101.6
    result.insert(0, "window", label)
    result.insert(0, "event_id", event.id)
    result["window_start_utc"] = a
    result["window_end_utc_exclusive"] = b
    return result


def match_sensors(stations, sensors):
    distances = cdist(xy(stations), xy(sensors))
    station_metrics = stations.copy()
    station_metrics["window"] = sensors.window.iloc[0]
    masks = {
        "catalog": np.ones(len(sensors), dtype=bool),
        "active": sensors.has_valid_observation.to_numpy(),
        "coverage75": sensors.coverage_at_least_75pct.to_numpy(),
        "qc_flood": sensors.has_qc_flood.to_numpy(),
        "qc_minor_plus": sensors.qc_minor_plus.to_numpy(),
    }
    for name, mask in masks.items():
        subset = distances[:, mask]
        ids = sensors.sensor_id.to_numpy()[mask]
        if len(ids):
            positions = subset.argmin(axis=1)
            station_metrics[f"nearest_{name}_sensor_id"] = ids[positions]
            station_metrics[f"nearest_{name}_sensor_m"] = subset[np.arange(len(stations)), positions]
        else:
            station_metrics[f"nearest_{name}_sensor_id"] = pd.NA
            station_metrics[f"nearest_{name}_sensor_m"] = np.nan
        for radius in RADII:
            station_metrics[f"n_{name}_within_{radius}m"] = (subset <= radius).sum(axis=1)
    i, j = np.where(distances <= max(RADII))
    pairs = pd.DataFrame({"event_id": stations.event_id.iloc[0], "window": sensors.window.iloc[0],
                          "station_complex_id": stations.station_complex_id.to_numpy()[i],
                          "sensor_id": sensors.sensor_id.to_numpy()[j], "distance_m": distances[i, j]})
    pairs = pairs.merge(sensors.drop(columns=["event_id", "window"]), on="sensor_id", validate="many_to_one")
    return station_metrics, pairs


def census_matches(event, stations):
    path = OUT / "acs" / str(event.acs_year) / "nyc_block_groups.geoparquet"
    geography = gpd.read_parquet(path)[["GEOID", "geometry"]].to_crs(CRS)
    invalid = int((~geography.geometry.is_valid).sum())
    if invalid:
        geography.geometry = geography.geometry.make_valid()
    geography["bg_area_m2"] = geography.geometry.area
    geography = geography[geography.bg_area_m2 > 0].reset_index(drop=True)
    tract_area = geography.assign(tract_geoid=geography.GEOID.str[:11]).groupby("tract_geoid").bg_area_m2.sum()
    points = gpd.GeoDataFrame(stations[["event_id", "station_complex_id"]].copy(),
                              geometry=gpd.points_from_xy(stations.longitude, stations.latitude), crs="EPSG:4326").to_crs(CRS)
    centers = gpd.sjoin(points, geography, how="left", predicate="intersects")
    center_counts = centers.groupby("station_complex_id").GEOID.nunique()
    center_table = centers.drop(columns=["geometry", "index_right", "bg_area_m2"])
    center_table["acs_year"] = event.acs_year
    center_table["tract_geoid"] = center_table.GEOID.str[:11]
    center_table["ambiguous_boundary_match"] = center_table.station_complex_id.map(center_counts) > 1
    buffers = points.copy()
    buffers.geometry = buffers.geometry.buffer(max(RADII))
    candidates = gpd.sjoin(buffers, geography, predicate="intersects").reset_index(drop=True)
    point_lookup = points.set_index("station_complex_id").geometry
    point_array = point_lookup.loc[candidates.station_complex_id].array
    bg_array = geography.geometry.iloc[candidates.index_right.to_numpy()].array
    for radius in RADII:
        area = shapely.area(shapely.intersection(shapely.buffer(point_array, radius, quad_segs=16), bg_array))
        candidates[f"overlap_{radius}m_m2"] = area
        candidates[f"bg_area_share_{radius}m"] = (area / candidates.bg_area_m2).clip(0, 1)
    candidates["acs_year"] = event.acs_year
    candidates = candidates.drop(columns=["geometry", "index_right"])
    candidates["tract_geoid"] = candidates.GEOID.str[:11]
    overlap_columns = [f"overlap_{radius}m_m2" for radius in RADII]
    tract = candidates.groupby(["event_id", "station_complex_id", "acs_year", "tract_geoid"], as_index=False)[overlap_columns].sum()
    tract["tract_area_m2"] = tract.tract_geoid.map(tract_area)
    for radius in RADII:
        tract[f"tract_area_share_{radius}m"] = (tract[f"overlap_{radius}m_m2"] / tract.tract_area_m2).clip(0, 1)
    return pd.DataFrame(center_table), pd.DataFrame(candidates), tract, invalid


def requests_matches(event, stations):
    tree = cKDTree(xy(stations))
    parts = []
    for path in sorted((OUT / "nyc311" / event.id).glob("*.parquet")):
        source = pd.read_parquet(path, columns=["unique_key", "latitude", "longitude"])
        valid = source.latitude.between(40.40, 40.98) & source.longitude.between(-74.35, -73.60)
        part = source[["unique_key"]].copy()
        part.insert(0, "event_id", event.id)
        part["nearest_station_complex_id"] = pd.Series(pd.NA, index=part.index, dtype="string")
        part["distance_m"] = np.nan
        part["has_valid_location"] = valid
        if valid.any():
            distance, index = tree.query(xy(source[valid]))
            part.loc[valid, "distance_m"] = distance
            part.loc[valid, "nearest_station_complex_id"] = stations.station_complex_id.to_numpy()[index]
        for radius in RADII:
            part[f"within_{radius}m"] = part.distance_m <= radius
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    write_frame(result, f"311_nearest_station/{event.id}.parquet")
    return {"requests": len(result), "valid_locations": int(result.has_valid_location.sum()),
            "within_1000m": int(result.within_1000m.sum()), "duplicate_keys": int(result.unique_key.duplicated().sum())}


def cms_zone_matches(stations):
    zones = pd.read_parquet(OUT / "cms" / "zones.parquet")
    zones = gpd.GeoDataFrame(zones[["cms_zone"]], geometry=gpd.GeoSeries.from_wkt(zones["shape"]), crs="EPSG:4326")
    if not zones.geometry.is_valid.all():
        zones.geometry = zones.geometry.make_valid()
    points = gpd.GeoDataFrame(stations[["event_id", "station_complex_id"]].copy(),
                              geometry=gpd.points_from_xy(stations.longitude, stations.latitude), crs="EPSG:4326")
    joined = gpd.sjoin(points, zones, predicate="intersects", how="left").drop(columns=["geometry", "index_right"])
    return pd.DataFrame(joined)


def main():
    SPATIAL.mkdir(parents=True, exist_ok=True)
    catalog_path = read_source("sensor_catalog.csv")
    observations_path = read_source("floodnet.parquet")
    qc_minutes_path = read_source("events.parquet")
    qc_summary_path = read_source("event_summary.parquet")
    catalog = pd.read_csv(catalog_path, dtype={"sensor_id": "string"})
    if catalog.sensor_id.duplicated().any() or catalog[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Invalid sensor catalog")
    obs = ds.dataset(observations_path)
    qc_minutes = pd.read_parquet(qc_minutes_path)
    qc_summary = pd.read_parquet(qc_summary_path)
    stations_all, votes_all, sensors_all, metrics_all, pairs_all, bg_all, centers_all, tracts_all = [], [], [], [], [], [], [], []
    summaries = []
    request_stats = {}
    for event in EVENTS:
        stations, votes = stations_for_event(event)
        stations_all.append(stations)
        votes_all.append(votes)
        a, b = utc_interval(event.shock_start, event.shock_end + timedelta(days=1))
        observations = obs.to_table(columns=["slug", "time", "depth_proc_mm"], filter=(ds.field("time") >= a.to_pydatetime()) & (ds.field("time") < b.to_pydatetime())).to_pandas()
        windows = [("focus_day", event.focus_day, event.focus_day + timedelta(days=1)),
                   ("shock_period", event.shock_start, event.shock_end + timedelta(days=1))]
        for label, start, end in windows:
            sensors = coverage(catalog, observations, qc_minutes, qc_summary, label, start, end, event)
            metrics, pairs = match_sensors(stations, sensors)
            sensors_all.append(sensors)
            metrics_all.append(metrics)
            pairs_all.append(pairs)
            summary = {"event_id": event.id, "window": label, "stations_window_roster": len(stations),
                       "stations_observed_focus_day": int(stations.observed_focus_day.sum()),
                       "stations_observed_shock_period": int(stations.observed_shock_period.sum()),
                       "sensor_catalog_count": len(sensors), "grid_sensors": int(sensors.grid_minutes.gt(0).sum()),
                       "active_sensors": int(sensors.has_valid_observation.sum()),
                       "coverage75_sensors": int(sensors.coverage_at_least_75pct.sum()),
                       "qc_flood_sensors": int(sensors.has_qc_flood.sum()), "qc_minor_plus_sensors": int(sensors.qc_minor_plus.sum()),
                       "qc_peak_mm": sensors.qc_peak_mm.max(), "grid_valid_share": sensors.valid_minutes.sum()/sensors.grid_minutes.sum() if sensors.grid_minutes.sum() else np.nan,
                       "qc_event_segments": int(sensors.qc_event_count.sum())}
            for mask in ("active", "coverage75", "qc_flood", "qc_minor_plus"):
                for radius in RADII:
                    summary[f"stations_{mask}_{radius}m"] = int(metrics[f"n_{mask}_within_{radius}m"].gt(0).sum())
            summaries.append(summary)
            print(event.id, label, len(stations), summary["active_sensors"], summary["qc_flood_sensors"], summary["stations_qc_flood_1000m"], flush=True)
        center, bg, tracts, invalid = census_matches(event, stations)
        centers_all.append(center)
        bg_all.append(bg)
        tracts_all.append(tracts)
        request_stats[event.id] = requests_matches(event, stations)
        request_stats[event.id]["invalid_census_geometries_repaired"] = invalid
    tables = [(stations_all, "station_roster.parquet"), (votes_all, "station_location_audit.parquet"),
              (sensors_all, "sensor_event_coverage.parquet"), (metrics_all, "station_event_flood_matches.parquet"),
              (pairs_all, "station_sensor_pairs_1km.parquet"), (centers_all, "station_center_block_group.parquet"),
              (bg_all, "station_block_group_catchments.parquet"), (tracts_all, "station_tract_catchments.parquet")]
    outputs = [write_frame(pd.concat(frames, ignore_index=True), name) for frames, name in tables]
    outputs.append(write_frame(cms_zone_matches(pd.concat(stations_all, ignore_index=True)), "station_cms_zone.parquet"))
    summary_path = SPATIAL / "event_spatial_summary.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False, encoding="utf-8-sig")
    write_json(SPATIAL / "spatial_manifest.json", {"metric_crs": CRS, "source_coordinates": "EPSG:4326",
               "radii_metres": list(RADII), "sensor_minor_threshold_mm": 101.6,
               "station_roster": "Any station complex present in any daily subway partition; most frequent coordinate/name combination",
               "station_catchments": "Planar buffers with area overlap fraction for each block-group geometry; area share alone is not a population allocation",
               "requests_match": "Nearest event roster station center; invalid/missing coordinate retained as unmatched, all distances preserved",
               "otter_sources": {str(p.relative_to(ROOT)): sha256(p) for p in [catalog_path, observations_path, qc_minutes_path, qc_summary_path]},
               "311": request_stats, "outputs": {str(p.relative_to(ROOT)): sha256(p) for p in [*outputs, summary_path]}})


if __name__ == "__main__":
    main()
