"""Stage 3: observed flood, ASOS rainfall and line-level alert publication exposures."""

from datetime import datetime, timezone
import json
import re

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.spatial.distance import cdist

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import xy
from stage2_resilience import DEST as STAGE2


DEST = ROOT / "data" / "stage3"
RADII = (500, 800, 1000)
MINOR_MM = 101.6
INTERRUPT = {"part-suspended", "suspended", "cancellations", "stops-skipped", "stations-skipped", "no-scheduled-service", "substitute-buses", "busing"}
DELAY = {"delays", "some-delays", "severe-delays", "expect-delays", "delays-and-cancellations", "slow-speeds"}
PLANNED = re.compile(r"\b(?:planned work|planned maintenance|scheduled work|scheduled maintenance|planned service changes)\b", re.I)
RESTORED = re.compile(r"\b(?:(?:have|has) resumed|resumed (?:regular|normal) service|service (?:has )?resumed|back on schedule|getting back on schedule|(?:running|proceeding) with delays (?:in both directions )?after|(?:running|proceeding) after|regular service (?:has )?resumed)\b", re.I)
WEATHER = re.compile(r"\b(?:flood(?:ing|ed|waters?)?|water condition|water on (?:the )?tracks|heavy rain|rainstorm|stormwater|storm-related|severe weather|inclement weather)\b", re.I)
SHUTTLES = {"42": "FS", "141": "FS", "626": "FS", "627": "FS", "610": "GS", "611": "GS", **{str(n): "H" for n in range(199, 204)}}


def write_frame(frame, name, csv=False):
    path = DEST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    if csv:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    else:
        frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)
    print(f"Wrote {name}: {len(frame):,} rows", flush=True)


def normalized_routes(routes, sid=None):
    output = set()
    for text in routes:
        route = text.strip().upper()
        route = {"6X": "6", "7X": "7", "FX": "F"}.get(route, route)
        if route == "S" and sid is not None:
            route = SHUTTLES[sid]
        if route and route != "SI":
            output.add(route)
    return sorted(output)


def route_map(roster):
    rows = []
    for row in roster.itertuples(index=False):
        line = re.search(r"\(([^()]*)\)$", row.station_complex)
        if not line:
            raise ValueError(f"Unknown station routes {row.station_complex}")
        for route in normalized_routes(line.group(1).split(","), str(row.station_complex_id)):
            rows.append({"event_id": row.event_id, "station_complex_id": str(row.station_complex_id), "route": route})
    return pd.DataFrame(rows).drop_duplicates()


def hours_for(event):
    start = pd.Timestamp(event["shock_start_local"])
    end = pd.Timestamp(event["shock_end_local_inclusive"]) + pd.Timedelta(days=1)
    hours = pd.date_range(start-pd.Timedelta(hours=2), end+pd.Timedelta(hours=23), freq="h")
    return start, end, hours


def sensor_hourly(event, hours, floodnet, qc):
    a = hours.min().tz_localize("America/New_York").tz_convert("UTC")
    b = (hours.max()+pd.Timedelta(hours=1)).tz_localize("America/New_York").tz_convert("UTC")
    raw = floodnet.to_table(columns=["slug", "time", "depth_proc_mm"], filter=(ds.field("time") >= a.to_pydatetime()) & (ds.field("time") < b.to_pydatetime())).to_pandas()
    if raw.duplicated(["slug", "time"]).any():
        raise ValueError(f"Duplicate source minutes: {event['event_id']}")
    raw["timestamp_local"] = raw.time.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.floor("h")
    raw.loc[raw.depth_proc_mm < 0, "depth_proc_mm"] = np.nan
    raw = raw.rename(columns={"slug": "sensor_id"})
    stats = raw.groupby(["sensor_id", "timestamp_local"]).depth_proc_mm.agg(
        grid_minutes="size", valid_minutes="count", raw_peak_mm="max", raw_p95_mm=lambda s:s.quantile(.95)).reset_index()
    s = qc[(qc.timestamp >= a) & (qc.timestamp < b)].copy()
    s["timestamp_local"] = s.timestamp.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.floor("h")
    s = s.groupby(["sensor_id", "timestamp", "timestamp_local"], as_index=False).water_depth_mm.max()
    s["wet"] = s.water_depth_mm.gt(0)
    s["minor"] = s.water_depth_mm.ge(MINOR_MM)
    observed = s.groupby(["sensor_id", "timestamp_local"], as_index=False).agg(qc_peak_mm=("water_depth_mm", "max"),
                   qc_wet_minutes=("wet", "sum"), qc_minor_minutes=("minor", "sum"), qc_minutes=("timestamp", "size"))
    stats = stats.merge(observed, on=["sensor_id", "timestamp_local"], how="outer", validate="one_to_one")
    stats[["grid_minutes", "valid_minutes", "qc_minutes", "qc_wet_minutes", "qc_minor_minutes"]] = stats[["grid_minutes", "valid_minutes", "qc_minutes", "qc_wet_minutes", "qc_minor_minutes"]].fillna(0).astype(int)
    stats["qc_present"] = stats.qc_peak_mm.gt(0)
    stats["unvalidated_minor"] = (~stats.qc_present) & stats.raw_peak_mm.ge(MINOR_MM)
    stats["qualified30"] = stats.valid_minutes.ge(30) & ~stats.unvalidated_minor
    stats["qualified45"] = stats.valid_minutes.ge(45) & ~stats.unvalidated_minor
    stats["analysis_qc_depth_mm"] = stats.qc_peak_mm.fillna(0).where(stats.qualified30)
    stats.insert(0, "event_id", event["event_id"])
    return stats


def choose_sensor(joined, eligible, name, nearest=False, raw=False):
    f = joined[eligible].copy()
    keys = ["event_id", "station_complex_id", "timestamp_local"]
    depth = "raw_p95_mm" if raw else "analysis_qc_depth_mm"
    order = ["distance_m", depth] if nearest else [depth, "distance_m"]
    direction = [True, False] if nearest else [False, True]
    f = f.sort_values(keys+order+["sensor_id"], ascending=[True]*3+direction+[True])
    count = f.groupby(keys).sensor_id.nunique().rename(f"{name}_n_sensors").reset_index()
    f = f.drop_duplicates(keys)
    columns = {depth: f"{name}_depth_mm", "distance_m": f"{name}_distance_m", "sensor_id": f"{name}_sensor_id",
               "valid_minutes": f"{name}_valid_minutes"}
    if not raw:
        columns.update({"qc_wet_minutes": f"{name}_wet_minutes", "qc_minor_minutes": f"{name}_minor_minutes",
                        "raw_peak_mm": f"{name}_raw_peak_mm"})
    return f[keys+list(columns)].rename(columns=columns).merge(count,on=keys,validate="one_to_one")


def proximity(grid, pairs, sensors):
    keys = ["event_id", "station_complex_id", "timestamp_local"]
    join = pairs[["event_id", "station_complex_id", "sensor_id", "distance_m"]].merge(sensors, on=["event_id", "sensor_id"], validate="many_to_many")
    output = grid.copy()
    for radius in RADII:
        candidate = choose_sensor(join, join.qualified30 & join.distance_m.le(radius), f"qc{radius}")
        output = output.merge(candidate,on=keys,how="left",validate="one_to_one")
    for name, mask, near, raw in [("qc1000_strict",join.qualified45,False,False),("qc1000_nearest",join.qualified30,True,False),
                                ("qc1000_drystrict",join.qualified30 & (join.qc_present | join.raw_peak_mm.le(10)),False,False),
                                ("raw1000",join.valid_minutes.ge(30) & join.raw_p95_mm.notna(),False,True)]:
        output = output.merge(choose_sensor(join,mask,name,nearest=near,raw=raw),on=keys,how="left",validate="one_to_one")
    # Rolling sums only if the current and both preceding hours have a qualified sensor.
    output = output.sort_values(["station_complex_id", "timestamp_local"])
    output["qc1000_trailing3h_wet_minutes"] = output.groupby("station_complex_id").qc1000_wet_minutes.transform(lambda s:s.rolling(3,min_periods=3).sum())
    return output


def asos_hourly(events):
    pieces = []
    for path in sorted((ROOT / "data" / "01_raw").rglob("*.parquet")):
        if path.parent.name != "asos":
            continue
        raw = pd.read_parquet(path,columns=["valid(UTC)","precip"])
        raw["time"] = pd.to_datetime(raw["valid(UTC)"],utc=True,errors="raise").dt.tz_convert("America/New_York").dt.tz_localize(None)
        raw["rain_mm"] = pd.to_numeric(raw.precip,errors="coerce")*25.4
        raw.loc[raw.rain_mm.lt(0),"rain_mm"] = np.nan
        for event in events:
            _, _, hours = hours_for(event)
            sub = raw[raw.time.ge(hours.min())&raw.time.lt(hours.max()+pd.Timedelta(hours=1))]
            minute = sub.groupby("time").rain_mm.max()
            result = minute.groupby(minute.index.floor("h")).agg(valid_minutes="count",rain_mm="sum").reset_index(names="timestamp_local")
            result["station_id"] = path.stem
            result["event_id"] = event["event_id"]
            result.loc[result.valid_minutes.lt(45),"rain_mm"] = np.nan
            pieces.append(result)
    return pd.concat(pieces,ignore_index=True)


def rainfall(grid, roster, stations, hourly):
    times = sorted(grid.timestamp_local.unique()); ids = roster.station_complex_id.astype(str).tolist()
    station_ids = stations.station_id.tolist()
    piv = hourly.pivot(index="timestamp_local",columns="station_id",values="rain_mm").reindex(index=times,columns=station_ids)
    v = piv.to_numpy(); valid = np.isfinite(v)
    weather_points = stations.rename(columns={"lat":"latitude","lon":"longitude"})
    dist = cdist(xy(roster),xy(weather_points))
    w = 1/np.maximum(dist,1)**2
    num = np.nan_to_num(v,nan=0) @ w.T
    den = valid.astype(float) @ w.T
    rain = np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    f = pd.DataFrame({"timestamp_local":np.repeat(times,len(ids)),"station_complex_id":np.tile(ids,len(times)),
                      "rain_mm_h":rain.reshape(-1),"asos_valid_stations":np.repeat(valid.sum(axis=1),len(ids))})
    return grid.merge(f,on=["timestamp_local","station_complex_id"],validate="one_to_one")


def alerts_for(event, grid, routes):
    alerts = pd.read_parquet(OUT/"mta_alerts"/f"{event['event_id']}.parquet")
    alerts = alerts[alerts.agency.eq("NYCT Subway")].copy()
    alerts["timestamp_local"] = alerts.date.dt.floor("h")
    # Include preceding-hour publications for the first modeled hour.
    alerts = alerts[alerts.timestamp_local.between(grid.timestamp_local.min()-pd.Timedelta(hours=1),grid.timestamp_local.max())].copy()
    text = alerts.header.fillna("")+" "+alerts.description.fillna("")
    statuses = alerts.status_label.fillna("").map(lambda value:{s.strip() for s in value.split("|")})
    alerts["planned_text"] = text.str.contains(PLANNED)
    alerts["restoration_text"] = text.str.contains(RESTORED)
    alerts["weather_text"] = text.str.contains(WEATHER)
    alerts["interrupt_status"] = statuses.map(lambda s:bool(s&INTERRUPT))
    alerts["delay_status"] = statuses.map(lambda s:bool(s&DELAY))
    alerts["interrupt_flag"] = alerts.interrupt_status & ~alerts.planned_text & ~alerts.restoration_text
    alerts["delay_flag"] = alerts.delay_status & ~alerts.planned_text
    alerts["weather_interrupt_flag"] = alerts.interrupt_flag & alerts.weather_text
    alerts["route"] = alerts.affected.map(lambda s:normalized_routes(s.split("|")))
    expanded = alerts.explode("route").dropna(subset=["route"])
    expanded.insert(0,"case_id",event["event_id"])
    expected_routes = set(routes.route)
    if not set(expanded.route).issubset(expected_routes):
        raise ValueError(f"Unknown affected routes {set(expanded.route)-expected_routes}")
    labels = ["interrupt_flag","delay_flag","weather_interrupt_flag"]
    impact = expanded.groupby(["timestamp_local","route"])[labels].max().reset_index()
    all_hours = pd.date_range(grid.timestamp_local.min()-pd.Timedelta(hours=1),grid.timestamp_local.max(),freq="h")
    route_index = pd.MultiIndex.from_product([all_hours,sorted(expected_routes)],names=["timestamp_local","route"])
    impact = impact.set_index(["timestamp_local","route"]).reindex(route_index,fill_value=False).reset_index()
    impact = impact.sort_values(["route","timestamp_local"])
    for label in labels:
        impact[label+"_lag"] = impact.groupby("route")[label].shift(1,fill_value=False)
        impact[label+"_twohour"] = impact[label] | impact[label+"_lag"]
    route_hours = grid[["timestamp_local","station_complex_id"]].merge(routes[["station_complex_id","route"]],on="station_complex_id",validate="many_to_many").merge(impact,on=["route","timestamp_local"],validate="many_to_one")
    flags = [col for col in impact if col not in ("timestamp_local","route")]
    fraction = route_hours.groupby(["timestamp_local","station_complex_id"])[flags].mean().reset_index().rename(columns={col:col.replace("_flag","_share") for col in flags})
    n = routes.groupby("station_complex_id").route.nunique().rename("route_count").reset_index()
    result = grid.merge(fraction,on=["timestamp_local","station_complex_id"],validate="one_to_one").merge(n,on="station_complex_id",validate="many_to_one")
    return result, expanded, impact.assign(event_id=event["event_id"])


def main():
    events = json.loads((OUT/"metadata/event_windows.json").read_text(encoding="utf-8"))
    roster = pd.read_parquet(OUT/"spatial/station_roster.parquet")
    routes = route_map(roster)
    write_frame(routes,"station_routes.parquet")
    pairs = pd.read_parquet(OUT/"spatial/station_sensor_pairs_1km.parquet")
    pairs = pairs[pairs.window.eq("shock_period")]
    raw_path = next((ROOT/"data/02_preprocessed").rglob("floodnet.parquet"))
    qc_path = next((ROOT/"data/03_qc_events").rglob("events.parquet"))
    raw = ds.dataset(raw_path)
    qc = pd.read_parquet(qc_path)
    asos_sites = pd.read_csv(next((ROOT/"data/05_metadata").rglob("asos_stations.csv")))
    rain = asos_hourly(events)
    write_frame(rain,"asos_hourly.parquet")
    summaries, all_alerts, line_hours = [], [], []
    for event in events:
        eid = event["event_id"]
        start,end,hours = hours_for(event)
        stations = roster[roster.event_id.eq(eid)].sort_values("station_complex_id")
        grid = pd.MultiIndex.from_product([hours,stations.station_complex_id.astype(str)],names=["timestamp_local","station_complex_id"]).to_frame(index=False)
        grid.insert(0,"event_id",eid)
        grid["phase"] = np.select([grid.timestamp_local.lt(start),grid.timestamp_local.lt(end)],["lookback","shock"],default="post24")
        sensors = sensor_hourly(event,hours,raw,qc)
        write_frame(sensors,f"sensor_hourly/{eid}.parquet")
        grid = proximity(grid,pairs[pairs.event_id.eq(eid)],sensors)
        grid = rainfall(grid,stations,asos_sites,rain[rain.event_id.eq(eid)])
        grid, expanded, impact = alerts_for(event,grid,routes[routes.event_id.eq(eid)])
        all_alerts.append(expanded)
        line_hours.append(impact)
        write_frame(grid,f"station_hourly/{eid}.parquet")
        mta = pd.read_parquet(STAGE2/"hourly_panel"/f"{eid}.parquet",filters=[("timestamp_local",">=",hours.min()),("timestamp_local","<=",hours.max())])
        mta.station_complex_id = mta.station_complex_id.astype(str)
        model = mta.merge(grid,on=["timestamp_local","station_complex_id"],how="left",validate="many_to_one")
        if model.event_id.isna().any() or len(model)!=len(mta):
            raise ValueError("Stage 2–3 join incomplete")
        write_frame(model,f"model_panel/{eid}.parquet")
        shock = grid[grid.phase.eq("shock")]
        row = {"event_id":eid,"shock_station_hours":len(shock),"rain_covered":int(shock.rain_mm_h.notna().sum()),
               "interrupt_alert_station_hours":int(shock.interrupt_share_twohour.gt(0).sum()),
               "weather_interrupt_station_hours":int(shock.weather_interrupt_share_twohour.gt(0).sum()),
               "qualified_sensor_hours_shock":int((sensors.timestamp_local.ge(start)&sensors.timestamp_local.lt(end)&sensors.qualified30).sum())}
        for name in ["qc500","qc800","qc1000","qc1000_strict","qc1000_nearest","qc1000_drystrict","raw1000"]:
            depth = shock[f"{name}_depth_mm"]
            row[f"{name}_station_hours"] = int(depth.notna().sum())
            row[f"{name}_positive"] = int(depth.gt(0).sum())
            row[f"{name}_minor_plus"] = int(depth.ge(MINOR_MM).sum())
            row[f"{name}_stations"] = int(shock.loc[depth.notna(),"station_complex_id"].nunique())
        summaries.append(row)
        print(row,flush=True)
    write_frame(pd.concat(all_alerts,ignore_index=True),"alert_route_publications.parquet")
    write_frame(pd.concat(line_hours,ignore_index=True),"route_hourly_alerts.parquet")
    write_frame(pd.DataFrame(summaries),"exposure_summary.csv",csv=True)
    write_json(DEST/"exposure_manifest.json",{"time_utc":datetime.now(timezone.utc).isoformat(),"raw_flood_source_sha256":sha256(raw_path),"qc_source_sha256":sha256(qc_path),
               "station_radius_m":list(RADII),"input_stage2_manifest_sha256":sha256(STAGE2/"run_manifest.json"),
               "outputs":{str(p.relative_to(ROOT)):sha256(p) for p in DEST.rglob("*") if p.is_file() and p.suffix in (".parquet",".csv")}})


if __name__=="__main__":
    main()
