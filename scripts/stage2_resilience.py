"""Stage 2: pre-event-only transit baselines and descriptive mobility resilience."""

from datetime import datetime, timezone
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from stage1_download import ROOT, OUT, sha256, write_json


DEST = ROOT / "data" / "stage2"
GROUPS = ["regular", "senior_disability", "fair_fares", "student", "other", "all_fares"]
FARES = {"full fare": "regular", "unlimited 7-day": "regular", "unlimited 30-day": "regular",
         "seniors & disability": "senior_disability", "senior & disability": "senior_disability",
         "seniors & disabilities": "senior_disability", "fair fare": "fair_fares", "fair fares": "fair_fares",
         "students": "student", "other": "other"}
HOLIDAYS = {"2021-09-06": "Labor Day", "2023-09-04": "Labor Day", "2023-09-25": "Yom Kippur / school closure",
            "2025-06-19": "Juneteenth", "2025-07-04": "Independence Day"}
STUDENT_START = {"2023-09-29_ophelia": "2023-09-07", "2025-07-14_storm": "2025-07-02"}
RADIO = 25.4
MIN_REFERENCE_DAYS = 2
MIN_DAY_EXPECTED = 20


def write_table(frame, name, csv=False):
    path = DEST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    if csv:
        frame.to_csv(temp, index=False, encoding="utf-8-sig")
    else:
        frame.to_parquet(temp, index=False, compression="zstd")
        if pq.ParquetFile(temp).metadata.num_rows != len(frame):
            raise ValueError(f"Parquet row count mismatch: {path}")
    temp.replace(path)
    print(f"Wrote {name}: {len(frame):,} rows", flush=True)


def ratio(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan), where=b > 0)


def weather():
    rows = []
    for path in sorted((ROOT / "data" / "01_raw").rglob("*.parquet")):
        if path.parent.name != "asos":
            continue
        frame = pd.read_parquet(path, columns=["valid(UTC)", "precip"])
        frame["time"] = pd.to_datetime(frame["valid(UTC)"], utc=True, errors="raise")
        frame["mm"] = pd.to_numeric(frame.precip, errors="coerce") * 25.4
        frame.loc[frame.mm < 0, "mm"] = np.nan
        # If a source contains repeated minute labels, take their maximum numeric amount once.
        values = frame.groupby("time").mm.max()
        values.index = values.index.tz_convert("America/New_York").normalize().tz_localize(None)
        daily = values.groupby(level=0).agg(valid_minutes="count", precipitation_mm="sum").reset_index(names="date")
        daily["station"] = path.stem
        rows.append(daily)
    stations = pd.concat(rows, ignore_index=True)
    valid = stations[stations.valid_minutes >= 720]
    daily = valid.groupby("date").agg(asos_stations=("station", "nunique"), max_daily_rain_mm=("precipitation_mm", "max")).reset_index()
    return daily, stations


def calendar(event, dates, rain):
    cal = pd.DataFrame({"date": dates})
    cal = cal.merge(rain, on="date", how="left", validate="one_to_one")
    cal["asos_stations"] = cal.asos_stations.fillna(0).astype(int)
    cal["weekday"] = cal.date.dt.dayofweek
    cal["daytype"] = np.where(cal.weekday < 5, "weekday", "weekend")
    cal["holiday"] = cal.date.dt.strftime("%Y-%m-%d").map(HOLIDAYS).fillna("")
    cal["heavy_rain"] = cal.max_daily_rain_mm >= RADIO
    cal["weather_unknown"] = cal.asos_stations == 0
    shock_start = pd.Timestamp(event["shock_start_local"])
    shock_end = pd.Timestamp(event["shock_end_local_inclusive"])
    cal["phase"] = np.select([cal.date < shock_start, cal.date <= shock_end], ["pre", "shock"], default="post")
    cal["focus_day"] = cal.date.eq(pd.Timestamp(event["focus_day_local"]))
    cal["student_calendar_eligible"] = cal.date.ge(pd.Timestamp(STUDENT_START.get(event["event_id"], event["window_start_local"])))
    cal["calendar_reference"] = cal.phase.eq("pre") & cal.holiday.eq("")
    cal["weather_reference"] = cal.calendar_reference & ~cal.heavy_rain & ~cal.weather_unknown
    cal["student_reference"] = cal.weather_reference & cal.student_calendar_eligible
    cal["primary_evaluation_day"] = cal.phase.ne("pre") & (cal.phase.eq("shock") | cal.holiday.eq(""))
    cal.insert(0, "event_id", event["event_id"])
    return cal


def observations(event, dates, roster):
    stations = roster.station_complex_id.astype(str).tolist()
    index = pd.MultiIndex.from_product([range(24), stations], names=["hour", "station"])
    shape = (len(dates), 24, len(stations), len(GROUPS))
    values = np.full(shape, np.nan)
    fare_present = np.zeros(shape, dtype=bool)
    station_present = np.zeros(shape[:-1], dtype=bool)
    mapping_rows = []
    for i, day in enumerate(dates):
        path = OUT / "mta_ridership" / event["event_id"] / f"{day:%Y-%m-%d}.parquet"
        raw = pd.read_parquet(path, columns=["transit_timestamp", "station_complex_id", "fare_class_category", "ridership"])
        raw["hour"] = raw.transit_timestamp.dt.hour
        raw["station"] = raw.station_complex_id.astype(str)
        raw["group"] = raw.fare_class_category.str.lower().str.split(" - ", n=1).str[-1].map(FARES)
        if raw.group.isna().any():
            raise ValueError(f"Unmapped fare categories: {raw.loc[raw.group.isna(), 'fare_class_category'].unique()}")
        if not raw.transit_timestamp.dt.normalize().eq(day).all() or not set(raw.station).issubset(stations):
            raise ValueError(f"Unexpected timestamp or station in {path}")
        grouped = raw.groupby(["hour", "station", "group"]).ridership.sum().unstack("group")
        grouped = grouped.reindex(index=index, columns=GROUPS[:-1])
        present = grouped.notna().any(axis=1).to_numpy().reshape(24, len(stations))
        group_values = grouped.fillna(0).to_numpy().reshape(24, len(stations), len(GROUPS)-1)
        group_presence = grouped.notna().to_numpy().reshape(group_values.shape)
        values[i, :, :, :-1] = np.where(present[..., None], group_values, np.nan)
        values[i, :, :, -1] = np.where(present, group_values.sum(axis=-1), np.nan)
        fare_present[i, :, :, :-1] = group_presence
        fare_present[i, :, :, -1] = present
        station_present[i] = present
        if not np.isclose(np.nansum(values[i, :, :, -1]), raw.ridership.sum()):
            raise ValueError(f"Ridership totals not conserved: {path}")
        mapping_rows.append(raw.groupby(["fare_class_category", "group"]).ridership.agg(rows="size", entries="sum").reset_index())
    mapping = pd.concat(mapping_rows).groupby(["fare_class_category", "group"], as_index=False)[["rows", "entries"]].sum()
    mapping.insert(0, "event_id", event["event_id"])
    return values, station_present, fare_present, mapping


def estimate(cube, cal, rain_filter=True, statistic="mean"):
    predicted = np.full_like(cube, np.nan)
    support = np.zeros(cube.shape, dtype=np.int16)
    fallback = np.zeros(cube.shape, dtype=bool)
    eligible = cal.weather_reference.to_numpy() if rain_filter else cal.calendar_reference.to_numpy()
    for g, name in enumerate(GROUPS):
        mask = eligible.copy()
        if name == "student":
            mask &= cal.student_calendar_eligible.to_numpy()
        for i in range(len(cal)):
            available = mask.copy()
            available[i] = False  # leave-one-date-out on all reference dates
            dow = available & cal.weekday.eq(cal.weekday.iloc[i]).to_numpy()
            daytype = available & cal.daytype.eq(cal.daytype.iloc[i]).to_numpy()
            # An absent station hour remains missing in training as well.
            exact = cube[dow, :, :, g]
            pool = cube[daytype, :, :, g]
            n_exact = np.isfinite(exact).sum(axis=0)
            n_pool = np.isfinite(pool).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fn = np.nanmean if statistic == "mean" else np.nanmedian
                exact_value = fn(exact, axis=0)
                pool_value = fn(pool, axis=0)
            use_exact = n_exact >= MIN_REFERENCE_DAYS
            use_pool = ~use_exact & (n_pool >= MIN_REFERENCE_DAYS)
            predicted[i, :, :, g] = np.where(use_exact, exact_value, np.where(use_pool, pool_value, np.nan))
            support[i, :, :, g] = np.where(use_exact, n_exact, np.where(use_pool, n_pool, 0))
            fallback[i, :, :, g] = use_pool
    return predicted, support, fallback


def summarize(obs, base, fallback, axis):
    known = np.isfinite(base)
    paired = known & np.isfinite(obs)
    expected_total = np.sum(np.where(known, base, 0), axis=axis)
    expected = np.sum(np.where(paired, base, 0), axis=axis)
    actual = np.sum(np.where(paired, obs, 0), axis=axis)
    obs_total = np.nansum(obs, axis=axis)
    slot_count = np.sum(np.ones(obs.shape, dtype=np.int8), axis=axis)
    deficits = np.sum(np.where(paired, np.maximum(base - obs, 0), 0), axis=axis)
    error = np.sum(np.where(paired, np.abs(obs - base), 0), axis=axis)
    pool_amount = np.sum(np.where(paired & fallback, base, 0), axis=axis)
    return {"actual_entries": actual, "all_observed_entries": obs_total, "expected_entries": expected,
            "expected_all_supported": expected_total, "ri": ratio(actual, expected),
            "net_loss_entries": expected - actual, "positive_deficit_entries": deficits,
            "ri_missing_as_zero": ratio(actual, expected_total), "expected_coverage": ratio(expected, expected_total),
            "baseline_slot_coverage": ratio(known.sum(axis=axis), slot_count), "paired_slot_coverage": ratio(paired.sum(axis=axis), slot_count),
            "fallback_expected_share": ratio(pool_amount, expected), "absolute_error_entries": error}


def attach_quality(frame, days):
    frame["quality_ok"] = (frame.expected_entries >= MIN_DAY_EXPECTED * days) & (frame.expected_coverage >= 0.9) & (frame.baseline_slot_coverage >= 0.8)
    return frame


def daily_table(cal, obs, base, fallback, median, calendar_base, stations, aggregate):
    axis = (1, 2) if aggregate else (1,)
    met = summarize(obs, base, fallback, axis)
    met["ri_median"] = summarize(obs, median, fallback, axis)["ri"]
    met["ri_calendar_only"] = summarize(obs, calendar_base, fallback, axis)["ri"]
    if aggregate:
        index = pd.MultiIndex.from_product([cal.date, GROUPS], names=["date", "group"])
    else:
        index = pd.MultiIndex.from_product([cal.date, stations, GROUPS], names=["date", "station_complex_id", "group"])
    frame = pd.DataFrame({key: value.reshape(-1) for key, value in met.items()}, index=index).reset_index()
    frame = frame.merge(cal, on="date", how="left", validate="many_to_one")
    return attach_quality(frame, 1)


def period_tables(cal, obs, base, fallback, median, calendar_base, roster):
    periods = {"focus_day": cal.focus_day, "shock": cal.phase.eq("shock"),
               "recovery": cal.phase.eq("post") & cal.holiday.eq(""),
               "shock_recovery": cal.primary_evaluation_day,
               "shock_recovery_all_days": cal.phase.ne("pre")}
    outputs = []
    for name, mask in periods.items():
        mask = mask.to_numpy()
        days = int(mask.sum())
        met = summarize(obs[mask], base[mask], fallback[mask], axis=(0, 1))
        met["ri_median"] = summarize(obs[mask], median[mask], fallback[mask], axis=(0, 1))["ri"]
        met["ri_calendar_only"] = summarize(obs[mask], calendar_base[mask], fallback[mask], axis=(0, 1))["ri"]
        index = pd.MultiIndex.from_product([roster.station_complex_id.astype(str), GROUPS], names=["unit_id", "group"])
        result = pd.DataFrame({key: value.reshape(-1) for key, value in met.items()}, index=index).reset_index()
        result["scope"] = "station"
        results = [result]
        subsets = [("city", "NYC", np.ones(len(roster), dtype=bool))]
        subsets += [("borough", borough, roster.borough.eq(borough).to_numpy()) for borough in sorted(roster.borough.unique())]
        for scope, label, selected in subsets:
            m = summarize(obs[mask][:, :, selected], base[mask][:, :, selected], fallback[mask][:, :, selected], axis=(0, 1, 2))
            m["ri_median"] = summarize(obs[mask][:, :, selected], median[mask][:, :, selected], fallback[mask][:, :, selected], axis=(0, 1, 2))["ri"]
            m["ri_calendar_only"] = summarize(obs[mask][:, :, selected], calendar_base[mask][:, :, selected], fallback[mask][:, :, selected], axis=(0, 1, 2))["ri"]
            results.append(pd.DataFrame({"scope": scope, "unit_id": label, "group": GROUPS, **m}))
        result = pd.concat(results, ignore_index=True)
        result["period"] = name
        result["calendar_days"] = days
        result["event_id"] = cal.event_id.iloc[0]
        outputs.append(attach_quality(result, days))
    return pd.concat(outputs, ignore_index=True)


def recovery_table(daily, scope):
    results = []
    unit_key = "station_complex_id" if scope == "station" else None
    grouping = ["event_id", "group"] + ([unit_key] if unit_key else [])
    for key, frame in daily.groupby(grouping, sort=False):
        post = frame[frame.phase == "post"].sort_values("date")
        shock_end = frame.loc[frame.phase.eq("shock"), "date"].max()
        for threshold in (0.9, 0.95):
            valid = post.quality_ok & post.holiday.eq("")
            hit = valid & post.ri.ge(threshold)
            consecutive = hit & hit.shift(-1, fill_value=False) & post.date.shift(-1).sub(post.date).dt.days.eq(1)
            first = post.loc[consecutive, "date"].min()
            results.append({"event_id": key[0], "group": key[1], "scope": scope, "unit_id": key[2] if unit_key else "NYC",
                            "threshold": threshold, "first_recovered_date": first,
                            "days_after_shock_end": (first - shock_end).days if pd.notna(first) else np.nan,
                            "confirmation_date": first + pd.Timedelta(days=1) if pd.notna(first) else pd.NaT,
                            "status": "confirmed" if pd.notna(first) else ("insufficient_data" if valid.sum() < 2 else "right_censored"),
                            "qualified_post_days": int(valid.sum()), "post_calendar_days": len(post)})
    return pd.DataFrame(results)


def quadrant(periods):
    station = periods[(periods.scope == "station") & periods.period.isin(["shock", "recovery"])]
    keys = ["event_id", "unit_id", "group"]
    a = station[station.period == "shock"].set_index(keys)[["ri", "quality_ok"]].rename(columns={"ri": "shock_ri", "quality_ok": "shock_quality"})
    b = station[station.period == "recovery"].set_index(keys)[["ri", "quality_ok"]].rename(columns={"ri": "post_ri", "quality_ok": "post_quality"})
    frame = a.join(b, validate="one_to_one").reset_index()
    frame["drawdown"] = 1 - frame.shock_ri
    frame["drawup"] = frame.post_ri - frame.shock_ri
    x, y = frame.drawdown, frame.drawup
    frame["pattern"] = np.select([~(frame.shock_quality & frame.post_quality), x.abs().le(0.05) | y.abs().le(0.05),
                                  (x > 0) & (y > 0), (x < 0) & (y < 0), (x < 0) & (y > 0), (x > 0) & (y < 0)],
                                 ["low_support", "near_flat", "bathtub", "inverted_bathtub", "continuous_increase", "continuous_decrease"], default="unclassified")
    return frame


def validate_reference(cal, city_daily, obs, models):
    out = []
    for i, name in enumerate(GROUPS):
        eligible = cal.weather_reference.to_numpy().copy()
        if name == "student":
            eligible &= cal.student_calendar_eligible.to_numpy()
        day_rows = city_daily[(city_daily.group == name) & (city_daily.date.isin(cal.loc[eligible, "date"])) & city_daily.quality_ok]
        for model, predicted in models.items():
            y = obs[eligible, :, :, i]
            b = predicted[eligible, :, :, i]
            ok = np.isfinite(y) & np.isfinite(b)
            actual = np.where(ok, y, 0)
            expected = np.where(ok, b, 0)
            day_actual, day_expected = actual.sum(axis=(1, 2)), expected.sum(axis=(1, 2))
            valid = day_expected > 0
            out.append({"event_id": cal.event_id.iloc[0], "group": name, "model": model, "validation_dates": int(eligible.sum()),
                        "paired_hours": int(ok.sum()), "wape_station_hour": float(ratio(np.abs(actual-expected).sum(), actual.sum())),
                        "wape_city_day": float(ratio(np.abs(day_actual-day_expected).sum(), day_actual.sum())),
                        "bias_fraction": float(ratio((expected-actual).sum(), actual.sum())), "city_day_support": int(valid.sum()),
                        "primary_quality_days": len(day_rows), "primary_daily_ri_p10": day_rows.ri.quantile(0.1),
                        "primary_daily_ri_p90": day_rows.ri.quantile(0.9)})
    return pd.DataFrame(out)


def hourly_outputs(event, cal, roster, obs, present, fare_present, predicted, support, fallback, median, calendar_base):
    dates = pd.DatetimeIndex(cal.date)
    timestamps = (dates.to_numpy()[:, None] + np.arange(24)[None, :].astype("timedelta64[h]")).reshape(-1)
    idx = pd.MultiIndex.from_product([timestamps, roster.station_complex_id.astype(str), GROUPS], names=["timestamp_local", "station_complex_id", "group"])
    frame = pd.DataFrame({"observed_entries": obs.reshape(-1), "baseline_entries": predicted.reshape(-1),
                          "baseline_median": median.reshape(-1), "baseline_calendar_only": calendar_base.reshape(-1),
                          "reference_days": support.reshape(-1), "daytype_fallback": fallback.reshape(-1),
                          "station_hour_present": np.broadcast_to(present[..., None], obs.shape).reshape(-1),
                          "fare_record_present": fare_present.reshape(-1)}, index=idx).reset_index()
    frame["station_complex_id"] = frame.station_complex_id.astype("category")
    frame["group"] = frame.group.astype("category")
    write_table(frame, f"hourly_panel/{event['event_id']}.parquet")
    m = summarize(obs, predicted, fallback, axis=(2,))
    hourly = pd.DataFrame({key: value.reshape(-1) for key, value in m.items()}, index=pd.MultiIndex.from_product([timestamps, GROUPS], names=["timestamp_local", "group"])).reset_index()
    hourly.insert(0, "event_id", event["event_id"])
    return hourly


def main():
    events = json.loads((OUT / "metadata" / "event_windows.json").read_text(encoding="utf-8"))
    roster_all = pd.read_parquet(OUT / "spatial" / "station_roster.parquet")
    rain, rain_stations = weather()
    all_cal, all_mapping, all_daily, all_periods, all_recovery, all_diag, all_hourly = [], [], [], [], [], [], []
    for event in events:
        eid = event["event_id"]
        dates = pd.date_range(event["window_start_local"], pd.Timestamp(event["window_end_local_exclusive"]) - pd.Timedelta(days=1))
        roster = roster_all[roster_all.event_id.eq(eid)].sort_values("station_complex_id").reset_index(drop=True)
        cal = calendar(event, dates, rain)
        obs, present, fare_present, mapping = observations(event, dates, roster)
        base, support, fallback = estimate(obs, cal)
        median, _, _ = estimate(obs, cal, statistic="median")
        calendar_base, _, _ = estimate(obs, cal, rain_filter=False)
        city_daily = daily_table(cal, obs, base, fallback, median, calendar_base, None, True)
        station_daily = daily_table(cal, obs, base, fallback, median, calendar_base, roster.station_complex_id.astype(str), False)
        periods = period_tables(cal, obs, base, fallback, median, calendar_base, roster)
        write_table(station_daily, f"station_daily/{eid}.parquet")
        all_hourly.append(hourly_outputs(event, cal, roster, obs, present, fare_present, base, support, fallback, median, calendar_base))
        all_recovery += [recovery_table(city_daily, "city"), recovery_table(station_daily, "station")]
        all_diag.append(validate_reference(cal, city_daily, obs, {"primary_mean": base, "median": median, "calendar_only_mean": calendar_base}))
        all_cal.append(cal)
        all_mapping.append(mapping)
        all_daily.append(city_daily)
        all_periods.append(periods)
        print(eid, "reference days", int(cal.weather_reference.sum()), "student", int(cal.student_reference.sum()), "observed station-hours", int(present.sum()), flush=True)
    calendar_all = pd.concat(all_cal, ignore_index=True)
    write_table(calendar_all, "reference_calendar.csv", csv=True)
    write_table(rain_stations[rain_stations.date.isin(calendar_all.date)], "asos_daily_reference.csv", csv=True)
    write_table(pd.concat(all_mapping), "fare_crosswalk_audit.csv", csv=True)
    write_table(pd.concat(all_daily), "city_daily.csv", csv=True)
    write_table(pd.concat(all_hourly), "city_hourly.parquet")
    periods = pd.concat(all_periods, ignore_index=True)
    write_table(periods, "period_metrics.parquet")
    write_table(periods[periods.scope.ne("station")], "city_borough_period_metrics.csv", csv=True)
    write_table(pd.concat(all_recovery), "recovery_metrics.parquet")
    write_table(pd.concat(all_diag), "baseline_validation.csv", csv=True)
    write_table(quadrant(periods), "station_quadrants.parquet")
    paths = [p for p in DEST.rglob("*") if p.is_file() and p.suffix in (".parquet", ".csv")]
    write_json(DEST / "run_manifest.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "groups": GROUPS,
                "calendar_holidays": HOLIDAYS, "student_reference_start": STUDENT_START, "daily_rain_threshold_mm": RADIO,
                "minimum_reference_days": MIN_REFERENCE_DAYS, "minimum_daily_expected_entries": MIN_DAY_EXPECTED,
                "source_stage1_inventory_sha256": sha256(OUT / "metadata" / "download_inventory.csv"),
                "outputs": {str(p.relative_to(ROOT)): sha256(p) for p in paths}})


if __name__ == "__main__":
    main()
