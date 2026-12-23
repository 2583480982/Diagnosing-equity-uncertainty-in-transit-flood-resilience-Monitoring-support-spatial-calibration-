"""Independent contract checks and recovery-context tables for stage 2."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from stage1_download import ROOT, OUT, sha256, write_json
from stage2_resilience import DEST, GROUPS, MIN_REFERENCE_DAYS


def check_reference(panel, cal, station_id, group):
    sample = panel[(panel.station_complex_id.astype(str) == station_id) & (panel.group == group)].copy()
    sample["date"] = sample.timestamp_local.dt.normalize()
    sample["hour"] = sample.timestamp_local.dt.hour
    sample = sample.merge(cal, on="date", validate="many_to_one")
    eligible = sample.weather_reference.copy()
    if group == "student":
        eligible &= sample.student_calendar_eligible
    for target in sample.itertuples(index=False):
        candidates = sample[eligible & sample.date.ne(target.date) & sample.hour.eq(target.hour) & sample.observed_entries.notna()]
        exact = candidates[candidates.weekday.eq(target.weekday)]
        pool = candidates[candidates.daytype.eq(target.daytype)]
        ref = exact if len(exact) >= MIN_REFERENCE_DAYS else pool
        if len(ref) < MIN_REFERENCE_DAYS:
            assert pd.isna(target.baseline_entries) and target.reference_days == 0
        else:
            assert target.reference_days == len(ref)
            assert np.isclose(target.baseline_entries, ref.observed_entries.mean())
            assert np.isclose(target.baseline_median, ref.observed_entries.median())
            assert target.daytype_fallback == (len(exact) < MIN_REFERENCE_DAYS)
    return len(sample)


def main():
    manifest = json.loads((DEST / "run_manifest.json").read_text(encoding="utf-8"))
    for filename, checksum in manifest["outputs"].items():
        assert sha256(ROOT / filename) == checksum, filename
    events = json.loads((OUT / "metadata/event_windows.json").read_text(encoding="utf-8"))
    calendar = pd.read_csv(DEST / "reference_calendar.csv", parse_dates=["date"])
    mapping = pd.read_csv(DEST / "fare_crosswalk_audit.csv")
    periods = pd.read_parquet(DEST / "period_metrics.parquet")
    checks = []
    for event in events:
        eid = event["event_id"]
        p = pd.read_parquet(DEST / "hourly_panel" / f"{eid}.parquet")
        c = calendar[calendar.event_id.eq(eid)].copy()
        assert len(p) == len(c)*24*424*len(GROUPS)
        assert not p.duplicated(["timestamp_local", "station_complex_id", "group"]).any()
        assert p.loc[~p.station_hour_present, "observed_entries"].isna().all()
        assert p.loc[p.station_hour_present & ~p.fare_record_present, "observed_entries"].eq(0).all()
        assert p.baseline_entries.dropna().ge(0).all()
        assert p.observed_entries.dropna().ge(0).all()
        assert p.loc[p.baseline_entries.notna(), "reference_days"].ge(MIN_REFERENCE_DAYS).all()
        raw_sum = mapping.loc[mapping.event_id.eq(eid), "entries"].sum()
        actual = p.loc[p.group.eq("all_fares"), "observed_entries"].sum()
        assert np.isclose(raw_sum, actual)
        assert np.isclose(p.loc[p.group.ne("all_fares"), "observed_entries"].sum(), actual)
        assert not c.loc[c.weather_reference, "phase"].ne("pre").any()
        assert not c.loc[c.weather_reference, "heavy_rain"].any()
        sample_stations = sorted(p.station_complex_id.unique().astype(str))
        # Verify two geographically distinct identifiers, all dates and hours,
        # and all fare groups against a separate reference implementation.
        checked = sum(check_reference(p, c, station, group) for station in [sample_stations[0], sample_stations[-1]] for group in GROUPS)
        p["date"] = p.timestamp_local.dt.normalize()
        p = p.merge(c[["date", "focus_day", "phase", "holiday", "primary_evaluation_day"]], on="date", validate="many_to_one")
        period_masks = {"focus_day": p.focus_day, "shock": p.phase.eq("shock"), "recovery": p.phase.eq("post") & p.holiday.isna(),
                        "shock_recovery": p.primary_evaluation_day, "shock_recovery_all_days": p.phase.ne("pre")}
        for period, mask in period_masks.items():
            city = p[mask]
            for group in GROUPS:
                q = city[city.group.eq(group)]
                paired = q.observed_entries.notna() & q.baseline_entries.notna()
                expected, observed = q.loc[paired, "baseline_entries"].sum(), q.loc[paired, "observed_entries"].sum()
                row = periods[(periods.event_id == eid) & (periods.scope == "city") & (periods.period == period) & (periods.group == group)].iloc[0]
                assert np.isclose(row.expected_entries, expected) and np.isclose(row.actual_entries, observed), (eid, period, group)
                assert np.isclose(row.ri, observed/expected) if expected > 0 else pd.isna(row.ri)
        checks.append({"event_id": eid, "panel_rows": len(p), "observed_entries": float(actual),
                       "station_hours_absent": int((~p.loc[p.group.eq("all_fares"), "station_hour_present"]).sum()),
                       "independently_recomputed_baseline_cells": checked})
        print(eid, checks[-1], flush=True)
    recovery = pd.read_parquet(DEST / "recovery_metrics.parquet")
    shock = periods[periods.period.eq("shock")][["event_id", "scope", "unit_id", "group", "ri", "quality_ok"]].rename(columns={"ri": "shock_ri", "quality_ok": "shock_quality_ok"})
    recovery = recovery.merge(shock, on=["event_id", "scope", "unit_id", "group"], validate="many_to_one", how="left")
    recovery["shock_at_or_above_threshold"] = recovery.shock_quality_ok & recovery.shock_ri.ge(recovery.threshold)
    recovery["interpretation"] = np.where(~recovery.shock_quality_ok, "shock_low_support", np.where(recovery.shock_at_or_above_threshold, "no_initial_drop_below_threshold", recovery.status))
    recovery.to_parquet(DEST / "recovery_with_shock_context.parquet", index=False, compression="zstd")
    recovery[recovery.scope.eq("city")].to_csv(DEST / "city_recovery_summary.csv", index=False, encoding="utf-8-sig")
    write_json(ROOT / "logs" / "stage2_validation.json", {"validated_utc": datetime.now(timezone.utc).isoformat(),
               "status": "pass", "checks": checks, "output_manifest_verified": True,
               "supplemental_outputs": {name: sha256(DEST/name) for name in ["recovery_with_shock_context.parquet", "city_recovery_summary.csv"]}})


if __name__ == "__main__":
    main()
