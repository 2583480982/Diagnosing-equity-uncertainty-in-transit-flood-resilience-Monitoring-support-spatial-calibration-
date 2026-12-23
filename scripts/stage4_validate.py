"""Independently audit calibration, produce station contributions and normal holdouts."""
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from stage1_download import ROOT, OUT, sha256, write_json
from stage4_population import DEST, EVENTS, GROUPS, DRAWS, write
from stage4_calibration import target_mass, weights, normal_data, DAYTYPES, PERIODS


def check_manifests():
    total=0
    for name in ["population","cms","calibration","reporting"]:
        manifest=json.loads((DEST/f"{name}_manifest.json").read_text(encoding="utf-8"))
        for file,digest in manifest["outputs"].items():
            assert sha256(DEST/file)==digest, file
            total+=1
    return total


def check_population():
    source=pd.read_parquet(DEST/"acs_source_allocation.parquet")
    serial=source.groupby(["event_id","radius_m","geography","source_geoid"]).agg(sum_fraction=("allocation_fraction","sum"),union=("union_fraction","first"))
    np.testing.assert_allclose(serial.sum_fraction,serial.union,atol=1e-11,rtol=1e-10)
    assert (serial.sum_fraction.between(0,1+1e-10)).all()
    p=pd.read_parquet(DEST/"acs_station_priors.parquet")
    cover=pd.read_csv(DEST/"acs_population_coverage.csv")
    for row in cover.itertuples(index=False):
        f=p[p.event_id.eq(row.event_id)&p.radius_m.eq(row.radius_m)]
        np.testing.assert_allclose(f[f"{row.feature}_mass"].sum(),row.covered_target,rtol=1e-10)
        assert -1e-10<=row.target_coverage<=1+1e-10
        assert -1e-10<=row.universe_coverage<=1+1e-10
    boot=np.load(DEST/"acs_share_draws.npz")
    assert all(a.shape==(424,DRAWS) and np.isfinite(a).all() and ((a>=0)&(a<=1)).all() for a in boot.values())
    cms=pd.read_csv(DEST/"cms_subway_priors.csv")
    assert cms.smoothed_share.between(0,1).all() and cms.profile_id.is_unique
    survey_boot=np.load(DEST/"cms_share_draws.npz")
    assert all(a.shape==(DRAWS,) and np.isfinite(a).all() and ((a>=0)&(a<=1)).all() for a in survey_boot.values())
    return len(serial),len(cover),len(cms)


def calculate():
    stage2=ROOT/"data/stage2"
    saved=pd.read_csv(DEST/"calibrated_resilience.csv")
    saved=saved[saved.specification.eq("primary")].set_index(["event_id","group","period"])
    source_ri=pd.read_parquet(stage2/"period_metrics.parquet")
    source_ri=source_ri[source_ri.scope.eq("city")].set_index(["event_id","group","period"])
    w=pd.read_parquet(DEST/"station_calibration_weights.parquet")
    w.station_complex_id=w.station_complex_id.astype(str)
    contributions=[]; holdouts=[]; checks=0
    for event in EVENTS:
        d=pd.read_parquet(stage2/"station_daily"/f"{event}.parquet")
        d.station_complex_id=d.station_complex_id.astype(str)
        for group in GROUPS:
            x=d[d.group.eq(group)].merge(w[w.event_id.eq(event)&w.group.eq(group)][["station_complex_id","daytype","support","weight"]],on=["station_complex_id","daytype"],validate="many_to_one")
            masks={"focus_day":x.focus_day,"shock":x.phase.eq("shock"),"recovery":x.phase.eq("post")&x.primary_evaluation_day,"shock_recovery":x.primary_evaluation_day}
            for period in PERIODS:
                f=x[masks[period]].copy()
                row=saved.loc[(event,group,period)]
                b=f.expected_entries.sum(); y=f.actual_entries.sum()
                assert np.isclose(y/b if b else np.nan,row.raw_ri_all,equal_nan=True)
                if (event,group,period) in source_ri.index:
                    assert np.isclose(row.raw_ri_all,source_ri.loc[(event,group,period),"ri"],equal_nan=True)
                f["raw_y"]=f.actual_entries.where(f.support,0).fillna(0)
                f["raw_b"]=f.expected_entries.where(f.support,0).fillna(0)
                f["weighted_y"]=f.actual_entries.fillna(0)*f.weight
                f["weighted_b"]=f.expected_entries.fillna(0)*f.weight
                total=f[["raw_y","raw_b","weighted_y","weighted_b"]].sum()
                if total.raw_b>0 and total.weighted_b>0:
                    raw=total.raw_y/total.raw_b; calibrated=total.weighted_y/total.weighted_b
                    assert np.isclose(raw,row.raw_ri_supported)
                    assert np.isclose(calibrated,row.calibrated_ri)
                    out=f.groupby("station_complex_id",as_index=False)[["raw_y","raw_b","weighted_y","weighted_b"]].sum()
                    out["raw_contribution_pp"]=100*out.raw_y/total.raw_b
                    out["calibrated_contribution_pp"]=100*out.weighted_y/total.weighted_b
                    out["delta_contribution_pp"]=out.calibrated_contribution_pp-out.raw_contribution_pp
                    out["event_id"]=event; out["group"]=group; out["period"]=period
                    assert abs(out.delta_contribution_pp.sum()-row.delta_ri_pp)<1e-8
                    contributions.append(out)
                    checks+=1
                else:
                    assert np.isnan(row.calibrated_ri) and row.status=="low_support"
            # Leave one normal reference date out of calibration; phase 2 already held it out of Y/B baseline.
            for dt in DAYTYPES:
                profile=w[w.event_id.eq(event)&w.group.eq(group)&w.daytype.eq(dt)].sort_values("station_complex_id")
                ids=profile.station_complex_id.to_numpy()
                eligible=(d.student_reference if group=="student" else d.weather_reference)&d.daytype.eq(dt)
                dates=sorted(d.loc[eligible,"date"].unique())
                for date in dates:
                    if len(dates)<3: continue
                    training=d[d.date.ne(date)]
                    base,comp,_,_,_,_,n=normal_data(training,ids,group,dt,100)
                    p=profile.acs_share.to_numpy(); q=profile.cms_prior.fillna(1).to_numpy(); zones=profile.cms_zone.to_numpy(str)
                    target=target_mass(comp,p,q,zones,"acs" if group=="student" else "hybrid")
                    supp=(base>=5)&(comp>0)&(target>0)
                    wgt,_=weights(target,base,supp,True)
                    held=d[d.group.eq(group)&d.date.eq(date)].set_index("station_complex_id").reindex(ids)
                    y=held.actual_entries.fillna(0).to_numpy(); b=held.expected_entries.fillna(0).to_numpy()
                    rb=b[supp].sum(); wb=wgt@b
                    if rb<100 or wb<=0: continue
                    raw=y[supp].sum()/rb; cal=wgt@y/wb
                    holdouts.append({"event_id":event,"group":group,"date":date,"daytype":dt,"training_days":n,"raw_ri":raw,"calibrated_ri":cal,
                                     "raw_abs_error":abs(raw-1),"calibrated_abs_error":abs(cal-1),"normal_expected_support":rb/b.sum()})
        print(event,"independent period validation and holdouts",flush=True)
    write(pd.concat(contributions,ignore_index=True),"station_period_contributions.parquet")
    held=pd.DataFrame(holdouts)
    write(held,"normal_day_holdouts.csv")
    summary=held.groupby(["event_id","group"],as_index=False).agg(days=("date","size"),raw_mean_abs_ri_error=("raw_abs_error","mean"),calibrated_mean_abs_ri_error=("calibrated_abs_error","mean"),min_support=("normal_expected_support","min"))
    write(summary,"normal_day_holdout_summary.csv")
    return checks,len(held)


def main():
    hashes=check_manifests(); allocation,coverage,cms=check_population(); period_checks,holdouts=calculate()
    scenario=pd.read_csv(DEST/"capture_scenarios.csv")
    primary=pd.read_csv(DEST/"calibrated_resilience.csv").query('specification=="primary"')
    check=scenario.merge(primary,on=["event_id","group","period"],validate="many_to_one")
    np.testing.assert_allclose(check.scenario_ri*check.relative_capture,check.calibrated_ri,equal_nan=True)
    counts=pd.read_csv(DEST/"reporting_summary.csv")
    hourly=pd.read_parquet(DEST/"station_hour_311.parquet")
    for row in counts.itertuples(index=False):
        sub=hourly[hourly.event_id.eq(row.event_id)]
        assert sub.strict_311.sum()==row.strict_800m
        assert sub.broad_311.sum()==row.broad_800m
        assert sub.loc[sub.qc_wet,"strict_311"].sum()==row.strict_qc_positive
    names=["station_period_contributions.parquet","normal_day_holdouts.csv","normal_day_holdout_summary.csv"]
    write_json(ROOT/"logs/stage4_validation.json",{"status":"pass","utc":datetime.now(timezone.utc).isoformat(),"verified_input_hashes":hashes,
               "allocated_source_group_checks":allocation,"coverage_checks":coverage,"cms_profile_checks":cms,"independent_period_estimates":period_checks,
               "normal_date_holdouts":holdouts,"supplemental_outputs":{n:sha256(DEST/n) for n in names}})


if __name__=="__main__":
    main()
