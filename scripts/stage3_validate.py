"""Independent exposure checks, dense FE verification, and count-model sensitivity."""

from datetime import datetime, timezone
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.stats import t
import statsmodels.api as sm

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import xy
from stage3_exposures import DEST, write_frame
from stage3_models import GROUPS, MAIN, Spec, fit_data, model_specs
from stage2_resilience import DEST as STAGE2


def dense_design(frame,terms):
    station=frame.event_id+"|"+frame.station_complex_id
    hour=frame.event_id+"|"+frame.timestamp_local.astype(str)
    stations=pd.get_dummies(station,dtype=float)
    hours=pd.get_dummies(hour,dtype=float)
    # Each event's first hour is the reference. The station-event dummies
    # already absorb event-specific intercepts.
    omit=frame.groupby("event_id",sort=False).timestamp_local.min()
    hours=hours.drop(columns=[eid+"|"+str(stamp) for eid,stamp in omit.items()])
    return np.column_stack([frame[list(terms)].to_numpy(float),stations.to_numpy(),hours.to_numpy()])


def audit_exposures():
    manifest=json.loads((DEST/"exposure_manifest.json").read_text(encoding="utf-8"))
    for name,digest in manifest["outputs"].items():
        assert sha256(ROOT/name)==digest,name
    pairs=pd.read_parquet(OUT/"spatial/station_sensor_pairs_1km.parquet")
    pairs=pairs[pairs.window.eq("shock_period")]
    routes=pd.read_parquet(DEST/"station_routes.parquet")
    alerts=pd.read_parquet(DEST/"alert_route_publications.parquet")
    qc_path=next((ROOT/"data/03_qc_events").rglob("events.parquet"))
    qc=pd.read_parquet(qc_path)
    raw_path=next((ROOT/"data/02_preprocessed").rglob("floodnet.parquet"))
    raw=ds.dataset(raw_path)
    asos=pd.read_parquet(DEST/"asos_hourly.parquet")
    asos_sites=pd.read_csv(next((ROOT/"data/05_metadata").rglob("asos_stations.csv"))).rename(columns={"lat":"latitude","lon":"longitude"})
    roster=pd.read_parquet(OUT/"spatial/station_roster.parquet")
    checks=[]
    for file in sorted((DEST/"station_hourly").glob("*.parquet")):
        eid=file.stem
        f=pd.read_parquet(file); sensor=pd.read_parquet(DEST/"sensor_hourly"/file.name)
        model=pd.read_parquet(DEST/"model_panel"/file.name)
        keys=["event_id","station_complex_id","timestamp_local"]
        assert not f.duplicated(keys).any() and not sensor.duplicated(["event_id","sensor_id","timestamp_local"]).any()
        assert len(model)==len(f)*6 and not model.duplicated(keys+["group"]).any()
        prior=pd.read_parquet(STAGE2/"hourly_panel"/file.name,columns=["timestamp_local","station_complex_id","group","observed_entries","baseline_entries"],
                              filters=[("timestamp_local",">=",f.timestamp_local.min()),("timestamp_local","<=",f.timestamp_local.max())])
        compare_keys=["timestamp_local","station_complex_id","group"]
        previous=model[compare_keys+["observed_entries","baseline_entries"]].copy()
        prior.station_complex_id=prior.station_complex_id.astype(str); prior.group=prior.group.astype(str)
        previous.station_complex_id=previous.station_complex_id.astype(str); previous.group=previous.group.astype(str)
        prior=prior.sort_values(compare_keys).reset_index(drop=True); previous=previous.sort_values(compare_keys).reset_index(drop=True)
        assert prior[compare_keys].equals(previous[compare_keys])
        assert np.allclose(prior[["observed_entries","baseline_entries"]],previous[["observed_entries","baseline_entries"]],equal_nan=True)
        assert sensor.valid_minutes.between(0,60).all() and sensor.qc_wet_minutes.between(0,60).all()
        assert sensor.loc[~sensor.qualified30,"analysis_qc_depth_mm"].isna().all()
        candidate=pairs[pairs.event_id.eq(eid)][["event_id","station_complex_id","sensor_id","distance_m"]].merge(sensor,on=["event_id","sensor_id"])
        candidate=candidate[candidate.qualified30]
        for radius in [500,800,1000]:
            expected=candidate[candidate.distance_m.le(radius)].groupby(keys).analysis_qc_depth_mm.max().rename("independent").reset_index()
            comparison=f[keys+[f"qc{radius}_depth_mm"]].merge(expected,on=keys,how="left",validate="one_to_one")
            assert np.allclose(comparison[f"qc{radius}_depth_mm"],comparison.independent,equal_nan=True)
        assert f.qc1000_valid_minutes.dropna().ge(30).all()
        assert f.qc1000_wet_minutes.dropna().between(0,60).all()
        assert f.qc1000_trailing3h_wet_minutes.dropna().between(0,180).all()
        assert f.rain_mm_h.dropna().ge(0).all()
        assert f.loc[f.asos_valid_stations.eq(0),"rain_mm_h"].isna().all()
        assert f.interrupt_share_twohour.between(0,1).all() and f.weather_interrupt_share_twohour.le(f.interrupt_share_twohour).all()
        assert f.interrupt_share.le(f.interrupt_share_twohour).all() and f.interrupt_share_lag.le(f.interrupt_share_twohour).all()
        # Independently rebuild 40 route-hour shares per event from publication rows.
        m=routes[routes.event_id.eq(eid)].groupby("station_complex_id").route.agg(set).to_dict()
        a=alerts[alerts.case_id.eq(eid)&alerts.interrupt_flag]
        candidates=f.sample(min(40,len(f)),random_state=41)
        for row in candidates.itertuples(index=False):
            recent=a[a.timestamp_local.between(row.timestamp_local-pd.Timedelta(hours=1),row.timestamp_local)]
            lines=m[row.station_complex_id]
            assert np.isclose(row.interrupt_share_twohour,len(lines&set(recent.route))/len(lines))
        valid_rain_sample=f[f.rain_mm_h.notna()].sample(min(6,int(f.rain_mm_h.notna().sum())),random_state=123)
        for row in valid_rain_sample.itertuples(index=False):
            active=asos[asos.event_id.eq(eid)&asos.timestamp_local.eq(row.timestamp_local)&asos.rain_mm.notna()].merge(asos_sites,on="station_id",validate="one_to_one")
            site=roster[roster.event_id.eq(eid)&roster.station_complex_id.eq(row.station_complex_id)]
            distance=np.linalg.norm(xy(active)-xy(site)[0],axis=1)
            weights=1/np.maximum(distance,1)**2
            assert np.isclose(row.rain_mm_h,np.average(active.rain_mm,weights=weights))
        # Verify source-minute peak/count for two selected flooded sensor-hours.
        if eid in MAIN:
            samples=sensor[sensor.qualified30&sensor.qc_present].sort_values("qc_peak_mm",ascending=False).head(2)
            for row in samples.itertuples(index=False):
                t0=row.timestamp_local.tz_localize("America/New_York").tz_convert("UTC")
                t1=t0+pd.Timedelta(hours=1)
                values=raw.to_table(columns=["depth_proc_mm"],filter=(ds.field("slug")==row.sensor_id)&(ds.field("time")>=t0.to_pydatetime())&(ds.field("time")<t1.to_pydatetime())).to_pandas().depth_proc_mm
                assert values.ge(0).sum()==row.valid_minutes
                assert np.isclose(values[values.ge(0)].max(),row.raw_peak_mm)
                q=qc[qc.sensor_id.eq(row.sensor_id)&qc.timestamp.ge(t0)&qc.timestamp.lt(t1)].groupby("timestamp").water_depth_mm.max()
                assert np.isclose(q.max(),row.qc_peak_mm) and q.gt(0).sum()==row.qc_wet_minutes
        checks.append({"event_id":eid,"station_hours":len(f),"group_rows":len(model),"independent_radius_max_checks":len(f)*3,"alert_share_checks":len(candidates),"rainfall_checks":len(valid_rain_sample),"raw_minute_sample_checks":2 if eid in MAIN else 0})
        print("Validated exposures",eid,flush=True)
    return checks


def audit_wls(raw):
    coefficients=pd.read_csv(DEST/"model_coefficients.csv")
    tests=[("local_2023","regular"),("local_2023","senior_disability"),("paired_2023","student")]
    checks=[]
    for name,group in tests:
        spec=next(s for s in model_specs() if s.name==name)
        frame=fit_data(raw,spec,group)
        X=dense_design(frame,spec.terms)
        result=sm.WLS(frame.outcome.to_numpy(),X,weights=frame.weight.to_numpy(),hasconst=True).fit()
        reference=coefficients[(coefficients.model==name)&(coefficients.group==group)].set_index("term").loc[list(spec.terms)].coefficient_ri.to_numpy()
        error=float(np.max(np.abs(result.params[:len(spec.terms)]-reference)))
        if error>1e-6:raise ValueError(f"Independent fixed effect coefficient mismatch {name} {group}: {error}")
        checks.append({"model":name,"group":group,"n":len(frame),"max_abs_coefficient_difference":error})
        print("Validated dense WLS",name,group,error,flush=True)
    return checks


def ppml_sensitivity(raw):
    spec=Spec("local_joint")
    allcoefs=[]; diagnostics=[]
    for group in GROUPS:
        frame=fit_data(raw,spec,group)
        initial=len(frame)
        # Groups with exclusively zero entries can have diverging Poisson FE.
        # Drop these explicitly, rather than allowing nonfinite nuisance estimates.
        while True:
            station_total=frame.groupby(["event_id","station_complex_id"]).actual.transform("sum")
            hour_total=frame.groupby(["event_id","timestamp_local"]).actual.transform("sum")
            keep=station_total.gt(0)&hour_total.gt(0)
            if keep.all():break
            frame=frame[keep].reset_index(drop=True)
        X=dense_design(frame,spec.terms); y=frame.actual.to_numpy(float); base=frame.baseline.to_numpy(float)
        cluster=pd.factorize(frame.station_complex_id)[0]
        with warnings.catch_warnings(record=True) as noted:
            warnings.simplefilter("always")
            model=sm.GLM(y,X,family=sm.families.Poisson(),offset=np.log(base),missing="raise")
            result=model.fit(maxiter=60,tol=1e-8,wls_method="lstsq",cov_type="cluster",cov_kwds={"groups":cluster,"use_correction":True})
        ok=bool(result.converged) and bool(np.isfinite(result.params[:len(spec.terms)]).all())
        df=frame.station_complex_id.nunique()-1
        critical=t.ppf(.975,df)
        for j,term in enumerate(spec.terms):
            beta=float(result.params[j]); se=float(result.bse[j])
            allcoefs.append({"group":group,"term":term,"log_rate_coef":beta,"relative_change_pct":100*np.expm1(beta),
                             "station_ci_lower_pct":100*np.expm1(beta-critical*se),"station_ci_upper_pct":100*np.expm1(beta+critical*se),"converged":ok})
        diagnostics.append({"group":group,"initial_n":initial,"n":len(frame),"dropped_allzero_fe_rows":initial-len(frame),
                            "converged":ok,"iterations":int(result.fit_history.get("iteration")),"warnings":len(noted),
                            "pearson_dispersion":float(result.pearson_chi2/result.df_resid)})
        print("Poisson sensitivity",group,diagnostics[-1],flush=True)
    write_frame(pd.DataFrame(allcoefs),"poisson_sensitivity.csv",csv=True)
    write_frame(pd.DataFrame(diagnostics),"poisson_diagnostics.csv",csv=True)
    return diagnostics


def descriptive(raw):
    # The same inclusion criteria as the primary local joint model, without FE adjustment.
    out=[]
    for group in GROUPS:
        x=fit_data(raw,Spec("local_joint"),group)
        x["depth_category"]=np.select([x.qc1000_depth_mm.eq(0),x.qc1000_depth_mm.lt(101.6)], ["QC zero","positive <101.6 mm"],default=">=101.6 mm")
        x["route_alert"]=x.interrupt_share_twohour.gt(0)
        for grouping in [ ["event_id","depth_category"], ["event_id","depth_category","route_alert"] ]:
            f=x.groupby(grouping,dropna=False).agg(station_hours=("actual","size"), stations=("station_complex_id","nunique"),
                          actual=("actual","sum"),expected=("baseline","sum"),mean_depth_mm=("qc1000_depth_mm","mean"),mean_wet_minutes=("qc1000_wet_minutes","mean")).reset_index()
            f["ri"]=f.actual/f.expected; f["group"]=group; f["stratification"]="depth_and_alert" if "route_alert" in grouping else "depth"
            out.append(f)
    write_frame(pd.concat(out,ignore_index=True),"descriptive_depth_strata.csv",csv=True)


def main():
    manifest=json.loads((DEST/"model_manifest.json").read_text(encoding="utf-8"))
    for name,digest in manifest["outputs"].items():assert sha256(DEST/name)==digest,name
    checks=audit_exposures()
    raw=pd.concat([pd.read_parquet(p) for p in sorted((DEST/"model_panel").glob("*.parquet"))],ignore_index=True)
    raw=raw[raw.group.isin(GROUPS)].copy(); raw.station_complex_id=raw.station_complex_id.astype(str)
    wls=audit_wls(raw)
    descriptive(raw)
    poisson=ppml_sensitivity(raw)
    write_json(ROOT/"logs/stage3_validation.json",{"validated_utc":datetime.now(timezone.utc).isoformat(),"status":"pass",
                "exposures":checks,"dense_wls":wls,"poisson_diagnostics":poisson,
                "supplemental_outputs":{name:sha256(DEST/name) for name in ["descriptive_depth_strata.csv","poisson_sensitivity.csv","poisson_diagnostics.csv"]}})


if __name__=="__main__":
    main()
