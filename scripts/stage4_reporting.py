"""311 reporting and OTTER measurement coverage diagnostics."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels.api as sm

from stage1_download import ROOT, OUT, sha256, write_json
from stage4_population import DEST, EVENTS, FEATURES, write


def classify(x):
    desc=x.descriptor.fillna("").str.lower()
    dep=x.agency.eq("DEP")
    strict=dep&desc.str.contains(r"street flooding|flooding on street",regex=True)
    broad=dep&(strict|desc.str.contains(r"catch basin clogged|sewer backup|^backup$|water in basement|manhole overflow",regex=True))
    return strict,broad


def main():
    population=pd.read_parquet(DEST/"acs_station_priors.parquet")
    calendar=pd.read_csv(ROOT/"data/stage2/reference_calendar.csv",parse_dates=["date"])
    all_station=[]; all_hours=[]; report_summary=[]; monitor_summary=[]; strata=[]
    for event in EVENTS:
        x=pd.concat([pd.read_parquet(p,columns=["unique_key","created_date","agency","complaint_type","descriptor"]) for p in sorted((OUT/"nyc311"/event).glob("*.parquet"))],ignore_index=True)
        x.unique_key=x.unique_key.astype(str)
        m=pd.read_parquet(OUT/"spatial/311_nearest_station"/f"{event}.parquet")
        m.unique_key=m.unique_key.astype(str)
        x=x.merge(m[["unique_key","nearest_station_complex_id","distance_m","has_valid_location"]],on="unique_key",validate="one_to_one")
        x["time"]=pd.to_datetime(x.created_date,errors="coerce").dt.floor("h")
        x["date"]=x.time.dt.normalize()
        x["strict"],x["broad"]=classify(x)
        x["nonflood"]=~x.broad
        cal=calendar[calendar.event_id.eq(event)]
        shock_dates=cal.loc[cal.phase.eq("shock"),"date"]
        pre_dates=cal.loc[cal.weather_reference,"date"]
        near=x[x.distance_m.le(800)&x.has_valid_location].copy()
        near["station_complex_id"]=near.nearest_station_complex_id.astype(str)
        shock=x[x.date.isin(shock_dates)]
        shock_near=near[near.date.isin(shock_dates)]
        background=near[near.date.isin(pre_dates)].groupby("station_complex_id").nonflood.sum()/len(pre_dates)
        count=shock_near.groupby(["station_complex_id","time"])[["strict","broad"]].sum().reset_index().rename(columns={"time":"timestamp_local","strict":"strict_311","broad":"broad_311"})
        hours=pd.read_parquet(ROOT/"data/stage3/station_hourly"/f"{event}.parquet")
        hours=hours[hours.phase.eq("shock")].copy(); hours.station_complex_id=hours.station_complex_id.astype(str)
        hours=hours.merge(count,on=["station_complex_id","timestamp_local"],how="left",validate="one_to_one")
        hours[["strict_311","broad_311"]]=hours[["strict_311","broad_311"]].fillna(0).astype(int)
        hours["qc_covered"]=hours.qc1000_depth_mm.notna()
        hours["qc_wet"]=hours.qc1000_depth_mm.gt(0)
        hours["qc_stratum"]=np.select([~hours.qc_covered,hours.qc_wet],["unmonitored","QC positive"],default="QC zero")
        stats=hours.groupby("station_complex_id").agg(shock_hours=("timestamp_local","size"),qc_covered_hours=("qc_covered","sum"),
              qc_wet_hours=("qc_wet","sum"),strict_311_shock=("strict_311","sum"),broad_311_shock=("broad_311","sum")).reset_index()
        eligible=hours[hours.qc_covered].groupby("station_complex_id").agg(strict_311_covered=("strict_311","sum"),
              broad_311_covered=("broad_311","sum"),mean_rain_covered=("rain_mm_h","mean")).reset_index()
        stats=stats.merge(eligible,on="station_complex_id",how="left",validate="one_to_one")
        pop=population[population.event_id.eq(event)&population.radius_m.eq(800)].copy()
        pop.station_complex_id=pop.station_complex_id.astype(str)
        stats=stats.merge(pop,on="station_complex_id",validate="one_to_one")
        stats["pre_nonflood_requests_per_day"]=stats.station_complex_id.map(background).fillna(0)
        stats["qc_covered"]=stats.qc_covered_hours.gt(0)
        stats["qc_wet_fraction"]=stats.qc_wet_hours/stats.qc_covered_hours.replace(0,np.nan)
        assert int(hours.strict_311.sum())==int(shock_near.strict.sum())
        assert int(hours.broad_311.sum())==int(shock_near.broad.sum())
        all_station.append(stats)
        all_hours.append(hours[["event_id","station_complex_id","timestamp_local","qc1000_depth_mm","qc_covered","qc_wet","strict_311","broad_311"]])
        for feature in FEATURES:
            mass=stats[f"{feature}_mass"]
            universe=stats[f"{feature}_universe"]
            covered=stats.qc_covered
            monitor_summary.append({"event_id":event,"feature":feature,"stations":len(stats),"monitored_stations":int(covered.sum()),
               "monitored_allocated_target_share":mass[covered].sum()/mass.sum(),"monitored_allocated_universe_share":universe[covered].sum()/universe.sum(),
               "target_in_monitored_stations":mass[covered].sum(),"target_in_all_station_areas":mass.sum()})
        report_summary.append({"event_id":event,"shock_requests":len(shock),"strict_all":int(shock.strict.sum()),"broad_all":int(shock.broad.sum()),
            "strict_800m":int(shock_near.strict.sum()),"broad_800m":int(shock_near.broad.sum()),
            "strict_qc_covered":int(hours.loc[hours.qc_covered,"strict_311"].sum()),"strict_qc_positive":int(hours.loc[hours.qc_wet,"strict_311"].sum()),
            "strict_missing_location":int((shock.strict&~shock.has_valid_location).sum()),"normal_days":len(pre_dates)})
        for qc,sub in hours.groupby("qc_stratum"):
            strata.append({"event_id":event,"qc_stratum":qc,"station_hours":len(sub),"strict_311":sub.strict_311.sum(),"broad_311":sub.broad_311.sum(),
               "strict_per_100h":100*sub.strict_311.mean(),"broad_per_100h":100*sub.broad_311.mean()})
        print(event,"311 matched",len(shock_near),flush=True)
    station=pd.concat(all_station,ignore_index=True)
    write(station,"station_reporting_coverage.parquet")
    write(pd.concat(all_hours,ignore_index=True),"station_hour_311.parquet")
    write(pd.DataFrame(report_summary),"reporting_summary.csv")
    write(pd.DataFrame(monitor_summary),"monitor_population_coverage.csv")
    write(pd.DataFrame(strata),"reporting_qc_strata.csv")
    # Exploratory reporting association within monitored station-event samples.
    rows=[]; diagnostics=[]
    for outcome in ["strict_311_covered","broad_311_covered"]:
        a=station[station.qc_covered&station.event_id.isin(["2023-09-29_ophelia","2025-07-14_storm"])].copy()
        a["wet_fraction_10pp"]=a.qc_wet_fraction*10
        a["poverty_10pp"]=a.poverty150_share.fillna(a.poverty150_share.median())*10
        a["rain_per_10mm"]=a.mean_rain_covered/10
        a["log_allocated_population"]=np.log1p(a.under5_universe)
        a["log_background_reports"]=np.log1p(a.pre_nonflood_requests_per_day)
        a["event_2025"]=a.event_id.str.startswith("2025").astype(float)
        cols=["wet_fraction_10pp","poverty_10pp","rain_per_10mm","log_allocated_population","log_background_reports","event_2025"]
        X=sm.add_constant(a[cols]).astype(float)
        model=sm.GLM(a[outcome].astype(float),X,family=sm.families.Poisson(),offset=np.log(a.qc_covered_hours)).fit(cov_type="cluster",cov_kwds={"groups":a.station_complex_id})
        ci=model.conf_int()
        for name in cols:
            rows.append({"outcome":outcome,"term":name,"irr":np.exp(model.params[name]),"ci_lower":np.exp(ci.loc[name,0]),"ci_upper":np.exp(ci.loc[name,1])})
        diagnostics.append({"outcome":outcome,"station_events":len(a),"stations":a.station_complex_id.nunique(),"reports":a[outcome].sum(),"converged":bool(model.converged),"pearson_dispersion":model.pearson_chi2/model.df_resid})
    write(pd.DataFrame(rows),"reporting_associations.csv")
    write(pd.DataFrame(diagnostics),"reporting_model_diagnostics.csv")
    names=["station_reporting_coverage.parquet","station_hour_311.parquet","reporting_summary.csv","monitor_population_coverage.csv","reporting_qc_strata.csv","reporting_associations.csv","reporting_model_diagnostics.csv"]
    write_json(DEST/"reporting_manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"radius":800,"outputs":{n:sha256(DEST/n) for n in names}})


if __name__=="__main__":
    main()
