"""Normal-day spatial calibration and partial-identification sensitivity."""
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from stage1_download import ROOT, sha256, write_json
from stage4_population import EVENTS, GROUPS, DEST, DRAWS, SEED, write

STAGE2=ROOT/"data/stage2"
DAYTYPES=("weekday","weekend")
PERIODS=("focus_day","shock","recovery","shock_recovery")


@dataclass(frozen=True)
class Spec:
    name:str
    radius:int=800
    method:str="hybrid"
    cap:bool=True
    alternate:bool=False
    mode:str="linked"
    median:bool=False
    min_normal:float=5


SPECS=(Spec("primary"),Spec("untrimmed",cap=False),Spec("acs_only",method="acs"),
       Spec("cms_only",method="cms"),Spec("radius500",radius=500),Spec("radius1000",radius=1000),
       Spec("alternate_cms",alternate=True),Spec("survey_segments",mode="segments"),
       Spec("median_reference",median=True),Spec("min20",min_normal=20))


def normal_data(daily, ids, group, daytype, seed):
    eligible=daily.student_reference if group=="student" else daily.weather_reference
    x=daily[eligible&daily.daytype.eq(daytype)]
    dates=sorted(x.date.unique())
    pv=x.pivot(index="station_complex_id",columns=["group","date"],values="all_observed_entries").reindex(ids)
    if not dates:
        z=np.zeros(len(ids)); zz=np.zeros((len(ids),DRAWS)); return z,z,z,z,zz,zz,0
    y=pv[group].reindex(columns=dates).to_numpy(float)
    a=pv["all_fares"].reindex(columns=dates).to_numpy(float)
    if group!="student":
        a=np.maximum(0,a-pv["student"].reindex(columns=dates).to_numpy(float))
    y=np.nan_to_num(y,nan=0); a=np.nan_to_num(a,nan=0)
    rng=np.random.default_rng(seed)
    index=rng.integers(0,len(dates),size=(DRAWS,len(dates)))
    y_boot=y[:,index].mean(axis=2); a_boot=a[:,index].mean(axis=2)
    return y.mean(axis=1),a.mean(axis=1),np.median(y,axis=1),np.median(a,axis=1),y_boot,a_boot,len(dates)


def target_mass(comparator, acs, cms, zone, method):
    # Inputs support both point vectors and bootstrap matrices.
    if method=="acs": return comparator*acs
    if method=="cms": return comparator*cms
    target=np.zeros_like(comparator,dtype=float)
    for z in np.unique(zone):
        mask=zone==z
        base=comparator[mask]*acs[mask]
        total=(comparator[mask]*cms[mask]).sum(axis=0)
        denom=base.sum(axis=0)
        # Zero residential support receives a zone-volume fallback.
        base=np.where(denom>0,base,comparator[mask]); denom=base.sum(axis=0)
        target[mask]=np.divide(base*total,denom,out=np.zeros_like(base),where=denom>0)
    return target


def weights(target, baseline, support, cap):
    w=np.zeros_like(target,dtype=float)
    if not support.any(): return w,w.copy()
    tar=target[support]; base=baseline[support]
    if target.ndim==2: base=np.maximum(base,.25)
    norm_tar=tar.sum(axis=0); norm_base=base.sum(axis=0)
    ratio=np.divide(tar*norm_base,base*norm_tar,out=np.zeros_like(tar),where=(base*norm_tar)>0)
    w[support]=ratio
    clipped=w.copy()
    if cap: clipped[support]=np.clip(ratio,.2,5)
    return clipped,w


def observed_periods(daily,group,ids):
    x=daily[daily.group.eq(group)]
    masks={"focus_day":x.focus_day,"shock":x.phase.eq("shock"),
        "recovery":x.phase.eq("post")&x.primary_evaluation_day,"shock_recovery":x.primary_evaluation_day}
    out={}
    for period,mask in masks.items():
        for dt in DAYTYPES:
            v=x[mask&x.daytype.eq(dt)].groupby("station_complex_id")[["actual_entries","expected_entries","expected_all_supported"]].sum().reindex(ids,fill_value=0).fillna(0)
            out[period,dt]=v.to_numpy(float)
    return out


def ratio(num,den):
    return float(num/den) if den>0 else np.nan


def share_profile(cms,draws,year,group,daytype,mode,zones):
    keys=[f"{year}|{mode}|{daytype}|{group}|{z}" for z in zones]
    return cms.loc[keys,"smoothed_share"].to_numpy(float),np.stack([draws[k] for k in keys])


def main():
    acs=pd.read_parquet(DEST/"acs_station_priors.parquet")
    acs_draws=np.load(DEST/"acs_share_draws.npz")
    cms=pd.read_csv(DEST/"cms_subway_priors.csv").set_index("profile_id")
    cms_draws=np.load(DEST/"cms_share_draws.npz")
    results=[]; station_rows=[]; compositions=[]; scenarios=[]; diagnostics=[]
    for index,(event,(_,wave)) in enumerate(EVENTS.items()):
        daily=pd.read_parquet(STAGE2/"station_daily"/f"{event}.parquet")
        daily.station_complex_id=daily.station_complex_id.astype(str)
        population=acs[acs.event_id.eq(event)]
        main_pop=population[population.radius_m.eq(800)].sort_values("station_complex_id")
        ids=main_pop.station_complex_id.to_numpy(); zones=main_pop.cms_zone.to_numpy(str)
        for gi,group in enumerate(GROUPS):
            normal={dt:normal_data(daily,ids,group,dt,SEED+index*100+gi*5+di) for di,dt in enumerate(DAYTYPES)}
            periods=observed_periods(daily,group,ids)
            for spec in SPECS:
                if group=="student" and (spec.method=="cms" or spec.alternate or spec.mode=="segments"): continue
                pop=population[population.radius_m.eq(spec.radius)].sort_values("station_complex_id")
                p=pop[f"{group}_smoothed_share"].fillna(0).to_numpy(float)
                pboot=acs_draws[f"{event}_{spec.radius}_{group}"]
                specwave=(2024 if wave==2022 else 2022) if spec.alternate else wave
                method="acs" if group=="student" else spec.method
                estimates={}; boot_weights={}
                for dt in DAYTYPES:
                    base,comp,med,medcomp,base_boot,comp_boot,ndays=normal[dt]
                    if spec.median: base,comp=med,medcomp
                    q,qboot=(np.ones(len(ids)),np.ones((len(ids),DRAWS))) if group=="student" else share_profile(cms,cms_draws,specwave,group,dt,spec.mode,zones)
                    target=target_mass(comp,p,q,zones,method)
                    support=(base>=spec.min_normal)&(comp>0)&(target>0)&(ndays>=2)
                    w,raw_w=weights(target,base,support,spec.cap)
                    if spec.name=="primary":
                        tboot=target_mass(comp_boot,pboot,qboot,zones,method)
                        boot_weights[dt]=weights(tboot,base_boot,support,spec.cap)[0]
                    estimates[dt]=(w,support,target,base,comp,raw_w)
                    diagnostics.append({"event_id":event,"group":group,"daytype":dt,"specification":spec.name,"normal_days":ndays,
                        "support_stations":int(support.sum()),"normal_fare_support":ratio(base[support].sum(),base.sum()),
                        "target_support":ratio(target[support].sum(),target.sum()),"weight_min":w[support].min() if support.any() else np.nan,
                        "weight_max":w[support].max() if support.any() else np.nan,"clipped_stations":int((w[support]!=raw_w[support]).sum()),
                        "kish_station_mass":ratio((w*base).sum()**2,np.sum((w*base)**2)),"normal_fare_total":base.sum(),"target_total":target.sum()})
                    if spec.name=="primary":
                        station_rows.append(pd.DataFrame({"event_id":event,"group":group,"daytype":dt,"station_complex_id":ids,"cms_zone":zones,
                            "normal_daily_fare":base,"normal_daily_comparator":comp,"acs_share":p,"cms_prior":q if group!="student" else np.nan,
                            "target_mass":target,"target_share":target/target.sum() if target.sum()>0 else np.nan,"support":support,"weight":w,"untrimmed_weight":raw_w}))
                        if group!="student":
                            for z in ["CITY",*np.unique(zones)]:
                                mask=np.ones(len(ids),bool) if z=="CITY" else zones==z
                                ratio_proxy=ratio(base[mask].sum(),comp[mask].sum())
                                prior=ratio((comp[mask]*q[mask]).sum(),comp[mask].sum())
                                compositions.append({"event_id":event,"group":group,"daytype":dt,"cms_zone":z,
                                    "normal_proxy_share":ratio_proxy,"cms_prior_share":prior,"proxy_to_prior_ratio":ratio(ratio_proxy,prior),
                                    "normal_fare":base[mask].sum(),"normal_comparator":comp[mask].sum(),"target":target[mask].sum()})
                for period in PERIODS:
                    actual=expected=full=raw_actual=raw_expected=weighted_actual=weighted_expected=weighted_full=0.
                    draw_actual=np.zeros(DRAWS); draw_expected=np.zeros(DRAWS)
                    active=0
                    for dt in DAYTYPES:
                        y,b,all_b=periods[period,dt].T
                        w,supp,*_=estimates[dt]; active+=int(np.sum(supp&(b>0)))
                        actual+=y.sum(); expected+=b.sum(); full+=all_b.sum()
                        raw_actual+=y[supp].sum(); raw_expected+=b[supp].sum()
                        weighted_actual+=w@y; weighted_expected+=w@b; weighted_full+=w@all_b
                        if spec.name=="primary":
                            draw_actual+=y@boot_weights[dt]; draw_expected+=b@boot_weights[dt]
                    raw=ratio(raw_actual,raw_expected); calibrated=ratio(weighted_actual,weighted_expected)
                    coverage=ratio(raw_expected,expected); status="ok" if raw_expected>=100 and coverage>=.8 else "low_support"
                    uncertainty=np.divide(draw_actual,draw_expected,out=np.full(DRAWS,np.nan),where=draw_expected>0)
                    low,high=(np.nanquantile(uncertainty,[.025,.975]) if spec.name=="primary" and np.isfinite(uncertainty).any() else (np.nan,np.nan))
                    results.append({"event_id":event,"group":group,"period":period,"specification":spec.name,"status":status,
                        "raw_ri_all":ratio(actual,expected),"raw_ri_supported":raw,"calibrated_ri":calibrated,
                        "delta_ri_pp":100*(calibrated-raw),"calibrated_ri_missing_zero":ratio(weighted_actual,weighted_full),
                        "q025":low,"q975":high,"raw_expected":expected,"supported_expected":raw_expected,
                        "expected_support_share":coverage,"station_daytype_cells":active,"weighted_numerator":weighted_actual,"weighted_denominator":weighted_expected,
                        "source_expected_all_supported":full})
                    if spec.name=="primary":
                        for relative_capture in [.8,1.,1.2]:
                            scenarios.append({"event_id":event,"group":group,"period":period,"status":status,
                                "relative_capture":relative_capture,"scenario_ri":calibrated/relative_capture,
                                "q025":low/relative_capture,"q975":high/relative_capture})
            print(event,group,"calibration complete",flush=True)
    write(pd.DataFrame(results),"calibrated_resilience.csv")
    write(pd.concat(station_rows,ignore_index=True),"station_calibration_weights.parquet")
    write(pd.DataFrame(compositions),"normal_proxy_composition.csv")
    write(pd.DataFrame(diagnostics),"weight_diagnostics.csv")
    write(pd.DataFrame(scenarios),"capture_scenarios.csv")
    write_json(DEST/"calibration_manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"draws":DRAWS,
        "specifications":[s.__dict__ for s in SPECS],"outputs":{name:sha256(DEST/name) for name in ["calibrated_resilience.csv","station_calibration_weights.parquet","normal_proxy_composition.csv","weight_diagnostics.csv","capture_scenarios.csv"]}})


if __name__=="__main__":
    main()
