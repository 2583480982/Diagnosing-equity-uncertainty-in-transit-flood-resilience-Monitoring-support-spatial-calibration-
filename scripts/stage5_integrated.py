"""Common-support, population-calibrated flood-response models and contrasts."""
from dataclasses import replace
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.stats import t

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import xy
from stage3_models import Spec, prepare, fit_data, absorb, codes, fe_rank, MAIN, ALL, DEPTH, WET, RAIN, INTERRUPT, DELAY
from stage4_population import DEST as STAGE4, EVENTS, GROUPS, DRAWS, SEED
from stage4_calibration import normal_data, target_mass, weights, share_profile, SPECS as CAL_SPECS, DAYTYPES

DEST=ROOT/"data/stage5"
STAGE3=ROOT/"data/stage3"
STAGE2=ROOT/"data/stage2"
KEYS=["event_id","station_complex_id","daytype","group"]
CORE=("raw","acs_only","cms_only","primary")
DRAW_INDEX=np.arange(0,DRAWS,2)


def write(frame,name):
    path=DEST/name; path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+".part")
    if path.suffix==".csv": frame.to_csv(temp,index=False,encoding="utf-8-sig")
    else: frame.to_parquet(temp,index=False,compression="zstd")
    temp.replace(path)


def calibration():
    acs=pd.read_parquet(STAGE4/"acs_station_priors.parquet"); acs.station_complex_id=acs.station_complex_id.astype(str)
    ad=np.load(STAGE4/"acs_share_draws.npz")
    cms=pd.read_csv(STAGE4/"cms_subway_priors.csv").set_index("profile_id"); cd=np.load(STAGE4/"cms_share_draws.npz")
    recorded=pd.read_parquet(STAGE4/"station_calibration_weights.parquet"); recorded.station_complex_id=recorded.station_complex_id.astype(str)
    rows=[]; samples=[]; source_checks=[]
    for index,(event,(_,wave)) in enumerate(EVENTS.items()):
        d=pd.read_parquet(STAGE2/"station_daily"/f"{event}.parquet"); d.station_complex_id=d.station_complex_id.astype(str)
        pop=acs[acs.event_id.eq(event)]
        p0=pop[pop.radius_m.eq(800)].sort_values("station_complex_id")
        ids=p0.station_complex_id.to_numpy(); zones=p0.cms_zone.to_numpy(str)
        for gi,group in enumerate(GROUPS):
            for di,dt in enumerate(DAYTYPES):
                base,comp,med,medcomp,bb,cb,n=normal_data(d,ids,group,dt,SEED+index*100+gi*5+di)
                targets={}; baselines={}; supports={}
                for spec in CAL_SPECS:
                    if group=="student" and (spec.method=="cms" or spec.alternate or spec.mode=="segments"): continue
                    p=pop[pop.radius_m.eq(spec.radius)].sort_values("station_complex_id")[f"{group}_smoothed_share"].fillna(0).to_numpy(float)
                    year=(2024 if wave==2022 else 2022) if spec.alternate else wave
                    q=np.ones(len(ids)) if group=="student" else share_profile(cms,cd,year,group,dt,spec.mode,zones)[0]
                    b,a=(med,medcomp) if spec.median else (base,comp)
                    method="acs" if group=="student" else spec.method
                    tar=target_mass(a,p,q,zones,method)
                    targets[spec.name]=tar; baselines[spec.name]=b
                    supports[spec.name]=(b>=spec.min_normal)&(a>0)&(tar>0)&(n>=2)
                    if spec.name=="primary":
                        w=weights(tar,b,supports[spec.name],True)[0]
                        expected=recorded[(recorded.event_id==event)&(recorded.group==group)&(recorded.daytype==dt)].sort_values("station_complex_id")
                        np.testing.assert_allclose(w,expected.weight.to_numpy(),rtol=1e-10,atol=1e-10)
                        source_checks.append(len(w))
                core=[k for k in CORE[1:] if k in supports]
                common=np.logical_and.reduce([supports[k] for k in core])
                table=pd.DataFrame({"event_id":event,"station_complex_id":ids,"daytype":dt,"group":group,"common_support":common,"raw":common.astype(float),"normal_daily_fare":base,"normal_days":n})
                for spec in CAL_SPECS:
                    if spec.name not in targets: continue
                    support=common&supports[spec.name]
                    table[spec.name]=weights(targets[spec.name],baselines[spec.name],support,spec.cap)[0]
                pboot=ad[f"{event}_800_{group}"][:,DRAW_INDEX]
                qboot=np.ones_like(pboot) if group=="student" else share_profile(cms,cd,wave,group,dt,"linked",zones)[1][:,DRAW_INDEX]
                tarboot=target_mass(cb[:,DRAW_INDEX],pboot,qboot,zones,"acs" if group=="student" else "hybrid")
                db=weights(tarboot,bb[:,DRAW_INDEX],common,True)[0]
                table["draw_row"]=np.arange(sum(len(z) for z in rows),sum(len(z) for z in rows)+len(table))
                rows.append(table); samples.append(db.astype(np.float32))
    panel=pd.concat(rows,ignore_index=True)
    write(panel,"common_calibration_weights.parquet")
    np.savez_compressed(DEST/"common_weight_draws.npz",weights=np.concatenate(samples),draw_index=DRAW_INDEX)
    return panel,np.concatenate(samples),sum(source_checks)


def design(frame,terms,weight,clusters=True):
    y=frame.outcome.to_numpy(float); x=frame[list(terms)].to_numpy(float)
    a=codes(frame.event_id+"|"+frame.station_complex_id); b=codes(frame.event_id+"|"+frame.timestamp_local.astype(str))
    z,niter,err=absorb(np.column_stack([y,x]),weight,[a,b]); Y,X=z[:,0],z[:,1:]
    root=np.sqrt(weight); wx=X*root[:,None]
    avail=np.flatnonzero(np.linalg.norm(wx,axis=0)>1e-7)
    if not len(avail): return None
    scaled=wx[:,avail]/np.linalg.norm(wx[:,avail],axis=0)
    _,rr,pivot=la.qr(scaled,mode="economic",pivoting=True)
    rank=int(np.sum(np.abs(np.diag(rr))>1e-8)); chosen=sorted(avail[pivot[:rank]])
    if not chosen: return None
    names=[terms[i] for i in chosen]; X=X[:,chosen]; wx=X*root[:,None]
    beta=np.linalg.lstsq(wx,Y*root,rcond=None)[0]
    if not clusters: return names,beta
    k=fe_rank(a,b)+len(chosen); n=len(y)
    if n<=k: return None
    u=Y-X@beta; bread=np.linalg.inv(X.T@(X*weight[:,None]))
    station=codes(frame.station_complex_id); block=codes(frame.event_id+"|"+frame.timestamp_local.dt.floor("3h").astype(str))
    both=codes(pd.MultiIndex.from_arrays([station,block])); geo=codes(frame.spatial_cell)
    infl={}
    scores=X*(u*weight)[:,None]
    for name,g in [("station",station),("time",block),("intersection",both),("spatial",geo)]:
        G=int(g.max()+1)
        if G<2: continue
        total=np.column_stack([np.bincount(g,weights=scores[:,j],minlength=G) for j in range(len(chosen))])
        infl[name]=(total@bread)*np.sqrt(G/(G-1)*(n-1)/(n-k))
    if "station" not in infl: return None
    return {"terms":names,"beta":beta,"influence":infl,"rank":k,"iterations":niter,"residual":err,
        "r2":1-(weight*u**2).sum()/(weight*Y**2).sum(),"common_rmse":np.sqrt(np.average(u**2,weights=frame.weight)),"weighted_rmse":np.sqrt(np.average(u**2,weights=weight)),"negative_fits":int((y-u<0).sum())}


def uncertainty(infl):
    cov={name:x.T@x for name,x in infl.items()}
    g={name:len(x) for name,x in infl.items()}
    if all(k in cov for k in ("station","time","intersection")):
        cov["twoway"]=cov["station"]+cov["time"]-cov["intersection"]; g["twoway"]=min(g["station"],g["time"])
    return {name:(np.sqrt(np.where(np.diag(cov[name])>=0,np.diag(cov[name]),np.nan)),t.ppf(.975,g[name]-1)) for name in ("station","twoway","spatial") if name in cov}


def coefficient_rows(fit,meta):
    ci=uncertainty(fit["influence"]); out=[]
    for i,term in enumerate(fit["terms"]):
        beta=fit["beta"][i]; row={**meta,"term":term,"coefficient_pp":100*beta}
        for name,(se,c) in ci.items():
            row[f"{name}_se_pp"]=100*se[i]; row[f"{name}_ci_lower_pp"]=100*(beta-c*se[i]); row[f"{name}_ci_upper_pp"]=100*(beta+c*se[i])
        out.append(row)
    return out


def delta_fit(a,b):
    # Both estimates use identical rows and cluster coding. Cluster-level score
    # differences retain covariance between differently weighted estimators.
    terms=[x for x in a["terms"] if x in b["terms"]]
    ia=[a["terms"].index(x) for x in terms]; ib=[b["terms"].index(x) for x in terms]
    return {"terms":terms,"beta":b["beta"][ib]-a["beta"][ia],
        "influence":{g:b["influence"][g][:,ib]-a["influence"][g][:,ia] for g in a["influence"] if g in b["influence"]}}


def model_specs():
    return [Spec("network_four",events=ALL,local=False,terms=(INTERRUPT,DELAY)),Spec("network_main",local=False,terms=(RAIN,INTERRUPT,DELAY)),
        Spec("local_main"),Spec("local_2023",events=(MAIN[0],)),Spec("local_2025",events=(MAIN[1],)),
        Spec("local_radius500",exposure="qc500"),Spec("local_radius800",exposure="qc800"),Spec("local_45min",exposure="qc1000_strict"),
        Spec("local_min20",min_baseline=20),Spec("local_post24",phases=("shock","post24")),Spec("local_median_baseline",baseline="baseline_median"),
        Spec("local_all_no_rain",events=ALL,terms=(DEPTH,WET,INTERRUPT,DELAY)),
        Spec("pair_network_four",events=ALL,local=False,terms=(INTERRUPT,DELAY),paired=True),
        Spec("pair_network_main",local=False,terms=(RAIN,INTERRUPT,DELAY),paired=True),
        Spec("pair_local_main",paired=True),Spec("pair_local_2023",events=(MAIN[0],),paired=True),Spec("pair_local_2025",events=(MAIN[1],),paired=True)]


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    cal,draws,source_checks=calibration()
    raw=pd.concat([pd.read_parquet(p) for p in sorted((STAGE3/"model_panel").glob("*.parquet"))],ignore_index=True)
    raw.station_complex_id=raw.station_complex_id.astype(str); raw["daytype"]=np.where(raw.timestamp_local.dt.dayofweek>=5,"weekend","weekday")
    roster=pd.read_parquet(OUT/"spatial/station_roster.parquet"); roster.station_complex_id=roster.station_complex_id.astype(str)
    coords=xy(roster); cells=np.floor(coords/3000).astype(int); roster["spatial_cell"]=[f"{a}|{b}" for a,b in cells]
    raw=raw.merge(roster[["event_id","station_complex_id","spatial_cell"]],on=["event_id","station_complex_id"],validate="many_to_one")
    coefs=[]; deltas=[]; diagnostics=[]; priors=[]; scenarios=[]; aggregates=[]; profiles=[]; audit=[]
    for spec in model_specs():
        for group in GROUPS:
            f=fit_data(raw,spec,group); original_n=len(f); original_stations=f.station_complex_id.nunique()
            f=f.merge(cal,on=KEYS,how="left",validate="many_to_one")
            assert f.common_support.notna().all()
            core=f[f.common_support].copy().reset_index(drop=True)
            n=len(core); meta={"model":spec.name,"group":group,"comparison":"paired_vs_regular" if spec.paired else "ratio","n":n,"stations":core.station_complex_id.nunique(),"original_n":original_n,"original_stations":original_stations}
            if n<50 or meta["stations"]<5:
                diagnostics.append({**meta,"method":"raw","status":"insufficient_sample"}); continue
            methods=[k for k in CORE if k in core and core[k].notna().all()]
            if group=="student": methods=["raw","acs_only"]
            sensitivity=spec.name in ["local_main","pair_local_main"]
            if not sensitivity and spec.name not in ["network_four","network_main","local_2023","local_2025","pair_network_four","pair_network_main","pair_local_2023","pair_local_2025"]:
                methods=["raw","acs_only" if group=="student" else "primary"]
            main_method="acs_only" if group=="student" else "primary"
            # Core methods share an identical sample. Extra calibration specifications
            # receive their own matched raw comparator if their support narrows.
            if sensitivity:
                methods+= [k for k in ["untrimmed","radius500","radius1000","alternate_cms","survey_segments","median_reference","min20"] if k in core and core[k].notna().all()]
            raw_fit=design(core,spec.terms,core.weight.to_numpy(float)); fits={}
            if raw_fit is None:
                diagnostics.append({**meta,"method":"raw","status":"unestimable"}); continue
            for method in methods:
                x=core[core[method].gt(0)].copy().reset_index(drop=True)
                if len(x)<50 or x.station_complex_id.nunique()<5:
                    diagnostics.append({**meta,"method":method,"status":"insufficient_sample"}); continue
                wt=(x.weight*x[method]).to_numpy(float)
                fit=raw_fit if method=="raw" else design(x,spec.terms,wt)
                if fit is None: diagnostics.append({**meta,"method":method,"status":"unestimable"}); continue
                mm={**meta,"method":method,"n":len(x),"stations":x.station_complex_id.nunique()}
                coefs.extend(coefficient_rows(fit,mm)); fits[method]=fit
                diagnostics.append({**mm,"status":"fit","rank":fit["rank"],"within_r2":fit["r2"],"common_baseline_rmse":fit["common_rmse"],
                    "weighted_rmse":fit["weighted_rmse"],"effective_rows":wt.sum()**2/(wt@wt),"positive_wet_rows":int(x[WET].gt(0).sum()) if spec.local else np.nan,
                    "spatial_clusters":x.spatial_cell.nunique(),"event_counts":json.dumps(x.event_id.value_counts().to_dict()),"absorption_residual":fit["residual"]})
                if method!="raw":
                    comparator=raw_fit if len(x)==n else design(x,spec.terms,x.weight.to_numpy(float))
                    if comparator is not None: deltas.extend(coefficient_rows(delta_fit(comparator,fit),mm))
                if not spec.paired and spec.name in ["network_four","network_main","local_main"] and method in CORE:
                    for event,ev in x.groupby("event_id"):
                        for period,z in [("shock",ev),("focus_day",ev[ev.timestamp_local.dt.normalize().eq(pd.Timestamp(event[:10]))])]:
                            denom=(z.baseline*z[method]).sum()
                            if denom<=0: continue
                            o=f[f.event_id.eq(event)]; o=o if period=="shock" else o[o.timestamp_local.dt.normalize().eq(pd.Timestamp(event[:10]))]
                            aggregates.append({"model":spec.name,"event_id":event,"group":group,"period":period,"method":method,"ri":(z.actual*z[method]).sum()/denom,"n":len(z),"baseline_mass":denom,
                                "original_ri":o.actual.sum()/o.baseline.sum(),"original_n":len(o),"raw_mass_support":z.baseline.sum()/o.baseline.sum()})
                    temp=x.assign(weighted_y=x.actual*x[method],weighted_b=x.baseline*x[method])
                    h=temp.groupby(["event_id","timestamp_local"],as_index=False)[["weighted_y","weighted_b"]].sum(); h["ri"]=h.weighted_y/h.weighted_b
                    h["model"]=spec.name; h["group"]=group; h["method"]=method; profiles.append(h)
            if sensitivity and main_method in fits:
                wt=core.weight.to_numpy(float); index=core.draw_row.to_numpy(int)
                boot=draws[index,:]; bf=fits[main_method]; estimates=[]
                for i in range(boot.shape[1]):
                    result=design(core,spec.terms,wt*boot[:,i],clusters=False)
                    if result is not None and result[0]==bf["terms"]: estimates.append(result[1])
                sims=np.array(estimates)*100
                if len(sims):
                    for j,term in enumerate(bf["terms"]):
                        lo,hi=np.quantile(sims[:,j],[.025,.975]); raw_beta=raw_fit["beta"][raw_fit["terms"].index(term)]*100
                        priors.append({**meta,"method":main_method,"term":term,"draws":len(sims),"coefficient_pp":bf["beta"][j]*100,"prior_q025_pp":lo,"prior_q975_pp":hi,"delta_prior_q025_pp":lo-raw_beta,"delta_prior_q975_pp":hi-raw_beta})
                for exposure in [WET,INTERRUPT]:
                    for endpoint in [.8,1.,1.2]:
                        x=core.copy(); rho=1+(endpoint-1)*x[exposure].clip(0,1)
                        if spec.paired: x["outcome"]=(x.outcome+x.outcome_regular)/rho-x.outcome_regular
                        else: x["outcome"]=x.outcome/rho
                        sf=design(x,spec.terms,(x.weight*x[main_method]).to_numpy(float))
                        if sf is not None: scenarios.extend(coefficient_rows(sf,{**meta,"method":main_method,"capture_exposure":exposure,"capture_at_full_exposure":endpoint}))
            if spec.name in ["local_main","pair_local_main","network_four"]:
                audit.append(core[["event_id","station_complex_id","timestamp_local","group","daytype","baseline","actual","outcome","weight","raw","acs_only","cms_only","primary","draw_row",*spec.terms]].assign(model=spec.name))
            print(spec.name,group,n,"of",original_n,flush=True)
    for frame,name in [(pd.DataFrame(coefs),"integrated_coefficients.csv"),(pd.DataFrame(deltas),"coefficient_changes.csv"),(pd.DataFrame(diagnostics),"model_diagnostics.csv"),
        (pd.DataFrame(priors),"prior_uncertainty.csv"),(pd.DataFrame(scenarios),"capture_response_scenarios.csv"),(pd.DataFrame(aggregates),"same_sample_ri.csv"),(pd.concat(profiles,ignore_index=True),"hourly_ri.parquet"),(pd.concat(audit,ignore_index=True),"model_audit_panel.parquet")]: write(frame,name)
    output=["common_calibration_weights.parquet","common_weight_draws.npz","integrated_coefficients.csv","coefficient_changes.csv",
            "model_diagnostics.csv","prior_uncertainty.csv","capture_response_scenarios.csv","same_sample_ri.csv","hourly_ri.parquet","model_audit_panel.parquet"]
    write_json(DEST/"integrated_manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"source_weight_checks":source_checks,"draws":len(DRAW_INDEX),"specifications":[s.__dict__ for s in model_specs()],
       "inputs":{"stage3":sha256(STAGE3/"exposure_manifest.json"),"stage4":sha256(STAGE4/"calibration_manifest.json")},"outputs":{n:sha256(DEST/n) for n in output}})


if __name__=="__main__":main()
