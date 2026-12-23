"""Volume-weighted fixed-effect models of observed / expected subway entries.

Station-event and event-local-hour fixed effects are absorbed using weighted
alternating projections. Model coefficients describe conditional associations.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
import statsmodels.api as sm

from stage1_download import ROOT, sha256, write_json
from stage3_exposures import DEST, write_frame


MAIN = ("2023-09-29_ophelia", "2025-07-14_storm")
ALL = ("2021-09-01_ida", "2023-09-29_ophelia", "2024-08-18_storm", "2025-07-14_storm")
GROUPS = ("regular", "senior_disability", "fair_fares", "student", "all_fares")
RAIN = "rain_per_10mm"
INTERRUPT = "interrupt_route_share"
DELAY = "delay_route_share"
DEPTH = "qc_depth_per_100mm"
WET = "wet_fraction_hour"


@dataclass(frozen=True)
class Spec:
    name: str
    events: tuple = MAIN
    exposure: str = "qc1000"
    local: bool = True
    terms: tuple = (DEPTH, WET, RAIN, INTERRUPT, DELAY)
    phases: tuple = ("shock",)
    baseline: str = "baseline_entries"
    alert_window: str = "twohour"
    missing_zero: bool = False
    min_baseline: float = 5
    weighted: bool = True
    paired: bool = False


def prepare(raw, spec, group):
    x = raw[raw.event_id.isin(spec.events)&raw.phase.isin(spec.phases)&raw.group.eq(group)].copy()
    x["baseline"] = x[spec.baseline]
    x["actual"] = x.observed_entries.fillna(0) if spec.missing_zero else x.observed_entries
    x["outcome"] = x.actual/x.baseline.where(x.baseline.gt(0))
    x[RAIN] = x.rain_mm_h/10
    if spec.alert_window != "current":
        x[INTERRUPT] = x["interrupt_share_"+spec.alert_window]
        x[DELAY] = x["delay_share_"+spec.alert_window]
    else:
        x[INTERRUPT] = x.interrupt_share
        x[DELAY] = x.delay_share
    x[DEPTH] = x[f"{spec.exposure}_depth_mm"]/100
    wet_col = f"{spec.exposure}_wet_minutes"
    x[WET] = x[wet_col]/60 if wet_col in x else np.nan
    x["trailing_wet_hours"] = x.qc1000_trailing3h_wet_minutes/60
    eligible = x.baseline.ge(spec.min_baseline)&x.actual.notna()&np.isfinite(x.outcome)
    if spec.local:
        eligible &= x[DEPTH].notna()
    eligible &= x[list(spec.terms)].notna().all(axis=1)
    return x[eligible].reset_index(drop=True)


def fit_data(raw, spec, group):
    frame = prepare(raw,spec,group)
    if spec.paired:
        regular = prepare(raw,spec,"regular")
        keys = ["event_id","station_complex_id","timestamp_local"]
        frame = frame.merge(regular[keys+["outcome","baseline"]],on=keys,suffixes=("","_regular"),validate="one_to_one")
        frame["outcome"] -= frame.outcome_regular
        frame["weight"] = 2*frame.baseline*frame.baseline_regular/(frame.baseline+frame.baseline_regular)
    else:
        frame["weight"] = frame.baseline
    if not spec.weighted:
        frame["weight"] = 1.0
    return frame


def codes(values):
    return pd.factorize(values,sort=True)[0].astype(np.int64)


def absorb(matrix, weights, groups, tolerance=1e-9):
    residual = matrix.astype(float,copy=True)
    totals = [np.bincount(g,weights=weights) for g in groups]
    for iteration in range(1,2001):
        change = 0.0
        for g,total in zip(groups,totals):
            means = np.column_stack([np.bincount(g,weights=weights*residual[:,j],minlength=len(total))/total for j in range(residual.shape[1])])
            residual -= means[g]
            change = max(change,float(np.max(np.abs(means))))
        if change<tolerance:
            return residual,iteration,change
    raise ValueError(f"Fixed-effect absorption failed to converge: {change}")


def fe_rank(a,b):
    na,nb = a.max()+1,b.max()+1
    graph = sp.coo_matrix((np.ones(len(a)),(a,b+na)),shape=(na+nb,na+nb)).tocsr()
    n_components = connected_components(graph,directed=False,return_labels=False)
    return int(na+nb-n_components)


def cluster_cov(X,u,w,group,bread,n,rank):
    g = int(group.max()+1)
    if g<2 or n<=rank:
        return np.full(bread.shape,np.nan),g
    scores = X*(u*w)[:,None]
    sums = np.column_stack([np.bincount(group,weights=scores[:,j],minlength=g) for j in range(scores.shape[1])])
    adjust = (g/(g-1))*((n-1)/(n-rank))
    return adjust*bread@(sums.T@sums)@bread,g


def solve(frame,spec,group):
    meta = {"model":spec.name,"group":group,"comparison":"difference_vs_regular" if spec.paired else "ratio",
            "event_scope":"|".join(spec.events),"phase":"|".join(spec.phases),"n":len(frame),
            "stations":frame.station_complex_id.nunique(),"station_events":frame[["event_id","station_complex_id"]].drop_duplicates().shape[0],
            "event_counts":json.dumps(frame.event_id.value_counts().to_dict()),"exposure":spec.exposure,
            "weighted":spec.weighted,"baseline":spec.baseline,"min_baseline":spec.min_baseline,"alert_window":spec.alert_window,
            "missing_zero":spec.missing_zero,"positive_depth_rows":int(frame[DEPTH].gt(0).sum()) if spec.local else np.nan,
            "minor_plus_rows":int(frame[DEPTH].ge(1.016).sum()) if spec.local else np.nan,
            "alert_positive_rows":int(frame[INTERRUPT].gt(0).sum()),"observed_zero_rows":int(frame.actual.eq(0).sum()),
            "fallback_rows":int(frame.daytype_fallback.sum())}
    if len(frame)<50 or meta["stations"]<5:
        return [],{**meta,"status":"insufficient_sample"}
    X0 = frame[list(spec.terms)].to_numpy(float)
    y = frame.outcome.to_numpy(float); w = frame.weight.to_numpy(float)
    # Only within-station-event and within-event-hour variation identifies slopes.
    a = codes(frame.event_id+"|"+frame.station_complex_id)
    b = codes(frame.event_id+"|"+frame.timestamp_local.astype(str))
    transformed,niter,delta = absorb(np.column_stack([y,X0]),w,[a,b])
    Y,X = transformed[:,0],transformed[:,1:]
    weighted_X = X*np.sqrt(w)[:,None]
    nonconstant = np.linalg.norm(weighted_X,axis=0)>1e-7
    avail = np.flatnonzero(nonconstant)
    if not len(avail): return [],{**meta,"status":"no_within_variation"}
    scaled = weighted_X[:,avail]/np.linalg.norm(weighted_X[:,avail],axis=0)
    _,R,pivot = la.qr(scaled,mode="economic",pivoting=True)
    rank = int(np.sum(np.abs(np.diag(R))>1e-8))
    chosen = sorted(avail[pivot[:rank]])
    terms = [spec.terms[i] for i in chosen]
    omitted = [term for term in spec.terms if term not in terms]
    if not chosen:return [],{**meta,"status":"no_estimable_terms"}
    X = X[:,chosen]
    fit = sm.WLS(Y,X,weights=w,missing="raise",hasconst=False).fit()
    beta,u = np.asarray(fit.params),np.asarray(fit.resid)
    k_fe = fe_rank(a,b); total_rank = k_fe+len(chosen)
    if len(y)<=total_rank:
        return [],{**meta,"status":"insufficient_residual_df"}
    bread = np.linalg.inv(X.T@(X*w[:,None]))
    station = codes(frame.station_complex_id)
    block = codes(frame.event_id+"|"+frame.timestamp_local.dt.floor("3h").astype(str))
    intersection = codes(pd.MultiIndex.from_arrays([station,block]))
    V1,G1 = cluster_cov(X,u,w,station,bread,len(y),total_rank)
    V2,G2 = cluster_cov(X,u,w,block,bread,len(y),total_rank)
    V12,_ = cluster_cov(X,u,w,intersection,bread,len(y),total_rank)
    Vtw = V1+V2-V12
    se1 = np.sqrt(np.maximum(np.diag(V1),0))
    se2 = np.where(np.diag(Vtw)>=0,np.sqrt(np.maximum(np.diag(Vtw),0)),np.nan)
    critical1 = t.ppf(.975,G1-1); critical2 = t.ppf(.975,min(G1,G2)-1)
    coefs=[]
    for i,term in enumerate(terms):
        coefs.append({"model":spec.name,"group":group,"comparison":meta["comparison"],"term":term,
                      "coefficient_ri":beta[i],"coefficient_pp":100*beta[i],"station_se_pp":100*se1[i],
                      "station_ci_lower_pp":100*(beta[i]-critical1*se1[i]),"station_ci_upper_pp":100*(beta[i]+critical1*se1[i]),
                      "twoway_se_pp":100*se2[i],"twoway_ci_lower_pp":100*(beta[i]-critical2*se2[i]),"twoway_ci_upper_pp":100*(beta[i]+critical2*se2[i])})
    fitted = y-u
    denom = np.sum(w*Y**2)
    condition = float(np.linalg.cond(X*np.sqrt(w)[:,None]/np.linalg.norm(X*np.sqrt(w)[:,None],axis=0)))
    diagnostic = {**meta,"status":"fit","omitted_terms":"|".join(omitted),"station_clusters":G1,"time_blocks":G2,
                  "fixed_effect_rank":k_fe,"predictor_rank":len(chosen),"absorption_iterations":niter,"absorption_max_group_residual":delta,
                  "condition_number_scaled":condition,"within_weighted_r2":1-float(np.sum(w*u**2)/denom) if denom>0 else np.nan,
                  "weighted_rmse":float(np.sqrt(np.average(u**2,weights=w))),"weighted_mae":float(np.average(np.abs(u),weights=w)),
                  "min_fitted_ratio":float(fitted.min()),"negative_fitted_rows":int((fitted<0).sum()) if not spec.paired else np.nan,
                  "mean_outcome":float(np.average(y,weights=w)),"depth_duration_corr":float(frame[[DEPTH,WET]].corr().iloc[0,1]) if spec.local else np.nan}
    return coefs,diagnostic


def model_specs():
    return [
        Spec("network_main",local=False,terms=(RAIN,INTERRUPT,DELAY)),
        Spec("network_all_events",events=ALL,local=False,terms=(RAIN,INTERRUPT,DELAY)),
        Spec("network_all_events_no_rain",events=ALL,local=False,terms=(INTERRUPT,DELAY)),
        Spec("local_environment",terms=(DEPTH,WET,RAIN)),
        Spec("local_joint"),
        Spec("local_depth_only",terms=(DEPTH,RAIN,INTERRUPT,DELAY)),
        Spec("local_duration_only",terms=(WET,RAIN,INTERRUPT,DELAY)),
        Spec("local_trailing_duration",terms=(DEPTH,"trailing_wet_hours",RAIN,INTERRUPT,DELAY)),
        Spec("local_2023",events=(MAIN[0],)),
        Spec("local_2025",events=(MAIN[1],)),
        Spec("local_all_events",events=ALL),
        Spec("local_all_events_no_rain",events=ALL,terms=(DEPTH,WET,INTERRUPT,DELAY)),
        Spec("local_2024_no_rain",events=(ALL[2],),terms=(DEPTH,WET,INTERRUPT,DELAY)),
        Spec("local_shock_post24",phases=("shock","post24")),
        Spec("local_radius500",exposure="qc500"),
        Spec("local_radius800",exposure="qc800"),
        Spec("local_45min",exposure="qc1000_strict"),
        Spec("local_nearest",exposure="qc1000_nearest"),
        Spec("local_strict_zero",exposure="qc1000_drystrict"),
        Spec("local_raw_p95",exposure="raw1000",terms=(DEPTH,RAIN,INTERRUPT,DELAY)),
        Spec("local_median_baseline",baseline="baseline_median"),
        Spec("local_missing_zero",missing_zero=True),
        Spec("local_min20",min_baseline=20),
        Spec("local_unweighted",weighted=False),
        Spec("local_alert_current",alert_window="current"),
        Spec("local_alert_lag",alert_window="lag"),
        Spec("paired_joint",paired=True),
        Spec("paired_2023",events=(MAIN[0],),paired=True),
        Spec("paired_2025",events=(MAIN[1],),paired=True),
    ]


def main():
    raw = pd.concat([pd.read_parquet(path) for path in sorted((DEST/"model_panel").glob("*.parquet"))],ignore_index=True)
    raw = raw[raw.group.isin(GROUPS)].copy()
    raw.station_complex_id = raw.station_complex_id.astype(str)
    coefs,diagnostics = [],[]
    specs=model_specs()
    for spec in specs:
        groups = GROUPS[1:4] if spec.paired else GROUPS
        for group in groups:
            frame = fit_data(raw,spec,group)
            rows, diag=solve(frame,spec,group)
            coefs.extend(rows);diagnostics.append(diag)
        print(spec.name,[(d["group"],d["n"],d["status"]) for d in diagnostics[-len(groups):]],flush=True)
    table=pd.DataFrame(coefs); diag=pd.DataFrame(diagnostics)
    write_frame(table,"model_coefficients.csv",csv=True)
    write_frame(diag,"model_diagnostics.csv",csv=True)
    write_json(DEST/"model_manifest.json",{"time_utc":datetime.now(timezone.utc).isoformat(),"input_manifest_sha256":sha256(DEST/"exposure_manifest.json"),
                "estimator":"WLS on observed/baseline with station-event and event-local-hour absorbed fixed effects; paired relative RI difference uses harmonic weights",
                "specifications":[spec.__dict__ for spec in specs],"outputs":{name:sha256(DEST/name) for name in ["model_coefficients.csv","model_diagnostics.csv"]}})


if __name__=="__main__":
    main()
