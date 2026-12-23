"""Independent model checks, monitored-sample bridge and PPML sensitivity."""
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import xy
from stage3_models import DEPTH,WET,RAIN,INTERRUPT,DELAY
from stage3_validate import dense_design
from stage4_population import GROUPS
from stage5_integrated import DEST, write, design, coefficient_rows, delta_fit

TERMS=(DEPTH,WET,RAIN,INTERRUPT,DELAY)


def main():
    manifest=json.loads((DEST/"integrated_manifest.json").read_text(encoding="utf-8"))
    for name,digest in manifest['outputs'].items(): assert sha256(DEST/name)==digest
    c=pd.read_csv(DEST/"integrated_coefficients.csv"); delta=pd.read_csv(DEST/"coefficient_changes.csv"); diagnostics=pd.read_csv(DEST/"model_diagnostics.csv")
    audit=pd.read_parquet(DEST/"model_audit_panel.parquet"); audit.station_complex_id=audit.station_complex_id.astype(str)
    roster=pd.read_parquet(OUT/"spatial/station_roster.parquet"); roster.station_complex_id=roster.station_complex_id.astype(str)
    coords=np.floor(xy(roster)/3000).astype(int); roster["spatial_cell"]=[f"{a}|{b}" for a,b in coords]
    audit=audit.merge(roster[["event_id","station_complex_id","spatial_cell"]],on=["event_id","station_complex_id"],validate="many_to_one")
    old=pd.read_csv(ROOT/"data/stage3/model_coefficients.csv")
    mapping={"local_main":"local_joint","pair_local_main":"paired_joint","network_four":"network_all_events_no_rain","network_main":"network_main","local_2023":"local_2023","local_2025":"local_2025","pair_local_2023":"paired_2023","pair_local_2025":"paired_2025"}
    raw=c[c.method.eq("raw")&c.model.isin(mapping)].copy(); raw["old_model"]=raw.model.map(mapping)
    previous=old.rename(columns={"model":"old_model"}); joined=raw.merge(previous,on=["old_model","group","term"],suffixes=("","_previous"),validate="one_to_one")
    assert len(joined)==len(raw); np.testing.assert_allclose(joined.coefficient_pp,joined.coefficient_pp_previous,atol=5e-7,rtol=1e-8)
    raw_coeffs=c[c.method.eq("raw")][["model","group","term","n","coefficient_pp"]].rename(columns={"coefficient_pp":"raw_beta","n":"raw_n"})
    check=delta.merge(c,on=["model","group","method","term","n"],suffixes=("_difference","_calibrated"),validate="one_to_one").merge(raw_coeffs,on=["model","group","term"],validate="many_to_one")
    equal=check.n==check.raw_n
    np.testing.assert_allclose(check.loc[equal,"coefficient_pp_difference"],check.loc[equal,"coefficient_pp_calibrated"]-check.loc[equal,"raw_beta"],atol=1e-8)
    assert (diagnostics.status=="fit").all()
    scenarios=pd.read_csv(DEST/"capture_response_scenarios.csv"); center=scenarios[scenarios.capture_at_full_exposure.eq(1)].merge(c,on=["model","group","method","term"],suffixes=("_scenario","_main"),validate="many_to_one")
    np.testing.assert_allclose(center.coefficient_pp_scenario,center.coefficient_pp_main,atol=1e-8)
    p=pd.read_csv(DEST/"prior_uncertainty.csv"); assert p.draws.eq(150).all()
    dense=[]; bridge=[]; poisson=[]; pdx=[]
    for group in GROUPS:
        method="acs_only" if group=="student" else "primary"
        f=audit[audit.model.eq("local_main")&audit.group.eq(group)].copy().reset_index(drop=True)
        for model in ["local_2023","pair_local_2023"]:
            z=audit[audit.model.eq("pair_local_main" if model.startswith("pair") else "local_main")&audit.group.eq(group)&audit.event_id.str.startswith("2023")].copy()
            X=dense_design(z,TERMS)
            for met in ["raw",method]:
                wt=z.weight.to_numpy()*z[met].to_numpy()
                fit=sm.WLS(z.outcome.to_numpy(),X,weights=wt).fit()
                ref=c[(c.model==model)&(c.group==group)&(c.method==met)].set_index("term").loc[list(TERMS)]
                diff=np.max(np.abs(fit.params[:len(TERMS)]*100-ref.coefficient_pp.to_numpy()))
                assert diff<1e-6; dense.append({"model":model,"group":group,"method":met,"max_abs_pp_difference":float(diff)})
        for met in ["raw",method]:
            out=design(f,(RAIN,INTERRUPT,DELAY),(f.weight*f[met]).to_numpy(float))
            bridge.extend(coefficient_rows(out,{"model":"network_terms_on_local_sample","group":group,"method":met,"n":len(f)}))
        # Use the identical observed sample for raw/calibrated Poisson fits.
        while True:
            keep=f.groupby(["event_id","station_complex_id"]).actual.transform("sum").gt(0)&f.groupby(["event_id","timestamp_local"]).actual.transform("sum").gt(0)
            if keep.all(): break
            f=f[keep].reset_index(drop=True)
        X=dense_design(f,TERMS); y=f.actual.to_numpy(float); base=f.baseline.to_numpy(float)
        for met in ["raw",method]:
            w=f[met].to_numpy(float)
            res=sm.GLM(y,X,family=sm.families.Poisson(),offset=np.log(base),freq_weights=w).fit(maxiter=60,tol=1e-8,wls_method="lstsq")
            assert res.converged
            mu=res.mu; G=f.station_complex_id.nunique(); rank=np.linalg.matrix_rank(X)
            bread=np.linalg.pinv((X.T*(w*mu))@X,hermitian=True)
            score=X*(w*(y-mu))[:,None]; codes=pd.factorize(f.station_complex_id)[0]
            sums=np.column_stack([np.bincount(codes,weights=score[:,i],minlength=G) for i in range(X.shape[1])]); influence=sums@bread
            cov=(influence.T@influence)*G/(G-1)*(len(f)-1)/(len(f)-rank)
            se=np.sqrt(np.maximum(0,np.diag(cov))); crit=t.ppf(.975,G-1)
            for j,term in enumerate(TERMS):
                b=res.params[j]; poisson.append({"group":group,"method":met,"term":term,"n":len(f),"relative_change_pct":100*np.expm1(b),
                    "station_ci_lower_pct":100*np.expm1(b-crit*se[j]),"station_ci_upper_pct":100*np.expm1(b+crit*se[j])})
            pdx.append({"group":group,"method":met,"n":len(f),"converged":bool(res.converged),"iterations":int(res.fit_history["iteration"]),"station_clusters":G,"fixed_effect_rank":int(rank)})
        print(group,"dense WLS, bridge and PPML checks passed",flush=True)
    write(pd.DataFrame(bridge),"network_bridge_coefficients.csv"); write(pd.DataFrame(poisson),"poisson_comparison.csv");write(pd.DataFrame(pdx),"poisson_diagnostics.csv")
    ri=pd.read_csv(DEST/"same_sample_ri.csv"); out=[]
    for group in GROUPS:
        method="acs_only" if group=="student" else "primary"
        for event in ["2023-09-29_ophelia","2025-07-14_storm"]:
            for period in ["focus_day","shock"]:
                a=ri[(ri.group==group)&(ri.event_id==event)&(ri.period==period)&ri.model.isin(["network_main","local_main"])].set_index(["model","method"])
                if ("local_main","raw") not in a.index: continue
                nr,nc,lr,lc=[a.loc[key] for key in [("network_main","raw"),("network_main",method),("local_main","raw"),("local_main",method)]]
                out.append({"event_id":event,"group":group,"period":period,"network_raw_ri":nr.ri,"network_calibrated_ri":nc.ri,
                    "local_raw_ri":lr.ri,"local_calibrated_ri":lc.ri,"local_baseline_share_raw":lr.baseline_mass/nr.baseline_mass,
                    "local_baseline_share_calibrated":lc.baseline_mass/nc.baseline_mass,"network_delta_pp":100*(nc.ri-nr.ri),"local_delta_pp":100*(lc.ri-lr.ri),
                    "local_vs_network_raw_pp":100*(lr.ri-nr.ri),"local_vs_network_calibrated_pp":100*(lc.ri-nc.ri)})
    coverage=pd.DataFrame(out);write(coverage,"coverage_contrast.csv")
    names=["network_bridge_coefficients.csv","poisson_comparison.csv","poisson_diagnostics.csv","coverage_contrast.csv"]
    write_json(ROOT/"logs/stage5_validation.json",{"status":"pass","utc":datetime.now(timezone.utc).isoformat(),"input_hashes":len(manifest['outputs']),
        "stage3_raw_coefficient_checks":len(joined),"coefficient_delta_checks":int(equal.sum()),"capture_identity_checks":len(center),"dense_wls_checks":dense,
        "prior_draw_checks":len(p),"poisson_models":pdx,"supplemental_outputs":{n:sha256(DEST/n) for n in names}})


if __name__=="__main__":main()
