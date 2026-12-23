"""Final conditional capture thresholds and regular-fare co-drift sensitivity."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from stage3_models import WET
from stage4_population import GROUPS
from stage5_integrated import design, uncertainty, KEYS
from stage6_baseline import load_panel, TERMS
from stage6_contrasts import DEST, write


def estimate(frame, weight, weak, regular, k, regular_k=1.0):
    wet=frame[WET].clip(0,1).to_numpy(float)
    sample=frame.copy()
    sample['outcome']=weak/(1+(k-1)*wet)-regular/(1+(regular_k-1)*wet)
    fit=design(sample,TERMS,weight)
    j=fit['terms'].index(WET); b=100*fit['beta'][j]
    se,c=uncertainty(fit['influence'])['station']; half=100*se[j]*c
    return np.array([b-half,b,b+half])


def main():
    panel=load_panel()
    residential=DEST/'residential_calibration_weights.parquet'
    schemes=['geometric']
    if residential.exists():
        r=pd.read_parquet(residential);r.station_complex_id=r.station_complex_id.astype(str)
        panel=panel.merge(r[KEYS+['residential_factor']],on=KEYS,how='left',validate='many_to_one');schemes.append('residential')
    rows=[]; curves=[]; grid2=[]
    for scheme in schemes:
        for model in ('local_main','pair_local_main'):
            for group in GROUPS:
                f=panel[(panel.model==model)&(panel.group==group)].copy().reset_index(drop=True)
                factor=('acs_only' if group=='student' else 'primary') if scheme=='geometric' else 'residential_factor'
                if f[factor].isna().any() or not f[factor].gt(0).all():raise ValueError(f'Invalid {scheme} factors on frozen sample')
                weight=(f.weight*f[factor]).to_numpy(float);weak=(f.actual/f.baseline).to_numpy(float)
                regular=weak-f.outcome.to_numpy(float) if model.startswith('pair') else np.zeros(len(f))
                cache={}
                def evaluate(k):
                    if k not in cache:cache[k]=estimate(f,weight,weak,regular,k)
                    return cache[k]
                grid=np.linspace(.5,1.5,41);values=np.stack([evaluate(k) for k in grid]);central=evaluate(1.)
                for k,v in zip(grid,values):
                    curves.append(dict(scheme=scheme,model=model,group=group,k=k,lower_pp=v[0],coefficient_pp=v[1],upper_pp=v[2]))
                root_sets={}
                for j,kind in enumerate(('lower_ci_zero','point_zero','upper_ci_zero')):
                    roots=[]
                    for a,b,x,y in zip(grid[:-1],grid[1:],values[:-1,j],values[1:,j]):
                        if x==0:roots.append(a)
                        elif x*y<0:roots.append(brentq(lambda k:evaluate(k)[j],a,b,xtol=1e-9))
                    if values[-1,j]==0:roots.append(grid[-1])
                    root_sets[kind]=roots
                    for root in roots:assert abs(evaluate(root)[j])<1e-5
                def root(kind):
                    rr=root_sets[kind];return min(rr,key=lambda k:abs(k-1)) if rr else np.nan
                k0=root('point_zero');kl=root('lower_ci_zero');ku=root('upper_ci_zero')
                status='negative' if central[2]<0 else 'positive' if central[0]>0 else 'includes_zero'
                kci=(ku if status=='negative' else kl if status=='positive' else min([x for x in (kl,ku) if np.isfinite(x)],key=lambda x:abs(x-1),default=np.nan))
                rows.append(dict(scheme=scheme,model=model,group=group,rows=len(f),k1_lower_pp=central[0],k1_coefficient_pp=central[1],k1_upper_pp=central[2],
                    k1_status=status,k_zero=k0,k_CI=kci,k_CI_meaning='loss_of_significance' if status!='includes_zero' else 'emergence_of_significance',
                    k_lower_CI_zero=kl,k_upper_CI_zero=ku,k_zero_in_primary=.8<=k0<=1.2,k_CI_in_primary=.8<=kci<=1.2,
                    search_min=.5,search_max=1.5,point_root_count=len(root_sets['point_zero']),lower_root_count=len(root_sets['lower_ci_zero']),upper_root_count=len(root_sets['upper_ci_zero'])))
                if model.startswith('pair'):
                    for k in (.8,.9,1.,1.1,1.2):
                        for kr in (.9,1.,1.1):
                            v=estimate(f,weight,weak,regular,k,kr)
                            grid2.append(dict(scheme=scheme,group=group,weak_k=k,regular_k=kr,lower_pp=v[0],coefficient_pp=v[1],upper_pp=v[2]))
                print(scheme,model,group,'k0',k0,'kCI',kci,flush=True)
    write(pd.DataFrame(rows),'capture_thresholds.csv');write(pd.DataFrame(curves),'capture_curves.csv');write(pd.DataFrame(grid2),'capture_regular_codrift.csv')


if __name__=='__main__':main()
