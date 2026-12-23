"""Revision Stage 1: additional analyses on the frozen CEUS data.

Only data/revision_stage1 is written. Stage 1–6 data, figures and fitted-model
manifests are not regenerated. All inference remains conditional on the observed
fare proxies, baseline, monitoring support and model specification.
"""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import xy
from stage3_models import MAIN, ALL, DEPTH, WET, RAIN, INTERRUPT, DELAY, Spec, fit_data, absorb, codes
from stage4_population import EVENTS
from stage4_calibration import target_mass, weights
from stage5_integrated import KEYS, design, coefficient_rows, uncertainty
from stage6_baseline import EventDays, DRAWS, load_panel, city_decomposition

STAGE3 = ROOT/'data/stage3'
STAGE4 = ROOT/'data/stage4'
STAGE5 = ROOT/'data/stage5'
STAGE6 = ROOT/'data/stage6'
DEST = ROOT/'data/revision_stage1'
ADULTS = ('senior_disability', 'fair_fares')
SD = ADULTS[0]
EVENT23 = MAIN[0]
TERMS = (DEPTH, WET, RAIN, INTERRUPT, DELAY)
ROW = ['event_id','station_complex_id','timestamp_local']
FACTOR = {'geometric':'primary','residential':'residential_factor'}


def write(frame, name):
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST/name
    tmp = path.with_suffix(path.suffix+'.part')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(path)


def read(name):
    return pd.read_csv(STAGE6/name)


def calibrations():
    geometric=pd.read_parquet(STAGE5/'common_calibration_weights.parquet')
    residential=pd.read_parquet(STAGE6/'residential_calibration_weights.parquet')
    for x in (geometric,residential):x.station_complex_id=x.station_complex_id.astype(str)
    return geometric.merge(residential[KEYS+['residential_factor','units_factor']],on=KEYS,
                           how='left',validate='one_to_one')


def load_raw():
    raw=pd.concat([pd.read_parquet(STAGE3/'model_panel'/f'{e}.parquet') for e in MAIN],ignore_index=True)
    raw.station_complex_id=raw.station_complex_id.astype(str)
    raw['daytype']=np.where(raw.timestamp_local.dt.dayofweek>=5,'weekend','weekday')
    roster=pd.read_parquet(OUT/'spatial/station_roster.parquet')
    roster.station_complex_id=roster.station_complex_id.astype(str)
    coords=np.floor(xy(roster)/3000).astype(int)
    roster['spatial_cell']=[f'{a}|{b}' for a,b in coords]
    return raw.merge(roster[['event_id','station_complex_id','spatial_cell']],on=ROW[:2],validate='many_to_one')


def frozen_panel(cal):
    return load_panel().merge(cal[KEYS+['residential_factor','units_factor']],on=KEYS,
                              how='left',validate='many_to_one')


def core(raw, spec, group, cal):
    frame=fit_data(raw,spec,group).merge(cal,on=KEYS,validate='many_to_one')
    assert frame.common_support.notna().all()
    return frame[frame.common_support].copy().reset_index(drop=True)


def focus(frame):
    return frame[frame.timestamp_local.dt.normalize().eq(pd.to_datetime(frame.event_id.str[:10]))].copy()


def station_support(raw,cal,group):
    """A, B0 (32 exposure-qualified stations), strict B0 (fare B stations), B."""
    source=raw[raw.event_id.eq(EVENT23)]
    a=focus(core(source,Spec('network_main',local=False,terms=(RAIN,INTERRUPT,DELAY)),group,cal))
    b=focus(core(source,Spec('local_main'),group,cal))
    exposure=focus(source[source.group.eq('regular')&source.phase.eq('shock')].dropna(
        subset=['qc1000_depth_mm','qc1000_wet_minutes','rain_mm_h','interrupt_share_twohour','delay_share_twohour']))
    physical=set(exposure.station_complex_id)
    assert len(physical)==32
    a=a.reset_index(drop=True)
    bkeys=pd.MultiIndex.from_frame(b[ROW]); akeys=pd.MultiIndex.from_frame(a[ROW])
    assert akeys.is_unique and bkeys.is_unique and bkeys.isin(akeys).all()
    a['in_B']=akeys.isin(bkeys)
    a['in_B0']=a.station_complex_id.isin(physical)
    a['in_B0_strict']=a.station_complex_id.isin(b.station_complex_id.unique())
    assert (a.in_B<=a.in_B0_strict).all() and (a.in_B0_strict<=a.in_B0).all()
    return a


def layers(a):
    return {'A':a,'B0':a[a.in_B0],'B0_strict':a[a.in_B0_strict],'B':a[a.in_B]}


def kish(v):
    v=np.asarray(v,float)
    return float(v.sum()**2/(v@v)) if len(v) and (v@v)>0 else np.nan


def cov_ri(z,factor):
    b=z.baseline.to_numpy(float);y=z.actual.to_numpy(float);w=z[factor].to_numpy(float)
    assert len(b)>0 and (b>0).all() and (w>0).all()
    p=b/b.sum();r=y/b
    meanw=p@w;meanr=p@r;meanwr=p@(w*r)
    cov=p@((w-meanw)*(r-meanr))
    change=100*(meanwr/meanw-meanr)
    recon=100*cov/meanw
    np.testing.assert_allclose(change,recon,atol=1e-10)
    return dict(rows=len(z),stations=z.station_complex_id.nunique(),expected_entries=b.sum(),
                raw_ri=meanr,calibrated_ri=meanwr/meanw,mean_weight=meanw,mean_weighted_ratio=meanwr,
                covariance=cov,delta_pp=change,covariance_identity_pp=recon,
                identity_error_pp=change-recon,kish_effective_rows=kish(b*w),
                kish_effective_stations=kish(pd.Series(b*w).groupby(z.station_complex_id.to_numpy()).sum()))


def decomposition(lookup):
    a,b=lookup['A'],lookup['B'];m=lookup['B0'];strict=lookup['B0_strict']
    out=dict(A_delta_pp=a,B0_delta_pp=m,B0_strict_delta_pp=strict,B_delta_pp=b,
             station_selection_pp=m-a,time_coverage_pp=b-m,total_change_pp=b-a,
             strict_station_selection_pp=strict-a,strict_time_coverage_pp=b-strict)
    np.testing.assert_allclose(out['station_selection_pp']+out['time_coverage_pp'],b-a,atol=1e-10)
    np.testing.assert_allclose(out['strict_station_selection_pp']+out['strict_time_coverage_pp'],b-a,atol=1e-10)
    return out


def population(scheme='geometric'):
    p=pd.read_parquet(STAGE4/'acs_station_priors.parquet').query('radius_m == 800')
    if scheme=='residential':
        r=pd.read_parquet(STAGE6/'residential_station_priors.parquet')
        p=pd.concat([p[~p.event_id.isin(r.event_id.unique())],r],ignore_index=True)
    p.station_complex_id=p.station_complex_id.astype(str)
    return p


def day_support(cal,st,group):
    return {dt:cal[(cal.event_id==st.event)&(cal.group==group)&(cal.daytype==dt)]
            .set_index('station_complex_id').reindex(st.ids).common_support.fillna(False).to_numpy(bool)
            for dt in ('weekday','weekend')}


def covariance_analysis(raw,cal):
    points=[]; contrasts=[]; frames={g:station_support(raw,cal,g) for g in ADULTS}
    frozen=read('nested_event_comparison.csv').query('event_id == @EVENT23 and period == "focus_day"')
    for group,frame in frames.items():
        for method in ('primary','acs_only','cms_only','residential_factor','units_factor'):
            values={}
            for layer,z in layers(frame).items():
                result=cov_ri(z,method);values[layer]=result['delta_pp']
                points.append(dict(event_id=EVENT23,group=group,method=method,layer=layer,
                                   expected_share_of_A=result['expected_entries']/frame.baseline.sum(),**result))
            contrasts.append(dict(event_id=EVENT23,group=group,method=method,**decomposition(values)))
            if method=='primary':
                expected=frozen[frozen.group.eq(group)].set_index('layer')
                np.testing.assert_allclose([values['A'],values['B']],expected.loc[['A_network','B_own_monitoring'],'calibration_delta_pp'],atol=1e-9)
                assert len(frame)==expected.loc['A_network','rows'] and frame.in_B.sum()==expected.loc['B_own_monitoring','rows']
    write(pd.DataFrame(points),'covariance_support_levels.csv')
    write(pd.DataFrame(contrasts),'covariance_support_decomposition.csv')
    print('P0 covariance point identities and frozen A/B estimates verified',flush=True)

    # Reuse Stage 6's exact date-draw seed and event ordering; keep original A/B
    # rows while updating all baseline values and spatial factors by complete date.
    p=population();states={event:EventDays(event,p[p.event_id.eq(event)]) for event in ALL}
    residential=population('residential')
    st_res=EventDays(EVENT23,residential[residential.event_id.eq(EVENT23)])
    rng=np.random.default_rng(2718286);out=[];decomp=[];rethreshold=[]
    prior=read('geometric_day_block_ri_draws.csv').query('event_id == @EVENT23 and group == @SD').set_index('draw')
    st_geo=states[EVENT23]
    assert np.array_equal(st_geo.ids,st_res.ids)
    for scheme,st in [('geometric',st_geo),('residential',st_res)]:
        for group,frame in frames.items():
            dt=st.cal.daytype.iloc[st.focus];supp=day_support(cal,st,group)
            original=st.update(frame,st.ref,group,supp,False)
            assert len(original)==len(frame)
            np.testing.assert_allclose(original.baseline,frame.baseline,atol=1e-9)
            np.testing.assert_allclose(original.updated_factor,frame[FACTOR[scheme]],atol=1e-9)
    for draw in range(DRAWS):
        picks={event:st.resample(rng) for event,st in states.items()}
        previous=city_decomposition(st_geo,picks[EVENT23],SD)
        np.testing.assert_allclose(previous['gap_pp'],prior.loc[draw,'gap_pp'],atol=1e-9)
        for scheme,st in [('geometric',st_geo),('residential',st_res)]:
            for group,frame in frames.items():
                sample=st.update(frame,picks[EVENT23],group,day_support(cal,st,group),False)
                values={}
                for layer,z in layers(sample).items():
                    result=cov_ri(z,'updated_factor');values[layer]=result['delta_pp']
                    out.append(dict(draw=draw,scheme=scheme,group=group,layer=layer,
                                    below_original_threshold=int(z.below_original_threshold.sum()),**result))
                decomp.append(dict(draw=draw,scheme=scheme,group=group,
                                   A_positive_B_negative=values['A']>0>values['B'],**decomposition(values)))
                # Separate sensitivity: reimpose the original five-entry cutoff on
                # the retrained baseline, instead of retaining originally eligible rows.
                filtered=sample[sample.baseline.ge(5)];strict={}
                for layer,z in layers(filtered).items():strict[layer]=cov_ri(z,'updated_factor')['delta_pp']
                rethreshold.append(dict(draw=draw,scheme=scheme,group=group,
                    A_rows=len(filtered),B_rows=int(filtered.in_B.sum()),
                    A_positive_B_negative=strict['A']>0>strict['B'],**decomposition(strict)))
        if (draw+1)%50==0:print('P0 covariance date draws',draw+1,flush=True)
    draws=pd.DataFrame(decomp);write(pd.DataFrame(out),'covariance_date_draw_levels.csv');write(draws,'covariance_date_draw_decomposition.csv')
    strict_draws=pd.DataFrame(rethreshold);write(strict_draws,'covariance_date_draw_rethreshold.csv')
    summary=[]
    for (scheme,group),z in draws.groupby(['scheme','group']):
        assert len(z)==DRAWS
        row=dict(scheme=scheme,group=group,draws=len(z),A_positive=int(z.A_delta_pp.gt(0).sum()),
                 B_negative=int(z.B_delta_pp.lt(0).sum()),opposite_sign_draws=int(z.A_positive_B_negative.sum()),
                 opposite_sign_fraction=z.A_positive_B_negative.mean())
        for field in ['A_delta_pp','B0_delta_pp','B0_strict_delta_pp','B_delta_pp','station_selection_pp','time_coverage_pp','total_change_pp']:
            for label,q in [('q025',.025),('median',.5),('q975',.975)]:row[f'{field}_{label}']=z[field].quantile(q)
        summary.append(row)
    write(pd.DataFrame(summary),'covariance_date_draw_summary.csv')
    strict_summary=strict_draws.groupby(['scheme','group'],as_index=False).agg(
        draws=('draw','size'),opposite_sign_draws=('A_positive_B_negative','sum'),
        opposite_sign_fraction=('A_positive_B_negative','mean'),A_min_rows=('A_rows','min'),B_min_rows=('B_rows','min'),
        A_delta_min_pp=('A_delta_pp','min'),A_delta_max_pp=('A_delta_pp','max'),
        B_delta_min_pp=('B_delta_pp','min'),B_delta_max_pp=('B_delta_pp','max'))
    write(strict_summary,'covariance_date_draw_rethreshold_summary.csv')


def weight_input(pop,cms,stored,cal,event,group,daytype,alpha,gamma):
    table=cal[(cal.event_id==event)&(cal.group==group)&(cal.daytype==daytype)].sort_values('station_complex_id')
    ids=table.station_complex_id.to_numpy();support=table.common_support.to_numpy(bool)
    normal=stored[(stored.event_id==event)&(stored.group==group)&(stored.daytype==daytype)].set_index('station_complex_id').reindex(ids)
    base=normal.normal_daily_fare.to_numpy(float);comp=normal.normal_daily_comparator.to_numpy(float)
    np.testing.assert_allclose(base,table.normal_daily_fare,atol=1e-9)
    residence=pop[pop.event_id.eq(event)].set_index('station_complex_id').reindex(ids)
    zones=residence.cms_zone.to_numpy(str);num=residence[f'{group}_mass'];den=residence[f'{group}_universe']
    mean_num=num.groupby(residence.cms_zone).sum();mean_den=den.groupby(residence.cms_zone).sum()
    zone_prior=residence.cms_zone.map(mean_num/mean_den).fillna(0).to_numpy(float)
    p=(num.to_numpy(float)+alpha*zone_prior)/(den.to_numpy(float)+alpha)
    wave=EVENTS[event][1];profiles=cms.loc[[f'{wave}|linked|{daytype}|{group}|{zone}' for zone in zones]]
    city=cms.loc[f'{wave}|linked|{daytype}|{group}|CITY','raw_share']
    n=profiles.household_kish.to_numpy(float);raw=profiles.raw_share.fillna(0).to_numpy(float)
    q=(n*raw+gamma*city)/(n+gamma)
    if alpha==200 and gamma==30:
        np.testing.assert_allclose(p,residence[f'{group}_smoothed_share'].fillna(0),atol=1e-10)
        np.testing.assert_allclose(q,profiles.smoothed_share,atol=1e-10)
    return table,base,comp,p,q,zones,support


def diagnostics_weights(w,untrimmed,base,support):
    v=w[support];v0=untrimmed[support];b=base[support];n=len(v)
    assert n>0 and (v>0).all()
    row=dict(eligible_stations=n,kish_factor_ess=kish(v),kish_factor_ess_fraction=kish(v)/n,
             kish_baseline_station_mass=kish(b),kish_calibrated_station_mass=kish(b*v),
             cap_low_count=int(np.isclose(v,.2).sum()),cap_high_count=int(np.isclose(v,5).sum()),
             truncated_count=int((~np.isclose(v,v0,atol=1e-12,rtol=1e-12)).sum()))
    row['cap_fraction']=(row['cap_low_count']+row['cap_high_count'])/n
    row['truncated_fraction']=row['truncated_count']/n
    for label,q in [('min',0),('p01',.01),('p05',.05),('p25',.25),('median',.5),('p75',.75),('p95',.95),('p99',.99),('max',1)]:
        row[f'weight_{label}']=np.quantile(v,q)
    row['untrimmed_min']=v0.min();row['untrimmed_max']=v0.max()
    return row


def weight_analysis(raw,cal):
    pop=population();cms=pd.read_csv(STAGE4/'cms_subway_priors.csv').set_index('profile_id')
    stored=pd.read_parquet(STAGE4/'station_calibration_weights.parquet');stored.station_complex_id=stored.station_complex_id.astype(str)
    audits=[];prior_rows=[];prior_levels=[];station_rows=[]
    frames={group:station_support(raw,cal,group) for group in ADULTS}
    for event,group,dt in product(ALL,ADULTS,('weekday','weekend')):
        t,b,a,p,q,z,support=weight_input(pop,cms,stored,cal,event,group,dt,200,30)
        for method,source in [('acs_only','acs'),('cms_only','cms'),('primary','hybrid')]:
            w,un=weights(target_mass(a,p,q,z,source),b,support,True)
            np.testing.assert_allclose(w,t[method],atol=1e-9)
            audits.append(dict(event_id=event,group=group,daytype=dt,method=method,**diagnostics_weights(w,un,b,support)))
            if event==EVENT23 and dt=='weekday':
                station_rows.append(pd.DataFrame(dict(group=group,method=method,station_complex_id=t.station_complex_id,
                    common_support=support,normal_daily_fare=b,weight=w,untrimmed_weight=un)))
    for group,alpha,gamma in product(ADULTS,(100,200,400),(15,30,60)):
        t,b,a,p,q,z,support=weight_input(pop,cms,stored,cal,EVENT23,group,'weekday',alpha,gamma)
        w,un=weights(target_mass(a,p,q,z,'hybrid'),b,support,True)
        if alpha==200 and gamma==30:np.testing.assert_allclose(w,t.primary,atol=1e-9)
        frame=frames[group].copy();frame['candidate']=frame.station_complex_id.map(pd.Series(w,index=t.station_complex_id))
        assert frame.candidate.gt(0).all()
        profile=diagnostics_weights(w,un,b,support)
        values={}
        for layer,part in layers(frame).items():
            result=cov_ri(part,'candidate');values[layer]=result['delta_pp']
            prior_levels.append(dict(group=group,acs_pseudocount=alpha,cms_pseudocount=gamma,layer=layer,**result))
        prior_rows.append(dict(group=group,acs_pseudocount=alpha,cms_pseudocount=gamma,
                               A_positive_B_negative=values['A']>0>values['B'],**profile,**decomposition(values)))
    write(pd.DataFrame(audits),'weight_diagnostics.csv')
    write(pd.concat(station_rows,ignore_index=True),'weight_distribution_2023_weekday.csv')
    write(pd.DataFrame(prior_rows),'prior_sensitivity.csv');write(pd.DataFrame(prior_levels),'prior_support_levels.csv')
    print('P0 ACS/CMS/joint weight factors reproduced; all 3×3 shrinkage scenarios estimated',flush=True)


def fit_slope(frame,factor,terms=TERMS,term=WET):
    if len(frame)<50 or frame.station_complex_id.nunique()<5:return None,None
    weight=(frame.weight*frame[factor]).to_numpy(float)
    result=design(frame,terms,weight)
    if result is None or term not in result['terms']:return None,result
    coef=next(row for row in coefficient_rows(result,{}) if row['term']==term)
    return coef,result


def fit_summary(frame,factor,terms=TERMS,term=WET):
    coef,fit=fit_slope(frame,factor,terms,term)
    result=dict(rows=len(frame),stations=frame.station_complex_id.nunique(),
                positive_wet_rows=int(frame[term].gt(0).sum()),
                weight_ess=kish(frame.weight*frame[factor]),
                status='fit' if coef is not None else 'not_estimable')
    if coef is not None:result.update(coef,within_r2=fit['r2'],rank=fit['rank'])
    return result


def window_analysis(panel,cal):
    source=panel[(panel.model=='pair_local_main')&panel.group.eq(SD)].copy().reset_index(drop=True)
    points=[];matched=[];sums=[]
    for scheme in FACTOR:
        factor=FACTOR[scheme];p=population(scheme)
        states={e:EventDays(e,p[p.event_id.eq(e)]) for e in MAIN}
        original=source.copy();focal=focus(original)
        full=fit_summary(original,factor);unrestricted=fit_summary(focal,factor)
        existing=read('residential_coefficients.csv').query('model == "pair_local_main" and group == @SD and event_scope == "pooled" and method == @factor and term == @WET').iloc[0]
        np.testing.assert_allclose([full['coefficient_pp'],full['station_ci_lower_pp'],full['station_ci_upper_pp']],
                                    existing[['coefficient_pp','station_ci_lower_pp','station_ci_upper_pp']].to_numpy(float),atol=1e-9)
        for label,row in [('full_shock',full),('focal_day_all_eligible',unrestricted)]:points.append(dict(scheme=scheme,step=label,**row))
        menus=[]
        for e in MAIN:
            st=states[e];sample=focal[focal.event_id.eq(e)];support=day_support(cal,st,SD)
            dates=st.ref[st.cal.weekday.to_numpy()[st.ref]==st.cal.weekday.iloc[st.focus]]
            assert len(dates)==4
            menu=[]
            for target in dates:
                pseudo=st.update(sample,st.ref,SD,support,True,target)
                actual=st.update(sample.loc[pseudo.index],st.ref,SD,support,True)
                np.testing.assert_allclose(actual.updated_factor,actual[factor],atol=1e-9)
                menu.append((str(st.days[target].date()),actual))
            menus.append(menu)
        old=read(f'{scheme}_pooled_weekday_placebo_exposure.csv').query('model == "pair_local_main" and group == @SD').set_index(['placebo_date_2023','placebo_date_2025'])
        rows=[]
        for first,second in product(*menus):
            z=pd.concat([first[1],second[1]],ignore_index=True)
            fit=fit_summary(z,'updated_factor');assert fit['status']=='fit'
            expected=old.loc[(first[0],second[0])]
            np.testing.assert_allclose(fit['coefficient_pp'],expected.matched_actual_coefficient_pp,atol=1e-8)
            assert len(z)==expected.rows
            rows.append(dict(scheme=scheme,step='focal_day_placebo_matched',placebo_date_2023=first[0],placebo_date_2025=second[0],
                             rows_removed_from_focal=len(focal)-len(z),
                             window_change_pp=unrestricted['coefficient_pp']-full['coefficient_pp'],
                             matching_change_pp=fit['coefficient_pp']-unrestricted['coefficient_pp'],**fit))
        matched.extend(rows);v=pd.DataFrame(rows)
        for label,data in [('full_shock',pd.DataFrame([full])),('focal_day_all_eligible',pd.DataFrame([unrestricted])),('focal_day_placebo_matched',v)]:
            sums.append(dict(scheme=scheme,step=label,estimates=len(data),rows_min=data.rows.min(),rows_max=data.rows.max(),
                coefficient_min_pp=data.coefficient_pp.min(),coefficient_median_pp=data.coefficient_pp.median(),coefficient_max_pp=data.coefficient_pp.max(),
                station_ci_lower_min_pp=data.station_ci_lower_pp.min(),station_ci_lower_max_pp=data.station_ci_lower_pp.max(),
                station_ci_upper_min_pp=data.station_ci_upper_pp.min(),station_ci_upper_max_pp=data.station_ci_upper_pp.max()))
        print('P0 window contrast',scheme,full['coefficient_pp'],unrestricted['coefficient_pp'],v.coefficient_pp.min(),v.coefficient_pp.max(),flush=True)
    write(pd.DataFrame(points),'window_full_and_focal.csv');write(pd.DataFrame(matched),'window_matched_focal_details.csv');write(pd.DataFrame(sums),'window_three_step_summary.csv')


def sensor_panel():
    cols=ROW+['qc1000_sensor_id','qc1000_valid_minutes','qc1000_raw_peak_mm','qc1000_depth_mm','qc1000_wet_minutes']
    f=pd.concat([pd.read_parquet(STAGE3/'station_hourly'/f'{e}.parquet',columns=cols) for e in MAIN],ignore_index=True)
    f.station_complex_id=f.station_complex_id.astype(str)
    assert not f.duplicated(ROW).any()
    return f


def weighted_corr(x,y,w):
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float)
    x=x-np.average(x,weights=w);y=y-np.average(y,weights=w)
    den=np.sqrt((w@(x*x))*(w@(y*y)))
    return float(w@(x*y)/den) if den>0 else np.nan


def cluster_diagnostics(z,factor,fit):
    weight=z.weight*z[factor];positive=z[WET].gt(0)
    units={'station':z.station_complex_id,'event_station':z.event_id+'|'+z.station_complex_id,
           'sensor':z.qc1000_sensor_id,'event_sensor':z.event_id+'|'+z.qc1000_sensor_id,
           'event_hour':z.event_id+'|'+z.timestamp_local.astype(str),
           'event_3hour':z.event_id+'|'+z.timestamp_local.dt.floor('3h').astype(str),'spatial_3km':z.spatial_cell}
    rows=[]
    for name,identifier in units.items():
        weights_all=weight.groupby(identifier).sum()
        weights_wet=weight[positive].groupby(identifier[positive]).sum()
        row=dict(cluster_unit=name,all_clusters=len(weights_all),positive_wet_clusters=len(weights_wet),
                 kish_effective_clusters=kish(weights_all),kish_effective_wet_clusters=kish(weights_wet),
                 largest_weight_fraction=weights_all.max()/weights_all.sum(),
                 largest_wet_weight_fraction=weights_wet.max()/weights_wet.sum() if len(weights_wet) else np.nan)
        if name=='station':
            influence=fit['influence']['station'][:,fit['terms'].index(WET)]
            row['station_score_variance_ess']=kish(influence**2)
        rows.append(row)
    return rows


def local_robustness(panel):
    local=panel[panel.model.isin(['local_main','pair_local_main'])&panel.group.isin(ADULTS)].merge(sensor_panel(),on=ROW,validate='many_to_one')
    assert local.qc1000_sensor_id.notna().all()
    np.testing.assert_allclose(local[WET]*60,local.qc1000_wet_minutes)
    np.testing.assert_allclose(local[DEPTH]*100,local.qc1000_depth_mm)
    diagnostics=[];clusters=[];loo=[];summary=[];sensor_support=[]
    recorded=read('residential_coefficients.csv').query('event_scope == "pooled" and term == @WET')
    for model,group,scheme in product(('local_main','pair_local_main'),ADULTS,FACTOR):
        factor=FACTOR[scheme];z=local[(local.model==model)&local.group.eq(group)].copy().reset_index(drop=True)
        main,fit=fit_slope(z,factor);assert main is not None
        old=recorded[(recorded.model==model)&recorded.group.eq(group)&recorded.method.eq(factor)].iloc[0]
        np.testing.assert_allclose(main['coefficient_pp'],old.coefficient_pp,atol=1e-9)
        meta=dict(model=model,group=group,scheme=scheme)
        for scope,part in [('pooled',z),*((ev,z[z.event_id.eq(ev)]) for ev in MAIN)]:
            w=(part.weight*part[factor]).to_numpy(float)
            a=codes(part.event_id+'|'+part.station_complex_id);b=codes(part.event_id+'|'+part.timestamp_local.astype(str))
            residual,iterations,error=absorb(part[[DEPTH,WET]].to_numpy(float),w,[a,b])
            wet=part[part[WET].gt(0)];coef=fit_summary(part,factor)
            diagnostics.append(dict(**meta,event_scope=scope,positive_wet_sensor_ids=wet.qc1000_sensor_id.nunique(),
                positive_wet_event_sensor_pairs=wet[['event_id','qc1000_sensor_id']].drop_duplicates().shape[0],
                positive_wet_stations=wet.station_complex_id.nunique(),all_sensor_ids=part.qc1000_sensor_id.nunique(),
                raw_weighted_depth_wet_corr=weighted_corr(part[DEPTH],part[WET],w),
                fe_residual_weighted_depth_wet_corr=weighted_corr(residual[:,0],residual[:,1],w),
                fe_residual_unweighted_depth_wet_corr=weighted_corr(residual[:,0],residual[:,1],np.ones(len(w))),
                depth_within_weighted_sd=np.sqrt(np.average(residual[:,0]**2,weights=w)),
                wet_within_weighted_sd=np.sqrt(np.average(residual[:,1]**2,weights=w)),
                absorption_iterations=iterations,absorption_residual=error,**coef))
        clusters.extend(dict(**meta,**row) for row in cluster_diagnostics(z,factor,fit))
        # Remove all rows assigned to the sensor ID, across both events, including
        # QC-zero rows. Keep the originally selected nearest/maximum sensor for other rows.
        values=[]
        weight=z.weight*z[factor];wet=z[WET].gt(0);wet_weight=weight.where(wet,0)
        for sensor in sorted(z.qc1000_sensor_id.unique()):
            removed=z.qc1000_sensor_id.eq(sensor);part=z[~removed].copy()
            result=fit_summary(part,factor)
            row=dict(**meta,deleted_sensor=sensor,removed_rows=int(removed.sum()),
                     removed_positive_wet_rows=int((removed&z[WET].gt(0)).sum()),
                     removed_weight_fraction=weight[removed].sum()/weight.sum(),
                     removed_wet_weight_fraction=wet_weight[removed].sum()/wet_weight.sum(),
                     events_removed_from='|'.join(sorted(z.loc[removed,'event_id'].unique())),**result)
            if result['status']=='fit':
                row['delta_from_full_pp']=result['coefficient_pp']-main['coefficient_pp']
                row['point_sign_preserved']=np.sign(result['coefficient_pp'])==np.sign(main['coefficient_pp'])
                row['conditional_ci_status']='negative' if result['station_ci_upper_pp']<0 else 'positive' if result['station_ci_lower_pp']>0 else 'includes_zero'
            values.append(row)
            sensor_support.append(dict(**meta,sensor_id=sensor,rows=int(removed.sum()),
                positive_wet_rows=int((removed&wet).sum()),weight_mass=weight[removed].sum(),
                wet_weight_mass=wet_weight[removed].sum(),wet_weight_fraction=wet_weight[removed].sum()/wet_weight.sum()))
        loo.extend(values);v=pd.DataFrame(values);ok=v[v.status.eq('fit')]
        wet_only=ok[ok.removed_positive_wet_rows.gt(0)]
        summary.append(dict(**meta,full_coefficient_pp=main['coefficient_pp'],full_station_ci_lower_pp=main['station_ci_lower_pp'],
            full_station_ci_upper_pp=main['station_ci_upper_pp'],deletions=len(v),estimable=len(ok),
            point_min_pp=ok.coefficient_pp.min(),point_max_pp=ok.coefficient_pp.max(),
            max_abs_change_pp=ok.delta_from_full_pp.abs().max(),sign_preserved=int(ok.point_sign_preserved.sum()),
            negative_ci=int(ok.conditional_ci_status.eq('negative').sum()),positive_ci=int(ok.conditional_ci_status.eq('positive').sum()),
            zero_containing_ci=int(ok.conditional_ci_status.eq('includes_zero').sum()),
            most_influential_sensor=ok.loc[ok.delta_from_full_pp.abs().idxmax(),'deleted_sensor'],
            wet_sensor_deletions=len(wet_only),wet_sensor_sign_preserved=int(wet_only.point_sign_preserved.sum()),
            wet_sensor_negative_ci=int(wet_only.conditional_ci_status.eq('negative').sum()),
            wet_sensor_positive_ci=int(wet_only.conditional_ci_status.eq('positive').sum()),
            wet_sensor_zero_containing_ci=int(wet_only.conditional_ci_status.eq('includes_zero').sum()),
            wet_sensor_point_min_pp=wet_only.coefficient_pp.min(),wet_sensor_point_max_pp=wet_only.coefficient_pp.max()))
        print('P1 local sensor deletion',model,group,scheme,len(v),flush=True)
    write(pd.DataFrame(diagnostics),'local_model_diagnostics.csv');write(pd.DataFrame(clusters),'local_cluster_support.csv')
    write(pd.DataFrame(loo),'local_sensor_deletion.csv');write(pd.DataFrame(summary),'local_sensor_deletion_summary.csv')
    write(pd.DataFrame(sensor_support),'local_sensor_contributions.csv')


def capture_estimate(z,weight,weak,regular,k,shape='linear',kr=1.0):
    wet=z[WET].clip(0,1).to_numpy(float)
    x=wet if shape=='linear' else np.sqrt(wet)
    sample=z.copy();sample['outcome']=weak/(1+(k-1)*x)-regular/(1+(kr-1)*x)
    fit=design(sample,TERMS,weight);j=fit['terms'].index(WET)
    b=100*fit['beta'][j];se,c=uncertainty(fit['influence'])['station'];half=100*se[j]*c
    return np.array([b-half,b,b+half])


def roots_for_curve(evaluate):
    grid=np.linspace(.5,1.5,41);values=np.stack([evaluate(k) for k in grid]);central=evaluate(1.)
    root_sets=[]
    for j in range(3):
        roots=[]
        for a,b,x,y in zip(grid[:-1],grid[1:],values[:-1,j],values[1:,j]):
            if x==0:roots.append(a)
            elif x*y<0:roots.append(brentq(lambda k:evaluate(k)[j],a,b,xtol=1e-9))
        if values[-1,j]==0:roots.append(grid[-1])
        for root in roots:assert abs(evaluate(root)[j])<1e-5
        root_sets.append(roots)
    lower,point,upper=[min(rr,key=lambda k:abs(k-1),default=np.nan) for rr in root_sets]
    status='negative' if central[2]<0 else 'positive' if central[0]>0 else 'includes_zero'
    ci=upper if status=='negative' else lower if status=='positive' else min([v for v in (lower,upper) if np.isfinite(v)],key=lambda k:abs(k-1),default=np.nan)
    return grid,values,dict(k1_lower_pp=central[0],k1_coefficient_pp=central[1],k1_upper_pp=central[2],k1_status=status,
        k_zero=point,k_CI=ci,k_lower_CI_zero=lower,k_upper_CI_zero=upper,
        k_CI_meaning='loss_of_significance' if status!='includes_zero' else 'emergence_of_significance',
        k_zero_in_primary=.8<=point<=1.2,k_CI_in_primary=.8<=ci<=1.2,
        lower_root_count=len(root_sets[0]),point_root_count=len(root_sets[1]),upper_root_count=len(root_sets[2]))


def status_rows(frame):
    z=frame.copy();z['point_sign']=np.where(z.coefficient_pp>0,'positive',np.where(z.coefficient_pp<0,'negative','zero'))
    z['conditional_ci_status']=np.where(z.lower_pp>0,'positive',np.where(z.upper_pp<0,'negative','includes_zero'))
    return z


def capture_analysis(panel):
    old=read('capture_thresholds.csv');out=[];curves=[];grid2=[]
    old_codrift=read('capture_regular_codrift.csv').query('group in @ADULTS')
    for model,group,scheme in product(('local_main','pair_local_main'),ADULTS,FACTOR):
        factor=FACTOR[scheme];z=panel[(panel.model==model)&panel.group.eq(group)].copy().reset_index(drop=True)
        assert z[factor].gt(0).all()
        weight=(z.weight*z[factor]).to_numpy(float);weak=(z.actual/z.baseline).to_numpy(float)
        regular=weak-z.outcome.to_numpy(float) if model.startswith('pair') else np.zeros(len(z))
        meta=dict(model=model,group=group,scheme=scheme,rows=len(z))
        cache={}
        def evaluate(k):
            if k not in cache:cache[k]=capture_estimate(z,weight,weak,regular,k,'sqrt')
            return cache[k]
        grid,values,result=roots_for_curve(evaluate)
        old_row=old[(old.scheme==scheme)&(old.model==model)&old.group.eq(group)].iloc[0]
        fields=['k1_lower_pp','k1_coefficient_pp','k1_upper_pp']
        np.testing.assert_allclose([result[key] for key in fields],old_row[fields].to_numpy(float),atol=1e-9)
        for key in ('k_zero','k_CI','k_lower_CI_zero','k_upper_CI_zero'):
            result[f'linear_{key}']=old_row[key]
            result[f'sqrt_minus_linear_{key}']=result[key]-old_row[key]
        out.append(dict(**meta,capture_shape='sqrt',**result))
        for k,v in zip(grid,values):curves.append(dict(**meta,shape='sqrt',k=k,lower_pp=v[0],coefficient_pp=v[1],upper_pp=v[2]))
        # Add dense co-drift grid inside the existing scenario domain. At fixed
        # weights/design, paired estimates and cluster influence vectors are linear
        # in the outcome, including cross-fare covariance when differenced.
        if model.startswith('pair'):
            kgrid=np.round(np.linspace(.8,1.2,41),2);rgrid=np.round(np.linspace(.9,1.1,21),2)
            wet=z[WET].clip(0,1).to_numpy(float)
            def influence_for(values,k):
                f=z.copy();f['outcome']=values/(1+(k-1)*wet)
                fit=design(f,TERMS,weight);j=fit['terms'].index(WET)
                return fit['beta'][j],fit['influence']['station'][:,j],uncertainty(fit['influence'])['station'][1]
            gfits={k:influence_for(weak,k) for k in kgrid};rfits={k:influence_for(regular,k) for k in rgrid}
            existing=old_codrift[(old_codrift.scheme==scheme)&old_codrift.group.eq(group)]
            for kg,kr in product(kgrid,rgrid):
                a,ia,c=gfits[kg];b,ib,cr=rfits[kr];assert c==cr
                beta=100*(a-b);half=100*c*np.linalg.norm(ia-ib)
                grid2.append(dict(scheme=scheme,group=group,weak_k=kg,regular_k=kr,lower_pp=beta-half,coefficient_pp=beta,upper_pp=beta+half))
            dense=pd.DataFrame(grid2).query('scheme == @scheme and group == @group')
            check=existing.merge(dense,on=['scheme','group','weak_k','regular_k'],suffixes=('_old','_new'),validate='one_to_one')
            assert len(check)==len(existing)
            for field in ('lower_pp','coefficient_pp','upper_pp'):
                np.testing.assert_allclose(check[f'{field}_old'],check[f'{field}_new'],atol=1e-8)
        print('P1 nonlinear capture',scheme,model,group,result['k_zero'],result['k_CI'],flush=True)
    write(pd.DataFrame(out),'capture_nonlinear_thresholds.csv');write(pd.DataFrame(curves),'capture_nonlinear_curves.csv')
    classified=status_rows(old_codrift);dense=status_rows(pd.DataFrame(grid2))
    write(classified,'capture_codrift_existing_classified.csv');write(dense,'capture_codrift_dense_grid.csv')
    summaries=[]
    for label,frame in [('original_grid',classified),('dense_grid',dense)]:
        for (scheme,group),z in frame.groupby(['scheme','group']):
            for scope,sub in [('all',z),('regular_fixed',z[np.isclose(z.regular_k,1)]),('equal_codrift',z[np.isclose(z.regular_k,z.weak_k)])]:
                summaries.append(dict(grid=label,scheme=scheme,group=group,scope=scope,n=len(sub),
                    coefficient_min_pp=sub.coefficient_pp.min(),coefficient_max_pp=sub.coefficient_pp.max(),
                    negative_points=int(sub.point_sign.eq('negative').sum()),positive_points=int(sub.point_sign.eq('positive').sum()),
                    negative_ci=int(sub.conditional_ci_status.eq('negative').sum()),positive_ci=int(sub.conditional_ci_status.eq('positive').sum()),
                    zero_containing_ci=int(sub.conditional_ci_status.eq('includes_zero').sum())))
    write(pd.DataFrame(summaries),'capture_codrift_summary.csv')


def exposure_analysis(raw,cal):
    # Strict one-hour lag, linked by exact local timestamp rather than shifting
    # a possibly incomplete sequence or carrying values across event boundaries.
    lag=sensor_panel()[ROW+['qc1000_depth_mm','qc1000_wet_minutes']].copy()
    lag.timestamp_local+=pd.Timedelta(hours=1)
    lag=lag.rename(columns={'qc1000_depth_mm':'qc1000_lag1_depth_mm','qc1000_wet_minutes':'qc1000_lag1_wet_minutes'})
    raw=raw.merge(lag,on=ROW,how='left',validate='many_to_one')
    rows=[];overlaps=[]
    definitions=[('primary_max_30min','qc1000',TERMS,WET),('nearest_30min','qc1000_nearest',TERMS,WET),
                 ('max_45min','qc1000_strict',TERMS,WET),('strict_qc_zero_raw_le10mm','qc1000_drystrict',TERMS,WET),
                 ('previous_hour_depth_wet','qc1000_lag1',TERMS,WET),
                 ('trailing_3h_accumulated_wet','qc1000',(DEPTH,'trailing_wet_hours',RAIN,INTERRUPT,DELAY),'trailing_wet_hours'),
                 ('max_30min_without_rain_control','qc1000',(DEPTH,WET,INTERRUPT,DELAY),WET)]
    for model,group in product(('local_main','pair_local_main'),ADULTS):
        paired=model.startswith('pair');main=core(raw,Spec('primary',paired=paired),group,cal)
        main_keys=pd.MultiIndex.from_frame(main[ROW]);assert main_keys.is_unique
        for label,exposure,terms,term in definitions:
            if label=='max_30min_without_rain_control':alt=main.copy() # keep rainfall eligibility fixed
            else:alt=core(raw,Spec(label,exposure=exposure,terms=terms,paired=paired),group,cal)
            keys=pd.MultiIndex.from_frame(alt[ROW]);assert keys.is_unique
            common=main_keys.intersection(keys)
            main_common=main.loc[main_keys.isin(common)].copy();alt_common=alt.loc[keys.isin(common)].copy()
            assert len(main_common)==len(alt_common)==len(common)
            for scheme,factor in FACTOR.items():
                for support,part,terms_used,term_used in [('own_eligible',alt,terms,term),
                    ('alternate_on_common_rows',alt_common,terms,term),('primary_on_common_rows',main_common,TERMS,WET)]:
                    result=fit_summary(part,factor,terms_used,term_used)
                    rows.append(dict(model=model,group=group,scheme=scheme,specification=label,support=support,
                        primary_rows=len(main),alternate_rows=len(alt),common_rows=len(common),
                        term_units='per 60 accumulated wet minutes in trailing 3 h' if term_used=='trailing_wet_hours' else 'per 60 wet minutes',**result))
            overlaps.append(dict(model=model,group=group,specification=label,primary_rows=len(main),alternate_rows=len(alt),
                                 common_rows=len(common),primary_only=len(main)-len(common),alternate_only=len(alt)-len(common)))
        print('P1 comparable exposure definitions',model,group,flush=True)
    write(pd.DataFrame(rows),'exposure_sensitivity.csv');write(pd.DataFrame(overlaps),'exposure_support_overlap.csv')
    # Document empirical coverage of the upstream QC and additional local acceptance rules.
    audit=[]
    for ev in MAIN:
        hours=raw[(raw.event_id==ev)&raw.phase.eq('shock')].timestamp_local.unique()
        sensors=pd.read_parquet(STAGE3/'sensor_hourly'/f'{ev}.parquet')
        sensors=sensors[sensors.timestamp_local.isin(hours)]
        valid=sensors.valid_minutes.ge(30);positive=sensors.qc_present;qualified=sensors.qualified30
        audit.append(dict(event_id=ev,sensor_hours=len(sensors),valid30=int(valid.sum()),qualified30=int(qualified.sum()),
            qualified45=int(sensors.qualified45.sum()),qualified_positive=int((qualified&positive).sum()),
            unvalidated_peak_ge101_6_excluded=int((valid&sensors.unvalidated_minor).sum()),
            qualified_zero=int((qualified&~positive).sum()),qualified_zero_raw_above10=int((qualified&~positive&sensors.raw_peak_mm.gt(10)).sum()),
            qualified_zero_raw_0_to10=int((qualified&~positive&sensors.raw_peak_mm.le(10)).sum())))
    write(pd.DataFrame(audit),'exposure_qc_sensor_hour_audit.csv')


def verify_frozen():
    summary={}
    for manifest in (STAGE5/'integrated_manifest.json',STAGE6/'stage6_manifest.json'):
        m=json.loads(manifest.read_text(encoding='utf-8'))
        for name,digest in m['outputs'].items():
            assert sha256(manifest.parent/name)==digest,f'Frozen output mismatch: {name}'
        summary[manifest.name]=len(m['outputs'])
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--part',choices=['all','covariance','weights','window','local','capture','exposure'],default='all')
    args=parser.parse_args();check=verify_frozen();cal=calibrations()
    selected=['covariance','weights','window','local','capture','exposure'] if args.part=='all' else [args.part]
    raw=load_raw() if any(x in selected for x in ('covariance','weights','exposure')) else None
    panel=frozen_panel(cal) if any(x in selected for x in ('window','local','capture')) else None
    for part in selected:
        print('START',part,flush=True)
        if part=='covariance':covariance_analysis(raw,cal)
        elif part=='weights':weight_analysis(raw,cal)
        elif part=='window':window_analysis(panel,cal)
        elif part=='local':local_robustness(panel)
        elif part=='capture':capture_analysis(panel)
        elif part=='exposure':exposure_analysis(raw,cal)
        print('COMPLETE',part,flush=True)
    assert verify_frozen()==check
    inputs=[STAGE5/'integrated_manifest.json',STAGE6/'stage6_manifest.json',STAGE4/'acs_station_priors.parquet',
            STAGE4/'station_calibration_weights.parquet',STAGE4/'cms_subway_priors.csv',ROOT/'data/stage2/reference_calendar.csv',
            OUT/'spatial/station_roster.parquet', STAGE3/'exposure_manifest.json',
            ROOT/'data/s41597-026-08642-w_reference.pdf',Path(__file__)]
    for e in MAIN:inputs.extend([STAGE3/'model_panel'/f'{e}.parquet',STAGE3/'station_hourly'/f'{e}.parquet',STAGE3/'sensor_hourly'/f'{e}.parquet'])
    for e in ALL:inputs.append(ROOT/'data/stage2/hourly_panel'/f'{e}.parquet')
    write_json(DEST/'revision_stage1_manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),frozen_output_checks=check,
        inputs={str(p.relative_to(ROOT)):sha256(p) for p in inputs},
        outputs={p.name:sha256(p) for p in sorted(DEST.glob('*.csv'))},
        notes='Analyses conditional on the observed proxies; frozen analysis outputs are preserved.'))
    print('Verified all frozen stage 5 and 6 outputs:',check,flush=True)


if __name__=='__main__':main()
