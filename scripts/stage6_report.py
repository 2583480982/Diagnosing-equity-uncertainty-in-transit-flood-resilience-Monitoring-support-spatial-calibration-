"""Publication-ready summaries and a verifiable stage-six result manifest."""
from datetime import datetime, timezone
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage1_download import ROOT, OUT, sha256, write_json
from stage3_models import MAIN, ALL, WET
from stage6_contrasts import DEST, write

ADULTS=('senior_disability','fair_fares')
LABELS={'senior_disability':'Senior/disability','fair_fares':'Fair Fares','student':'Student'}
EVENTS={ev:ev[:10] for ev in ALL}
COLORS=['#316c8e','#d58b41','#7d8b88','#b39a97']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight','axes.titleweight':'bold'})


def read(name):return pd.read_csv(DEST/name)


def save(fig,name):
    path=DEST/'figures';path.mkdir(exist_ok=True)
    for ext in ('png','pdf'):fig.savefig(path/f'{name}.{ext}',dpi=300)
    plt.close(fig)


def summarize():
    boot=[];rivals=[];placebo=[]
    for scheme in ('geometric','residential'):
        sfile=DEST/f'{scheme}_day_block_slope_draws.csv'
        if not sfile.exists():continue
        s=read(sfile.name);d=read(f'{scheme}_day_block_ri_draws.csv');p=read(f'{scheme}_normal_day_placebo_ri.csv')
        for (model,group),z in s.groupby(['model','group']):
            for field in ('coefficient_pp','k_zero'):
                v=z[field].dropna();q=v.quantile([.025,.5,.975])
                boot.append(dict(scheme=scheme,model=model,group=group,statistic=field,draws=len(z),finite_draws=len(v),p025=q.loc[.025],median=q.loc[.5],p975=q.loc[.975], min_rows=z.rows.min(),max_rows=z.rows.max(),original_rows=z.original_rows.iloc[0]))
        for (event,group),z in d.groupby(['event_id','group']):
            for field in ('weak_ri','regular_ri','gap_pp','calibrated_weak_ri'):
                v=z[field].replace([np.inf,-np.inf],np.nan).dropna();q=v.quantile([.025,.5,.975])
                rivals.append(dict(scheme=scheme,event_id=event,group=group,statistic=field,draws=len(z),finite_draws=len(v),p025=q.loc[.025],median=q.loc[.5],p975=q.loc[.975]))
        for (event,group),z in p.groupby(['event_id','group']):
            actual=z[z.actual_event];control=z[~z.actual_event];exact=control[control.same_weekday]
            for label,x in [('all_qualified_normal_days',control),('same_weekday',exact)]:
                vals=x.gap_pp.replace([np.inf,-np.inf],np.nan).dropna()
                a=actual.gap_pp.iloc[0] if len(actual) else np.nan
                placebo.append(dict(scheme=scheme,event_id=event,group=group,reference=label,n=len(vals),actual_gap_pp=a,
                    normal_min_pp=vals.min(),normal_median_pp=vals.median(),normal_max_pp=vals.max(),
                    actual_outside_normal_range=bool(len(vals) and (a<vals.min() or a>vals.max()))))
    write(pd.DataFrame(boot),'day_block_slope_summary.csv');write(pd.DataFrame(rivals),'day_block_ri_summary.csv');write(pd.DataFrame(placebo),'placebo_ri_summary.csv')
    p=read('day_block_decomposition_draws.csv');rows=[]
    for (event,group),z in p.groupby(['event_id','group']):
        good=z[z.interpretation_supported.eq(True)]
        for field in ('gap_pp','within_pp','composition_pp','fare_support_pp','zero_baseline_entries_pp'):
            q=good[field].quantile([.025,.5,.975]);rows.append(dict(event_id=event,group=group,statistic=field,draws=len(z),supported_draws=len(good),p025=q.loc[.025],median=q.loc[.5],p975=q.loc[.975]))
    write(pd.DataFrame(rows),'day_block_decomposition_summary.csv')


def manuscript_tables():
    nested=read('nested_event_comparison.csv').query('period == "focus_day"')
    support=read('nested_exposure_support.csv').query('period == "focus_day"')
    res=read('residential_ri_sensitivity.csv').query('period == "focus_day" and method == "residential_factor"')
    coefs=read('residential_coefficients.csv').query('model == "local_main" and method == "residential_factor" and term == @WET')
    rows=[]
    for event in MAIN:
        exp=pd.read_parquet(ROOT/'data/stage3/station_hourly'/f'{event}.parquet')
        exp=exp[exp.timestamp_local.dt.normalize().eq(pd.Timestamp(event[:10]))]
        for group in ADULTS:
            n=nested[(nested.event_id==event)&(nested.group==group)].set_index('layer');s=support[support.event_id.eq(event)].set_index('layer')
            r=res[(res.event_id==event)&(res.group==group)].set_index('model');c=coefs[(coefs.event_scope==event)&(coefs.group==group)].iloc[0]
            rows.append(dict(event_id=event,group=group,system_station_hours=len(exp),interrupt_alert_positive_share=exp.interrupt_share_twohour.gt(0).mean(),
                network_raw_ri=n.loc['A_network','raw_ri'],network_floor_ri=r.loc['network_main','calibrated_ri'],
                own_qc_stations=s.loc['B_own_monitoring','stations'],own_qc_positive_wet_hours=s.loc['B_own_monitoring','positive_wet_hours'],
                own_qc_baseline_share=n.loc['B_own_monitoring','baseline_share_of_network'],own_qc_raw_ri=n.loc['B_own_monitoring','raw_ri'],own_qc_floor_ri=r.loc['local_main','calibrated_ri'],
                common_qc_stations=s.loc['C_common_stations','stations'],common_qc_positive_wet_hours=s.loc['C_common_stations','positive_wet_hours'],common_qc_raw_ri=n.loc['C_common_stations','raw_ri'],
                common_qc_baseline_share=n.loc['C_common_stations','baseline_share_of_network'],common_qc_floor_ri=r.loc['local_common','calibrated_ri'],
                own_qc_shock_wet_coefficient_pp=c.coefficient_pp,own_qc_shock_station_ci_lower_pp=c.station_ci_lower_pp,own_qc_shock_station_ci_upper_pp=c.station_ci_upper_pp))
    write(pd.DataFrame(rows),'table1_nested_event_comparison.csv')
    p=read('capture_thresholds.csv');write(p[p.group.isin(ADULTS)],'table2_adult_capture_thresholds.csv')


def figure_gap():
    p=read('city_focus_gap_decomposition.csv')
    fields=['within_pp','composition_pp','fare_support_pp','zero_baseline_entries_pp'];labels=['Within station-hour','Composition','Fare support','Zero-baseline entries']
    fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True,layout='constrained')
    for ax,group in zip(axs,ADULTS):
        z=p.set_index(['event_id','group']).loc[[(e,group) for e in ALL]];x=np.arange(len(ALL));pos=np.zeros(len(x));neg=pos.copy()
        for field,label,color in zip(fields,labels,COLORS):
            v=z[field].to_numpy();bottom=np.where(v>=0,pos,neg);ax.bar(x,v,bottom=bottom,label=label,color=color,width=.65);pos+=np.maximum(v,0);neg+=np.minimum(v,0)
        ax.scatter(x,z.gap_pp,color='black',marker='D',s=22,label='Total gap',zorder=5);ax.axhline(0,color='.3',lw=.7)
        ax.set_xticks(x,[e[:4] for e in ALL]);ax.set_title(LABELS[group]);ax.set_xlabel('Event year')
    axs[0].set_ylabel('RI gap vs. regular fare (percentage points)');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    save(fig,'F1_ri_gap_decomposition')


def figure_coverage():
    p=read('nested_event_comparison.csv').query('period == "focus_day"');loo=read('direction_reversal_leave_one_out.csv');res=DEST/'residential_ri_sensitivity.csv'
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    axs[0].axhline(100,color=COLORS[0],lw=1.4,ls='--',label='Network (100%)')
    ticklabels=[]
    for pos,(ev,group) in enumerate((e,g) for e in MAIN for g in ADULTS):
        z=p[(p.event_id==ev)&(p.group==group)].set_index('layer');x=np.array([-.19,.19])+pos
        values=z.loc[['B_own_monitoring','C_common_stations'],'baseline_share_of_network'].to_numpy()*100
        bars=axs[0].bar(x,values,color=COLORS[1:3],width=.34)
        axs[0].bar_label(bars,labels=[f'{v:.1f}' for v in values],padding=3,fontsize=8)
        ticklabels.append(f'{ev[:4]}\n'+('Senior/disability' if group=='senior_disability' else 'Fair Fares'))
    axs[0].set(ylim=(0,110),ylabel='Share of network normal entries (%)',xticks=range(4),xticklabels=ticklabels);axs[0].tick_params(axis='x',labelsize=8)
    axs[0].set_title('Nested monitoring support');axs[0].legend([plt.Line2D([],[],color=COLORS[0],ls='--'),*[plt.Rectangle((0,0),1,1,color=c) for c in COLORS[1:3]]],['Network','Own QC','Common stations'],loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,fontsize=8,frameon=False)
    w=p[(p.event_id==MAIN[0])&(p.group=='senior_disability')].set_index('layer')
    for i,(layer,label) in enumerate([('A_network','Network'),('B_own_monitoring','Own QC')]):
        v=w.loc[layer,'calibration_delta_pp'];col='network_delta_pp' if i==0 else 'local_delta_pp';z=loo[loo.group.eq('senior_disability')][col]
        axs[1].errorbar(v,i,xerr=[[v-z.min()],[z.max()-v]],fmt='o',color=COLORS[0],capsize=4,label='Geometric + deletion range' if i==0 else None)
        if res.exists():
            r=read(res.name);row=r[(r.event_id==MAIN[0])&(r.group=='senior_disability')&(r.period=='focus_day')&(r.model==('network_main' if i==0 else 'local_main'))]
            for m,mark,c,l in [('residential_factor','s',COLORS[1],'Floor equivalent'),('units_factor','^',COLORS[2],'Residential units')]:
                axs[1].scatter(row[row.method.eq(m)].delta_pp,i+.15 if mark=='s' else i-.15,marker=mark,color=c,label=l if i==0 else None,zorder=4)
    axs[1].axvline(0,color='.3',lw=.8);axs[1].set(yticks=[0,1],yticklabels=['Network','Own QC'],xlabel='Calibration change (percentage points)',ylim=(-.5,1.5));axs[1].set_title('2023 senior/disability sensitivity');axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,fontsize=8)
    save(fig,'F2_monitoring_and_spatial_sensitivity')


def figure_capture():
    p=read('capture_curves.csv');thresholds=read('capture_thresholds.csv');fig,axs=plt.subplots(2,2,figsize=(10,7.8),sharex=True,sharey='row',layout='constrained')
    for i,model in enumerate(('local_main','pair_local_main')):
        for j,group in enumerate(ADULTS):
            ax=axs[i,j];ax.axvspan(.8,1.2,color='#eaeaea',zorder=0);ax.axhline(0,color='.2',lw=.7);ax.axvline(1,color='.3',lw=.7,ls=':')
            for scheme,color in [('geometric',COLORS[0]),('residential',COLORS[1])]:
                z=p[(p.model==model)&(p.group==group)&(p.scheme==scheme)]
                if z.empty:continue
                ax.plot(z.k,z.coefficient_pp,color=color,ls='--' if scheme=='geometric' else '-',label=scheme.capitalize(),zorder=4 if scheme=='geometric' else 3)
                if scheme=='residential':ax.fill_between(z.k,z.lower_pp,z.upper_pp,color=color,alpha=.16)
                else:
                    ax.plot(z.k,z.lower_pp,color=color,ls=':',lw=.8);ax.plot(z.k,z.upper_pp,color=color,ls=':',lw=.8)
            q=thresholds[(thresholds.model==model)&(thresholds.group==group)&(thresholds.scheme=='residential')]
            if not q.empty:
                q=q.iloc[0]
                for field,marker,offset,col in [('k_zero','o',(-4,10),'#222222'),('k_lower_CI_zero','s',(0,-15),'#6c5550'),('k_upper_CI_zero','s',(0,-15),'#6c5550')]:
                    val=q[field]
                    if np.isfinite(val):
                        ax.scatter(val,0,marker=marker,facecolor='white',edgecolor=col,s=35,zorder=6)
                        ax.annotate(f'{val:.3f}',(val,0),xytext=offset,textcoords='offset points',ha='center',fontsize=8,color=col)
            ax.set_title(LABELS[group]+' | '+('Own RI' if i==0 else 'Paired difference'));ax.set_ylabel('Wet-hour slope (pp)')
            if i==1:ax.set_xlabel('Capture ratio at 60 wet minutes, k')
    handles,labels=axs[0,0].get_legend_handles_labels()
    handles.extend([plt.Line2D([],[],color=COLORS[0],ls=':',lw=1),plt.Rectangle((0,0),1,1,facecolor=COLORS[1],alpha=.16),plt.Rectangle((0,0),1,1,facecolor='#eaeaea'),plt.Line2D([],[],marker='o',color='#222222',markerfacecolor='white',ls='None'),plt.Line2D([],[],marker='s',color='#6c5550',markerfacecolor='white',ls='None')])
    labels.extend(['Geometric 95% CI','Residential 95% CI','Primary scenario band (0.8–1.2)','Residential point zero','Residential CI boundary'])
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=8);save(fig,'F3_capture_thresholds')


def figure_placebo():
    scheme='residential' if (DEST/'residential_normal_day_placebo_ri.csv').exists() else 'geometric'
    p=read(f'{scheme}_normal_day_placebo_ri.csv');q=read('day_block_ri_summary.csv');q=q[(q.scheme==scheme)&q.statistic.eq('gap_pp')]
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
    for ax,group in zip(axs,ADULTS):
        for i,ev in enumerate(MAIN):
            z=p[(p.event_id==ev)&(p.group==group)];v=z[~z.actual_event&z.same_weekday].gap_pp;actual=z[z.actual_event].gap_pp.iloc[0]
            ax.scatter(np.full(len(v),i)+np.linspace(-.09,.09,len(v)),v,color=COLORS[2],s=26,label='Same-weekday normal dates' if i==0 else None)
            b=q[(q.event_id==ev)&(q.group==group)].iloc[0];ax.plot([i+.22,i+.22],[b.p025,b.p975],color=COLORS[0],lw=2,label='95% baseline-resampling range' if i==0 else None)
            ax.scatter(i+.22,actual,marker='D',color=COLORS[0],s=35,label='Actual event' if i==0 else None)
        ax.axhline(0,color='.3',lw=.7);ax.set_xticks([0,1],['2023 Friday','2025 Monday']);ax.set_title(LABELS[group]);ax.set_xlabel('Matched event weekday')
    axs[0].set_ylabel('Whole-city RI gap (percentage points)');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=3,fontsize=8)
    save(fig,'F4_day_block_and_placebo')


def validate():
    city=read('city_focus_gap_decomposition.csv');g=city[city.interpretation_supported]
    np.testing.assert_allclose(g.gap_pp,g[['zero_baseline_entries_pp','fare_support_pp','within_pp','composition_pp']].sum(axis=1),atol=1e-9)
    old=pd.read_csv(ROOT/'data/stage2/city_daily.csv').query('focus_day').set_index(['event_id','group']).ri
    for row in city.itertuples():
        np.testing.assert_allclose([row.weak_ri,row.regular_ri],[old.loc[(row.event_id,row.group)],old.loc[(row.event_id,'regular')]],atol=1e-10)
    p=read('ri_gap_decomposition.csv');np.testing.assert_allclose(p.own_support_gap_pp,p.reconstructed_gap_pp,atol=1e-9)
    loo=read('direction_reversal_leave_one_out.csv');assert loo[loo.group.eq('senior_disability')].opposite_sign.all()
    for scheme in ('geometric','residential'):
        f=DEST/f'{scheme}_weekday_placebo_exposure.csv'
        if not f.exists():continue
        z=read(f.name);dates=pd.to_datetime(z.date);dow=pd.to_datetime(z.event_id.str[:10]).dt.dayofweek
        assert (dates.dt.dayofweek==dow).all()
        s=read(f'{scheme}_day_block_slope_draws.csv');assert s.groupby(['model','group']).size().eq(150).all()
        assert s[s.group.isin(ADULTS)].coefficient_pp.notna().all()
        assert read(f'{scheme}_baseline_reference_audit.csv').point_calibration_verified.all()
        pooled=read(f'{scheme}_pooled_weekday_placebo_exposure.csv')
        assert (pd.to_datetime(pooled.placebo_date_2023).dt.dayofweek==4).all() and (pd.to_datetime(pooled.placebo_date_2025).dt.dayofweek==0).all()
        assert pooled[pooled.group.isin(ADULTS)].groupby(['model','group']).size().eq(16).all()
    roots=read('capture_thresholds.csv');assert len(roots)==12
    coeff=read('residential_coefficients.csv').query('event_scope == "pooled" and term == @WET')
    reference=roots[roots.scheme.eq('residential')].merge(coeff[coeff.method.eq('residential_factor')],on=['model','group'],validate='one_to_one')
    np.testing.assert_allclose(reference.k1_coefficient_pp,reference.coefficient_pp,atol=1e-9)
    np.testing.assert_allclose(reference.k1_lower_pp,reference.station_ci_lower_pp,atol=1e-9)
    np.testing.assert_allclose(reference.k1_upper_pp,reference.station_ci_upper_pp,atol=1e-9)
    if (DEST/'residential_source_allocation.parquet').exists():
        a=pd.read_parquet(DEST/'residential_source_allocation.parquet');assert a.groupby(['event_id','scheme','group','source_geoid']).allocation_fraction.sum().max()<=1+1e-8
    old_manifest=json.loads((ROOT/'data/stage5/integrated_manifest.json').read_text(encoding='utf-8'))
    for name,digest in old_manifest['outputs'].items():assert sha256(ROOT/'data/stage5'/name)==digest
    inputs=[ROOT/'data/stage5/model_audit_panel.parquet',ROOT/'data/stage5/common_calibration_weights.parquet',ROOT/'data/stage4/acs_source_allocation.parquet',
        ROOT/'data/stage4/acs_station_priors.parquet',ROOT/'data/stage4/cms_subway_priors.csv',ROOT/'data/stage2/reference_calendar.csv',OUT/'spatial/station_roster.parquet',
        DEST/'source/nyc_mappluto_26v2_fgdb.zip',DEST/'source/building_footprints_fallback.csv',DEST/'source/building_footprints_raw.json',DEST/'source/source_manifest.json']
    for folder in ('stage2/hourly_panel','stage2/station_daily','stage3/model_panel','stage3/station_hourly'):
        inputs.extend((ROOT/'data'/folder).glob('*.parquet'))
    for year in ('2023','2024'):
        inputs.extend((OUT/'acs'/year).glob('*.parquet'));inputs.extend((OUT/'acs'/year).glob('*.geoparquet'))
    inputs.extend((ROOT/'scripts').glob('stage6_*.py'))
    files=[x for x in DEST.glob('*') if x.is_file() and x.name!='stage6_manifest.json']+list((DEST/'figures').glob('*'))
    write_json(DEST/'stage6_manifest.json',{'utc':datetime.now(timezone.utc).isoformat(),'inputs':{str(p.relative_to(ROOT)):sha256(p) for p in inputs if p.exists()},
        'outputs':{str(p.relative_to(DEST)):sha256(p) for p in files},'checks':{'city_RI_match_stage2':len(city)*2,'city_gap_additivity':len(g),'support_gap_additivity':len(p),'elder_deletion_direction_preserved':int(loo[loo.group.eq('senior_disability')].shape[0]),'weekday_mapping':'verified','bootstrap_draws_per_model':150,'adult_date_combinations_per_model':16,'spatial_source_allocation_max':'<=1','residential_capture_k1_exact_models':len(reference),'stage5_frozen_hashes_verified':len(old_manifest['outputs'])},'coverage_vintage':'26v2 retrospective common-vintage only'})


if __name__=='__main__':
    summarize();manuscript_tables();figure_gap();figure_coverage();figure_capture();figure_placebo();validate()
