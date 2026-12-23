"""Whole-day resampling and strictly weekday-matched placebo exposure tests."""
import argparse
from itertools import product
import warnings
import numpy as np
import pandas as pd

from stage1_download import ROOT, OUT
from stage1_spatial import xy
from stage3_models import ALL, MAIN, DEPTH, WET, RAIN, INTERRUPT, DELAY, absorb, codes
from scipy.optimize import brentq
from stage4_population import EVENTS, GROUPS
from stage4_calibration import target_mass, weights
from stage5_integrated import design, coefficient_rows
from stage6_contrasts import DEST, STAGE5, write

TERMS = (DEPTH, WET, RAIN, INTERRUPT, DELAY)
FARES = ('regular', *GROUPS, 'all_fares')
DRAWS = 150


class EventDays:
    def __init__(self, event, population):
        self.event = event
        self.cal = pd.read_csv(ROOT/'data/stage2/reference_calendar.csv', parse_dates=['date']).query('event_id == @event').reset_index(drop=True)
        self.days = pd.DatetimeIndex(self.cal.date)
        self.ids = np.sort(population.station_complex_id.astype(str).unique())
        self.pop = population.set_index('station_complex_id').reindex(self.ids)
        data = pd.read_parquet(ROOT/'data/stage2/hourly_panel'/f'{event}.parquet', columns=['timestamp_local','station_complex_id','group','observed_entries','baseline_entries'])
        data.station_complex_id = data.station_complex_id.astype(str)
        timestamps = pd.date_range(self.days[0],self.days[-1]+pd.Timedelta(hours=23),freq='h')
        index = pd.MultiIndex.from_product([timestamps,self.ids],names=['timestamp_local','station_complex_id'])
        self.cube = data.pivot(index=['timestamp_local','station_complex_id'],columns='group',values='observed_entries').reindex(index=index,columns=FARES).to_numpy().reshape(len(self.days),24,len(self.ids),len(FARES))
        self.original = data.pivot(index=['timestamp_local','station_complex_id'],columns='group',values='baseline_entries').reindex(index=index,columns=FARES).to_numpy().reshape(self.cube.shape)
        self.ref = np.flatnonzero(self.cal.weather_reference.to_numpy())
        self.date_index = {d:i for i,d in enumerate(self.days)}
        self.station_index = {s:i for i,s in enumerate(self.ids)}
        self.focus = self.date_index[pd.Timestamp(event[:10])]
        self.shock = np.flatnonzero(self.cal.phase.eq('shock').to_numpy())
        self.cms = pd.read_csv(ROOT/'data/stage4/cms_subway_priors.csv').set_index('profile_id')

    def resample(self,rng):
        # A single list of complete network dates, shared by every fare category.
        return np.concatenate([rng.choice(v,size=len(v),replace=True) for weekday in range(7)
                if len(v:=self.ref[self.cal.weekday.to_numpy()[self.ref]==weekday])])

    def eligible(self,indices,group,leave=None):
        indices=np.asarray(indices,dtype=int)
        if leave is not None: indices=indices[indices!=leave]
        if group=='student': indices=indices[self.cal.student_calendar_eligible.to_numpy()[indices]]
        return indices

    def baseline(self,indices,day,group,leave=None):
        g=FARES.index(group); v=self.eligible(indices,group,leave)
        dow=v[self.cal.weekday.to_numpy()[v]==self.cal.weekday.iloc[day]]
        dtype=v[self.cal.daytype.to_numpy()[v]==self.cal.daytype.iloc[day]]
        ex=self.cube[dow,:,:,g]; pool=self.cube[dtype,:,:,g]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            a=np.nanmean(ex,axis=0); b=np.nanmean(pool,axis=0)
        return np.where(np.isfinite(ex).sum(axis=0)>=2,a,np.where(np.isfinite(pool).sum(axis=0)>=2,b,np.nan))

    def factor(self,indices,daytype,group,support,leave=None):
        v=self.eligible(indices,group,leave); v=v[self.cal.daytype.to_numpy()[v]==daytype]
        if len(v)==0: return np.full(len(self.ids),np.nan)
        y=np.nansum(self.cube[v,:,:,FARES.index(group)],axis=1).mean(axis=0)
        comp=np.nansum(self.cube[v,:,:,FARES.index('all_fares')],axis=1)
        if group!='student': comp=np.maximum(0,comp-np.nansum(self.cube[v,:,:,FARES.index('student')],axis=1))
        comp=comp.mean(axis=0)
        zones=self.pop.cms_zone.to_numpy(str); p=self.pop[f'{group}_smoothed_share'].fillna(0).to_numpy(float)
        wave=EVENTS[self.event][1]
        q=np.ones(len(zones)) if group=='student' else self.cms.loc[[f'{wave}|linked|{daytype}|{group}|{z}' for z in zones],'smoothed_share'].to_numpy(float)
        tar=target_mass(comp,p,q,zones,'acs' if group=='student' else 'hybrid')
        return weights(tar,y,support,True)[0]

    def index_frame(self,frame):
        return (frame.timestamp_local.dt.normalize().map(self.date_index).to_numpy(int),
                frame.timestamp_local.dt.hour.to_numpy(int),frame.station_complex_id.map(self.station_index).to_numpy(int))

    def update(self,frame,indices,group,supports,paired,placebo_day=None):
        d,h,s=self.index_frame(frame); g=FARES.index(group)
        y=frame.actual.to_numpy(float).copy(); base=np.empty(len(frame)); fac=np.empty(len(frame)); rbase=np.empty(len(frame)); ry=np.empty(len(frame))
        for day in np.unique(d):
            ii=d==day; target=day if placebo_day is None else placebo_day
            leave=None if placebo_day is None else target
            dt=self.cal.daytype.iloc[target]; b=self.baseline(indices,target,group,leave)
            base[ii]=b[h[ii],s[ii]]
            w=self.factor(indices,dt,group,supports[dt],leave);fac[ii]=w[s[ii]]
            if placebo_day is not None: y[ii]=self.cube[target,h[ii],s[ii],g]
            if paired:
                rb=self.baseline(indices,target,'regular',leave);rbase[ii]=rb[h[ii],s[ii]]
                ry[ii]=self.cube[target,h[ii],s[ii],0]
        valid=np.isfinite(base)&(base>0)&np.isfinite(y)&np.isfinite(fac)&(fac>0)
        if paired:valid &= np.isfinite(rbase)&(rbase>0)&np.isfinite(ry)
        with np.errstate(divide='ignore',invalid='ignore'):
            outcome=y/base if not paired else y/base-ry/rbase
            w=base if not paired else 2*base*rbase/(base+rbase)
        result=frame.loc[valid].copy(); result['baseline']=base[valid];result['actual']=y[valid]
        result['outcome']=outcome[valid];result['weight']=w[valid];result['updated_factor']=fac[valid]
        result['below_original_threshold']=base[valid]<5
        if placebo_day is not None:
            date=self.days[placebo_day];result['timestamp_local']=date+pd.to_timedelta(h[valid],unit='h')
        return result


def load_panel():
    panel=pd.read_parquet(STAGE5/'model_audit_panel.parquet')
    panel.station_complex_id=panel.station_complex_id.astype(str)
    stations=pd.read_parquet(OUT/'spatial/station_roster.parquet');stations.station_complex_id=stations.station_complex_id.astype(str)
    coords=np.floor(xy(stations)/3000).astype(int);stations['spatial_cell']=[f'{a}|{b}' for a,b in coords]
    return panel.merge(stations[['event_id','station_complex_id','spatial_cell']],on=['event_id','station_complex_id'],validate='many_to_one')


def slope(frame,terms=TERMS,cluster=False):
    if len(frame)<50 or frame.station_complex_id.nunique()<5:return None
    wt=frame.weight.to_numpy(float)*frame.updated_factor.to_numpy(float)
    fit=design(frame,terms,wt,clusters=cluster)
    if fit is None:return None
    if cluster:return next((r for r in coefficient_rows(fit,{}) if r['term']==WET),None)
    names,beta=fit
    return 100*beta[names.index(WET)] if WET in names else None


def point_threshold(frame,point,paired):
    if point is None:return np.nan
    wt=frame.weight.to_numpy(float)*frame.updated_factor.to_numpy(float)
    x=frame[list(TERMS)].to_numpy(float)
    a=codes(frame.event_id+'|'+frame.station_complex_id);b=codes(frame.event_id+'|'+frame.timestamp_local.astype(str))
    x,_,_=absorb(x,wt,[a,b]);wx=x*np.sqrt(wt)[:,None]
    if np.linalg.matrix_rank(wx)<len(TERMS):return np.nan
    linear=np.linalg.pinv(wx)[TERMS.index(WET)]*np.sqrt(wt)*100
    weak=(frame.actual/frame.baseline).to_numpy(float);regular=weak-frame.outcome.to_numpy(float) if paired else 0
    wet=frame[WET].clip(0,1).to_numpy(float)
    def evaluate(k):return linear@(weak/(1+(k-1)*wet)-regular)
    np.testing.assert_allclose(evaluate(1.),point,atol=1e-6)
    grid=np.linspace(.5,1.5,11);v=[evaluate(k) for k in grid]
    roots=[brentq(evaluate,l,r,xtol=1e-8) for l,r,f,g in zip(grid[:-1],grid[1:],v[:-1],v[1:]) if f*g<0]
    return min(roots,key=lambda k:abs(k-1)) if roots else np.nan


def city_decomposition(st,indices,group):
    day=st.focus; bg=st.baseline(indices,day,group);br=st.baseline(indices,day,'regular')
    yg=st.cube[day,:,:,FARES.index(group)];yr=st.cube[day,:,:,0]
    okg=np.isfinite(bg)&np.isfinite(yg);okr=np.isfinite(br)&np.isfinite(yr)
    pg=okg&(bg>0);pr=okr&(br>0);common=pg&pr
    if not pg.any() or not pr.any() or not common.any():return dict()
    gap=100*(yg[okg].sum()/bg[okg].sum()-yr[okr].sum()/br[okr].sum())
    positive=100*(yg[pg].sum()/bg[pg].sum()-yr[pr].sum()/br[pr].sum())
    a=bg[common]/bg[common].sum();b=br[common]/br[common].sum()
    rg=yg[common]/bg[common];rr=yr[common]/br[common]
    within=100*np.sum((a+b)/2*(rg-rr));comp=100*np.sum((a-b)*(rg+rr)/2)
    support=positive-within-comp;zero=gap-positive
    np.testing.assert_allclose(gap,within+comp+support+zero,atol=1e-9)
    return dict(gap_pp=gap,within_pp=within,composition_pp=comp,fare_support_pp=support,zero_baseline_entries_pp=zero,
                weak_expected=bg[okg].sum(),common_rows=int(common.sum()),interpretation_supported=bool(bg[okg].sum()>=100 and common.sum()>=50))


def replay_components():
    pop=pd.read_parquet(ROOT/'data/stage4/acs_station_priors.parquet').query('radius_m == 800');pop.station_complex_id=pop.station_complex_id.astype(str)
    states={ev:EventDays(ev,pop[pop.event_id.eq(ev)]) for ev in ALL};rng=np.random.default_rng(2718286);rows=[]
    for draw in range(DRAWS):
        picks={ev:st.resample(rng) for ev,st in states.items()}
        for ev,st in states.items():
            for group in GROUPS:rows.append(dict(draw=draw,event_id=ev,group=group,**city_decomposition(st,picks[ev],group)))
    out=pd.DataFrame(rows);previous=pd.read_csv(DEST/'geometric_day_block_ri_draws.csv')
    check=out.merge(previous,on=['draw','event_id','group'],suffixes=('','_original'))
    selected=check.interpretation_supported.eq(True)
    np.testing.assert_allclose(check.loc[selected,'gap_pp'],check.loc[selected,'gap_pp_original'],atol=1e-9)
    write(out,'day_block_decomposition_draws.csv')


def main(scheme):
    pop=pd.read_parquet(ROOT/'data/stage4/acs_station_priors.parquet').query('radius_m == 800')
    pop.station_complex_id=pop.station_complex_id.astype(str)
    res=DEST/'residential_station_priors.parquet'
    if scheme=='residential':
        if not res.exists():raise FileNotFoundError(res)
        residential=pd.read_parquet(res);residential.station_complex_id=residential.station_complex_id.astype(str)
        pop=pd.concat([pop[~pop.event_id.isin(residential.event_id.unique())],residential],ignore_index=True)
    cal=pd.read_parquet(STAGE5/'common_calibration_weights.parquet');cal.station_complex_id=cal.station_complex_id.astype(str)
    panel=load_panel()
    states={ev:EventDays(ev,pop[pop.event_id.eq(ev)]) for ev in ALL}
    support={ev:{group:{dt:cal[(cal.event_id==ev)&(cal.group==group)&(cal.daytype==dt)].set_index('station_complex_id').reindex(st.ids).common_support.fillna(False).to_numpy(bool) for dt in ('weekday','weekend')} for group in GROUPS} for ev,st in states.items()}
    residential_weights=pd.read_parquet(DEST/'residential_calibration_weights.parquet') if scheme=='residential' else None
    if residential_weights is not None:residential_weights.station_complex_id=residential_weights.station_complex_id.astype(str)
    # Confirm the date-based reconstruction reproduces the original hourly baseline.
    checks=[]; placebo=[]; draws=[]; slope_draws=[]; exposure=[]
    for ev,st in states.items():
        for group in FARES:
            g=FARES.index(group); ref=st.baseline(st.ref,st.focus,group)
            np.testing.assert_allclose(ref,st.original[st.focus,:,:,g],atol=1e-10,equal_nan=True)
        for group in GROUPS:
            for dt in ('weekday','weekend'):
                wtable=residential_weights if scheme=='residential' and ev in MAIN else cal
                factor='residential_factor' if scheme=='residential' and ev in MAIN else 'acs_only' if group=='student' else 'primary'
                expected=wtable[(wtable.event_id==ev)&(wtable.group==group)&(wtable.daytype==dt)].set_index('station_complex_id').reindex(st.ids)[factor].fillna(0).to_numpy(float)
                if not support[ev][group][dt].any():continue
                reconstructed=st.factor(st.ref,dt,group,support[ev][group][dt]);np.testing.assert_allclose(reconstructed,expected,atol=1e-9)
        candidates=st.ref[st.cal.weekday.to_numpy()[st.ref]==st.cal.weekday.iloc[st.focus]]
        print(ev,'qualified dates',len(st.ref),'exact weekday placebo dates',len(candidates),flush=True)
        # City focus-day RI uses the same finite-positive baseline eligibility for each date.
        for day in [st.focus,*st.ref]:
            for group in GROUPS:
                g=FARES.index(group); leave=day if day!=st.focus else None
                vals=[]
                for fare in (group,'regular'):
                    b=st.baseline(st.ref,day,fare,leave);y=st.cube[day,:,:,FARES.index(fare)]
                    ok=np.isfinite(b)&np.isfinite(y)
                    den=b[ok].sum();vals.append(y[ok].sum()/den if den>0 else np.nan)
                b=st.baseline(st.ref,day,group,leave);y=st.cube[day,:,:,g]; dt=st.cal.daytype.iloc[day]
                if group=='student' and day!=st.focus and not st.cal.student_calendar_eligible.iloc[day]:continue
                fac=st.factor(st.ref,dt,group,support[ev][group][dt],leave)
                ok=np.isfinite(b)&np.isfinite(y)&(fac[None,:]>0)
                den=np.sum((b*fac)[ok]);calibrated=np.sum((y*fac)[ok])/den if den>0 else np.nan
                placebo.append(dict(event_id=ev,date=str(st.days[day].date()),group=group,actual_event=day==st.focus,
                    same_weekday=st.cal.weekday.iloc[day]==st.cal.weekday.iloc[st.focus],weak_ri=vals[0],regular_ri=vals[1],
                    gap_pp=100*(vals[0]-vals[1]),calibrated_weak_ri=calibrated))
        checks.append(dict(event_id=ev,normal_dates=len(st.ref),same_weekday_dates=len(candidates),baseline_groups_verified=len(FARES),point_calibration_verified=True))
    rng=np.random.default_rng(2718286)
    for draw in range(DRAWS):
        picks={ev:st.resample(rng) for ev,st in states.items()}
        for ev,st in states.items():
            for group in GROUPS:
                dt=st.cal.daytype.iloc[st.focus]
                ri=[]
                for fare in (group,'regular'):
                    b=st.baseline(picks[ev],st.focus,fare);y=st.cube[st.focus,:,:,FARES.index(fare)]
                    ok=np.isfinite(b)&np.isfinite(y);den=b[ok].sum();ri.append(np.sum(y[ok])/den if den>0 else np.nan)
                b=st.baseline(picks[ev],st.focus,group);y=st.cube[st.focus,:,:,FARES.index(group)];fac=st.factor(picks[ev],dt,group,support[ev][group][dt]);ok=np.isfinite(b)&np.isfinite(y)&(fac[None,:]>0)
                den=np.sum((b*fac)[ok]);calibrated=np.sum((y*fac)[ok])/den if den>0 else np.nan
                draws.append(dict(draw=draw,event_id=ev,group=group,weak_ri=ri[0],regular_ri=ri[1],gap_pp=100*(ri[0]-ri[1]),calibrated_weak_ri=calibrated))
        for model in ('local_main','pair_local_main'):
            for group in GROUPS:
                source=panel[(panel.model==model)&(panel.group==group)]
                updated=pd.concat([states[ev].update(source[source.event_id.eq(ev)],picks[ev],group,support[ev][group],model.startswith('pair')) for ev in MAIN],ignore_index=True)
                coef=slope(updated)
                k=point_threshold(updated,coef,model.startswith('pair'))
                slope_draws.append(dict(draw=draw,model=model,group=group,coefficient_pp=coef,k_zero=k,rows=len(updated),original_rows=len(source),below_original_threshold=int(updated.below_original_threshold.sum())))
        if draw%25==0:print('Whole-day bootstrap',draw,flush=True)
    pooled=[]
    for ev in MAIN:
        st=states[ev];candidates=st.ref[st.cal.weekday.to_numpy()[st.ref]==st.cal.weekday.iloc[st.focus]]
        for model in ('local_main','pair_local_main'):
            for group in GROUPS:
                source=panel[(panel.model==model)&(panel.group==group)&(panel.event_id==ev)&panel.timestamp_local.dt.normalize().eq(st.days[st.focus])]
                for day in [st.focus,*candidates]:
                    if group=='student' and day!=st.focus and not st.cal.student_calendar_eligible.iloc[day]:continue
                    updated=st.update(source,st.ref,group,support[ev][group],model.startswith('pair'),None if day==st.focus else day)
                    fit=slope(updated,cluster=True)
                    actual=st.update(source.loc[updated.index],st.ref,group,support[ev][group],model.startswith('pair'))
                    matched=slope(actual)
                    exposure.append(dict(event_id=ev,date=str(st.days[day].date()),actual_event=day==st.focus,model=model,group=group,
                        rows=len(updated),stations=updated.station_complex_id.nunique(),positive_wet_rows=int(updated[WET].gt(0).sum()),
                        matched_actual_coefficient_pp=matched,**(fit or {'coefficient_pp':np.nan})))
    for model in ('local_main','pair_local_main'):
        for group in GROUPS:
            menus=[]
            for ev in MAIN:
                st=states[ev];source=panel[(panel.model==model)&(panel.group==group)&(panel.event_id==ev)&panel.timestamp_local.dt.normalize().eq(st.days[st.focus])]
                candidates=st.ref[st.cal.weekday.to_numpy()[st.ref]==st.cal.weekday.iloc[st.focus]]
                if group=='student':candidates=st.eligible(candidates,group)
                menu=[]
                for date in candidates:
                    pseudo=st.update(source,st.ref,group,support[ev][group],model.startswith('pair'),date)
                    actual=st.update(source.loc[pseudo.index],st.ref,group,support[ev][group],model.startswith('pair'))
                    menu.append((str(st.days[date].date()),pseudo,actual))
                menus.append(menu)
            for first,second in product(*menus):
                f=pd.concat([first[1],second[1]],ignore_index=True);a=pd.concat([first[2],second[2]],ignore_index=True)
                fit=slope(f,cluster=True);actual=slope(a,cluster=True)
                pooled.append(dict(model=model,group=group,placebo_date_2023=first[0],placebo_date_2025=second[0],rows=len(f),
                    matched_actual_coefficient_pp=actual['coefficient_pp'] if actual else np.nan,**(fit or {'coefficient_pp':np.nan})))
    for frame,name in [(checks,'baseline_reference_audit.csv'),(placebo,'normal_day_placebo_ri.csv'),(draws,'day_block_ri_draws.csv'),(slope_draws,'day_block_slope_draws.csv'),(exposure,'weekday_placebo_exposure.csv'),(pooled,'pooled_weekday_placebo_exposure.csv')]:
        output=pd.DataFrame(frame);output.insert(0,'scheme',scheme)
        write(output,f'{scheme}_{name}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scheme',choices=['geometric','residential'],default='geometric');parser.add_argument('--components-only',action='store_true');args=parser.parse_args()
    replay_components() if args.components_only else main(args.scheme)
