"""Stage 6 frozen-sample decompositions, deletion diagnostics and nested supports."""
import numpy as np
import pandas as pd

from stage1_download import ROOT
from stage3_models import ALL, MAIN, Spec, fit_data, RAIN, INTERRUPT, DELAY
from stage4_population import GROUPS
from stage5_integrated import KEYS

DEST = ROOT / 'data/stage6'
STAGE5 = ROOT / 'data/stage5'
STAGE3 = ROOT / 'data/stage3'
ROW = ['event_id', 'station_complex_id', 'timestamp_local']


def write(frame, name):
    DEST.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DEST / name, index=False, encoding='utf-8-sig')


def ratio(frame, factor=1):
    w = frame[factor] if isinstance(factor, str) else factor
    base = (frame.baseline * w).sum()
    return (frame.actual * w).sum() / base if base > 0 else np.nan


def period(frame, event, label):
    frame = frame[frame.event_id.eq(event)]
    if label == 'focus_day':
        frame = frame[frame.timestamp_local.dt.normalize().eq(pd.Timestamp(event[:10]))]
    return frame


def matched(weak, regular):
    return weak.merge(regular[ROW + ['actual', 'baseline']], on=ROW,
                      suffixes=('', '_r'), validate='one_to_one')


def components(frame, factor):
    if frame.empty:
        return (np.nan,) * 3
    b = frame.baseline * (frame[factor] if isinstance(factor, str) else factor)
    br = frame.baseline_r
    pg, pr = b / b.sum(), br / br.sum()
    rg, rr = frame.actual / frame.baseline, frame.actual_r / br
    within = ((pg + pr) / 2 * (rg - rr)).sum()
    composition = ((pg - pr) * (rg + rr) / 2).sum()
    gap = (pg * rg - pr * rr).sum()
    np.testing.assert_allclose(within + composition, gap, atol=1e-12)
    return 100 * gap, 100 * within, 100 * composition


def network(raw, spec, group, cal):
    f = fit_data(raw, spec, group)
    if group != 'regular':
        f = f.merge(cal, on=KEYS, validate='many_to_one')
        f = f[f.common_support].copy()
    return f


def aggregate(frame, method):
    return {'rows': len(frame), 'stations': frame.station_complex_id.nunique(),
            'baseline': frame.baseline.sum(), 'raw_ri': ratio(frame),
            'calibrated_ri': ratio(frame, method),
            'calibration_delta_pp': 100 * (ratio(frame, method) - ratio(frame)),
            'positive_wet_rows': int(frame.qc1000_wet_minutes.gt(0).sum())}


def main():
    raw = pd.concat([pd.read_parquet(STAGE3/'model_panel'/f'{ev}.parquet') for ev in ALL], ignore_index=True)
    raw.station_complex_id = raw.station_complex_id.astype(str)
    raw['daytype'] = np.where(raw.timestamp_local.dt.dayofweek >= 5, 'weekend', 'weekday')
    cal = pd.read_parquet(STAGE5/'common_calibration_weights.parquet')
    cal.station_complex_id = cal.station_complex_id.astype(str)
    spec_four = Spec('network_four', events=ALL, local=False, terms=(INTERRUPT, DELAY))
    spec_net = Spec('network_main', local=False, terms=(RAIN, INTERRUPT, DELAY))
    spec_local = Spec('local_main')
    exp = raw[raw.group.eq('regular') & raw.phase.eq('shock') & raw.event_id.isin(MAIN)]
    qualified = exp.dropna(subset=['qc1000_depth_mm','qc1000_wet_minutes','rain_mm_h','interrupt_share_twohour','delay_share_twohour'])
    common = set.intersection(*(set(qualified.loc[qualified.event_id.eq(ev),'station_complex_id']) for ev in MAIN))
    exposure_rows = []
    for ev in MAIN:
        for label in ('focus_day','shock'):
            q = period(qualified,ev,label)
            for layer, z in [('B_own_monitoring',q),('C_common_stations',q[q.station_complex_id.isin(common)])]:
                exposure_rows.append(dict(event_id=ev,period=label,layer=layer,stations=z.station_complex_id.nunique(),
                    station_hours=len(z),positive_wet_hours=int(z.qc1000_wet_minutes.gt(0).sum()),
                    positive_wet_stations=z.loc[z.qc1000_wet_minutes.gt(0),'station_complex_id'].nunique(),
                    severe_depth_hours=int(z.qc1000_depth_mm.ge(101.6).sum())))
    write(pd.DataFrame(exposure_rows),'nested_exposure_support.csv')
    decompositions, nested, loo, full = [], [], [], []
    reference = pd.read_csv(STAGE5/'coverage_contrast.csv')
    for group in GROUPS:
        method = 'acs_only' if group == 'student' else 'primary'
        for spec in (spec_four, spec_net):
            weak = network(raw,spec,group,cal)
            regular = network(raw,spec,'regular',cal)
            local = network(raw,spec_local,group,cal) if spec == spec_net else None
            for ev in spec.events:
                for label in ('focus_day','shock'):
                    w,r = period(weak,ev,label),period(regular,ev,label)
                    c = matched(w,r)
                    lc = matched(period(local,ev,label),r) if local is not None else None
                    for factor in (1,method):
                        if w.empty or r.empty or c.empty:
                            continue
                        own_gap = 100*(ratio(w,factor)-ratio(r))
                        cg,cw,cc = components(c,factor)
                        lg,lw,ls = components(lc,factor) if lc is not None else (np.nan,)*3
                        support, monitor = own_gap-cg, cg-lg
                        total = support+monitor+lw+ls if np.isfinite(lg) else support+cw+cc
                        np.testing.assert_allclose(total,own_gap,atol=1e-10)
                        decompositions.append(dict(event_id=ev,group=group,period=label,network_spec=spec.name,
                            method='raw' if factor==1 else factor,own_support_gap_pp=own_gap,network_common_gap_pp=cg,
                            different_fare_support_pp=support,network_within_pp=cw,network_composition_pp=cc,
                            monitoring_restriction_pp=monitor,local_common_gap_pp=lg,local_within_pp=lw,
                            local_composition_pp=ls,reconstructed_gap_pp=total,network_weak_rows=len(w),
                            network_regular_rows=len(r),network_common_rows=len(c),local_common_rows=len(lc) if lc is not None else 0))
                    if local is None:
                        continue
                    l = period(local,ev,label)
                    for layer,z in [('A_network',w),('B_own_monitoring',l),('C_common_stations',l[l.station_complex_id.isin(common)])]:
                        nested.append(dict(event_id=ev,group=group,period=label,layer=layer,
                                           **aggregate(z,method),baseline_share_of_network=z.baseline.sum()/w.baseline.sum()))
                    ref = reference[(reference.event_id==ev)&(reference.group==group)&(reference.period==label)].iloc[0]
                    nd = 100*(ratio(w,method)-ratio(w)); ld = 100*(ratio(l,method)-ratio(l))
                    np.testing.assert_allclose([nd,ld],[ref.network_delta_pp,ref.local_delta_pp],atol=1e-9)
                    if ev==MAIN[0] and label=='focus_day':
                        for entity, values in [('station',sorted(w.station_complex_id.unique())),
                                               ('sensor',sorted(l.qc1000_sensor_id.dropna().unique()))]:
                            for value in values:
                                if entity=='station':
                                    wn=w[w.station_complex_id.ne(value)]; ln=l[l.station_complex_id.ne(value)]
                                else:
                                    wn=w; ln=l[l.qc1000_sensor_id.ne(value)]
                                n_delta=100*(ratio(wn,method)-ratio(wn)); l_delta=100*(ratio(ln,method)-ratio(ln))
                                loo.append(dict(event_id=ev,group=group,entity=entity,deleted_id=value,
                                    network_removed_rows=len(w)-len(wn),local_removed_rows=len(l)-len(ln),
                                    network_delta_pp=n_delta,local_delta_pp=l_delta,opposite_sign=bool(n_delta*l_delta<0)))
        for ev in ALL:
            p=pd.read_parquet(ROOT/'data/stage2/hourly_panel'/f'{ev}.parquet',columns=['timestamp_local','station_complex_id','group','baseline_entries','observed_entries'])
            p=p[p.timestamp_local.dt.normalize().eq(pd.Timestamp(ev[:10])) & p.group.isin([group,'regular'])]
            p=p[p.baseline_entries.notna()&p.observed_entries.notna()].rename(columns={'baseline_entries':'baseline','observed_entries':'actual'})
            p['event_id']=ev
            w,r=p[p.group.eq(group)],p[p.group.eq('regular')]
            if w.empty or r.empty: continue
            wp,rp=w[w.baseline.gt(0)],r[r.baseline.gt(0)]
            c=matched(wp,rp); gap=100*(ratio(w)-ratio(r)); positive_gap=100*(ratio(wp)-ratio(rp))
            cg,cw,cc=components(c,1)
            supported=bool(w.baseline.sum()>=100 and len(c)>=50)
            if supported:np.testing.assert_allclose(gap,(gap-positive_gap)+(positive_gap-cg)+cw+cc,atol=1e-10)
            full.append(dict(event_id=ev,group=group,weak_ri=ratio(w),regular_ri=ratio(r),gap_pp=gap,
                             zero_baseline_entries_pp=gap-positive_gap,fare_support_pp=positive_gap-cg,
                             within_pp=cw,composition_pp=cc,common_rows=len(c),weak_expected=w.baseline.sum(),interpretation_supported=supported))
    write(pd.DataFrame(decompositions),'ri_gap_decomposition.csv')
    write(pd.DataFrame(full),'city_focus_gap_decomposition.csv')
    write(pd.DataFrame(nested),'nested_event_comparison.csv')
    write(pd.DataFrame(loo),'direction_reversal_leave_one_out.csv')
    print('Verified stage-5 contrasts and additive identities. Common monitoring stations:',len(common),flush=True)


if __name__ == '__main__':
    main()
