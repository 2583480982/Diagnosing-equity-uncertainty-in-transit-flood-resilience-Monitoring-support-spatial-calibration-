"""Mass-conserving residential-floor-equivalent sensitivity using public MapPLUTO."""
import argparse
import zipfile
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import requests
import scipy.sparse as sp
import shapely

from stage1_download import ROOT, OUT
from stage1_spatial import CRS, xy
from stage3_models import MAIN, WET, Spec, fit_data, RAIN, INTERRUPT, DELAY
from stage4_population import EVENTS, GROUPS, source_features
from stage4_calibration import normal_data, target_mass, weights
from stage5_integrated import design, coefficient_rows, delta_fit, KEYS
from stage6_baseline import load_panel, TERMS
from stage6_contrasts import DEST, STAGE5, period, ratio, write

SRC=DEST/'source'
ARCHIVE=SRC/'nyc_mappluto_26v2_fgdb.zip'
FOOTPRINT_URL='https://data.cityofnewyork.us/resource/5zhs-2jue.json'
COLS=['BBL','ResArea','UnitsRes','BldgArea','LandUse','BldgClass','NumFloors','NumBldgs','YearBuilt','OwnerName','CondoNo','Version']


def comparable(data, reference, value):
    """Medians within borough/use/class, then borough/use, use, and city."""
    result=pd.Series(np.nan,index=data.index)
    for keys in (['borough','landuse','bldgclass'],['borough','landuse'],['landuse']):
        stats=reference.groupby(keys)[value].agg(['median','count'])
        stats=stats.loc[stats['count']>=20,'median']
        ix=pd.MultiIndex.from_frame(data[keys]) if len(keys)>1 else data[keys[0]]
        result=result.fillna(pd.Series(stats.reindex(ix).to_numpy(),index=result.index))
    return result.fillna(reference[value].median())


def prepare():
    if not ARCHIVE.exists():raise FileNotFoundError(ARCHIVE)
    extracted=SRC/'mappluto_26v2'
    extracted.mkdir(exist_ok=True)
    if not list(extracted.rglob('*.gdb')):
        with zipfile.ZipFile(ARCHIVE) as z:
            if not all((extracted/n).resolve().is_relative_to(extracted.resolve()) for n in z.namelist()):raise ValueError('Unexpected zip path')
            z.extractall(extracted)
    gdb=next(extracted.rglob('*.gdb'));layers=pyogrio.list_layers(gdb)
    layer=next(name for name,kind in layers if 'Polygon' in kind)
    info=pyogrio.read_info(gdb,layer=layer); lookup={x.lower():x for x in info['fields']}
    columns=[lookup[x.lower()] for x in COLS if x.lower() in lookup]
    lots=pyogrio.read_dataframe(gdb,layer=layer,columns=columns).rename(columns=str.lower).to_crs(CRS)
    lots=lots[lots.bbl.notna()&lots.bbl.gt(0)&~lots.geometry.is_empty&lots.geometry.notna()].copy().reset_index(drop=True)
    lots['bbl']=lots.bbl.astype('int64').astype(str);lots['borough']=lots.bbl.str[0]
    if lots.bbl.duplicated().any():raise ValueError('Duplicate positive BBLs in source')
    lots['landuse']=lots.landuse.fillna('').astype(str).str.zfill(2);lots['bldgclass']=lots.bldgclass.fillna('').astype(str)
    for c in ('resarea','unitsres','bldgarea','numfloors','numbldgs','yearbuilt','condono'):
        if c not in lots:lots[c]=np.nan
        lots[c]=pd.to_numeric(lots[c],errors='coerce').fillna(0).clip(lower=0)
    code=lots.bldgclass
    lots['institution']=code.str.startswith(('I','N'))|code.eq('Y3')
    lots['noninstitutional_gq']=code.isin(['H8','M4','HH','Y4'])
    lots['campus_or_mixed_institution']=code.str.startswith('W')|code.isin(['RA','P3'])
    lots['flagged_group_quarters']=lots.institution|lots.noninstitutional_gq|lots.campus_or_mixed_institution
    lots['nycha_owner_flag']=lots.ownername.fillna('').str.upper().str.contains(r'NYCHA|N\.?Y\.?C\.? HOUSING AUTHORITY|NEW YORK CITY HOUSING AUTHORITY',regex=True)
    lots['condo_flag']=lots.condono.gt(0)|code.str.startswith('R')
    residential=(lots.landuse.isin(['01','02','03','04'])|lots.unitsres.gt(0)|lots.resarea.gt(0)) & ~lots.flagged_group_quarters
    # Positive measured ResArea has first priority, even on mixed-use tax lots.
    lots['equivalent']=np.where(residential&lots.resarea.gt(0),lots.resarea,0.)
    lots['tier']=np.where(lots.equivalent.gt(0),'1_resarea','0_not_assigned')
    refs=lots[residential&lots.resarea.gt(0)].copy()
    refs['unit_area']=(refs.resarea/refs.unitsres.where(refs.unitsres.gt(0))).where(lambda x:x.between(100,10000))
    refs['res_fraction']=(refs.resarea/refs.bldgarea.where(refs.bldgarea.gt(0))).where(lambda x:x.between(.01,1))
    refs['floor_count']=refs.numfloors.where(refs.numfloors.gt(0))
    missing=residential&lots.equivalent.eq(0)
    unit=missing&lots.unitsres.gt(0)
    per_unit=comparable(lots.loc[unit],refs.dropna(subset=['unit_area']),'unit_area')
    u=lots.loc[unit,'unitsres']*per_unit
    gross=lots.loc[unit,'bldgarea'];u=np.where(gross.gt(0),np.minimum(u,gross),u)
    lots.loc[unit,'equivalent']=u;lots.loc[unit,'tier']='2_unit_equivalent'
    gross=missing&lots.equivalent.eq(0)&lots.bldgarea.gt(0)
    frac=comparable(lots.loc[gross],refs.dropna(subset=['res_fraction']),'res_fraction')
    lots.loc[gross,'equivalent']=lots.loc[gross,'bldgarea']*frac;lots.loc[gross,'tier']='2_gross_equivalent'
    candidates=residential&lots.equivalent.eq(0)
    lots.loc[candidates,'fallback_fraction']=comparable(lots.loc[candidates],refs.dropna(subset=['res_fraction']),'res_fraction')
    lots.loc[candidates,'fallback_floors']=lots.loc[candidates,'numfloors'].where(lots.loc[candidates,'numfloors'].gt(0)).fillna(comparable(lots.loc[candidates],refs.dropna(subset=['floor_count']),'floor_count'))
    lots.loc[candidates,'tier']='3_pending_building'
    lots.to_parquet(SRC/'parcel_equivalence_prepared.parquet',index=False,compression='zstd')
    lots.loc[candidates,['bbl','landuse','bldgclass','fallback_fraction','fallback_floors']].to_csv(SRC/'footprint_candidate_bbl.csv',index=False)
    print('Source layers',layers,'vintage',lots.version.value_counts().to_dict(),'lots',len(lots),'tier counts',lots.tier.value_counts().to_dict(),flush=True)


def download_footprints():
    ids=pd.read_csv(SRC/'footprint_candidate_bbl.csv',dtype={'bbl':str}).bbl.tolist();records=[]
    for start in range(0,len(ids),100):
        group=ids[start:start+100];quoted=','.join("'"+i+"'" for i in group)
        query={'$select':'doitt_id,base_bbl,mappluto_bbl,the_geom,shape_area,construction_year,feature_code',
               '$where':f'mappluto_bbl in ({quoted}) or base_bbl in ({quoted})','$limit':50000}
        response=requests.get(FOOTPRINT_URL,params=query,timeout=75);response.raise_for_status();records.extend(response.json())
        if start%1000==0:print('Footprint BBLs',start,'of',len(ids),flush=True)
    (SRC/'building_footprints_raw.json').write_text(json.dumps(records),encoding='utf-8')
    frame=pd.DataFrame(records).drop_duplicates('doitt_id')
    geom=[shapely.geometry.shape(x) if isinstance(x,dict) else None for x in frame.the_geom]
    g=gpd.GeoDataFrame(frame.drop(columns='the_geom'),geometry=geom,crs='EPSG:4326').to_crs('EPSG:2263')
    # The OTI metadata expressly warns that SHAPE_AREA is auto-generated in
    # Web Mercator. Use projected geometry in square US survey feet instead.
    g['source_shape_area']=g.shape_area;g['shape_area']=g.geometry.area
    g.drop(columns='geometry').to_csv(SRC/'building_footprints_fallback.csv',index=False)
    print('Footprints returned',len(records),flush=True)


def add_footprints(lots,year):
    f=pd.read_csv(SRC/'building_footprints_fallback.csv',dtype={'base_bbl':str,'mappluto_bbl':str})
    candidates=set(lots.loc[lots.tier.eq('3_pending_building'),'bbl'])
    # Prefer MapPLUTO's joined BBL over the physically located base lot for condo aggregation.
    f['bbl']=f.mappluto_bbl.where(f.mappluto_bbl.isin(candidates),f.base_bbl)
    f=f[f.bbl.isin(candidates)&f.shape_area.gt(0)&f.feature_code.eq(2100)&(f.construction_year.isna()|f.construction_year.le(year))]
    footprint=f.groupby('bbl').shape_area.sum()
    has=lots.tier.eq('3_pending_building')&lots.bbl.isin(footprint.index)
    lots.loc[has,'equivalent']=lots.loc[has,'bbl'].map(footprint)*lots.loc[has,'fallback_floors']*lots.loc[has,'fallback_fraction']
    lots.loc[has,'tier']='3_footprint_equivalent'
    lots.loc[lots.tier.eq('3_pending_building'),'tier']='3_unresolved'
    return lots


def intersections(lots,geo,stations,features):
    mass=lots[list(features)].to_numpy(float);geom=lots.geometry.to_numpy();bg=geo.geometry.to_numpy()
    active=np.flatnonzero((mass>0).any(axis=1));geom=geom[active];mass=mass[active]
    area=shapely.area(geom);tree=shapely.STRtree(geom)
    bi,pi=tree.query(bg,predicate='intersects');del tree
    fragments=shapely.intersection(bg[bi],geom[pi]);fa=shapely.area(fragments)
    good=(fa>0)&(area[pi]>0);bi=bi[good];pi=pi[good];fragments=fragments[good];fa=fa[good]
    density=mass[pi]/area[pi,None]
    buffers=shapely.buffer(shapely.points(xy(stations)),800,quad_segs=16)
    union=shapely.union_all(buffers);bg_cover=shapely.intersection(bg,union)
    covered_area=shapely.area(shapely.intersection(fragments,bg_cover[bi]))
    station_i,frag_i=shapely.STRtree(fragments).query(buffers,predicate='intersects')
    overlap_area=shapely.area(shapely.intersection(buffers[station_i],fragments[frag_i]))
    ids=geo.GEOID.astype(str).to_numpy()
    outputs={}
    for index,feature in enumerate(features):
        full=np.bincount(bi,weights=fa*density[:,index],minlength=len(bg))
        covered=np.bincount(bi,weights=covered_area*density[:,index],minlength=len(bg))
        overlaps=overlap_area*density[frag_i,index]
        raw=pd.DataFrame({'station_complex_id':stations.station_complex_id.to_numpy()[station_i],'GEOID':ids[bi[frag_i]],'overlap_mass':overlaps})
        raw=raw[raw.overlap_mass.gt(0)].groupby(['station_complex_id','GEOID'],as_index=False).overlap_mass.sum()
        totals=pd.DataFrame({'GEOID':ids,'source_mass':full,'covered_mass':covered})
        np.testing.assert_array_less(covered,full+1e-3+1e-9*full)
        outputs[feature]=(raw,totals)
    return outputs


def allocation(raw,totals,geography,geo_alloc,feature):
    x=raw.copy();t=totals.copy()
    x['source_geoid']=x.GEOID.str[:11] if geography=='tract' else x.GEOID
    t['source_geoid']=t.GEOID.str[:11] if geography=='tract' else t.GEOID
    x=x.groupby(['station_complex_id','source_geoid'],as_index=False).overlap_mass.sum()
    t=t.groupby('source_geoid',as_index=False)[['source_mass','covered_mass']].sum()
    t['union_fraction']=np.divide(t.covered_mass,t.source_mass,out=np.zeros(len(t)),where=t.source_mass.gt(0)).clip(0,1)
    x=x.merge(t[['source_geoid','union_fraction']],on='source_geoid',validate='many_to_one')
    x['allocation_fraction']=x.overlap_mass/x.groupby('source_geoid').overlap_mass.transform('sum')*x.union_fraction
    x['geometry_fallback']=False
    missing=set(t.loc[t.source_mass.eq(0),'source_geoid'])
    fallback=geo_alloc[geo_alloc.geography.eq(geography)&geo_alloc.source_geoid.isin(missing)].copy();fallback['geometry_fallback']=True
    cols=['station_complex_id','source_geoid','allocation_fraction','union_fraction','geometry_fallback']
    out=pd.concat([x[cols],fallback[cols]],ignore_index=True);out['feature']=feature
    assert out.groupby('source_geoid').allocation_fraction.sum().max()<=1+1e-8
    return out,t


def spatial():
    lots=gpd.read_parquet(SRC/'parcel_equivalence_prepared.parquet')
    lots.geometry=lots.geometry.make_valid()
    geo_alloc=pd.read_parquet(ROOT/'data/stage4/acs_source_allocation.parquet').query('radius_m == 800')
    pop=pd.read_parquet(ROOT/'data/stage4/acs_station_priors.parquet').query('radius_m == 800')
    pop.station_complex_id=pop.station_complex_id.astype(str)
    audits=[];allocation_rows=[];coverage=[];outputs=[]
    for event in MAIN:
        year, _ = EVENTS[event];event_year=int(event[:4]);l=add_footprints(lots.copy(),event_year)
        l['post_event_construction']=l.yearbuilt.gt(event_year)
        l['household_weight']=l.equivalent.where(~l.post_event_construction,0.)
        l['civilian_weight']=l.household_weight
        # Non-institutional dorm/convent area is possible under B18101's universe.
        # It receives only explicitly measured residential floor area; uncertain group residence stays audited.
        gq=l.bldgclass.isin(['H8','M4'])&~l.post_event_construction&l.resarea.gt(0)
        l.loc[gq,'civilian_weight']=l.loc[gq,'resarea']
        l['unit_weight']=l.unitsres.where(~l.flagged_group_quarters&~l.post_event_construction,0.)
        for category,mask in [('all_lots',np.ones(len(l),bool)),('nycha_owner_flag',l.nycha_owner_flag),('condo',l.condo_flag),('institution',l.institution),('noninstitutional_group_quarters',l.noninstitutional_gq),('campus_or_mixed_institution',l.campus_or_mixed_institution),('post_event_construction',l.post_event_construction)]:
            z=l[mask];den=z.household_weight.sum()
            for tier,q in z.groupby('tier'):
                audits.append(dict(event_id=event,vintage='26v2',category=category,tier=tier,lots=len(q),reported_resarea_sqft=q.resarea.sum(),
                    household_floor_equivalent_sqft=q.household_weight.sum(),civilian_floor_equivalent_sqft=q.civilian_weight.sum(),
                    household_weight_share=q.household_weight.sum()/den if den>0 else np.nan,zero_resarea_lots=int(q.resarea.eq(0).sum())))
        stations=pop[pop.event_id.eq(event)].sort_values('station_complex_id').reset_index(drop=True).copy()
        geo=gpd.read_parquet(OUT/'acs'/str(year)/'nyc_block_groups.geoparquet')[['GEOID','geometry']].to_crs(CRS);geo.geometry=geo.geometry.make_valid()
        features=source_features(year)
        print(event,'parcel, block group and buffer overlay',flush=True)
        by_feature=intersections(l,geo,stations,('household_weight','civilian_weight','unit_weight'))
        geom=geo_alloc[geo_alloc.event_id.eq(event)]
        for scheme in ('residential','units'):
            result=stations.copy()
            for group in GROUPS:
                geography,ids,n,c,_,_=features[group]
                feature='unit_weight' if scheme=='units' else 'civilian_weight' if group=='senior_disability' else 'household_weight'
                table,t=allocation(*by_feature[feature],geography,geom,feature)
                table['event_id']=event;table['group']=group;table['scheme']=scheme;allocation_rows.append(table)
                ix={sid:i for i,sid in enumerate(stations.station_complex_id)};jx={gid:i for i,gid in enumerate(ids)}
                a=sp.coo_matrix((table.allocation_fraction,(table.station_complex_id.map(ix),table.source_geoid.map(jx))),shape=(len(stations),len(ids))).tocsr()
                sum_a=np.asarray(a.sum(axis=0)).ravel();assert sum_a.max()<=1+1e-8
                num=a@n;den=a@(n+c);np.testing.assert_allclose(num.sum(),sum_a@n,rtol=1e-10)
                result[f'{group}_mass']=num;result[f'{group}_universe']=den;result[f'{group}_share']=np.divide(num,den,out=np.full(len(num),np.nan),where=den>0)
                zone_num=result.groupby('cms_zone')[f'{group}_mass'].transform('sum');zone_den=result.groupby('cms_zone')[f'{group}_universe'].transform('sum')
                result[f'{group}_smoothed_share']=(num+200*(zone_num/zone_den).fillna(0))/(den+200)
                missing=t.loc[t.source_mass.eq(0),'source_geoid'];miss=np.isin(ids,missing)
                coverage.append(dict(event_id=event,scheme=scheme,group=group,source_units_without_proxy=int(miss.sum()),
                    target_mass_without_proxy=n[miss].sum(),universe_mass_without_proxy=(n+c)[miss].sum(),
                    city_target=n.sum(),covered_target=num.sum(),covered_universe=den.sum(),target_coverage=num.sum()/n.sum(),max_source_allocated_fraction=sum_a.max()))
            result['scheme']=scheme;result['mappluto_vintage']='26v2';outputs.append(result)
    write(pd.DataFrame(audits),'residential_tier_audit.csv');write(pd.DataFrame(coverage),'residential_population_coverage.csv')
    pd.concat(allocation_rows,ignore_index=True).to_parquet(DEST/'residential_source_allocation.parquet',index=False,compression='zstd')
    combined=pd.concat(outputs,ignore_index=True)
    combined.to_parquet(DEST/'residential_all_station_priors.parquet',index=False,compression='zstd')
    combined.query('scheme == "residential"').to_parquet(DEST/'residential_station_priors.parquet',index=False,compression='zstd')


def recalibrate():
    pop=pd.read_parquet(DEST/'residential_all_station_priors.parquet');pop.station_complex_id=pop.station_complex_id.astype(str)
    old=pd.read_parquet(STAGE5/'common_calibration_weights.parquet');old.station_complex_id=old.station_complex_id.astype(str)
    cms=pd.read_csv(ROOT/'data/stage4/cms_subway_priors.csv').set_index('profile_id');rows=[]
    for event in MAIN:
        d=pd.read_parquet(ROOT/'data/stage2/station_daily'/f'{event}.parquet');d.station_complex_id=d.station_complex_id.astype(str)
        for group in GROUPS:
            for dt in ('weekday','weekend'):
                w=old[(old.event_id==event)&(old.group==group)&(old.daytype==dt)].sort_values('station_complex_id').copy()
                ids=w.station_complex_id.to_numpy();support=w.common_support.to_numpy(bool)
                base,comp,*_=normal_data(d,ids,group,dt,271828)
                for scheme in ('residential','units'):
                    p=pop[(pop.event_id==event)&(pop.scheme==scheme)].set_index('station_complex_id').reindex(ids)
                    zones=p.cms_zone.to_numpy(str);share=p[f'{group}_smoothed_share'].to_numpy(float)
                    wave=EVENTS[event][1];q=np.ones(len(ids)) if group=='student' else cms.loc[[f'{wave}|linked|{dt}|{group}|{z}' for z in zones],'smoothed_share'].to_numpy(float)
                    tar=target_mass(comp,share,q,zones,'acs' if group=='student' else 'hybrid')
                    w[f'{scheme}_factor']=weights(tar,base,support,True)[0]
                rows.append(w)
    weights_all=pd.concat(rows,ignore_index=True);weights_all.to_parquet(DEST/'residential_calibration_weights.parquet',index=False,compression='zstd')
    panel=load_panel().merge(weights_all[KEYS+['residential_factor','units_factor']],on=KEYS,how='left',validate='many_to_one')
    coefs=[];changes=[];levels=[]
    for model in ('local_main','pair_local_main'):
        for group in GROUPS:
            frame=panel[(panel.model==model)&(panel.group==group)].copy()
            for label,z in [('pooled',frame),*((event,frame[frame.event_id.eq(event)]) for event in MAIN)]:
                fits={};old_method='acs_only' if group=='student' else 'primary'
                for factor in (old_method,'residential_factor','units_factor'):
                    fit=design(z,TERMS,(z.weight*z[factor]).to_numpy(float))
                    if fit is not None:
                        fits[factor]=fit;coefs.extend(coefficient_rows(fit,dict(model=model,group=group,event_scope=label,method=factor,rows=len(z))))
                for factor in ('residential_factor','units_factor'):
                    if old_method in fits and factor in fits:
                        changes.extend(coefficient_rows(delta_fit(fits[old_method],fits[factor]),dict(model=model,group=group,event_scope=label,method=factor,rows=len(z))))
    raw=pd.concat([pd.read_parquet(ROOT/'data/stage3/model_panel'/f'{e}.parquet') for e in MAIN],ignore_index=True)
    raw.station_complex_id=raw.station_complex_id.astype(str);raw['daytype']=np.where(raw.timestamp_local.dt.dayofweek.ge(5),'weekend','weekday')
    # Include the same event-specific network controls with the existing data support.
    roster=pd.read_parquet(OUT/'spatial/station_roster.parquet');roster.station_complex_id=roster.station_complex_id.astype(str)
    cells=np.floor(xy(roster)/3000).astype(int);roster['spatial_cell']=[f'{a}|{b}' for a,b in cells]
    raw=raw.merge(roster[['event_id','station_complex_id','spatial_cell']],on=['event_id','station_complex_id'],validate='many_to_one')
    exp=raw[raw.group.eq('regular')&raw.phase.eq('shock')].dropna(subset=['qc1000_depth_mm','qc1000_wet_minutes','rain_mm_h','interrupt_share_twohour','delay_share_twohour'])
    common_stations=set.intersection(*(set(exp.loc[exp.event_id.eq(event),'station_complex_id']) for event in MAIN))
    assert len(common_stations)==32
    for spec in (Spec('network_main',local=False,terms=(RAIN,INTERRUPT,DELAY)),Spec('local_main')):
        for group in GROUPS:
            frame=fit_data(raw,spec,group).merge(weights_all,on=KEYS,validate='many_to_one');frame=frame[frame.common_support]
            for event in MAIN:
                if spec.name=='network_main':
                    ev=frame[frame.event_id.eq(event)];ev=ev[ev.spatial_cell.notna()]
                    for method in ('acs_only' if group=='student' else 'primary','residential_factor','units_factor'):
                        fit=design(ev,spec.terms,(ev.weight*ev[method]).to_numpy(float))
                        if fit is not None:coefs.extend(coefficient_rows(fit,dict(model=spec.name,group=group,event_scope=event,method=method,rows=len(ev))))
                for label in ('focus_day','shock'):
                    z=period(frame,event,label);raw_ri=ratio(z)
                    for method in ('acs_only' if group=='student' else 'primary','residential_factor','units_factor'):
                        ri=ratio(z,method);levels.append(dict(event_id=event,group=group,period=label,model=spec.name,method=method,rows=len(z),raw_ri=raw_ri,calibrated_ri=ri,delta_pp=100*(ri-raw_ri)))
                        if spec.name=='local_main':
                            c=z[z.station_complex_id.isin(common_stations)];cr=ratio(c);ci=ratio(c,method)
                            levels.append(dict(event_id=event,group=group,period=label,model='local_common',method=method,rows=len(c),raw_ri=cr,calibrated_ri=ci,delta_pp=100*(ci-cr)))
    write(pd.DataFrame(coefs),'residential_coefficients.csv');write(pd.DataFrame(changes),'residential_coefficient_changes.csv');write(pd.DataFrame(levels),'residential_ri_sensitivity.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','footprints','spatial','recalibrate']);a=parser.parse_args()
    {'prepare':prepare,'footprints':download_footprints,'spatial':spatial,'recalibrate':recalibrate}[a.action]()
