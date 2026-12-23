"""Population and household allocation with non-overlapping catchment mass."""
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import CRS, xy

DEST = ROOT / "data/stage4"
SPATIAL = OUT / "spatial"
RADII = (500, 800, 1000)
DRAWS = 300
SEED = 271828
EVENTS = {"2021-09-01_ida": (2021, 2022), "2023-09-29_ophelia": (2023, 2022),
          "2024-08-18_storm": (2024, 2024), "2025-07-14_storm": (2024, 2024)}
GROUPS = ("senior_disability", "fair_fares", "student")
# Each numerator and complement uses disjoint published cells.
FEATURES = {
    "senior_disability": ("B18101", "tract", [10,13,15,18,29,32,34,37], [11,14,30,33]),
    "fair_fares": ("B19001", "bg", list(range(2,6)), list(range(6,18))),
    "student": ("B14001", "tract", [4,5,6,7], [3,8,9,10]),
    "under5": ("B01001", "bg", [3,27], list(range(4,26))+list(range(28,50))),
    "poverty150": ("C17002", "bg", [2,3,4,5], [6,7,8]),
    "no_vehicle": ("B25044", "bg", [3,10], [4,5,6,7,8,11,12,13,14,15]),
}


def write(frame, name):
    path = DEST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".part")
    if path.suffix == ".csv":
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    else:
        frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def cells(frame, table, numbers, kind):
    values = frame[[f"{table}_{kind}{n:03}" for n in numbers]].apply(pd.to_numeric, errors="coerce")
    values = values.mask(values < 0)
    if values.isna().any().any():
        raise ValueError(f"Missing/suppressed required ACS cells in {table} {kind}")
    return values.to_numpy(float)


def source_features(year):
    frames = {}
    for i, (name, (table, geography, num, rest)) in enumerate(FEATURES.items()):
        frame = pd.read_parquet(OUT/"acs"/str(year)/f"{table}.parquet")
        ids = frame.GEOID.astype(str).to_numpy()
        n = cells(frame, table, num, "E").sum(axis=1)
        c = cells(frame, table, rest, "E").sum(axis=1)
        n_se = np.sqrt((cells(frame, table, num, "M")**2).sum(axis=1))/1.645
        c_se = np.sqrt((cells(frame, table, rest, "M")**2).sum(axis=1))/1.645
        rng = np.random.default_rng(SEED+year*17+i)
        ns = np.maximum(0, rng.normal(n[:,None], n_se[:,None], size=(len(n),DRAWS)))
        cs = np.maximum(0, rng.normal(c[:,None], c_se[:,None], size=(len(c),DRAWS)))
        empty = (n+c)==0
        ns[empty] = 0; cs[empty] = 0
        frames[name] = (geography, ids, n, c, ns, cs)
    return frames


def allocation(stations, candidates, geo, radius):
    station_ids = stations.station_complex_id.astype(str).tolist()
    # The true area of the buffer union is computed within each block group.
    buffer_union = shapely.union_all(shapely.buffer(shapely.points(xy(stations)),radius,quad_segs=16))
    geoms = geo.geometry.to_numpy()
    areas = shapely.area(geoms)
    hit = shapely.intersects(geoms,buffer_union)
    covered = np.zeros(len(geo))
    covered[hit] = shapely.area(shapely.intersection(geoms[hit],buffer_union))
    fractions = np.divide(covered,areas,out=np.zeros_like(covered),where=areas>0).clip(0,1)
    area_table = pd.DataFrame({"GEOID":geo.GEOID.to_numpy(),"union_area":covered,"area":areas,"union_fraction":fractions})
    area_table["tract_geoid"] = area_table.GEOID.str[:11]
    tract = area_table.groupby("tract_geoid",as_index=False)[["union_area","area"]].sum()
    tract["union_fraction"] = (tract.union_area/tract.area).clip(0,1)
    col = f"overlap_{radius}m_m2"
    frame = candidates.loc[candidates[col].gt(0),["station_complex_id","GEOID","tract_geoid",col]].copy()
    data = []
    for name, key, coverage in [("bg","GEOID",area_table),("tract","tract_geoid",tract)]:
        overlaps = frame.groupby(["station_complex_id",key],as_index=False)[col].sum()
        overlaps = overlaps.merge(coverage[[key,"union_fraction"]],on=key,validate="many_to_one")
        overlaps["allocation_fraction"] = overlaps[col]/overlaps.groupby(key)[col].transform("sum")*overlaps.union_fraction
        overlaps = overlaps.rename(columns={key:"source_geoid",col:"overlap_m2"})
        overlaps["geography"] = name
        overlaps["station_complex_id"] = overlaps.station_complex_id.astype(str)
        assert overlaps.station_complex_id.isin(station_ids).all()
        data.append(overlaps)
    return pd.concat(data,ignore_index=True), area_table, tract


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    roster = pd.read_parquet(SPATIAL/"station_roster.parquet")
    roster["station_complex_id"] = roster.station_complex_id.astype(str)
    zones = pd.read_parquet(SPATIAL/"station_cms_zone.parquet")
    zones["station_complex_id"] = zones.station_complex_id.astype(str)
    roster = roster.merge(zones,on=["event_id","station_complex_id"],validate="one_to_one")
    candidates = pd.read_parquet(SPATIAL/"station_block_group_catchments.parquet")
    candidates["station_complex_id"] = candidates.station_complex_id.astype(str)
    feature_cache = {}; geo_cache = {}
    results=[]; coverage_rows=[]; allocation_rows=[]; samples={}
    for event,(year,_) in EVENTS.items():
        if year not in feature_cache:
            feature_cache[year] = source_features(year)
            geo = gpd.read_parquet(OUT/"acs"/str(year)/"nyc_block_groups.geoparquet")[["GEOID","geometry"]].to_crs(CRS)
            geo.geometry = geo.geometry.make_valid()
            geo_cache[year] = geo
        stations = roster[roster.event_id.eq(event)].sort_values("station_complex_id").reset_index(drop=True)
        event_candidates = candidates[candidates.event_id.eq(event)]
        for radius in RADII:
            allocated,_,_ = allocation(stations,event_candidates,geo_cache[year],radius)
            allocated.insert(0,"event_id",event); allocated["radius_m"] = radius
            allocation_rows.append(allocated)
            out = stations[["event_id","station_complex_id","station_complex","borough","latitude","longitude","cms_zone"]].copy()
            out["radius_m"] = radius; out["acs_year"] = year
            ri = {sid:i for i,sid in enumerate(out.station_complex_id)}
            for name,(geography,ids,n,c,ns,cs) in feature_cache[year].items():
                match = allocated[allocated.geography.eq(geography)]
                columns = {geo_id:i for i,geo_id in enumerate(ids)}
                a = sp.coo_matrix((match.allocation_fraction,(match.station_complex_id.map(ri),match.source_geoid.map(columns))),shape=(len(out),len(ids))).tocsr()
                assert np.max(np.asarray(a.sum(axis=0))) <= 1+1e-8
                numerator = a@n; denominator = a@(n+c)
                np.testing.assert_allclose(numerator.sum(),np.asarray(a.sum(axis=0)).ravel()@n,rtol=1e-10)
                out[f"{name}_mass"] = numerator; out[f"{name}_universe"] = denominator
                out[f"{name}_share"] = np.divide(numerator,denominator,out=np.full(len(out),np.nan),where=denominator>0)
                coverage_rows.append({"event_id":event,"radius_m":radius,"feature":name,
                        "city_target":n.sum(),"city_universe":(n+c).sum(),"covered_target":numerator.sum(),
                        "covered_universe":denominator.sum(),"target_coverage":numerator.sum()/n.sum(),
                        "universe_coverage":denominator.sum()/(n+c).sum()})
                if name in GROUPS:
                    # 200 allocated residents/households shrink station prevalence toward its zone mean.
                    nd, dd = a@ns, a@(ns+cs)
                    zone_codes = pd.Categorical(out.cms_zone).codes
                    for z in np.unique(zone_codes):
                        mask=zone_codes==z
                        zone_prior = nd[mask].sum(axis=0)/np.maximum(dd[mask].sum(axis=0),1)
                        nd[mask] = nd[mask]+200*zone_prior
                        dd[mask] = dd[mask]+200
                    samples[f"{event}_{radius}_{name}"] = np.divide(nd,dd,out=np.zeros_like(nd),where=dd>0).astype(np.float32)
                    out[f"{name}_smoothed_share"] = (out[f"{name}_mass"]+200*out.cms_zone.map(out.groupby("cms_zone")[f"{name}_mass"].sum()/out.groupby("cms_zone")[f"{name}_universe"].sum()))/(out[f"{name}_universe"]+200)
            results.append(out)
            print(event,radius,"population allocation",flush=True)
    write(pd.concat(results,ignore_index=True),"acs_station_priors.parquet")
    write(pd.DataFrame(coverage_rows),"acs_population_coverage.csv")
    write(pd.concat(allocation_rows,ignore_index=True),"acs_source_allocation.parquet")
    path=DEST/"acs_share_draws.npz"
    np.savez_compressed(path,**samples)
    write_json(DEST/"population_manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"draws":DRAWS,"seed":SEED,"radii_m":list(RADII),"outputs":{name:sha256(DEST/name) for name in ["acs_station_priors.parquet","acs_population_coverage.csv","acs_source_allocation.parquet","acs_share_draws.npz"]}})


if __name__=="__main__":
    main()
