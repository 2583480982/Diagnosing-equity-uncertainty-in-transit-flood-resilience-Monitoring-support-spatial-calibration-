"""Household-bootstrap priors from adult CMS subway-linked journeys."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from stage1_download import OUT, sha256, write_json
from stage4_population import DEST, DRAWS, SEED, write

ADULT_GROUPS = ("senior_disability", "fair_fares")


def prepare(year):
    root=OUT/"cms"/str(year)
    p=pd.read_parquet(root/"person.parquet")
    h=pd.read_parquet(root/"household.parquet",columns=["hh_id","income_broad"])
    t=pd.read_parquet(root/"trip.parquet")
    p=p.merge(h,on="hh_id",how="left",validate="many_to_one")
    age=pd.to_numeric(p.age,errors="coerce")
    if year==2022:
        disabled=p.disability.eq("1"); known=p.disability.isin(["0","1"])
    else:
        disabled=p[[f"disability_{k}" for k in range(1,5)]].eq("1").any(axis=1)
        known=disabled|p.disability_996.eq("1")
    p["senior_disability"]=(age.ge(9)|disabled).astype(float).where(age.ge(9)|known)
    p["fair_fares"]=(age.between(4,8)&p.income_broad.eq("1")).astype(float).where(age.ge(9)|p.income_broad.isin([str(k) for k in range(1,9)]))
    p["adult"] = age.between(4,11)&p.is_participant.eq("1")
    t=t.merge(p[["hh_id","person_id","adult",*ADULT_GROUPS]],on=["hh_id","person_id"],validate="many_to_one")
    t["city_w"]=pd.to_numeric(t.trip_weight_citywide,errors="coerce")
    t["zone_w"]=pd.to_numeric(t["trip_weight" if year==2022 else "trip_weight_zonal"],errors="coerce")
    mode="mode_priority_nyc" if year==2022 else "mode_priority"
    leg="linked_leg_num" if year==2022 else "leg_num"
    t=t[t.adult & t.day_is_complete.eq("1") & t.city_w.gt(0) & t.zone_w.gt(0)].copy()
    t["zone"]=t.o_cms_zone
    if year==2024:
        codebook=pd.read_csv(OUT/"metadata/cms_zone_codebook.csv",dtype=str)
        cb=codebook[(codebook.year=="2024")&(codebook.field=="o_cms_zone")]
        mapping=cb.drop_duplicates("code").set_index("code").spatial_zone_name.to_dict()
        t["zone"]=t.zone.map(mapping)
    t["daytype"]=np.where(t.travel_dow.isin(["6","7"]),"weekend","weekday")
    t["linked_id"]=t.linked_trip_id.fillna(t.trip_id).replace("995",pd.NA).fillna(t.trip_id)
    t["leg_order"]=pd.to_numeric(t[leg],errors="coerce")
    subway=t[t[mode].eq("30")].sort_values(["hh_id","person_id","day_id","linked_id","leg_order","trip_id"])
    linked=subway.drop_duplicates(["hh_id","person_id","day_id","linked_id"],keep="first")
    return linked,subway


def summaries(year, trip, mode, zones):
    household_ids=sorted(trip.hh_id.unique())
    rng=np.random.default_rng(SEED+year)
    multipliers=rng.exponential(1,size=(len(household_ids),DRAWS))
    rows=[]; draws={}
    for daytype in ["weekday","weekend"]:
        day=trip[trip.daytype.eq(daytype)]
        for group in ADULT_GROUPS:
            def aggregate(x,w):
                known=x[group].notna()
                valid=x[known].copy(); valid["weighted_group"]=valid[w]*valid[group]
                a=valid.groupby("hh_id")[[w,"weighted_group"]].sum().reindex(household_ids,fill_value=0).to_numpy(dtype=float)
                denom,numer=a.T; total=denom.sum()
                kish=total**2/max(np.dot(denom,denom),1)
                point=numer.sum()/total if total else np.nan
                boot=np.divide(numer@multipliers,denom@multipliers,out=np.full(DRAWS,np.nan),where=(denom@multipliers)>0)
                return point,boot,kish,int(known.sum()),int((denom>0).sum()),total/x[w].sum() if x[w].sum()>0 else np.nan
            city,city_draw,kcity,ncity,hcity,knowncity=aggregate(day,"city_w")
            for zone in ["CITY",*zones]:
                if zone=="CITY":
                    raw,boot,kish,n,nh,known=city,city_draw,kcity,ncity,hcity,knowncity
                    smooth,smooth_draw=city,city_draw
                else:
                    raw,boot,kish,n,nh,known=aggregate(day[day.zone.eq(zone)],"zone_w")
                    shrink=kish/(kish+30)
                    smooth=(shrink*raw+(1-shrink)*city) if kish else city
                    smooth_draw=shrink*np.nan_to_num(boot,nan=0)+(1-shrink)*city_draw
                key=f"{year}|{mode}|{daytype}|{group}|{zone}"
                draws[key]=smooth_draw.astype(np.float32)
                rows.append({"profile_id":key,"cms_year":year,"mode":mode,"daytype":daytype,"group":group,
                    "cms_zone":zone,"n_journeys_known":n,"households":nh,"household_kish":kish,
                    "known_weight_fraction":known,"raw_share":raw,"smoothed_share":smooth,
                    "q025":np.quantile(smooth_draw,.025),"q975":np.quantile(smooth_draw,.975)})
    return rows,draws


def main():
    zones=sorted(pd.read_parquet(OUT/"spatial/station_cms_zone.parquet").cms_zone.unique())
    rows=[]; draws={}; diagnostics=[]
    for year in [2022,2024]:
        linked,segments=prepare(year)
        for mode,trip in [("linked",linked),("segments",segments)]:
            summary,boot=summaries(year,trip,mode,zones)
            rows.extend(summary); draws.update(boot)
            diagnostics.append({"cms_year":year,"mode":mode,"subway_records":len(trip),"households":trip.hh_id.nunique(),
                "known_origin_zone_records":trip.zone.isin(zones).sum(),"cityweight_total":trip.city_w.sum(),"zoneweight_total":trip.zone_w.sum()})
        print(year, "adult linked subway journeys",len(linked), "subway rows",len(segments),flush=True)
    write(pd.DataFrame(rows),"cms_subway_priors.csv")
    write(pd.DataFrame(diagnostics),"cms_sample_diagnostics.csv")
    np.savez_compressed(DEST/"cms_share_draws.npz",**draws)
    write_json(DEST/"cms_manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"draws":DRAWS,"household_shrinkage":30,
              "outputs":{name:sha256(DEST/name) for name in ["cms_subway_priors.csv","cms_sample_diagnostics.csv","cms_share_draws.npz"]}})


if __name__=="__main__":
    main()
