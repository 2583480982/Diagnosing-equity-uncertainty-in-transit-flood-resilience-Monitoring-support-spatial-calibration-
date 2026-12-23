"""Spatial representation, calibrated RI and exposure coverage figures."""
from datetime import datetime, timezone

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from stage1_download import OUT, sha256, write_json
from stage4_population import DEST, EVENTS, GROUPS
from stage1_spatial import CRS, xy

LABELS={"senior_disability":"Senior / disability","fair_fares":"Fair Fares","student":"Student","under5":"Under age 5"}
COLORS={"senior_disability":"#B34841","fair_fares":"#B27C25","student":"#246D9A","under5":"#78838A"}
FIGURES=DEST/"figures"


def save(fig,name):
    path=FIGURES/name; fig.savefig(path,dpi=250,bbox_inches="tight",facecolor="white"); plt.close(fig); return path


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    results=pd.read_csv(DEST/"calibrated_resilience.csv").query('specification=="primary" and period=="focus_day"')
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.3),layout="constrained",sharex=True)
    for ax,event in zip(axes.flat,EVENTS):
        x=results[results.event_id.eq(event)].set_index("group").loc[list(GROUPS)]
        ax.axvline(1,ls="--",lw=.9,color="#77828A")
        for y,(g,row) in zip([2,1,0],x.iterrows()):
            if row.status=="low_support":
                ax.text(.52,y,"Insufficient support",color="#78838A",va="center",fontsize=9); continue
            c=COLORS[g]; ax.plot([row.raw_ri_supported,row.calibrated_ri],[y,y],color=c,lw=1.3,alpha=.7)
            ax.scatter(row.raw_ri_supported,y,facecolors="white",edgecolors=c,s=48,zorder=3)
            ax.errorbar(row.calibrated_ri,y,xerr=[[max(0,row.calibrated_ri-row.q025)],[max(0,row.q975-row.calibrated_ri)]],fmt="o",color=c,capsize=3,zorder=4)
        ax.set_yticks([2,1,0],list(LABELS[g] for g in GROUPS))
        ax.set_ylim(-.5,2.5); ax.set_xlim(.45,1.13); ax.grid(axis="x",alpha=.2); ax.set_title(event[:10],loc="left",weight="bold")
        ax.set_xlabel("Ridership resilience index (RI)")
    fig.suptitle("Focus-day resilience before and after spatial calibration",weight="bold",fontsize=14)
    axes[0,0].scatter([],[],facecolor="white",edgecolor="#444",label="Original RI (supported sample)")
    axes[0,0].scatter([],[],color="#444",label="Calibrated (propagated prior interval)")
    axes[0,0].legend(loc="lower right",fontsize=7,frameon=False)
    paths=[save(fig,"focus_day_calibration.png")]

    w=pd.read_parquet(DEST/"station_calibration_weights.parquet")
    p=pd.read_parquet(DEST/"acs_station_priors.parquet").query('radius_m==800 and event_id=="2023-09-29_ophelia"')
    p.station_complex_id=p.station_complex_id.astype(str); w.station_complex_id=w.station_complex_id.astype(str)
    boundary=gpd.read_parquet(OUT/"acs/2023/nyc_block_groups.geoparquet")[["COUNTYFP","geometry"]].to_crs(CRS)
    boundary.geometry=boundary.geometry.make_valid(); border=boundary.dissolve(by="COUNTYFP")
    fig,axes=plt.subplots(1,3,figsize=(12,5.2),layout="constrained")
    norm=TwoSlopeNorm(vmin=np.log2(.2),vcenter=0,vmax=np.log2(5))
    for ax,g in zip(axes,GROUPS):
        border.plot(ax=ax,facecolor="#F1F2F1",edgecolor="#B4B9BE",linewidth=.5)
        v=w[(w.event_id=="2023-09-29_ophelia")&(w.daytype=="weekday")&(w.group==g)].merge(p[["station_complex_id","longitude","latitude"]],on="station_complex_id",validate="one_to_one")
        coords=xy(v); mask=v.support.to_numpy(bool)
        ax.scatter(coords[~mask,0],coords[~mask,1],color="#B7BBC0",s=6,alpha=.7)
        points=ax.scatter(coords[mask,0],coords[mask,1],c=np.log2(v.loc[mask,"weight"]),cmap="RdBu_r",norm=norm,s=11,edgecolor="white",linewidth=.2)
        ax.set_title(LABELS[g],loc="left",weight="bold"); ax.set_axis_off()
    cb=fig.colorbar(points,ax=axes,shrink=.65,location="bottom",pad=.03,ticks=[np.log2(.2),-1,0,1,np.log2(5)])
    cb.ax.set_xticklabels(["0.2×","0.5×","1×","2×","5×"]); cb.set_label("Relative calibration weight (log₂ scale)")
    fig.suptitle("Spatial calibration of fare proxies · 29 September 2023",weight="bold",fontsize=14)
    paths.append(save(fig,"station_calibration_map.png"))

    contributions=pd.read_parquet(DEST/"station_period_contributions.parquet")
    contributions=contributions[(contributions.event_id=="2023-09-29_ophelia")&(contributions.period=="focus_day")].copy()
    contributions.station_complex_id=contributions.station_complex_id.astype(str)
    limit=.4
    fig,axes=plt.subplots(1,3,figsize=(12,5.2),layout="constrained")
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    for ax,g in zip(axes,GROUPS):
        border.plot(ax=ax,facecolor="#F1F2F1",edgecolor="#B4B9BE",linewidth=.5)
        v=contributions[contributions.group.eq(g)].merge(p[["station_complex_id","longitude","latitude"]],on="station_complex_id",validate="one_to_one")
        coords=xy(v)
        points=ax.scatter(coords[:,0],coords[:,1],c=v.delta_contribution_pp,cmap="RdBu_r",norm=norm,s=13,edgecolor="white",linewidth=.2)
        ax.set_title(f"{LABELS[g]} ({v.delta_contribution_pp.sum():+.2f} pp total)",loc="left",fontsize=10,weight="bold"); ax.set_axis_off()
    cb=fig.colorbar(points,ax=axes,shrink=.65,location="bottom",pad=.03,extend="both")
    cb.set_label("Station contribution to aggregate RI change (percentage points)")
    fig.suptitle("Spatial contribution to calibrated RI · 29 September 2023",weight="bold",fontsize=14)
    paths.append(save(fig,"station_ri_contribution_map.png"))

    cover=pd.read_csv(DEST/"acs_population_coverage.csv").query('radius_m==800')
    monitor=pd.read_csv(DEST/"monitor_population_coverage.csv")
    fig,axes=plt.subplots(1,2,figsize=(10.4,4),layout="constrained")
    gs=[*GROUPS,"under5"]; xx=np.arange(4)
    cover_labels={"senior_disability":"Senior / disability","fair_fares":"Income <$25k households","student":"K–12 enrollment","under5":"Under age 5"}
    for g in gs:
        c=cover[cover.feature.eq(g)].set_index("event_id").loc[list(EVENTS)]
        m=monitor[monitor.feature.eq(g)].set_index("event_id").loc[list(EVENTS)]
        axes[0].plot(xx,100*c.target_coverage,marker="o",color=COLORS[g],label=cover_labels[g])
        axes[1].plot(xx,100*m.monitored_allocated_target_share,marker="o",color=COLORS[g])
    for ax,title in zip(axes,["Residential mass within subway catchments","Allocated mass at QC-monitored stations"]):
        ax.set_xticks(xx,["2021","2023","2024","2025"]); ax.set_ylim(0,100); ax.set_ylabel("Target mass (%)"); ax.set_title(title,fontsize=10,weight="bold",loc="left"); ax.grid(axis="y",alpha=.2)
    axes[0].legend(loc="lower center",fontsize=8,frameon=False)
    fig.suptitle("Population geography and OTTER spatial coverage",fontsize=14,weight="bold")
    paths.append(save(fig,"population_monitor_coverage.png"))

    scenarios=pd.read_csv(DEST/"capture_scenarios.csv").query('event_id=="2023-09-29_ophelia" and period=="focus_day"')
    fig,ax=plt.subplots(figsize=(7.3,4),layout="constrained")
    for g in GROUPS:
        v=scenarios[scenarios.group.eq(g)].sort_values("relative_capture")
        ax.plot(v.relative_capture,v.scenario_ri,marker="o",color=COLORS[g],label=LABELS[g]); ax.fill_between(v.relative_capture,v.q025,v.q975,color=COLORS[g],alpha=.13)
    ax.axvline(1,color="#78838A",ls="--",lw=.9); ax.axhline(1,color="#78838A",ls=":",lw=.9)
    ax.set_xticks([.8,1,1.2]); ax.set_xlabel("Disaster / normal fare-proxy capture ratio (assumed)"); ax.set_ylabel("Scenario RI"); ax.grid(alpha=.2);ax.legend(frameon=False)
    ax.set_title("Capture uncertainty · 29 September 2023",loc="left",weight="bold",fontsize=13)
    paths.append(save(fig,"capture_sensitivity.png"))
    write_json(FIGURES/"manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"outputs":{p.name:sha256(p) for p in paths}})


if __name__=="__main__":
    main()
