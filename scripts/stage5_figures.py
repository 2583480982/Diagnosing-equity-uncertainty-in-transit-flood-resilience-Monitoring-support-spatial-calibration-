"""Integrated-model figures on fixed comparison samples."""
from datetime import datetime, timezone

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from stage1_download import sha256, write_json
from stage4_population import EVENTS,GROUPS
from stage5_integrated import DEST

FIGURES=DEST/"figures"
LABELS=dict(zip(GROUPS,["Senior / disability","Fair Fares","Student"]))
COLORS=dict(zip(GROUPS,["#B34841","#B27C25","#246D9A"]))
METHODS={"raw":("Original","#48515B","o"),"acs_only":("ACS","#3982A7","s"),"cms_only":("CMS","#518568","^"),"primary":("ACS–CMS","#BA5B3F","D")}
PANELS=[("local_main","wet_fraction_hour","A  Local inundation duration","pp per 60 wet minutes"),
        ("pair_local_main","wet_fraction_hour","B  Matched fare-group contrast","pp difference per 60 wet minutes"),
        ("network_four","interrupt_route_share","C  Network interruption alerts","pp for route share 0 → 1")]


def save(fig,name):
    p=FIGURES/name;fig.savefig(p,dpi=250,bbox_inches="tight",facecolor="white");plt.close(fig);return p


def dot(ax,row,y,c,marker="o"):
    val=row.coefficient_pp;lo=row.station_ci_lower_pp;hi=row.station_ci_upper_pp
    ax.errorbar(val,y,xerr=[[val-lo],[hi-val]],fmt=marker,color=c,capsize=2.7,markersize=5,lw=1.4)


def main():
    FIGURES.mkdir(exist_ok=True); plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    c=pd.read_csv(DEST/"integrated_coefficients.csv"); delta=pd.read_csv(DEST/"coefficient_changes.csv")
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.4),layout="constrained")
    for ax,(model,term,title,xlabel) in zip(axes,PANELS):
        ax.axvline(0,color="#868C90",ls="--",lw=.9); ax.grid(axis="x",alpha=.18)
        for y,g in zip([2,1,0],GROUPS):
            rows=c[(c.model==model)&(c.term==term)&(c.group==g)].set_index("method")
            for off,(m,(label,color,marker)) in zip([.24,.08,-.08,-.24],METHODS.items()):
                if m in rows.index: dot(ax,rows.loc[m],y+off,color,marker)
        ax.set_yticks([2,1,0],list(LABELS.values()));ax.set_ylim(-.5,2.5);ax.set_title(title,loc="left",fontsize=10.5,weight="bold");ax.set_xlabel(xlabel,fontsize=9)
    handles=[Line2D([0],[0],color=v[1],marker=v[2],lw=1.3,label=v[0]) for v in METHODS.values()]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False);fig.suptitle("Flood-response estimates across common-support calibration targets",weight="bold",fontsize=14)
    paths=[save(fig,"integrated_effects.png")]

    fig,axes=plt.subplots(1,3,figsize=(12.7,3.5),layout="constrained")
    for ax,(model,term,title,xlabel) in zip(axes,PANELS):
        ax.axvline(0,color="#868C90",ls="--",lw=.9);ax.grid(axis="x",alpha=.18)
        for y,g in zip([2,1,0],GROUPS):
            m="acs_only" if g=="student" else "primary"
            row=delta[(delta.model==model)&(delta.term==term)&(delta.group==g)&(delta.method==m)].iloc[0]
            dot(ax,row,y,COLORS[g])
        ax.set_yticks([2,1,0],list(LABELS.values()));ax.set_ylim(-.5,2.5);ax.set_title(title,loc="left",fontsize=10,weight="bold");ax.set_xlabel("Calibrated − original slope (pp)")
    fig.suptitle("Paired estimator differences on identical station-hours",weight="bold",fontsize=13)
    paths.append(save(fig,"coefficient_changes.png"))

    cover=pd.read_csv(DEST/"coverage_contrast.csv").query('period=="focus_day"')
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.2),layout="constrained")
    for j,event in enumerate(["2023-09-29_ophelia","2025-07-14_storm"]):
        x=cover[cover.event_id.eq(event)].set_index("group").loc[list(GROUPS)]
        ax=axes[0,j]; yy=np.arange(3); ax.axvline(0,color="#999",lw=.9)
        ax.barh(yy-.15,x.network_delta_pp,height=.26,color="#406E8C",label="Network")
        ax.barh(yy+.15,x.local_delta_pp,height=.26,color="#C46C46",label="QC-monitored sample")
        ax.set_yticks(yy,list(LABELS.values()));ax.invert_yaxis();ax.set_xlim(-4.5,5);ax.set_title(event[:10],loc="left",weight="bold");ax.set_xlabel("Change in RI after calibration (pp)")
        ax=axes[1,j];ax.barh(yy,100*x.local_baseline_share_raw,color=[COLORS[g] for g in GROUPS],height=.48)
        for k,v in enumerate(100*x.local_baseline_share_raw):ax.text(v+1,k,f"{v:.1f}%",va="center",fontsize=9)
        ax.set_yticks(yy,list(LABELS.values()));ax.invert_yaxis();ax.set_xlim(0,65);ax.set_xlabel("Network normal entries retained by QC sample (%)");ax.grid(axis="x",alpha=.18)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Monitoring coverage changes the spatial calibration estimand",fontsize=14,weight="bold")
    paths.append(save(fig,"monitoring_scope.png"))

    hourly=pd.read_parquet(DEST/"hourly_ri.parquet"); hourly=hourly[hourly.model.eq("network_four")]
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout="constrained",sharey=True)
    for ax,event in zip(axes.flat,EVENTS):
        xx=hourly[hourly.event_id.eq(event)]; start=pd.Timestamp(event[:10]);
        # 2023 shock begins one day earlier than the event ID/focus date.
        if event.startswith("2023"):start-=pd.Timedelta(days=1)
        ax.axhline(1,color="#888",ls=":",lw=.9);ax.grid(alpha=.14)
        for group in GROUPS:
            for method,ls in [("raw","--"),("acs_only" if group=="student" else "primary","-")]:
                z=xx[xx.group.eq(group)&xx.method.eq(method)].sort_values("timestamp_local").set_index("timestamp_local")
                if z.empty:continue
                full=pd.date_range(start,xx.timestamp_local.max(),freq="h")
                z=z.reindex(full);ax.plot((z.index-start).total_seconds()/3600,z.ri,ls=ls,color=COLORS[group],lw=1.4)
        ax.set_title(event[:10],loc="left",weight="bold");ax.set_xlabel("Hours from shock-window start");ax.set_ylabel("RI (normal hourly entries ≥ 5)")
    fig.legend(handles=[Line2D([0],[0],color=COLORS[g],label=LABELS[g]) for g in GROUPS]+[Line2D([0],[0],color="#555",ls="--",label="Original"),Line2D([0],[0],color="#555",ls="-",label="Calibrated")],loc="outside lower center",frameon=False,ncol=5,fontsize=9)
    fig.suptitle("Network hourly ridership resilience across four events",weight="bold",fontsize=14)
    paths.append(save(fig,"hourly_network_resilience.png"))

    sc=pd.read_csv(DEST/"capture_response_scenarios.csv");sc=sc[(sc.capture_exposure=="wet_fraction_hour")&(sc.term=="wet_fraction_hour")]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained",sharey=True)
    for ax,model,title in zip(axes,["local_main","pair_local_main"],["A  Group response","B  Contrast relative to regular fare"]):
        ax.axhline(0,color="#888",ls="--",lw=.9);ax.axvline(1,color="#888",ls=":",lw=.9)
        for g in GROUPS:
            z=sc[(sc.model==model)&(sc.group==g)].sort_values("capture_at_full_exposure")
            ax.plot(z.capture_at_full_exposure,z.coefficient_pp,marker="o",color=COLORS[g],label=LABELS[g]);ax.fill_between(z.capture_at_full_exposure,z.station_ci_lower_pp,z.station_ci_upper_pp,color=COLORS[g],alpha=.10)
        ax.set_xticks([.8,1,1.2]);ax.set_xlabel("Assumed capture ratio at 60 min inundation");ax.set_title(title,loc="left",weight="bold");ax.grid(alpha=.15)
    axes[0].set_ylabel("RI association (pp per 60 wet minutes)");fig.legend(handles=[Line2D([0],[0],color=COLORS[g],marker="o",label=LABELS[g]) for g in GROUPS],loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("Sensitivity to exposure-dependent fare capture",weight="bold",fontsize=13)
    paths.append(save(fig,"capture_response_sensitivity.png"))

    write_json(FIGURES/"manifest.json",{"utc":datetime.now(timezone.utc).isoformat(),"outputs":{p.name:sha256(p) for p in paths}})


if __name__=="__main__":main()
