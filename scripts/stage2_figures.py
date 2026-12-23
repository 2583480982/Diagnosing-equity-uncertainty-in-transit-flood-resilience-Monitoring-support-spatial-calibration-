"""Figures and descriptive storm-hour summaries (stage 2)."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
from matplotlib.lines import Line2D
from matplotlib.dates import DateFormatter, HourLocator, DayLocator
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from stage1_download import ROOT, OUT, sha256, write_json
from stage2_resilience import DEST


FIGURES = DEST / "figures"
GROUPS = ["regular", "senior_disability", "fair_fares", "student"]
LABELS = {"regular": "Regular fare", "senior_disability": "Senior / disability", "fair_fares": "Fair Fares", "student": "Student", "all_fares": "All fares"}
COLORS = {"regular": "#386cb0", "senior_disability": "#bd493c", "fair_fares": "#168675", "student": "#a06bc4"}
TITLES = ["2021 · Hurricane Ida", "2023 · September rainstorm", "2024 · August rainstorm", "2025 · July rainstorm"]


def hydrology_windows(events, hourly):
    path = next((ROOT / "data/03_qc_events").rglob("events.parquet"))
    q = pd.read_parquet(path, columns=["sensor_id", "timestamp", "water_depth_mm"])
    q["hour_local"] = q.timestamp.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.floor("h")
    peaks = q.groupby(["hour_local", "sensor_id"]).water_depth_mm.max().reset_index()
    counts = peaks.assign(positive=peaks.water_depth_mm.gt(0), minor=peaks.water_depth_mm.ge(101.6)).groupby("hour_local").agg(
        qc_positive_sensors=("positive", "sum"), qc_minor_sensors=("minor", "sum"), max_qc_depth_mm=("water_depth_mm", "max"))
    result, window_metrics, hours = [], [], []
    for event in events:
        eid = event["event_id"]
        start = pd.Timestamp(event["shock_start_local"])
        end = pd.Timestamp(event["shock_end_local_inclusive"]) + pd.Timedelta(days=1)
        index = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
        frame = counts.reindex(index).rename_axis("timestamp_local").reset_index()
        frame[["qc_positive_sensors", "qc_minor_sensors"]] = frame[["qc_positive_sensors", "qc_minor_sensors"]].fillna(0).astype(int)
        frame.insert(0, "event_id", eid)
        hours.append(frame)
        field = "qc_minor_sensors" if frame.qc_minor_sensors.any() else "qc_positive_sensors"
        # Choose 3 consecutive hours by the largest count of sensor-hours; no ridership outcome enters selection.
        summed = frame[field].rolling(3).sum()
        finish_index = int(summed.idxmax())
        interval_start = frame.timestamp_local.iloc[finish_index-2]
        interval_end = frame.timestamp_local.iloc[finish_index] + pd.Timedelta(hours=1)
        window = frame.iloc[finish_index-2:finish_index+1]
        result.append({"event_id": eid, "impact_start_local": interval_start, "impact_end_local_exclusive": interval_end,
                       "selection_measure": field + "_hours", "sensor_hours": int(summed.iloc[finish_index]),
                       "peak_qc_depth_mm": window.max_qc_depth_mm.max()})
        h = hourly[(hourly.event_id.eq(eid)) & hourly.timestamp_local.ge(interval_start) & hourly.timestamp_local.lt(interval_end)]
        panel = pd.read_parquet(DEST / "hourly_panel" / f"{eid}.parquet",
                                columns=["group", "observed_entries", "baseline_median", "baseline_calendar_only"],
                                filters=[("timestamp_local", ">=", interval_start), ("timestamp_local", "<", interval_end)])
        for group, f in h.groupby("group"):
            expected, observed, supported = f.expected_entries.sum(), f.actual_entries.sum(), f.expected_all_supported.sum()
            coverage = expected/supported if supported else np.nan
            alternative = {}
            group_panel = panel[panel.group.eq(group)]
            for field, label in [("baseline_median", "ri_median"), ("baseline_calendar_only", "ri_calendar_only")]:
                paired = group_panel.observed_entries.notna() & group_panel[field].notna()
                denominator = group_panel.loc[paired, field].sum()
                alternative[label] = group_panel.loc[paired, "observed_entries"].sum()/denominator if denominator else np.nan
            window_metrics.append({"event_id": eid, "group": group, "impact_start_local": interval_start,
                                   "impact_end_local_exclusive": interval_end, "actual_entries": observed, "expected_entries": expected,
                                   "ri": observed/expected if expected else np.nan, "expected_coverage": coverage,
                                   "ri_missing_as_zero": observed/supported if supported else np.nan, **alternative,
                                   "quality_ok": expected >= 20 and coverage >= 0.9 and f.baseline_slot_coverage.mean() >= 0.8})
    windows = pd.DataFrame(result)
    windows.to_csv(DEST / "hydrology_impact_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(window_metrics).to_csv(DEST / "impact_window_ri.csv", index=False, encoding="utf-8-sig")
    pd.concat(hours).to_csv(DEST / "shock_hourly_qc_sensor_counts.csv", index=False, encoding="utf-8-sig")
    return windows


def setup_axes(title, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.7), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.19, wspace=0.14, hspace=0.32)
    fig.suptitle(title, fontsize=19, fontweight="bold", y=0.97)
    fig.text(0.5, 0.925, subtitle, ha="center", fontsize=11, color="#475467")
    return fig, axes


def style_axis(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.axhline(1, color="#4b5563", ls="--", lw=0.9, zorder=1)
    ax.grid(axis="y", color="#e4e7ec", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9ca3af")
    ax.set_axisbelow(True)


def legend(fig, axes, footer):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.067), ncol=4, frameon=False, fontsize=10)
    fig.text(0.5, 0.025, footer, ha="center", fontsize=9, color="#667085")


def daily_plot(events, daily):
    fig, axes = setup_axes("Citywide subway mobility resilience", "Daily observed / normal-baseline entries · 7 days before shock through recovery")
    ymax = 1.0
    for ax, event, title in zip(axes.flat, events, TITLES):
        start = pd.Timestamp(event["shock_start_local"])
        end = pd.Timestamp(event["shock_end_local_inclusive"])
        f = daily[daily.event_id.eq(event["event_id"]) & daily.date.ge(start-pd.Timedelta(days=7))]
        style_axis(ax, title)
        ax.axvspan(start-pd.Timedelta(hours=12), end+pd.Timedelta(hours=12), color="#f6e7d4", alpha=0.7, zorder=0)
        for g in GROUPS:
            x = f[f.group.eq(g)].sort_values("date")
            values = x.ri.where(x.quality_ok & x.holiday.isna())
            if values.notna().any(): ymax = max(ymax, values.max())
            ax.plot(x.date, values, "o-", color=COLORS[g], label=LABELS[g], lw=1.7, ms=3.5)
        ax.xaxis.set_major_locator(DayLocator(interval=3))
        ax.xaxis.set_major_formatter(DateFormatter("%m/%d"))
        if event["event_id"].startswith("2024"):
            ax.text(0.02, 0.95, "Student shock-day baseline < 1 entry", transform=ax.transAxes, va="top", fontsize=8, color="#667085")
    for ax in axes.flat: ax.set_ylim(0, max(1.25, ymax+0.10))
    for ax in axes[:,0]: ax.set_ylabel("RI (1 = baseline)")
    legend(fig, axes, "Shaded = designated shock period. Low-support and holiday values omitted; lines connect consecutive available dates only.")
    fig.savefig(FIGURES / "daily_resilience.png", dpi=220, facecolor="white")
    plt.close(fig)


def hourly_plot(events, hourly, windows):
    fig, axes = setup_axes("Hourly transit response during the shock", "Three-hour moving ratio · peak flood window defined by observed QC sensor-hours")
    ymax = 1.0
    for ax, event, title in zip(axes.flat, events, TITLES):
        eid = event["event_id"]
        start, end = pd.Timestamp(event["shock_start_local"]), pd.Timestamp(event["shock_end_local_inclusive"]) + pd.Timedelta(days=1)
        f = hourly[hourly.event_id.eq(eid) & hourly.timestamp_local.ge(start) & hourly.timestamp_local.lt(end)]
        win = windows[windows.event_id.eq(eid)].iloc[0]
        style_axis(ax, title)
        ax.axvspan(win.impact_start_local, win.impact_end_local_exclusive, color="#f6e7d4", alpha=0.8, zorder=0)
        for g in GROUPS:
            x = f[f.group.eq(g)].sort_values("timestamp_local").set_index("timestamp_local")
            sums = x[["actual_entries", "expected_entries", "expected_all_supported"]].rolling(3, center=True, min_periods=3).sum()
            value = (sums.actual_entries/sums.expected_entries).where(sums.expected_entries.ge(20) & (sums.expected_entries/sums.expected_all_supported).ge(.9))
            if value.notna().any(): ymax = max(ymax, value.max())
            ax.plot(value.index, value, color=COLORS[g], lw=1.8, label=LABELS[g])
        ax.xaxis.set_major_locator(HourLocator(byhour=[0, 6, 12, 18]))
        ax.xaxis.set_major_formatter(DateFormatter("%m/%d\n%H:%M"))
        if event["event_id"].startswith("2024"):
            ax.text(0.02, 0.95, "Student shock-day baseline < 1 entry", transform=ax.transAxes, va="top", fontsize=8, color="#667085")
    for ax in axes.flat: ax.set_ylim(0, max(1.25, ymax+0.10))
    for ax in axes[:,0]: ax.set_ylabel("RI (1 = baseline)")
    legend(fig, axes, "Shaded = selected 3-hour flood observation window. Ratio uses paired, baseline-supported station-hours.")
    fig.savefig(FIGURES / "shock_hourly_resilience.png", dpi=220, facecolor="white")
    plt.close(fig)


def heatmap(events, periods):
    groups = [*GROUPS, "all_fares"]
    x = periods[(periods.scope == "city") & (periods.period == "focus_day")]
    values = x.pivot(index="event_id", columns="group", values="ri").reindex(index=[e["event_id"] for e in events], columns=groups)
    good = x.pivot(index="event_id", columns="group", values="quality_ok").reindex(index=values.index, columns=values.columns)
    data = values.where(good).to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5.3), facecolor="white")
    im = ax.imshow(data, cmap="RdBu", norm=TwoSlopeNorm(vmin=0.4, vcenter=1, vmax=1.2), aspect="auto")
    im.cmap.set_bad("#e5e7eb")
    ax.set_xticks(range(len(groups)), [LABELS[g] for g in groups], fontsize=10)
    ax.set_yticks(range(len(TITLES)), TITLES, fontsize=10)
    for i in range(len(data)):
        for j in range(len(groups)):
            v = data[i, j]
            ax.text(j, i, "Low\nsupport" if not np.isfinite(v) else f"{v:.3f}\n({v-1:+.1%})", ha="center", va="center", fontsize=10, color="white" if np.isfinite(v) and v < .72 else "#17212b")
    fig.suptitle("Focus-day resilience by fare group", fontsize=17, fontweight="bold", y=.96)
    fig.text(.5, .89, "Ratio of observed entries to matched normal baseline. Parentheses show relative change.", ha="center", fontsize=10, color="#667085")
    fig.subplots_adjust(left=.25, right=.93, bottom=.16, top=.83)
    fig.colorbar(im, ax=ax, pad=.025, shrink=.8, label="RI")
    ax.tick_params(length=0)
    fig.savefig(FIGURES / "focus_day_ri.png", dpi=220, facecolor="white")
    plt.close(fig)


def quadrant_map():
    quadrants = pd.read_parquet(DEST / "station_quadrants.parquet")
    roster = pd.read_parquet(OUT / "spatial/station_roster.parquet")
    data = quadrants.merge(roster[["event_id", "station_complex_id", "latitude", "longitude"]],
                           left_on=["event_id", "unit_id"], right_on=["event_id", "station_complex_id"], validate="many_to_one")
    data = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data.longitude, data.latitude), crs="EPSG:4326").to_crs("EPSG:32618")
    zones = pd.read_parquet(OUT / "cms/zones.parquet")
    land = gpd.GeoDataFrame(zones[["cms_zone"]], geometry=gpd.GeoSeries.from_wkt(zones["shape"]), crs="EPSG:4326").to_crs("EPSG:32618")
    land.geometry = land.geometry.make_valid()
    bounds = land.total_bounds
    colors = {"bathtub": "#c14636", "inverted_bathtub": "#3d77b2", "continuous_increase": "#1c9578",
              "continuous_decrease": "#7b569f", "near_flat": "#c4a35d", "low_support": "#acb3bc"}
    labels = {"bathtub": "Drop → rebound", "inverted_bathtub": "Rise → decline", "continuous_increase": "Continuous increase",
              "continuous_decrease": "Continuous decrease", "near_flat": "Near-flat / mixed", "low_support": "Low support"}
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.4), facecolor="white")
    fig.subplots_adjust(left=.06, right=.98, top=.84, bottom=.12, hspace=.22, wspace=.03)
    fig.suptitle("Station-level resilience patterns", fontsize=20, fontweight="bold", y=.965)
    fig.text(.5, .905, "Shock and seven-day recovery · 2023 and 2025 main events · station complexes", ha="center", fontsize=11, color="#475467")
    for i, eid in enumerate(["2023-09-29_ophelia", "2025-07-14_storm"]):
        for j, group in enumerate(GROUPS):
            ax = axes[i,j]
            f = data[data.event_id.eq(eid) & data.group.eq(group)]
            land.plot(ax=ax, color="#f3f1ed", edgecolor="#d6d3cd", linewidth=.3)
            for pattern in ["low_support", "near_flat", "bathtub", "inverted_bathtub", "continuous_increase", "continuous_decrease"]:
                selected = f[f.pattern.eq(pattern)]
                if not selected.empty:
                    ax.scatter(selected.geometry.x, selected.geometry.y, s=10 if pattern != "low_support" else 7, color=colors[pattern], linewidths=0, alpha=.85)
            ax.set_title(f"{eid[:4]} · {LABELS[group]}", fontsize=10, fontweight="bold", pad=3)
            ax.set_xlim(bounds[0]-500, bounds[2]+500); ax.set_ylim(bounds[1]-500, bounds[3]+500)
            ax.set_aspect("equal"); ax.axis("off")
    fig.legend([Line2D([0],[0], marker="o", color="none", markerfacecolor=color, markeredgecolor="none", markersize=6) for color in colors.values()],
               [labels[k] for k in colors], loc="lower center", bbox_to_anchor=(.5,.045), ncol=3, frameon=False, fontsize=10)
    fig.savefig(FIGURES / "station_quadrant_patterns.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    events = json.loads((OUT / "metadata/event_windows.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(DEST / "city_daily.csv", parse_dates=["date"])
    hourly = pd.read_parquet(DEST / "city_hourly.parquet")
    periods = pd.read_parquet(DEST / "period_metrics.parquet")
    windows = hydrology_windows(events, hourly)
    daily_plot(events, daily)
    hourly_plot(events, hourly, windows)
    heatmap(events, periods)
    quadrant_map()
    files = [DEST / n for n in ["hydrology_impact_windows.csv", "impact_window_ri.csv", "shock_hourly_qc_sensor_counts.csv"]] + sorted(FIGURES.glob("*.png"))
    write_json(DEST / "figures_manifest.json", {"source_qc_events_sha256": sha256(next((ROOT / "data/03_qc_events").rglob("events.parquet"))),
               "outputs": {str(f.relative_to(ROOT)): sha256(f) for f in files}})


if __name__ == "__main__":
    main()
