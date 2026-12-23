"""Create the focus-day spatial coverage check for the four storm events."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import geopandas as gpd
import pandas as pd

from stage1_download import OUT, EVENTS
from stage1_spatial import SPATIAL, CRS, xy


def main():
    stations = pd.read_parquet(SPATIAL / "station_event_flood_matches.parquet")
    sensors = pd.read_parquet(SPATIAL / "sensor_event_coverage.parquet")
    zones = pd.read_parquet(OUT / "cms" / "zones.parquet")
    geography = gpd.GeoDataFrame(zones[["cms_zone"]], geometry=gpd.GeoSeries.from_wkt(zones["shape"]), crs="EPSG:4326").to_crs(CRS)
    geography.geometry = geography.geometry.make_valid()
    west, south, east, north = geography.total_bounds
    labels = ["Hurricane Ida", "September rainstorm", "August rainstorm", "July rainstorm"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor="white")
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.105, top=0.83, hspace=0.26, wspace=0.09)
    fig.suptitle("FloodNet coverage and subway station matching", fontsize=20, fontweight="bold", x=0.5, y=0.965)
    fig.text(0.5, 0.925, "Four focus days · 1 km radius · New York City", ha="center", fontsize=11, color="#475467")
    for ax, event, title in zip(axes.flat, EVENTS, labels):
        s = stations[(stations.event_id == event.id) & (stations.window == "focus_day")]
        f = sensors[(sensors.event_id == event.id) & (sensors.window == "focus_day")]
        geography.plot(ax=ax, facecolor="#f1eee8", edgecolor="#d0cdc5", linewidth=0.35)
        coords = xy(s)
        match = s.n_qc_flood_within_1000m.gt(0).to_numpy()
        ax.scatter(coords[~match, 0], coords[~match, 1], c="#7f8991", s=8, alpha=0.7, linewidth=0, zorder=2)
        ax.scatter(coords[match, 0], coords[match, 1], c="#157b8a", s=18, alpha=0.95, edgecolors="white", linewidth=0.3, zorder=3)
        active = f[f.has_valid_observation & ~f.has_qc_flood]
        flood = f[f.has_qc_flood]
        if not active.empty:
            coords = xy(active)
            ax.scatter(coords[:, 0], coords[:, 1], facecolors="none", edgecolors="#a36d23", marker="o", s=24, linewidth=0.75, zorder=4)
        if not flood.empty:
            coords = xy(flood)
            ax.scatter(coords[:, 0], coords[:, 1], c="#dc543d", marker="^", s=31, edgecolors="white", linewidth=0.35, zorder=5)
        ax.set_title(f"{event.focus_day}  ·  {title}\n{int(f.has_qc_flood.sum())} QC sensors · {int(match.sum())} matched stations",
                     fontsize=11, loc="left", fontweight="bold", pad=6)
        ax.set_xlim(west - 500, east + 500)
        ax.set_ylim(south - 500, north + 500)
        ax.set_aspect("equal")
        ax.axis("off")
    # Same scales and marker definitions in every panel.
    ax = axes[1, 0]
    left, bottom = west + 1200, south + 1200
    ax.plot([left, left + 5000], [bottom, bottom], color="#344054", linewidth=2)
    ax.text(left + 2500, bottom + 600, "5 km", ha="center", fontsize=8, color="#344054")
    legend = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#7f8991", markeredgecolor="none", markersize=5, label="Subway station"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor="#157b8a", markeredgecolor="white", markersize=7, label="Within 1 km of QC flood sensor"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#a36d23", markersize=6, label="Other sensor with valid observations"),
              Line2D([0], [0], marker="^", color="none", markerfacecolor="#dc543d", markeredgecolor="white", markersize=8, label="QC flood sensor")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.047), ncol=2, frameon=False, fontsize=10)
    fig.text(0.5, 0.020, "Station centers from MTA; flood coverage from OTTER-NYC; outlines from NYC DOT CMS zones. UTM 18N.",
             ha="center", fontsize=8, color="#667085")
    fig.savefig(SPATIAL / "event_station_flood_coverage.png", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
