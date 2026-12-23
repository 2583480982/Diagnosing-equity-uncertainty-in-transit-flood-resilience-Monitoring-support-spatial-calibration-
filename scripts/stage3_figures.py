"""Figures of conditional associations and specification sensitivity."""
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage1_download import sha256, write_json
from stage3_exposures import DEST


LABELS = {
    "regular": "Regular",
    "senior_disability": "Senior / disability",
    "fair_fares": "Fair Fares",
    "student": "Student",
    "all_fares": "All fares",
}
COLORS = dict(zip(LABELS, ["#59656E", "#B34841", "#B27C25", "#246D9A", "#263E51"]))
FIGURES = DEST / "figures"


def forest(ax, rows, labels, colors, title, xlabel, show_labels=True):
    positions = np.arange(len(rows))[::-1]
    ax.axvline(0, color="#78838A", lw=0.9, ls="--", zorder=0)
    for y, (_, row), color in zip(positions, rows.iterrows(), colors):
        estimate = row.coefficient_pp
        lower, upper = row.station_ci_lower_pp, row.station_ci_upper_pp
        ax.errorbar(estimate, y, xerr=[[estimate-lower], [upper-estimate]],
                    color=color, marker="o", markersize=5.5, capsize=3, lw=1.6)
    ax.set_yticks(positions, labels if show_labels else [""]*len(labels))
    ax.set_ylim(-0.65, len(rows)-0.35)
    ax.set_title(title, loc="left", weight="semibold", fontsize=11, pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.grid(axis="x", alpha=.20)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def subset(data, model, term, groups):
    rows = data.loc[(data.model == model) & (data.term == term)].set_index("group")
    return rows.loc[groups]


def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, dpi=250, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#243746", "text.color": "#243746"})
    data = pd.read_csv(DEST / "model_coefficients.csv")
    groups = list(LABELS)
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), layout="constrained")
    panels = [
        ("local_joint", "qc_depth_per_100mm", "A  Maximum QC water depth", "RI change (pp) per 100 mm"),
        ("local_joint", "wet_fraction_hour", "B  QC inundation duration", "RI change (pp) per 60 wet min"),
        ("local_joint", "interrupt_route_share", "C  Route interruption alerts · local", "RI change (pp) for route share 0 → 1"),
        ("network_main", "interrupt_route_share", "D  Route interruption alerts · network", "RI change (pp) for route share 0 → 1"),
    ]
    for ax, (model, term, title, xlabel) in zip(axes.flat, panels):
        forest(ax, subset(data, model, term, groups), list(LABELS.values()),
               list(COLORS.values()), title, xlabel)
    fig.suptitle("Flood exposure and subway entry resilience", weight="bold", fontsize=15)
    paths = [save(fig, "primary_coefficients.png")]

    specifications = {
        "local_joint": "Primary · 1,000 m",
        "local_radius500": "500 m",
        "local_radius800": "800 m",
        "local_45min": "≥45 valid minutes",
        "local_nearest": "Nearest sensor",
        "local_strict_zero": "Stricter QC zero",
        "local_median_baseline": "Median baseline",
        "local_missing_zero": "Missing entries = 0",
        "local_unweighted": "Unweighted",
        "local_shock_post24": "Shock + 24 h",
        "local_2023": "2023 only",
        "local_2025": "2025 only",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.7), sharex=True, layout="constrained")
    for ax, group in zip(axes, ["senior_disability", "student"]):
        selected = data.loc[(data.group == group) & (data.term == "wet_fraction_hour")].set_index("model")
        rows = selected.loc[list(specifications)]
        forest(ax, rows, list(specifications.values()), [COLORS[group]]*len(rows),
               LABELS[group], "RI change (pp) per 60 wet min")
    fig.suptitle("Inundation-duration association across specifications", weight="bold", fontsize=14)
    paths.append(save(fig, "duration_sensitivity.png"))

    groups = ["senior_disability", "fair_fares", "student"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for ax, (term, title, xlabel) in zip(axes, [
        ("qc_depth_per_100mm", "A  QC water depth", "RI difference (pp) / 100 mm"),
        ("wet_fraction_hour", "B  QC inundation duration", "RI difference (pp) / 60 wet min"),
        ("interrupt_route_share", "C  Route interruption alerts", "RI difference (pp) / share 0 → 1"),
    ]):
        forest(ax, subset(data, "paired_joint", term, groups), [LABELS[g] for g in groups],
               [COLORS[g] for g in groups], title, xlabel)
    fig.suptitle("Matched station-hour contrasts relative to regular fares", weight="bold", fontsize=14)
    paths.append(save(fig, "paired_group_contrasts.png"))
    write_json(FIGURES / "manifest.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Points are WLS associations; bars are station-clustered 95% intervals; 2023 and 2025 shock periods except labeled sensitivities.",
        "outputs": {p.name: sha256(p) for p in paths}})


if __name__ == "__main__":
    main()
