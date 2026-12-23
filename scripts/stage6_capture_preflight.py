"""Planning-stage pilot: capture tipping points under the frozen stage-5 design."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from stage1_download import ROOT, OUT, sha256, write_json
from stage1_spatial import xy
from stage3_models import DEPTH, WET, RAIN, INTERRUPT, DELAY
from stage4_population import GROUPS
from stage5_integrated import design, uncertainty


TERMS = (DEPTH, WET, RAIN, INTERRUPT, DELAY)
SOURCE = ROOT / "data/stage5"
DEST = ROOT / "data/stage6_preflight"


def crossings(function, grid):
    values = [function(k) for k in grid]
    roots = []
    for left, right, low, high in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if low == 0:
            roots.append(float(left))
        elif low * high < 0:
            roots.append(float(brentq(function, left, right, xtol=1e-9)))
    if values[-1] == 0:
        roots.append(float(grid[-1]))
    return sorted(set(roots)), values


def main():
    panel = pd.read_parquet(SOURCE / "model_audit_panel.parquet")
    panel.station_complex_id = panel.station_complex_id.astype(str)
    stations = pd.read_parquet(OUT / "spatial/station_roster.parquet")
    stations.station_complex_id = stations.station_complex_id.astype(str)
    grids = np.floor(xy(stations) / 3000).astype(int)
    stations["spatial_cell"] = [f"{x}|{y}" for x, y in grids]
    panel = panel.merge(stations[["event_id", "station_complex_id", "spatial_cell"]],
                        on=["event_id", "station_complex_id"], validate="many_to_one")
    existing = pd.read_csv(SOURCE / "capture_response_scenarios.csv")
    results = []
    for model in ("local_main", "pair_local_main"):
        for group in GROUPS:
            frame = panel[panel.model.eq(model) & panel.group.eq(group)].copy().reset_index(drop=True)
            method = "acs_only" if group == "student" else "primary"
            w = (frame.weight * frame[method]).to_numpy(float)
            wet = frame[WET].clip(0, 1).to_numpy(float)
            weak = (frame.actual / frame.baseline).to_numpy(float)
            regular = weak - frame.outcome.to_numpy(float) if model.startswith("pair") else 0

            def estimate(k, interval=False):
                sample = frame.copy()
                sample["outcome"] = weak / (1 + (k - 1) * wet) - regular
                fit = design(sample, TERMS, w, clusters=interval)
                if interval:
                    j = fit["terms"].index(WET)
                    b = 100 * fit["beta"][j]
                    se, critical = uncertainty(fit["influence"])["station"]
                    half_width = 100 * critical * se[j]
                    return b - half_width, b, b + half_width
                names, beta = fit
                return 100 * beta[names.index(WET)]

            for k in (0.8, 1.0, 1.2):
                reference = existing[(existing.model == model) & (existing.group == group) &
                                     (existing.capture_exposure == WET) & (existing.term == WET) &
                                     (existing.capture_at_full_exposure == k)].iloc[0]
                np.testing.assert_allclose(estimate(k, True),
                    [reference.station_ci_lower_pp, reference.coefficient_pp, reference.station_ci_upper_pp], atol=1e-8)
            point, values = crossings(estimate, np.linspace(.5, 1.5, 21))
            upper, _ = crossings(lambda k: estimate(k, True)[2], np.linspace(.8, 1.2, 9))
            lower, _ = crossings(lambda k: estimate(k, True)[0], np.linspace(.8, 1.2, 9))
            def first(roots):
                return roots[0] if len(roots) == 1 else np.nan
            results.append({"model": model, "group": group, "method": method,
                            "station_hours": len(frame), "slope_k_0_8_pp": estimate(.8),
                            "slope_k_1_pp": estimate(1.), "slope_k_1_2_pp": estimate(1.2),
                            "point_zero_k_extended_grid_0_5_to_1_5": first(point),
                            "point_root_in_primary_0_8_to_1_2": len(point) == 1 and .8 <= point[0] <= 1.2,
                            "conditional_station_ci_upper_zero_k_primary": first(upper),
                            "conditional_station_ci_lower_zero_k_primary": first(lower),
                            "point_root_count_extended_grid": len(point),
                            "monotone_on_extended_grid": bool((np.diff(values) < 0).all())})
    DEST.mkdir(exist_ok=True, parents=True)
    output = DEST / "capture_threshold_pilot.csv"
    pd.DataFrame(results).to_csv(output, index=False, encoding="utf-8-sig")
    write_json(DEST/"pilot_manifest.json", {"status": "preflight_only", "utc": datetime.now(timezone.utc).isoformat(),
        "input": {name: sha256(SOURCE/name) for name in ("model_audit_panel.parquet", "capture_response_scenarios.csv")},
        "condition": "Stage 5 frozen samples, weighting and station-cluster covariance; capture ratio linear in wet fraction; regular fare fixed at 1 for paired models",
        "point_search_grid": [0.5, 1.5], "interval_search_grid": [0.8, 1.2], "validated_endpoint_models": 18,
        "output_sha256": sha256(output)})


if __name__ == "__main__":
    main()
