# Code and data for *Diagnosing equity uncertainty in transit flood resilience: Monitoring support, spatial calibration, and unobserved capture*

## Scope

This archive accompanies the article and provides the public code and data needed to reproduce its results. It includes the frozen aggregate station-hour, exposure and calibration inputs, statistical code, derived tables, final figure files and original byte-level manifests. The network analysis covers four events and the local water-depth analysis covers 2023 and 2025. All diagnostic calculations can be rerun from the supplied aggregate inputs without downloading the original transaction records or person-level travel survey files.

The upstream public data acquisition and preprocessing scripts are included for transparency. Original MTA and 311 transaction partitions, individual/household survey records, raw OTTER sensor streams, the MapPLUTO geodatabase and parcel-equivalence cache are not redistributed. They can be acquired from the documented public sources when rebuilding the complete upstream processing chain. The supplied residential allocation outputs and calibration weights are sufficient for reproducing all reported diagnostics.

## Contents

- `data/`: frozen aggregate inputs, stage outputs, source manifests and checksums.
- `scripts/`: data acquisition, preprocessing, modelling, diagnostic and figure code.
- `manuscript/Fig/`: final figure files and editable figure sources for Fig. 2.
- `verify_and_reproduce.py`: verification and reproduction entry point.
- `SHA256SUMS.tsv`: byte-level checksums for all distributed files.
- `requirements.txt`: pinned Python dependencies.

## Verification and reproduction

Extract the archive into a writable directory. Use Python 3.12 (the original environment was 3.12.7) and install the dependencies in `requirements.txt`. Run:

```text
python verify_and_reproduce.py --verify
python verify_and_reproduce.py --part window
python verify_and_reproduce.py --part all
```

The first command checks the distributed files and all 27 diagnostic CSVs, the 10 frozen stage-five files and 47 frozen stage-six files. The second reruns the three-step window comparison as a smaller check. The third reruns all six diagnostic modules (including 150 complete-date retrainings, 776 deletion fits and the capture grid). Work in a separate extraction if you wish to preserve the archived results, because the diagnostic output CSVs are rewritten by the reproducer. Frozen stage-five and stage-six outputs are verified before and after refitting. Cross-platform verification handles path separators in the original Windows manifests without altering their archival hashes. Wall time and last-bit floating-point variation can depend on the machine and numerical libraries.

Sources of key outputs: `data/revision_stage1/covariance_support_levels.csv`, `covariance_support_decomposition.csv`, `covariance_date_draw_summary.csv`, `window_full_and_focal.csv`, `window_matched_focal_details.csv`, `weight_diagnostics.csv`, `prior_sensitivity.csv`, `local_sensor_deletion_summary.csv`, `capture_nonlinear_thresholds.csv`, `capture_codrift_dense_grid.csv`, and `exposure_sensitivity.csv`. Other archived stage outputs provide the baseline, exposure and calibration provenance. The source manifests identify original input versions and checksums; the diagnostic scripts use the supplied frozen inputs.

Recreate the updated figures through `python scripts/ceus_revision_figures.py`. The original map and figure scripts are also supplied and depend on the corresponding public-source geometry and stage results. Font substitution may occur on systems without Arial. The final figures and an editable Fig. 2 source are in `manuscript/Fig/`. The archive provides the data-driven outputs and supplementary diagnostics; the manuscript text is not included.

## Public source inventory

- [MTA hourly subway ridership, 2020–2024](https://data.ny.gov/d/wujg-7c2s), [2025 onwards](https://data.ny.gov/d/5wq4-mkjj), [service alerts](https://data.ny.gov/d/7kct-peq7), and [station entrances/exits](https://data.ny.gov/d/i9wp-a4ja).
- [OTTER-NYC data](https://doi.org/10.5281/zenodo.22732056), including FloodNet depth and ASOS rainfall records.
- [U.S. Census Bureau ACS data](https://www.census.gov/programs-surveys/acs/data.html) and [TIGER/Line files](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html).
- [NYC DOT Citywide Mobility Survey](https://www.nyc.gov/html/dot/html/about/citywide-mobility-survey.shtml), 2022 and 2024 waves.
- [NYC 311 service requests](https://data.cityofnewyork.us/d/erm2-nwe9).
- [NYC DCP MapPLUTO 26v2](https://www.nyc.gov/content/planning/pages/resources/datasets/mappluto-pluto-change) and [NYC Building Footprints](https://data.cityofnewyork.us/d/5zhs-2jue). Exact MapPLUTO/footprint retrieval URLs and hashes are in `data/stage6/source/source_manifest.json`. The 26v2 surface is retrospective.

The unchanged reference PDF in `data/s41597-026-08642-w_reference.pdf` is Jin et al. (2026), *OTTER-NYC: A minute-scale multimodal dataset for urban flood event dynamics and forecasting*, [original publisher DOI](https://doi.org/10.1038/s41597-026-08642-w). It is reproduced intact for non-commercial research use under the article's [CC BY-NC-ND 4.0 license](https://creativecommons.org/licenses/by-nc-nd/4.0/); attribution and any third-party credits remain as printed in the PDF. No modification has been made to the article. All third-party data remain subject to their original terms.
