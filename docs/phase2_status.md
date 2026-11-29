# Phase 2 status — 29 Nov 2026

**All Phase 2 code is built and validated end to end on synthetic data. Training on real data waits for the Phase 1 Mamun download (Catalysis-Hub API key).**

## What exists

| Step | File | What it does |
|---|---|---|
| A3 descriptors | `catscreen/a_features.py` | 132 Magpie context features, A fraction, bulk/facet one-hots, adsorbate and site one-hots (fixed categories), and the **binding-site block**: mean/min/max of electronegativity, d-electrons, d-holes, covalent radius, group and period over the atoms in the site (`hollow\|A_A_B` → [A, A, B]), plus the B fraction in the site. Optional d-band block if a **cited** `data/raw/dband_centers.csv` is supplied (no values are hard-coded). |
| A4 training/validation | `catscreen/a_train.py` | XGBoost; GroupKFold by **composition** (headline) and by **element pair** (strict); **leave-one-metal-out** for Ni, Pt, Cu, Pd and Co; per-adsorbate MAE/RMSE/R² and **site-min MAE**; baselines: adsorbate mean, linear site model, and a scaling relation given the parent atom's DFT energy (CHₓ←C, OH←O); **split-conformal 90% intervals** with held-out coverage; **kNN applicability domain** with error-vs-distance reporting; parity plots; model card with the Phase 2 checks. |
| A4b screening map | `catscreen/a_screen.py` | Predicts every surface × every adsorbate, including pairs DFT never computed, over the site templates observed in the data. Stores the minimum site, ± interval, in-domain flag and DFT value where it exists. |
| Tests | `tests/test_phase2.py`, `tests/synthetic_mamun.py` | End-to-end dry run in a temporary `CATSCREEN_WORKDIR` on **synthetic** data with a known site-level trend and 0.06 eV noise. |

## Synthetic dry run (checks the pipeline, says nothing about real accuracy)

| | XGBoost | Linear site | Adsorbate mean | Coverage (target 0.90) |
|---|---|---|---|---|
| Composition split | 0.05–0.06 eV | 0.07–0.20 | 0.32–0.58 | 0.90 |
| Element-pair split | 0.05–0.07 eV | 0.07–0.21 | 0.32–0.60 | 0.89–0.90 |

The model recovers the injected noise floor (0.06 eV), so it learns the trend without overfitting. No group appears in more than one fold.

## Bug found and fixed during the dry run
**The applicability-domain threshold flagged 100% of new surfaces.** Rows from the same surface (other sites and adsorbates) are near-twins in feature space, so a leave-self-out threshold was much tighter than the distance of any genuinely new surface. The threshold is now calibrated on **group-held-out** distances. Result: 3.8% flagged on the composition split (design rate about 5%), 25% on the stricter element-pair split, and flagged rows have higher error. A regression test guards this.

## Assumption to verify on the API probe
**A/B labelling:** site labels use A/B. We take A to be the first element in `surfaceComposition` (consistent with the paper's example `Ru3Mo` → `hollow|A_A_A`). For L1₀ (AB) alloys, check one entry's structure on Catalysis-Hub. If A is wrong, every site feature for those alloys is swapped.

## To run on real data (after `make phase1`)
```
make train-a-quick   # ~2 min plumbing check on real data
make phase2          # features, full training (~20–40 min on 12 CPU cores), screening map
```
Phase 2 check results go to `models/a_model_card.json → gate` (MAE target, beats linear baseline, coverage 0.85–0.95 per adsorbate, and `show_in_app`).
