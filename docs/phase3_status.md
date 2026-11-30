# Phase 3 status: physics verification with UMA (29 Nov 2026)

## Built
| File | What it does |
|---|---|
| `catscreen/a_slabs.py` | Slabs in Mamun's model (3 layers, 2×2, 0.25 ML, bottom 2 fixed). Uses the downloaded Mamun slab when Phase 1 has it, otherwise builds an **approximate** ordered L1₂/L1₀ slab on the close-packed plane (Vegard's-law lattice constant from elemental atomic volumes). Finds every distinct ontop/bridge/hollow site and labels it the Mamun way (`hollow\|A_A_B\|FCC`). Places adsorbates (C, O, H, N, S, CH, CH₂, CH₃, OH) at a covalent-radius height. |
| `catscreen/a_uma.py` | Relaxes empty slab + every site (LBFGS, fmax 0.05, 300 steps; `--fast` 0.10). Anomaly checks: desorbed, dissociated, migrated to another site class, slab reconstructed (>0.5 Å), unconverged. Minimum over non-anomalous sites only. Per-adsorbate **offset-only** calibration on pure metals (slope reported as a diagnostic, leave-one-out MAE). Validation on the 10 alloys: Spearman ρ, sign agreement, MAE, and ρ against the XGBoost screening map. Resumable JSONL checkpoint. `--benchmark` times one live query against the 90 s budget. |
| `catscreen/a_export.py` | Per structure: POSCAR with selective dynamics, INCAR template (BEEF-vdW, 500 eV, Fermi 0.15 eV, LDIPOL/IDIPOL=3, ISPIN=2 + MAGMOM for Fe/Co/Ni/Mn), KPOINTS 6×6×1, QE `espresso.in` (ecutwfc/ecutrho from 500/5000 eV, tefield/dipfield, fixed atoms, pseudopotential placeholders). README with ranking, settings and gas references. Zipped. Uses the UMA best site when cached, otherwise exports every distinct site. Only in-domain surfaces are ranked. |
| `tests/test_phase3.py` | 16 tests (incl. Mamun slab runs superseding approximate ones): slab layer composition, site labels, A/B convention, placement, each anomaly flag, offset recovery, gate logic, EMT end-to-end with checkpoint resume, "anomalous numbers never shown", calibration/test overlap refused, every configured surface buildable, **POSCAR/QE round trip (exit-gate test)**. |

Make targets: `uma-a`, `uma-a-fast`, `uma-bench`, `uma-emt`, `export-a ADS=O`, `phase3`.

## Design decisions
- **Gas references default to `offset` mode** (μ = 0, raw = E(slab+ads) − E(slab)). UMA's `oc20` task is trained on adsorbate+slab systems, not isolated molecules, so gas-phase energies from it are not trustworthy. A per-adsorbate constant reference error is exactly what the offset-only calibration absorbs, so rankings and calibrated values are unaffected. `--reference gas` computes Mamun's scheme (H₂, CH₄, H₂O, N₂, H₂S) with the same calculator if wanted.
- **EMT stand-in.** ASE's EMT runs the identical code path in the tests. Its results go to `emt_*` files only; nothing writes EMT numbers into `uma_cache.parquet`. EMT energies are not physically meaningful (O binding comes out positive); they only exercise the plumbing.
- **L1₀ facet.** Mamun's (101) of the 2-atom bct cell = (111) of the 4-atom fct cell: close-packed with alternating A/B rows. The approximate builder uses c/a = 1.
- **Lattice constants (approximate slabs only).** From ASE elemental reference volumes; α-Mn (58-atom cell) and α-Ga (8-atom cell) handled explicitly. Values look right (Pt 3.92, Ni₃Ga 3.74, fcc-Fe 3.62 Å). Mamun slabs, once downloaded, replace these.
- **QE magnetisation** is written as a fraction (moment/10), the QE ≤ 7.2 convention (Mamun used QE 5.1); noted in the export README.
- **Sulfur:** OC20 (UMA's `oc20` training domain) has no S adsorbates, so S* is the adsorbate most likely to fail the Spearman gate. Report it rather than hide it.

## Not done (blocked)
| Item | Blocker | Then |
|---|---|---|
| Real UMA run, calibration, Spearman gate | **Done 30 Nov 2026** (see "UMA results" below) | — |
| Mamun slabs instead of approximate ones | Catalysis-Hub API key (Phase 1) | `make phase1`, then rerun `make uma-a`: the checkpoint is keyed by slab source, so Mamun-slab runs are added and supersede approximate ones |
| DFT values for calibration/validation | Phase 1 data | automatic once `mamun_clean.parquet` exists |
| Timing gate (median live time) | **Done 30 Nov 2026**: 95.7 s for one surface (NiCu, O*, 9 sites) > 90 s, so the demo uses the cache only | — |
| Chem opens 3 exports in VESTA | needs Chem | `make export-a ADS=O` (needs the Phase 2 screening map) |

## Runtime estimate (to confirm with `make uma-bench`)
Distinct sites: 4 per pure metal, 8–9 per alloy. Full config with 5 adsorbates:
20×5×4 + 10×5×~8.5 + demo ≈ 1,000 relaxations. At an assumed 10–30 s each on this CPU that is
3–8 hours, resumable. `--max-sites` or `--fast` cut it if needed. Disk: the checkpoint is 2.33 GB
and 5.4 GB is free.

## UMA results (30 Nov 2026, `uma-s-1p2p1`, task `oc20`, CPU)
Weights from `facebook/UMA` (access granted 30 Nov), sha256 `b2673b85…d5ce` matches Hugging Face; stored in `docker/weights/` (gitignored) and loaded with `HF_HUB_OFFLINE=1`.
Run: `CATSCREEN_UMA_DIR=$PWD/docker/weights HF_HUB_OFFLINE=1 make phase3` (about 1 h 45 min). 865 relaxations on 155 Mamun slabs.

| Adsorbate | Spearman ρ (10 test surfaces) | Sign agreement | MAE after offset calibration (eV) | Gate ρ ≥ 0.8 |
|---|---|---|---|---|
| C | 0.66 | 100 % | 0.31 | **not met** |
| H | 0.98 | 80 % | 0.35 | met |
| N | 1.00 | 40 % | 1.08 | met |
| O (9 surfaces) | 0.93 | 89 % | 2.17 | met |
| S | 0.95 | 100 % | 0.22 | met |

- **C misses.** 7 of the 10 DFT values lie within 0.4 eV of each other (2.2–2.6 eV), so with n = 10 the ranking is fragile. Not tuned on the test surfaces; shown as a gap per the plan.
- **N ρ = 1.00 was checked by hand**: the 10 surfaces are in identical order by UMA and DFT. Sign agreement is low because the DFT values sit just above zero.
- **Offset calibration is too simple for N and O.** The calibration-set slope diagnostic is 1.53 (N) and 0.50 (O), so one constant per adsorbate cannot match the scale; this is why their MAE is large even with good ranking. A per-adsorbate linear calibration fitted on the calibration surfaces only would cut MAE without touching ρ (decision for Lead).
- **Anomalies:** 25 % of relaxations flagged (migrated 173, unconverged 28, reconstructed 25, desorbed 9); the minimum is taken over non-anomalous sites only, and no surface was left with all sites anomalous.
- **Speed:** median 3.0 s per site in the run, 7.8 s per site in the benchmark; a full surface takes about 96 s, so the app uses cached UMA results only.
- **Export:** `reports/export/catscreen_O.zip`, 10 surfaces.

### Linear calibration (30 Nov 2026, `module_a.uma.calibration: linear`)
Refit on the same 865 cached relaxations; slope and intercept per adsorbate fitted on the 18 pure-metal calibration surfaces only, test surfaces only scored. ρ cannot change (positive slopes keep the order), so the gate result is unchanged.

| Adsorbate | Slope | Calibration LOO MAE offset → linear (eV) | Test MAE offset → linear (eV) | Test sign agreement |
|---|---|---|---|---|
| C | 0.98 | 0.24 → 0.26 | 0.31 → 0.31 | 100 % → 100 % |
| H | 1.75 | 0.41 → 0.26 | 0.35 → 0.38 | 80 % → 90 % |
| N | 1.53 | 1.03 → 0.75 | 1.08 → 0.81 | 40 % → 50 % |
| O | 0.50 | 1.78 → 1.42 | 2.17 → 1.69 | 89 % → 100 % |
| S | 1.05 | 0.135 → 0.137 | 0.22 → 0.22 | 100 % → 100 % |

Linear helps N and O but leaves O at 1.7 eV: the pure-metal fit does not fully carry over to alloys. For C and S the calibration data alone slightly prefer offset-only (slope ≈ 1). UMA absolute energies for N and O should be read as trends, not values.
