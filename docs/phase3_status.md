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
| Real UMA run, calibration, Spearman gate | UMA weights gated (`Cannot access gated repo`, checked today; no HF login on this machine) | `hf auth login` after approval, then `make phase3` |
| Mamun slabs instead of approximate ones | Catalysis-Hub API key (Phase 1) | `make phase1`, then rerun `make uma-a`: the checkpoint is keyed by slab source, so Mamun-slab runs are added and supersede approximate ones |
| DFT values for calibration/validation | Phase 1 data | automatic once `mamun_clean.parquet` exists |
| Timing gate (median live time) | UMA weights | `make uma-bench`; if > 90 s, the app uses the cache only |
| Chem opens 3 exports in VESTA | needs Chem | `make export-a ADS=O` (needs the Phase 2 screening map) |

## Runtime estimate (to confirm with `make uma-bench`)
Distinct sites: 4 per pure metal, 8–9 per alloy. Full config with 5 adsorbates:
20×5×4 + 10×5×~8.5 + demo ≈ 1,000 relaxations. At an assumed 10–30 s each on this CPU that is
3–8 hours, resumable. `--max-sites` or `--fast` cut it if needed. Disk: the checkpoint is 2.33 GB
and 5.4 GB is free.
