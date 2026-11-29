# CatScreen — Phased Build Plan

Source: *CatScreen Build Plan — Developer Guide* (29 Nov 2026). This plan turns that guide into phases with exit gates, and adds the scientific and engineering corrections that, in my view, decide whether the demo survives questions from a catalysis expert.

**Team:** Chem = computational chemist · ML = ML/software engineer · Lead = Nishant
**Timeline:** 15 working days + week-4 buffer/meeting
**Rule:** a phase is done when its exit gate passes, not when its days run out.

---

## 0. Senior review: what I would change in the guide (read first)

These are ranked by how much they affect credibility in front of an expert.

| # | Issue in the guide | Why it matters | Change |
|---|---|---|---|
| 1 | **Site type is an input, but the "most stable site" is chosen from the answer.** A2 keeps the lowest-energy site and A3 uses that site as a feature. | At prediction time you don't know the most stable site, so the reported MAE is optimistic and the app can't fill that input honestly. | Train on **all sites** with site features. At inference, predict every candidate site (top/bridge/fcc/hcp) and report the minimum, matching how the label was defined. |
| 2 | **Bulk-composition Magpie features only.** | Adsorption is local: on Ni₃Cu, C in a Ni₃ hollow is very different from C in a Ni₂Cu hollow. Composition-only models usually stall around 0.3–0.4 eV, so the ≤0.25 eV target is at risk. | Add **site-ensemble features**: properties of the atoms in the binding site (mean/min/max d-band centre, d-filling, electronegativity, radius, group), parsed from Mamun's site labels (e.g. `hollow\|A_A_B\|FCC`). Keep Magpie as context. |
| 3 | **GroupKFold by composition string only.** Ni₃Cu (L1₂) and NiCu (L1₀) land in different groups even though they're chemically close. | This measures interpolation, not discovery. An expert will ask how it does on *unseen element pairs*. | Report **two** splits: (a) composition-grouped (the headline) and (b) **element-pair-grouped** (honest extrapolation). Add leave-one-metal-out as a stress test on the Validation page. |
| 4 | **No physics baseline.** | "XGBoost gets 0.2 eV" means little without a reference point. | Report a **linear scaling-relation baseline** (CHₓ from C, OH from O; Abild-Pedersen 2007) and a **d-band-centre linear model** next to XGBoost. Show XGBoost residuals against them. |
| 5 | **UMA slabs: no constraints, single site, top-layer substitution.** | An unconstrained 4-layer slab drifts; one initial site misses the global minimum; substituted slabs don't match L1₂/L1₀ ordering. | Fix the bottom 2 layers (`FixAtoms`). Relax from 3–4 initial sites and take the minimum. **Fetch the real Mamun slab structures from Catalysis-Hub** (`systems` table) for demo surfaces instead of substituting atoms. Add anomaly checks (desorption, dissociation, adsorbate migrated off-site, surface reconstruction). |
| 6 | **UMA calibration: "linear correction per adsorbate on ~20 pure metals".** | Fitting slope and intercept on about 20 points overfits. The offset comes from references and functional (OC20 is RPBE; check Mamun's functional in the paper), which is mostly a constant shift. | Fit **offset-only** per adsorbate (slope fixed to 1). Report the slope as a diagnostic. Keep the calibration surfaces **disjoint** from the 10 Spearman test surfaces. |
| 7 | **IE% treated as a clean regression target.** | IE% depends on concentration, temperature, immersion time and method (weight loss, EIS, PDP), and it saturates near 100%. A mixed-condition model learns the conditions, not the molecule. | Fix one condition family (guide already says carbon/mild steel in 1 M HCl). Also: keep IE **at or near a reference concentration**, or add log(concentration) as a feature. Test a **logit(IE/100)** target. Record `method` and `T` columns. |
| 8 | **QSAR validation lacks OECD elements.** | Corrosion/QSAR reviewers expect the 5 OECD principles. | Add **y-randomisation** (scrambled-label test), a Williams plot, and a written mechanistic interpretation (heteroatom N/S lone pairs, π-system, HOMO/donor ability). Map each OECD principle to an app element. |
| 9 | **xTB in vacuum, neutral species.** | In 1 M HCl many inhibitors (amines, thiosemicarbazones) are protonated. Vacuum GFN2 gaps are qualitative. | Run GFN2 with `--alpb water`. Compute neutral and N-protonated forms for basic sites and keep both feature sets. Add condensed Fukui indices (`xtb --vfukui`) on heteroatoms. Use the lowest of ~5 ETKDGv3 conformers, not one embed. |
| 10 | **Feature filtering before the split** (drop |r|>0.95 on the full table). | Minor leakage, but easy to catch in review. | Put variance/correlation filtering inside the sklearn `Pipeline` so it's fitted per CV fold. |
| 11 | **Point predictions only.** | An expert will ask for error bars. | Add **split-conformal intervals** per adsorbate (Module A) and per model (Module B). The app shows `−1.23 ± 0.21 eV (90%)`. Check that error grows with AD distance (plot it). |
| 12 | **UMA weights baked into a Docker image** | *Checked on Day 0 (`docs/uma_license.md`):* FAIR Chemistry License v1 **allows redistribution** of weights and derivatives with no non-commercial clause, on 3 conditions: pass on the same terms with a copy of the licence, credit UMA in publications, and follow the Acceptable Use Policy (no military, nuclear or ITAR uses). | Put `LICENSE-UMA` and the AUP inside the image and show them on the Home page. Handing the image to a client is allowed. Screen client use cases against the AUP. |
| 13 | **DFT export without physics settings** | A bare POSCAR or QE input isn't runnable, and Ni/Co/Fe need spin polarisation. | Export selective dynamics (fixed layers), an INCAR/KPOINTS template (ISPIN=2 with MAGMOM for magnetic elements, dipole correction), and QE pseudopotential placeholders, plus a README with the reference energies used. |

---

## Environment facts from this machine (checked 29 Nov 2026)

- `~/CatScreen` is empty, and the only git repo above it is your **home directory**. Run `git init` inside `CatScreen` first, so nothing gets committed to the home repo.
- Python 3.11.9 (pyenv). **No conda and no xtb installed.** Install Miniforge.
- 12 cores, **14 GB RAM** (spec says 16), **GTX 1650 with 4 GB VRAM** (spec says 8 GB+). UMA-s inference on slabs of about 40 atoms should fit in 4 GB; batch size is 1. Fall back to CPU if it runs out of memory.
- Docker is installed.

**Environment as built on Day 0** (replaces the guide's conda recipe; see `docs/phase0_status.md`):
- A project `.venv` (Python 3.11.9) with `requirements.lock`. Conda/micromamba installation was blocked by the permission policy on this machine.
- **CPU torch 2.13** (fairchem-core 2.26 pins `torch~=2.13.0`). fairchem is installed with `--no-deps`, skipping `cuda-python` and `nvidia-cutlass-dsl`, which pull about 3 GB of CUDA libraries.
- **tblite 0.8 (GFN2-xTB, ALPB water) replaces the xtb executable** for Phase 4, called from Python with no subprocess or output parsing. It's tested on the demo molecule.
- The UMA checkpoint `uma-s-1p2p1` is **2.33 GB** (not ~1 GB), so the Docker image is about 5.5 GB.

---

## Repository layout (fills the guide's missing embed)

```
catscreen/
├── config.yaml                 # paths, adsorbate list, energy window, seeds, model params
├── Makefile                    # make data-a | features-a | train-a | uma | data-b | train-b | app | docker
├── requirements.lock
├── catscreen/
│   ├── common/                 # config, logging, io (parquet + metadata json), chem utils
│   ├── a_fetch.py  a_structures.py  a_clean.py  a_features.py  a_train.py  a_uma.py  a_export.py
│   └── b_collect.py  b_curate.py  b_features.py  b_train.py  b_domain.py
├── data/
│   ├── raw/                    # immutable downloads (mamun_raw.parquet, inhibitor sources)
│   ├── processed/              # cleaned tables, feature matrices
│   ├── structures/             # Mamun slabs (ase .traj) for demo surfaces
│   └── cache/xtb/              # keyed by InChIKey
├── models/                     # *.joblib + model_card.json (git sha, data hash, metrics, split)
├── app/
│   ├── Home.py
│   ├── pages/1_Catalyst_Screener.py  2_Screening_Map.py  3_Inhibitor_QSAR.py
│   └── .streamlit/config.toml  # theme, gatherUsageStats=false
├── tests/
└── docker/Dockerfile
```

**Provenance rule:** each script writes its output plus a `*.meta.json` (input hashes, git sha, timestamp, row counts). The Home page reads the model cards, so "model versions" on screen are never typed by hand.

---

## Phase 0 — Foundations and de-risking (Day 1–2)

**Goal:** remove the external blockers before any science starts.

| Task | Owner | Output |
|---|---|---|
| Apply for UMA access (team HF account); read FAIR Chemistry licence | Chem | Access request ID; licence note in `docs/` |
| Explore Catalysis-Hub GraphQL: confirm field names, pubId `MamunHighT2019`, page size, **and that `systems` returns slab structures** | Chem | `notebooks/00_api_probe.ipynb` |
| Read the Mamun paper: functional, slab size, k-points, gas references, site-label format | Chem | 1-page `docs/mamun_setup.md` |
| `git init`, Miniforge env, conda-forge `rdkit xtb`, pip the rest, CI (pytest + ruff) | ML | Green CI on an empty test |
| Install CPU-only torch in a second env to measure the Docker size early | ML | Image-size estimate |
| `requirements.lock` by end of Day 2 (guide says Day 3; earlier is safer) | ML | Lock file |
| Confirm meeting window; collect Module B source papers | Lead | Dates; PDFs + SI in `data/raw/b/` |

**Exit gate:**
- [ ] One GraphQL page returns rows with the expected fields
- [ ] `import fairchem, rdkit; xtb --version` all work in the env
- [ ] UMA request submitted (approval isn't required to pass)

---

## Phase 1 — Data acquisition and curation (Day 2–4)

**Goal:** immutable raw data plus clean, checked tables for both modules.

### Module A
1. **A1 fetch** (`a_fetch.py`): cursor pagination (≤500/page), retry with backoff, resume from the last cursor, write `mamun_raw.parquet`. Assert that the row count matches `totalCount`.
2. **A1b structures** (`a_structures.py`, new): for the ~50 surfaces the demo will use, plus calibration and test surfaces, pull the slab and adsorbate geometries and save them as `.traj`.
3. **A2 clean** (`a_clean.py`):
   - Parse the adsorbate from `products` and the gas references from `Equation`. **Record the reference set** (confirmed from the paper: H₂, N₂, CH₄, H₂O, H₂S; see `docs/mamun_setup.md`).
   - Keep C, O, H, N, S, CH, CH₂, CH₃, OH. Keep the energy window −8 to +4 eV.
   - Parse `sites` into `site_type` and `site_ensemble` (e.g. A_A_B).
   - **Keep every site row**, and add an `is_min_site` flag (see review #1).
   - Add columns: `bulk_structure` (A1/L1₂/L1₀), `facet`, `element_A`, `element_B`, `ratio`.
4. **Hand check:** Chem compares 20 random rows with the Catalysis-Hub web page, including 5 from magnetic hosts (Ni, Co, Fe).

### Module B
1. **B1 collect:** columns `name, smiles, ie_percent, conc_value, conc_unit, temp_C, method, metal, medium, source, doi`. Resolve names through PubChem once, cache the results, hand-check 10% (plus every molecule with a stereocentre or a salt).
2. **B2 curate:** RDKit standardise (largest fragment, neutralise, canonical tautomer, canonical SMILES). Keep the steel + HCl family only. Merge duplicates (mean if the spread is ≤5 points, else drop and log). **Remove cinnamaldehyde thiosemicarbazone and its close analogues (Tanimoto >0.8)** into `demo_holdout.csv`.

**Exit gate:**
- [ ] *Revised:* fetched rows = server totalCount; ≥90% of the 2,035 surfaces present; each atomic adsorbate covers ≥90% of surfaces. This is checked automatically by `a_clean.phase1_gate`. The guide's "30k ±20%" no longer applies now that every site is kept.
- [ ] 20/20 hand-checked rows match
- [ ] Module B count after curation is known. **If fewer than 120 molecules remain, decide now** whether Module B stays as a full model or becomes a "pilot" (see risks).
- [ ] pytest: energy window, no NaNs, unique keys, demo molecule not in the training set

---

## Phase 2 — Module A descriptors, baselines and model (Day 3–6)

**Goal:** a validated surrogate with honest splits, uncertainty and AD.

1. **Features** (`a_features.py`)
   - Context: Magpie `ElementProperty` on the bulk composition, element fractions, facet, bulk structure.
   - **Site-ensemble features (new):** for the atoms in the binding site, mean/min/max of d-band centre (published table, e.g. Ruban et al. 1997), d-electron count, Pauling electronegativity, atomic radius, group, period. Add the count of A vs. B atoms in the site.
   - Adsorbate one-hot.
2. **Baselines**
   - Scaling: `E_CHx = a·E_C + b`, `E_OH = a·E_O + b`, fitted per facet.
   - d-band linear model per adsorbate.
3. **Model** (`a_train.py`)
   - XGBoost with the guide's starting parameters, tuned lightly with nested GroupKFold. **Don't tune on the test fold.**
   - Splits: composition-grouped 5-fold (headline), element-pair-grouped 5-fold, leave-one-metal-out (stress test).
   - Metrics per adsorbate: MAE, RMSE, R², and **site-min MAE** (predict all sites and take the min, compared with the true min).
   - Split-conformal 90% intervals per adsorbate.
   - AD: kNN (k=5) distance in scaled feature space, flagged above the 95th percentile. **Plot |error| against AD distance to show that the flag means something.**
   - SHAP summary per adsorbate. A chemistry sanity check: d-band centre and site-ensemble features should rank high for C and O.
4. **Screening table:** precompute predictions for every (surface, adsorbate) pair in the dataset space and save `screening_map.parquet`.

**Exit gate:**
- [ ] Atomic adsorbates MAE ≤ 0.25 eV (composition split). CHₓ/OH ≤ 0.35 eV, **or those adsorbates are hidden in the app**.
- [ ] XGBoost beats the scaling and d-band baselines on every adsorbate shown
- [ ] Element-pair split metrics reported (no target; this is honesty)
- [ ] Conformal coverage on test folds between 85% and 95%
- [ ] pytest: no group leakage across folds; saved model reproduces 5 fixed predictions

**Friday review (Day 5):** data plus first model, with error by adsorbate. Chem picks the demo adsorbates.

---

## Phase 3 — Physics verification with UMA (Day 6–9)

**Goal:** an independent physics check of the surrogate's ranking, plus DFT-ready exports.

*Can swap with Phase 4 if UMA access is late.*

1. **Protocol** (`a_uma.py`)
   - `uma-s-1p2p1`, `task_name="oc20"`, device auto (GPU 4 GB, else CPU).
   - Slabs: Mamun geometries from Phase 1. Fallback: ASE-built L1₂/L1₀ with the correct ordering, labelled "approximate".
   - **Match Mamun's model: 3-layer 2×2 slab, 0.25 ML, bottom 2 layers fixed** (from the paper; the guide's 3×3×4 slab is a different coverage). LBFGS with fmax 0.05, 300 steps (demo-speed mode: fmax 0.1).
   - Initial sites: top, bridge, fcc, hcp. Take the min over the non-anomalous ones.
   - Anomaly checks: adsorbate–surface distance above a threshold (desorbed), H–X bond broken (dissociated), adsorbate moved to a different site class, max slab displacement above 0.5 Å (reconstruction).
   - ΔE_raw = E(slab+ads) − E(slab) − Σ nᵢ·μᵢ, with μᵢ from the same references as Mamun (computed consistently, or absorbed into the offset).
2. **Calibration:** 20 pure-metal cases. Offset-only per adsorbate; slope reported as a diagnostic.
3. **Validation:** 10 alloy test surfaces **disjoint from calibration**. Spearman ρ ≥ 0.8 and sign agreement. Report MAE too, without hiding it.
4. **Precompute** every surface in the demo script into `uma_cache.parquet` with a provenance stamp, so the app can show "cached" or "live".
5. **Export** (`a_export.py`): POSCAR with selective dynamics, an INCAR/KPOINTS template (ISPIN=2 and MAGMOM for Fe/Co/Ni, dipole correction), QE `espresso-in` with pseudopotential placeholders, and a README with references. Zip the top 10. Chem opens 3 in VESTA.

**Exit gate:**
- [ ] Spearman ρ ≥ 0.8 on the 10 test surfaces (or the gap is shown on the Validation page)
- [ ] Anomaly rate reported. Anomalous results are never shown as numbers.
- [ ] Exported POSCAR reads back with `ase.io.read` with the same atom count and constraints (pytest)
- [ ] Median live UMA time on the demo laptop measured. If over 90 s, the demo uses cache only.

---

## Phase 4 — Module B QSAR (Day 6–10)

**Goal:** an OECD-style validated IE% model with domain and explanations.

1. **Descriptors** (`b_features.py`)
   - RDKit 2D (`CalcMolDescriptors`), Morgan fingerprints (for AD and similarity only).
   - GFN2-xTB via **tblite** (Python API) with ALPB water, lowest of 5 conformers: HOMO, LUMO, gap, dipole, χ = −(H+L)/2, η = (L−H)/2, ΔN (electron transfer to Fe, with the stated work-function convention), and max Fukui f⁻ on N/S/O. Neutral and protonated variants. Cache by InChIKey. Timeouts handled; failures logged.
2. **Model** (`b_train.py`)
   - Scaffold split, 80/20, once, seeded. **The test set is locked**: its hash is written to the model card and checked in CI.
   - Candidates: ridge, RF, GBM, plus PLS (standard in QSPR and expected by reviewers). Targets: IE% and logit(IE/100).
   - Selection: 5×5 repeated CV on train, with filtering inside the pipeline.
   - Y-randomisation: 50 runs. Scrambled R² must sit far below the real one.
   - External test evaluated **once**: R², RMSE, MAE, and Q²_F2.
3. **Domain and explanation** (`b_domain.py`): Williams plot (leverage h* = 3(p+1)/n, plus standardised residuals) and max Tanimoto to train < 0.3 → out of domain. Top-5 SHAP per prediction.
4. **RDKit-only fallback model** trained in parallel, for molecules where xTB fails.
5. **Demo check:** predict cinnamaldehyde thiosemicarbazone. Report whether it is in domain **before** comparing with the measured value.

**Exit gate:**
- [ ] External R² ≥ 0.6 (or reported honestly with the CV spread)
- [ ] Y-randomisation passes
- [ ] Invalid SMILES returns a clear error message (pytest)

**Friday review (Day 10):** final metrics for both modules. Metrics are frozen after this review.

---

## Phase 5 — Streamlit app (Day 11–13)

**Goal:** a read-only app that loads artifacts and never trains or downloads.

| Page | Additions beyond the guide |
|---|---|
| Home | Model cards rendered from `models/*.json`; data sources with licences (CC BY-NC flag on Module B source 1) |
| Catalyst Screener | Site-resolved prediction (min over sites, with per-site breakdown); conformal interval; AD flag with plain-language reason; nearest 5 training surfaces with true energies; UMA button with "cached" or "live" plus anomaly status |
| Screening Map | C vs O (default) with Ni/Pt/Cu/Ni-Cu highlighted; colour by AD; hover shows uncertainty; ranked table; export top-10 ZIP |
| Inhibitor QSAR | Structure image; IE% with interval and AD (Tanimoto + leverage); top-5 SHAP; xTB descriptors; 5 example molecules including the demo holdout |
| Validation expander | Parity plots for both splits, baselines, error vs AD distance, conformal coverage, Williams plot, y-randomisation histogram |

Engineering:
- `@st.cache_resource` for models and the UMA predictor (lazy-loaded only when the button is pressed, so page load stays under 3 s).
- `@st.cache_data` for tables.
- Set `HF_HUB_OFFLINE=1`, `browser.gatherUsageStats=false`, and a local checkpoint path.
- Units on every number. Energy label: "ΔE_ads (eV) vs gas-phase references".

**Exit gate:**
- [ ] All pages work with Wi-Fi off
- [ ] Fast prediction < 1 s; page load < 3 s on the demo laptop
- [ ] Chem completes the Screener flow as a user without help

---

## Phase 6 — Hardening, Docker and acceptance (Day 13–15)

1. **Dockerfile:** `condaforge/miniforge3`, conda-forge rdkit/xtb, **CPU-only torch**, built from `requirements.lock`, with weights, models and data copied in, a non-root user, and a healthcheck. Ship as `docker save | gzip` on a USB drive plus a pre-loaded copy on the demo laptop.
2. **Fresh-install test** on a second laptop: `docker load && docker run -p 8501:8501 catscreen:demo` in under 5 minutes.
3. **pytest suite** complete (data, models, export, QSAR, offline import check that blocks sockets during the app smoke test).
4. **Dry run** twice with Wi-Fi off. An outsider asks 3 hard questions. Record a screen capture as backup.
5. Tag `v0.1-demo`. Archive the artifact hashes.

**Final gate (Day 15):** every row of the guide's acceptance table is met, **or** the gap is shown on the Validation panel.

---

## Phase 7 — Buffer and meeting (Week 4)

- The UMA slip and any metric shortfall are absorbed here.
- Prepare answers for the expected hard questions:
  1. "How do you know the alloy isn't in training?" → split strategy and the element-pair results.
  2. "Why trust an ML energy?" → baselines, UMA rank check, conformal intervals, AD.
  3. "What's the reference state?" → gas references on screen.
  4. "Does IE% depend on concentration?" → endpoint definition and condition filter.
  5. "Can I run DFT from this?" → export bundle with magnetic settings.

---

## After the demo: Phase 1 engagement roadmap (for the quote)

| Stage | Scope | Science added |
|---|---|---|
| P1a | Oxides and supports | UMA `oc22` task, oxide surfaces, O-vacancy formation energy as a descriptor |
| P1b | Activity, not just binding | Mean-field microkinetic volcano on (E_C, E_O) for a client reaction (e.g. CO₂ methanation, dry reforming); coke-resistance index (C vs CH binding) |
| P1c | Closed loop | Active learning: AD + uncertainty pick candidates → UMA → client DFT → retrain |
| P1d | Inhibitors on surfaces | Adsorption of top inhibitors on Fe(110) with UMA, linking Module B to Module A |

---

## Risk register (additions to the guide's table)

| Risk | Early signal | Fallback |
|---|---|---|
| Atomic MAE stuck above 0.25 eV | Day 5 review | Site-ensemble features (already planned), then per-adsorbate models, then report honestly and hide failing adsorbates |
| Module B under 120 clean molecules | End of Phase 1 | Present it as a "pilot model" with CV spread, lean on Module A, and offer data curation in Phase 1 |
| 4 GB GPU runs out of memory | First UMA run | CPU with 12 cores; demo from cache |
| Docker image over 8 GB | Day 2 size estimate | CPU torch, drop unused fairchem extras, multi-stage build |
| UMA licence blocks image distribution | **Resolved Day 0:** redistribution allowed with licence copy + AUP | Ship `LICENSE-UMA` in the image |
| **Dev laptop disk: 11 GB free of 468 GB** (found Day 0) | `df -h` | CPU-only torch locally; build Docker on the GPU box or after reclaiming Docker cache (~67 GB reclaimable); Materials Cloud fallback (27 GB) is impossible on this laptop |
| **Catalysis-Hub now needs an API key** (found Day 0) | 401 "Missing API key" | Free ORCID-linked key; endpoint moved to api-catalysis-hub.slac.stanford.edu |
| Catalysis-Hub structures unavailable | Day 1 API probe | ASE-built ordered slabs labelled "approximate" |

---

## Decisions needed from Lead

1. Is the headline Module A split composition-grouped (the guide's choice) or element-pair-grouped (stricter)? **I recommend composition as the headline, with element-pair shown next to it.**
2. If Module B ends up under 120 molecules, does it stay in the demo as a pilot?
3. Who holds the UMA licence and approves its distribution terms?
