# Phase 4 status: Module B QSAR (29 Nov 2026)

Data: 314 curated inhibitors from Fe-HCl-317, one condition family: 1 mM, carbon steel, 1 M HCl,
EIS, 25–30 °C. IE% is skewed (median 90 %, SD 12.7).

## Built
| File | What it does |
|---|---|
| `catscreen/b_features.py` | 216 RDKit 2D descriptors. GFN2-xTB (tblite, ALPB water) on the lowest of 5 ETKDGv3/MMFF conformers: HOMO, LUMO, gap, dipole, χ, η, ΔN, Fukui f⁻ (N/S/O). Computed for the neutral form **and** the form protonated at the most basic site (amine > amidine > imidazole > pyridine > aniline > imine; permanent cations not re-protonated), plus ΔE_prot. Cached per InChIKey. 0 of 314 failed. |
| `catscreen/b_train.py` | Bemis-Murcko scaffold split 80/20, **locked** in `data/splits/b_scaffold_split.json` (sha256 checked; a changed dataset raises instead of re-splitting). 7 candidates (ridge, PLS 2/3/5/8, RF, GBM) × 2 targets (IE%, logit). Filtering happens inside the pipeline. Selection by 5×5 repeated scaffold-grouped CV on train only. 50-run Y-randomisation. External test: R², Q²_F1, Q²_F2, RMSE, MAE, CCC. Split-conformal 90 % interval. Fallback model on RDKit descriptors only. Every test evaluation is logged in `data/splits/b_test_evaluations.log`. |
| `catscreen/b_domain.py` | Applicability domain: leverage in the space of the 10 most important descriptors (h* = 3(k+1)/n) **and** max Tanimoto ≥ 0.3. Williams plot. Top-5 SHAP in IE% units. `predict(smiles)` returns IE%, interval, domain, 3 nearest training neighbours, explanation, warnings, and falls back to the RDKit model if xTB fails. `--demo` reports the domain verdict before the prediction. |
| `catscreen/common/ml.py` | Picklable pipeline parts (correlation filter, logit transform). |
| `tests/test_phase4.py` | 20 tests: protonation rules, xTB valence regression, **invalid-SMILES message (exit gate)**, correlation filter, logit range, conformal quantile, scaffold split disjoint/deterministic, lock reuse/edit/data-change guards, committed split intact (CI), small end-to-end run, predict without silent fallback, failures not cached. |

CI now installs `requirements-ci.txt` (everything tests import, pinned from the lock, without torch/fairchem). Before this, the Phase 2–4 tests could not run in CI.

## Results (official run, git 6e67417, split sha256 4dc20848…)
Selected: **random forest on IE%**. The full and RDKit-only models perform about the same.

| | Full (RDKit + xTB) | RDKit-only fallback |
|---|---|---|
| CV R² (5×5 scaffold) | 0.475 ± 0.173 | 0.473 ± 0.182 |
| CV MAE | 6.1 | 6.2 |
| **External test R² (= Q²_F2)** | **0.405** | 0.389 |
| Q²_F1 / CCC | 0.408 / 0.546 | 0.393 / 0.535 |
| Test RMSE / MAE (IE %) | 9.0 / 6.3 | 9.1 / 6.5 |
| Mean-of-train baseline, test MAE | 8.9 | 8.9 |
| Y-randomisation (50): scrambled R² mean / max | −0.17 / −0.04 → **pass**, cR²p 0.55 | −0.17 / −0.04 → pass |
| 90 % interval half-width; test coverage | ±13.5 IE%; 0.905 | ±13.3; 0.889 |
| Test in domain; MAE in / out of domain | 63 %; **4.8 / 9.0** | 63 %; 4.9 / 9.2 |

### Exit gate
- [ ] **External R² ≥ 0.6: not met (0.405).** The plan allows reporting it honestly with the CV spread. CV is 0.475 ± 0.173, so the test value sits within 1 SD of CV.
- [x] Y-randomisation passes.
- [x] Invalid SMILES returns a clear error (pytest).

### Reading the numbers
- The model has real signal: it beats the mean baseline (MAE 6.3 vs 8.9) and Y-randomisation fails cleanly. It is not accurate enough for fine ranking, though: ±13.5 IE% is wide when most molecules sit at 80–95 %.
- **The domain check works.** Error roughly halves inside the domain (4.8 vs 9.0). The app should show out-of-domain predictions only with a strong warning.
- **xTB descriptors add nothing measurable** over RDKit (CV 0.475 vs 0.473). The selected leverage descriptors are all topological/size ones (MolWt, Chi indices, Kappa2, BertzCT). For OECD principle 5 this is an honest finding: in this dataset, IE% tracks molecular size and branching more than frontier-orbital descriptors. GFN2 orbital energies are qualitative, and ΔN uses GFN2 χ (about 8–9 eV against φ_Fe 4.82 eV), so its absolute values are not physical; it is only a descriptor.
- Disclosure: before the official run, one quick plumbing run in a scratch directory scored the same locked test set with the same split and data (R² 0.40). No modelling choice was changed afterwards. The official run is the single logged evaluation.

## Demo check
Cinnamaldehyde thiosemicarbazone (`NC(=S)N/N=C/C=C/c1ccccc1`):
**IN domain** (leverage 0.027 < h* 0.131; max Tanimoto 0.45 ≥ 0.30). Nearest neighbours are
thiosemicarbazones with IE 89, 78 and 84.5 %. **Predicted IE 83.7 % (90 % interval 70.2–97.2)**.
No measured value under these conditions exists in the curated data; Chem needs to supply one
(with its conditions) before we compare.

## Bugs found and fixed during the phase
1. HOMO/LUMO came from total electron count; xTB counts valence only (HOMO came out +3.7 eV). Fixed, with a regression test.
2. Protonation rules matched already-charged N in ionic-liquid cations and a dye (valence errors). Neutral-N SMARTS only; permanent cations flagged.
3. `predict()` after model training forked xTB workers from a multithreaded process; the child deadlocked, timed out and **silently fell back** to the RDKit model, and the failure was cached. Now uses a spawn pool, failures are not cached, and a test asserts no silent fallback.
4. Model pickles referenced `__main__`; the pipeline classes moved to `catscreen/common/ml.py`.

## Decisions for Lead / Chem (metrics freeze at the Day-10 review)
1. Accept the honest 0.40 with CV spread for the demo, or widen the data, e.g. add the IJMS drug set and other concentrations with log(conc) as a feature. Any change after seeing the test set needs a fresh locked split or nested CV, recorded as such.
2. Chem: a literature IE for the demo molecule at 1 mM / 1 M HCl / EIS, and a check of the 31-row hand-check sheet (still pending from Phase 1).
