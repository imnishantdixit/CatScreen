# Phase 1 status — 29 Nov 2026 (updated: all code complete)

## Module B: done (pending hand-check)

| Item | Result |
|---|---|
| Primary source | **Fe-HCl-317** (Pham et al., RSC Adv. 2024), from github.com/pth-lab/Fe-HCl-317-dataset. Carbon steel, 1 M HCl, 25–30 °C, 1 mM, EIS. One condition family, as review item #7 requires. |
| Secondary source | IJMS 2022 drug set: 82 of 262 rows have IE%, and conditions aren't recorded. Kept in `inhibitors_secondary.csv`, **not used for training**. |
| Curated primary set | **314 molecules** (gate threshold 120). 41 are salts, with counter-ions kept in their own column. |
| Rejected | 10 drug rows without SMILES (dropped at collection), 2 conflicting duplicates with spread > 5 points, 1 under 4 heavy atoms. Reasons are in `curation_log.csv`. |
| IE distribution | Median 90.1%, IQR 82.9–94.0, min 43.1. Bunched near the ceiling, so test the logit(IE/100) target in Phase 4. |
| Demo molecule | Cinnamaldehyde thiosemicarbazone is absent from both sets. Its nearest training neighbours are thiosemicarbazones at Tanimoto ≈ 0.44 (IE 78–89%), so it is **inside the domain** (>0.3) and not a near-duplicate (<0.8). |

Curation decisions worth defending in review:
- **Counter-ions affect IE for ionic liquids.** FeHCl317-111/-112 share a cation, with FSI⁻ vs TFSI⁻ anions, and differ by 12.7 points. Duplicates are keyed on (parent InChIKey, counter-ion), not the parent alone.
- **Metals.** Alkali and alkaline-earth atoms drawn covalently (losartan potassium) are treated as salts. Transition metals are rejected *before* RDKit's metal disconnector, which would otherwise turn an organometallic into its bare ligand without any warning.

**Hand-check sheet ready:** open `data/processed/inhibitors_handcheck.html` (31 molecules: 10 salts or merged duplicates plus 21 random; source and standardised structures drawn side by side) and fill `check_ok` in `inhibitors_handcheck.csv`.

## Module A: code ready, data blocked on an API key

- **The Catalysis-Hub API has changed since the guide was written.** `api.catalysis-hub.org` now 301-redirects to `api-catalysis-hub.slac.stanford.edu/graphql`, and it **requires a free API key** from an ORCID sign-in at https://api-catalysis-hub.slac.stanford.edu/auth/login.
- The Materials Cloud fallback (2019.0015) is about 27 GB of raw Quantum ESPRESSO outputs with no energy tables. Use it only if the key route fails.
- `a_fetch.py` (resumable cursor pagination with checkpoints and retries) and `a_clean.py` (keeps every site row, `is_min_site` flag, element-pair group key, gas-reference set, report, 20-row hand-check sheet) are written and tested on synthetic rows.

- `a_structures.py` (A1b) is written. It downloads the real Mamun slab, adsorbate and gas-reference structures for 20 calibration metals, 10 test alloys (checked to be disjoint from calibration) and the demo surfaces (Ni, Pt, Cu, Ni₃Cu, Cu₃Ni, NiCu). Compositions are matched in an order-independent way, and it warns if an empty slab isn't the expected 12 atoms.
- **The exit check is revised** to use surface coverage instead of the guide's "30k ±20%" row count, which no longer applies now that every site is kept (the paper reports ~65k completed calculations). The check: fetched rows = server totalCount; at least 90% of the 2,035 surfaces present; each atomic adsorbate covers at least 90% of surfaces. Hydrogenated species are reported, not checked, because they were computed on a subset. The result is written to the report and the meta file.

To run once the key is in `.env`:

```
make probe-a        # 2 rows: confirm field names / site labels
make schema-a       # confirm the System.InputFile query used by A1b
make phase1         # fetch, clean, gate, structures, tests
```

The cleaner's parsers assume Catalysis-Hub's documented JSON shapes for `reactants`, `products` and `sites`. **Check the probe output against them first.**
