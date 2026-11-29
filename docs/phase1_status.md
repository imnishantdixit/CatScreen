# Phase 1 status — 29 Nov 2026

## Module B: done (pending hand-check)

| Item | Result |
|---|---|
| Primary source | **Fe-HCl-317** (Pham et al., RSC Adv. 2024), from github.com/pth-lab/Fe-HCl-317-dataset. Carbon steel, 1 M HCl, 25–30 °C, 1 mM, EIS. One condition family, as review item #7 requires. |
| Secondary source | IJMS 2022 drug set: 82 of 262 rows have IE%, and conditions aren't recorded. Kept in `inhibitors_secondary.csv`, **not used for training**. |
| Curated primary set | **314 molecules** (gate threshold 120). 41 are salts, with counter-ions kept in their own column. |
| Rejected | 13 rows (10 missing SMILES, 2 conflicting duplicates with spread > 5 points, 1 under 4 heavy atoms). Each reason is in `curation_log.csv`. |
| IE distribution | Median 90.1%, IQR 82.9–94.0, min 43.1. Bunched near the ceiling, so test the logit(IE/100) target in Phase 4. |
| Demo molecule | Cinnamaldehyde thiosemicarbazone is absent from both sets. Its nearest training neighbours are thiosemicarbazones at Tanimoto ≈ 0.44 (IE 78–89%), so it is **inside the domain** (>0.3) and not a near-duplicate (<0.8). |

Curation decisions worth defending in review:
- **Counter-ions affect IE for ionic liquids.** FeHCl317-111/-112 share a cation, with FSI⁻ vs TFSI⁻ anions, and differ by 12.7 points. Duplicates are keyed on (parent InChIKey, counter-ion), not the parent alone.
- **Metals.** Alkali and alkaline-earth atoms drawn covalently (losartan potassium) are treated as salts. Transition metals are rejected *before* RDKit's metal disconnector, which would otherwise turn an organometallic into its bare ligand without any warning.

To do (Chem): hand-check 10% of `inhibitors_curated.csv` (about 31 rows) against the source structures.

## Module A: code ready, data blocked on an API key

- **The Catalysis-Hub API has changed since the guide was written.** `api.catalysis-hub.org` now 301-redirects to `api-catalysis-hub.slac.stanford.edu/graphql`, and it **requires a free API key** from an ORCID sign-in at https://api-catalysis-hub.slac.stanford.edu/auth/login.
- The Materials Cloud fallback (2019.0015) is about 27 GB of raw Quantum ESPRESSO outputs with no energy tables. Use it only if the key route fails.
- `a_fetch.py` (resumable cursor pagination with checkpoints and retries) and `a_clean.py` (keeps every site row, `is_min_site` flag, element-pair group key, gas-reference set, report, 20-row hand-check sheet) are written and tested on synthetic rows.

To run once the key is in `.env`:

```
make probe-a      # check field names and the site-label format
make data-a       # full fetch
make clean-a      # clean, report, hand-check sheet
make test         # the Mamun data checks then run instead of being skipped
```

The cleaner's parsers assume Catalysis-Hub's documented JSON shapes for `reactants`, `products` and `sites`. **Check the probe output against them first.**
