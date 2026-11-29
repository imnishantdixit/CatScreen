# Phase 5 status: Streamlit app (29 Nov 2026)

A read-only, offline app over the saved artifacts. It never trains or downloads.

## Run it
| Command | What you see |
|---|---|
| `make app` | Real artifacts. Today: Module B works; the Module A pages explain that the catalyst model needs the Mamun data (Phase 1 API key). |
| `make app-preview` | Builds `data/preview/`: Module A trained on **synthetic** data (red banner on every page) + the real Module B. For trying the screens before the real data exists. Never demo from it. |

Open http://localhost:8501.

## Built
| File | Contents |
|---|---|
| `catscreen/app_core.py` | Service layer: status, surface parsing (case-insensitive, majority element first, plain errors), site-resolved prediction with interval, domain reason, nearest training surfaces and DFT, UMA cached/live, screening-map pivot/rank/export, inhibitor examples, xTB table, structure SVGs. Pages only render it. |
| `app/Home.py` | What is loaded; model cards rendered from `models/*.json`; data sources and licences (CC BY-NC flag on Fe-HCl-317); UMA licence text. |
| `app/pages/1_Catalyst_Screener.py` | Composition + adsorbate → most-stable ΔE_ads with 90 % interval, site, DFT value if computed, domain verdict in plain words, per-site table and chart, 5 nearest training surfaces with DFT energies, UMA panel (cached / live / anomalous-never-a-number; button disabled without weights), validation expander (both splits, baselines, parity, error vs domain distance, coverage, leave-one-metal-out). |
| `app/pages/2_Screening_Map.py` | Two-adsorbate map (C vs O default), colour = domain, Ni/Pt/Cu/Ni-Cu highlighted with labels, hover shows ± interval; ranked table (strongest or closest to a target; inside-domain filter); DFT export ZIP of the top 10. |
| `app/pages/3_Inhibitor_QSAR.py` | SMILES or one of 5 examples (demo molecule + 4 test-set molecules chosen by rule, measured value shown after the domain verdict) → structure, IE % with interval, domain (Tanimoto + leverage with reasons), top-5 SHAP chart, neutral/protonated xTB table, nearest training molecules with structures, validation expander (R², CV, Y-randomisation, Williams, parity, candidates table). |
| `app/common.py`, `app/.streamlit/config.toml` | Cached loaders (`cache_resource` for models and lazy UMA, `cache_data` for tables), synthetic banner, validation renderers; offline config. |
| `catscreen/preview.py`, `catscreen/synthetic.py` | Preview builder; synthetic generator moved into the package (tests re-export it). |
| `tests/test_phase5.py` | 17 tests, listed below. |

## Exit gate
- [x] **All pages work with Wi-Fi off.** Tested with every IPv4/IPv6 connection blocked at the socket layer: all pages, a never-seen molecule (live xTB) and the DFT export make **zero** network attempts (pytest). Found and fixed one leak: Streamlit looks up the public IP over the internet to print an "External URL". Binding `server.address = "localhost"` stops it; Docker will set `STREAMLIT_SERVER_ADDRESS=0.0.0.0`.
- [x] **Fast prediction < 1 s.** Module A about 0.12 s per surface (all sites); pytest asserts < 1 s. Module B: about 1.5 s for a cached molecule, about 3–4 s for a new one (GFN2 conformers + SHAP; spinner shown). Page renders 0.5–3 s headless, the first Screener load including the model. **To re-measure on the demo laptop.**
- [ ] **Chem completes the Screener flow without help.** Needs Chem, ideally on real Module A data.

## Changes to earlier modules
- `b_domain.shap_top`: exact TreeSHAP for tree models on the IE % target (milliseconds, same IE % units); permutation explainer kept for the others.
- `.gitignore`: `data/preview/`. CI installs Streamlit/Altair and lints `app/`.

## Not checked
- I checked the pages headless (AppTest) and over HTTP, not visually in a browser. Look at layout and chart rendering once with `make app-preview` before showing anyone.
- Chart colours and the map layout are first versions; Phase 6 polish.

## Tests (`tests/test_phase5.py`)
Surface parsing (5 forms) and plain errors (5 cases), rank/highlight logic, offline config, all pages with nothing trained (explain, don't crash), all pages on a fresh preview with the network blocked (banner present, bad input, NiCu prediction), < 1 s prediction, QSAR page incl. invalid SMILES, UMA-live without weights gives a plain message.
