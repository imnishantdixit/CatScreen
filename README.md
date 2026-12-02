# CatScreen

**Fast, offline screening for catalyst surfaces and corrosion inhibitors, with honest uncertainty.**

CatScreen answers two questions in seconds:

- **Module A: catalyst adsorption energies.** How strongly do C, O, H, N, S, CH, CH₂, CH₃ and OH bind to a
  metal or alloy surface? It's an XGBoost model trained on 39,148 DFT energies from the Mamun et al. dataset,
  with an optional physics check using Meta's [UMA](https://huggingface.co/facebook/UMA) machine-learned
  potential.
- **Module B: corrosion-inhibitor efficiency.** What inhibition efficiency (IE %) should an organic molecule
  give on carbon steel in 1 M HCl? It's a QSAR model on RDKit and GFN2-xTB descriptors.

Every number comes with a **90 % uncertainty interval** and an **applicability-domain verdict**, so you can
tell when the model is outside its training range. The Streamlit app runs fully offline from a single Docker image.

> **Status: v0.1-demo, research prototype.** Validated and reproducible, but not a substitute for DFT or
> lab measurements. Targets that weren't met are listed below and shown in the app, not hidden.

---

## Results

### Module A: adsorption energies (headline split: unseen compositions, 5-fold grouped CV)

| Adsorbate | C | O | H | N | S | CH | CH₂ | CH₃ | OH |
|---|---|---|---|---|---|---|---|---|---|
| MAE (eV) | 0.19 | 0.22 | 0.12 | 0.25 | 0.15 | 0.17 | 0.22 | 0.15 | 0.16 |
| Target (eV) | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.35 | 0.35 | 0.35 | 0.35 |

- All 9 adsorbates meet their target. N meets it narrowly (0.246 against 0.25).
- The 90 % split-conformal intervals cover 90.0–90.2 % of held-out data.
- The model beats the adsorbate-mean, linear-site and scaling-relation baselines.
- On a stricter split, where whole element pairs are held out, accuracy is nearly the same.
- A leave-one-metal-out stress test (Ni, Pt, Cu, Pd, Co) is reported in the app.

### UMA physics check (uma-s-1p2p1, OC20 task)

Calibrated on 18 pure metals, then tested on 10 alloy surfaces not used in calibration:

| Adsorbate | C | H | N | O | S |
|---|---|---|---|---|---|
| Spearman ρ vs DFT (target ≥ 0.8) | **0.66** ✗ | 0.98 | 1.00 | 0.93 | 0.95 |
| MAE after linear calibration (eV) | 0.31 | 0.38 | 0.81 | 1.69 | 0.22 |

- UMA ranks the surfaces the same way as DFT for H, N, O and S, but not for C.
- The absolute values for N and O are trends, not exact numbers.
- A UMA relaxation takes about 1.5 min per surface on a CPU, so the app shows cached results by default.

### Module B: corrosion inhibitors (scaffold split, locked external test set)

| | Value |
|---|---|
| Model | Random forest on IE % (selected by 5×5 repeated scaffold CV) |
| Data | 314 curated molecules: one condition family (carbon steel, 1 M HCl) |
| External test R² | **0.40** (target 0.6: ✗ not met) |
| External test MAE | 6.3 IE % (4.8 inside the domain, 9.0 outside) |
| 90 % interval | ± 13.5 IE %, coverage 90 % |
| Y-randomisation | passed |

Module B is a **pilot**: useful for ranking candidates, not for quoting a number.

---

## Quick start

### Option 1: Docker (offline)

```bash
docker build -f docker/Dockerfile -t catscreen:demo .      # add --build-arg WITH_UMA=1 for live UMA
docker run --rm -p 8501:8501 catscreen:demo
# open http://localhost:8501
```

The image needs the trained artifacts in `models/` (see [Reproducing the models](#reproducing-the-models)).
Once built, it never touches the network.

### Option 2: local Python (3.11, CPU)

```bash
python3.11 -m venv .venv
grep -vE '^nvidia-' requirements.lock > /tmp/req.txt     # CPU-only: skip the CUDA wheels
.venv/bin/pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/req.txt
make test         # the full test suite
make app          # http://localhost:8501
```

To try the app before any data is downloaded, run `make preview` and then `make app-preview`. This mode uses
synthetic catalyst data and shows a red banner on every page.

---

## The app

| Page | What it does |
|---|---|
| **Home** | Model cards, acceptance status, data licences, all read from the saved artifacts |
| **Catalyst Screener** | One surface (e.g. `Ni3Cu`, `Pt`, `NiCu`) × one adsorbate: energy at every site, interval, domain verdict, nearest DFT neighbours, cached or live UMA check |
| **Screening Map** | 17,235 surface–adsorbate pairs (7,006 not in the DFT data), filterable; exports a DFT input bundle (VASP/QE) for the top candidates |
| **Inhibitor QSAR** | Paste a SMILES: domain verdict first, then predicted IE % with interval |

---

## Reproducing the models

The trained models are not committed to git. Each stage below is a Make target, and `make help` lists them all.

| Step | Command | Needs |
|---|---|---|
| Module A data | `make phase1` | free Catalysis-Hub API key in `.env` (`CATHUB_API_KEY`, see `.env.example` and `docs/mamun_setup.md`) |
| Module A model | `make phase2` | about 20–40 min on CPU |
| UMA check | `make phase3` | accepted access to `facebook/UMA` on Hugging Face; hours on CPU (resumable) |
| Module B data | `make data-b` | two third-party spreadsheets downloaded by hand into `data/raw/b/` (see [`data/raw/b/README.md`](data/raw/b/README.md)) |
| Module B model | `make phase4` | about 15–20 min on CPU |
| Offline image | `make phase6` | Docker, about 9 GB free disk |
| Acceptance report | `make acceptance` | the artifacts above |

The validation choices are deliberately strict:

- **Grouped splits.** Compositions and element pairs never leak between train and test.
- **Pre-registered selection.** Hyperparameters were chosen on an 80 % dev split, and the 20 % holdout was scored once.
- **Locked test set.** Module B's test set is fixed by a hashed scaffold split, and every evaluation of it is logged.
- **Recorded artifacts.** Every artifact carries a SHA-256 hash and its git commit. Release manifests are in `docs/release/`.

The phase-by-phase records are in `docs/phase*_status.md`.

---

## Repository layout

```
catscreen/        pipeline code (a_* = Module A, b_* = Module B, app_core.py = logic behind the app)
app/              Streamlit app (Home.py + pages/)
tests/            pytest suite (uses ASE EMT, never UMA, so CI needs no weights)
docker/           Dockerfile; docker/weights/ is where UMA weights go (git-ignored)
docs/             status reports, demo script, release manifests, UMA licence notes
config.yaml       every path and science choice in one place
Makefile          the whole pipeline: `make help`
```

---

## Data and model licences

The MIT licence covers the **code only**. Third-party data and weights keep their own terms:

| Source | Used for | Licence |
|---|---|---|
| Mamun et al., *Sci. Data* 6, 76 (2019), via [Catalysis-Hub](https://www.catalysis-hub.org/) (`MamunHighT2019`) | Module A training and validation | CC BY 4.0, attribution required. Downloaded by `make phase1`, not redistributed here. |
| Fe-HCl-317, Pham et al., *RSC Adv.* (2024) | Module B | Paper CC BY-NC; the data repository has **no licence**. **Non-commercial use only.** Not redistributed here. |
| *Int. J. Mol. Sci.* 23, 5086 (2022) supplementary data | Module B (secondary set) | CC BY 4.0. Not redistributed here. |
| UMA `uma-s-1p2p1`, Meta FAIR Chemistry | Physics check | [FAIR Chemistry License v1](licenses/LICENSE-UMA.txt) + Acceptable Use Policy. Weights are gated and never committed. |

Models trained on these data inherit their terms, so **don't use Module B or its trained model
commercially.**

---

## Citing

If you use CatScreen, please cite this repository and the data and model it builds on:

- Mamun, O. et al. *High-throughput calculations of catalytic properties of bimetallic alloy surfaces.*
  Sci. Data 6, 76 (2019).
- Pham et al., Fe-HCl-317 corrosion-inhibitor dataset, *RSC Advances* (2024).
- Meta FAIR Chemistry, *UMA: A Family of Universal Models for Atoms* (2025).

## Contributing

Issues and pull requests are welcome. Before opening a PR, run `make lint` and `make test`; CI runs both.
If a change affects the models, rerun the relevant `make phaseN` and `make acceptance`, and include the
before and after numbers.

## Licence

Code: [MIT](LICENSE) © 2026 Mulamatics. Data and weights: see [above](#data-and-model-licences).
