# Phase 6 status: hardening, Docker, acceptance (29 Nov 2026)

## Built
| Item | What it does |
|---|---|
| `docker/Dockerfile` | `python:3.11.9-slim` (same Python as the venv); installs the full `requirements.lock` with `--no-deps` (exact freeze, no CUDA wheels), CPU torch; non-root user `catscreen`; healthcheck on `/_stcore/health`; `HF_HUB_OFFLINE=1`, usage stats off; `PYTHONPATH` set so worker processes import the package. `WITH_UMA=0` (automatic when `docker/weights/` holds no checkpoint) leaves out torch/fairchem. |
| `.dockerignore` | Whitelist: code, app, config, licences, models, processed data, xTB/UMA caches, slabs, locked split, figures, UMA weights. No `.env`, no `.git`, no raw data. |
| `catscreen/docker_smoke.py` | Runs the image with `--network none`, waits for healthy, renders every page **inside** the container, checks the log for a public-IP lookup → `reports/docker_smoke.json`. |
| `catscreen/acceptance.py` | The guide's acceptance table computed from artifacts (met / not met / pending / preview) → `models/acceptance.json`, shown on the Home page. Writes golden predictions (5 fixed inputs per module). |
| `catscreen/release.py` | sha256 of all 344 packaged artifacts + the image tarball → `docs/release/manifest_<tag>.json`. Does not tag. |
| `catscreen/a_uma.py` | Loads UMA from `$CATSCREEN_UMA_DIR/<model>.pt` when present (no Hugging Face lookup offline). |
| App | Adsorbates that miss their accuracy target are **hidden by default** (guide: "or hide adsorbates that miss"), with an opt-in checkbox. Home page shows the acceptance table. |
| `docs/demo_script.md` | 6-step demo script, dry-run checklist, prepared answers to 6 hard questions. |
| `tests/test_phase6.py` | Guide's automated checks (no missing feature values, energy window, no alloy in train and test, golden predictions reproduce), acceptance on preview / empty workdirs, Dockerfile/.dockerignore/lock static checks, local UMA checkpoint, manifest coverage. |
| `make phase6` | build → no-network smoke → acceptance → rebuild (so the image carries the report) → save → hash. |

## Results on this machine (updated 29 Nov 2026, commit `0393998`, real Module A model)
- Image `catscreen:demo` (30 Nov 2026, commit `9ce62bc`): **5.55 GB** with UMA (`uma-s-1p2p1`, torch, fairchem), the 2000-tree Module A model and the linear UMA calibration. Saved as `dist/catscreen_9ce62bc.tar.gz`, **3.24 GB**, sha256 `219e7bde…4e88f` (also in `dist/SHA256SUMS` and `docs/release/manifest_v0.1-demo-rc2.json`); loaded back with `docker load` and smoke-tested (all four pages ok, no network). `make docker-save` needs about 8.6 GB free at peak (5.35 GB Docker temp + the tarball); when short of space, export straight from BuildKit instead, which needs only the tarball's 3.3 GB: `docker buildx build -f docker/Dockerfile --build-arg WITH_UMA=1 -t catscreen:demo --output type=docker,dest=- . | gzip -1 > dist/catscreen_$(git rev-parse --short HEAD).tar.gz`.
- `--network none`: healthy after **7.1 s**; all 4 pages render inside the container; no public-IP lookup; demo molecule 83.7 % (same as on the host). Earlier run: a never-seen molecule ran through live xTB (about 6 s) and the DFT export wrote its ZIP as the non-root user.
- Tests: 98 passed. Lint clean.
- Disk: 12 GB free.

## Acceptance table (as shipped in the image)
| Check | Status |
|---|---|
| Module A atomic MAE ≤ 0.25 eV | met: C 0.191, H 0.118, N 0.246, O 0.216, S 0.154 (N fixed by the 2000-tree retrain; the image still carries the old 800-tree model until it is rebuilt) |
| Module A CHₓ/OH ≤ 0.35 eV or hidden | met: CH 0.172, CH₂ 0.224, CH₃ 0.152, OH 0.164 |
| UMA Spearman ρ ≥ 0.8 | **not met**: H 0.98, N 1.00, O 0.93, S 0.95 pass; C 0.66 misses (see `docs/phase3_status.md`). Demo uses cached UMA only (96 s per surface). Linear calibration since 30 Nov (in the saved tarball) |
| Module B external R² ≥ 0.6 | **not met**, 0.405 (RMSE 9.0); shown on the Validation panel |
| App speed | met on this machine; re-measure on the demo laptop |
| Offline | met (every page with all connections blocked, and inside the container with no network); Wi-Fi-off dry run still to do |
| Fresh install | pending: works here with no network; second laptop still to do (load needs about 9 GB free: 3.4 GB tarball + 5.6 GB image) |

## Left for people
1. Second-laptop install: copy `dist/catscreen_*.tar.gz`, run `gunzip -c catscreen_*.tar.gz | docker load` then `docker run --rm -p 8501:8501 catscreen:demo`, and time it (target < 5 min).
2. Dry run twice with Wi-Fi off following `docs/demo_script.md`; an outsider asks 3 hard questions; screen recording on the USB stick.
3. Tagged `v0.1-demo` on 1 Dec 2026 for a showcase on this machine only (image from `dist/catscreen_9ce62bc.tar.gz`, manifest `docs/release/manifest_v0.1-demo.json`). Items 1 and 2 were not done for this tag: no second laptop or USB stick was available. Do them before showing it on any other machine.

## Note
The build prints one benign warning (`CopyIgnoredFile`): `COPY .` is filtered by the whitelist `.dockerignore`, which is intended.
