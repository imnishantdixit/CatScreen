PY := .venv/bin/python
.PHONY: help catchup verify-labels phase6 acceptance docker-build docker-smoke docker-save release phase1 phase2 phase3 phase4 app app-preview preview features-b train-b demo-b uma-a uma-a-fast uma-bench uma-emt export-a probe-a schema-a data-a clean-a structures-a features-a train-a train-a-quick screen-a data-b test lint

phase1: data-b data-a clean-a structures-a test  ## everything in Phase 1 (Module A needs CATHUB_API_KEY in .env)

phase2: features-a train-a screen-a  ## Module A descriptors, model, validation, screening map

phase3: uma-a uma-bench export-a  ## UMA calibration/validation/demo cache, timing, DFT export (needs UMA access)

ADS ?= O
uma-a:          ## A5 UMA relaxations: calibrate (pure metals), validate (alloys), demo cache. Resumable; hours on CPU
	$(PY) -m catscreen.a_uma --calc uma
uma-a-fast:     ## A5 demo-speed run (fmax 0.10)
	$(PY) -m catscreen.a_uma --calc uma --fast
uma-bench:      ## time one live UMA query (all sites, one surface x O) vs the 90 s live budget
	$(PY) -m catscreen.a_uma --calc uma --benchmark
uma-emt:        ## plumbing check of the UMA pipeline with ASE EMT (writes emt_* files only, never uma_*)
	$(PY) -m catscreen.a_uma --calc emt --reference gas
export-a:       ## A6 DFT export zip for the top 10 surfaces (make export-a ADS=C)
	$(PY) -m catscreen.a_export --adsorbate $(ADS)

features-a:     ## A3 descriptors (Magpie context + binding-site block)
	$(PY) -m catscreen.a_features
train-a:        ## A4 XGBoost + baselines + conformal + AD over 3 split types (~20-40 min on CPU)
	$(PY) -m catscreen.a_train
train-a-quick:  ## A4 plumbing check: 150 trees, no leave-one-metal-out
	$(PY) -m catscreen.a_train --quick
screen-a:       ## A4b screening map for every surface x adsorbate
	$(PY) -m catscreen.a_screen

probe-a:        ## 2-row API probe: check field names and site-label format
	$(PY) -m catscreen.a_fetch --probe
schema-a:       ## print GraphQL System type fields (checks the structure query)
	$(PY) -m catscreen.a_structures --schema
data-a:         ## A1 fetch Mamun dataset (resumable)
	$(PY) -m catscreen.a_fetch
clean-a:        ## A2 clean + Phase 1 gate + report + 20-row hand-check sheet
	$(PY) -m catscreen.a_clean
structures-a:   ## A1b download Mamun slabs for calibration/test/demo surfaces
	$(PY) -m catscreen.a_structures
structures-a-offline: ## A1b manifest from geometries already on disk (no network)
	$(PY) -m catscreen.a_structures --offline
catchup:        ## once CATHUB_API_KEY is in .env: Module A data -> label check -> train -> UMA (if weights) -> image
	$(MAKE) probe-a data-a clean-a structures-a verify-labels
	$(MAKE) test phase2
	@if $(PY) -c "import sys; from catscreen.app_core import uma_checkpoint; sys.exit(uma_checkpoint() is None)"; \
	  then $(MAKE) uma-a uma-bench; else echo "UMA weights not installed: skipping Phase 3 (app shows UMA as pending)"; fi
	$(MAKE) phase6
verify-labels:  ## A2b check the site-label A/B assumption against the downloaded DFT geometries
	$(PY) -m catscreen.a_verify_labels

IMAGE ?= catscreen:demo
WITH_UMA ?= $(if $(wildcard docker/weights/*.pt),1,0)
MIN_FREE_GB ?= 8
phase6:         ## build, smoke-test with no network, refresh acceptance, rebuild so the image carries it, save, hash
	$(MAKE) docker-build && $(MAKE) docker-smoke && $(MAKE) acceptance && $(MAKE) docker-build && $(MAKE) docker-save && $(MAKE) release

acceptance:     ## acceptance table from the artifacts (models/acceptance.json, shown on Home) + golden predictions
	$(PY) -m catscreen.acceptance --golden
docker-build:   ## build the offline image (refuses if the disk has < MIN_FREE_GB free)
	@free=$$(df -BG --output=avail / | tail -1 | tr -dc 0-9); \
	if [ $$free -lt $(MIN_FREE_GB) ]; then echo "Only $${free} GB free; the build needs about $(MIN_FREE_GB) GB. Free space first (e.g. docker builder prune)."; exit 1; fi
	docker build -f docker/Dockerfile --build-arg WITH_UMA=$(WITH_UMA) -t $(IMAGE) .
docker-smoke:   ## run the image with --network none, render every page inside it (reports/docker_smoke.json)
	$(PY) -m catscreen.docker_smoke --image $(IMAGE)
docker-save:    ## dist/catscreen_<git>.tar.gz + .sha256 for the USB stick
	mkdir -p dist && docker save $(IMAGE) | gzip -1 > dist/catscreen_$$(git rev-parse --short HEAD).tar.gz
	cd dist && sha256sum catscreen_*.tar.gz > SHA256SUMS && cat SHA256SUMS
RELEASE_TAG ?= v0.1-demo-rc2
release:        ## archive artifact hashes in docs/release/ (does NOT tag; tag after the final gate)
	$(PY) -m catscreen.release --tag $(RELEASE_TAG)

app:            ## run the offline app on the real artifacts (http://localhost:8501)
	cd app && HF_HUB_OFFLINE=1 ../$(PY) -m streamlit run Home.py
preview:        ## build data/preview: Module A on SYNTHETIC data (red banner) + real Module B
	$(PY) -m catscreen.preview
app-preview: preview  ## run the app on the preview workdir
	cd app && HF_HUB_OFFLINE=1 CATSCREEN_WORKDIR=$(CURDIR)/data/preview ../$(PY) -m streamlit run Home.py

phase4: features-b train-b demo-b  ## Module B descriptors, QSAR model + validation, demo check

features-b:     ## B3 RDKit + GFN2-xTB (tblite, ALPB water) descriptors, cached per InChIKey
	$(PY) -m catscreen.b_features
train-b:        ## B4 model selection (5x5 scaffold CV), Y-randomisation, locked external test (~15-20 min)
	$(PY) -m catscreen.b_train
demo-b:         ## B5 demo molecules: domain verdict first, then the prediction
	$(PY) -m catscreen.b_domain --demo

data-b:         ## B1 collect, B2 curate, B2b hand-check sheet
	$(PY) -m catscreen.b_collect && $(PY) -m catscreen.b_curate && $(PY) -m catscreen.b_handcheck
test:
	$(PY) -m pytest -q
lint:
	.venv/bin/ruff check catscreen tests

help:           ## list the make targets
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## */\t/' | expand -t 24
