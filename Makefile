PY := .venv/bin/python
.PHONY: phase1 probe-a schema-a data-a clean-a structures-a data-b test lint

phase1: data-b data-a clean-a structures-a test  ## everything in Phase 1 (Module A needs CATHUB_API_KEY in .env)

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
data-b:         ## B1 collect, B2 curate, B2b hand-check sheet
	$(PY) -m catscreen.b_collect && $(PY) -m catscreen.b_curate && $(PY) -m catscreen.b_handcheck
test:
	$(PY) -m pytest -q
lint:
	.venv/bin/ruff check catscreen tests
