PY := .venv/bin/python
.PHONY: probe-a data-a clean-a data-b test lint
probe-a:   ## 2-row API probe (needs CATHUB_API_KEY in .env)
	$(PY) -m catscreen.a_fetch --probe
data-a:    ## A1 fetch Mamun dataset (resumable)
	$(PY) -m catscreen.a_fetch
clean-a: data/raw/mamun_raw.parquet  ## A2 clean + report + hand-check sheet
	$(PY) -m catscreen.a_clean
data-b:    ## B1 collect + B2 curate
	$(PY) -m catscreen.b_collect && $(PY) -m catscreen.b_curate
test:
	$(PY) -m pytest -q
lint:
	.venv/bin/ruff check catscreen tests
