# Phase 0 status — 29 Nov 2026

| Exit gate | Status |
|---|---|
| One GraphQL page returns rows with the expected fields | **Blocked on API key.** The endpoint moved to `api-catalysis-hub.slac.stanford.edu/graphql` and now needs a free ORCID-linked key. The record shape is confirmed from the paper (`docs/mamun_setup.md`), and the parsers match it. |
| `fairchem`, `rdkit` and xTB work in the env | **Done.** fairchem 2.26.0 imports and lists `uma-s-1p2p1`. RDKit 2026.09.2. GFN2-xTB via tblite 0.8 gives HOMO/LUMO/dipole in vacuum and ALPB water. |
| UMA access requested | **Action for Chem:** gating is manual (request at huggingface.co/facebook/UMA). The licence has been read (`docs/uma_license.md`): redistribution is allowed under the same terms. |
| Lock file | **Done.** `requirements.lock`, 137 packages. |
| CI | **Done.** `.github/workflows/ci.yml` runs ruff and pytest on a light env. The repo has no GitHub remote yet. |
| Docker size estimate | **~5.5 GB** (miniforge base 0.4 + env ~2.5 + UMA weights 2.33 + data/models 0.2). Not built yet: needs about 11 GB free. |
| Mamun setup notes | **Done.** `docs/mamun_setup.md` |

## Findings that changed the plan
1. **The Catalysis-Hub API needs a key**, and the guide's URL redirects.
2. **The Mamun slab is 3 layers, 2×2, 0.25 ML, with the bottom 2 layers fixed.** The guide's 3×3×4 UMA slab would not match. Phase 3 is updated.
3. **N is referenced to ½N₂**, not NH₃.
4. **The UMA licence allows redistribution.** Review item #12 was too strict and has been corrected.
5. **fairchem-core 2.26 pins torch 2.13** and pulls about 3 GB of CUDA packages on Linux. We install it `--no-deps` with CPU torch. On the GPU box, install the CUDA extras normally.
6. **The UMA checkpoint is 2.33 GB.**
7. **Disk: 5.4 GB free on this laptop.** Not enough for the UMA weights plus a Docker build. Reclaimable space: about 56 GB of unused Docker images, 11 GB of Docker build cache, and the 15 GB npm cache. This is the user's call; nothing was deleted.

## Environment recipe (reproducible)
```
python3.11 -m venv .venv
.venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.13.*"
.venv/bin/pip install --no-cache-dir --no-deps fairchem-core==2.26.0
.venv/bin/pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
```
