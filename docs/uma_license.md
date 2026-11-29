# UMA access and licence (Phase 0)

Checked 29 Nov 2026 via the Hugging Face API and the public `LICENSE` file of `facebook/UMA`.

- **Gating:** `manual`. A human approves each request, so allow days. Downloading checkpoints without approval returns HTTP 401.
- **Checkpoints available:** `uma-s-1p2p1.pt` (the plan's model), `uma-s-1p2p1-ft-d4rev`, `uma-s-1p2p1-ft-r2scan`, `uma-m-1p1`, plus `references/form_elem_refs.yaml` and `iso_atom_elem_refs.yaml` (elemental reference energies, useful for the Phase 3 gas-reference step).
- **Licence:** FAIR Chemistry License v1 (updated 13 Oct 2026). A copy is in `licenses/LICENSE-UMA.txt`.
  - 1(a): non-exclusive, worldwide, royalty-free right to use, reproduce, **distribute** and modify, including weights.
  - 1(b)(i): anyone we distribute to must receive the same terms **and a copy of the licence**.
  - 1(b)(ii): **credit UMA** in any publication of results.
  - 1(b)(iii): follow the **FAIR Chemistry Acceptable Use Policy**. It excludes military, warfare, **nuclear industries**, ITAR-controlled activities and weapons, among others. Catalysis and corrosion screening for industry is fine. Check each client's use case against it.
  - There is no non-commercial restriction.

## Action for Chem (cannot be automated)
1. Create or choose the team Hugging Face account, open https://huggingface.co/facebook/UMA and request access.
2. Once approved: `hf auth login`, then `python -c "from fairchem.core import pretrained_mlip; pretrained_mlip.get_predict_unit('uma-s-1p2p1', device='cpu')"` caches the weights (**2.33 GB**; check free disk first).
