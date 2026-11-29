# CatScreen demo script (6 steps, about 12 minutes)

Run from the Docker image with Wi-Fi off: `docker load < catscreen_<git>.tar.gz` (first time only),
then `docker run --rm -p 8501:8501 catscreen:demo`, and open http://localhost:8501.

| # | Page | Do | Say / point at |
|---|---|---|---|
| 1 | Home | Scroll to **Acceptance status** and the model cards. | Every number comes from saved model cards. Targets that were missed are listed, not hidden. Point out the licences (Fe-HCl-317 is non-commercial). |
| 2 | Catalyst Screener | `Ni3Cu`, adsorbate **C**. | Most stable C* energy with its 90 % interval and site; the per-site table (we predict every site and take the minimum, as Mamun did); the domain verdict in words; the 5 nearest training surfaces with true DFT values. |
| 3 | Catalyst Screener | Change to a surface **not** in the DFT set (e.g. `Ni3Fe`), then open **Validation**. | How the domain flag reacts; the two splits (unseen compositions vs unseen element pairs), the baselines, error vs domain distance. Then the UMA panel: cached value with anomaly count, and why the live button is optional. |
| 4 | Screening Map | Default C vs O; hover Ni, Pt, Cu, Ni-Cu. Rank O* by "closest to a target" (e.g. −0.5 eV). | Colour = domain. Hover shows the interval. Download the **DFT export ZIP** and open one POSCAR/INCAR: fixed layers, ISPIN/MAGMOM for Ni, dipole correction, references in the README. |
| 5 | Inhibitor QSAR | Pick the demo molecule (cinnamaldehyde thiosemicarbazone). | Domain verdict **first** (in domain: thiosemicarbazone neighbours), then IE % with interval; top-5 SHAP; neutral vs protonated xTB descriptors (1 M HCl). |
| 6 | Inhibitor QSAR | Pick the "outside the domain" example, then type an invalid SMILES (`C1CC(`). Open **Validation**. | The warning when outside the domain; a clear error, no crash; external R² 0.40 vs target 0.6 shown honestly with CV spread, Y-randomisation, Williams plot. |

## Dry-run checklist (twice in a row, Wi-Fi off)
- [ ] Wi-Fi physically off (or airplane mode) before `docker run`
- [ ] Steps 1–6 run without an error, twice
- [ ] Page loads feel under 3 s; Screener answers under 1 s; note the demo-laptop numbers in `docs/phase6_status.md`
- [ ] Someone outside the team asks three hard questions (below), and the answers hold
- [ ] Screen recording of one clean run saved next to the image on the USB stick

## Expected hard questions and where the answer is
1. **"How do you know the alloy isn't in training?"** Splits group by composition, and a stricter split groups by element pair; leave-one-metal-out as a stress test. Screener › Validation; a test asserts no composition is in two folds.
2. **"Why trust an ML energy?"** Beats three baselines (adsorbate mean, linear site model, scaling relation); conformal intervals with measured coverage; domain flag whose flagged error is visibly higher; independent UMA ranking check (when run).
3. **"What's the reference state?"** Shown on every energy label: ΔE_ads vs gas-phase references H₂, CH₄, H₂O, N₂, H₂S as in Mamun et al.; listed again in every export README.
4. **"Does IE % depend on concentration?"** Yes. The model is restricted to one condition family (1 mM, carbon steel, 1 M HCl, EIS, 25–30 °C), stated on the page; other conditions are out of scope.
5. **"Can I run DFT from this?"** Yes: the export ZIP has POSCAR (selective dynamics), INCAR (BEEF-vdW, spin for Fe/Co/Ni/Mn, dipole), KPOINTS and a Quantum ESPRESSO input. Geometries are starting points; approximate slabs are labelled.
6. **"Why is the inhibitor R² below target?"** 314 molecules in one condition family, IE % bunched at 80–95 %; reported once on a locked scaffold split; Y-randomisation rules out chance; the domain check halves the error.
