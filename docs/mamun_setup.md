# Mamun et al. 2019 — computational setup (Phase 0 reading)

Source: Mamun, Winther, Boes & Bligaard, *Sci. Data* 6, 76 (2019), doi:10.1038/s41597-019-0080-z (CC BY 4.0).
Read 29 Nov 2026. These numbers decide the Phase 3 UMA protocol and the Phase 3 DFT-export templates.

## DFT settings

| Setting | Value |
|---|---|
| Code | Quantum ESPRESSO 5.1 |
| Functional | **BEEF-vdW** (OC20/UMA training data is RPBE, so expect a systematic offset; see review item #6) |
| Cutoffs | 500 eV wavefunction / 5000 eV density |
| k-points | (12,12,12) bulk; **(6,6,1) slab** |
| Smearing | Fermi–Dirac, 0.15 eV |
| Spin | Spin-polarised **only for alloys containing Fe, Mn, Co, Ni**. Initial moments: Fe 3, Mn 3, Co 2, Ni 1 μB; all others 0. |
| Slab | **3 layers, 2×2 surface cell; bottom 2 layers fixed**, top layer and adsorbate relaxed |
| Coverage | One adsorbate per 2×2 cell = **0.25 ML** |
| Facets | (111) for A1 and L1₂; (101) for L1₀ |
| Lattice constants | A1/L1₂: equation of state; L1₀: variable-cell optimisation at 800 eV |
| Space | 37 metals, 2,035 surfaces (37 A1 + 1,332 L1₂ + 666 L1₀); ~65,000 completed of 96,015 combinations |

## Gas-phase references (Eq. 1: E_ads = E_slab+ads − E_slab − Σ αᵢ E_gas,i)

| Adsorbate | Reference |
|---|---|
| H* | ½ H₂ |
| N* | ½ N₂ (**not NH₃**; corrects BUILD_PLAN Phase 1 guess) |
| C* | CH₄ − 2 H₂ |
| O* | H₂O − H₂ |
| S* | H₂S − H₂ |
| CH*, CH₂*, CH₃* | CH₄ − 1.5 / 1 / 0.5 H₂ |
| OH* | H₂O − ½ H₂ |
| NH* | ½ N₂ + ½ H₂ |
| SH* | H₂S − ½ H₂ |

App label: "ΔE_ads (eV) relative to H₂, N₂, CH₄, H₂O, H₂S gas".

## Site labels (format confirmed, matches `a_clean.parse_site`)

`<type>|<ensemble>[|<extra>]`. Number of unique sites: A1 = 4, L1₂ = 9, L1₀ = 10.
- `ontop|A`
- `bridge|A_B|A`: the third field is the neighbouring atom type
- `hollow|A_A_B|FCC` / `HCP`
- `4fold|A_A_B_B` (L1₀ 101)
- `subsurface`: the adsorbate went below the surface. **Flag these and exclude them from surface-site screening.**

The paper notes that some energies are missing because of surface reconstruction, mismatched magnetic states, or SCF non-convergence.

## API record shape (from the paper's own example)

```
{'Equation': 'CH4(g) - 2.0H2(g) + * -> C*', 'chemicalComposition': 'Mo3Ru9',
 'coverages': {'C': 0.25}, 'dftCode': 'Quantum ESPRESSO 5.1', 'dftFunctional': 'BEEF-vdW',
 'facet': '111', 'products': {'Cstar': 1}, 'reactants': {'star': 1, 'H2gas': -2.0, 'CH4gas': 1.0},
 'reactionEnergy': 1.2069, 'sites': {'C': 'hollow|A_A_A|HCP'}, 'surfaceComposition': 'Ru3Mo'}
```

`chemicalComposition` is the slab cell (Mo3Ru9 = 12 atoms = 3 layers × 2×2), and `surfaceComposition` is the bulk stoichiometry.

## Consequences for the build plan

1. **Phase 3 UMA protocol must match this geometry:** 3-layer 2×2 slab, bottom 2 fixed, 0.25 ML. The guide's `fcc111(..., (3,3,4))` is a different coverage (1/9 ML) and thickness, so a calibration fit would absorb a physical difference. Use 2×2×3. That is also about 4× cheaper for UMA.
2. **Prefer real Mamun geometries** (via `reactionSystems` / aseId) over building slabs ourselves.
3. **DFT export templates** use these settings by default (BEEF-vdW, 500 eV, 6×6×1, MAGMOM as above) so the client can extend the dataset consistently.
4. Spin is only set for Fe/Mn/Co/Ni alloys. Pure Ni in UMA (oc20) is implicitly spin-averaged, which is a known source of error for magnetic hosts; check Ni/Co/Fe residuals separately.
5. **Licence:** the paper and data are CC BY 4.0, so redistribution inside the app is fine with attribution.
