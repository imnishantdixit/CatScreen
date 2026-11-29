"""SYNTHETIC Catalysis-Hub-shaped data for pipeline tests only. Never used for real results.

Energies follow a simple d-band-like trend on the binding-site atoms (more d-holes and lower
electronegativity bind more strongly) plus noise, so a working pipeline must recover a
low error and an obviously broken one (e.g. scrambled site features) cannot.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

METALS = ["Ni", "Cu", "Pt", "Pd", "Ag", "Au", "Co", "Rh"]
# Element properties (Magpie values) used only to generate synthetic energies.
CHI = {"Ni": 1.91, "Cu": 1.90, "Pt": 2.28, "Pd": 2.20, "Ag": 1.93, "Au": 2.54, "Co": 1.88, "Rh": 2.28}
DHOLES = {"Ni": 2, "Cu": 0, "Pt": 1, "Pd": 0, "Ag": 0, "Au": 0, "Co": 3, "Rh": 2}
ADS = {"C": (0.8, -0.55), "O": (-1.0, -0.40), "H": (-0.2, -0.12), "CH": (0.4, -0.45), "OH": (-0.3, -0.2)}
SITES = {
    "A1": ["ontop|A", "bridge|A_A", "hollow|A_A_A|FCC", "hollow|A_A_A|HCP"],
    "L1_2": ["ontop|A", "ontop|B", "bridge|A_A", "bridge|A_B|A", "hollow|A_A_A|FCC",
             "hollow|A_A_B|FCC", "hollow|A_A_A|HCP", "hollow|A_A_B|HCP"],
    "L1_0": ["ontop|A", "ontop|B", "bridge|A_A", "bridge|B_B", "bridge|A_B|A",
             "hollow|A_A_B|FCC", "hollow|A_B_B|FCC", "4fold|A_A_B_B"],
}
COORD_BONUS = {"ontop": 0.6, "bridge": 0.25, "hollow": 0.0, "4fold": -0.1}
GAS = {"C": {"CH4gas": 1.0, "H2gas": -2.0}, "O": {"H2Ogas": 1.0, "H2gas": -1.0}, "H": {"H2gas": 0.5},
       "CH": {"CH4gas": 1.0, "H2gas": -1.5}, "OH": {"H2Ogas": 1.0, "H2gas": -0.5}}


def surfaces():
    for m in METALS:
        yield m, m, m, "A1", "111"
    for a, b in itertools.permutations(METALS, 2):
        yield f"{a}3{b}", a, b, "L1_2", "111"
    for a, b in itertools.combinations(METALS, 2):
        yield f"{a}{b}", a, b, "L1_0", "101"


def energy(ads, site, a, b, rng):
    base, slope = ADS[ads]
    kind, ens = site.split("|")[0], site.split("|")[1]
    atoms = [a if t == "A" else b for t in ens.split("_")]
    chi = np.mean([CHI[x] for x in atoms])
    holes = np.mean([DHOLES[x] for x in atoms])
    return base + slope * holes + 1.2 * (chi - 2.0) + COORD_BONUS[kind] + rng.normal(0, 0.06)


def make_raw(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, i = [], 0
    for comp, a, b, struct, facet in surfaces():
        for site in SITES[struct]:
            for ads in ADS:
                i += 1
                rows.append({
                    "id": f"syn{i}", "reactionEnergy": float(energy(ads, site, a, b, rng)),
                    "surfaceComposition": comp, "facet": facet,
                    "reactants": json.dumps(GAS[ads] | {"star": 1.0}),
                    "products": json.dumps({f"{ads}star": 1.0}),
                    "sites": json.dumps({ads: site}),
                    "Equation": f"synthetic -> {ads}*", "dftFunctional": "SYNTHETIC",
                    "reactionSystems": "[]",
                })
    return pd.DataFrame(rows)
