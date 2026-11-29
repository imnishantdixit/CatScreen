"""A5a — Slabs, adsorption sites and initial adsorbate geometries for UMA verification.

Slab model matches Mamun et al. 2019 (docs/mamun_setup.md): 3 layers, 2x2 surface cell (4 atoms per
layer, so one adsorbate = 0.25 ML), bottom 2 layers fixed.

Slab sources, in order of preference:
  1. "mamun": the relaxed DFT slab downloaded in Phase 1 (data/structures, structures_manifest).
  2. "approximate": an ASE-built ordered slab with the right L1_2 / L1_0 ordering on the close-packed
     plane and a Vegard's-law lattice constant from elemental atomic volumes. Every result from it
     is labelled approximate. For L1_0, Mamun's (101) facet of the 2-atom body-centred tetragonal
     cell is the (111) plane of the 4-atom face-centred cell, i.e. close-packed with alternating
     A/B rows; with c/a = 1 that is what is built here.

Sites are found geometrically on the top layer and labelled the same way as Mamun's site strings
(site_type + ensemble 'A_A_B' + FCC/HCP), so UMA sites line up with the DFT site labels.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import surface
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii, reference_states
from ase.io import read

from catscreen.a_clean import bulk_structure, parse_composition
from catscreen.common.io import path

LAYER_TOL = 0.6  # Å, atoms closer than this in z belong to one layer
FACET = {"A1": "111", "L1_2": "111", "L1_0": "101"}
# heavy atom, number of H, H directions as (theta from +z, phi) in degrees
ADSORBATE_SHAPES = {
    "C": ("C", 0, []), "O": ("O", 0, []), "H": ("H", 0, []), "N": ("N", 0, []), "S": ("S", 0, []),
    "CH": ("C", 1, [(0.0, 0.0)]),
    "CH2": ("C", 2, [(55.0, 0.0), (55.0, 180.0)]),
    "CH3": ("C", 3, [(70.5, 0.0), (70.5, 120.0), (70.5, 240.0)]),
    "OH": ("O", 1, [(0.0, 0.0)]),
}
XH_BOND = {"C": 1.10, "O": 0.98}


def elements_ab(composition: str) -> tuple[str, str]:
    """Element A = first (majority) element, as in a_clean.clean(); B = A for pure metals."""
    els = list(parse_composition(composition))
    return els[0], (els[1] if len(els) > 1 else els[0])


def atomic_volume(el: str) -> float:
    """Elemental atomic volume (Å^3) from ASE reference states; used only for the approximate slab."""
    ref = reference_states[atomic_numbers[el]]
    sym, a = ref["symmetry"], ref.get("a")
    if sym == "fcc":
        return a**3 / 4
    if sym == "bcc":
        return a**3 / 2
    if sym == "hcp":
        c = ref.get("c/a", 1.633) * a
        return np.sqrt(3) / 2 * a**2 * c / 2
    if sym == "diamond":
        return a**3 / 8
    if sym == "sc":
        return a**3
    if el == "Mn":  # alpha-Mn: complex cubic cell with 58 atoms (ASE gives only a)
        return a**3 / 58
    if el == "Ga":  # alpha-Ga: orthorhombic Cmca cell with 8 atoms
        return a**3 * ref["b/a"] * ref["c/a"] / 8
    raise ValueError(f"no reference volume for {el} ({sym}); supply the Mamun slab instead")


def vegard_fcc_a(composition: str) -> float:
    comp = parse_composition(composition)
    total = sum(comp.values())
    v = sum(n * atomic_volume(el) for el, n in comp.items()) / total
    return float((4 * v) ** (1 / 3))


def approximate_slab(composition: str, vacuum: float = 7.5, layers: int = 3) -> Atoms:
    comp = parse_composition(composition)
    struct = bulk_structure(comp)
    a_el, b_el = elements_ab(composition)
    a = vegard_fcc_a(composition)
    frac = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    if struct == "A1":
        symbols = [a_el] * 4
    elif struct == "L1_2":  # minority on the cube corner, majority on face centres
        symbols = [b_el, a_el, a_el, a_el]
    elif struct == "L1_0":  # alternating (001) planes
        symbols = [a_el, a_el, b_el, b_el]
    else:
        raise ValueError(f"{composition}: unsupported bulk structure {struct}")
    bulk = Atoms(symbols, scaled_positions=frac, cell=[a, a, a], pbc=True)
    slab = surface(bulk, (1, 1, 1), layers=layers, vacuum=vacuum)  # 2x2 cell, 4 atoms per plane
    slab.pbc = (True, True, True)
    slab.info.update(composition=composition, bulk_structure=struct, facet=FACET[struct],
                     slab_source="approximate", lattice_a=a)
    return fix_bottom(slab)


def mamun_slab(composition: str, facet: str) -> Atoms | None:
    """The Phase 1 DFT slab for this surface, or None if it was not downloaded."""
    from catscreen.a_structures import composition_key
    mf = path("processed", "structures_manifest.parquet")
    if not mf.exists():
        return None
    m = pd.read_parquet(mf)
    m = m[(m["kind"] == "slab") & (m["facet"].astype(str) == str(facet))]
    m = m[[composition_key(c) == composition_key(composition) for c in m["composition"]]]
    if m.empty:
        return None
    slab = read(path("structures", m.iloc[0]["file"]))
    slab.pbc = (True, True, True)
    slab.info.update(composition=composition, bulk_structure=bulk_structure(parse_composition(composition)),
                     facet=str(facet), slab_source="mamun")
    return fix_bottom(slab)


def get_slab(composition: str, facet: str | None = None, vacuum: float = 7.5) -> Atoms:
    facet = facet or FACET[bulk_structure(parse_composition(composition))]
    return mamun_slab(composition, facet) or approximate_slab(composition, vacuum=vacuum)


def layer_index(atoms: Atoms, tol: float = LAYER_TOL) -> np.ndarray:
    """0 = bottom layer. Clusters z coordinates with a gap tolerance."""
    z = atoms.positions[:, 2]
    order = np.argsort(z)
    idx = np.empty(len(z), dtype=int)
    layer, last = 0, z[order[0]]
    for i in order:
        if z[i] - last > tol:
            layer += 1
        idx[i] = layer
        last = z[i]
    return idx


def fix_bottom(slab: Atoms, n_fixed: int = 2) -> Atoms:
    lay = layer_index(slab)
    slab.set_constraint(FixAtoms(indices=np.where(lay < n_fixed)[0]))
    return slab


@dataclass(frozen=True)
class Site:
    site_type: str        # ontop | bridge | hollow
    ensemble: str         # 'A', 'A_B', 'A_A_B', ...
    subtype: str          # '' | 'FCC' | 'HCP'
    xy: tuple[float, float]
    atoms: tuple[int, ...]

    @property
    def label(self) -> str:
        return "|".join(x for x in (self.site_type, self.ensemble, self.subtype) if x)


def _wrap(xy: np.ndarray, cell2: np.ndarray) -> np.ndarray:
    frac = np.linalg.solve(cell2.T, xy)
    frac -= np.floor(frac + 1e-8)
    return cell2.T @ frac


def _min_image_dist(a: np.ndarray, b: np.ndarray, cell2: np.ndarray) -> float:
    return min(np.linalg.norm(a - b + i * cell2[0] + j * cell2[1])
               for i, j in itertools.product((-1, 0, 1), repeat=2))


def find_sites(slab: Atoms, element_a: str | None = None) -> list[Site]:
    """Symmetry-distinct (by Mamun-style label) ontop, bridge and hollow sites of the top layer."""
    if element_a is None:
        element_a, _ = elements_ab(slab.info.get("composition") or slab.get_chemical_formula())
    n = slab.info.get("n_slab", len(slab))
    metal = slab[:n]
    lay = layer_index(metal)
    top = np.where(lay == lay.max())[0]
    second = np.where(lay == lay.max() - 1)[0]
    cell2 = np.array(metal.cell[:2, :2])
    pos = metal.positions
    syms = metal.get_chemical_symbols()
    imgs = [(k, pos[k, :2] + i * cell2[0] + j * cell2[1])
            for i, j in itertools.product((-1, 0, 1), repeat=2) for k in top]
    nn = 1.15 * min(d for (_, p), (_, q) in itertools.combinations(imgs, 2)
                    if (d := np.linalg.norm(p - q)) > 0.5)

    def ensemble(ks) -> str:
        return "_".join(sorted("A" if syms[k] == element_a else "B" for k in ks))

    found: dict[str, Site] = {}

    def add(site_type, ks, xy, subtype=""):
        xy = _wrap(np.asarray(xy), cell2)
        s = Site(site_type, ensemble(ks), subtype, (float(xy[0]), float(xy[1])), tuple(int(k) for k in ks))
        found.setdefault(s.label, s)

    for k in top:
        add("ontop", [k], pos[k, :2])
    near = [(a, b) for a, b in itertools.combinations(range(len(imgs)), 2)
            if np.linalg.norm(imgs[a][1] - imgs[b][1]) < nn]
    for a, b in near:
        add("bridge", [imgs[a][0], imgs[b][0]], (imgs[a][1] + imgs[b][1]) / 2)
    nbrs: dict[int, set[int]] = {}
    for a, b in near:
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    for a, b in near:
        for c in nbrs[a] & nbrs[b]:
            if c > b:
                centre = (imgs[a][1] + imgs[b][1] + imgs[c][1]) / 3
                below = any(_min_image_dist(centre, pos[k, :2], cell2) < 0.5 for k in second)
                add("hollow", [imgs[a][0], imgs[b][0], imgs[c][0]], centre, "HCP" if below else "FCC")
    order = {"ontop": 0, "bridge": 1, "hollow": 2}
    return sorted(found.values(), key=lambda s: (order[s.site_type], s.label))


def classify_xy(slab: Atoms, xy, sites: list[Site]) -> Site:
    cell2 = np.array(slab.cell[:2, :2])
    return min(sites, key=lambda s: _min_image_dist(np.asarray(xy), np.asarray(s.xy), cell2))


def place_adsorbate(slab: Atoms, site: Site, adsorbate: str) -> Atoms:
    """Heavy atom above the site at a covalent-radius height; H atoms pointing away from the surface."""
    heavy, n_h, angles = ADSORBATE_SHAPES[adsorbate]
    pos = slab.positions
    top_z = pos[list(site.atoms), 2].max()
    d = covalent_radii[atomic_numbers[heavy]] + np.mean([covalent_radii[slab.numbers[k]] for k in site.atoms])
    cell2 = np.array(slab.cell[:2, :2])
    r_in = np.mean([_min_image_dist(np.asarray(site.xy), pos[k, :2], cell2) for k in site.atoms])
    centre = np.array([site.xy[0], site.xy[1], top_z + float(np.sqrt(max(d**2 - r_in**2, 0.8**2)))])
    ads = [centre]
    bond = XH_BOND.get(heavy, 1.0)
    for theta, phi in angles:
        t, p = np.radians(theta), np.radians(phi)
        ads.append(centre + bond * np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)]))
    out = slab.copy()
    out += Atoms(heavy + "H" * n_h, positions=ads)
    out.set_constraint([c.copy() for c in slab.constraints])  # slab atom indices are unchanged
    out.info.update(slab.info, adsorbate=adsorbate, site=site.label, n_slab=len(slab))
    return out
