"""
=============================================================================
Polymer-specific molecular descriptors for RDKit mol objects.
=============================================================================
Provides a single public function, ``compute_polymer_features``, that returns
a dictionary of descriptors relevant to polymer-like structures encoded as
RDKit molecules (including wildcard * atoms representing attachment points).

The descriptor set includes:
  - star/attachment-point features (n_stars, shortest star-star path)
  - graph-theory features (diameter, mean graph distance)
  - classic physicochemical descriptors (MW, LogP, TPSA, HBD/HBA, ...)
  - ring counts, fraction sp3, rotatable bonds
  - element ratios
  - per-star normalized variants
  - RDKit graph descriptors (BertzCT, BalabanJ, HallKierAlpha)

All descriptor calculations are wrapped so that a failure in one calculation
does not prevent the rest from being returned; failed values are reported as
0.0 and optionally logged when ``warnings`` are enabled.
=============================================================================
"""

import warnings
from collections import Counter

import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, GraphDescriptors
from rdkit.Chem.rdMolDescriptors import (
    CalcTPSA,
    CalcNumHBD,
    CalcNumHBA,
    CalcNumRotatableBonds,
    CalcNumRings,
    CalcNumAromaticRings,
    CalcNumAliphaticRings,
    CalcNumSaturatedRings,
    CalcNumHeterocycles,
    CalcFractionCSP3,
)

__all__ = ["compute_polymer_features"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_float(func, default=0.0, mol=None):
    """Call ``func`` and return ``default`` on any exception."""
    try:
        value = func(mol) if mol is not None else func()
        if value is None:
            return default
        if isinstance(value, (int, float, np.number)):
            if np.isfinite(value):
                return float(value)
            return default
        return float(value)
    except Exception as exc:
        if mol is not None:
            warnings.warn(f"Descriptor failed: {exc}")
        return default


def _get_star_indices(mol):
    """Return indices of RDKit atoms representing polymer stars ('*', atomic number 0)."""
    if mol is None:
        return []
    return [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]


def _star_shortest_path(mol, star_indices):
    """Shortest path length between any two distinct star atoms."""
    if mol is None or len(star_indices) < 2:
        return 0
    try:
        shortest = float("inf")
        n_stars = len(star_indices)
        for i in range(n_stars):
            for j in range(i + 1, n_stars):
                path = Chem.GetShortestPath(mol, star_indices[i], star_indices[j])
                if path:
                    shortest = min(shortest, len(path) - 1)
        return int(shortest) if np.isfinite(shortest) else 0
    except Exception as exc:
        warnings.warn(f"Star shortest path failed: {exc}")
        return 0


def _graph_distance_stats(mol):
    """Compute graph diameter and mean heavy-atom distance."""
    if mol is None or mol.GetNumHeavyAtoms() < 2:
        return 0.0, 0.0
    try:
        dist_matrix = Chem.GetDistanceMatrix(mol)
        if dist_matrix is None or dist_matrix.size == 0:
            return 0.0, 0.0
        # Upper triangle of the symmetric distance matrix (no self-distances).
        upper = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
        upper = np.asarray(upper, dtype=float)
        upper = upper[np.isfinite(upper)]
        if upper.size == 0:
            return 0.0, 0.0
        diameter = float(upper.max())
        mean_dist = float(upper.mean())
        return diameter, mean_dist
    except Exception as exc:
        warnings.warn(f"Graph distance stats failed: {exc}")
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_polymer_features(mol):
    """
    Compute a dictionary of polymer-specific descriptors for an RDKit mol.

    Parameters
    ----------
    mol : rdkit.Chem.rdchem.Mol or None
        Input molecule. None is accepted and yields a dictionary of zeros.

    Returns
    -------
    dict
        Mapping descriptor_name -> float/int value. Keys are stable so that
        multiple calls can be stacked into a DataFrame.
    """
    d = {}

    # Star / attachment-point descriptors
    star_indices = _get_star_indices(mol)
    d["n_stars"] = len(star_indices)
    d["star_shortest_path"] = _star_shortest_path(mol, star_indices)

    # Graph-theory descriptors
    diameter, mean_dist = _graph_distance_stats(mol)
    d["graph_diameter"] = diameter
    d["mean_graph_distance"] = mean_dist

    # Physicochemical descriptors
    d["MW"] = _safe_float(Descriptors.MolWt, mol=mol)
    d["LogP"] = _safe_float(Crippen.MolLogP, mol=mol)
    d["TPSA"] = _safe_float(CalcTPSA, mol=mol)
    d["HBD"] = int(_safe_float(CalcNumHBD, default=0.0, mol=mol))
    d["HBA"] = int(_safe_float(CalcNumHBA, default=0.0, mol=mol))
    d["NumRotatableBonds"] = int(_safe_float(CalcNumRotatableBonds, default=0.0, mol=mol))
    d["FractionSP3"] = _safe_float(CalcFractionCSP3, mol=mol)

    # Ring counts
    d["NumRings"] = int(_safe_float(CalcNumRings, default=0.0, mol=mol))
    d["NumAromaticRings"] = int(_safe_float(CalcNumAromaticRings, default=0.0, mol=mol))
    d["NumAliphaticRings"] = int(_safe_float(CalcNumAliphaticRings, default=0.0, mol=mol))
    d["NumSaturatedRings"] = int(_safe_float(CalcNumSaturatedRings, default=0.0, mol=mol))
    d["NumHeterocycles"] = int(_safe_float(CalcNumHeterocycles, default=0.0, mol=mol))

    # Graph descriptors
    d["BertzCT"] = _safe_float(GraphDescriptors.BertzCT, mol=mol)
    d["BalabanJ"] = _safe_float(GraphDescriptors.BalabanJ, mol=mol)
    d["HallKierAlpha"] = _safe_float(GraphDescriptors.HallKierAlpha, mol=mol)

    # Element counts and ratios
    elem_counts = Counter()
    if mol is not None:
        try:
            elem_counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms())
        except Exception as exc:
            warnings.warn(f"Element counting failed: {exc}")

    for elem in ["C", "N", "O", "S", "F", "Cl", "Br", "P", "Si"]:
        d[f"n{elem}"] = elem_counts.get(elem, 0)

    n_heavy = max(mol.GetNumHeavyAtoms(), 1) if mol is not None else 1
    for elem in ["C", "N", "O", "S", "F", "Cl", "Br", "P", "Si"]:
        d[f"{elem}_ratio"] = d[f"n{elem}"] / n_heavy

    # Per-star normalized descriptors
    n_stars = max(d["n_stars"], 1)
    per_star_keys = [
        "MW", "LogP", "TPSA", "HBD", "HBA",
        "NumRotatableBonds", "NumRings", "FractionSP3",
        "BertzCT", "BalabanJ", "HallKierAlpha",
    ]
    for key in per_star_keys:
        d[f"{key}_per_star"] = d[key] / n_stars

    return d
