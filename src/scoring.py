"""Live SMILES scoring for PPO extraction from PoGE.

The original ExtraTrees models were trained on all_struct+tabfm after GA
selection (1126 / 2287 features, CV acc 0.492). TabFM OOF probabilities and
ripser persistence features cannot be computed for newly generated polymers,
so the live scorer uses the GA-selected subset of:

    polymer descriptors (48) + MACCS (167) + ECFP4 (2048)

that *can* be computed from a SMILES string. That keeps 1115 of the 1126
selected features (drops 8 topo + 3 tabfm bits).
"""

from __future__ import annotations

import csv
import os
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys

from src.polymer_features import compute_polymer_features

try:
    from rdkit.Chem import rdFingerprintGenerator

    _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except Exception:  # pragma: no cover - older RDKit
    _MORGAN_GEN = None
    from rdkit.Chem import AllChem


N_POLY = 48
N_TOPO = 19
N_MACCS = 167
N_ECFP4 = 2048
N_TABFM = 5
N_ALL = N_POLY + N_TOPO + N_MACCS + N_ECFP4 + N_TABFM  # 2287

POLY_SLICE = slice(0, N_POLY)
MACCS_SLICE = slice(N_POLY + N_TOPO, N_POLY + N_TOPO + N_MACCS)
ECFP_SLICE = slice(N_POLY + N_TOPO + N_MACCS, N_POLY + N_TOPO + N_MACCS + N_ECFP4)


def load_ga_mask(path: str) -> np.ndarray:
    """Load the 2287-bit GA mask, forcing the mask column to stay a string."""
    with open(path, newline="") as fh:
        row = next(csv.DictReader(fh))
    mask_str = str(row["best_mask"]).strip()
    if len(mask_str) != N_ALL:
        raise ValueError(f"GA mask length {len(mask_str)} != {N_ALL}")
    return np.array([c == "1" for c in mask_str], dtype=bool)


def live_ga_mask(full_mask: np.ndarray) -> np.ndarray:
    """Boolean mask over the concatenated live vector (poly + MACCS + ECFP4)."""
    return np.concatenate(
        [full_mask[POLY_SLICE], full_mask[MACCS_SLICE], full_mask[ECFP_SLICE]]
    )


def parse_mol(smiles: str):
    """Parse a polymer SMILES, retrying wildcard notations used in PolySAS."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    for variant in (smiles, smiles.replace("*", "[*]"), smiles.replace("*", "[H]")):
        mol = Chem.MolFromSmiles(variant)
        if mol is not None:
            return mol
    return None


def is_polymer_smiles(smiles: str) -> bool:
    """True iff the string is a valid polymer with exactly two attachment points."""
    if not isinstance(smiles, str) or smiles.count("*") != 2:
        return False
    mol = parse_mol(smiles)
    if mol is None:
        return False
    stars = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(stars) != 2:
        return False
    bond_types = set()
    for atom in stars:
        if atom.GetDegree() != 1:
            return False
        bond_types.update(bond.GetBondType() for bond in atom.GetBonds())
    return len(bond_types) == 1


def _morgan_bits(mol) -> np.ndarray:
    arr = np.zeros(N_ECFP4, dtype=np.float64)
    try:
        if _MORGAN_GEN is not None:
            fp = _MORGAN_GEN.GetFingerprint(mol)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=N_ECFP4)
        DataStructs.ConvertToNumpyArray(fp, arr)
    except Exception:
        pass
    return arr


def _maccs_bits(mol) -> np.ndarray:
    arr = np.zeros(N_MACCS, dtype=np.float64)
    try:
        fp = MACCSkeys.GenMACCSKeys(mol)
        DataStructs.ConvertToNumpyArray(fp, arr)
    except Exception:
        pass
    return arr


def featurize_mols(mols: Sequence) -> np.ndarray:
    """Return (n, 2263) live feature matrix: poly + MACCS + ECFP4."""
    rows = []
    for mol in mols:
        if mol is None:
            poly = np.zeros(N_POLY, dtype=np.float64)
            maccs = np.zeros(N_MACCS, dtype=np.float64)
            ecfp = np.zeros(N_ECFP4, dtype=np.float64)
        else:
            poly = np.array(list(compute_polymer_features(mol).values()), dtype=np.float64)
            if poly.shape[0] != N_POLY:
                raise RuntimeError(f"polymer feature dim {poly.shape[0]} != {N_POLY}")
            maccs = _maccs_bits(mol)
            ecfp = _morgan_bits(mol)
        rows.append(np.concatenate([poly, maccs, ecfp]))
    X = np.vstack(rows) if rows else np.zeros((0, N_POLY + N_MACCS + N_ECFP4))
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def featurize_smiles(smiles: Sequence[str]) -> Tuple[np.ndarray, List[object], np.ndarray]:
    mols = [parse_mol(s) for s in smiles]
    valid = np.array([m is not None for m in mols], dtype=bool)
    return featurize_mols(mols), mols, valid


class ScoringFunction:
    """Wraps a fitted ExtraTrees (or similar) classifier as a scalar reward."""

    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.live_mask = np.asarray(bundle["live_mask"], dtype=bool)
        self.classes = np.asarray(bundle["classes"])
        self.name = bundle.get("name", "scorer")
        self.max_score = float(self.classes.max()) if len(self.classes) else 4.0

    @classmethod
    def load(cls, path: str) -> "ScoringFunction":
        return cls(joblib.load(path))

    def transform(self, X_live: np.ndarray) -> np.ndarray:
        X = np.asarray(X_live, dtype=float)[:, self.live_mask]
        X = self.scaler.transform(X)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_proba(self, smiles: Sequence[str]) -> np.ndarray:
        X_live, _, _ = featurize_smiles(smiles)
        Xs = self.transform(X_live)
        return self.model.predict_proba(Xs)

    def expected_score(self, smiles: Sequence[str]) -> np.ndarray:
        """E[class | SMILES] in the original 0..4 scale."""
        probs = self.predict_proba(smiles)
        return probs @ self.classes.astype(float)

    @staticmethod
    def soften_proba(probs: np.ndarray, temp: float) -> np.ndarray:
        """Temperature > 1 flattens an overconfident classifier."""
        if temp is None or abs(float(temp) - 1.0) < 1e-12:
            return probs
        logp = np.log(np.clip(probs, 1e-8, 1.0)) / float(temp)
        logp = logp - logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

    def reward(
        self,
        smiles: Sequence[str],
        mode: str = "expected",
        invalid_reward: Optional[float] = None,
        score_temp: Optional[float] = None,
        reward_power: Optional[float] = None,
        center: Optional[float] = None,
        tau: float = 0.7,
        return_raw: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Scalar reward. Invalid / non-polymer → ``invalid_reward``.

        Modes
        -----
        expected : E[score] / max_score  (steep; ExtraTrees jackpots ~0.9)
        high     : P(score >= 3)
        class    : argmax class / max_score
        smooth   : temperature-flatten the classifier, then a gentle tanh
                   around the PoGE prior mean. High scores no longer dwarf
                   typical polymers, so KL can actually keep the agent near
                   the prior while it climbs.

        Shaping (also usable with expected/high/class)
        ----------------------------------------------
        score_temp    >1 softens class probabilities (smooth default 2.0)
        reward_power  <1 concave map on [0,1] (optional; off in smooth)
        center, tau   r = 0.5 * (tanh((s - center) / tau) + 1)
                      smooth defaults: center=0.27 (PoGE prior mean), tau=0.7
        """
        smiles = list(smiles)
        n = len(smiles)
        if mode == "smooth":
            if score_temp is None:
                score_temp = 2.0
            if center is None:
                center = 0.27
        raw = np.zeros(n, dtype=np.float64)
        keep = [i for i, s in enumerate(smiles) if is_polymer_smiles(s)]
        values = np.zeros(0, dtype=np.float64)
        raw_values = np.zeros(0, dtype=np.float64)
        if keep:
            subset = [smiles[i] for i in keep]
            probs_raw = self.predict_proba(subset)
            probs = self.soften_proba(probs_raw, 1.0 if score_temp is None else score_temp)
            scalar_mode = "expected" if mode == "smooth" else mode
            raw_values = (probs_raw @ self.classes.astype(float)) / self.max_score
            if scalar_mode == "expected":
                values = (probs @ self.classes.astype(float)) / self.max_score
            elif scalar_mode == "high":
                high_idx = [j for j, c in enumerate(self.classes) if c >= 3]
                values = probs[:, high_idx].sum(axis=1) if high_idx else np.zeros(len(subset))
            elif scalar_mode == "class":
                values = self.classes[np.argmax(probs, axis=1)].astype(float) / self.max_score
            else:
                raise ValueError(f"Unknown reward mode: {mode}")
            if reward_power is not None and abs(float(reward_power) - 1.0) > 1e-12:
                values = np.power(np.clip(values, 0.0, 1.0), float(reward_power))
            if center is not None:
                values = 0.5 * (np.tanh((values - float(center)) / max(float(tau), 1e-6)) + 1.0)
            raw[np.array(keep)] = raw_values

        if invalid_reward is None:
            if center is not None:
                invalid_reward = float(0.5 * (np.tanh((0.0 - float(center)) / max(float(tau), 1e-6)) + 1.0))
            else:
                invalid_reward = 0.0
        out = np.full(n, invalid_reward, dtype=np.float64)
        if keep:
            out[np.array(keep)] = values
        if return_raw:
            return out, raw
        return out


def _max_tanimoto(fps: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if fps.size == 0 or ref.size == 0:
        return np.zeros(len(fps))
    dots = fps @ ref.T
    norms = fps.sum(axis=1, keepdims=True)
    refn = ref.sum(axis=1, keepdims=True).T
    den = np.maximum(norms + refn - dots, 1e-9)
    return (dots / den).max(axis=1)


def _mol_wt(mol) -> float:
    if mol is None:
        return 0.0
    try:
        from rdkit.Chem import Descriptors
        return float(Descriptors.MolWt(mol))
    except Exception:
        return 0.0


def _scaffold_key(smiles: str) -> Optional[str]:
    mol = parse_mol(smiles)
    if mol is None:
        return None
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumAtoms() == 0:
            return Chem.MolToSmiles(mol, canonical=True)
        return Chem.MolToSmiles(sc, canonical=True)
    except Exception:
        try:
            return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return smiles


class ScaffoldMemory:
    """Blaschke / REINVENT diversity filter: full Murcko buckets get reward 0."""

    def __init__(self, bucket: int = 25, min_score: float = 0.35):
        self.bucket = int(bucket)
        self.min_score = float(min_score)
        self.counts: dict[str, int] = {}

    def multiplier(self, smiles: Sequence[str], scores: np.ndarray) -> np.ndarray:
        out = np.ones(len(smiles), dtype=np.float64)
        if self.bucket <= 0:
            return out
        for i, (s, sc) in enumerate(zip(smiles, scores)):
            if sc < self.min_score or not is_polymer_smiles(s):
                continue
            key = _scaffold_key(s)
            if key is None:
                continue
            n = self.counts.get(key, 0)
            if n >= self.bucket:
                out[i] = 0.0
            else:
                self.counts[key] = n + 1
        return out


class MPOReward:
    """REINVENT-style geometric-mean MPO around ExtraTrees.

    Components (each in [0, 1]): clipped ET score, Tanimoto to all labeled
    (applicability), Tanimoto to labeled score>=3 (SNN to real high monomers),
    MW bell around the labeled mean, polymer validity.
    """

    def __init__(
        self,
        et: ScoringFunction,
        ref_smiles: Sequence[str],
        ref_scores: np.ndarray,
        et_clip: float = 0.72,
        mw_mu: float = 440.0,
        mw_sig: float = 130.0,
    ):
        self.et = et
        self.et_clip = float(et_clip)
        self.mw_mu = float(mw_mu)
        self.mw_sig = float(mw_sig)
        mols = [parse_mol(s) for s in ref_smiles]
        fps = np.stack([_morgan_bits(m) if m is not None else np.zeros(N_ECFP4) for m in mols])
        self.ref_fps = fps
        high = np.asarray(ref_scores) >= 3
        self.high_fps = fps[high] if high.any() else fps
        wts = np.array([_mol_wt(m) for m in mols], dtype=float)
        wts = wts[wts > 0]
        if len(wts):
            self.mw_mu = float(np.median(wts))
            self.mw_sig = float(max(np.std(wts), 80.0))

    @classmethod
    def from_project(cls, et: ScoringFunction, root) -> "MPOReward":
        from src.data_cleaning import build_clean_df, load_raw
        raw = load_raw(os.path.join(str(root), "polysas_data_clear.csv"))
        clean = build_clean_df(raw, strategy="majority", drop_ties=False)
        return cls(et, clean["canon_smi"].tolist(), clean["score"].astype(float).values)

    def reward(
        self,
        smiles: Sequence[str],
        return_raw: bool = False,
    ):
        smiles = list(smiles)
        n = len(smiles)
        raw_et = self.et.reward(smiles, mode="expected")
        et = np.minimum(raw_et, self.et_clip) / max(self.et_clip, 1e-6)
        mols = [parse_mol(s) if is_polymer_smiles(s) else None for s in smiles]
        fps = np.stack([_morgan_bits(m) if m is not None else np.zeros(N_ECFP4) for m in mols])
        ad = _max_tanimoto(fps, self.ref_fps)
        snn = _max_tanimoto(fps, self.high_fps)
        mw = np.array([_mol_wt(m) for m in mols], dtype=float)
        r_mw = np.exp(-((mw - self.mw_mu) / self.mw_sig) ** 2)
        r_mw = np.where(mw <= 0, 0.0, r_mw)
        poly = np.array([1.0 if is_polymer_smiles(s) else 0.0 for s in smiles])
        parts = np.stack([et, ad, snn, r_mw, poly], axis=1)
        parts = np.clip(parts, 1e-6, 1.0)
        mpo = np.exp(np.mean(np.log(parts), axis=1))
        mpo = mpo * poly  # hard polymer gate
        if return_raw:
            return mpo, raw_et, {"ad": ad, "snn": snn, "mw": r_mw, "et": et}
        return mpo


def save_bundle(path: str, **kwargs) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(kwargs, path)
