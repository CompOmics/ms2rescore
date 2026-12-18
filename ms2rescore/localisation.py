"""
Localisation statistics for the site ranker output.

Per spectrum, the top-ranked real candidate is either the original PSM or a modified candidate.
For a modified candidate:

- **site set**: the top candidate plus every candidate with the same modification set for which
  the observed fragments give no net support to the top candidate (site-determining ions,
  b/y ions at charge 1 to max(1, z - 1));
- **alternatives**: candidates with another modification set but the same fragment masses;
- **localisation PEP**: target-decoy competition on the margin of the site set over the best
  candidate outside it, against the margin of the best decoy site; isotonic fit;
- **modification PEP**: target-decoy competition on the hyperscore gain of the top candidate over
  the original PSM it was derived from (see :py:func:`_parent`), with the same gain in
  decoy-peptide spectra as null;
- **confidence** = (1 - modification PEP) x (1 - localisation PEP), and a q-value from it.

Decoy sites with the same fragment masses as a real candidate do not enter the competition.
"""

import logging
from collections import Counter

import numpy as np
import pandas as pd
from psm_utils import Peptidoform
from pyteomics.mass import std_aa_mass
from scipy.special import logsumexp
from sklearn.isotonic import IsotonicRegression

logger = logging.getLogger(__name__)

PROTON = 1.007276466812
WATER = 18.010564684


def _residue_masses(peptidoform: str) -> np.ndarray:
    pf = Peptidoform(peptidoform)
    masses = [
        std_aa_mass.get(aa, 0.0) + sum(float(m.mass) for m in mods or [])
        for aa, mods in pf.parsed_sequence
    ]
    masses[0] += sum(float(m.mass) for m in pf.properties.get("n_term") or [])
    masses[-1] += sum(float(m.mass) for m in pf.properties.get("c_term") or [])
    return np.asarray(masses)


def _fragments(masses: np.ndarray, charge: int) -> np.ndarray:
    """b and y ion m/z, charges 1 to max(1, charge - 1)."""
    cum = np.cumsum(masses)
    neutral = np.r_[cum[:-1], cum[-1] - cum[:-1] + WATER]
    return np.concatenate([(neutral + z * PROTON) / z for z in range(1, max(1, charge - 1) + 1)])


def _tol(mass: np.ndarray, tol: float, ppm: bool) -> np.ndarray:
    """Tolerance in Da at each mass (``tol`` in ppm when ``ppm``, else in Da)."""
    return np.asarray(mass, float) * tol * 1e-6 if ppm else np.full(np.shape(mass), tol)


def _unique(a: np.ndarray, b: np.ndarray, tol: float, ppm: bool = False) -> np.ndarray:
    """Ions of a without an ion of b within tol."""
    return a[np.abs(a[:, None] - b[None, :]).min(axis=1) > _tol(a, tol, ppm)]


def _n_observed(ions: np.ndarray, mz: np.ndarray, tol: float, ppm: bool = False) -> int:
    i = np.clip(np.searchsorted(mz, ions), 1, len(mz) - 1)
    diff = np.minimum(np.abs(mz[i] - ions), np.abs(mz[i - 1] - ions))
    return int((diff <= _tol(ions, tol, ppm)).sum())


def _same_fragments(a: np.ndarray, b: np.ndarray, tol: float, ppm: bool = False) -> bool:
    if len(a) != len(b):
        return False
    ca, cb = np.cumsum(a), np.cumsum(b)
    return bool(np.all(np.abs(ca - cb) <= _tol(ca, tol, ppm)))


def _pep(target, null, pi0=1.0):
    """Isotonic target-decoy PEP for a statistic where higher is better."""
    target, null = np.asarray(target, float), np.asarray(null, float)
    if not len(null):
        return lambda v: np.zeros(len(v))
    iso = IsotonicRegression(increasing=False, y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip")
    iso.fit(np.r_[target, null], np.r_[np.zeros(len(target)), np.ones(len(null))])
    ratio = pi0 * len(target) / len(null)
    return lambda v: np.clip(iso.predict(np.asarray(v, float)) / (1 - iso.predict(np.asarray(v, float))) * ratio, 0, 1)


def _sequence_and_modifications(peptidoform: str) -> tuple[str, Counter]:
    """
    Bare sequence and modifications of a ProForma string (without charge).

    Modifications are ``(position, name)``: the index of the modified residue, ``"N-term"`` or
    ``"C-term"``. Names may contain brackets, as in ``Cation:Ca[II]``.
    """
    sequence, mods, name, depth, c_term = [], Counter(), [], 0, False
    for char in peptidoform:
        if char == "[":
            if depth:
                name.append(char)
            depth += 1
        elif char == "]":
            depth -= 1
            if depth:
                name.append(char)
            else:
                position = "C-term" if c_term else len(sequence) - 1 if sequence else "N-term"
                mods[(position, "".join(name))] += 1
                name = []
        elif depth:
            name.append(char)
        elif char == "-":
            c_term = bool(sequence)
        else:
            sequence.append(char)
    return "".join(sequence), mods


def _parent(peptidoform: str, originals: pd.DataFrame):
    """
    Original PSM a candidate was derived from.

    The original whose sequence occurs in the candidate's sequence (the same sequence, or a part of
    an extended one) with each of its modifications on the same residue of the candidate. If more
    than one fits: the longest sequence, then the most modifications, then the first in
    ``originals``. ``None`` if none fits.
    """
    sequence, mods = _sequence_and_modifications(peptidoform)
    fits = []
    for i, (idx, pf) in enumerate(originals["peptidoform"].items()):
        seq, omods = _sequence_and_modifications(pf)
        for start in (
            k for k in range(len(sequence) - len(seq) + 1) if sequence.startswith(seq, k)
        ):
            terminal = {
                "N-term": "N-term" if start == 0 else None,
                "C-term": "C-term" if start + len(seq) == len(sequence) else None,
            }
            shifted = Counter(
                {
                    (terminal.get(p, p if isinstance(p, str) else p + start), n): c
                    for (p, n), c in omods.items()
                }
            )
            if not shifted - mods:
                fits.append((len(seq), sum(omods.values()), -i, idx))
                break
    return originals.loc[max(fits)[3]] if fits else None


SITE_ION_FEATURES = ["sdi_matched", "sdi_matched_frac", "sdi_intensity_frac", "sdi_mass_err"]


def _near(a: np.ndarray, b_sorted: np.ndarray, tol: float, ppm: bool = False) -> np.ndarray:
    """Per ion of ``a``: whether an ion of ``b_sorted`` (sorted) lies within tol."""
    if not len(b_sorted):
        return np.zeros(len(a), bool)
    i = np.clip(np.searchsorted(b_sorted, a), 1, max(len(b_sorted) - 1, 1))
    lo = b_sorted[np.minimum(i - 1, len(b_sorted) - 1)]
    hi = b_sorted[np.minimum(i, len(b_sorted) - 1)]
    return np.minimum(np.abs(a - lo), np.abs(a - hi)) <= _tol(a, tol, ppm)


def site_determining_ion_features(
    df: pd.DataFrame, peaks: dict, tol: float = 0.02, ppm: bool = False
) -> pd.DataFrame:
    """
    Features of the site-determining ions of each candidate, within its site group.

    The site-determining ions of a candidate are its b/y ions (charges 1 to max(1, z - 1), z of
    the first candidate of the group) that are not within tol of an ion of every other candidate
    of the group. The features are the number of them matched to a peak (``sdi_matched``), that
    number over the number of site-determining ions (``sdi_matched_frac``), the summed intensity
    of the matched peaks over the total intensity (``sdi_intensity_frac``) and the mean absolute
    m/z error of the matched ions (``sdi_mass_err``, tol when none is matched). Candidates alone in
    their group or without peaks get 0, and tol for ``sdi_mass_err``.

    Parameters
    ----------
    df
        One row per candidate with columns ``site_group``, ``run``, ``spectrum_id``,
        ``peptidoform`` and ``charge``.
    peaks
        ``(run, spectrum_id) -> (mz, intensity)``.
    tol
        Fragment tolerance, in Da or, with ``ppm``, in ppm.

    Returns
    -------
    pandas.DataFrame
        The four features, with the index of ``df``.

    """
    out = np.zeros((len(df), len(SITE_ION_FEATURES)))
    out[:, -1] = tol
    masses = {}
    peptidoforms = df["peptidoform"].astype(str).to_numpy()
    runs, spectra = df["run"].astype(str).to_numpy(), df["spectrum_id"].astype(str).to_numpy()
    charges = df["charge"].to_numpy()
    for pos in df.groupby("site_group", sort=False).indices.values():
        if len(pos) < 2:
            continue
        spectrum = peaks.get((runs[pos[0]], spectra[pos[0]]))
        if spectrum is None:
            continue
        mz, intensity = np.asarray(spectrum[0], float), np.asarray(spectrum[1], float)
        o = np.argsort(mz)
        mz, intensity = mz[o], intensity[o]
        total = intensity.sum() or 1.0
        ions = []
        for pf in peptidoforms[pos]:
            if pf not in masses:
                masses[pf] = _residue_masses(pf)
            ions.append(_fragments(masses[pf], int(charges[pos[0]] or 2)))
        sorted_ions = [np.sort(x) for x in ions]
        for k, p in enumerate(pos):
            common = np.ones(len(ions[k]), bool)
            for j in range(len(pos)):
                if j != k:
                    common &= _near(ions[k], sorted_ions[j], tol, ppm)
            sd = ions[k][~common]
            if not len(sd) or not len(mz):
                continue
            i = np.clip(np.searchsorted(mz, sd), 1, max(len(mz) - 1, 1))
            lo, hi = np.minimum(i - 1, len(mz) - 1), np.minimum(i, len(mz) - 1)
            nearest = np.where(np.abs(mz[lo] - sd) <= np.abs(mz[hi] - sd), lo, hi)
            err = np.abs(mz[nearest] - sd)
            hit = err <= _tol(sd, tol, ppm)
            out[p] = (
                hit.sum(),
                hit.sum() / len(sd),
                intensity[np.unique(nearest[hit])].sum() / total,
                err[hit].mean() if hit.any() else tol,
            )
    return pd.DataFrame(out, index=df.index, columns=SITE_ION_FEATURES)


def localise(df: pd.DataFrame, peaks: dict, tol: float = 0.02, ppm: bool = False) -> pd.DataFrame:
    """
    Localisation outcome per group.

    Parameters
    ----------
    df
        One row per candidate with columns ``group``, ``run``, ``spectrum_id``, ``peptidoform``
        (without charge), ``charge``, ``modset``, ``decoy_site``, ``original``, ``is_decoy``,
        ``hyperscore`` and ``score`` (ranker log-odds); optional ``chosen`` (bool) marks the
        explanation that takes the top position before the score is compared.
    peaks
        ``(run, spectrum_id) -> (mz, intensity)``; spectra without peaks get a single-site set.
    tol
        Fragment tolerance, in Da or, with ``ppm``, in ppm.

    Returns
    -------
    pandas.DataFrame
        Indexed by group: ``status`` (``confident``, ``ambiguous``, ``original``, ``decoy``,
        ``no_gain``, ``low_confidence``), ``site_set`` and ``alternatives`` (lists of
        peptidoforms), ``localisation_pep``, ``modification_pep``, ``confidence``, ``qvalue``.

    """
    masses = {pf: _residue_masses(pf) for pf in df["peptidoform"].unique()}
    rows, no_parent = [], 0
    order = ["chosen", "score"] if "chosen" in df else ["score"]
    for gid, g in df.sort_values(order, ascending=False).groupby("group", sort=False):
        real, top = g[~g["decoy_site"]], None
        if not len(real) or real["original"].iloc[0]:
            rows.append((gid, g["is_decoy"].iloc[0], "original", [], [], np.nan, np.nan, False, np.nan))
            continue
        top = real.iloc[0]
        same = real[(real["modset"] == top["modset"]) & ~real["original"]]
        decoys = g[g["decoy_site"] & (g["modset"] == top["modset"])]
        decoys = decoys[np.array(
            [not any(_same_fragments(masses[d], masses[r], tol, ppm) for r in same["peptidoform"])
             for d in decoys["peptidoform"]], dtype=bool
        )]
        site = [True] * len(same)
        spectrum = peaks.get((top["run"], top["spectrum_id"]))
        if spectrum is not None:
            mz = np.sort(np.asarray(spectrum[0], float))
            ions = {pf: _fragments(masses[pf], int(top["charge"])) for pf in same["peptidoform"]}
            t = ions[top["peptidoform"]]
            for i, pf in enumerate(same["peptidoform"].iloc[1:], start=1):
                b = ions[pf]
                site[i] = _n_observed(_unique(t, b, tol, ppm), mz, tol, ppm) <= _n_observed(
                    _unique(b, t, tol, ppm), mz, tol, ppm
                )
        else:
            site = [True] + [False] * (len(same) - 1)
        site = np.asarray(site)
        others = pd.concat([same["score"][~site], decoys["score"]])
        margin = logsumexp(same["score"][site]) - (others.max() if len(others) else 50.0)
        decoy_margin = np.nan
        if len(decoys):
            rest = pd.concat([same["score"], decoys["score"].iloc[1:]])
            decoy_margin = decoys["score"].iloc[0] - rest.max()
        alternatives = [
            pf for pf in real.loc[real["modset"] != top["modset"], "peptidoform"]
            if _same_fragments(masses[pf], masses[top["peptidoform"]], tol, ppm)
        ]
        parent = _parent(top["peptidoform"], g[g["original"]])
        gain = top["hyperscore"] - parent["hyperscore"] if parent is not None else np.nan
        no_parent += parent is None
        decoy_wins = len(decoys) > 0 and decoys["score"].iloc[0] > top["score"]
        rows.append((gid, g["is_decoy"].iloc[0], "decoy" if decoy_wins else "", list(same["peptidoform"][site]),
                     alternatives, margin, decoy_margin, len(decoys) == 0 and len(same) == 1, gain))
    if no_parent:
        logger.warning(
            f"The original PSM of the top candidate was not found in {no_parent} spectra; their "
            "modification_pep is 1."
        )
    r = pd.DataFrame(rows, columns=["group", "is_decoy", "status", "site_set", "alternatives", "margin",
                                    "decoy_margin", "single", "gain"]).set_index("group")

    modified = (r["status"] != "original") & ~r["is_decoy"]
    target = r[modified & r["decoy_margin"].notna()]
    loc = _pep(target["margin"].clip(-50, 50), target["decoy_margin"].dropna().clip(-50, 50))
    r["localisation_pep"] = np.where(r["single"], 0.0, loc(r["margin"].fillna(-50).clip(-50, 50)))

    g_t, g_0 = r.loc[modified, "gain"].dropna(), r.loc[r["is_decoy"], "gain"].dropna()
    pi0 = min(1.0, (g_t <= 0).mean() / (g_0 <= 0).mean()) if len(g_0) and (g_0 <= 0).any() else 1.0
    r["modification_pep"] = np.where(r["gain"].notna(), _pep(g_t, g_0, pi0)(r["gain"].fillna(0)), 1.0)

    r["confidence"] = (1 - r["modification_pep"]) * (1 - r["localisation_pep"])
    r.loc[r["status"] == "original", ["localisation_pep", "modification_pep", "confidence"]] = np.nan
    open_ = r["status"] == ""
    r.loc[open_ & (r["modification_pep"] >= 0.5), "status"] = "no_gain"
    r.loc[(r["status"] == "") & (r["confidence"] < 0.5), "status"] = "low_confidence"
    r.loc[r["status"] == "", "status"] = np.where(r.loc[r["status"] == "", "site_set"].str.len() > 1,
                                                  "ambiguous", "confident")
    # q-value: running mean of (1 - confidence) over target spectra sorted by confidence
    called = r[~r["is_decoy"] & r["confidence"].notna()].sort_values("confidence", ascending=False)
    q = (1 - called["confidence"]).expanding().mean()[::-1].cummin()[::-1]
    r["qvalue"] = q.reindex(r.index)
    return r.drop(columns=["margin", "decoy_margin", "single", "gain"])
