"""Tests for ms2rescore.localisation.localise()."""

import numpy as np
import pandas as pd
import pytest

from ms2rescore.localisation import _fragments, _parent, _residue_masses, localise

S4, S5, DECOY = "PEPS[Phospho]SIDEK", "PEPSS[Phospho]IDEK", "P[Phospho]EPSSIDEK"


def _ions(pf):
    return _fragments(_residue_masses(pf), 2)


@pytest.mark.parametrize("tol, ppm", [(0.02, False), (20.0, True)])
def test_localise_reports_site_sets_from_peaks(tol, ppm, caplog):
    shared = np.intersect1d(np.round(_ions(S4), 4), np.round(_ions(S5), 4))
    s4_only = np.setdiff1d(np.round(_ions(S4), 4), np.round(_ions(S5), 4))
    peaks = {
        ("r", "ambiguous"): (np.sort(shared), np.ones(len(shared))),  # no site-determining ion
        ("r", "s4"): (np.sort(np.r_[shared, s4_only[:2]]), np.ones(len(shared) + 2)),
    }
    peaks[("r", "s4_other_first")] = peaks[("r", "no_parent")] = peaks[("r", "s4")]
    rows = []
    for sid in ("ambiguous", "s4", "original", "s4_other_first", "no_parent"):
        top_score = -1.0 if sid == "original" else 2.0
        # another, better-scoring original PSM of the spectrum comes first
        other = [("KEDILLPEK", False, True, 0.5, 40.0)] if sid == "s4_other_first" else []
        # the only original of spectrum no_parent is not the peptide its candidates came from
        parent = "KEDILLPEK" if sid == "no_parent" else "PEPSSIDEK"
        for pf, decoy_site, original, score, hs in other + [
            (parent, False, True, 0.0, 10.0),
            (S4, False, False, top_score, 20.0),
            (S5, False, False, top_score - 0.1, 19.0),
            (DECOY, True, False, -3.0, 12.0),
        ]:
            rows.append(
                {
                    "run": "r",
                    "spectrum_id": sid,
                    "peptidoform": pf,
                    "decoy_site": decoy_site,
                    "original": original,
                    "score": score,
                    "hyperscore": hs,
                    "is_decoy": False,
                }
            )
    for i in range(20):  # decoy-peptide spectra: no gain over their original
        rows += [
            {
                "run": "r",
                "spectrum_id": f"d{i}",
                "peptidoform": pf,
                "decoy_site": False,
                "original": o,
                "score": s,
                "hyperscore": 10.0,
                "is_decoy": True,
            }
            for pf, o, s in [("KEDISSPEP", True, 0.0), ("KEDIS[Phospho]SPEP", False, 1.0)]
        ]
    df = pd.DataFrame(rows).assign(charge=2)
    df["modset"] = np.where(df.peptidoform.str.contains("Phospho"), "Phospho", "")
    df["group"] = pd.factorize(df.spectrum_id)[0]

    with caplog.at_level("WARNING"):
        out = localise(df, peaks, tol, ppm)
    out.index = df.groupby("group").spectrum_id.first().reindex(out.index)

    assert sorted(out.loc["ambiguous", "site_set"]) == sorted([S4, S5])
    assert out.loc["s4", "site_set"] == [S4]
    assert out.loc["original", "status"] == "original"
    # the gain is taken over the original the candidate was derived from, PEPSSIDEK
    assert out.loc["s4", "modification_pep"] < 0.5
    assert out.loc["s4_other_first", "modification_pep"] == out.loc["s4", "modification_pep"]
    assert out.loc["no_parent", "modification_pep"] == 1
    assert "not found in 1 spectra" in caplog.text


@pytest.mark.parametrize(
    "candidate, originals, parent",
    [
        # metal adducts have brackets in their name
        ("TAAD[Cation:Ca[II]]TAAQITQR", ["AADKYLYVDK", "TAADTAAQITQR"], "TAADTAAQITQR"),
        # the oxidised original is the parent of an oxidised candidate, the unoxidised one is not
        (
            "M[UNIMOD:35]PC[Delta:H(6)C(3)O(1)]TEDYLSLILNR",
            ["MPCTEDYLSLILNR", "M[UNIMOD:35]PCTEDYLSLILNR"],
            "M[UNIMOD:35]PCTEDYLSLILNR",
        ),
        # the original with the oxidation on the same methionine
        (
            "MGM[UNIMOD:35]EGLGR[Hep]",
            ["M[UNIMOD:35]GMEGLGR", "MGM[UNIMOD:35]EGLGR"],
            "MGM[UNIMOD:35]EGLGR",
        ),
        # an extension: the shorter original inside the longer sequence
        ("GG[Phospho]PEPTIDEK", ["KEDITPEP", "PEPTIDEK"], "PEPTIDEK"),
        ("TAADTAAQ[Deamidated]ITQR", ["AADKYLYVDK"], None),
    ],
)
def test_parent_is_the_original_the_candidate_was_made_from(candidate, originals, parent):
    found = _parent(candidate, pd.DataFrame({"peptidoform": originals, "hyperscore": 1.0}))
    assert (found["peptidoform"] if found is not None else None) == parent
