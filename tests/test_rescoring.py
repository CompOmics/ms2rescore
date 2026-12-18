"""Tests for ms2rescore.rescoring.rescore() and its supporting ms2rescore._ristretto_utils."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import psm_utils.io
import pytest
import ristretto
from psm_utils import PSM, PSMList
from ristretto import RescoreResult

from ms2rescore import _ristretto_utils, _utils, rescoring
from ms2rescore.localisation import _fragments, _residue_masses

BASE_CONFIG = {
    "id_decoy_pattern": None,
    "max_psm_rank_output": 1,
    "processes": 1,
    "rescoring": {"train_fdr": 0.1, "model": "svm"},
}


_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


def _peptide_seq(spec_i: int, rank_i: int) -> str:
    """Build a unique, valid amino-acid sequence for a given spectrum/rank combination."""
    a = _RESIDUES[spec_i % len(_RESIDUES)]
    b = _RESIDUES[(spec_i // len(_RESIDUES)) % len(_RESIDUES)]
    c = _RESIDUES[rank_i % len(_RESIDUES)]
    return f"PEPT{a}{b}{c}IDEK"


def _make_psm_list(
    n_spectra=40, ranks_per_spectrum=1, seed=0, with_protein=True, run="run1", mumble_ranks=0
):
    """
    Separable synthetic PSMList: targets score higher on both `score` and features.

    `mumble_ranks` extra candidates per spectrum are tagged as mumble-generated
    (metadata["original_psm"] = False), scoring the same as rank 0's decoy-ness.
    """
    rng = np.random.default_rng(seed)
    psms = []
    for spec_i in range(n_spectra):
        is_decoy_spectrum = rng.random() < 0.3
        for rank_i in range(ranks_per_spectrum + mumble_ranks):
            is_original = rank_i < ranks_per_spectrum
            is_decoy = is_decoy_spectrum or rank_i > 0
            shift = 0.0 if is_decoy else 8.0
            psm = PSM(
                peptidoform=f"{_peptide_seq(spec_i, rank_i)}/2",
                spectrum_id=str(spec_i),
                run=run,
                is_decoy=is_decoy,
                score=float(rng.normal(0, 1) + shift),
                qvalue=float("nan"),
                protein_list=(["PROT" + str(spec_i % 5)] if with_protein else None),
                rescoring_features={
                    "feature_a": float(rng.normal(0, 1) + shift),
                    "feature_b": float(rng.normal(0, 1) + shift),
                },
            )
            if not is_original:
                # psm_utils' metadata field is typed dict[str, str], so passing a bool via
                # the constructor fails validation -- mutating the dict in place after
                # construction bypasses that check, matching how mumble sets this flag
                # (a real bool, not a string) when include_original_psm=True.
                psm.metadata["original_psm"] = False
            psms.append(psm)
    return PSMList(psm_list=psms)


def test_build_features_dataframe_columns():
    psm_list = _make_psm_list(n_spectra=5, seed=1)
    df = _ristretto_utils._build_features_dataframe(
        psm_list, feature_names={"feature_a", "feature_b"}, lower_score_is_better=False
    )

    assert set(df.columns) >= {
        "spectrum_id",
        "is_decoy",
        "peptidoform",
        "peptide",
        "protein",
        "score",
        "feature_a",
        "feature_b",
    }
    assert len(df) == 5
    # peptidoform is charge-stripped
    assert not df["peptidoform"].str.contains("/").any()
    # peptide is bare sequence (no charge, no charge suffix already stripped from peptidoform)
    assert (df["peptide"] == df["peptidoform"]).all()


def test_build_features_dataframe_negates_score_when_lower_is_better():
    psm_list = _make_psm_list(n_spectra=5, seed=2)
    original_scores = np.array(list(psm_list["score"]))

    df = _ristretto_utils._build_features_dataframe(
        psm_list, feature_names=set(), lower_score_is_better=True
    )

    assert np.allclose(df["score"].to_numpy(), -original_scores)


def test_build_features_dataframe_omits_protein_when_missing():
    psm_list = _make_psm_list(n_spectra=5, seed=3, with_protein=False)
    df = _ristretto_utils._build_features_dataframe(
        psm_list, feature_names=set(), lower_score_is_better=False
    )
    assert "protein" not in df.columns


def test_evaluate_before_returns_result_with_expected_columns():
    psm_list = _make_psm_list(n_spectra=30, seed=4)
    result = _ristretto_utils.evaluate_before(psm_list, BASE_CONFIG)

    assert {"spectrum_id", "run", "peptidoform", "score", "qvalue", "pep"}.issubset(
        result.psms.columns
    )
    assert len(result.psms) == 30  # competed to one best PSM per spectrum
    assert result.peptidoforms is not None
    assert (result.psms["run"] == "run1").all()


def test_evaluate_before_disambiguates_spectrum_id_across_runs():
    # Two runs both using spectrum_id "0".."29" -- must not collapse into 30 total.
    psm_list_a = _make_psm_list(n_spectra=30, seed=10, run="runA")
    psm_list_b = _make_psm_list(n_spectra=30, seed=11, run="runB")
    psm_list = PSMList(psm_list=list(psm_list_a) + list(psm_list_b))

    result = _ristretto_utils.evaluate_before(psm_list, BASE_CONFIG)

    assert len(result.psms) == 60
    assert set(result.psms["run"]) == {"runA", "runB"}


def test_filter_mumble_psms_groups_by_run_and_spectrum_id_tuple():
    psms = [
        PSM(
            peptidoform="PEPTIDE/2",
            spectrum_id="12",
            run="s1",
            rescoring_features={"matched_ions_pct": 0.9},
        ),
        PSM(
            peptidoform="PEPTIDE/2",
            spectrum_id="12",
            run="s1",
            rescoring_features={"matched_ions_pct": 0.1},
        ),
        PSM(
            peptidoform="PEPTIDE/2",
            spectrum_id="2",
            run="s11",
            rescoring_features={"matched_ions_pct": 0.2},
        ),
        PSM(
            peptidoform="PEPTIDE/2",
            spectrum_id="2",
            run="s11",
            rescoring_features={"matched_ions_pct": 0.25},
        ),
    ]
    psms[1].metadata["original_psm"] = False
    psms[3].metadata["original_psm"] = False
    psm_list = PSMList(psm_list=psms)

    filtered = _utils.filter_mumble_psms(psm_list)

    assert len(filtered) == 3
    assert [(psm.run, psm.spectrum_id, psm.rescoring_features["matched_ions_pct"]) for psm in filtered] == [
        ("s1", "12", 0.9),
        ("s11", "2", 0.2),
        ("s11", "2", 0.25),
    ]


def test_get_original_hit_mask_treats_string_false_as_false():
    psm_list = PSMList(
        psm_list=[
            PSM(peptidoform="PEPTIDE/2", spectrum_id="1", run="run1"),
            PSM(peptidoform="PEPTIDE/2", spectrum_id="2", run="run1"),
        ]
    )
    psm_list[0].metadata["original_psm"] = "False"
    psm_list[1].metadata["original_psm"] = "true"

    mask = _utils.get_original_hit_mask(psm_list)

    assert mask.tolist() == [False, True]


def test_evaluate_before_excludes_mumble_generated_candidates():
    # 1 original + 1 mumble-tagged candidate per spectrum.
    psm_list = _make_psm_list(n_spectra=20, seed=14, mumble_ranks=1)
    assert len(psm_list) == 40

    result = _ristretto_utils.evaluate_before(psm_list, BASE_CONFIG)

    # Only the 20 original candidates ever entered the competition.
    assert len(result.psms) == 20


def test_evaluate_before_mirrors_max_psm_rank_output():
    psm_list = _make_psm_list(n_spectra=20, ranks_per_spectrum=3, seed=15)
    config = {**BASE_CONFIG, "max_psm_rank_output": 2}

    result = _ristretto_utils.evaluate_before(psm_list, config)

    # Trimmed to top 2 (by raw score) per spectrum, not competed down to 1.
    assert len(result.psms) <= 40
    counts = result.psms["spectrum_id"].value_counts()
    assert (counts <= 2).all()
    assert (counts == 2).any()


def test_rescore_disambiguates_spectrum_id_across_runs():
    psm_list_a = _make_psm_list(n_spectra=30, seed=12, run="runA")
    psm_list_b = _make_psm_list(n_spectra=30, seed=13, run="runB")
    psm_list = PSMList(psm_list=list(psm_list_a) + list(psm_list_b))

    new_psm_list, after_result = rescoring.rescore(psm_list, BASE_CONFIG, "unused-output-root")

    assert len(new_psm_list) == 60
    assert len(after_result.psms) == 60
    assert set(after_result.psms["run"]) == {"runA", "runB"}


def test_rescore_writes_scores_and_metadata():
    psm_list = _make_psm_list(n_spectra=30, ranks_per_spectrum=1, seed=5)

    new_psm_list, after_result = rescoring.rescore(psm_list, BASE_CONFIG, "unused-output-root")

    assert len(new_psm_list) == len(after_result.psms)
    assert set(new_psm_list["qvalue"]) == set(after_result.psms["qvalue"])
    assert "run" in after_result.psms.columns
    for psm in new_psm_list:
        assert "peptidoform_score" in psm.metadata
        assert "peptidoform_qvalue" in psm.metadata
        assert "protein_score" in psm.metadata  # protein_list present in fixture


def test_rescore_returns_learned_feature_weights():
    psm_list = _make_psm_list(n_spectra=30, ranks_per_spectrum=1, seed=5)

    _, after_result = rescoring.rescore(psm_list, BASE_CONFIG, "unused-output-root")

    assert not after_result.feature_weights.empty
    assert after_result.n_iterations


def test_rescore_respects_configured_model():
    psm_list = _make_psm_list(n_spectra=30, seed=18)
    config = {**BASE_CONFIG, "rescoring": {"train_fdr": 0.1, "model": "lda"}}

    new_psm_list, after_result = rescoring.rescore(psm_list, config, "unused-output-root")

    assert len(new_psm_list) == len(after_result.psms)
    q = after_result.psms["qvalue"].to_numpy()
    assert ((q >= 0) & (q <= 1)).all()


def test_rescore_handles_partial_rescoring_config():
    """A partial rescoring dict (e.g. only `model` or only `train_fdr`, as produced by the
    config cascade for a user override of just one key) must not KeyError on the other."""
    psm_list = _make_psm_list(n_spectra=30, seed=19)

    for rescoring_config in ({"model": "lda"}, {"train_fdr": 0.1}):
        config = {**BASE_CONFIG, "rescoring": rescoring_config}
        new_psm_list, after_result = rescoring.rescore(psm_list, config, "unused-output-root")
        assert len(new_psm_list) == len(after_result.psms)


def test_rescore_empty_rescoring_config_falls_back_to_ristretto_defaults():
    """An empty rescoring dict (the config cascade's result for `"rescoring": {}`) must not
    KeyError -- train_fdr/model should simply be omitted from the ristretto.rescore() call, so
    ristretto's own defaults (train_fdr=0.01, model="svm") apply. Whether ristretto's fit
    itself converges on this tiny fixture at the (stricter) default train_fdr is irrelevant
    here -- only that the right kwargs reach it.
    """
    psm_list = _make_psm_list(n_spectra=30, seed=19)
    config = {**BASE_CONFIG, "rescoring": {}}

    with patch.object(rescoring.ristretto, "rescore", wraps=rescoring.ristretto.rescore) as m:
        try:
            rescoring.rescore(psm_list, config, "unused-output-root")
        except rescoring.RescoringError:
            pass

    passed_kwargs = m.call_args.kwargs
    assert "train_fdr" not in passed_kwargs
    assert "model" not in passed_kwargs


def test_rescore_multi_rank_output_keeps_multiple_ranks_per_spectrum():
    psm_list = _make_psm_list(n_spectra=30, ranks_per_spectrum=2, seed=6)
    config = {**BASE_CONFIG, "max_psm_rank_output": 2}

    new_psm_list, after_result = rescoring.rescore(psm_list, config, "unused-output-root")

    new_psm_list.set_ranks(lower_score_better=False)
    assert (new_psm_list["rank"] <= 2).all()
    # At least some spectra should retain both ranks
    counts = pd.Series(list(new_psm_list["spectrum_id"])).value_counts()
    assert (counts == 2).any()

    # after_result IS the multi-rank population -- no separate rank-1-only view exists.
    assert len(after_result.psms) == len(new_psm_list)


def test_evaluate_after_from_psm_list_reproduces_rescore_result():
    psm_list = _make_psm_list(n_spectra=25, seed=16)
    new_psm_list, after_result = rescoring.rescore(psm_list, BASE_CONFIG, "unused-output-root")

    reconstructed = _ristretto_utils.evaluate_after_from_psm_list(new_psm_list, BASE_CONFIG)

    assert len(reconstructed.psms) == len(after_result.psms)
    assert np.allclose(
        reconstructed.psms.sort_values("spectrum_id")["qvalue"].to_numpy(),
        after_result.psms.sort_values("spectrum_id")["qvalue"].to_numpy(),
    )


def test_evaluate_before_from_provenance_uses_stashed_score():
    psm_list = _make_psm_list(n_spectra=20, seed=17)
    # Simulate parse_psms()'s provenance stash with a score distinguishable from the current one.
    stashed_scores = list(psm_list["score"])
    for psm, stashed in zip(psm_list, stashed_scores):
        psm.provenance_data["before_rescoring_score"] = stashed
        psm.score = -999.0  # current score must NOT be used

    result = _ristretto_utils.evaluate_before_from_provenance(psm_list, BASE_CONFIG)

    assert len(result.psms) == 20
    assert not (result.psms["score"] == -999.0).any()


def _toy_peptidoform(i: int) -> str:
    """Valid, distinct peptidoform string for toy fixtures."""
    return f"PEPT{_RESIDUES[i % len(_RESIDUES)]}IDEK/2"


def _toy_result(spectrum_ids, is_decoy, scores, peps):
    """Minimal RescoreResult.psms with the columns ristretto.evaluate() requires."""
    return RescoreResult(
        psms=pd.DataFrame(
            {
                "spectrum_id": spectrum_ids,
                "is_decoy": is_decoy,
                "peptidoform": [
                    _toy_peptidoform(i).rsplit("/", 1)[0] for i in range(len(spectrum_ids))
                ],
                "score": scores,
                "qvalue": [0.01] * len(spectrum_ids),
                "pep": peps,
            }
        ),
        peptidoforms=pd.DataFrame(),
        peptides=None,
        proteins=None,
        pi0=float("nan"),
        n_iterations=[],
        feature_weights=pd.DataFrame(),
    )


def test_fix_constant_pep_removes_higher_scoring_decoys():
    # 3 targets (scores 1-3), 2 decoys: one below the best target (0.5), one above it (10.0).
    # Only the higher-scoring decoy should be removed; one decoy remains, so q-values/PEP are
    # recomputed rather than falling back to the no-recompute edge case.
    is_decoy = [False, False, False, True, True]
    psm_list = PSMList(
        psm_list=[
            PSM(
                peptidoform=_toy_peptidoform(i),
                spectrum_id=str(i),
                is_decoy=is_decoy[i],
                score=score,
                pep=1.0,
            )
            for i, score in enumerate([1.0, 2.0, 3.0, 0.5, 10.0])
        ]
    )
    result = _toy_result(
        spectrum_ids=["0", "1", "2", "3", "4"],
        is_decoy=is_decoy,
        scores=[1.0, 2.0, 3.0, 0.5, 10.0],
        peps=[1.0] * 5,
    )

    fixed_psm_list, fixed_result = rescoring._fix_constant_pep(psm_list, result)
    assert len(fixed_psm_list) == 4
    assert set(fixed_psm_list["spectrum_id"]) == {"0", "1", "2", "3"}
    assert len(fixed_result.psms) == 4
    # Recomputed, no longer stuck at the degenerate constant 1.0.
    assert not (fixed_result.psms["pep"] == 1.0).all()


def test_fix_constant_pep_no_recompute_when_no_decoys_remain():
    # Removing the higher-scoring decoy leaves zero decoys -- evaluate() can't recompute a
    # competition against an empty decoy set, so this must fall back to plain filtering
    # instead of raising.
    result = _toy_result(
        spectrum_ids=["0", "1"],
        is_decoy=[False, True],
        scores=[1.0, 5.0],
        peps=[1.0, 1.0],
    )
    psm_list = PSMList(
        psm_list=[
            PSM(peptidoform="AAAK/2", spectrum_id="0", is_decoy=False, score=1.0, pep=1.0),
            PSM(peptidoform="BBBK/2", spectrum_id="1", is_decoy=True, score=5.0, pep=1.0),
        ]
    )

    fixed_psm_list, fixed_result = rescoring._fix_constant_pep(psm_list, result)
    assert len(fixed_psm_list) == 1
    assert not fixed_psm_list[0].is_decoy
    assert len(fixed_result.psms) == 1
    assert fixed_result.psms["spectrum_id"].tolist() == ["0"]


def test_fix_constant_pep_is_noop_when_pep_not_constant():
    psm_list = PSMList(
        psm_list=[
            PSM(peptidoform="AAAK/2", spectrum_id="1", is_decoy=False, score=1.0, pep=0.5),
            PSM(peptidoform="BBBK/2", spectrum_id="2", is_decoy=True, score=5.0, pep=1.0),
        ]
    )
    result = _toy_result(
        spectrum_ids=["1", "2"], is_decoy=[False, True], scores=[1.0, 5.0], peps=[0.5, 1.0]
    )

    fixed_psm_list, fixed_result = rescoring._fix_constant_pep(psm_list, result)
    assert len(fixed_psm_list) == 2
    assert len(fixed_result.psms) == 2


def test_write_rescoring_tables(tmp_path):
    psm_list = _make_psm_list(n_spectra=30, seed=7)
    _, after = rescoring.rescore(psm_list, BASE_CONFIG, "unused-output-root")

    prefix = str(tmp_path / "test")
    _ristretto_utils.write_rescoring_tables(after, prefix)

    for level in ("psms", "peptidoforms", "proteins"):
        assert (tmp_path / f"test.{level}.tsv").is_file()
    assert (tmp_path / "test.weights.tsv").is_file()

    # TSV, not parquet, and human-readable (has a header row with expected columns).
    psms_tsv = pd.read_csv(tmp_path / "test.psms.tsv", sep="\t")
    assert {"spectrum_id", "run", "score", "qvalue", "pep"}.issubset(psms_tsv.columns)


def test_write_rescoring_tables_no_peptides_file_when_no_peptide_col(tmp_path):
    # BASE_CONFIG's build_features_dataframe never sets a peptide_col in `after` (peptide_col
    # is always "peptide" in rescore(), so peptides IS present -- this documents that proteins
    # can be absent when protein_list isn't, by using a fixture without proteins).
    psm_list = _make_psm_list(n_spectra=30, seed=9, with_protein=False)
    _, after = rescoring.rescore(psm_list, BASE_CONFIG, "unused-output-root")
    assert after.proteins is None

    prefix = str(tmp_path / "test")
    _ristretto_utils.write_rescoring_tables(after, prefix)

    assert not (tmp_path / "test.proteins.tsv").is_file()
    assert (tmp_path / "test.peptides.tsv").is_file()


def test_rank_sites_prefers_evidence_and_drops_decoy_sites():
    """Synthetic site families: the ranker must promote the candidate with site evidence."""
    rng = np.random.default_rng(0)
    scored, decoys, peaks = [], [], {}
    ions = _fragments(_residue_masses("PEPS[Phospho]TIDEK"), 2)
    for i in range(40):
        # the spectrum holds nearly all fragment ions of the true site, plus noise peaks
        kept = ions[rng.random(len(ions)) < 0.9]
        peaks[("r", f"s{i}")] = (
            np.r_[kept, rng.uniform(150, 1200, 30)],
            np.r_[np.full(len(kept), 10.0), np.ones(30)],
        )
        # candidates: true site (fragment evidence, mediocre SVM score), wrong site (best SVM
        # score), two decoy sites
        for kind, pf, svm, evidence in [
            ("true", f"PEPS[Phospho]TIDEK{i}/2", 2.0, 1.0),
            ("wrong", f"PEPST[Phospho]IDEK{i}/2", 3.0, 0.0),
            ("decoy", f"P[Phospho]EPSTIDEK{i}/2", None, 0.0),
            ("decoy", f"PEPSTIDE[Phospho]K{i}/2", None, 0.0),
            ("decoy", f"PEPSTID[Sulfo]EK{i}/2", None, 0.0),  # modification with only a decoy site
        ]:
            psm = PSM(
                peptidoform=pf.replace(f"K{i}", "K"),
                spectrum_id=f"s{i}",
                run="r",
                score=svm,
                qvalue=0.001 if svm else None,
                pep=0.01 if svm else None,
                metadata={"mumble_decoy_site": str(kind == "decoy"), "original_psm": "False"},
            )
            psm.rescoring_features = {
                "evidence": evidence + rng.normal(0, 0.1),
                "noise": rng.normal(),
                "spectrum_level": float(i),  # identical within a family, must not matter
            }
            (decoys if kind == "decoy" else scored).append(psm)
    lone = PSM(peptidoform="LONEPEPTIDEK/2", spectrum_id="lone", run="r", score=1.0, qvalue=0.001, pep=0.01)
    lone.rescoring_features = {"evidence": 0.0, "noise": 0.0, "spectrum_level": 0.0}
    scored.insert(0, lone)  # a spectrum without competitors comes first in the output
    psm_list = rescoring.rank_sites(
        PSMList(psm_list=scored), PSMList(psm_list=decoys), config={}, peaks=peaks
    )

    assert psm_list[0].metadata["localisation_status"] == "unranked"
    assert len(psm_list) == 81 and not any("P[Phospho]" in str(p.peptidoform) for p in psm_list)
    # the best-ranked returned candidate of each spectrum (a decoy site can rank above it)
    best = {}
    for p in sorted(psm_list, key=lambda p: -int(p.metadata["site_rank"])):
        if p.spectrum_id != "lone":
            best[p.spectrum_id] = p
    assert len(best) == 40
    assert sum("PEPS[Phospho]T" in str(p.peptidoform) for p in best.values()) >= 36
    # every candidate keeps its own rescoring score
    assert all(p.score == (2.0 if "PEPS[Phospho]T" in str(p.peptidoform) else 3.0)
               for p in psm_list if p.spectrum_id != "lone")
    keys = {"site_rank", "site_score", "localisation_status", "localisation_set", "localisation_pep",
            "modification_pep", "localisation_confidence", "localisation_qvalue"}
    assert all(keys <= set(p.metadata) for p in psm_list)  # also the unranked PSM
    # every candidate of a family carries the outcome of its spectrum
    assert len({p.metadata["localisation_status"] for p in psm_list if p.spectrum_id == "s0"}) == 1



def test_rank_sites_reports_localisation_of_rank1_when_explanations_tie():
    """Two modification sets with the same best rescoring score: the localisation describes rank 1."""
    rng = np.random.default_rng(1)
    scored, decoys = [], []
    for i in range(40):
        first, second = ("Phospho", "Sulfo") if i % 2 else ("Sulfo", "Phospho")
        for mod in (first, second):
            for pf, svm, evidence in [
                (f"PEPS[{mod}]TIDEK/2", 2.0, rng.normal(1.0, 0.5)),
                (f"PEPST[{mod}]IDEK/2", 1.0, rng.normal(0.0, 0.5)),
                (f"P[{mod}]EPSTIDEK/2", None, rng.normal(0.0, 0.5)),
                (f"PE[{mod}]PSTIDEK/2", None, rng.normal(0.0, 0.5)),
            ]:
                psm = PSM(
                    peptidoform=pf,
                    spectrum_id=f"s{i}",
                    run="r",
                    score=svm,
                    qvalue=0.001 if svm else None,
                    pep=0.01 if svm else None,
                    metadata={"mumble_decoy_site": str(svm is None), "original_psm": "False"},
                )
                psm.rescoring_features = {"evidence": evidence, "noise": rng.normal()}
                (scored if svm else decoys).append(psm)
    psm_list = rescoring.rank_sites(PSMList(psm_list=scored), PSMList(psm_list=decoys), config={})

    for i in range(40):
        spectrum = sorted(
            (p for p in psm_list if p.spectrum_id == f"s{i}"), key=lambda p: int(p.metadata["site_rank"])
        )
        rank1, outcome = spectrum[0], spectrum[0].metadata
        if outcome["localisation_set"]:
            assert str(rank1.peptidoform).split("/")[0] in outcome["localisation_set"].split(";")
        # the candidates of one modification set are ranked together
        mods = [str(p.peptidoform).split("[")[1].split("]")[0] for p in spectrum]
        assert mods == sorted(mods, key=mods.index)


@pytest.mark.parametrize("with_hyperscore", [True, False])
def test_rank_sites_prefers_the_common_isobaric_modification(with_hyperscore):
    """Phospho and Sulfo on the same serine give the same fragments: the common one is ranked first."""
    rng = np.random.default_rng(2)
    scored, decoys = [], []
    for i in range(80):
        decoy_peptide = i >= 60  # decoy-peptide spectra give the null of the modification gain
        sulfo_ahead = i % 6 == 0  # in a few spectra the rare Sulfo has the higher rescoring score
        gain = rng.normal(0, 3) if decoy_peptide else 10.0
        for pf, svm, hyperscore, kind in [
            ("PEPSTIDEK/2", 1.0, 20.0, "original"),
            ("PEPS[Phospho]TIDEK/2", 1.9 if sulfo_ahead else 2.0, 20.0 + gain, "real"),
            ("PEPS[Sulfo]TIDEK/2", 2.0 if sulfo_ahead else 1.9, 20.0 + gain, "real"),
            ("P[Phospho]EPSTIDEK/2", None, 15.0, "decoy"),
            ("P[Sulfo]EPSTIDEK/2", None, 15.0, "decoy"),
        ]:
            psm = PSM(
                peptidoform=pf,
                spectrum_id=f"s{i}",
                run="r",
                is_decoy=decoy_peptide,
                score=svm,
                qvalue=0.001 if svm else None,
                pep=0.01 if svm else None,
                metadata={
                    "mumble_decoy_site": str(kind == "decoy"),
                    "original_psm": str(kind == "original"),
                },
            )
            psm.rescoring_features = {"evidence": rng.normal(), "noise": rng.normal()}
            if with_hyperscore:
                psm.rescoring_features["hyperscore"] = hyperscore
            (decoys if kind == "decoy" else scored).append(psm)
    psm_list = rescoring.rank_sites(PSMList(psm_list=scored), PSMList(psm_list=decoys), config={})

    # the best-ranked returned candidate of each target spectrum (a decoy site can rank above it)
    rank1 = {}
    for p in sorted(psm_list, key=lambda p: -int(p.metadata["site_rank"])):
        if not p.is_decoy:
            rank1[p.spectrum_id] = str(p.peptidoform)
    sulfo = {s for s, pf in rank1.items() if "Sulfo" in pf}
    ahead = {f"s{i}" for i in range(60) if i % 6 == 0}
    assert sulfo == (set() if with_hyperscore else ahead)
    # every candidate keeps its own rescoring score
    assert all(
        p.score == (2.0 if ("Sulfo" in str(p.peptidoform)) == (p.spectrum_id in ahead) else 1.9)
        for p in psm_list
        if "[" in str(p.peptidoform) and not p.is_decoy
    )


MUMBLE_CONFIG = {**BASE_CONFIG, "psm_generator": {"mumble": {}}}


def _make_mumble_psm_list(seed):
    """Spectra with an original PSM and three mumble candidates of the same target/decoy status."""
    psm_list = _make_psm_list(n_spectra=60, ranks_per_spectrum=1, mumble_ranks=3, seed=seed)
    rng = np.random.default_rng(seed)
    original = {}
    for psm in psm_list:
        if psm.metadata.get("original_psm") is False:
            first = original[psm.spectrum_id]
            psm.is_decoy = first.is_decoy
            psm.rescoring_features = {
                k: v + rng.normal(0, 2) for k, v in first.rescoring_features.items()
            }
        else:
            original[psm.spectrum_id] = psm
    return psm_list


def test_rescore_ranks_sites_on_all_candidates_before_rank_cut(tmp_path):
    """The site ranker sees every candidate; rank 1 of each spectrum follows its order."""
    psm_list = _make_mumble_psm_list(seed=21)
    config = {**MUMBLE_CONFIG, "max_psm_rank_output": 2}
    seen = {}

    def promote_lowest(psm_list, decoy_sites, config, output_file_root, peaks=None):
        # stand-in ranker: the lowest-scoring candidate of each spectrum gets site_rank 1
        seen["n"] = len(psm_list)
        score = np.asarray(psm_list["score"], dtype=float)
        for spec in set(psm_list["spectrum_id"]):
            idx = np.flatnonzero(psm_list["spectrum_id"] == spec)
            lowest = idx[np.argmin(score[idx])]
            seen[spec] = str(psm_list[lowest].peptidoform)
            for i in idx:
                psm_list[i].metadata["site_rank"] = "1" if i == lowest else "2"
        return psm_list

    with patch.object(rescoring, "rank_sites", side_effect=promote_lowest):
        new_psm_list, _ = rescoring.rescore(
            psm_list, config, str(tmp_path / "out"), decoy_sites=PSMList(psm_list=[])
        )

    assert seen["n"] == 240
    first = {p.spectrum_id: str(p.peptidoform) for p in new_psm_list if p.rank == 1}
    assert first == {spec: pf for spec, pf in seen.items() if spec != "n"}


def test_mumble_run_reports_rank1_with_qvalues_per_group_and_lower_ranks_without(tmp_path):
    qvalues = {}
    for max_rank in (1, 4):
        psm_list = _make_mumble_psm_list(seed=3)
        candidates = [p for p in psm_list if p.metadata.get("original_psm") is False]
        for i, psm in enumerate(candidates):  # two of three candidates are modifications
            psm.metadata["candidate_type"] = "extension" if i % 3 == 2 else "modification"
            psm.metadata["mumble_decoy_site"] = "False"
        root = str(tmp_path / f"max_rank_{max_rank}")
        config = {**MUMBLE_CONFIG, "max_psm_rank_output": max_rank}
        out, result = rescoring.rescore(psm_list, config, root)
        psm_utils.io.write_file(out, root + ".tsv", filetype="tsv")
        table = pd.read_csv(root + ".tsv", sep="\t", dtype={"spectrum_id": str})

        # one rank-1 row per spectrum with a q-value, followed by its lower ranks without
        assert len(result.psms) == 60 == (table["rank"] == 1).sum()
        assert table["qvalue"].notna().equals(table["rank"] == 1)
        assert table["rank"].max() == max_rank
        assert (table["spectrum_id"] != table["spectrum_id"].shift()).sum() == 60
        assert (
            table.groupby("spectrum_id", sort=False)["rank"]
            .apply(lambda r: list(r) == list(range(1, len(r) + 1)))
            .all()
        )
        lower = table[table["rank"] > 1]
        assert lower[["pep", "meta:peptidoform_qvalue", "meta:protein_qvalue"]].isna().all().all()
        assert not {"meta:mumble_decoy_site", "meta:site_rank"} & set(table.columns)
        qvalues[max_rank] = dict(zip(result.psms["spectrum_id"], result.psms["qvalue"]))

        # q-values from target-decoy competition within each FDR group
        is_mod = table.loc[table["rank"] == 1, "meta:candidate_type"].eq("modification")
        assert is_mod.any() and (~is_mod).any()
        for group, psms in result.psms.groupby("fdr_group"):
            expected = ristretto.evaluate(psms, run_col="run").psms["qvalue"]
            assert np.allclose(psms["qvalue"], expected.loc[psms.index])
        assert set(result.peptidoforms["fdr_group"]) == {"modification", "unmodified"}

        # the report rebuilds the same q-values from the written file
        reread = psm_utils.io.read_file(root + ".tsv", filetype="tsv")
        reconstructed = _ristretto_utils.evaluate_after_from_psm_list(reread, config)
        assert np.allclose(
            reconstructed.psms.sort_values("spectrum_id")["qvalue"],
            result.psms.sort_values("spectrum_id")["qvalue"],
        )

    assert qvalues[1] == qvalues[4]


@pytest.mark.parametrize(
    "n_modified, top_decoy_score, expected",
    [
        # a decoy above all 30 targets: the lowest q-value is (1 + 1) / 30
        (30, 20, "no PSM of this group passes"),
        # all 300 pass at (0 + 1) / 300, but 300 x 1% is below MIN_EXPECTED_FALSE_POSITIVES
        (300, 0, "300 target and 0 decoy PSMs at 1.00%"),
    ],
)
def test_fdr_group_too_small_for_the_threshold_is_reported(
    caplog, n_modified, top_decoy_score, expected
):
    rng = np.random.default_rng(0)
    rows = []
    for group, n_target, n_decoy in [("unmodified", 3000, 40), ("modification", n_modified, 5)]:
        for i in range(n_target + n_decoy):
            decoy = i >= n_target
            rows.append(
                {
                    "spectrum_id": f"{group}{i}",
                    "run": "r",
                    "is_decoy": decoy,
                    "peptidoform": f"PEPTIDEK{i}",
                    "peptide": f"PEPTIDEK{i}",
                    "score": rng.normal(0 if decoy else 5, 1),
                    "group": group,
                }
            )
    features = pd.DataFrame(rows)
    features.loc[features.group.eq("modification") & features.is_decoy, "score"] = [
        top_decoy_score,
        0,
        0,
        0,
        0,
    ]

    with caplog.at_level("WARNING"):
        result = _ristretto_utils.evaluate_in_groups(
            features.drop(columns="group"),
            features["group"].to_numpy(),
            run_col="run",
            peptide_col=None,
            protein_col=None,
            decoy_pattern=None,
            fdr_threshold=0.01,
        )

    assert result.psms.fdr_group.eq("modification").any()
    assert "FDR group 'modification': " in caplog.text and expected in caplog.text
    assert "FDR group 'unmodified'" not in caplog.text


def test_rank_in_spectrum_follows_site_rank_then_score_then_input_order():
    scored = pd.DataFrame(
        {"run": "r", "spectrum_id": ["1", "1", "1", "2", "2", "3", "3"],
         "score": [2.0, 2.0, 2.0, 1.0, 3.0, 2.0, 1.0]}
    )

    def psms(site_ranks, decoys=(False,) * 7):
        return PSMList(
            psm_list=[
                PSM(peptidoform="PEPTIDEK/2", spectrum_id=s, metadata=m, is_decoy=d)
                for s, m, d in zip(scored["spectrum_id"], site_ranks, decoys)
            ]
        )

    no_site_rank = psms([{}] * 7)
    assert list(rescoring._rank_in_spectrum(scored, no_site_rank)) == [1, 2, 3, 2, 1, 1, 2]
    # spectrum 3: the best target has site_rank 2 (a decoy site ranked first and is not written);
    # it still beats the lower-scoring decoy peptide with site_rank 1
    with_site_rank = psms(
        [{"site_rank": "2"}, {"site_rank": "1"}, {"site_rank": "3"}, {"site_rank": "1"},
         {"site_rank": "2"}, {"site_rank": "2"}, {"site_rank": "1"}],
        decoys=(False,) * 6 + (True,),
    )
    assert list(rescoring._rank_in_spectrum(scored, with_site_rank)) == [2, 1, 3, 1, 2, 1, 2]
