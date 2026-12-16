"""
Rescore PSMs with ristretto.

:py:mod:`ristretto` is a lean, dependency-light (numpy/scikit-learn/pandas only)
reimplementation of the Percolator/Käll 2007 semi-supervised rescoring algorithm, purpose-built
to serve MS²Rescore. It takes a plain :py:class:`pandas.DataFrame` in and returns a
:py:class:`~ristretto.result.RescoreResult` of plain DataFrames out.

"""

import logging
import re
from collections import defaultdict
from concurrent.futures import BrokenExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import psm_utils.io
import ristretto
from psm_utils import PSMList
from ristretto import RescoreResult

from ms2rescore._ristretto_utils import (
    _build_features_dataframe,
    _is_original_psm,
    _trim_and_evaluate,
    is_mumble_run,
    output_max_rank,
)
from ms2rescore.exceptions import RescoringError
from ms2rescore.localisation import localise
from ms2rescore.parse_psms import infer_score_direction

logger = logging.getLogger(__name__)


def rescore(
    psm_list: PSMList,
    config: dict,
    output_file_root: str,
    decoy_sites: PSMList | None = None,
    peaks: dict | None = None,
) -> tuple[PSMList, RescoreResult]:
    """
    Rescore PSMs with ristretto and write the new scores, q-values, and PEPs back to ``psm_list``.

    Always scores every candidate rank with ristretto's semi-supervised model
    (``multi_rank_rescoring=True``), then runs the actual competition/FDR/PEP step
    separately via :py:func:`~ms2rescore._ristretto_utils._trim_and_evaluate`, trimming to
    ``max_psm_rank_output`` PSMs per spectrum.

    If ``decoy_sites`` is given, :py:func:`rank_sites` runs on every candidate of each spectrum
    before that trim, so the rank cut follows its order.

    In a mumble run, q-values are computed per spectrum on the rank-1 PSMs (see
    :py:func:`_rank_in_spectrum`), whatever ``max_psm_rank_output`` is. The returned PSMList
    holds the rank-1 PSMs and their ambiguity sets (:py:func:`_split_lower_ranks`); the other
    candidates up to ``max_psm_rank_output`` are written to
    ``<output_file_root>.alternatives.tsv``.

    Returns
    -------
    tuple[PSMList, RescoreResult]
        The (possibly filtered) PSMList with updated scores, and the competition/FDR result.

    """
    feature_names = {f for psm in psm_list for f in psm.rescoring_features}
    lower_score_is_better = infer_score_direction(
        psm_list, config["rescoring"].get("train_fdr", 0.01)
    )
    features_df = _build_features_dataframe(psm_list, feature_names, lower_score_is_better)

    peptide_col = "peptide"
    protein_col = "protein" if "protein" in features_df.columns else None
    decoy_pattern = config["id_decoy_pattern"]

    try:
        ml_result = ristretto.rescore(
            features_df,
            run_col="run",
            peptide_col=peptide_col,
            protein_col=protein_col,
            feature_cols=sorted(feature_names),
            decoy_pattern=decoy_pattern,
            n_jobs=int(config["processes"]),
            multi_rank_rescoring=True,
            # train_fdr/model; ristretto's own kwarg defaults apply to any key a partial
            # user-provided rescoring dict omitted.
            **config["rescoring"],
        )
        scored = ml_result.psms
        if decoy_sites is not None:
            psm_list["score"] = scored["score"].reindex(features_df.index).to_numpy()
            logger.info("Ranking modification-site candidates within spectra...")
            psm_list = rank_sites(psm_list, decoy_sites, config, output_file_root, peaks)
        mumble_run = is_mumble_run(config)
        if mumble_run:
            all_psms, rank = psm_list, _rank_in_spectrum(scored, psm_list)
            all_scores = scored["score"].to_numpy(dtype=float)
            scored = scored[rank == 1]
        final_result = _trim_and_evaluate(
            scored,
            output_max_rank(config),
            run_col="run",
            peptide_col=peptide_col,
            protein_col=protein_col,
            decoy_pattern=decoy_pattern,
        )
        # _trim_and_evaluate() calls ristretto.evaluate(), which always returns empty
        # feature_weights/n_iterations (no training occurs there) -- carry over the real
        # values from ml_result, the actual ristretto.rescore() call above.
        final_result = replace(
            final_result,
            feature_weights=ml_result.feature_weights,
            n_iterations=ml_result.n_iterations,
        )
    except (RuntimeError, BrokenExecutor, ValueError) as e:
        raise RescoringError("Ristretto could not be run. Please check the input data.") from e

    keep_mask = np.zeros(len(psm_list), dtype=bool)
    keep_mask[final_result.psms.index.to_numpy()] = True
    psm_list = psm_list[keep_mask]

    psm_list["score"] = final_result.psms["score"].to_numpy()
    psm_list["qvalue"] = final_result.psms["qvalue"].to_numpy()
    psm_list["pep"] = final_result.psms["pep"].to_numpy()
    psm_list.set_ranks(lower_score_better=False)

    psm_list, final_result = _fix_constant_pep(
        psm_list, final_result, peptide_col, protein_col, decoy_pattern
    )

    _write_group_metadata(psm_list, final_result.psms, final_result.peptidoforms, "peptidoform")
    if final_result.peptides is not None:
        _write_group_metadata(psm_list, final_result.psms, final_result.peptides, "peptide")
    if final_result.proteins is not None:
        if decoy_pattern:
            logger.debug("Protein-level FDR used picked-protein competition (decoy_pattern set).")
        else:
            logger.warning(
                "id_decoy_pattern is not set: protein-level FDR falls back to a plain rollup "
                "instead of picked-protein competition. Protein q-values/PEPs may be less "
                "accurate. Set id_decoy_pattern to enable picked-protein competition."
            )
        _write_group_metadata(
            psm_list, final_result.psms, final_result.proteins, "protein", decoy_pattern
        )

    if mumble_run:
        psm_list, alternatives = _split_lower_ranks(
            psm_list,
            all_psms,
            all_scores,
            rank,
            float(config.get("equivalent_score_margin", 1.0)),
            int(config["max_psm_rank_output"]),
        )
        if output_file_root and len(alternatives):
            logger.info(
                f"Writing lower-ranked candidates to {output_file_root}.alternatives.tsv..."
            )
            psm_utils.io.write_file(
                alternatives, output_file_root + ".alternatives.tsv", filetype="tsv"
            )

    return psm_list, final_result


def _rank_in_spectrum(scored: pd.DataFrame, psm_list: PSMList) -> np.ndarray:
    """
    Rank of each PSM within its spectrum (``run``, ``spectrum_id``), targets and decoys together.

    :py:func:`rank_sites` orders the target and the decoy candidates of a spectrum separately
    (``site_rank``). Each PSM's position in that order among the given PSMs decides first, so
    the best target and the best decoy candidate compete on score; then score, then input order.
    """
    n = len(scored)
    key = scored["run"].astype(str) + "|" + scored["spectrum_id"].astype(str)
    spectrum = pd.factorize(key)[0]
    status = pd.factorize(key + "|" + pd.Series(psm_list["is_decoy"], index=scored.index).astype(str))[0]
    site_rank = np.array([int(psm.metadata.get("site_rank") or 1) for psm in psm_list])
    score = -scored["score"].to_numpy(dtype=float)
    position = _rank_within_groups(status, np.lexsort((np.arange(n), score, site_rank, status)))
    order = np.lexsort((np.arange(n), score, position, spectrum))
    return _rank_within_groups(spectrum, order)


def _rank_within_groups(groups: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Rank of each row within its group (1 = first), given a row order sorted by group first."""
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order)) - np.searchsorted(groups[order], groups[order]) + 1
    return rank


def _split_lower_ranks(
    top: PSMList,
    all_psms: PSMList,
    scores: np.ndarray,
    rank: np.ndarray,
    margin: float,
    max_rank: int,
) -> tuple[PSMList, PSMList]:
    """
    Add the ambiguity set of each spectrum to its rank-1 PSM; collect the other candidates.

    A candidate with the same target/decoy status as rank 1 and a score at most ``margin``
    below it is in the ambiguity set: it is returned after its rank-1 PSM, with its own score
    and rank, the q-value and PEP of rank 1, and ``metadata["equivalent_to_rank1"] = "True"``.
    Other candidates ranked at most ``max_rank`` are returned as alternatives, without q-value
    or PEP. Every returned PSM gets ``metadata["score_difference_to_rank1"]``.

    Parameters
    ----------
    top
        Rank-1 PSMs with q-values and PEPs, one per spectrum.
    all_psms
        All candidates, rank 1 included.
    scores, rank
        Score and rank in spectrum of each PSM in ``all_psms``.
    margin
        ``equivalent_score_margin``.
    max_rank
        ``max_psm_rank_output``.

    Returns
    -------
    tuple[PSMList, PSMList]
        Rank-1 PSMs, each followed by its ambiguity set, and the alternatives.

    """
    by_spectrum = {(psm.run, psm.spectrum_id): psm for psm in top}
    for psm in top:
        psm.metadata.update(
            {"equivalent_to_rank1": "False", "score_difference_to_rank1": "0.0000"}
        )
    top_score = {key: float(psm.score) for key, psm in by_spectrum.items()}
    equivalent, alternatives = defaultdict(list), []
    for psm, score, r in zip(all_psms, scores, rank):
        key = (psm.run, psm.spectrum_id)
        if r == 1 or key not in by_spectrum:
            continue
        first = by_spectrum[key]
        difference = top_score[key] - score
        in_set = bool(psm.is_decoy) == bool(first.is_decoy) and difference <= margin
        if not in_set and r > max_rank:
            continue
        for k in first.metadata:  # same metadata keys (TSV columns) as the rank-1 PSMs
            psm.metadata.setdefault(k, "")
        psm.score, psm.rank = float(score), int(r)
        psm.metadata["score_difference_to_rank1"] = f"{difference:.4f}"
        if in_set:
            psm.qvalue, psm.pep = first.qvalue, first.pep
            psm.metadata["equivalent_to_rank1"] = "True"
            equivalent[key].append(psm)
        else:
            psm.qvalue, psm.pep = None, None
            psm.metadata["equivalent_to_rank1"] = "False"
            alternatives.append(psm)
    rows = []
    for psm in top:
        rows.append(psm)
        rows.extend(sorted(equivalent[(psm.run, psm.spectrum_id)], key=lambda p: p.rank))
    alternatives.sort(key=lambda p: (str(p.run), str(p.spectrum_id), p.rank))
    return PSMList(psm_list=rows), PSMList(psm_list=alternatives)


def _write_group_metadata(
    psm_list: PSMList,
    psms: pd.DataFrame,
    rollup: pd.DataFrame,
    group_col: str,
    decoy_pattern: str | None = None,
) -> None:
    """
    Write a rollup's score/qvalue/pep onto each PSM's metadata, keyed by ``group_col``.

    For protein-level rollups computed with ``decoy_pattern`` set, ristretto's
    ``picked_rollup`` strips the decoy pattern from each group key (picked-protein
    competition, Savitski et al. 2015), so it must be stripped from ``psms[group_col]``
    the same way before the lookup.

    """
    lookup = rollup.set_index(group_col)[["score", "qvalue", "pep"]].to_dict(orient="index")
    strip_pattern = re.compile(decoy_pattern) if group_col == "protein" and decoy_pattern else None
    for psm, group_key in zip(psm_list, psms[group_col]):
        if strip_pattern is not None:
            group_key = strip_pattern.sub("", group_key)
        values = lookup[group_key]
        psm.metadata.update(
            {
                f"{group_col}_score": values["score"],
                f"{group_col}_qvalue": values["qvalue"],
                f"{group_col}_pep": values["pep"],
            }
        )


def _fix_constant_pep_result(
    result: RescoreResult,
    peptide_col: str | None,
    protein_col: str | None,
    decoy_pattern: str | None,
) -> tuple[RescoreResult, np.ndarray | None]:
    """
    Detect and fix constant PEP (all 1.0) on a single ``RescoreResult``.

    Removes decoy PSMs that score higher than the best target, then recomputes q-values,
    PEPs, and the peptidoform/peptide/protein rollups from scratch on the corrected
    population -- the original per-row values (and rollups derived from them) are products
    of the broken calibration and must not be carried forward.

    Returns
    -------
    tuple[RescoreResult, numpy.ndarray | None]
        The (possibly fixed) result, and the boolean keep-mask applied to ``result.psms`` --
        or ``None`` if no fix was needed/possible, in which case ``result`` is unchanged.

    """
    psms = result.psms
    if not (psms["pep"] == 1.0).all():
        return result, None

    logger.warning(
        "Attempting to fix constant PEP values by removing decoy PSMs that score higher than the "
        "best target PSM."
    )
    max_target_score = psms["score"][~psms["is_decoy"]].max()
    higher_scoring_decoys = psms["is_decoy"].to_numpy() & (
        psms["score"].to_numpy() > max_target_score
    )

    if not higher_scoring_decoys.any():
        logger.warning("No decoys scoring higher than the best target found. Skipping fix.")
        return result, None

    keep = ~higher_scoring_decoys
    logger.warning(f"Removed {higher_scoring_decoys.sum()} decoy PSMs.")
    filtered_psms = psms[keep]
    if filtered_psms["is_decoy"].nunique() < 2:
        # No decoys (or no targets) remain to recompute a competition against -- an extreme
        # edge case of an already-degenerate input. Keep the filtered rows as-is rather than
        # erroring on ristretto.evaluate()'s target/decoy requirement.
        logger.warning(
            "Cannot recompute q-values/PEP/rollups after removing decoys: no decoys remain "
            "in the corrected population. Keeping filtered rows with their prior values."
        )
        return replace(result, psms=filtered_psms), keep

    fixed = ristretto.evaluate(
        filtered_psms,
        run_col="run" if "run" in filtered_psms.columns else None,
        peptide_col=peptide_col,
        protein_col=protein_col,
        decoy_pattern=decoy_pattern,
        multi_rank_rescoring=True,
    )
    # ristretto.evaluate() always returns empty feature_weights/n_iterations (no training
    # occurs there) -- carry over the real values already present on the input result.
    fixed = replace(
        fixed, feature_weights=result.feature_weights, n_iterations=result.n_iterations
    )
    return fixed, keep


def _fix_constant_pep(
    psm_list: PSMList,
    result: RescoreResult,
    peptide_col: str | None = None,
    protein_col: str | None = None,
    decoy_pattern: str | None = None,
) -> tuple[PSMList, RescoreResult]:
    """
    Workaround for broken PEP calculation if the best-scoring PSM is a decoy.

    Filters ``psm_list`` and ``result`` together (same length, same row order) so they never
    desync -- callers (result tables, report, identification counts) all keep seeing the same
    PSM population as the returned ``psm_list``, with the same freshly recomputed rollups.

    """
    fixed_result, keep = _fix_constant_pep_result(result, peptide_col, protein_col, decoy_pattern)
    if keep is None:
        return psm_list, fixed_result

    psm_list = psm_list[keep]
    psm_list["score"] = fixed_result.psms["score"].to_numpy()
    psm_list["qvalue"] = fixed_result.psms["qvalue"].to_numpy()
    psm_list["pep"] = fixed_result.psms["pep"].to_numpy()
    return psm_list, fixed_result


# features not provided to the ranker, so they are not used for ranking
RANKER_EXCLUDED_FEATURES = {
    "abs_ms1_error_ppm",
    "mass_error",
    "theoretical_mass",
    "experimental_mass",
    "search_engine_score",
}


LOCALISATION_KEYS = [
    "localisation_set",
    "localisation_alternatives",
    "localisation_pep",
    "modification_pep",
    "localisation_confidence",
    "localisation_qvalue",
]


def rank_sites(
    psm_list: PSMList,
    decoy_sites: PSMList,
    config: dict,
    output_file_root: str | None = None,
    peaks: dict | None = None,
) -> PSMList:
    """
    Rank the candidates of each spectrum after rescoring.

    1. explanation: the original search engine hit and each modification set of the spectrum are
       ordered by the rescoring score of their best candidate;
    2. site: within each modification set, the candidates are ranked with the mumble decoy sites
       (the same modification on a residue it cannot occupy) as known negatives
       (:py:func:`ristretto.rank_within_groups`). The model learns from within-set feature
       differences; precursor-mass features and the search engine score are excluded (see
       ``RANKER_EXCLUDED_FEATURES``).

    Candidates are ordered by explanation, then site score, then rescoring score. Every candidate
    keeps its own rescoring score. Decoy sites are not returned. Target and decoy peptides never share a group;
    only target groups are used for training.

    Every returned PSM gets ``metadata["site_rank"]`` (1 = best in its group), ``"site_score"``
    (step-2 log-odds, 0 for the original hit) and the localisation outcome of its spectrum
    (:py:func:`ms2rescore.localisation.localise`): ``"localisation_status"``,
    ``"localisation_set"`` and ``"localisation_alternatives"`` (peptidoforms joined by ``;``),
    ``"localisation_pep"``, ``"modification_pep"``, ``"localisation_confidence"`` and
    ``"localisation_qvalue"``. PSMs without competitors get rank 1 and status ``"unranked"``.

    Parameters
    ----------
    psm_list
        Rescored PSMs (scores, q-values and PEPs set), without decoy sites.
    decoy_sites
        Decoy-site PSMs with rescoring features, set aside before rescoring.
    config
        MS²Rescore configuration.
    output_file_root
        If given, the learned feature weights are written to
        ``<output_file_root>.site_weights.tsv``.
    peaks
        ``(run, spectrum_id) -> (mz, intensity)`` of the spectra, for the site sets.

    """
    for psm in psm_list:  # defaults: no competitor; every PSM gets every key (one TSV column each)
        psm.metadata.update(
            {"site_rank": "1", "site_score": "0.0000", "localisation_status": "unranked"}
            | dict.fromkeys(LOCALISATION_KEYS, "")
        )
    if not len(decoy_sites):
        logger.warning(
            "Site ranking requested but no mumble decoy sites are present; enable "
            "`include_mumble_decoys` in the mumble configuration. Skipping."
        )
        return psm_list

    all_psms = PSMList(psm_list=list(psm_list) + list(decoy_sites))
    n_scored = len(psm_list)
    feature_names = {f for psm in all_psms for f in psm.rescoring_features}
    df = _build_features_dataframe(all_psms, feature_names, False)
    df["decoy_site"] = np.r_[np.zeros(n_scored, bool), np.ones(len(decoy_sites), bool)]
    df["is_target"] = ~df["is_decoy"].fillna(False).astype(bool)
    df["modset"] = (
        df["peptidoform"].str.findall(r"\[([^\]]+)\]").apply(lambda m: "+".join(sorted(m)))
    )
    # One group per spectrum; target and decoy peptides never compete with each other.
    df["group"] = pd.factorize(
        df["run"].astype(str)
        + "|"
        + df["spectrum_id"].astype(str)
        + "|"
        + df["is_decoy"].astype(str)
    )[0]
    in_group = df.groupby("group")["group"].transform("size") >= 2
    if not in_group.any():
        logger.warning("No spectra with multiple candidates found; skipping site ranking.")
        return psm_list

    feature_cols = sorted(feature_names - RANKER_EXCLUDED_FEATURES)
    d = df[in_group].copy()
    d["original"] = [_is_original_psm(all_psms[i]) for i in d.index]
    d["explanation"] = np.where(d["original"], "original", d["modset"])

    # Step 1: explanations (original hit or modification set) by the rescoring score of their best
    # real candidate; an explanation with only decoy sites left is never chosen.
    best = d[~d["decoy_site"]].groupby(["group", "explanation"])["score"].max()
    d["explanation_score"] = (
        best.reindex(pd.MultiIndex.from_arrays([d["group"], d["explanation"]])).fillna(-np.inf).to_numpy()
    )
    tol = float(config.get("tolerance_value", 0.02))
    ppm = config.get("tolerance_mode", "Da") == "ppm"

    # Step 2: which site within each modification set, with the decoy sites as negatives
    mod = d[~d["original"]].assign(site_group=lambda x: x["group"].astype(str) + "|" + x["explanation"])
    if mod.empty:
        logger.warning("No mumble candidates found; skipping site ranking.")
        return psm_list
    result = ristretto.rank_within_groups(
        mod,
        group_col="site_group",
        negative_col="decoy_site",
        initial_score_col="score",
        feature_cols=feature_cols,
        train_col="is_target",
    )
    d["site_score"] = result.scores["score"].reindex(d.index).fillna(0.0)
    # explanations with the same score stay apart (first seen first); within an explanation,
    # candidates without a site score (the original hits) follow the rescoring score
    explanation_order = pd.factorize(d["explanation"])[0]
    order = np.lexsort(
        (-d["score"], -d["site_score"], explanation_order, -d["explanation_score"], d["group"])
    )
    d["rank"] = _rank_within_groups(d["group"].to_numpy(), order)
    logger.info(
        f"Site ranking: {len(d)} candidates in {d['group'].nunique()} groups; "
        f"top candidate is a decoy site in {result.negative_top_rate:.1%} of modification sets."
    )
    weights = result.feature_weights.assign(mean=lambda w: w.mean(axis=1))
    top = weights["mean"].reindex(weights["mean"].abs().sort_values(ascending=False).index)
    logger.info(
        "Site model feature weights (mean over folds, centred within group): "
        + ", ".join(f"{f} {v:+.2f}" for f, v in top.head(8).items())
    )
    if output_file_root:
        weights.sort_values("mean", key=abs, ascending=False).to_csv(
            f"{output_file_root}.site_weights.tsv", sep="\t"
        )

    # the localisation describes the explanation of rank 1
    chosen = d.loc[d["rank"] == 1, ["group", "explanation"]]
    chosen = dict(zip(chosen["group"], chosen["explanation"]))
    grp = d[["group", "decoy_site", "rank", "site_score"]]
    cand = d[["group", "run", "spectrum_id", "peptidoform", "modset", "decoy_site", "original"]]
    cand = cand.assign(
        score=d["site_score"],
        chosen=[chosen[g] == e for g, e in zip(d["group"], d["explanation"])],
        is_decoy=d["is_decoy"].fillna(False).astype(bool),
        charge=[all_psms[i].peptidoform.precursor_charge or 2 for i in d.index],
        hyperscore=d.get("hyperscore", np.nan),
    )
    loc = localise(cand, peaks or {}, tol, ppm)
    called = loc[~loc["is_decoy"]]["status"].value_counts(normalize=True)
    logger.info(
        "Localisation outcome of target spectra: "
        + ", ".join(f"{k} {v:.1%}" for k, v in called.items())
    )
    for idx, psm in zip(grp.index, (all_psms[i] for i in grp.index)):
        psm.metadata["site_rank"] = str(int(grp.at[idx, "rank"]))
        psm.metadata["site_score"] = f"{grp.at[idx, 'site_score']:.4f}"
        out = loc.loc[grp.at[idx, "group"]]
        psm.metadata["localisation_status"] = out["status"]
        psm.metadata["localisation_set"] = ";".join(out["site_set"])
        psm.metadata["localisation_alternatives"] = ";".join(out["alternatives"])
        for key, col in [("localisation_pep", "localisation_pep"), ("modification_pep", "modification_pep"),
                         ("localisation_confidence", "confidence"), ("localisation_qvalue", "qvalue")]:
            psm.metadata[key] = "" if pd.isna(out[col]) else f"{out[col]:.4f}"
    return psm_list
