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
import ristretto
from psm_utils import PSMList
from ristretto import RescoreResult

from ms2rescore._ristretto_utils import (
    _build_features_dataframe,
    _fix_constant_pep_result,
    _is_original_psm,
    _trim_and_evaluate,
    evaluate_in_groups,
    fdr_group,
    is_mumble_run,
    output_max_rank,
)
from ms2rescore.exceptions import RescoringError
from ms2rescore.localisation import (
    _parent,
    _pep,
    _residue_masses,
    _same_fragments,
    _sequence_and_modifications,
    localise,
    site_determining_ion_features,
)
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

    In a mumble run, q-values are computed on the rank-1 PSM of each spectrum (see
    :py:func:`_rank_in_spectrum`), within two FDR groups: modification candidates and all other
    PSMs (:py:func:`~ms2rescore._ristretto_utils.evaluate_in_groups`). The returned PSMList holds
    the rank-1 PSMs, each followed by the candidates of its spectrum up to rank
    ``max_psm_rank_output`` without q-value (:py:func:`_add_lower_ranks`).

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
        evaluate_kwargs = {
            "run_col": "run",
            "peptide_col": peptide_col,
            "protein_col": protein_col,
            "decoy_pattern": decoy_pattern,
        }
        if mumble_run:
            all_psms, rank = psm_list, _rank_in_spectrum(scored, psm_list)
            all_scores = scored["score"].to_numpy(dtype=float)
            top = rank == 1
            groups = np.array([fdr_group(psm) for psm in psm_list], dtype=object)
            final_result = evaluate_in_groups(
                scored[top],
                groups[top],
                fdr_threshold=config.get("report_fdr"),
                **evaluate_kwargs,
            )
        else:
            final_result = _trim_and_evaluate(scored, output_max_rank(config), **evaluate_kwargs)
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

    if not mumble_run:  # in a mumble run, fixed per FDR group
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
        psm_list = _add_lower_ranks(
            psm_list, all_psms, all_scores, rank, int(config["max_psm_rank_output"])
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


def _add_lower_ranks(
    top: PSMList,
    all_psms: PSMList,
    scores: np.ndarray,
    rank: np.ndarray,
    max_rank: int,
) -> PSMList:
    """
    Follow each rank-1 PSM with the candidates of its spectrum up to rank ``max_rank``.

    Lower ranks keep their own score and rank, and get no q-value or PEP. Their spectrum-level
    metadata (``SPECTRUM_KEYS``) is empty. ``DROPPED_KEYS`` are removed from every row.

    Parameters
    ----------
    top
        Rank-1 PSMs with q-values and PEPs, one per spectrum.
    all_psms
        All candidates, rank 1 included.
    scores, rank
        Score and rank in spectrum of each PSM in ``all_psms``.
    max_rank
        ``max_psm_rank_output``.

    """
    keys = {(psm.run, psm.spectrum_id) for psm in top}
    lower = defaultdict(list)
    for psm, score, r in zip(all_psms, scores, rank):
        key = (psm.run, psm.spectrum_id)
        if 1 < r <= max_rank and key in keys:
            psm.score, psm.rank, psm.qvalue, psm.pep = float(score), int(r), None, None
            lower[key].append(psm)
    columns = {k for psm in top for k in psm.metadata} - set(DROPPED_KEYS)
    rows = []
    for psm in top:
        rows.append(psm)
        rows.extend(sorted(lower[(psm.run, psm.spectrum_id)], key=lambda p: p.rank))
    for psm in rows:
        for k in DROPPED_KEYS:
            psm.metadata.pop(k, None)
        if psm.rank > 1:
            psm.metadata.update(dict.fromkeys(set(SPECTRUM_KEYS) & columns, ""))
        for k in columns:  # same metadata keys (TSV columns) on every row
            psm.metadata.setdefault(k, "")
    return PSMList(psm_list=rows)


def _write_group_metadata(
    psm_list: PSMList,
    psms: pd.DataFrame,
    rollup: pd.DataFrame,
    group_col: str,
    decoy_pattern: str | None = None,
) -> None:
    """
    Write a rollup's score/qvalue/pep onto each PSM's metadata, keyed by ``group_col``.

    If the rollup has column ``fdr_group`` (mumble runs), it is keyed by FDR group and
    ``group_col`` together.

    For protein-level rollups computed with ``decoy_pattern`` set, ristretto's
    ``picked_rollup`` strips the decoy pattern from each group key (picked-protein
    competition, Savitski et al. 2015), so it must be stripped from ``psms[group_col]``
    the same way before the lookup.

    """
    key_cols = [c for c in ("fdr_group", group_col) if c in rollup.columns]
    lookup = rollup.set_index(key_cols)[["score", "qvalue", "pep"]].to_dict(orient="index")
    strip_pattern = re.compile(decoy_pattern) if group_col == "protein" and decoy_pattern else None
    group_keys = psms[group_col]
    if strip_pattern is not None:
        group_keys = group_keys.map(lambda k: strip_pattern.sub("", k))
    if len(key_cols) == 2:
        group_keys = list(zip(psms["fdr_group"], group_keys))
    for psm, group_key in zip(psm_list, group_keys):
        values = lookup[group_key]
        psm.metadata.update(
            {
                f"{group_col}_score": values["score"],
                f"{group_col}_qvalue": values["qvalue"],
                f"{group_col}_pep": values["pep"],
            }
        )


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


# features of the site ranker: site-determining ions (computed in rank_sites) and, when present,
# MS²PIP and ms2 rescoring features 
# TODO: investigate if more features should be added to the site ranker
SITE_RANKER_FEATURES = [
    "sdi_matched",
    "sdi_matched_frac",
    "sdi_intensity_frac",
    "sdi_mass_err",
    "std_abs_diff_norm",
    "dotprod_iony",
    "longest_y_ion_sequence",
    "dotprod_norm",
]


LOCALISATION_KEYS = [
    "localisation_set",
    "localisation_alternatives",
    "localisation_pep",
    "modification_pep",
    "localisation_confidence",
    "localisation_qvalue",
]


# modification-gain PEP below which a chosen modification set counts as confident
ISOBAR_CONFIDENT_PEP = 0.05


def _prefer_common_isobars(d: pd.DataFrame, tol: float, ppm: bool) -> pd.Series:
    """
    Between modification sets that give the same fragment masses, choose the most common one.

    ``d`` holds the candidates of ``rank_sites`` with ``explanation_score``. The explanation with
    the highest ``explanation_score`` of each spectrum is its chosen set. A chosen set is
    confident when its best real candidate gains hyperscore over its parent peptide
    (:py:func:`ms2rescore.localisation._parent`) with a target-decoy PEP below
    ``ISOBAR_CONFIDENT_PEP``; decoy-peptide spectra give the null. Spectra without a parent are
    left as they are. For each other spectrum whose chosen
    set has an alternative set with a candidate of the same fragment masses (within ``tol``, in
    ppm with ``ppm``), the set that is chosen with confidence in the most spectra wins; on a tie
    the chosen set stays. The winning set gets the ``explanation_score`` of the chosen set plus a
    small margin. Needs the ``hyperscore`` feature; without it nothing changes.

    Returns the changes per spectrum group, as ``"<chosen> -> <new>"``.
    """
    if "hyperscore" not in d:
        logger.debug("No hyperscore feature; isobaric modification sets are not compared.")
        return pd.Series(dtype=object)
    real = d[~d["decoy_site"]]
    rep = real.sort_values("score", ascending=False).drop_duplicates(["group", "explanation"])
    chosen = rep.sort_values("explanation_score", ascending=False).drop_duplicates("group")
    chosen = chosen[~chosen["original"]]
    originals = dict(tuple(real[real["original"]].groupby("group")))
    gain = []
    for group, pf, hyperscore in zip(chosen["group"], chosen["peptidoform"], chosen["hyperscore"]):
        parent = _parent(pf, originals[group]) if group in originals else None
        gain.append(hyperscore - parent["hyperscore"] if parent is not None else np.nan)
    chosen = chosen.assign(gain=gain).dropna(subset=["gain"])
    g_t = chosen.loc[chosen["is_target"], "gain"]
    g_0 = chosen.loc[~chosen["is_target"], "gain"]
    if not len(g_t) or not len(g_0):
        return pd.Series(dtype=object)
    pi0 = min(1.0, (g_t <= 0).mean() / (g_0 <= 0).mean()) if (g_0 <= 0).any() else 1.0
    pep = _pep(g_t, g_0, pi0)(chosen["gain"])
    confident = chosen["is_target"].to_numpy() & (pep < ISOBAR_CONFIDENT_PEP)
    counts = chosen.loc[confident, "explanation"].value_counts()

    masses = {}

    def mass(pf):
        if pf not in masses:
            masses[pf] = _residue_masses(pf)
        return masses[pf]

    candidates = dict(tuple(real[~real["original"]].groupby("group")))
    changes = {}
    for group, explanation, pf, score in zip(
        chosen["group"], chosen["explanation"], chosen["peptidoform"], chosen["explanation_score"]
    ):
        cand = candidates.get(group)
        alternatives = {
            e
            for e, p in zip(cand["explanation"], cand["peptidoform"])
            if e != explanation and _same_fragments(mass(p), mass(pf), tol, ppm)
        }
        best = max([explanation, *sorted(alternatives)], key=lambda e: counts.get(e, 0))
        if best != explanation:
            d.loc[(d["group"] == group) & (d["explanation"] == best), "explanation_score"] = (
                score + 1e-6
            )
            changes[group] = f"{explanation} -> {best}"
    return pd.Series(changes, dtype=object)


# metadata that describes the spectrum, left empty on lower ranks
SPECTRUM_KEYS = ["localisation_status", *LOCALISATION_KEYS] + [
    f"{level}_{value}"
    for level in ("peptidoform", "peptide", "protein")
    for value in ("score", "qvalue", "pep")
]

# mumble metadata that is not written to the output
DROPPED_KEYS = ["site_rank", "mumble_decoy_site"]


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
       ordered by the rescoring score of their best candidate; between modification sets with the
       same fragment masses, the set chosen with confidence in the most spectra comes first
       (:py:func:`_prefer_common_isobars`);
    2. site: within each modification set, the candidates are ranked with the mumble decoy sites
       (the same modification on a residue it cannot occupy) as known negatives
       (:py:func:`ristretto.rank_within_groups`). The model learns from within-set differences
       of ``SITE_RANKER_FEATURES``: the site-determining-ion features of
       :py:func:`ms2rescore.localisation.site_determining_ion_features` and the MS²PIP and ms2
       features among them that are present.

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
    df["modset"] = [
        "+".join(sorted(n for _, n in _sequence_and_modifications(pf)[1].elements()))
        for pf in df["peptidoform"]
    ]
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

    d = df[in_group].copy()
    d["original"] = [_is_original_psm(all_psms[i]) for i in d.index]
    d["charge"] = [all_psms[i].peptidoform.precursor_charge or 2 for i in d.index]
    d["explanation"] = np.where(d["original"], "original", d["modset"])

    # Step 1: explanations (original hit or modification set) by the rescoring score of their best
    # real candidate; an explanation with only decoy sites left is never chosen.
    best = d[~d["decoy_site"]].groupby(["group", "explanation"])["score"].max()
    d["explanation_score"] = (
        best.reindex(pd.MultiIndex.from_arrays([d["group"], d["explanation"]])).fillna(-np.inf).to_numpy()
    )
    tol = float(config.get("tolerance_value", 0.02))
    ppm = config.get("tolerance_mode", "Da") == "ppm"
    changes = _prefer_common_isobars(d, tol, ppm)
    if len(changes):
        logger.info(
            f"Isobaric modification sets: the more common set was taken in {len(changes)} spectra "
            f"({', '.join(f'{k} {v}' for k, v in changes.value_counts().head(5).items())})."
        )

    # Step 2: which site within each modification set, with the decoy sites as negatives
    mod = d[~d["original"]].assign(site_group=lambda x: x["group"].astype(str) + "|" + x["explanation"])
    if mod.empty:
        logger.warning("No mumble candidates found; skipping site ranking.")
        return psm_list
    mod = mod.join(site_determining_ion_features(mod, peaks or {}, tol, ppm))
    feature_cols = [f for f in SITE_RANKER_FEATURES if f in mod.columns]
    missing = [f for f in SITE_RANKER_FEATURES if f not in mod.columns]
    if missing:
        logger.warning(
            f"Site ranker features not present, ranking without them: {', '.join(missing)}."
        )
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
        charge=d["charge"],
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
