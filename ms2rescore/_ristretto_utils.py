"""
Package-internal helpers around ristretto.

This module holds the identifier/feature-frame and competition helpers :py:func:`rescore` shares
with the standalone before/after evaluation functions below (used by :py:mod:`ms2rescore.core` and
:py:mod:`ms2rescore.report.data` to build report baselines and regenerate reports without
rerunning rescoring).

"""

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import ristretto
from psm_utils import PSMList
from ristretto import RescoreResult

from ms2rescore.constants import CHARGE_PATTERN
from ms2rescore.parse_psms import infer_score_direction

logger = logging.getLogger(__name__)


def _build_features_dataframe(
    psm_list: PSMList,
    feature_names: set[str],
    lower_score_is_better: bool,
) -> pd.DataFrame:
    """
    Build the plain identifier + feature DataFrame that ristretto expects.

    Identifier columns are the real ``spectrum_id`` and ``run`` (for true spectrum-grouped
    CV and competition, not an artificial per-row index -- ``run`` guards against
    ``spectrum_id`` collisions across multiple input files), a charge-stripped
    ``peptidoform`` string, a bare (no modifications, no charge) ``peptide`` string, and a
    semicolon-joined ``protein`` string (only added if every PSM has a non-empty
    ``protein_list``). ``score`` is negated if ``lower_score_is_better``, so ristretto
    always sees "higher is better".

    """
    psm_df = psm_list.to_dataframe().reset_index(drop=True)

    features_df = pd.DataFrame(
        {
            "spectrum_id": psm_df["spectrum_id"],
            "run": psm_df["run"],
            "is_decoy": psm_df["is_decoy"],
            "peptidoform": psm_df["peptidoform"]
            .astype(str)
            .str.replace(CHARGE_PATTERN, "", n=1, regex=True),
            "peptide": psm_df["peptidoform"].apply(lambda p: p.sequence),
            "score": -psm_df["score"] if lower_score_is_better else psm_df["score"],
        }
    )

    if psm_df["protein_list"].apply(lambda p: bool(p)).all():
        features_df["protein"] = psm_df["protein_list"].apply(";".join)

    if feature_names:
        feature_df = pd.DataFrame(list(psm_df["rescoring_features"]))[sorted(feature_names)]
        feature_df = feature_df.astype(float).fillna(0.0)
        features_df = pd.concat([features_df, feature_df], axis=1)

    return features_df


def _trim_and_evaluate(
    features_df: pd.DataFrame,
    max_rank: int,
    *,
    run_col: str,
    peptide_col: str | None,
    protein_col: str | None,
    decoy_pattern: str | None,
) -> RescoreResult:
    """
    Compete to at most ``max_rank`` PSMs per spectrum, then compute q-values/PEP/rollups.

    ``max_rank == 1``: proper target-decoy spectrum competition (ristretto's
    ``multi_rank_rescoring=False``), matching Percolator/mokapot/Sage default behavior.

    ``max_rank > 1``: keep the top ``max_rank`` PSMs per ``(run, spectrum_id)`` by score
    first (a plain rank cut, not a competition -- ristretto has no "top-N" concept, only
    "best-1" or "keep-everything"), then compute q-values/PEP over that whole population as
    independent rows (``multi_rank_rescoring=True``). This is *not* statistically rigorous
    FDR control -- ``max_psm_rank_output > 1`` is meant for surfacing several candidates per
    spectrum, not for a corrected identification count. Mumble runs do not use this function
    (see :py:func:`evaluate_in_groups`).

    """
    if max_rank == 1:
        trimmed = features_df
        multi_rank = False
    else:
        rank = features_df.groupby([run_col, "spectrum_id"])["score"].rank(
            method="first", ascending=False
        )
        trimmed = features_df[rank <= max_rank]
        multi_rank = True

    return ristretto.evaluate(
        trimmed,
        run_col=run_col,
        peptide_col=peptide_col,
        protein_col=protein_col,
        decoy_pattern=decoy_pattern,
        multi_rank_rescoring=multi_rank,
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


def is_mumble_run(config: dict) -> bool:
    """Whether the run generates candidate PSMs with mumble."""
    return "mumble" in (config.get("psm_generator") or {})


def output_max_rank(config: dict) -> int:
    """
    Ranks per spectrum that take part in the FDR calculation.

    1 for mumble runs (spectrum-level q-values; lower ranks are reported without q-value),
    otherwise ``max_psm_rank_output``.

    """
    return 1 if is_mumble_run(config) else config.get("max_psm_rank_output", 1)


FDR_GROUPS = ("unmodified", "modification")
# Fewer expected false positives than this at the FDR threshold make a group's count unstable.
MIN_EXPECTED_FALSE_POSITIVES = 10


def fdr_group(psm) -> str:
    """
    FDR group of a PSM in a mumble run.

    ``"modification"`` if its ``metadata["candidate_type"]`` contains ``modification``,
    otherwise ``"unmodified"`` (search engine PSMs and other candidates).

    """
    candidate_type = str(psm.metadata.get("candidate_type") or "")
    return FDR_GROUPS[1] if "modification" in candidate_type else FDR_GROUPS[0]


def evaluate_in_groups(
    features_df: pd.DataFrame,
    groups: np.ndarray,
    *,
    run_col: str,
    peptide_col: str | None,
    protein_col: str | None,
    decoy_pattern: str | None,
    fdr_threshold: float | None = None,
) -> RescoreResult:
    """
    Target-decoy competition within each FDR group, one PSM per spectrum.

    PSM q-values and PEPs and the peptidoform rollup are computed within each group of
    ``groups`` (one value per row of ``features_df``); the peptide and protein rollups over all
    PSMs together. ``psms`` and ``peptidoforms`` get column ``fdr_group``. If a group lacks
    targets or decoys, all PSMs are evaluated as one group. With ``fdr_threshold``, a warning is
    logged for each group in which no target PSM reaches it, and for each group whose accepted
    target PSMs times ``fdr_threshold`` is below ``MIN_EXPECTED_FALSE_POSITIVES``.

    """
    groups = pd.Series(np.asarray(groups, dtype=object), index=features_df.index)
    complete = all(
        features_df.loc[groups == g, "is_decoy"].astype(bool).nunique() == 2
        for g in groups.unique()
    )
    if not complete:
        logger.warning(
            "An FDR group lacks target or decoy PSMs; computing q-values over all PSMs together."
        )
        groups[:] = FDR_GROUPS[0]

    q, pep, peptidoforms = [], [], []
    for name, sub in features_df.groupby(groups, sort=False):
        result = ristretto.evaluate(
            sub, run_col=run_col, decoy_pattern=decoy_pattern, multi_rank_rescoring=False
        )
        result, _ = _fix_constant_pep_result(result, None, None, decoy_pattern)
        target = ~result.psms["is_decoy"].astype(bool)
        lowest = result.psms.loc[target, "qvalue"].min()
        if fdr_threshold is not None and lowest > fdr_threshold:
            logger.warning(
                f"FDR group '{name}': the lowest q-value is {lowest:.2%}, "
                f"above {fdr_threshold:.2%}; "
                "no PSM of this group passes. q-values are (decoys + 1) / targets within the "
                "group, so a group needs about 100 x (decoys + 1) target PSMs to reach 1%. "
                "Use a looser threshold for this group, or more spectrum files."
            )
        elif fdr_threshold is not None:
            passed = result.psms["qvalue"] <= fdr_threshold
            n_target, n_decoy = int((passed & target).sum()), int((passed & ~target).sum())
            if n_target * fdr_threshold < MIN_EXPECTED_FALSE_POSITIVES:
                logger.warning(
                    f"FDR group '{name}': {n_target} target and {n_decoy} decoy PSMs at "
                    f"{fdr_threshold:.2%}. With this few PSMs the number that passes can change "
                    "strongly between runs. Use more spectrum files or a looser threshold for this group."
                )
        q.append(result.psms["qvalue"])
        pep.append(result.psms["pep"])
        peptidoforms.append(result.peptidoforms.assign(fdr_group=name))
    q, pep = pd.concat(q).sort_index(), pd.concat(pep).sort_index()

    combined = ristretto.evaluate(
        features_df.loc[q.index],
        run_col=run_col,
        peptide_col=peptide_col,
        protein_col=protein_col,
        decoy_pattern=decoy_pattern,
        multi_rank_rescoring=False,
    )
    psms = combined.psms.sort_index()
    psms["qvalue"], psms["pep"] = q, pep
    psms["fdr_group"] = groups.loc[psms.index]
    return replace(combined, psms=psms, peptidoforms=pd.concat(peptidoforms, ignore_index=True))


def with_qvalue(psm_list: PSMList) -> PSMList:
    """
    PSMs that have a q-value.

    In a mumble run, these are the rank-1 PSMs, one per spectrum; lower ranks have none.

    """
    keep = [psm.qvalue is not None and not pd.isna(psm.qvalue) for psm in psm_list]
    return psm_list if all(keep) else psm_list[np.array(keep, dtype=bool)]


def count_identified_spectra(result: RescoreResult, fdr_threshold: float) -> int:
    """
    Number of distinct spectra with at least one target PSM at or below ``fdr_threshold``.

    A spectrum is counted once, however many of its PSMs (with ``max_psm_rank_output`` above 1)
    pass the threshold.

    """
    psms = result.psms
    identified = (psms["qvalue"] <= fdr_threshold) & ~psms["is_decoy"]
    return len(psms.loc[identified, ["run", "spectrum_id"]].drop_duplicates())


def _is_original_psm(psm) -> bool:
    """
    Whether a PSM is original (not mumble-generated), robust to metadata's round-trip.

    ``psm_utils.PSM.metadata`` is typed ``dict[str, str]``, so a value written to a TSV file
    and read back is always a string (e.g. ``"False"``), not the ``bool`` mumble may have set
    in memory. Plain truthiness would treat that string as truthy (any non-empty string is),
    silently including mumble candidates in "before" for the standalone-regen path. Only the
    literal string ``"false"`` (any case) counts as excluded; anything else, including an
    absent key, is treated as original.

    """
    value = psm.metadata.get("original_psm", True)
    if isinstance(value, str):
        return value.strip().lower() != "false"
    return bool(value)


def evaluate_before(psm_list: PSMList, config: dict) -> RescoreResult:
    """
    Evaluate the PSMs' current (pre-rescoring) score with ristretto, for report baselines.

    Called right after :py:func:`~ms2rescore.parse_psms.parse_psms`, before any feature
    generator runs. Excludes mumble-generated alternate candidates (``metadata
    ["original_psm"] is False``) entirely -- they're ms2rescore's own addition, not
    something the original search engine reported, so they shouldn't inflate the "before"
    baseline. Trimmed to :py:func:`output_max_rank` the same way :py:func:`~ms2rescore.rescoring.
    rescore` trims ``after``, so before/after counts stay comparable at the same rank depth.

    """
    original_mask = np.array([_is_original_psm(psm) for psm in psm_list])
    psm_list = psm_list[original_mask]

    train_fdr = config.get("rescoring", {}).get("train_fdr", 0.01)
    max_psm_rank_output = output_max_rank(config)
    decoy_pattern = config.get("id_decoy_pattern")
    features_df = _build_features_dataframe(
        psm_list, set(), infer_score_direction(psm_list, train_fdr)
    )
    return _trim_and_evaluate(
        features_df,
        max_psm_rank_output,
        run_col="run",
        peptide_col="peptide",
        protein_col="protein" if "protein" in features_df.columns else None,
        decoy_pattern=decoy_pattern,
    )


def evaluate_before_from_provenance(psm_list: PSMList, config: dict) -> RescoreResult:
    """
    Rebuild the "before" ``RescoreResult`` for standalone report regeneration.

    Uses each PSM's pre-rescoring score, stashed in ``provenance_data`` by
    :py:func:`~ms2rescore.parse_psms.parse_psms`, and otherwise delegates to
    :py:func:`evaluate_before` -- which already excludes mumble-generated candidates and
    trims to ``max_psm_rank_output`` -- so this reconstructs the same population a live run
    would have evaluated, without needing a separately persisted table.

    """
    before_scores = np.array(
        [float(psm.provenance_data["before_rescoring_score"]) for psm in psm_list]
    )
    # Boolean-mask indexing on PSMList makes a new list of the *same* PSM object references,
    # not copies -- mutating .score below would otherwise corrupt the caller's psm_list too
    # (e.g. ReportData.from_files uses the same psm_list again afterwards, for "after").
    psm_list = PSMList(psm_list=[psm.model_copy(deep=True) for psm in psm_list])
    psm_list["score"] = before_scores
    return evaluate_before(psm_list, config)


def evaluate_after_from_psm_list(psm_list: PSMList, config: dict) -> RescoreResult:
    """
    Rebuild the "after" ``RescoreResult`` for standalone report regeneration.

    Re-competes ``psm_list``'s current (already-rescored) score and identity columns from
    scratch via ristretto -- reproduces the same result :py:func:`~ms2rescore.rescoring.
    rescore` computed during the live run, without needing a separately persisted rollup
    table. ``psm_list``'s score is already in ristretto's "higher is better" convention
    (written back by ``rescore``), and its rows are already trimmed to
    :py:func:`output_max_rank`, so :py:func:`_trim_and_evaluate` applies that trim again as a
    no-op. Rows without q-value (lower ranks of a mumble run) are dropped first, and the
    PSMs of a mumble run are evaluated per FDR group (:py:func:`evaluate_in_groups`).

    """
    psm_list = with_qvalue(psm_list)
    features_df = _build_features_dataframe(psm_list, set(), lower_score_is_better=False)
    kwargs = {
        "run_col": "run",
        "peptide_col": "peptide",
        "protein_col": "protein" if "protein" in features_df.columns else None,
        "decoy_pattern": config.get("id_decoy_pattern"),
    }
    if is_mumble_run(config):
        return evaluate_in_groups(features_df, [fdr_group(psm) for psm in psm_list], **kwargs)
    return _trim_and_evaluate(features_df, output_max_rank(config), **kwargs)


def write_rescoring_tables(after: RescoreResult, output_file_root: str) -> None:
    """
    Write the rescoring result tables to TSV.

    The main user-facing rescoring deliverable -- separate from the full PSM list output
    (which includes rescoring features, provenance data, etc). Only ``after`` is written:
    "before" is fully reconstructable from the PSM list's provenance data (see
    :py:func:`evaluate_before_from_provenance`), so it's never persisted.

    """
    after.psms.to_csv(f"{output_file_root}.psms.tsv", sep="\t", index=False)
    after.peptidoforms.to_csv(f"{output_file_root}.peptidoforms.tsv", sep="\t", index=False)
    if after.peptides is not None:
        after.peptides.to_csv(f"{output_file_root}.peptides.tsv", sep="\t", index=False)
    if after.proteins is not None:
        after.proteins.to_csv(f"{output_file_root}.proteins.tsv", sep="\t", index=False)
    after.feature_weights.to_csv(f"{output_file_root}.weights.tsv", sep="\t")
