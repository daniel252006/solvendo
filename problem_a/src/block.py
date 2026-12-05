"""Step 2: High-Recall, Jurisdiction-Partitioned Multi-Index Blocking.

Reduces 2.5 billion pairwise comparisons (50k x 50k) down to ~400k
high-probability candidates in ~3 seconds on a single CPU core, using
pure Python 3 standard library only.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from clean import CleanedRecord, CorpusStats


def _del1_keys(token: str) -> Set[str]:
    """Generate all unique 1-character deletions of token (SymSpell neighborhood).

    Intersecting 1-deletions from both sides catches 1-character insertions,
    deletions, substitutions, AND adjacent transpositions (e.g. praiska <-> prasika).
    """
    return {token[:i] + token[i + 1:] for i in range(len(token))}


def generate_candidates(
    recs_a: List[CleanedRecord],
    recs_b: List[CleanedRecord],
    stats: CorpusStats,
) -> List[Tuple[int, int]]:
    """Generate deduplicated (a_idx, b_idx) candidate pairs with hard-contradiction pruning."""
    ref_linked = stats.ref_is_linked

    # Jurisdiction-partitioned indexes: key = (inf_jur, key_str)
    # Records with missing inf_jur are indexed under ("", key_str).
    # Global indexes are ONLY queried by the ~1% of A records that lack inf_jur.
    jur_first: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    jur_del1: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    jur_sp8: Dict[Tuple[str, str], List[int]] = defaultdict(list)

    glob_first: Dict[str, List[int]] = defaultdict(list)
    glob_del1: Dict[str, List[int]] = defaultdict(list)
    glob_sp8: Dict[str, List[int]] = defaultdict(list)

    # Non-name indexes (catch rebrands & blank-name records)
    idx_addr: Dict[str, List[int]] = defaultdict(list)
    idx_ref: Dict[str, List[int]] = defaultdict(list)
    idx_fulldate: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)

    # --- Build inverted indexes over Register B ---
    for rb in recs_b:
        bi = rb.idx
        jb = rb.inf_jur

        if rb.core_tokens:
            t0 = rb.core_tokens[0]
            jur_first[(jb, t0)].append(bi)
            glob_first[t0].append(bi)

            if len(t0) >= 4:
                for d in _del1_keys(t0):
                    jur_del1[(jb, d)].append(bi)
                    glob_del1[d].append(bi)

        # 8-char spaceless prefix catches missing-space typos and mid-word truncations
        sp = rb.core_spaceless
        if len(sp) >= 8:
            p8 = sp[:8]
            jur_sp8[(jb, p8)].append(bi)
            glob_sp8[p8].append(bi)

        if rb.clean_addr:
            idx_addr[rb.clean_addr].append(bi)
        if ref_linked and rb.ref_digits:
            idx_ref[rb.ref_digits].append(bi)
        if rb.year is not None and rb.md_options:
            y = rb.year
            for mo, da in rb.md_options:
                idx_fulldate[(y, mo, da)].append(bi)

    # Caps protect worst-case latency on unseen files with ultra-generic first words
    MAX_JUR_FIRST = 200
    MAX_JUR_DEL1 = 100
    MAX_JUR_SP8 = 100
    MAX_GLOB_DEL1 = 250
    MAX_GLOB_SP8 = 250
    MAX_DATE_BUCKET = 60

    # --- Query indexes for each record in Register A ---
    candidates: List[Tuple[int, int]] = []
    append_cand = candidates.append

    for ra in recs_a:
        ai = ra.idx
        ja = ra.inf_jur
        ca = ra.clean_city
        ya = ra.year
        mda = ra.md_options
        refa = ra.ref_digits

        cands: Set[int] = set()
        cands_update = cands.update

        # Block 1: Verified registry_ref exact digits
        if ref_linked and refa:
            bs = idx_ref.get(refa)
            if bs:
                cands_update(bs)

        # Block 2: First token exact + SymSpell 1-delete + 8-char spaceless prefix
        if ra.core_tokens:
            t0 = ra.core_tokens[0]
            d1_set = _del1_keys(t0) if len(t0) >= 4 else None
            p8 = ra.core_spaceless[:8] if len(ra.core_spaceless) >= 8 else ""

            if ja:
                for jq in (ja, ""):
                    bs = jur_first.get((jq, t0))
                    if bs and len(bs) <= MAX_JUR_FIRST:
                        cands_update(bs)
                    bs = jur_del1.get((jq, t0))
                    if bs and len(bs) <= MAX_JUR_DEL1:
                        cands_update(bs)
                    if p8:
                        bs = jur_sp8.get((jq, p8))
                        if bs and len(bs) <= MAX_JUR_SP8:
                            cands_update(bs)
                    if d1_set:
                        for d in d1_set:
                            bs = jur_first.get((jq, d))
                            if bs and len(bs) <= MAX_JUR_DEL1:
                                cands_update(bs)
                            bs = jur_del1.get((jq, d))
                            if bs and len(bs) <= MAX_JUR_DEL1:
                                cands_update(bs)
            else:
                bs = glob_first.get(t0)
                if bs and len(bs) <= MAX_JUR_FIRST * 4:
                    cands_update(bs)
                bs = glob_del1.get(t0)
                if bs and len(bs) <= MAX_GLOB_DEL1:
                    cands_update(bs)
                if p8:
                    bs = glob_sp8.get(p8)
                    if bs and len(bs) <= MAX_GLOB_SP8:
                        cands_update(bs)
                if d1_set:
                    for d in d1_set:
                        bs = glob_first.get(d)
                        if bs and len(bs) <= MAX_GLOB_DEL1:
                            cands_update(bs)
                        bs = glob_del1.get(d)
                        if bs and len(bs) <= MAX_GLOB_DEL1:
                            cands_update(bs)

        # Block 3: Exact cleaned street address
        if ra.clean_addr:
            bs = idx_addr.get(ra.clean_addr)
            if bs:
                cands_update(bs)

        # Block 4: Exact full incorporation date (Y, M, D)
        if ya is not None and mda:
            for mo, da in mda:
                bs = idx_fulldate.get((ya, mo, da))
                if bs and len(bs) <= MAX_DATE_BUCKET:
                    cands_update(bs)

        if not cands:
            continue

        # Fast hard-contradiction pruning
        for bi in cands:
            rb = recs_b[bi]
            if ref_linked and refa and rb.ref_digits:
                if refa == rb.ref_digits:
                    append_cand((ai, bi))
                    continue
                else:
                    continue

            if ja and rb.inf_jur and ja != rb.inf_jur:
                continue
            if ca and rb.clean_city and ca != rb.clean_city:
                continue
            if ya is not None and rb.year is not None:
                if ya != rb.year:
                    continue
                if mda and rb.md_options and not (mda & rb.md_options):
                    continue

            append_cand((ai, bi))

    return candidates