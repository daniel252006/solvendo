"""Step 3: Fast Pairwise & Graph Feature Extraction + Deterministic Guardrails.

Pure Python 3 standard library only — zero external dependencies at runtime.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

from clean import CleanedRecord, CorpusStats, WORD_EXPANSIONS


# Reverse lookup: expanded word -> tuple of known abbreviations
_EXP_TO_ABBREVS_TMP: Dict[str, List[str]] = defaultdict(list)
for _ab, _ex in WORD_EXPANSIONS.items():
    _EXP_TO_ABBREVS_TMP[_ex].append(_ab)
EXP_TO_ABBREVS: Dict[str, Tuple[str, ...]] = {
    k: tuple(v) for k, v in _EXP_TO_ABBREVS_TMP.items()
}


def bounded_damerau_lev(s1: str, s2: str, max_dist: int = 2) -> int:
    """Fast Damerau-Levenshtein distance capped at max_dist + 1."""
    if s1 == s2:
        return 0
    l1, l2 = len(s1), len(s2)
    if abs(l1 - l2) > max_dist:
        return max_dist + 1
    if l1 == 0:
        return l2
    if l2 == 0:
        return l1

    prev2 = None
    prev = list(range(l2 + 1))
    for i in range(1, l1 + 1):
        c1 = s1[i - 1]
        curr = [i] + [0] * l2
        row_min = i
        for j in range(1, l2 + 1):
            c2 = s2[j - 1]
            v = prev[j] + 1
            v2 = curr[j - 1] + 1
            if v2 < v:
                v = v2
            v3 = prev[j - 1] + (0 if c1 == c2 else 1)
            if v3 < v:
                v = v3
            if i > 1 and j > 1 and c1 == s2[j - 2] and s1[i - 2] == c2:
                tv = prev2[j - 2] + 1
                if tv < v:
                    v = tv
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev
        prev = curr
    return prev[l2] if prev[l2] <= max_dist else max_dist + 1


def _fuzzy_abbrev_match(short_tok: str, target_tok: str) -> bool:
    """Check if short_tok is within 1 edit of an abbreviation for target_tok."""
    ls = len(short_tok)
    if ls < 3 or ls > 7:
        return False
    abbrs = EXP_TO_ABBREVS.get(target_tok)
    if not abbrs:
        return False
    for ab in abbrs:
        if abs(ls - len(ab)) <= 1 and bounded_damerau_lev(short_tok, ab, 1) <= 1:
            return True
    return False


def extract_stage1_features(
    recs_a: List[CleanedRecord],
    recs_b: List[CleanedRecord],
    cands: List[Tuple[int, int]],
    stats: CorpusStats,
) -> Tuple[List[Tuple[int, int]], List[Tuple[float, ...]]]:
    """Compute 39 Stage-1 relational features, fast-pruning zero-signal pairs."""
    idf_get = stats.token_idf.get
    ref_linked = stats.ref_is_linked

    a_tset = [frozenset(r.core_tokens) for r in recs_a]
    b_tset = [frozenset(r.core_tokens) for r in recs_b]
    a_idf_sum = [sum(idf_get(t, 1.0) for t in ts) for ts in a_tset]
    b_idf_sum = [sum(idf_get(t, 1.0) for t in ts) for ts in b_tset]
    a_bg = [
        frozenset(r.core_spaceless[i:i + 2] for i in range(len(r.core_spaceless) - 1))
        if len(r.core_spaceless) >= 2 else frozenset()
        for r in recs_a
    ]
    b_bg = [
        frozenset(r.core_spaceless[i:i + 2] for i in range(len(r.core_spaceless) - 1))
        if len(r.core_spaceless) >= 2 else frozenset()
        for r in recs_b
    ]

    addr_freq = Counter(r.clean_addr for r in recs_a if r.clean_addr)
    addr_freq.update(r.clean_addr for r in recs_b if r.clean_addr)

    name_freq = Counter(r.core_name for r in recs_a if r.core_name)
    name_freq.update(r.core_name for r in recs_b if r.core_name)

    date_freq_b: Counter = Counter()
    for r in recs_b:
        if r.year is not None and r.md_options:
            y = r.year
            jb = r.inf_jur
            for mo, da in r.md_options:
                date_freq_b[(jb, y, mo, da)] += 1

    kept_cands: List[Tuple[int, int]] = []
    feats: List[Tuple[float, ...]] = []
    append_cand = kept_cands.append
    append_feat = feats.append

    for ai, bi in cands:
        ra = recs_a[ai]
        rb = recs_b[bi]

        # 1. Verified registry_ref
        if ref_linked and ra.ref_digits and rb.ref_digits:
            f_ref = 1.0 if ra.ref_digits == rb.ref_digits else -1.0
        else:
            f_ref = 0.0

        # 2. Address & Date
        if ra.clean_addr and rb.clean_addr:
            if ra.clean_addr == rb.clean_addr:
                f_addr = 1.0
                f_addr_rarity = 1.0 / max(1, addr_freq[ra.clean_addr] - 1)
            else:
                f_addr = -1.0
                f_addr_rarity = 0.0
        else:
            f_addr = 0.0
            f_addr_rarity = 0.0

        f_date_exact = 0.0
        f_date_year = 0.0
        f_date_mismatch = 0.0
        f_date_uniqueness = 0.0
        if ra.year is not None and rb.year is not None:
            if ra.year == rb.year:
                if ra.md_options and rb.md_options:
                    ov = ra.md_options & rb.md_options
                    if ov:
                        f_date_exact = 1.0
                        f_date_year = 1.0
                        mo, da = next(iter(ov))
                        df = date_freq_b.get((rb.inf_jur, rb.year, mo, da), 1)
                        f_date_uniqueness = 1.0 / max(1, df)
                    else:
                        f_date_mismatch = 1.0
                else:
                    f_date_year = 1.0
            else:
                f_date_mismatch = 1.0

        # 3. Name fast-path & zero-signal pre-filter
        na = ra.core_name
        nb = rb.core_name
        has_na = bool(na)
        has_nb = bool(nb)
        f_both_name = 1.0 if (has_na and has_nb) else 0.0
        f_one_empty_name = 1.0 if (has_na != has_nb) else 0.0

        if has_na and has_nb:
            f_exact_core = 1.0 if na == nb else 0.0
            spa, spb = ra.core_spaceless, rb.core_spaceless
            f_exact_sp = 1.0 if (f_exact_core or spa == spb) else 0.0

            if f_exact_sp:
                f_exact_full = 1.0 if ra.canonical_full == rb.canonical_full else 0.0
                f_prefix_trunc = 1.0
                f_clean_trunc = 0.0
                f_prefix_len_ratio = 1.0
                t0a = ra.core_tokens[0]
                t0b = rb.core_tokens[0]
                f_t0_exact = 1.0 if t0a == t0b else 0.0
                f_t0_dist = 0.0 if f_t0_exact else 1.0
                f_t0_sim = 1.0
                f_t0_idf = idf_get(t0a, 5.0)
                f_first_char_match = 1.0
                f_t0_pure_first_sub = 0.0
                f_sp_dice = 1.0
                f_sp_ed_sim = 1.0
                f_idf_jaccard = 1.0
                f_idf_contain = 1.0
                f_rest_match_ratio = 1.0 if len(ra.core_tokens) > 1 else 0.5
                f_rest_conflict_cnt = 0.0
                f_sp_head_match = 1.0
            else:
                bga, bgb = a_bg[ai], b_bg[bi]
                denom = len(bga) + len(bgb)
                f_sp_dice = (2.0 * len(bga & bgb) / denom) if denom else 0.0

                t0a = ra.core_tokens[0]
                t0b = rb.core_tokens[0]
                f_t0_exact = 1.0 if t0a == t0b else 0.0

                if (
                    f_ref <= 0.0
                    and f_addr <= 0.0
                    and f_date_exact == 0.0
                    and f_t0_exact == 0.0
                    and f_sp_dice < 0.35
                ):
                    continue

                f_exact_full = 1.0 if ra.canonical_full == rb.canonical_full else 0.0
                f_sp_head_match = 1.0 if (len(spa) >= 6 and len(spb) >= 6 and spa[:6] == spb[:6]) else 0.0

                fa, fb = ra.canonical_full, rb.canonical_full
                if len(fa) <= len(fb):
                    sh, lg, sh_lf = fa, fb, ra.legal_form
                else:
                    sh, lg, sh_lf = fb, fa, rb.legal_form
                if len(sh) >= 6 and lg.startswith(sh):
                    f_prefix_trunc = 1.0
                    f_prefix_len_ratio = len(sh) / len(lg)
                    f_clean_trunc = 1.0 if (not sh_lf and len(sh) >= 7) else 0.0
                else:
                    shs, lgs, sh_lf2 = (spa, spb, ra.legal_form) if len(spa) <= len(spb) else (spb, spa, rb.legal_form)
                    if len(shs) >= 6 and lgs.startswith(shs):
                        f_prefix_trunc = 1.0
                        f_prefix_len_ratio = len(shs) / len(lgs)
                        f_clean_trunc = 1.0 if (not sh_lf2 and len(shs) >= 7) else 0.0
                    else:
                        f_prefix_trunc = 0.0
                        f_prefix_len_ratio = 0.0
                        f_clean_trunc = 0.0

                f_first_char_match = 1.0 if t0a[0] == t0b[0] else 0.0
                if f_t0_exact:
                    f_t0_dist = 0.0
                    f_t0_sim = 1.0
                    f_t0_idf = idf_get(t0a, 5.0)
                    f_t0_pure_first_sub = 0.0
                else:
                    f_t0_pure_first_sub = 1.0 if (
                        t0a[0] != t0b[0] and len(t0a) == len(t0b) and t0a[1:] == t0b[1:]
                    ) else 0.0
                    if abs(len(t0a) - len(t0b)) <= 2 and (t0a[0] == t0b[0] or t0a[-1] == t0b[-1]):
                        d0 = bounded_damerau_lev(t0a, t0b, 2)
                    else:
                        d0 = 3
                    f_t0_dist = float(d0)
                    if d0 <= 2:
                        ml = len(t0a) if len(t0a) >= len(t0b) else len(t0b)
                        f_t0_sim = 1.0 - d0 / ml
                        f_t0_idf = min(idf_get(t0a, 5.0), idf_get(t0b, 5.0))
                    else:
                        f_t0_sim = 0.0
                        f_t0_idf = 0.0

                if f_sp_dice >= 0.70 and abs(len(spa) - len(spb)) <= 3:
                    ed = bounded_damerau_lev(spa, spb, 3)
                    ml = len(spa) if len(spa) >= len(spb) else len(spb)
                    f_sp_ed_sim = (1.0 - ed / ml) if ed <= 3 else f_sp_dice * 0.85
                else:
                    f_sp_ed_sim = f_sp_dice * 0.85

                tsa, tsb = a_tset[ai], b_tset[bi]
                inter = tsa & tsb
                if inter:
                    inter_idf = sum(idf_get(t, 1.0) for t in inter)
                    sa_idf = a_idf_sum[ai]
                    sb_idf = b_idf_sum[bi]
                    union_idf = sa_idf + sb_idf - inter_idf
                    f_idf_jaccard = inter_idf / union_idf if union_idf > 0 else 0.0
                    min_idf = sa_idf if sa_idf < sb_idf else sb_idf
                    f_idf_contain = inter_idf / min_idf if min_idf > 0 else 0.0
                else:
                    f_idf_jaccard = 0.0
                    f_idf_contain = 0.0

                rest_a = ra.core_tokens[1:]
                rest_b = rb.core_tokens[1:]
                if rest_a and rest_b and (f_t0_dist <= 2.0 or f_sp_dice >= 0.40):
                    used_b = [False] * len(rest_b)
                    matched = 0
                    for ta in rest_a:
                        lta = len(ta)
                        for j, tb in enumerate(rest_b):
                            if used_b[j]:
                                continue
                            if ta == tb:
                                used_b[j] = True
                                matched += 1
                                break
                            ltb = len(tb)
                            if (lta >= 3 and tb.startswith(ta)) or (ltb >= 3 and ta.startswith(tb)):
                                used_b[j] = True
                                matched += 1
                                break
                            if _fuzzy_abbrev_match(ta, tb) or _fuzzy_abbrev_match(tb, ta):
                                used_b[j] = True
                                matched += 1
                                break
                            max_d = 2 if (lta >= 6 and ltb >= 6) else 1
                            if lta >= 4 and ltb >= 4 and abs(lta - ltb) <= max_d and (ta[0] == tb[0] or ta[-1] == tb[-1]):
                                if bounded_damerau_lev(ta, tb, max_d) <= max_d:
                                    used_b[j] = True
                                    matched += 1
                                    break
                    max_rest = len(rest_a) if len(rest_a) >= len(rest_b) else len(rest_b)
                    f_rest_match_ratio = matched / max_rest
                    if f_prefix_trunc == 0.0:
                        f_rest_conflict_cnt = float((len(rest_a) - matched) + (len(rest_b) - matched))
                    else:
                        f_rest_conflict_cnt = 0.0
                else:
                    f_rest_match_ratio = 0.0
                    f_rest_conflict_cnt = float(len(rest_a) + len(rest_b)) if f_prefix_trunc == 0.0 else 0.0

            f_and_co_diff = 1.0 if ra.has_and_co != rb.has_and_co else 0.0
            f_and_sons_diff = 1.0 if ra.has_and_sons != rb.has_and_sons else 0.0
            f_name_mult = float(min(10, name_freq[na] + name_freq[nb]))
        else:
            if f_ref <= 0.0 and f_addr <= 0.0 and f_date_exact == 0.0:
                continue
            f_exact_core = f_exact_sp = f_exact_full = 0.0
            f_prefix_trunc = f_clean_trunc = f_prefix_len_ratio = 0.0
            f_t0_exact = 0.0
            f_t0_dist = 3.0
            f_t0_sim = f_t0_idf = 0.0
            f_first_char_match = f_t0_pure_first_sub = 0.0
            f_sp_dice = f_sp_ed_sim = 0.0
            f_idf_jaccard = f_idf_contain = f_rest_match_ratio = 0.0
            f_rest_conflict_cnt = 0.0
            f_and_co_diff = f_and_sons_diff = 0.0
            f_name_mult = 0.0
            f_sp_head_match = 0.0

        f_legal = (1.0 if ra.legal_form == rb.legal_form else -1.0) if (ra.legal_form and rb.legal_form) else 0.0
        f_raw_jur = (1.0 if ra.raw_jur == rb.raw_jur else -1.0) if (ra.raw_jur and rb.raw_jur) else 0.0
        f_inf_jur = (1.0 if ra.inf_jur == rb.inf_jur else -1.0) if (ra.inf_jur and rb.inf_jur) else 0.0
        f_city = (1.0 if ra.clean_city == rb.clean_city else -1.0) if (ra.clean_city and rb.clean_city) else 0.0

        f_addr_and_date = 1.0 if (f_addr == 1.0 and f_date_year == 1.0) else 0.0
        f_addr_and_legal = 1.0 if (f_addr == 1.0 and f_legal == 1.0) else 0.0
        f_date_city_legal = 1.0 if (f_date_exact == 1.0 and f_city == 1.0 and f_legal != -1.0 and f_addr != -1.0) else 0.0
        f_meta_agree = (
            (1.0 if f_inf_jur == 1.0 else 0.0)
            + (1.0 if f_city == 1.0 else 0.0)
            + (1.0 if f_addr == 1.0 else 0.0)
            + (1.0 if f_date_year == 1.0 else 0.0)
            + (1.0 if f_date_exact == 1.0 else 0.0)
            + (1.0 if f_ref == 1.0 else 0.0)
        )

        append_cand((ai, bi))
        append_feat((
            f_ref,                 # 0
            f_both_name,           # 1
            f_one_empty_name,      # 2
            f_exact_core,          # 3
            f_exact_sp,            # 4
            f_exact_full,          # 5
            f_prefix_trunc,        # 6
            f_clean_trunc,         # 7
            f_prefix_len_ratio,    # 8
            f_t0_exact,            # 9
            f_t0_dist,             # 10
            f_t0_sim,              # 11
            f_t0_idf,              # 12
            f_first_char_match,    # 13
            f_t0_pure_first_sub,   # 14
            f_sp_dice,             # 15
            f_sp_ed_sim,           # 16
            f_idf_jaccard,         # 17
            f_idf_contain,         # 18
            f_rest_match_ratio,    # 19
            f_rest_conflict_cnt,   # 20
            f_and_co_diff,         # 21
            f_and_sons_diff,       # 22
            f_legal,               # 23
            f_raw_jur,             # 24
            f_inf_jur,             # 25
            f_city,                # 26
            f_addr,                # 27
            f_addr_rarity,         # 28
            f_date_exact,          # 29
            f_date_year,           # 30
            f_date_mismatch,       # 31
            f_date_uniqueness,     # 32
            f_name_mult,           # 33
            f_addr_and_date,       # 34
            f_addr_and_legal,      # 35
            f_date_city_legal,     # 36
            f_meta_agree,          # 37
            f_sp_head_match,       # 38
        ))

    return kept_cands, feats


def build_stage2_graph_features(
    cands: List[Tuple[int, int]],
    s1_feats: Sequence[Tuple[float, ...]],
    s1_probs: Sequence[float],
) -> List[Tuple[float, ...]]:
    """Compute 10 unsupervised graph/competition features over all candidates."""
    a_max: Dict[int, float] = defaultdict(float)
    b_max: Dict[int, float] = defaultdict(float)
    a_cnt_hi: Dict[int, int] = defaultdict(int)
    b_cnt_hi: Dict[int, int] = defaultdict(int)
    a_exact_max_meta: Dict[int, float] = defaultdict(lambda: -1.0)
    b_exact_max_meta: Dict[int, float] = defaultdict(lambda: -1.0)
    a_has_ref = set()
    b_has_ref = set()

    for (ai, bi), fv, p in zip(cands, s1_feats, s1_probs):
        if p > a_max[ai]:
            a_max[ai] = p
        if p > b_max[bi]:
            b_max[bi] = p
        if p >= 0.5:
            a_cnt_hi[ai] += 1
            b_cnt_hi[bi] += 1
        if fv[4] > 0.5:
            m = fv[37]
            if m > a_exact_max_meta[ai]:
                a_exact_max_meta[ai] = m
            if m > b_exact_max_meta[bi]:
                b_exact_max_meta[bi] = m
        if fv[0] > 0.5:
            a_has_ref.add(ai)
            b_has_ref.add(bi)

    out: List[Tuple[float, ...]] = []
    append = out.append
    for (ai, bi), fv, p in zip(cands, s1_feats, s1_probs):
        am = a_max[ai]
        bm = b_max[bi]
        ex = fv[4] > 0.5
        meta = fv[37]
        aem = a_exact_max_meta[ai]
        bem = b_exact_max_meta[bi]

        weak_rival = 1.0 if ((not ex) and p < 0.70 and (aem >= 0.0 or bem >= 0.0)) else 0.0
        better_meta_exact = 1.0 if ((aem > meta) or (bem > meta)) else 0.0
        other_ref = 1.0 if ((fv[0] <= 0.5) and (ai in a_has_ref or bi in b_has_ref)) else 0.0

        append(fv + (
            p,
            am,
            p - am,
            bm,
            p - bm,
            float(a_cnt_hi[ai]),
            float(b_cnt_hi[bi]),
            weak_rival,
            better_meta_exact,
            other_ref,
        ))
    return out


def apply_high_precision_rules(
    s1_feats: Sequence[Tuple[float, ...]],
    s2_probs: List[float],
) -> List[float]:
    """Domain-general high-precision guardrails."""
    out: List[float] = []
    append = out.append
    for fv, p in zip(s1_feats, s2_probs):
        if fv[0] > 0.5:
            # Verified linked registry_ref exact match
            append(max(p, 0.999))
        elif fv[27] > 0.5 and fv[30] > 0.5 and fv[31] == 0.0 and fv[23] != -1.0:
            # Exact street address + compatible incorporation year + no legal-form conflict
            append(max(p, 0.95))
        elif fv[27] < -0.5 and fv[23] < -0.5 and fv[4] == 0.0:
            # Contradicting street address + contradicting legal form + non-exact name
            append(min(p, 0.05))
        else:
            append(p)
    return out