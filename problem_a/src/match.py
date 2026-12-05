#!/usr/bin/env python3
"""Step 4: Production CLI Entry Point for Problem A (The Reconciler).

Pure Python 3 standard library only — zero external dependencies, offline-ready.

Usage:
    python3 src/match.py <register_a.csv> <register_b.csv> <matches.csv>
"""
from __future__ import annotations

import os
import sys
import time

# Allow running from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from clean import load_and_clean_registers
from block import generate_candidates
from features import (
    extract_stage1_features,
    build_stage2_graph_features,
    apply_high_precision_rules,
)
from model_scorer import THRESHOLD, score_stage1, score_stage2


def reconcile(path_a: str, path_b: str, output_path: str, verbose: bool = True) -> int:
    t0 = time.perf_counter()

    # Step 1: Clean, repair swaps, infer geography, calibrate IDF & registry_ref probe
    recs_a, recs_b, stats = load_and_clean_registers(path_a, path_b)
    t_clean = time.perf_counter() - t0

    # Step 2: Jurisdiction-partitioned multi-index blocking + contradiction pruning
    t1 = time.perf_counter()
    cands = generate_candidates(recs_a, recs_b, stats)
    t_block = time.perf_counter() - t1

    # Step 3a: Pairwise feature extraction + zero-signal pre-filter
    t2 = time.perf_counter()
    kept_cands, s1_feats = extract_stage1_features(recs_a, recs_b, cands, stats)
    t_feat = time.perf_counter() - t2

    # Step 3b: Stage-1 pure-Python GBDT scoring
    t3 = time.perf_counter()
    p1_probs = score_stage1(s1_feats)
    t_s1 = time.perf_counter() - t3

    # Step 3c: Full-graph competition features + Stage-2 GBDT reranking
    t4 = time.perf_counter()
    s2_feats = build_stage2_graph_features(kept_cands, s1_feats, p1_probs)

    # Fast active filter for Stage 2: skip pairs with p1 < 0.005 and no metadata anchor
    active_idx = [
        i
        for i, (fv, p1) in enumerate(zip(s1_feats, p1_probs))
        if p1 >= 0.005 or fv[0] > 0.5 or fv[27] > 0.5 or fv[29] > 0.5
    ]
    active_s2_feats = [s2_feats[i] for i in active_idx]
    p2_active = score_stage2(active_s2_feats)

    p2_probs = [0.0] * len(s1_feats)
    for idx_i, pv in zip(active_idx, p2_active):
        p2_probs[idx_i] = pv

    final_probs = apply_high_precision_rules(s1_feats, p2_probs)
    t_s2 = time.perf_counter() - t4

    # Step 4: Write matches.csv (two columns, NO header, unique pairs, UTF-8)
    t5 = time.perf_counter()
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    match_count = 0
    lines = []
    append_line = lines.append
    for (ai, bi), prob in zip(kept_cands, final_probs):
        if prob >= THRESHOLD:
            append_line(f"{recs_a[ai].record_id},{recs_b[bi].record_id}\n")
            match_count += 1

    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    t_write = time.perf_counter() - t5

    total = time.perf_counter() - t0
    if verbose:
        print(
            f"[Reconciler] Done in {total:.2f}s "
            f"(clean={t_clean:.2f}s, block={t_block:.2f}s, feat={t_feat:.2f}s, "
            f"s1={t_s1:.2f}s, s2={t_s2:.2f}s, write={t_write:.2f}s) | "
            f"ref_linked={stats.ref_is_linked} | "
            f"candidates={len(kept_cands):,} | matches={match_count:,}",
            file=sys.stderr,
        )
    return match_count


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "Usage: python3 src/match.py <register_a.csv> <register_b.csv> <matches.csv>",
            file=sys.stderr,
        )
        return 2
    reconcile(sys.argv[1], sys.argv[2], sys.argv[3], verbose=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())