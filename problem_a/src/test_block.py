"""Verification suite for Step 2 (src/block.py)."""
import csv
import time
from clean import load_and_clean_registers
from block import generate_candidates


def main():
    t0 = time.perf_counter()
    recs_a, recs_b, stats = load_and_clean_registers("register_a.csv", "register_b.csv")
    t_clean = time.perf_counter() - t0

    t1 = time.perf_counter()
    cands = generate_candidates(recs_a, recs_b, stats)
    t_block = time.perf_counter() - t1

    a_id_to_idx = {r.record_id: r.idx for r in recs_a}
    b_id_to_idx = {r.record_id: r.idx for r in recs_b}
    sampled_a_idx = set()
    true_pairs = set()

    with open("sample_key.csv", "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            aid = row["a_record_id"].strip()
            bid = row["b_record_id"].strip()
            sampled_a_idx.add(a_id_to_idx[aid])
            if bid:
                true_pairs.add((a_id_to_idx[aid], b_id_to_idx[bid]))

    cand_set = set(cands)
    sampled_cands = [p for p in cands if p[0] in sampled_a_idx]
    hits = true_pairs & cand_set
    missed = true_pairs - cand_set

    recoverable_missed = 0
    for ai, bi in missed:
        ra, rb = recs_a[ai], recs_b[bi]
        t0a = ra.core_tokens[0] if ra.core_tokens else ""
        t0b = rb.core_tokens[0] if rb.core_tokens else ""
        same_addr = bool(ra.clean_addr and ra.clean_addr == rb.clean_addr)
        same_ref = bool(ra.ref_digits and ra.ref_digits == rb.ref_digits)
        both_full_date = bool(
            ra.year is not None and ra.year == rb.year and ra.md_options and rb.md_options
        )
        similar_t0 = bool(t0a and t0b and t0a[:3] == t0b[:3])
        if same_addr or same_ref or both_full_date or similar_t0:
            recoverable_missed += 1

    print("=" * 64)
    print("STEP 2 VERIFICATION REPORT (BLOCKING)")
    print("=" * 64)
    print(f"[1] Clean time   : {t_clean:.2f}s")
    print(f"[2] Block time   : {t_block:.2f}s  (Combined: {t_clean + t_block:.2f}s / 90s budget)")
    print(f"[3] Total pairs  : {len(cands):,}  ({len(cands)/2.5e9*100:.5f}% of 2.5B)")
    print(f"[4] Sampled A    : {len(sampled_cands):,} candidates across 2,500 A rows ({len(sampled_cands)/2500:.2f}/row)")
    print(f"[5] BLOCK RECALL : {len(hits)} / {len(true_pairs)} ({len(hits)/len(true_pairs)*100:.2f}%)")
    print(f"[6] Missed total : {len(missed)}  (of which potentially recoverable: {recoverable_missed})")


if __name__ == "__main__":
    main()