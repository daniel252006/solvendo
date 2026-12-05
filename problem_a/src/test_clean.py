"""Verification suite for Step 1 (src/clean.py)."""
import csv
import time
from clean import load_and_clean_registers


def main():
    t0 = time.perf_counter()
    recs_a, recs_b, stats = load_and_clean_registers("register_a.csv", "register_b.csv")
    elapsed = time.perf_counter() - t0

    a_by_id = {r.record_id: r for r in recs_a}
    b_by_id = {r.record_id: r for r in recs_b}

    pos_pairs = []
    with open("sample_key.csv", "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["b_record_id"].strip():
                pos_pairs.append((row["a_record_id"].strip(), row["b_record_id"].strip()))

    print("=" * 64)
    print("STEP 1 VERIFICATION REPORT")
    print("=" * 64)
    print(f"[1] Runtime (100,000 rows + calibration + IDF): {elapsed:.2f}s")

    city_with_digits = sum(any(c.isdigit() for c in r.clean_city) for r in recs_a + recs_b)
    addr_no_digits = sum(
        bool(r.clean_addr) and not any(c.isdigit() for c in r.clean_addr)
        for r in recs_a + recs_b
    )
    print(f"[2] Swap repair: clean_city w/ digits = {city_with_digits} | clean_addr w/o digits = {addr_no_digits}")

    date_both = date_yr_ok = date_full_both = date_full_ok = 0
    for aid, bid in pos_pairs:
        ra, rb = a_by_id[aid], b_by_id[bid]
        if ra.year is not None and rb.year is not None:
            date_both += 1
            if ra.year == rb.year:
                date_yr_ok += 1
                if ra.md_options and rb.md_options:
                    date_full_both += 1
                    if ra.md_options & rb.md_options:
                        date_full_ok += 1
    print(
        f"[3] Dates on true matches: year = {date_yr_ok}/{date_both} "
        f"({date_yr_ok/date_both*100:.2f}%) | full = {date_full_ok}/{date_full_both} "
        f"({date_full_ok/date_full_both*100:.2f}%)"
    )

    raw_cov = sum(bool(r.raw_jur) for r in recs_a + recs_b) / (len(recs_a) + len(recs_b)) * 100
    inf_cov = sum(bool(r.inf_jur) for r in recs_a + recs_b) / (len(recs_a) + len(recs_b)) * 100
    j_both = j_ok = 0
    for aid, bid in pos_pairs:
        ra, rb = a_by_id[aid], b_by_id[bid]
        if ra.inf_jur and rb.inf_jur:
            j_both += 1
            if ra.inf_jur == rb.inf_jur:
                j_ok += 1
    print(f"[4] Jurisdiction: coverage {raw_cov:.2f}% -> {inf_cov:.2f}% | true-match agreement = {j_ok}/{j_both} ({j_ok/j_both*100:.2f}%)")

    raw_c_both = raw_c_ok = cln_c_both = cln_c_ok = 0
    for aid, bid in pos_pairs:
        ra, rb = a_by_id[aid], b_by_id[bid]
        if ra.raw_city and rb.raw_city:
            raw_c_both += 1
            if ra.raw_city.lower() == rb.raw_city.lower():
                raw_c_ok += 1
        if ra.clean_city and rb.clean_city:
            cln_c_both += 1
            if ra.clean_city == rb.clean_city:
                cln_c_ok += 1
    print(
        f"[5] City match on true matches: raw {raw_c_ok}/{raw_c_both} ({raw_c_ok/raw_c_both*100:.2f}%) "
        f"-> clean {cln_c_ok}/{cln_c_both} ({cln_c_ok/cln_c_both*100:.2f}%)"
    )

    raw_exact = core_exact = spaceless_exact = 0
    for aid, bid in pos_pairs:
        ra, rb = a_by_id[aid], b_by_id[bid]
        if ra.raw_name and rb.raw_name and ra.raw_name == rb.raw_name:
            raw_exact += 1
        if ra.core_name and rb.core_name and ra.core_name == rb.core_name:
            core_exact += 1
        if ra.core_spaceless and rb.core_spaceless and ra.core_spaceless == rb.core_spaceless:
            spaceless_exact += 1
    n = len(pos_pairs)
    print(f"[6] Exact name matches on {n} true pairs:")
    print(f"    Raw name exact      : {raw_exact:4d} ({raw_exact/n*100:.2f}%)")
    print(f"    Core name exact     : {core_exact:4d} ({core_exact/n*100:.2f}%)")
    print(f"    Core spaceless exact: {spaceless_exact:4d} ({spaceless_exact/n*100:.2f}%)")
    print(f"\n[Extra] registry_ref probe: linked={stats.ref_is_linked} (agreement={stats.ref_link_agreement*100:.2f}% on N={stats.ref_link_sample_size})")


if __name__ == "__main__":
    main()