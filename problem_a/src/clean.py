"""Step 1: Schema Repair, Unsupervised Calibration, and Multi-View Normalization.

Pure Python 3 standard library implementation (zero external dependencies)
so it runs identically on any clean, offline Linux machine.
"""
from __future__ import annotations

import csv
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants & Precompiled Regexes
# ---------------------------------------------------------------------------

SENTINELS = frozenset({
    "", "-", "--", "n/a", "na", "null", "none", "unknown", "nil", "?",
    "0000-00-00", "00/00/0000",
})

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Precompiled regexes for dates
RE_YEAR_ONLY = re.compile(r"^(\d{4})$")
RE_YMD = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
RE_SLASH = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
RE_DOT = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$")
RE_DMY_TEXT = re.compile(r"^(\d{1,2})\s+([a-z]{3,9})\.?,?\s+(\d{4})$")
RE_MDY_TEXT = re.compile(r"^([a-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})$")

# Precompiled regexes for text normalization
RE_OS_ABBREV = re.compile(r"(?<![a-z0-9])o\s*/\s*s(?![a-z0-9])")
RE_DOTTED_ACRONYM = re.compile(r"(?<![a-z0-9])([a-z](?:\s*\.\s*[a-z]){1,4})\.?(?![a-z0-9])")
RE_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
RE_REF_PREFIX = re.compile(r"^[A-Za-z]+")
RE_HAS_DIGIT = re.compile(r"\d")

# Business word abbreviation expansions (applied token-wise)
WORD_EXPANSIONS: Dict[str, str] = {
    "intl": "international",
    "int": "international",
    "bros": "brothers",
    "bro": "brothers",
    "infra": "infrastructure",
    "elec": "electronics",
    "elect": "electronics",
    "pharma": "pharmaceuticals",
    "pharm": "pharmaceuticals",
    "tech": "technologies",
    "techn": "technologies",
    "ent": "enterprises",
    "entp": "enterprises",
    "engg": "engineering",
    "eng": "engineering",
    "chem": "chemicals",
    "inds": "industries",
    "ind": "industries",
    "mfg": "manufacturing",
    "svcs": "services",
    "svc": "services",
    "mgmt": "management",
    "solns": "solutions",
    "natl": "national",
    "grp": "group",
    "hldgs": "holdings",
    "assoc": "associates",
    "telecom": "telecommunications",
    "sys": "systems",
    "log": "logistics",
}

# Spaced single-letter legal acronyms at end of token list -> merged token
SPACED_ACRONYMS: Dict[Tuple[str, ...], str] = {
    ("s", "a", "r", "l"): "sarl",
    ("g", "m", "b", "h"): "gmbh",
    ("p", "l", "c"): "plc",
    ("l", "l", "c"): "llc",
    ("l", "l", "p"): "llp",
    ("f", "z", "e"): "fze",
    ("f", "z", "c", "o"): "fzco",
    ("s", "r", "l"): "srl",
    ("s", "p", "a"): "spa",
    ("b", "v"): "bv",
    ("n", "v"): "nv",
    ("s", "a"): "sa",
    ("a", "g"): "ag",
    ("k", "k"): "kk",
}

# Trailing legal suffixes (ordered longest-first) -> canonical legal_form bucket
LEGAL_SUFFIXES: List[Tuple[Tuple[str, ...], str]] = [
    (("private", "limited"), "PVT_LTD"),
    (("private", "ltd"), "PVT_LTD"),
    (("pvt", "limited"), "PVT_LTD"),
    (("pvt", "ltd"), "PVT_LTD"),
    (("p", "limited"), "PVT_LTD"),
    (("p", "ltd"), "PVT_LTD"),
    (("pte", "limited"), "PTE_LTD"),
    (("pte", "ltd"), "PTE_LTD"),
    (("pet", "limited"), "PTE_LTD"),
    (("pet", "ltd"), "PTE_LTD"),
    (("pt", "ltd"), "PTE_LTD"),
    (("pty", "limited"), "PTY_LTD"),
    (("pty", "ltd"), "PTY_LTD"),
    (("kabushiki", "kaisha"), "KK"),
    (("kabushik", "kaisha"), "KK"),
    (("co", "limited"), "CO_LTD"),
    (("co", "ltd"), "CO_LTD"),
    (("company", "limited"), "CO_LTD"),
    (("public", "limited", "company"), "PLC"),
    (("aktiengesellschaft",), "AG"),
    (("incorporated",), "INC"),
    (("corporation",), "CORP"),
    (("limited",), "LTD"),
    (("ltd",), "LTD"),
    (("inc",), "INC"),
    (("corp",), "CORP"),
    (("llc",), "LLC"),
    (("llp",), "LLP"),
    (("plc",), "PLC"),
    (("gmbh",), "GMBH"),
    (("ag",), "AG"),
    (("sarl",), "SARL"),
    (("sa",), "SA"),
    (("bv",), "BV"),
    (("nv",), "NV"),
    (("kk",), "KK"),
    (("ltda",), "LTDA"),
    (("fze",), "FZE"),
    (("fzco",), "FZCO"),
    (("srl",), "SRL"),
    (("spa",), "SPA"),
    (("oy",), "OY"),
    (("ab",), "AB"),
]

SUFFIX_BY_LEN: Dict[int, Dict[Tuple[str, ...], str]] = defaultdict(dict)
for _toks, _bucket in LEGAL_SUFFIXES:
    SUFFIX_BY_LEN[len(_toks)][_toks] = _bucket

EMPTY_MD: FrozenSet[Tuple[int, int]] = frozenset()


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CleanedRecord:
    idx: int
    record_id: str
    raw_name: str
    canonical_full: str
    core_name: str
    core_tokens: Tuple[str, ...]
    core_spaceless: str
    legal_form: str
    has_and_co: bool
    has_and_sons: bool
    raw_jur: str
    inf_jur: str
    raw_city: str
    clean_city: str
    clean_addr: str
    addr_num: str
    year: Optional[int]
    md_options: FrozenSet[Tuple[int, int]]
    ref_digits: str


@dataclass
class CorpusStats:
    city_to_jur: Dict[str, str]
    city_abbr_map: Dict[Tuple[str, str], str]
    global_abbr_map: Dict[str, str]
    token_idf: Dict[str, float]
    ref_is_linked: bool
    ref_link_agreement: float
    ref_link_sample_size: int


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def sanitize_text(s: str) -> str:
    """Normalize unicode accents to ASCII, collapse spaces, filter sentinels."""
    if not s:
        return ""
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = " ".join(s.split())
    if not s or s.lower() in SENTINELS:
        return ""
    return s


def repair_city_address(raw_city: str, raw_addr: str) -> Tuple[str, str, str]:
    """Repair swapped city/address_line columns and recover city from address."""
    city = sanitize_text(raw_city) if raw_city else ""
    addr = sanitize_text(raw_addr) if raw_addr else ""

    if not city and not addr:
        return "", "", ""

    city_dig = bool(RE_HAS_DIGIT.search(city)) if city else False
    addr_dig = bool(RE_HAS_DIGIT.search(addr)) if addr else False

    if city_dig and not addr_dig:
        city, addr = addr, city
    elif not city and addr and not addr_dig:
        city, addr = addr, ""

    if not city and "," in addr:
        tail = addr.rsplit(",", 1)[1].strip()
        if tail and not RE_HAS_DIGIT.search(tail):
            city = tail

    clean_city = city.lower().strip(" ,.") if city else ""
    clean_addr = addr.lower() if addr else ""

    addr_num = ""
    if clean_addr and clean_addr[0].isdigit():
        sp = clean_addr.find(" ")
        if sp > 0 and clean_addr[:sp].isdigit():
            addr_num = clean_addr[:sp]

    return clean_city, clean_addr, addr_num


def _valid_ymd(year: int, month: int, day: int) -> bool:
    if not (1800 <= year <= 2030 and 1 <= month <= 12 and 1 <= day <= 31):
        return False
    if month in (4, 6, 9, 11) and day > 30:
        return False
    if month == 2:
        is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
        if day > (29 if is_leap else 28):
            return False
    return True


def parse_incorporated(raw_date: str) -> Tuple[Optional[int], FrozenSet[Tuple[int, int]]]:
    """Parse incorporation date strictly into (year, possible_(month, day)_set)."""
    if not raw_date:
        return None, EMPTY_MD
    s = sanitize_text(raw_date).lower()
    if not s:
        return None, EMPTY_MD

    if len(s) == 4 and s.isdigit():
        y = int(s)
        return (y, EMPTY_MD) if 1800 <= y <= 2030 else (None, EMPTY_MD)

    if "/" in s:
        m = RE_SLASH.match(s)
        if m:
            n1, n2, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            opts = []
            if _valid_ymd(y, n1, n2):
                opts.append((n1, n2))
            if n1 != n2 and _valid_ymd(y, n2, n1):
                opts.append((n2, n1))
            return (y, frozenset(opts)) if opts else (None, EMPTY_MD)
        m = RE_YMD.match(s)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return (y, frozenset(((mo, d),))) if _valid_ymd(y, mo, d) else (None, EMPTY_MD)
        return None, EMPTY_MD

    if "-" in s:
        m = RE_YMD.match(s)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return (y, frozenset(((mo, d),))) if _valid_ymd(y, mo, d) else (None, EMPTY_MD)
        return None, EMPTY_MD

    if "." in s and s[0].isdigit():
        m = RE_DOT.match(s)
        if m:
            n1, n2, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            opts = []
            if _valid_ymd(y, n1, n2):
                opts.append((n1, n2))
            if n1 != n2 and _valid_ymd(y, n2, n1):
                opts.append((n2, n1))
            return (y, frozenset(opts)) if opts else (None, EMPTY_MD)

    m = RE_DMY_TEXT.match(s)
    if m:
        d, mon_s, y = int(m.group(1)), m.group(2), int(m.group(3))
        mo = MONTHS.get(mon_s)
        if mo and _valid_ymd(y, mo, d):
            return y, frozenset(((mo, d),))
        return None, EMPTY_MD

    m = RE_MDY_TEXT.match(s)
    if m:
        mon_s, d, y = m.group(1), int(m.group(2)), int(m.group(3))
        mo = MONTHS.get(mon_s)
        if mo and _valid_ymd(y, mo, d):
            return y, frozenset(((mo, d),))
        return None, EMPTY_MD

    return None, EMPTY_MD


def _collapse_dotted(match: re.Match) -> str:
    return match.group(1).replace(".", "").replace(" ", "")


def normalize_name(raw_name: str) -> Tuple[str, str, Tuple[str, ...], str, str, bool, bool]:
    """Produce multi-view corporate name representation."""
    if not raw_name:
        return "", "", (), "", "", False, False
    s = sanitize_text(raw_name).lower()
    if not s:
        return "", "", (), "", "", False, False

    if "/" in s:
        s = RE_OS_ABBREV.sub(" overseas ", s)
    if "&" in s:
        s = s.replace("&", " and ")
    if "." in s:
        s = RE_DOTTED_ACRONYM.sub(_collapse_dotted, s)

    if not s.replace(" ", "").isalnum():
        s = RE_NON_ALNUM.sub(" ", s)
    tokens = s.split()
    if not tokens:
        return "", "", (), "", "", False, False

    if len(tokens[-1]) == 1:
        for length in (4, 3, 2):
            if len(tokens) >= length:
                tail = tuple(tokens[-length:])
                merged = SPACED_ACRONYMS.get(tail)
                if merged:
                    tokens = tokens[:-length] + [merged]
                    break

    get_exp = WORD_EXPANSIONS.get
    expanded = [get_exp(t, t) for t in tokens]
    canonical_full = " ".join(expanded)

    legal_form = ""
    core_list = expanded
    n_tok = len(core_list)
    for length in (3, 2, 1):
        if n_tok > length:
            bucket = SUFFIX_BY_LEN[length].get(tuple(core_list[-length:]))
            if bucket:
                legal_form = bucket
                core_list = core_list[:-length]
                break

    core_tokens = tuple(core_list)
    core_name = " ".join(core_tokens)
    core_spaceless = "".join(core_tokens)

    has_and_co = "and co" in core_name
    has_and_sons = "and sons" in core_name

    return (
        canonical_full,
        core_name,
        core_tokens,
        core_spaceless,
        legal_form,
        has_and_co,
        has_and_sons,
    )


def normalize_ref(raw_ref: str) -> str:
    """Strip leading alphabetic prefix from registry_ref to extract numeric core."""
    if not raw_ref:
        return ""
    s = sanitize_text(raw_ref)
    if not s:
        return ""
    return RE_REF_PREFIX.sub("", s)


# ---------------------------------------------------------------------------
# Main Step 1 Pipeline
# ---------------------------------------------------------------------------

def _load_raw_records(csv_path: str) -> List[CleanedRecord]:
    records: List[CleanedRecord] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        col = {name: i for i, name in enumerate(header)}
        i_id = col["record_id"]
        i_name = col["name"]
        i_jur = col["jurisdiction"]
        i_city = col["city"]
        i_addr = col["address_line"]
        i_inc = col["incorporated"]
        i_ref = col["registry_ref"]

        append = records.append
        for idx, row in enumerate(reader):
            record_id = row[i_id].strip()
            raw_name = row[i_name]
            raw_jur = sanitize_text(row[i_jur]).upper() if row[i_jur] else ""
            raw_city = row[i_city]
            raw_addr = row[i_addr]
            raw_inc = row[i_inc]
            raw_ref = row[i_ref]

            clean_city, clean_addr, addr_num = repair_city_address(raw_city, raw_addr)
            year, md_options = parse_incorporated(raw_inc)
            (
                canonical_full,
                core_name,
                core_tokens,
                core_spaceless,
                legal_form,
                has_and_co,
                has_and_sons,
            ) = normalize_name(raw_name)
            ref_digits = normalize_ref(raw_ref)

            append(CleanedRecord(
                idx=idx,
                record_id=record_id,
                raw_name=raw_name,
                canonical_full=canonical_full,
                core_name=core_name,
                core_tokens=core_tokens,
                core_spaceless=core_spaceless,
                legal_form=legal_form,
                has_and_co=has_and_co,
                has_and_sons=has_and_sons,
                raw_jur=raw_jur,
                inf_jur=raw_jur,
                raw_city=raw_city,
                clean_city=clean_city,
                clean_addr=clean_addr,
                addr_num=addr_num,
                year=year,
                md_options=md_options,
                ref_digits=ref_digits,
            ))
    return records


def load_and_clean_registers(
    path_a: str,
    path_b: str,
) -> Tuple[List[CleanedRecord], List[CleanedRecord], CorpusStats]:
    """Run full Step 1 cleaning and unsupervised joint calibration on A and B."""
    recs_a = _load_raw_records(path_a)
    recs_b = _load_raw_records(path_b)
    all_recs = recs_a + recs_b

    # Phase 1.3a: Learn city -> jurisdiction mapping dynamically
    city_jur_counts: Dict[str, Counter] = defaultdict(Counter)
    for r in all_recs:
        if r.clean_city and r.raw_jur:
            city_jur_counts[r.clean_city][r.raw_jur] += 1

    city_to_jur: Dict[str, str] = {}
    for city, counts in city_jur_counts.items():
        total = sum(counts.values())
        top_jur, top_cnt = counts.most_common(1)[0]
        if total >= 3 and (top_cnt / total) >= 0.98:
            city_to_jur[city] = top_jur

    for r in all_recs:
        if not r.inf_jur and r.clean_city:
            r.inf_jur = city_to_jur.get(r.clean_city, "")

    # Phase 1.3b: Learn 3-letter city abbreviation -> full city map
    jur_full_cities: Dict[str, Counter] = defaultdict(Counter)
    jur_short_cities: Dict[str, Counter] = defaultdict(Counter)
    global_full_cities: Counter = Counter()

    for r in all_recs:
        c = r.clean_city
        if not c:
            continue
        lc = len(c)
        if lc > 3:
            global_full_cities[c] += 1
            if r.inf_jur:
                jur_full_cities[r.inf_jur][c] += 1
        elif lc == 3 and r.inf_jur:
            jur_short_cities[r.inf_jur][c] += 1

    city_abbr_map: Dict[Tuple[str, str], str] = {}
    for jur, short_counts in jur_short_cities.items():
        full_cands = [c for c, cnt in jur_full_cities[jur].items() if cnt >= 5]
        for abbr in short_counts:
            matches = [fc for fc in full_cands if fc.startswith(abbr)]
            if len(matches) == 1:
                city_abbr_map[(jur, abbr)] = matches[0]

    global_abbr_map: Dict[str, str] = {}
    all_global_full = [c for c, cnt in global_full_cities.items() if cnt >= 10]
    all_short = {r.clean_city for r in all_recs if len(r.clean_city) == 3}
    for abbr in all_short:
        matches = [fc for fc in all_global_full if fc.startswith(abbr)]
        if len(matches) == 1:
            global_abbr_map[abbr] = matches[0]

    for r in all_recs:
        if len(r.clean_city) == 3:
            if r.inf_jur and (r.inf_jur, r.clean_city) in city_abbr_map:
                r.clean_city = city_abbr_map[(r.inf_jur, r.clean_city)]
            elif r.clean_city in global_abbr_map:
                r.clean_city = global_abbr_map[r.clean_city]
                if not r.inf_jur:
                    r.inf_jur = city_to_jur.get(r.clean_city, "")

    # Phase 1.6: Runtime self-verification for registry_ref linkage
    b_by_ref: Dict[str, List[CleanedRecord]] = defaultdict(list)
    for r in recs_b:
        if r.ref_digits:
            b_by_ref[r.ref_digits].append(r)

    testable = 0
    agreements = 0
    for ra in recs_a:
        if not ra.ref_digits:
            continue
        for rb in b_by_ref.get(ra.ref_digits, ()):
            if ra.inf_jur and rb.inf_jur:
                testable += 1
                if ra.inf_jur == rb.inf_jur:
                    agreements += 1
            elif ra.year is not None and rb.year is not None:
                testable += 1
                if ra.year == rb.year:
                    agreements += 1

    ref_agreement = (agreements / testable) if testable > 0 else 0.0
    ref_is_linked = (testable >= 20 and ref_agreement >= 0.95)

    # Phase 1.7: Corpus Token IDF Weights
    doc_freq: Counter = Counter()
    total_docs = 0
    for r in all_recs:
        if r.core_tokens:
            total_docs += 1
            for tok in set(r.core_tokens):
                doc_freq[tok] += 1

    token_idf: Dict[str, float] = {
        tok: math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
        for tok, df in doc_freq.items()
    }

    stats = CorpusStats(
        city_to_jur=city_to_jur,
        city_abbr_map=city_abbr_map,
        global_abbr_map=global_abbr_map,
        token_idf=token_idf,
        ref_is_linked=ref_is_linked,
        ref_link_agreement=ref_agreement,
        ref_link_sample_size=testable,
    )
    return recs_a, recs_b, stats