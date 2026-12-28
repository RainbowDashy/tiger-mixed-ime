#!/usr/bin/env python3
"""Convert local Rime Mohu ZRM (魔虎·自然码) dictionaries into data/mohu_zrm.dict.yaml.

Reads:
  - mohu_zrm.dict.yaml      (canonical 1-code and 4-code YYXX entries, including radical aliases)
  - mohu_zrm.lexicon.txt    (reading-prior reading_freq, 4-code rank, and reading_canon aliases)
  - mohu_zrm.words.dict.yaml (fallback reading-prior weights and extended BMP CJK YY;XX entries)

Writes a standard Rime YAML dictionary with `columns: [text, weight, code]` where every
`(char, YYXX)` entry carries a reading-prior-aware weight so rare polyphone readings
(e.g. 万=mo, 车=ju, 行=hg) do not hijack primary readings (万=wj, 车=ie, 行=hh/xy).
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

RIME_DIR = Path.home() / "Library" / "Rime"
DEFAULT_DICT_YAML = RIME_DIR / "mohu_zrm.dict.yaml"
DEFAULT_LEXICON = RIME_DIR / "mohu" / "data" / "zrm" / "mohu_zrm.lexicon.txt"
DEFAULT_WORDS_YAML = RIME_DIR / "mohu_zrm.words.dict.yaml"
DEFAULT_OUTPUT = Path("data/mohu_zrm.dict.yaml")

# Archaic / chess-only secondary readings whose upstream Rime lexicon frequency is
# artificially inflated (e.g. 车=ju/jv at 60,000 = 4.48% of 车=ie, 9x-45x higher than
# everyday Mandarin secondary readings like 会=ky/便=pm/了=lc, and Traditional 車=ju/jv at
# 651 vs 774). Demoting them to weight=0 unconditionally marks their bare 2-key Primary2
# prefix `cruise_only_prefix = true` (even for Traditional 車 with char_max_w < 1000) while
# keeping 3/4-key `juy`/`juyc`/`jvy`/`jvyc` directly reachable.
RARE_SECONDARY_WEIGHT_OVERRIDES: dict[tuple[str, str], int] = {
    ("车", "ju"): 0,
    ("车", "jv"): 0,
    ("車", "ju"): 0,
    ("車", "jv"): 0,
}


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2EBEF
    )


def is_bmp_cjk(ch: str) -> bool:
    cp = ord(ch)
    return 0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF


def is_lower_ascii(s: str) -> bool:
    return bool(s) and s.isascii() and s.isalpha() and s.islower()


def parse_lexicon(path: Path):
    """Return (reading_freq[(ch, yy)], code4_rank[(ch, yyxx)], code4_entries, reading_canon)."""
    reading_freq: dict[tuple[str, str], int] = {}
    code4_rank: dict[tuple[str, str], int] = {}
    code4_entries: dict[str, list[str]] = collections.defaultdict(list)
    code4_seen: set[tuple[str, str]] = set()
    reading_canon: dict[str, str] = {}

    if not path.is_file():
        return reading_freq, code4_rank, code4_entries, reading_canon

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            code, text = parts[0].strip(), parts[1].strip()
            if len(text) != 1 or not is_lower_ascii(code):
                continue
            rank = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 999
            rf = int(parts[4]) if len(parts) >= 5 and parts[4].isdigit() else 0
            canon = parts[5].strip() if len(parts) >= 6 else ""

            if len(code) == 2:
                key = (text, code)
                if rf > reading_freq.get(key, -1):
                    reading_freq[key] = rf
                if canon and is_lower_ascii(canon) and len(canon) == 2:
                    reading_canon[code] = canon
            elif len(code) == 4:
                key2 = (text, code[:2])
                if rf > reading_freq.get(key2, -1):
                    reading_freq[key2] = rf
                key4 = (text, code)
                if rank < code4_rank.get(key4, 10**9):
                    code4_rank[key4] = rank
                if key4 not in code4_seen:
                    code4_seen.add(key4)
                    code4_entries[text].append(code)

    return reading_freq, code4_rank, code4_entries, reading_canon


def parse_dict_yaml(path: Path):
    """Return (one_code[code] -> ch, code4_by_char[ch] -> [yyxx], short_only_cjk)."""
    one_code: dict[str, str] = {}
    code4_by_char: dict[str, list[str]] = collections.defaultdict(list)
    code4_seen: set[tuple[str, str]] = set()
    all_codes_by_char: dict[str, list[str]] = collections.defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        in_body = False
        for raw in f:
            line = raw.rstrip("\r\n")
            if not in_body:
                if line.strip() == "...":
                    in_body = True
                continue
            if not line or line.startswith("#") or "\t" not in line:
                continue
            parts = line.split("\t")
            text, code = parts[0].strip(), parts[1].strip()
            if len(text) != 1 or not is_lower_ascii(code):
                continue
            all_codes_by_char[text].append(code)
            if len(code) == 1 and is_cjk(text) and code not in one_code:
                one_code[code] = text
            elif len(code) == 4 and is_cjk(text):
                key = (text, code)
                if key not in code4_seen:
                    code4_seen.add(key)
                    code4_by_char[text].append(code)

    short_only_cjk: dict[str, list[str]] = {}
    for ch, codes in all_codes_by_char.items():
        if is_cjk(ch) and ch not in code4_by_char:
            valid = [c for c in codes if 2 <= len(c) <= 3]
            if valid:
                short_only_cjk[ch] = valid

    return one_code, code4_by_char, short_only_cjk


def parse_words_yaml(path: Path):
    """Return (words_rf[(ch, yy)], words_code4[ch] -> [(yyxx, w)])."""
    words_rf: dict[tuple[str, str], int] = {}
    words_code4: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    seen4: set[tuple[str, str]] = set()

    if not path.is_file():
        return words_rf, words_code4

    with path.open("r", encoding="utf-8") as f:
        in_body = False
        for raw in f:
            line = raw.rstrip("\r\n")
            if not in_body:
                if line.strip() == "...":
                    in_body = True
                continue
            if not line or line.startswith("#") or "\t" not in line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            text, code = parts[0].strip(), parts[1].strip()
            if len(text) != 1 or ";" not in code or not is_cjk(text):
                continue
            yy, xx = code.split(";", 1)
            if len(yy) != 2 or len(xx) != 2 or not is_lower_ascii(yy) or not is_lower_ascii(xx):
                continue
            w = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
            key2 = (text, yy)
            if w > words_rf.get(key2, -1):
                words_rf[key2] = w
            yyxx = yy + xx
            key4 = (text, yyxx)
            if key4 not in seen4:
                seen4.add(key4)
                words_code4[text].append((yyxx, w))

    return words_rf, words_code4


def build_mohu_zrm_dict(
    dict_yaml: Path,
    lexicon_path: Path,
    words_yaml: Path,
    output_path: Path,
    include_extended_bmp: bool = True,
) -> dict[str, int]:
    lex_rf, lex_rank, lex_code4, reading_canon = parse_lexicon(lexicon_path)
    one_code, dict_code4, short_only_cjk = parse_dict_yaml(dict_yaml)
    words_rf, words_code4 = parse_words_yaml(words_yaml)

    # Combine 4-code entries per char:
    # 1) All canonical entries from mohu_zrm.dict.yaml (ordered canonically)
    # 2) Any additional 4-code alias entries from mohu_zrm.lexicon.txt (e.g. jv/yv aliases)
    # 3) Extended BMP CJK chars (or any char with weight > 0) missing from mohu_zrm.dict.yaml
    #    sourced from mohu_zrm.words.dict.yaml.
    merged_codes: dict[str, list[tuple[str, bool]]] = collections.defaultdict(list)
    seen_ch_code: set[tuple[str, str]] = set()

    for ch, codes in dict_code4.items():
        for c in codes:
            if (ch, c) not in seen_ch_code:
                seen_ch_code.add((ch, c))
                merged_codes[ch].append((c, False))

    for ch, codes in lex_code4.items():
        if not is_cjk(ch):
            continue
        for c in codes:
            if (ch, c) not in seen_ch_code:
                seen_ch_code.add((ch, c))
                is_alias = c[:2] in reading_canon
                merged_codes[ch].append((c, is_alias))

    for ch, items in words_code4.items():
        if ch in merged_codes:
            continue
        has_nonzero = any(w > 0 for _, w in items)
        if not has_nonzero and not (include_extended_bmp and is_bmp_cjk(ch)):
            continue
        for c, _ in items:
            if (ch, c) not in seen_ch_code:
                seen_ch_code.add((ch, c))
                merged_codes[ch].append((c, False))

    # Resolve reading-prior weight for every (ch, yyxx).
    def lookup_reading_weight(ch: str, yy: str) -> int:
        if (ch, yy) in RARE_SECONDARY_WEIGHT_OVERRIDES:
            return RARE_SECONDARY_WEIGHT_OVERRIDES[(ch, yy)]
        if (ch, yy) in lex_rf:
            return lex_rf[(ch, yy)]
        if (ch, yy) in words_rf:
            return words_rf[(ch, yy)]
        canon_yy = reading_canon.get(yy)
        if canon_yy:
            if (ch, canon_yy) in lex_rf:
                return lex_rf[(ch, canon_yy)]
            if (ch, canon_yy) in words_rf:
                return words_rf[(ch, canon_yy)]
        return 0

    # Build canonical (ch, yyxx) lookup from words.dict.yaml for tie-breaking equal-rank aliases.
    words_canonical4: set[tuple[str, str]] = {
        (ch, c) for ch, items in words_code4.items() for c, _ in items
    }

    rows_4: list[tuple[str, int, str]] = []
    char_primary_weight: dict[str, int] = {}
    yy_buckets: set[str] = set()
    polyphone_chars = 0

    for ch, items in merged_codes.items():
        # Group by YY so canonical XX ranks ahead of alias XX for the same (ch, YY).
        by_yy: dict[str, list[tuple[str, bool, int]]] = collections.defaultdict(list)
        for ord_idx, (code, is_alias) in enumerate(items):
            by_yy[code[:2]].append((code, is_alias, ord_idx))

        if len(by_yy) > 1:
            polyphone_chars += 1

        raw_yy_weights = {yy: lookup_reading_weight(ch, yy) for yy in by_yy}
        has_positive_reading = any(w > 0 for w in raw_yy_weights.values())
        max_w_for_ch = 0
        for yy, group in by_yy.items():
            yy_buckets.add(yy)
            base_w = raw_yy_weights[yy]
            # Keep weight = 0 for unattested secondary readings when the char already has a
            # positive primary reading on another YY; only bump to 1 if all readings are 0
            # for a char present in mohu_zrm.dict.yaml.
            if base_w == 0 and ch in dict_code4 and not has_positive_reading:
                base_w = 1
            max_w_for_ch = max(max_w_for_ch, base_w)

            # Sort group by (is_alias, not in words_canonical4, lexicon_rank, original_order) so canonical XX comes first.
            group.sort(
                key=lambda item: (
                    item[1],
                    (ch, item[0]) not in words_canonical4,
                    lex_rank.get((ch, item[0]), 999),
                    item[2],
                )
            )
            for idx_in_group, (code, is_alias, _) in enumerate(group):
                # Slightly discount alias YY or secondary tolerance XX by 1 so canonical YYXX
                # is strictly preferred by optimal_sentence_code / lookup while preserving
                # the reading-prior magnitude.
                w = base_w
                if (is_alias or idx_in_group > 0) and w > 1:
                    w = w - 1
                rows_4.append((ch, w, code))

        char_primary_weight[ch] = max_w_for_ch

    # Preserve CJK chars that only have 2/3-code entries (e.g. 嗲=dw) if not in words_code4.
    rows_short_only: list[tuple[str, int, str]] = []
    for ch, codes in short_only_cjk.items():
        if ch in merged_codes:
            continue
        for c in codes:
            w = max(1, lookup_reading_weight(ch, c[:2]))
            rows_short_only.append((ch, w, c))
            char_primary_weight[ch] = max(char_primary_weight.get(ch, 0), w)

    # 1-code entries (for Single1 standalone lookup only; MohuZrm never creates Stem2 from these).
    rows_1: list[tuple[str, int, str]] = []
    for code, ch in sorted(one_code.items()):
        w = max(1, char_primary_weight.get(ch, 1000))
        rows_1.append((ch, w, code))

    rows_4.sort(key=lambda r: (-r[1], r[2], r[0]))
    rows_short_only.sort(key=lambda r: (-r[1], r[2], r[0]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        out.write("# Rime dictionary (auto-generated for tiger-mixed-ime Mohu ZRM scheme)\n")
        out.write("# Generated by tools/build_mohu_zrm_dict.py\n")
        out.write("# Encoding: YYXX = Ziranma double pinyin (YY) + first two Huma radical keys (XX)\n")
        out.write("# Weights are reading-prior-aware so rare polyphone readings do not hijack primary ones.\n")
        out.write("---\n")
        out.write("name: mohu_zrm\n")
        out.write('version: "1.0"\n')
        out.write("sort: by_weight\n")
        out.write("columns:\n")
        out.write("  - text\n")
        out.write("  - weight\n")
        out.write("  - code\n")
        out.write("...\n")
        for ch, w, code in rows_1:
            out.write(f"{ch}\t{w}\t{code}\n")
        for ch, w, code in rows_short_only:
            out.write(f"{ch}\t{w}\t{code}\n")
        for ch, w, code in rows_4:
            out.write(f"{ch}\t{w}\t{code}\n")

    return {
        "unique_chars": len(char_primary_weight),
        "one_code_entries": len(rows_1),
        "short_only_entries": len(rows_short_only),
        "four_code_entries": len(rows_4),
        "polyphone_chars": polyphone_chars,
        "yy_buckets": len(yy_buckets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/mohu_zrm.dict.yaml from local Rime Mohu ZRM sources.")
    parser.add_argument("--dict-yaml", type=Path, default=DEFAULT_DICT_YAML)
    parser.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
    parser.add_argument("--words-yaml", type=Path, default=DEFAULT_WORDS_YAML)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-extended-bmp", action="store_true", help="Exclude weight-0 BMP chars from words.dict.yaml")
    args = parser.parse_args()

    if not args.dict_yaml.is_file():
        raise SystemExit(f"error: mohu_zrm.dict.yaml not found at {args.dict_yaml}")

    stats = build_mohu_zrm_dict(
        dict_yaml=args.dict_yaml,
        lexicon_path=args.lexicon,
        words_yaml=args.words_yaml,
        output_path=args.output,
        include_extended_bmp=not args.no_extended_bmp,
    )
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Wrote {args.output} ({size_kb:.1f} KiB)")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
