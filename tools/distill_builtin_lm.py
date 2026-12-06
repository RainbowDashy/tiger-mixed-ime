#!/usr/bin/env python3
"""Distill a compact, collision-aware Stolcke-pruned U/B/T/W table from a
TCSKNM03 5-gram binary + Tiger dictionaries into `data/zh_lm.tsv`, while
preserving existing `X` (cross-lingual) rows.

Pure Python (`struct` + `mmap`), zero external dependencies.
"""

from __future__ import annotations

import argparse
import heapq
import math
import mmap
import os
import struct
import time
from pathlib import Path

MAGIC = b"TCSKNM03"
HEADER_SIZE = 256
BUCKET_META = 40
LN10 = math.log(10.0)

LOCAL_FIVEGRAM = "data/sentence-fivegram-mobile.bin"
FALLBACK_FIVEGRAM = "/Users/p0ny/Library/Rime/models/sentence-fivegram-mobile.bin"
DEFAULT_LM_PATH = "data/zh_lm.tsv"
DEFAULT_DICT_PATH = "data/tigress.dict.yaml"
DEFAULT_CI_DICT_PATH = "data/tigress_ci.dict.yaml"
DEFAULT_TOP_BIGRAMS = 350_000
DEFAULT_TOP_TRIGRAMS = 150_000
DEFAULT_TOP_WORDS = 60_000

DERIVED_PREFIX_TOP_CHARS = 3500
DERIVED_PREFIX_CRUISE_TOP_CHARS = 7500

PSI_MIN = -8.0
PSI_MAX = 16.0
PSI_STEP = 0.01
PSI_CAP = math.log(4.5)  # ~1.5040773967762742

# SpanKind constants matching `dict.rs`
SPAN_SINGLE1 = 0
SPAN_PRIMARY2 = 1
SPAN_PRIMARY3 = 2
SPAN_PRIMARY4 = 3
SPAN_STEM2 = 4
SPAN_REDUNDANT3 = 5
SPAN_REDUNDANT4 = 6

# Tiny overlay for OOV modern IME terms ("虎码", "整句", "混输") and cross-lingual
# skip-bigrams across English spans ("我用 [Rust] 写...", "在 [macOS] 上用 [Rust] 开发...")
# that are rare or absent in pure-Chinese prose corpora.
CURATED_IME_BIGRAMS: dict[str, float] = {
    "用写": -3.4000,
    "用开": -3.4000,
    "上用": -3.2000,
    "虎码": -0.8000,
    "整句": -0.8000,
    "混输": -1.2000,
}

CURATED_IME_TRIGRAMS: dict[str, float] = {
    "用虎码": -0.8000,
    "虎码整": -0.8000,
    "码整句": -0.8000,
    "虎码输": -1.0000,
}

EXPLICIT_IME_WORDS: dict[str, float] = {
    "虎码": 2.10,
    "整句": 2.08,
    "混输": 2.00,
    "输入法": 2.10,
    "虎码整句": 2.05,
    "整句输入": 2.05,
    # General workplace / IME compounds at monotonic W weights (`1.62..=1.68` so 2-char
    # words clear `lm.rs`'s `< 1.60` `0.75x` cliff while staying strictly `< 1.90`).
    "内存": 1.68,
    "上下文": 1.68,
    "文档": 1.66,
    "缓存": 1.66,
    "延迟": 1.65,
    "定位": 1.65,
    "底层": 1.65,
    "编译": 1.65,
    "部署": 1.65,
    "索引": 1.64,
    "并发": 1.64,
    "异步": 1.64,
    "简码": 1.64,
    "选重": 1.64,
    "码表": 1.64,
    "安装包": 1.64,
    "快捷键": 1.64,
    "开销": 1.63,
    "对齐": 1.63,
    "深层": 1.63,
    "层级": 1.63,
    "全码": 1.63,
    "顶屏": 1.63,
    "分层": 1.62,
    "反查": 1.62,
    "候选栏": 1.62,
    "预编辑": 1.62,
}

PARTICLE_SUFFIX_2CHAR: frozenset[str] = frozenset(
    {"我的", "你的", "他的", "她的", "它的", "不是", "这个", "那个"}
)


def default_fivegram_path() -> str:
    if Path(LOCAL_FIVEGRAM).exists():
        return LOCAL_FIVEGRAM
    env_fg = os.environ.get("TIGER_FIVEGRAM_BIN")
    if env_fg:
        return env_fg
    return FALLBACK_FIVEGRAM


def clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def is_cjk_char(cp: int) -> bool:
    """Matches `crates/tiger-core/src/lm.rs::is_cjk_char` exactly."""
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )


def build_psi_lut() -> list[float]:
    """Precompute psi(delta) = ln(delta - 1 + exp(-delta)), capped at ln(4.5),
    for delta in [-8.0, +16.0] at step 0.01.
    """
    n = int(round((PSI_MAX - PSI_MIN) / PSI_STEP)) + 1
    lut: list[float] = []
    for i in range(n):
        d = PSI_MIN + i * PSI_STEP
        val = d - 1.0 + math.exp(-d)
        if val <= 1e-12:
            lut.append(-27.631021115928547)
        else:
            p = math.log(val)
            lut.append(PSI_CAP if p > PSI_CAP else p)
    return lut


PSI_LUT: list[float] = build_psi_lut()


def load_existing_ux(path: Path) -> tuple[dict[str, float], list[str]]:
    """Read existing U (true-frequency unigrams) and X (cross-lingual) rows
    from `data/zh_lm.tsv`. Legacy W rows are intentionally purged.
    """
    u_map: dict[str, float] = {}
    x_rows: list[str] = []
    seen_x: set[tuple[str, str]] = set()
    if not path.exists():
        return u_map, x_rows

    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            tag = parts[0].strip()
            if tag == "U":
                ch = parts[1]
                val = float(parts[2].strip())
                if len(ch) == 1 and is_cjk_char(ord(ch)) and math.isfinite(val):
                    u_map[ch] = clamp(val, -14.50, -3.60)
            elif tag == "X" and len(parts) >= 4:
                side = parts[1].strip()
                ch = parts[2]
                val = float(parts[3].strip())
                if (
                    side in ("L", "R")
                    and len(ch) == 1
                    and math.isfinite(val)
                    and (side, ch) not in seen_x
                ):
                    seen_x.add((side, ch))
                    x_rows.append(f"X\t{side}\t{ch}\t{parts[3].strip()}")
    return u_map, x_rows


def build_tiger_collision_map(
    dict_path: Path,
) -> tuple[set[str], dict[str, float], dict[str, int], float]:
    """Replicate `crates/tiger-core/src/dict.rs` bucket construction over
    `data/tigress.dict.yaml` (weight > 0 single CJK chars) to compute:
      - hijackers (H1): rank-#1 char of any contested (>= 2 entries) 2-code or
        primary explicit bucket.
      - tau(c): additive collision bonus per char (1.50 / 0.85 / 0.35 / 0.0).
      - char_max_weight: max positive weight per CJK char in dict.
      - total_char_weight: sum of char_max_weight (for OOV fallback unigram).
    """
    text = dict_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    has_doc_end = any(line.rstrip("\r").strip() == "..." for line in lines)

    in_body = not has_doc_end
    in_columns = False
    columns: list[str] = []

    raw_rows: list[tuple[str, str, int, int]] = []
    char_max_weight: dict[str, int] = {}
    char_first_order: dict[str, int] = {}
    # (ch, weight, order, stem)
    one_jian_best: list[tuple[str, int, int, str | None] | None] = [None] * 26

    for line_idx, raw_line in enumerate(lines):
        line = raw_line.rstrip("\r")
        if not in_body:
            trimmed = line.strip()
            if trimmed == "...":
                in_body = True
                continue
            if trimmed == "columns:":
                in_columns = True
                continue
            if in_columns:
                if trimmed.startswith("-"):
                    columns.append(trimmed[1:].strip())
                    continue
                elif trimmed and not trimmed.startswith("#"):
                    in_columns = False
            continue

        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 2:
            continue

        text_s = code_s = weight_s = stem_s = None
        if columns:
            for i, col in enumerate(columns):
                if i >= len(parts):
                    break
                if col == "text":
                    text_s = parts[i]
                elif col == "code":
                    code_s = parts[i]
                elif col == "weight":
                    weight_s = parts[i]
                elif col == "stem":
                    stem_s = parts[i]
        elif len(parts) >= 3 and parts[1].isdigit():
            text_s, weight_s, code_s = parts[0], parts[1], parts[2]
            stem_s = parts[3] if len(parts) > 3 else None
        else:
            text_s, code_s = parts[0], parts[1]
            weight_s = parts[2] if len(parts) > 2 else None

        if text_s is None or code_s is None:
            continue
        ch = text_s.strip()
        code = code_s.strip()
        if len(ch) != 1 or not is_cjk_char(ord(ch)):
            continue
        if not (1 <= len(code) <= 4) or not (code.isascii() and code.islower() and code.isalpha()):
            continue

        weight = 0
        if weight_s is not None:
            ws = weight_s.strip()
            if ws.isdigit():
                weight = int(ws)
        if weight <= 0:
            continue

        stem_clean: str | None = None
        if stem_s is not None:
            st = stem_s.strip()
            if len(st) == 2 and st.isascii() and st.islower() and st.isalpha():
                stem_clean = st

        prev_max = char_max_weight.get(ch, 0)
        if weight > prev_max:
            char_max_weight[ch] = weight
        if ch not in char_first_order:
            char_first_order[ch] = line_idx

        if len(code) == 1:
            idx = ord(code) - ord("a")
            cur = one_jian_best[idx]
            if cur is None or weight > cur[1] or (weight == cur[1] and line_idx < cur[2]):
                one_jian_best[idx] = (ch, weight, line_idx, stem_clean)

        raw_rows.append((ch, code, weight, line_idx))

    char_official_codes: dict[str, dict[str, list[int]]] = {}
    for ch, code, weight, order in raw_rows:
        cmap = char_official_codes.setdefault(ch, {})
        existing = cmap.get(code)
        if existing is None:
            cmap[code] = [weight, order]
        else:
            if weight > existing[0]:
                existing[0] = weight
            if order < existing[1]:
                existing[1] = order

    one_jian_map: dict[str, tuple[str, str | None]] = {}
    for idx, slot in enumerate(one_jian_best):
        if slot is not None:
            one_jian_map[slot[0]] = (chr(ord("a") + idx), slot[3])

    char_stem2: dict[str, str | None] = {}
    for ch, (_code1, explicit_stem) in one_jian_map.items():
        if explicit_stem is not None:
            char_stem2[ch] = explicit_stem
        else:
            codes_dict = char_official_codes.get(ch, {})
            ge2 = [(len(c), v[1], c) for c, v in codes_dict.items() if len(c) >= 2]
            if ge2:
                ge2.sort()
                char_stem2[ch] = ge2[0][2][:2]
            else:
                char_stem2[ch] = None

    ranked_chars = sorted(
        ((ch, w, char_first_order[ch]) for ch, w in char_max_weight.items() if w > 0),
        key=lambda item: (-item[1], item[2]),
    )
    prefix_eligible: set[str] = {ch for ch, _, _ in ranked_chars[:DERIVED_PREFIX_TOP_CHARS]}
    prefix_eligible.update(one_jian_map.keys())
    cruise_prefix_eligible: set[str] = {
        ch
        for ch, _, _ in ranked_chars[DERIVED_PREFIX_TOP_CHARS:DERIVED_PREFIX_CRUISE_TOP_CHARS]
        if ch not in prefix_eligible
    }

    # Bucket entry: (ch, kind, is_explicit_short, cruise_only_prefix, weight, file_order)
    by_code: dict[str, list[tuple[str, int, bool, bool, int, int]]] = {}

    for ch, cmap in char_official_codes.items():
        max_w = char_max_weight[ch]
        is_one_jian = ch in one_jian_map
        codes = [(c, v[0], v[1]) for c, v in cmap.items()]

        ge2_lens = [len(c) for c, _, _ in codes if 2 <= len(c) <= 4]
        if is_one_jian or max_w <= 500:
            primary_ge2_len = min(ge2_lens) if ge2_lens else None
        else:
            hi_lens = [len(c) for c, w, _ in codes if 2 <= len(c) <= 4 and w > 500]
            primary_ge2_len = min(hi_lens) if hi_lens else (min(ge2_lens) if ge2_lens else None)

        seen_codes: set[str] = set()
        for code, row_weight, order in codes:
            clen = len(code)
            p_len = primary_ge2_len if primary_ge2_len is not None else clen

            if clen == 1:
                kind = SPAN_SINGLE1
                is_explicit_short = True
            elif clen < p_len:
                kind = SPAN_PRIMARY2 if clen == 2 else SPAN_PRIMARY3
                is_explicit_short = False
            elif clen == p_len:
                if clen == 2:
                    kind = SPAN_PRIMARY2
                elif clen == 3:
                    kind = SPAN_PRIMARY3
                else:
                    kind = SPAN_PRIMARY4
                is_explicit_short = True
            else:
                kind = SPAN_REDUNDANT3 if clen == 3 else SPAN_REDUNDANT4
                is_explicit_short = False

            if clen >= 2 and is_one_jian:
                eff_w = max_w
            elif clen < p_len and ch in prefix_eligible:
                eff_w = max_w
            elif (
                not is_one_jian
                and kind in (SPAN_REDUNDANT3, SPAN_REDUNDANT4)
                and row_weight == max_w
                and row_weight > 397
            ):
                eff_w = 256 if kind == SPAN_REDUNDANT3 else 397
            else:
                eff_w = row_weight

            seen_codes.add(code)
            by_code.setdefault(code, []).append(
                (ch, kind, is_explicit_short, False, eff_w, order)
            )

        min_order = min(order for _, _, order in codes)

        if is_one_jian:
            stem = char_stem2.get(ch)
            if stem is not None and stem not in seen_codes:
                seen_codes.add(stem)
                by_code.setdefault(stem, []).append(
                    (ch, SPAN_STEM2, False, False, max_w, min_order)
                )

        is_std = ch in prefix_eligible
        is_cruise = (not is_std) and (ch in cruise_prefix_eligible)
        if is_std or is_cruise:
            ge3 = [c for c, _, _ in codes if len(c) >= 3]
            if ge3:
                longest_code = max(ge3, key=len)
                p_len = primary_ge2_len if primary_ge2_len is not None else len(longest_code)
                p2 = longest_code[:2]
                if p2 not in seen_codes:
                    seen_codes.add(p2)
                    by_code.setdefault(p2, []).append(
                        (ch, SPAN_PRIMARY2, False, is_cruise, max_w, min_order)
                    )
                if len(longest_code) == 4:
                    p3 = longest_code[:3]
                    if p3 not in seen_codes:
                        seen_codes.add(p3)
                        p3_kind = SPAN_PRIMARY3 if p_len >= 3 else SPAN_REDUNDANT3
                        p3_w = max_w if p3_kind == SPAN_PRIMARY3 else 256
                        by_code.setdefault(p3, []).append(
                            (ch, p3_kind, False, is_cruise, p3_w, min_order)
                        )

    def sort_key(e: tuple[str, int, bool, bool, int, int]) -> tuple[int, int, int, int]:
        _ch, kind, is_exp, cruise_only, w, f_ord = e
        is_primary = 1 if kind not in (SPAN_REDUNDANT3, SPAN_REDUNDANT4) else 0
        if is_exp and w > 0:
            subtier = 4
        elif kind == SPAN_STEM2:
            subtier = 3
        elif (not cruise_only) and w > 0:
            subtier = 2
        elif w > 0:
            subtier = 1
        else:
            subtier = 0
        return (-is_primary, -subtier, -w, f_ord)

    hijackers: set[str] = set()
    tau: dict[str, float] = {}

    for code, entries in by_code.items():
        entries.sort(key=sort_key)
        clen = len(code)
        if clen < 2:
            continue
        is_contested = len(entries) >= 2
        has_primary_explicit = any(e[2] for e in entries)
        if is_contested and (clen == 2 or has_primary_explicit):
            hijackers.add(entries[0][0])

        for rank, (ch, kind, is_exp, cruise_only, _w, _f_ord) in enumerate(entries):
            bonus = 0.0
            if rank >= 1 and is_exp:
                bonus = 1.50
            elif rank >= 1 and clen == 2 and not cruise_only:
                bonus = 0.85
            elif rank == 0 and is_contested and is_exp:
                bonus = 0.35
            if bonus > 0.0:
                prev = tau.get(ch, 0.0)
                if bonus > prev:
                    tau[ch] = bonus

    total_char_weight = float(max(1, sum(char_max_weight.values())))
    return hijackers, tau, char_max_weight, total_char_weight


def parse_ci_dict(
    ci_path: Path,
) -> tuple[set[tuple[str, str]], dict[str, int]]:
    """Parse `data/tigress_ci.dict.yaml`:
      - c_lex_pairs: adjacent CJK char pairs from phrases with weight >= 300
      - words_2to5: max weight per 2..=5-char CJK word (weight > 0)
    """
    c_lex_pairs: set[tuple[str, str]] = set()
    words_2to5: dict[str, int] = {}
    if not ci_path.exists():
        return c_lex_pairs, words_2to5

    in_body = False
    with ci_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not in_body:
                if line.strip() == "...":
                    in_body = True
                continue
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            word = parts[0].strip()
            ws = parts[1].strip()
            if not ws.isdigit():
                continue
            weight = int(ws)
            if weight <= 0:
                continue
            wlen = len(word)
            if wlen < 2:
                continue
            if not all(is_cjk_char(ord(c)) for c in word):
                continue

            if weight >= 300:
                for i in range(wlen - 1):
                    c_lex_pairs.add((word[i], word[i + 1]))

            if wlen <= 5:
                prev = words_2to5.get(word, 0)
                if weight > prev:
                    words_2to5[word] = weight

    return c_lex_pairs, words_2to5


def parse_header_and_vocab(mm: mmap.mmap, existing_u: dict[str, float]) -> dict:
    if len(mm) < HEADER_SIZE or mm[0:8] != MAGIC:
        raise ValueError("Invalid TCSKNM03 magic header")

    version, header_size = struct.unpack_from("<II", mm, 8)
    if version not in (1, 2):
        raise ValueError(f"Unsupported TCSKNM03 version: {version}")

    declared_len = struct.unpack_from("<Q", mm, 16)[0]
    max_order, vocab_count, num_buckets, index_stride = struct.unpack_from("<IIII", mm, 24)
    if (
        header_size != HEADER_SIZE
        or declared_len != len(mm)
        or max_order != 5
        or num_buckets != 256
        or index_stride == 0
    ):
        raise ValueError("Invalid TCSKNM03 header layout")

    qbytes = 1 if version == 2 else 2
    step_div = 1e9 if version == 2 else 1e12

    vocab_off, vocab_bytes = struct.unpack_from("<QQ", mm, 40)
    unknown_id, bos_id, eos_id = struct.unpack_from("<HHH", mm, 56)
    special_ids = {unknown_id, bos_id, eos_id}

    dir_offsets = [struct.unpack_from("<Q", mm, 64 + o * 24)[0] for o in range(4)]

    quant: list[tuple[float, float, float, float]] = []
    for i in range(5):
        pmin_raw, pstep_raw, bmin_raw, bstep_raw = struct.unpack_from("<iIiI", mm, 160 + i * 16)
        quant.append((pmin_raw / 1e7, pstep_raw / step_div, bmin_raw / 1e7, bstep_raw / step_div))

    pmin0, pstep0, _bmin0, _bstep0 = quant[0]
    id_to_char: list[str | None] = [None] * vocab_count
    char_to_id: dict[str, int] = {}
    kn_u_ln: list[float] = [-20.0] * vocab_count
    true_u_ln: list[float] = [-14.50] * vocab_count

    pos = vocab_off
    vocab_end = vocab_off + vocab_bytes
    for vid in range(vocab_count):
        if pos + 2 > vocab_end:
            raise ValueError("Truncated TCSKNM03 vocab")
        tlen = struct.unpack_from("<H", mm, pos)[0]
        pos += 2
        tok_bytes = mm[pos : pos + tlen]
        pos += tlen
        if qbytes == 1:
            pq = mm[pos]
        else:
            pq = struct.unpack_from("<H", mm, pos)[0]
        pos += qbytes * 2

        kn_ln_p = (pmin0 + pq * pstep0) * LN10
        kn_u_ln[vid] = kn_ln_p

        if vid in special_ids:
            continue
        try:
            tok = tok_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(tok) == 1 and is_cjk_char(ord(tok)) and math.isfinite(kn_ln_p):
            id_to_char[vid] = tok
            char_to_id[tok] = vid
            ex_u = existing_u.get(tok)
            true_u_ln[vid] = clamp(ex_u if ex_u is not None else kn_ln_p, -14.50, -3.60)

    return {
        "qbytes": qbytes,
        "vocab_count": vocab_count,
        "unknown_id": unknown_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "dir_offsets": dir_offsets,
        "quant": quant,
        "id_to_char": id_to_char,
        "char_to_id": char_to_id,
        "kn_u_ln": kn_u_ln,
        "true_u_ln": true_u_ln,
    }


def compute_stolcke_bow1(
    kept_pairs: list[tuple[int, int, float]],
    vocab_count: int,
    kn_u_ln: list[float],
) -> list[float]:
    """Compute Stolcke-renormalized ln_bow1[c1] for each c1:
    ln(clamp((1 - min(0.995, sum_kept P_5g)) / (1 - min(0.995, sum_kept P_kn)), 0.05, 2.20))
    """
    sum_p5g: dict[int, float] = {}
    sum_pkn: dict[int, float] = {}
    exp = math.exp
    for id0, id1, lp in kept_pairs:
        sum_p5g[id0] = sum_p5g.get(id0, 0.0) + exp(lp)
        sum_pkn[id0] = sum_pkn.get(id0, 0.0) + exp(kn_u_ln[id1])

    ln_bow1 = [0.0] * vocab_count
    log = math.log
    for id0, s5g in sum_p5g.items():
        skn = sum_pkn[id0]
        num = 1.0 - (0.995 if s5g > 0.995 else s5g)
        den = 1.0 - (0.995 if skn > 0.995 else skn)
        ratio = num / den
        if ratio < 0.05:
            ratio = 0.05
        elif ratio > 2.20:
            ratio = 2.20
        ln_bow1[id0] = log(ratio)
    return ln_bow1


def extract_bigrams_two_pass(
    mm: mmap.mmap,
    info: dict,
    top_k: int,
    tau_arr: list[float],
    is_hijacker: list[bool],
    c_lex_by_id0: list[set[int] | None],
    pmi_needed_by_id0: list[set[int] | None],
) -> dict:
    """Two-pass Stolcke log-relative-entropy + collision-aware bigram selection.

    Pass 1 also records:
      - bos_bow_ln, bos_bi_ln[vid] (from id0 == bos_id)
      - orig_bow_ln[vid], eos_bi_ln[vid] (from successor eos_id)
      - ctx_map[(id0 << 16) | id1] = 0.82 * ln_true_u[id0] + lp (for ctx >= -16.2)
      - pmi_bi_ln[(id0 << 16) | id1] = lp (for top-W PMI computation)
    """
    qbytes = info["qbytes"]
    vocab_count = info["vocab_count"]
    bos_id = info["bos_id"]
    eos_id = info["eos_id"]
    dir_off = info["dir_offsets"][0]
    _pmin0, _pstep0, bmin0, bstep0 = info["quant"][0]
    pmin1, pstep1, _bmin1, _bstep1 = info["quant"][1]
    id_to_char: list[str | None] = info["id_to_char"]
    char_to_id: dict[str, int] = info["char_to_id"]
    kn_u_ln: list[float] = info["kn_u_ln"]
    true_u_ln: list[float] = info["true_u_ln"]

    if qbytes == 1:
        bi_lut = [(pmin1 + q * pstep1) * LN10 for q in range(256)]
        bow0_lut = [0.0] + [(bmin0 + (q - 1) * bstep0) * LN10 for q in range(1, 256)]
        max_bi_ln = bi_lut[255]
        succ_fmt = "<HB"
        succ_bytes = 3
        blk_hdr = 2 + 1 + 2
    else:
        bi_lut = None
        bow0_lut = None
        max_bi_ln = (pmin1 + 65535 * pstep1) * LN10
        succ_fmt = "<HH"
        succ_bytes = 4
        blk_hdr = 2 + 2 + 2

    unpack_succ = struct.Struct(succ_fmt).iter_unpack
    unpack_u16 = struct.Struct("<H").unpack_from
    unpack_u64 = struct.Struct("<Q").unpack_from
    unpack_bmeta = struct.Struct("<QII").unpack_from
    mv = memoryview(mm)

    psi_lut = PSI_LUT
    psi_cap = PSI_CAP
    heap_push = heapq.heappush
    heap_replace = heapq.heapreplace

    # --- Pass 1 ---
    heap1: list[tuple[float, int, float]] = []
    bos_bow_ln = 0.0
    bos_bi_ln: dict[int, float] = {}
    eos_bi_ln: dict[int, float] = {}
    orig_bow_ln: list[float] = [0.0] * vocab_count
    ctx_map: dict[int, float] = {}
    pmi_bi_ln: dict[int, float] = {}

    for b in range(256):
        idx_off, idx_cnt, blk_cnt = unpack_bmeta(mm, dir_off + b * BUCKET_META + 16)
        if blk_cnt == 0 or idx_cnt == 0:
            continue
        pos = unpack_u64(mm, idx_off + 8)[0]
        while pos + blk_hdr <= idx_off:
            id0 = unpack_u16(mm, pos)[0]
            if qbytes == 1:
                bow_q = mm[pos + 2]
                bow_ln = bow0_lut[bow_q]
            else:
                bow_q = unpack_u16(mm, pos + 2)[0]
                bow_ln = 0.0 if bow_q == 0 else (bmin0 + (bow_q - 1) * bstep0) * LN10
            cnt = unpack_u16(mm, pos + 2 + qbytes)[0]
            succ_start = pos + blk_hdr
            succ_end = succ_start + cnt * succ_bytes
            pos = succ_end

            if cnt == 0:
                if id0 == bos_id:
                    bos_bow_ln = bow_ln
                elif id_to_char[id0] is not None:
                    orig_bow_ln[id0] = bow_ln
                continue

            if id0 == bos_id:
                bos_bow_ln = bow_ln
                chunk = mv[succ_start:succ_end]
                if bi_lut is not None:
                    for id1, pq in unpack_succ(chunk):
                        if id_to_char[id1] is not None:
                            bos_bi_ln[id1] = bi_lut[pq]
                else:
                    for id1, pq in unpack_succ(chunk):
                        if id_to_char[id1] is not None:
                            bos_bi_ln[id1] = (pmin1 + pq * pstep1) * LN10
                continue

            if id_to_char[id0] is None:
                continue

            orig_bow_ln[id0] = bow_ln
            u0 = true_u_ln[id0]
            u0_bi = 0.80 * u0
            u0_ctx = 0.82 * u0
            tau0_scaled = 0.90 * tau_arr[id0]
            h0 = is_hijacker[id0]
            lex_succ = c_lex_by_id0[id0]
            pmi_succ = pmi_needed_by_id0[id0]
            key_hi = id0 << 16
            chunk = mv[succ_start:succ_end]

            if bi_lut is not None:
                for id1, pq in unpack_succ(chunk):
                    if id1 == eos_id:
                        eos_bi_ln[id0] = bi_lut[pq]
                        continue
                    if id_to_char[id1] is None:
                        continue
                    lp = bi_lut[pq]
                    ctx = u0_ctx + lp
                    if ctx >= -16.2:
                        ctx_map[key_hi | id1] = ctx
                    if pmi_succ is not None and id1 in pmi_succ:
                        pmi_bi_ln[key_hi | id1] = lp

                    delta = lp - kn_u_ln[id1]
                    if -0.25 < delta < 0.25:
                        continue
                    if delta < 0.0:
                        if not (h0 or is_hijacker[id1]):
                            continue
                        rep = -1.39
                    else:
                        rep = 0.0

                    if delta <= -8.0 or delta >= 16.0:
                        psi_v = psi_cap
                    else:
                        psi_v = psi_lut[int((delta + 8.0) * 100.0 + 0.5)]

                    t1 = tau_arr[id1]
                    tau_term = t1 if t1 > tau0_scaled else tau0_scaled
                    lex_term = 0.55 if (lex_succ is not None and id1 in lex_succ) else 0.0
                    score = u0_bi + lp + psi_v + rep + tau_term + lex_term
                    if len(heap1) < top_k:
                        heap_push(heap1, (score, key_hi | id1, lp))
                    elif score > heap1[0][0]:
                        heap_replace(heap1, (score, key_hi | id1, lp))
            else:
                for id1, pq in unpack_succ(chunk):
                    if id1 == eos_id:
                        eos_bi_ln[id0] = (pmin1 + pq * pstep1) * LN10
                        continue
                    if id_to_char[id1] is None:
                        continue
                    lp = (pmin1 + pq * pstep1) * LN10
                    ctx = u0_ctx + lp
                    if ctx >= -16.2:
                        ctx_map[key_hi | id1] = ctx
                    if pmi_succ is not None and id1 in pmi_succ:
                        pmi_bi_ln[key_hi | id1] = lp

                    delta = lp - kn_u_ln[id1]
                    if -0.25 < delta < 0.25:
                        continue
                    if delta < 0.0:
                        if not (h0 or is_hijacker[id1]):
                            continue
                        rep = -1.39
                    else:
                        rep = 0.0

                    if delta <= -8.0 or delta >= 16.0:
                        psi_v = psi_cap
                    else:
                        psi_v = psi_lut[int((delta + 8.0) * 100.0 + 0.5)]

                    t1 = tau_arr[id1]
                    tau_term = t1 if t1 > tau0_scaled else tau0_scaled
                    lex_term = 0.55 if (lex_succ is not None and id1 in lex_succ) else 0.0
                    score = u0_bi + lp + psi_v + rep + tau_term + lex_term
                    if len(heap1) < top_k:
                        heap_push(heap1, (score, key_hi | id1, lp))
                    elif score > heap1[0][0]:
                        heap_replace(heap1, (score, key_hi | id1, lp))

    pass1_pairs = [(key >> 16, key & 0xFFFF, lp) for _sc, key, lp in heap1]
    ln_bow1_p1 = compute_stolcke_bow1(pass1_pairs, vocab_count, kn_u_ln)
    del heap1, pass1_pairs

    # --- Pass 2 ---
    heap2: list[tuple[float, int, float]] = []
    block_const_upper = max_bi_ln + psi_cap + 1.50 + 0.55

    for b in range(256):
        idx_off, idx_cnt, blk_cnt = unpack_bmeta(mm, dir_off + b * BUCKET_META + 16)
        if blk_cnt == 0 or idx_cnt == 0:
            continue
        pos = unpack_u64(mm, idx_off + 8)[0]
        while pos + blk_hdr <= idx_off:
            id0 = unpack_u16(mm, pos)[0]
            cnt = unpack_u16(mm, pos + 2 + qbytes)[0]
            succ_start = pos + blk_hdr
            succ_end = succ_start + cnt * succ_bytes
            pos = succ_end

            if cnt == 0 or id_to_char[id0] is None:
                continue

            u0_bi = 0.80 * true_u_ln[id0]
            if len(heap2) >= top_k and u0_bi + block_const_upper <= heap2[0][0]:
                continue

            bow0_p1 = ln_bow1_p1[id0]
            tau0_scaled = 0.90 * tau_arr[id0]
            h0 = is_hijacker[id0]
            lex_succ = c_lex_by_id0[id0]
            key_hi = id0 << 16
            chunk = mv[succ_start:succ_end]

            if bi_lut is not None:
                for id1, pq in unpack_succ(chunk):
                    if id_to_char[id1] is None:
                        continue
                    lp = bi_lut[pq]
                    delta = lp - (bow0_p1 + kn_u_ln[id1])
                    if -0.25 < delta < 0.25:
                        continue
                    if delta < 0.0:
                        if not (h0 or is_hijacker[id1]):
                            continue
                        rep = -1.39
                    else:
                        rep = 0.0

                    if delta <= -8.0 or delta >= 16.0:
                        psi_v = psi_cap
                    else:
                        psi_v = psi_lut[int((delta + 8.0) * 100.0 + 0.5)]

                    t1 = tau_arr[id1]
                    tau_term = t1 if t1 > tau0_scaled else tau0_scaled
                    lex_term = 0.55 if (lex_succ is not None and id1 in lex_succ) else 0.0
                    score = u0_bi + lp + psi_v + rep + tau_term + lex_term
                    if len(heap2) < top_k:
                        heap_push(heap2, (score, key_hi | id1, lp))
                    elif score > heap2[0][0]:
                        heap_replace(heap2, (score, key_hi | id1, lp))
            else:
                for id1, pq in unpack_succ(chunk):
                    if id_to_char[id1] is None:
                        continue
                    lp = (pmin1 + pq * pstep1) * LN10
                    delta = lp - (bow0_p1 + kn_u_ln[id1])
                    if -0.25 < delta < 0.25:
                        continue
                    if delta < 0.0:
                        if not (h0 or is_hijacker[id1]):
                            continue
                        rep = -1.39
                    else:
                        rep = 0.0

                    if delta <= -8.0 or delta >= 16.0:
                        psi_v = psi_cap
                    else:
                        psi_v = psi_lut[int((delta + 8.0) * 100.0 + 0.5)]

                    t1 = tau_arr[id1]
                    tau_term = t1 if t1 > tau0_scaled else tau0_scaled
                    lex_term = 0.55 if (lex_succ is not None and id1 in lex_succ) else 0.0
                    score = u0_bi + lp + psi_v + rep + tau_term + lex_term
                    if len(heap2) < top_k:
                        heap_push(heap2, (score, key_hi | id1, lp))
                    elif score > heap2[0][0]:
                        heap_replace(heap2, (score, key_hi | id1, lp))

    heap2.sort(key=lambda item: (-item[0], item[1]))
    min_score = heap2[-1][0] if heap2 else float("-inf")

    # Merge CURATED_IME_BIGRAMS into final kept set before computing final ln_bow1
    final_bi_list: list[tuple[str, float]] = []
    kept_bi_ln: dict[int, float] = {}
    final_in_vocab_pairs: list[tuple[int, int, float]] = []
    emitted_pairs: set[str] = set()

    for _sc, key, lp in heap2:
        id0 = key >> 16
        id1 = key & 0xFFFF
        c0 = id_to_char[id0]
        c1 = id_to_char[id1]
        if c0 is None or c1 is None or not math.isfinite(lp):
            continue
        pair = c0 + c1
        curated = CURATED_IME_BIGRAMS.get(pair)
        if curated is not None and curated > lp:
            lp = curated
        emitted_pairs.add(pair)
        final_bi_list.append((pair, lp))
        kept_bi_ln[key] = lp
        final_in_vocab_pairs.append((id0, id1, lp))

    for pair, curated in CURATED_IME_BIGRAMS.items():
        if pair not in emitted_pairs:
            emitted_pairs.add(pair)
            final_bi_list.append((pair, curated))
            id0 = char_to_id.get(pair[0])
            id1 = char_to_id.get(pair[1])
            if id0 is not None and id1 is not None:
                kept_bi_ln[(id0 << 16) | id1] = curated
                final_in_vocab_pairs.append((id0, id1, curated))

    ln_bow1_final = compute_stolcke_bow1(final_in_vocab_pairs, vocab_count, kn_u_ln)

    return {
        "final_bi_list": final_bi_list,
        "kept_bi_ln": kept_bi_ln,
        "ln_bow1": ln_bow1_final,
        "bos_bow_ln": bos_bow_ln,
        "bos_bi_ln": bos_bi_ln,
        "eos_bi_ln": eos_bi_ln,
        "orig_bow_ln": orig_bow_ln,
        "ctx_map": ctx_map,
        "pmi_bi_ln": pmi_bi_ln,
        "min_score": min_score,
    }


def extract_trigrams_exact_backoff(
    mm: mmap.mmap,
    info: dict,
    top_k: int,
    ctx_map: dict[int, float],
    kept_bi_ln: dict[int, float],
    ln_bow1: list[float],
    tau_arr: list[float],
    is_hijacker: list[bool],
) -> tuple[list[tuple[str, float]], float]:
    """Scan order-3 buckets for top-K CJK trigrams using Stolcke log-relative-entropy
    against exact runtime backoff:
      lq2 = kept_bi_ln[(c1, c2)] if in B else ln_bow1[c1] + ln_kn_u[c2]
      I3  = ctx + lp3 + psi(lp3 - lq2) + max(tau(c2), 0.80 * max(tau(c0), tau(c1)))
    """
    qbytes = info["qbytes"]
    dir_off = info["dir_offsets"][1]
    pmin2, pstep2, _bmin2, _bstep2 = info["quant"][2]
    id_to_char: list[str | None] = info["id_to_char"]
    kn_u_ln: list[float] = info["kn_u_ln"]

    if qbytes == 1:
        tri_lut = [(pmin2 + q * pstep2) * LN10 for q in range(256)]
        max_tri_ln = tri_lut[255]
        succ_fmt = "<HB"
        succ_bytes = 3
        blk_hdr = 4 + 1 + 2
    else:
        tri_lut = None
        max_tri_ln = (pmin2 + 65535 * pstep2) * LN10
        succ_fmt = "<HH"
        succ_bytes = 4
        blk_hdr = 4 + 2 + 2

    unpack_succ = struct.Struct(succ_fmt).iter_unpack
    unpack_ctx = struct.Struct("<HH").unpack_from
    unpack_u16 = struct.Struct("<H").unpack_from
    unpack_u64 = struct.Struct("<Q").unpack_from
    unpack_bmeta = struct.Struct("<QII").unpack_from
    mv = memoryview(mm)

    psi_lut = PSI_LUT
    psi_cap = PSI_CAP
    block_const_upper = max_tri_ln + psi_cap + 1.50

    heap: list[tuple[float, int, float]] = []
    heap_push = heapq.heappush
    heap_replace = heapq.heapreplace
    ctx_get = ctx_map.get
    bi_get = kept_bi_ln.get

    for b in range(256):
        idx_off, idx_cnt, blk_cnt = unpack_bmeta(mm, dir_off + b * BUCKET_META + 16)
        if blk_cnt == 0 or idx_cnt == 0:
            continue
        pos = unpack_u64(mm, idx_off + 8)[0]
        while pos + blk_hdr <= idx_off:
            id0, id1 = unpack_ctx(mm, pos)
            cnt = unpack_u16(mm, pos + 4 + qbytes)[0]
            succ_start = pos + blk_hdr
            succ_end = succ_start + cnt * succ_bytes
            pos = succ_end

            if cnt == 0:
                continue
            ctx = ctx_get((id0 << 16) | id1)
            if ctx is None:
                continue

            if len(heap) >= top_k and ctx + block_const_upper <= heap[0][0]:
                continue

            t0 = tau_arr[id0]
            t1 = tau_arr[id1]
            ctx_tau = 0.80 * (t0 if t0 > t1 else t1)
            h1 = is_hijacker[id1]
            bow1_c1 = ln_bow1[id1]
            c1_shift = id1 << 16
            key_hi = (id0 << 32) | c1_shift
            chunk = mv[succ_start:succ_end]

            if tri_lut is not None:
                for id2, pq in unpack_succ(chunk):
                    if id_to_char[id2] is None:
                        continue
                    lp3 = tri_lut[pq]
                    lq2 = bi_get(c1_shift | id2)
                    if lq2 is None:
                        lq2 = bow1_c1 + kn_u_ln[id2]
                    delta = lp3 - lq2
                    if -0.35 < delta < 0.35:
                        continue
                    if delta < 0.0:
                        if not (h1 or is_hijacker[id2]):
                            continue
                        rep = -1.39
                    else:
                        rep = 0.0

                    if delta <= -8.0 or delta >= 16.0:
                        psi_v = psi_cap
                    else:
                        psi_v = psi_lut[int((delta + 8.0) * 100.0 + 0.5)]

                    t2 = tau_arr[id2]
                    tau_term = t2 if t2 > ctx_tau else ctx_tau
                    score = ctx + lp3 + psi_v + rep + tau_term
                    if len(heap) < top_k:
                        heap_push(heap, (score, key_hi | id2, lp3))
                    elif score > heap[0][0]:
                        heap_replace(heap, (score, key_hi | id2, lp3))
            else:
                for id2, pq in unpack_succ(chunk):
                    if id_to_char[id2] is None:
                        continue
                    lp3 = (pmin2 + pq * pstep2) * LN10
                    lq2 = bi_get(c1_shift | id2)
                    if lq2 is None:
                        lq2 = bow1_c1 + kn_u_ln[id2]
                    delta = lp3 - lq2
                    if -0.35 < delta < 0.35:
                        continue
                    if delta < 0.0:
                        if not (h1 or is_hijacker[id2]):
                            continue
                        rep = -1.39
                    else:
                        rep = 0.0

                    if delta <= -8.0 or delta >= 16.0:
                        psi_v = psi_cap
                    else:
                        psi_v = psi_lut[int((delta + 8.0) * 100.0 + 0.5)]

                    t2 = tau_arr[id2]
                    tau_term = t2 if t2 > ctx_tau else ctx_tau
                    score = ctx + lp3 + psi_v + rep + tau_term
                    if len(heap) < top_k:
                        heap_push(heap, (score, key_hi | id2, lp3))
                    elif score > heap[0][0]:
                        heap_replace(heap, (score, key_hi | id2, lp3))

    min_score = heap[0][0] if heap else float("-inf")
    heap.sort(key=lambda item: (-item[0], item[1]))

    final_tri_list: list[tuple[str, float]] = []
    emitted: set[str] = set()
    for _sc, key, lp3 in heap:
        c0 = id_to_char[(key >> 32) & 0xFFFF]
        c1 = id_to_char[(key >> 16) & 0xFFFF]
        c2 = id_to_char[key & 0xFFFF]
        if c0 is None or c1 is None or c2 is None or not math.isfinite(lp3):
            continue
        tri = c0 + c1 + c2
        curated = CURATED_IME_TRIGRAMS.get(tri)
        if curated is not None and curated > lp3:
            lp3 = curated
        emitted.add(tri)
        final_tri_list.append((tri, lp3))

    for tri, curated in CURATED_IME_TRIGRAMS.items():
        if tri not in emitted:
            emitted.add(tri)
            final_tri_list.append((tri, curated))

    return final_tri_list, min_score


def build_unigram_rows(
    info: dict,
    existing_u: dict[str, float],
    dict_char_weight: dict[str, int],
    total_dict_weight: float,
    ln_bow1: list[float],
    bos_bow_ln: float,
    bos_bi_ln: dict[int, float],
    eos_bi_ln: dict[int, float],
    orig_bow_ln: list[float],
) -> list[tuple[float, str, float, float, float, float]]:
    """Build 7-column U rows:
    (ln_true_u, ch, ln_kn_u, ln_bow1, ln_bos_bi, ln_eos)
    """
    id_to_char: list[str | None] = info["id_to_char"]
    char_to_id: dict[str, int] = info["char_to_id"]
    kn_u_ln: list[float] = info["kn_u_ln"]
    true_u_ln: list[float] = info["true_u_ln"]
    eos_kn_ln = kn_u_ln[info["eos_id"]]

    rows: list[tuple[float, str, float, float, float, float]] = []
    seen: set[str] = set()

    # In-vocab CJK chars
    for vid, ch in enumerate(id_to_char):
        if ch is None:
            continue
        seen.add(ch)
        t_u = true_u_ln[vid]
        k_u = kn_u_ln[vid]
        b1 = ln_bow1[vid]
        bos_v = bos_bi_ln.get(vid, bos_bow_ln + k_u)
        eos_v = eos_bi_ln.get(vid, orig_bow_ln[vid] + eos_kn_ln)
        rows.append((t_u, ch, k_u, b1, bos_v, eos_v))

    # OOV CJK chars from existing_u and tigress.dict.yaml
    oov_chars: set[str] = set(existing_u.keys()) | set(dict_char_weight.keys())
    oov_chars.difference_update(seen)
    for ch in oov_chars:
        if ch in existing_u:
            t_u = clamp(existing_u[ch], -14.50, -3.60)
        else:
            w = dict_char_weight.get(ch, 1)
            t_u = clamp(math.log(max(w, 1) / total_dict_weight), -14.50, -3.60)
        k_u = max(-10.80, min(-8.80, 0.30 * t_u - 6.40))
        b1 = 0.0
        bos_v = max(-14.50, bos_bow_ln + k_u)
        eos_v = -4.5
        rows.append((t_u, ch, k_u, b1, bos_v, eos_v))

    rows.sort(key=lambda item: (-item[0], item[1]))
    return rows


def build_word_rows(
    top_words: list[tuple[str, int]],
    info: dict,
    pmi_bi_ln: dict[int, float],
    orig_bow_ln: list[float],
) -> list[tuple[str, float]]:
    """Compute clean monotonic W cohesion scores with TCSKNM03 PMI boost."""
    char_to_id: dict[str, int] = info["char_to_id"]
    kn_u_ln: list[float] = info["kn_u_ln"]

    results: list[tuple[str, float]] = []
    seen: set[str] = set()

    for word, weight in top_words:
        if word in seen:
            continue
        seen.add(word)
        wlen = len(word)
        w_base = clamp(0.155 * math.log(weight + 1.0) - 0.20 + 0.22 * (wlen - 2), 0.05, 1.92)

        if word in PARTICLE_SUFFIX_2CHAR:
            w_final = min(clamp(w_base, 0.05, 2.15), 1.45)
        else:
            pmi_sum = 0.0
            n_pairs = wlen - 1
            for i in range(n_pairs):
                id0 = char_to_id.get(word[i])
                id1 = char_to_id.get(word[i + 1])
                if id0 is not None and id1 is not None:
                    lp = pmi_bi_ln.get((id0 << 16) | id1)
                    if lp is None:
                        lp = orig_bow_ln[id0] + kn_u_ln[id1]
                    pmi_sum += lp - kn_u_ln[id1]
            avg_pmi = pmi_sum / n_pairs
            delta_pmi = clamp(0.055 * (avg_pmi - 2.60), 0.0, 0.24)
            w_final = clamp(w_base + delta_pmi, 0.05, 2.15)

        floor = EXPLICIT_IME_WORDS.get(word)
        if floor is not None and floor > w_final:
            w_final = clamp(floor, 0.05, 2.15)
        results.append((word, w_final))

    for word, floor in EXPLICIT_IME_WORDS.items():
        if word not in seen:
            seen.add(word)
            results.append((word, clamp(floor, 0.05, 2.15)))

    results.sort(key=lambda item: (-item[1], item[0]))
    return results


def write_tsv(
    out_path: Path,
    unigrams: list[tuple[float, str, float, float, float, float]],
    bigrams: list[tuple[str, float]],
    trigrams: list[tuple[str, float]],
    words: list[tuple[str, float]],
    x_rows: list[str],
) -> None:
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            "# Tiger Mixed IME - Chinese Statistical Language Model & Cross-Lingual Collocations\n"
        )
        fh.write(
            "# Distilled from TCSKNM03 5-gram via Two-Pass Stolcke Log-RE + Tiger Collision Map\n"
        )
        fh.write("# Record types:\n")
        fh.write("#   U\t<char>\t<ln_true_u>\t<ln_kn_u>\t<ln_bow1>\t<ln_bos_bi>\t<ln_eos>\n")
        fh.write("#   B\t<c1><c2>\t<ln_cond_prob>\n")
        fh.write("#   T\t<c1><c2><c3>\t<ln_cond_prob>\n")
        fh.write("#   W\t<word>\t<cohesion_bonus>\n")
        fh.write("#   X\t<L_or_R>\t<zh_char>\t<bonus>\n")
        fh.write(
            f"# Counts: U={len(unigrams)} B={len(bigrams)} T={len(trigrams)} "
            f"W={len(words)} X={len(x_rows)}\n"
        )

        for t_u, ch, k_u, b1, bos_v, eos_v in unigrams:
            fh.write(f"U\t{ch}\t{t_u:.4f}\t{k_u:.4f}\t{b1:.4f}\t{bos_v:.4f}\t{eos_v:.4f}\n")

        for pair, lp in bigrams:
            fh.write(f"B\t{pair}\t{lp:.4f}\n")

        for tri, lp in trigrams:
            fh.write(f"T\t{tri}\t{lp:.4f}\n")

        for word, w_val in words:
            fh.write(f"W\t{word}\t{w_val:.4f}\n")

        for row in x_rows:
            fh.write(row)
            fh.write("\n")

    os.replace(tmp_path, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Distill collision-aware Stolcke U/B/T/W LM from TCSKNM03 into data/zh_lm.tsv"
    )
    parser.add_argument(
        "--fivegram",
        default=default_fivegram_path(),
        help="Path to TCSKNM03 binary (defaults to data/sentence-fivegram-mobile.bin if present)",
    )
    parser.add_argument(
        "--dict",
        dest="dict_path",
        default=DEFAULT_DICT_PATH,
        help="Path to tigress.dict.yaml",
    )
    parser.add_argument(
        "--ci-dict",
        dest="ci_dict_path",
        default=DEFAULT_CI_DICT_PATH,
        help="Path to tigress_ci.dict.yaml",
    )
    parser.add_argument(
        "--existing-lm",
        default=DEFAULT_LM_PATH,
        help="Existing zh_lm.tsv (for true U and preserved X rows)",
    )
    parser.add_argument("--out", default=DEFAULT_LM_PATH, help="Output zh_lm.tsv path")
    parser.add_argument("--top-bigrams", type=int, default=DEFAULT_TOP_BIGRAMS)
    parser.add_argument("--top-trigrams", type=int, default=DEFAULT_TOP_TRIGRAMS)
    parser.add_argument("--top-words", type=int, default=DEFAULT_TOP_WORDS)
    args = parser.parse_args()

    t0 = time.time()
    fivegram_path = Path(args.fivegram)
    dict_path = Path(args.dict_path)
    ci_dict_path = Path(args.ci_dict_path)
    existing_path = Path(args.existing_lm)
    out_path = Path(args.out)

    print(f"[1/6] Loading existing U/X from {existing_path} and Tiger dicts...")
    existing_u, x_rows = load_existing_ux(existing_path)
    hijackers, tau_map, dict_char_weight, total_dict_weight = build_tiger_collision_map(dict_path)
    c_lex_pairs, words_2to5 = parse_ci_dict(ci_dict_path)
    print(
        f"      existing U={len(existing_u)}, X={len(x_rows)}, "
        f"dict_chars={len(dict_char_weight)}, H1={len(hijackers)}, "
        f"tau>0={len(tau_map)}, C_lex={len(c_lex_pairs)}, ci_words={len(words_2to5)} "
        f"({time.time() - t0:.2f}s)"
    )

    # Select top-K words from tigress_ci.dict.yaml + explicit IME terms
    sorted_ci_words = sorted(words_2to5.items(), key=lambda item: (-item[1], item[0]))
    top_words: list[tuple[str, int]] = sorted_ci_words[: args.top_words]
    top_word_set = {w for w, _ in top_words}
    for term in EXPLICIT_IME_WORDS:
        if term not in top_word_set and term in words_2to5:
            top_words.append((term, words_2to5[term]))
            top_word_set.add(term)

    print(f"[2/6] Mapping TCSKNM03 binary {fivegram_path}...")
    with fivegram_path.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            info = parse_header_and_vocab(mm, existing_u)
            vocab_count = info["vocab_count"]
            id_to_char = info["id_to_char"]
            char_to_id = info["char_to_id"]

            tau_arr = [0.0] * vocab_count
            is_hijacker = [False] * vocab_count
            for vid, ch in enumerate(id_to_char):
                if ch is not None:
                    t = tau_map.get(ch)
                    if t is not None:
                        tau_arr[vid] = t
                    if ch in hijackers:
                        is_hijacker[vid] = True

            c_lex_by_id0: list[set[int] | None] = [None] * vocab_count
            for c1, c2 in c_lex_pairs:
                id0 = char_to_id.get(c1)
                id1 = char_to_id.get(c2)
                if id0 is not None and id1 is not None:
                    s = c_lex_by_id0[id0]
                    if s is None:
                        c_lex_by_id0[id0] = {id1}
                    else:
                        s.add(id1)

            pmi_needed_by_id0: list[set[int] | None] = [None] * vocab_count
            for word, _w in top_words:
                if word in PARTICLE_SUFFIX_2CHAR:
                    continue
                for i in range(len(word) - 1):
                    id0 = char_to_id.get(word[i])
                    id1 = char_to_id.get(word[i + 1])
                    if id0 is not None and id1 is not None:
                        s = pmi_needed_by_id0[id0]
                        if s is None:
                            pmi_needed_by_id0[id0] = {id1}
                        else:
                            s.add(id1)

            print(
                f"      vocab={vocab_count}, in-vocab CJK={len(char_to_id)} "
                f"({time.time() - t0:.2f}s)"
            )

            print(f"[3/6] Running two-pass Stolcke+collision bigram selection (B={args.top_bigrams})...")
            bi_res = extract_bigrams_two_pass(
                mm,
                info,
                args.top_bigrams,
                tau_arr,
                is_hijacker,
                c_lex_by_id0,
                pmi_needed_by_id0,
            )
            print(
                f"      Selected B={len(bi_res['final_bi_list'])} "
                f"(min_I2={bi_res['min_score']:.4f}, ctx_map={len(bi_res['ctx_map'])}, "
                f"bos_bi={len(bi_res['bos_bi_ln'])}, eos_bi={len(bi_res['eos_bi_ln'])}) "
                f"({time.time() - t0:.2f}s)"
            )

            print(f"[4/6] Running exact-backoff Stolcke+collision trigram selection (T={args.top_trigrams})...")
            trigrams, tri_min = extract_trigrams_exact_backoff(
                mm,
                info,
                args.top_trigrams,
                bi_res["ctx_map"],
                bi_res["kept_bi_ln"],
                bi_res["ln_bow1"],
                tau_arr,
                is_hijacker,
            )
            print(
                f"      Selected T={len(trigrams)} (min_I3={tri_min:.4f}) "
                f"({time.time() - t0:.2f}s)"
            )
        finally:
            mm.close()

    print("[5/6] Building 7-column U rows and monotonic PMI-boosted W rows...")
    unigrams = build_unigram_rows(
        info,
        existing_u,
        dict_char_weight,
        total_dict_weight,
        bi_res["ln_bow1"],
        bi_res["bos_bow_ln"],
        bi_res["bos_bi_ln"],
        bi_res["eos_bi_ln"],
        bi_res["orig_bow_ln"],
    )
    words = build_word_rows(top_words, info, bi_res["pmi_bi_ln"], bi_res["orig_bow_ln"])
    print(
        f"      Built U={len(unigrams)}, W={len(words)} ({time.time() - t0:.2f}s)"
    )

    print(f"[6/6] Writing {out_path}...")
    write_tsv(out_path, unigrams, bi_res["final_bi_list"], trigrams, words, x_rows)
    stale_cache = out_path.parent / "core.tigerdict"
    if stale_cache.is_file():
        stale_cache.unlink()
        print(f"      Removed stale compiled cache {stale_cache}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done in {time.time() - t0:.2f}s! Wrote {out_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
