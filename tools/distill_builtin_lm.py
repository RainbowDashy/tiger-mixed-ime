#!/usr/bin/env python3
"""Distill a compact, collision-aware Stolcke-pruned U/B/T/W/X table from a
TCSKNM03 5-gram binary + Tiger dictionaries into `data/zh_lm.tsv`.

Pure Python (`struct` + `mmap`), zero external dependencies.
"""

from __future__ import annotations

import argparse
import heapq
import math
import mmap
import os
from pathlib import Path
import struct
import time

TOOLS_DIR = Path(__file__).resolve().parent


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def is_cjk_cp(cp: int) -> bool:
    """Match `crates/tiger-core/src/lm.rs::is_cjk_char`."""
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x323AF) or (0xF900 <= cp <= 0xFAFF)


def load_zh_lm_uxw(path: str | Path) -> tuple[dict[str, float], list[str], dict[str, float]]:
    p, u_map, x_rows, w_map, seen_x = Path(path), {}, [], {}, set()
    if not p.exists():
        return u_map, x_rows, w_map
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n").strip()
            if not line or line.startswith("#") or len(parts := line.split("\t")) < 3:
                continue
            tag = parts[0].strip()
            if tag == "U" and len(parts[1]) == 1 and is_cjk_cp(ord(parts[1])) and math.isfinite(val := float(parts[2].strip())):
                u_map[parts[1]] = clamp(val, -14.50, -3.60)
            elif tag == "W" and math.isfinite(val := float(parts[2].strip())):
                w_map[parts[1]] = val
            elif tag == "X" and len(parts) >= 4:
                side, ch, val_s = parts[1].strip(), parts[2], parts[3].strip()
                if side in ("L", "R") and len(ch) == 1 and math.isfinite(float(val_s)) and (side, ch) not in seen_x:
                    seen_x.add((side, ch))
                    x_rows.append(f"X\t{side}\t{ch}\t{val_s}")
    return u_map, x_rows, w_map

MAGIC = b"TCSKNM03"
TGRLM04_MAGIC = b"TGRLM04\x00"
FALLBACK_FIVEGRAM_PATH = "data/sentence-fivegram-mobile.bin"
HEADER_SIZE = 256
BUCKET_META = 40
LN10 = math.log(10.0)

DEFAULT_LM_PATH = "data/zh_lm.tsv"
DEFAULT_DICT_PATH = "data/tigress.dict.yaml"
DEFAULT_CI_DICT_PATH = "data/tigress_ci.dict.yaml"
DEFAULT_TOP_BIGRAMS = 350_000
DEFAULT_TOP_TRIGRAMS = 150_000
DEFAULT_TOP_WORDS = 60_000

DERIVED_PREFIX_TOP_CHARS = 3500
DERIVED_PREFIX_CRUISE_TOP_CHARS = 7500

PSI_MIN, PSI_MAX, PSI_STEP = -8.0, 16.0, 0.01
PSI_CAP = math.log(4.5)

SPAN_SINGLE1, SPAN_PRIMARY2, SPAN_PRIMARY3, SPAN_PRIMARY4 = 0, 1, 2, 3
SPAN_STEM2, SPAN_REDUNDANT3, SPAN_REDUNDANT4 = 4, 5, 6

CURATED_IME_BIGRAMS: dict[str, float] = {
    "用写": -3.4000, "用开": -3.4000, "上用": -3.2000,
    "虎码": -0.8000, "整句": -0.8000, "混输": -1.2000,
}

CURATED_IME_TRIGRAMS: dict[str, float] = {
    "用虎码": -0.8000, "虎码整": -0.8000, "码整句": -0.8000, "虎码输": -1.0000,
}

EXPLICIT_IME_WORDS: dict[str, float] = {
    "虎码": 2.10, "整句": 2.08, "混输": 2.00, "输入法": 2.10, "虎码整句": 2.05, "整句输入": 2.05,
    "内存": 1.68, "上下文": 1.68, "文档": 1.66, "缓存": 1.66, "延迟": 1.65, "定位": 1.65,
    "底层": 1.65, "编译": 1.65, "部署": 1.65, "索引": 1.64, "并发": 1.64, "异步": 1.64,
    "简码": 1.64, "选重": 1.64, "码表": 1.64, "安装包": 1.64, "快捷键": 1.64, "开销": 1.63,
    "对齐": 1.63, "深层": 1.63, "层级": 1.63, "全码": 1.63, "顶屏": 1.63, "分层": 1.62,
    "反查": 1.62, "候选栏": 1.62, "预编辑": 1.62,
}

PARTICLE_SUFFIX_2CHAR: frozenset[str] = frozenset(
    {"我的", "你的", "他的", "她的", "它的", "不是", "这个", "那个"}
)


def _has_tcsknm03_magic(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("rb") as fh:
            return fh.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def default_fivegram_path() -> str:
    if env_path := os.environ.get("TIGER_FIVEGRAM_BIN"):
        if _has_tcsknm03_magic(env_path):
            return env_path
    return FALLBACK_FIVEGRAM_PATH


def build_cross_lingual_anchors() -> list[tuple[str, str, float]]:
    left = [
        ("用", 1.55), ("写", 1.45), ("看", 1.40), ("调", 1.40), ("跑", 1.45), ("装", 1.40),
        ("测", 1.35), ("提", 1.30), ("合", 1.30), ("改", 1.35), ("切", 1.35), ("拉", 1.35),
        ("推", 1.35), ("配", 1.30), ("查", 1.30), ("试", 1.30), ("建", 1.25), ("发", 1.25),
        ("加", 1.30), ("删", 1.25), ("刷", 1.20), ("编", 1.20), ("打", 1.20), ("开", 1.20),
        ("关", 1.15), ("个", 1.45), ("的", 1.35), ("在", 1.45), ("和", 1.40), ("与", 1.40),
        ("或", 1.30), ("把", 1.35), ("将", 1.30), ("对", 1.30), ("给", 1.35), ("从", 1.30),
        ("到", 1.35), ("向", 1.20), ("按", 1.25), ("跟", 1.25), ("比", 1.20), ("像", 1.20),
        ("是", 1.35), ("有", 1.30), ("无", 1.05), ("持", 1.40), ("于", 1.40), ("交", 1.45),
        ("译", 1.35), ("署", 1.35), ("过", 1.25), ("入", 1.25), ("出", 1.20), ("成", 1.25),
        ("为", 1.25), ("行", 1.20), ("动", 1.20), ("级", 1.15), ("移", 1.15), ("我", 1.25),
        ("你", 1.10), ("他", 1.05), ("们", 1.15), ("这", 1.05), ("那", 1.00), ("每", 0.95),
        ("某", 0.90), ("让", 1.15), ("请", 1.15), ("帮", 1.15), ("等", 1.00),
    ]
    right = [
        ("的", 1.55), ("里", 1.45), ("中", 1.45), ("上", 1.45), ("下", 1.40), ("后", 1.35),
        ("前", 1.30), ("内", 1.30), ("外", 1.25), ("间", 1.20), ("时", 1.35), ("和", 1.40),
        ("与", 1.40), ("或", 1.35), ("及", 1.25), ("了", 1.40), ("吗", 1.30), ("呢", 1.25),
        ("吧", 1.25), ("啊", 1.10), ("是", 1.40), ("有", 1.35), ("很", 1.30), ("也", 1.35),
        ("都", 1.35), ("就", 1.30), ("还", 1.25), ("会", 1.25), ("能", 1.25), ("可", 1.25),
        ("不", 1.20), ("没", 1.20), ("已", 1.15), ("正", 1.15), ("再", 1.20), ("来", 1.30),
        ("去", 1.25), ("写", 1.40), ("跑", 1.40), ("开", 1.30), ("调", 1.30), ("测", 1.25),
        ("用", 1.25), ("做", 1.25), ("实", 1.20), ("这", 1.40), ("那", 1.25), ("一", 1.25),
        ("完", 1.25), ("好", 1.20), ("仓", 1.50), ("代", 1.45), ("服", 1.45), ("微", 1.45),
        ("接", 1.50), ("模", 1.45), ("版", 1.40), ("环", 1.35), ("配", 1.40), ("文", 1.40),
        ("项", 1.40), ("插", 1.35), ("引", 1.40), ("框", 1.40), ("平", 1.35), ("系", 1.40),
        ("包", 1.40), ("库", 1.45), ("分", 1.35), ("合", 1.30), ("端", 1.35), ("层", 1.30),
        ("侧", 1.25), ("表", 1.30), ("树", 1.20), ("图", 1.20), ("流", 1.25), ("池", 1.25),
        ("锁", 1.20), ("栈", 1.25), ("堆", 1.20), ("队", 1.25), ("列", 1.20), ("器", 1.35),
        ("机", 1.30), ("点", 1.25), ("口", 1.30), ("页", 1.30), ("面", 1.25), ("栏", 1.20),
        ("窗", 1.25), ("盘", 1.20), ("卡", 1.20), ("群", 1.30), ("集", 1.30), ("云", 1.25),
        ("网", 1.25), ("源", 1.30), ("码", 1.35), ("本", 1.30), ("档", 1.30), ("志", 1.30),
        ("错", 1.25), ("线", 1.25), ("进", 1.20), ("容", 1.25), ("镜", 1.25), ("命", 1.25),
        ("工", 1.25),
    ]
    dedup: dict[tuple[str, str], float] = {}
    for side, items in (("L", left), ("R", right)):
        for ch, bonus in items:
            dedup[(side, ch)] = round(bonus, 3)
    return [(side, ch, bonus) for (side, ch), bonus in sorted(dedup.items(), key=lambda x: (x[0][0], -x[1], x[0][1]))]


def build_psi_lut() -> list[float]:
    n = int(round((PSI_MAX - PSI_MIN) / PSI_STEP)) + 1
    lut: list[float] = []
    for i in range(n):
        d = PSI_MIN + i * PSI_STEP
        val = d - 1.0 + math.exp(-d)
        lut.append(-27.631021115928547 if val <= 1e-12 else min(PSI_CAP, math.log(val)))
    return lut


PSI_LUT: list[float] = build_psi_lut()


def build_tiger_collision_map(dict_path: Path) -> tuple[set[str], dict[str, float], dict[str, int], float]:
    lines = dict_path.read_text(encoding="utf-8").splitlines()
    in_body = not any(line.rstrip("\r").strip() == "..." for line in lines)
    in_columns = False
    columns: list[str] = []

    raw_rows: list[tuple[str, str, int, int]] = []
    char_max_weight: dict[str, int] = {}
    char_first_order: dict[str, int] = {}
    one_jian_best: list[tuple[str, int, int, str | None] | None] = [None] * 26

    for line_idx, raw_line in enumerate(lines):
        line = raw_line.rstrip("\r")
        if not in_body:
            trimmed = line.strip()
            if trimmed == "...":
                in_body = True
            elif trimmed == "columns:":
                in_columns = True
            elif in_columns:
                if trimmed.startswith("-"):
                    columns.append(trimmed[1:].strip())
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
            for i, col in enumerate(columns[: len(parts)]):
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
        ch, code = text_s.strip(), code_s.strip()
        if len(ch) != 1 or not is_cjk_cp(ord(ch)):
            continue
        if not (1 <= len(code) <= 4 and code.isascii() and code.islower() and code.isalpha()):
            continue
        weight = int(weight_s.strip()) if (weight_s and weight_s.strip().isdigit()) else 0
        if weight <= 0:
            continue

        stem_clean = None
        if stem_s is not None:
            st = stem_s.strip()
            if len(st) == 2 and st.isascii() and st.islower() and st.isalpha():
                stem_clean = st

        if weight > char_max_weight.get(ch, 0):
            char_max_weight[ch] = weight
        char_first_order.setdefault(ch, line_idx)

        if len(code) == 1:
            idx = ord(code) - ord("a")
            cur = one_jian_best[idx]
            if cur is None or weight > cur[1] or (weight == cur[1] and line_idx < cur[2]):
                one_jian_best[idx] = (ch, weight, line_idx, stem_clean)
        raw_rows.append((ch, code, weight, line_idx))

    char_official_codes: dict[str, dict[str, list[int]]] = {}
    for ch, code, weight, order in raw_rows:
        cmap = char_official_codes.setdefault(ch, {})
        if code not in cmap:
            cmap[code] = [weight, order]
        else:
            cmap[code][0] = max(cmap[code][0], weight)
            cmap[code][1] = min(cmap[code][1], order)

    one_jian_map = {
        slot[0]: (chr(ord("a") + idx), slot[3])
        for idx, slot in enumerate(one_jian_best)
        if slot is not None
    }
    char_stem2: dict[str, str | None] = {}
    for ch, (_c1, explicit_stem) in one_jian_map.items():
        if explicit_stem is not None:
            char_stem2[ch] = explicit_stem
        else:
            ge2 = sorted((len(c), v[1], c) for c, v in char_official_codes.get(ch, {}).items() if len(c) >= 2)
            char_stem2[ch] = ge2[0][2][:2] if ge2 else None

    ranked_chars = sorted(
        ((ch, w, char_first_order[ch]) for ch, w in char_max_weight.items() if w > 0),
        key=lambda item: (-item[1], item[2]),
    )
    prefix_eligible = {ch for ch, _, _ in ranked_chars[:DERIVED_PREFIX_TOP_CHARS]} | set(one_jian_map.keys())
    cruise_prefix_eligible = {
        ch for ch, _, _ in ranked_chars[DERIVED_PREFIX_TOP_CHARS:DERIVED_PREFIX_CRUISE_TOP_CHARS] if ch not in prefix_eligible
    }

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
                kind, is_explicit_short = SPAN_SINGLE1, True
            elif clen < p_len:
                kind, is_explicit_short = (SPAN_PRIMARY2 if clen == 2 else SPAN_PRIMARY3), False
            elif clen == p_len:
                kind = SPAN_PRIMARY2 if clen == 2 else (SPAN_PRIMARY3 if clen == 3 else SPAN_PRIMARY4)
                is_explicit_short = True
            else:
                kind, is_explicit_short = (SPAN_REDUNDANT3 if clen == 3 else SPAN_REDUNDANT4), False

            if (clen >= 2 and is_one_jian) or (clen < p_len and ch in prefix_eligible):
                eff_w = max_w
            elif not is_one_jian and kind in (SPAN_REDUNDANT3, SPAN_REDUNDANT4) and row_weight == max_w and row_weight > 397:
                eff_w = 256 if kind == SPAN_REDUNDANT3 else 397
            else:
                eff_w = row_weight

            seen_codes.add(code)
            by_code.setdefault(code, []).append((ch, kind, is_explicit_short, False, eff_w, order))

        min_order = min(order for _, _, order in codes)
        if is_one_jian and (stem := char_stem2.get(ch)) is not None and stem not in seen_codes:
            seen_codes.add(stem)
            by_code.setdefault(stem, []).append((ch, SPAN_STEM2, False, False, max_w, min_order))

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
                    by_code.setdefault(p2, []).append((ch, SPAN_PRIMARY2, False, is_cruise, max_w, min_order))
                if len(longest_code) == 4 and (p3 := longest_code[:3]) not in seen_codes:
                    seen_codes.add(p3)
                    p3_kind = SPAN_PRIMARY3 if p_len >= 3 else SPAN_REDUNDANT3
                    by_code.setdefault(p3, []).append(
                        (ch, p3_kind, False, is_cruise, max_w if p3_kind == SPAN_PRIMARY3 else 256, min_order)
                    )

    def sort_key(e: tuple[str, int, bool, bool, int, int]) -> tuple[int, int, int, int]:
        _ch, kind, is_exp, cruise_only, w, f_ord = e
        is_primary = 1 if kind not in (SPAN_REDUNDANT3, SPAN_REDUNDANT4) else 0
        subtier = 4 if (is_exp and w > 0) else (3 if kind == SPAN_STEM2 else (2 if not cruise_only and w > 0 else (1 if w > 0 else 0)))
        return (-is_primary, -subtier, -w, f_ord)

    hijackers: set[str] = set()
    tau: dict[str, float] = {}
    for code, entries in by_code.items():
        entries.sort(key=sort_key)
        clen = len(code)
        if clen < 2:
            continue
        is_contested = len(entries) >= 2
        if is_contested and (clen == 2 or any(e[2] for e in entries)):
            hijackers.add(entries[0][0])
        for rank, (ch, _kind, is_exp, cruise_only, _w, _f_ord) in enumerate(entries):
            bonus = 1.50 if (rank >= 1 and is_exp) else (0.85 if (rank >= 1 and clen == 2 and not cruise_only) else (0.35 if (rank == 0 and is_contested and is_exp) else 0.0))
            if bonus > tau.get(ch, 0.0):
                tau[ch] = bonus

    return hijackers, tau, char_max_weight, float(max(1, sum(char_max_weight.values())))


def parse_ci_dict(ci_path: Path) -> tuple[set[tuple[str, str]], dict[str, int]]:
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
            if len(parts) < 2 or not parts[1].strip().isdigit():
                continue
            word, weight = parts[0].strip(), int(parts[1].strip())
            if weight <= 0 or len(word) < 2 or not all(is_cjk_cp(ord(c)) for c in word):
                continue
            if weight >= 300:
                for i in range(len(word) - 1):
                    c_lex_pairs.add((word[i], word[i + 1]))
            if len(word) <= 5 and weight > words_2to5.get(word, 0):
                words_2to5[word] = weight
    return c_lex_pairs, words_2to5


def parse_header_and_vocab(mm: mmap.mmap, existing_u: dict[str, float]) -> dict:
    if len(mm) >= len(TGRLM04_MAGIC) and mm[0 : len(TGRLM04_MAGIC)] == TGRLM04_MAGIC:
        raise ValueError(
            "distill_builtin_lm.py requires a bucketed TCSKNM03 5-gram binary "
            "(e.g. data/sentence-fivegram-mobile.bin or data/tiger-fivegram-prune25m.bin), "
            "not a TGRLM04 reverse-history trie binary; pass --fivegram <tcsknm03.bin>."
        )
    if len(mm) < HEADER_SIZE or mm[0:8] != MAGIC:
        raise ValueError(f"Invalid TCSKNM03 magic header: {bytes(mm[0:8])!r}")
    version, header_size = struct.unpack_from("<II", mm, 8)
    if version not in (1, 2):
        raise ValueError(f"Unsupported TCSKNM03 version: {version}")
    declared_len = struct.unpack_from("<Q", mm, 16)[0]
    max_order, vocab_count, num_buckets, index_stride = struct.unpack_from("<IIII", mm, 24)
    if header_size != HEADER_SIZE or declared_len != len(mm) or max_order != 5 or num_buckets != 256 or index_stride == 0:
        raise ValueError("Invalid TCSKNM03 header layout")

    qbytes = 1 if version == 2 else 2
    step_div = 1e9 if version == 2 else 1e12
    vocab_off, vocab_bytes = struct.unpack_from("<QQ", mm, 40)
    unknown_id, bos_id, eos_id = struct.unpack_from("<HHH", mm, 56)
    special_ids = {unknown_id, bos_id, eos_id}
    dir_offsets = [struct.unpack_from("<Q", mm, 64 + o * 24)[0] for o in range(4)]
    quant = [
        tuple(v / d for v, d in zip(struct.unpack_from("<iIiI", mm, 160 + i * 16), (1e7, step_div, 1e7, step_div)))
        for i in range(5)
    ]

    pmin0, pstep0, _, _ = quant[0]
    id_to_char: list[str | None] = [None] * vocab_count
    char_to_id: dict[str, int] = {}
    kn_u_ln: list[float] = [-20.0] * vocab_count
    true_u_ln: list[float] = [-14.50] * vocab_count

    pos, vocab_end = vocab_off, vocab_off + vocab_bytes
    for vid in range(vocab_count):
        if pos + 2 > vocab_end:
            raise ValueError("Truncated TCSKNM03 vocab")
        tlen = struct.unpack_from("<H", mm, pos)[0]
        tok_bytes = mm[pos + 2 : pos + 2 + tlen]
        pos += 2 + tlen
        pq = mm[pos] if qbytes == 1 else struct.unpack_from("<H", mm, pos)[0]
        pos += qbytes * 2
        kn_ln_p = (pmin0 + pq * pstep0) * LN10
        kn_u_ln[vid] = kn_ln_p
        if vid in special_ids:
            continue
        try:
            tok = tok_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(tok) == 1 and is_cjk_cp(ord(tok)) and math.isfinite(kn_ln_p):
            id_to_char[vid] = tok
            char_to_id[tok] = vid
            ex_u = existing_u.get(tok)
            true_u_ln[vid] = clamp(ex_u if ex_u is not None else kn_ln_p, -14.50, -3.60)

    return {
        "qbytes": qbytes, "vocab_count": vocab_count, "unknown_id": unknown_id,
        "bos_id": bos_id, "eos_id": eos_id, "dir_offsets": dir_offsets, "quant": quant,
        "id_to_char": id_to_char, "char_to_id": char_to_id, "kn_u_ln": kn_u_ln, "true_u_ln": true_u_ln,
    }


def compute_stolcke_bow1(kept_pairs: list[tuple[int, int, float]], vocab_count: int, kn_u_ln: list[float]) -> list[float]:
    sum_p5g: dict[int, float] = {}
    sum_pkn: dict[int, float] = {}
    exp, log = math.exp, math.log
    for id0, id1, lp in kept_pairs:
        sum_p5g[id0] = sum_p5g.get(id0, 0.0) + exp(lp)
        sum_pkn[id0] = sum_pkn.get(id0, 0.0) + exp(kn_u_ln[id1])
    ln_bow1 = [0.0] * vocab_count
    for id0, s5g in sum_p5g.items():
        num = 1.0 - min(0.995, s5g)
        den = 1.0 - min(0.995, sum_pkn[id0])
        ln_bow1[id0] = log(clamp(num / den, 0.05, 2.20))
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
    qbytes, vocab_count = info["qbytes"], info["vocab_count"]
    bos_id, eos_id, dir_off = info["bos_id"], info["eos_id"], info["dir_offsets"][0]
    _pmin0, _pstep0, bmin0, bstep0 = info["quant"][0]
    pmin1, pstep1, _, _ = info["quant"][1]
    id_to_char, char_to_id = info["id_to_char"], info["char_to_id"]
    kn_u_ln, true_u_ln = info["kn_u_ln"], info["true_u_ln"]

    q_card = 1 << (8 * qbytes)
    bi_lut = [(pmin1 + q * pstep1) * LN10 for q in range(q_card)]
    bow0_lut = [0.0] + [(bmin0 + (q - 1) * bstep0) * LN10 for q in range(1, q_card)]
    succ_fmt, succ_bytes, blk_hdr = ("<HB", 3, 5) if qbytes == 1 else ("<HH", 4, 6)
    unpack_succ = struct.Struct(succ_fmt).iter_unpack
    unpack_u16 = struct.Struct("<H").unpack_from
    unpack_u64 = struct.Struct("<Q").unpack_from
    unpack_bmeta = struct.Struct("<QII").unpack_from
    mv = memoryview(mm)
    psi_lut, psi_cap = PSI_LUT, PSI_CAP
    heap_push, heap_replace = heapq.heappush, heapq.heapreplace

    def score_block_succs(
        chunk, id0: int, bow0_off: float, heap: list[tuple[float, int, float]], record_pass1: bool
    ) -> None:
        u0 = true_u_ln[id0]
        u0_bi, u0_ctx = 0.80 * u0, 0.82 * u0
        tau0_scaled = 0.90 * tau_arr[id0]
        h0 = is_hijacker[id0]
        lex_succ = c_lex_by_id0[id0]
        pmi_succ = pmi_needed_by_id0[id0] if record_pass1 else None
        key_hi = id0 << 16
        for id1, pq in unpack_succ(chunk):
            if record_pass1 and id1 == eos_id:
                eos_bi_ln[id0] = bi_lut[pq]
                continue
            if id_to_char[id1] is None:
                continue
            lp = bi_lut[pq]
            if record_pass1:
                ctx = u0_ctx + lp
                if ctx >= -16.2:
                    ctx_map[key_hi | id1] = ctx
                if pmi_succ is not None and id1 in pmi_succ:
                    pmi_bi_ln[key_hi | id1] = lp
            delta = lp - (bow0_off + kn_u_ln[id1])
            if -0.25 < delta < 0.25:
                continue
            if delta < 0.0:
                if not (h0 or is_hijacker[id1]):
                    continue
                rep = -1.39
            else:
                rep = 0.0
            psi_v = psi_cap if (delta <= -8.0 or delta >= 16.0) else psi_lut[int((delta + 8.0) * 100.0 + 0.5)]
            t1 = tau_arr[id1]
            tau_term = t1 if t1 > tau0_scaled else tau0_scaled
            lex_term = 0.55 if (lex_succ is not None and id1 in lex_succ) else 0.0
            score = u0_bi + lp + psi_v + rep + tau_term + lex_term
            if len(heap) < top_k:
                heap_push(heap, (score, key_hi | id1, lp))
            elif score > heap[0][0]:
                heap_replace(heap, (score, key_hi | id1, lp))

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
            bow_q = mm[pos + 2] if qbytes == 1 else unpack_u16(mm, pos + 2)[0]
            bow_ln = bow0_lut[bow_q]
            cnt = unpack_u16(mm, pos + 2 + qbytes)[0]
            succ_start, succ_end = pos + blk_hdr, pos + blk_hdr + cnt * succ_bytes
            pos = succ_end
            if cnt == 0:
                if id0 == bos_id:
                    bos_bow_ln = bow_ln
                elif id_to_char[id0] is not None:
                    orig_bow_ln[id0] = bow_ln
                continue
            if id0 == bos_id:
                bos_bow_ln = bow_ln
                for id1, pq in unpack_succ(mv[succ_start:succ_end]):
                    if id_to_char[id1] is not None:
                        bos_bi_ln[id1] = bi_lut[pq]
                continue
            if id_to_char[id0] is None:
                continue
            orig_bow_ln[id0] = bow_ln
            score_block_succs(mv[succ_start:succ_end], id0, 0.0, heap1, True)

    ln_bow1_p1 = compute_stolcke_bow1([(k >> 16, k & 0xFFFF, lp) for _, k, lp in heap1], vocab_count, kn_u_ln)
    del heap1

    heap2: list[tuple[float, int, float]] = []
    block_const_upper = bi_lut[-1] + psi_cap + 1.50 + 0.55
    for b in range(256):
        idx_off, idx_cnt, blk_cnt = unpack_bmeta(mm, dir_off + b * BUCKET_META + 16)
        if blk_cnt == 0 or idx_cnt == 0:
            continue
        pos = unpack_u64(mm, idx_off + 8)[0]
        while pos + blk_hdr <= idx_off:
            id0 = unpack_u16(mm, pos)[0]
            cnt = unpack_u16(mm, pos + 2 + qbytes)[0]
            succ_start, succ_end = pos + blk_hdr, pos + blk_hdr + cnt * succ_bytes
            pos = succ_end
            if cnt == 0 or id_to_char[id0] is None:
                continue
            if len(heap2) >= top_k and 0.80 * true_u_ln[id0] + block_const_upper <= heap2[0][0]:
                continue
            score_block_succs(mv[succ_start:succ_end], id0, ln_bow1_p1[id0], heap2, False)

    heap2.sort(key=lambda item: (-item[0], item[1]))
    min_score = heap2[-1][0] if heap2 else float("-inf")

    final_bi_list: list[tuple[str, float]] = []
    kept_bi_ln: dict[int, float] = {}
    final_in_vocab_pairs: list[tuple[int, int, float]] = []
    emitted_pairs: set[str] = set()
    for _sc, key, lp in heap2:
        id0, id1 = key >> 16, key & 0xFFFF
        c0, c1 = id_to_char[id0], id_to_char[id1]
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
            id0, id1 = char_to_id.get(pair[0]), char_to_id.get(pair[1])
            if id0 is not None and id1 is not None:
                kept_bi_ln[(id0 << 16) | id1] = curated
                final_in_vocab_pairs.append((id0, id1, curated))

    return {
        "final_bi_list": final_bi_list, "kept_bi_ln": kept_bi_ln,
        "ln_bow1": compute_stolcke_bow1(final_in_vocab_pairs, vocab_count, kn_u_ln),
        "bos_bow_ln": bos_bow_ln, "bos_bi_ln": bos_bi_ln, "eos_bi_ln": eos_bi_ln,
        "orig_bow_ln": orig_bow_ln, "ctx_map": ctx_map, "pmi_bi_ln": pmi_bi_ln, "min_score": min_score,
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
    qbytes, dir_off = info["qbytes"], info["dir_offsets"][1]
    pmin2, pstep2, _, _ = info["quant"][2]
    id_to_char, kn_u_ln = info["id_to_char"], info["kn_u_ln"]

    tri_lut = [(pmin2 + q * pstep2) * LN10 for q in range(1 << (8 * qbytes))]
    succ_fmt, succ_bytes, blk_hdr = ("<HB", 3, 7) if qbytes == 1 else ("<HH", 4, 8)
    unpack_succ = struct.Struct(succ_fmt).iter_unpack
    unpack_ctx = struct.Struct("<HH").unpack_from
    unpack_u16 = struct.Struct("<H").unpack_from
    unpack_u64 = struct.Struct("<Q").unpack_from
    unpack_bmeta = struct.Struct("<QII").unpack_from
    mv = memoryview(mm)
    psi_lut, psi_cap = PSI_LUT, PSI_CAP
    block_const_upper = tri_lut[-1] + psi_cap + 1.50

    heap: list[tuple[float, int, float]] = []
    heap_push, heap_replace = heapq.heappush, heapq.heapreplace
    ctx_get, bi_get = ctx_map.get, kept_bi_ln.get

    for b in range(256):
        idx_off, idx_cnt, blk_cnt = unpack_bmeta(mm, dir_off + b * BUCKET_META + 16)
        if blk_cnt == 0 or idx_cnt == 0:
            continue
        pos = unpack_u64(mm, idx_off + 8)[0]
        while pos + blk_hdr <= idx_off:
            id0, id1 = unpack_ctx(mm, pos)
            cnt = unpack_u16(mm, pos + 4 + qbytes)[0]
            succ_start, succ_end = pos + blk_hdr, pos + blk_hdr + cnt * succ_bytes
            pos = succ_end
            if cnt == 0 or (ctx := ctx_get((id0 << 16) | id1)) is None:
                continue
            if len(heap) >= top_k and ctx + block_const_upper <= heap[0][0]:
                continue
            ctx_tau = 0.80 * max(tau_arr[id0], tau_arr[id1])
            h1, bow1_c1 = is_hijacker[id1], ln_bow1[id1]
            c1_shift = id1 << 16
            key_hi = (id0 << 32) | c1_shift
            for id2, pq in unpack_succ(mv[succ_start:succ_end]):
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
                psi_v = psi_cap if (delta <= -8.0 or delta >= 16.0) else psi_lut[int((delta + 8.0) * 100.0 + 0.5)]
                t2 = tau_arr[id2]
                score = ctx + lp3 + psi_v + rep + (t2 if t2 > ctx_tau else ctx_tau)
                if len(heap) < top_k:
                    heap_push(heap, (score, key_hi | id2, lp3))
                elif score > heap[0][0]:
                    heap_replace(heap, (score, key_hi | id2, lp3))

    min_score = heap[0][0] if heap else float("-inf")
    heap.sort(key=lambda item: (-item[0], item[1]))
    final_tri_list: list[tuple[str, float]] = []
    emitted: set[str] = set()
    for _sc, key, lp3 in heap:
        c0, c1, c2 = id_to_char[(key >> 32) & 0xFFFF], id_to_char[(key >> 16) & 0xFFFF], id_to_char[key & 0xFFFF]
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
    id_to_char, kn_u_ln, true_u_ln = info["id_to_char"], info["kn_u_ln"], info["true_u_ln"]
    eos_kn_ln = kn_u_ln[info["eos_id"]]
    rows: list[tuple[float, str, float, float, float, float]] = []
    seen: set[str] = set()
    for vid, ch in enumerate(id_to_char):
        if ch is None:
            continue
        seen.add(ch)
        k_u = kn_u_ln[vid]
        rows.append((
            true_u_ln[vid], ch, k_u, ln_bow1[vid],
            bos_bi_ln.get(vid, bos_bow_ln + k_u),
            eos_bi_ln.get(vid, orig_bow_ln[vid] + eos_kn_ln),
        ))
    for ch in (set(existing_u.keys()) | set(dict_char_weight.keys())) - seen:
        t_u = clamp(existing_u[ch], -14.50, -3.60) if ch in existing_u else clamp(math.log(max(dict_char_weight.get(ch, 1), 1) / total_dict_weight), -14.50, -3.60)
        k_u = clamp(0.30 * t_u - 6.40, -10.80, -8.80)
        rows.append((t_u, ch, k_u, 0.0, max(-14.50, bos_bow_ln + k_u), -4.5))
    rows.sort(key=lambda item: (-item[0], item[1]))
    return rows


def build_word_rows(
    top_words: list[tuple[str, int]], info: dict, pmi_bi_ln: dict[int, float], orig_bow_ln: list[float]
) -> list[tuple[str, float]]:
    char_to_id, kn_u_ln = info["char_to_id"], info["kn_u_ln"]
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
            for i in range(wlen - 1):
                id0, id1 = char_to_id.get(word[i]), char_to_id.get(word[i + 1])
                if id0 is not None and id1 is not None:
                    lp = pmi_bi_ln.get((id0 << 16) | id1)
                    if lp is None:
                        lp = orig_bow_ln[id0] + kn_u_ln[id1]
                    pmi_sum += lp - kn_u_ln[id1]
            delta_pmi = clamp(0.055 * (pmi_sum / (wlen - 1) - 2.60), 0.0, 0.24)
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
            "# Distilled from TCSKNM03 5-gram via Two-Pass Stolcke Log-RE + Tiger Collision Map\n"
            "# Record types:\n"
            "#   U\t<char>\t<ln_true_u>\t<ln_kn_u>\t<ln_bow1>\t<ln_bos_bi>\t<ln_eos>\n"
            "#   B\t<c1><c2>\t<ln_cond_prob>\n"
            "#   T\t<c1><c2><c3>\t<ln_cond_prob>\n"
            "#   W\t<word>\t<cohesion_bonus>\n"
            "#   X\t<L_or_R>\t<zh_char>\t<bonus>\n"
            f"# Counts: U={len(unigrams)} B={len(bigrams)} T={len(trigrams)} W={len(words)} X={len(x_rows)}\n"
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
            fh.write(f"{row}\n")
    os.replace(tmp_path, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Distill collision-aware Stolcke U/B/T/W LM from TCSKNM03 into data/zh_lm.tsv")
    parser.add_argument("--fivegram", default=default_fivegram_path(), help="Path to TCSKNM03 binary")
    parser.add_argument("--dict", dest="dict_path", default=DEFAULT_DICT_PATH, help="Path to tigress.dict.yaml")
    parser.add_argument("--ci-dict", dest="ci_dict_path", default=DEFAULT_CI_DICT_PATH, help="Path to tigress_ci.dict.yaml")
    parser.add_argument("--existing-lm", default=DEFAULT_LM_PATH, help="Existing zh_lm.tsv (for true U and X rows)")
    parser.add_argument("--out", default=DEFAULT_LM_PATH, help="Output zh_lm.tsv path")
    parser.add_argument("--top-bigrams", type=int, default=DEFAULT_TOP_BIGRAMS)
    parser.add_argument("--top-trigrams", type=int, default=DEFAULT_TOP_TRIGRAMS)
    parser.add_argument("--top-words", type=int, default=DEFAULT_TOP_WORDS)
    args = parser.parse_args()

    t0 = time.time()
    fivegram_path, dict_path, ci_dict_path = Path(args.fivegram), Path(args.dict_path), Path(args.ci_dict_path)
    existing_path, out_path = Path(args.existing_lm), Path(args.out)

    print(f"[1/6] Loading existing U/X from {existing_path} and Tiger dicts...")
    existing_u, x_rows, _ = load_zh_lm_uxw(existing_path)
    if not x_rows:
        x_rows = [f"X\t{side}\t{ch}\t{bonus:.4f}" for side, ch, bonus in build_cross_lingual_anchors()]
    hijackers, tau_map, dict_char_weight, total_dict_weight = build_tiger_collision_map(dict_path)
    c_lex_pairs, words_2to5 = parse_ci_dict(ci_dict_path)

    top_words = sorted(words_2to5.items(), key=lambda item: (-item[1], item[0]))[: args.top_words]
    top_word_set = {w for w, _ in top_words}
    for term in EXPLICIT_IME_WORDS:
        if term not in top_word_set and term in words_2to5:
            top_words.append((term, words_2to5[term]))
            top_word_set.add(term)

    print(f"[2/6] Mapping TCSKNM03 binary {fivegram_path}...")
    if not fivegram_path.is_file():
        raise FileNotFoundError(
            f"Missing TCSKNM03 5-gram binary {fivegram_path}; pass --fivegram <tcsknm03.bin> "
            f"(e.g. {FALLBACK_FIVEGRAM_PATH} or data/tiger-fivegram-prune25m.bin)."
        )
    with fivegram_path.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            info = parse_header_and_vocab(mm, existing_u)
            vocab_count, id_to_char, char_to_id = info["vocab_count"], info["id_to_char"], info["char_to_id"]
            tau_arr = [tau_map.get(ch, 0.0) if ch is not None else 0.0 for ch in id_to_char]
            is_hijacker = [bool(ch is not None and ch in hijackers) for ch in id_to_char]

            c_lex_by_id0: list[set[int] | None] = [None] * vocab_count
            for c1, c2 in c_lex_pairs:
                id0, id1 = char_to_id.get(c1), char_to_id.get(c2)
                if id0 is not None and id1 is not None:
                    if c_lex_by_id0[id0] is None:
                        c_lex_by_id0[id0] = {id1}
                    else:
                        c_lex_by_id0[id0].add(id1)

            pmi_needed_by_id0: list[set[int] | None] = [None] * vocab_count
            for word, _w in top_words:
                if word in PARTICLE_SUFFIX_2CHAR:
                    continue
                for i in range(len(word) - 1):
                    id0, id1 = char_to_id.get(word[i]), char_to_id.get(word[i + 1])
                    if id0 is not None and id1 is not None:
                        if pmi_needed_by_id0[id0] is None:
                            pmi_needed_by_id0[id0] = {id1}
                        else:
                            pmi_needed_by_id0[id0].add(id1)

            print(f"[3/6] Running two-pass Stolcke+collision bigram selection (B={args.top_bigrams})...")
            bi_res = extract_bigrams_two_pass(mm, info, args.top_bigrams, tau_arr, is_hijacker, c_lex_by_id0, pmi_needed_by_id0)
            print(f"[4/6] Running exact-backoff Stolcke+collision trigram selection (T={args.top_trigrams})...")
            trigrams, _ = extract_trigrams_exact_backoff(
                mm, info, args.top_trigrams, bi_res["ctx_map"], bi_res["kept_bi_ln"], bi_res["ln_bow1"], tau_arr, is_hijacker
            )
        finally:
            mm.close()

    print("[5/6] Building 7-column U rows and monotonic PMI-boosted W rows...")
    unigrams = build_unigram_rows(
        info, existing_u, dict_char_weight, total_dict_weight,
        bi_res["ln_bow1"], bi_res["bos_bow_ln"], bi_res["bos_bi_ln"], bi_res["eos_bi_ln"], bi_res["orig_bow_ln"],
    )
    words = build_word_rows(top_words, info, bi_res["pmi_bi_ln"], bi_res["orig_bow_ln"])

    print(f"[6/6] Writing {out_path}...")
    write_tsv(out_path, unigrams, bi_res["final_bi_list"], trigrams, words, x_rows)
    stale_cache = out_path.parent / "core.tigerdict"
    if stale_cache.is_file():
        stale_cache.unlink()
    print(f"Done in {time.time() - t0:.2f}s! Wrote {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
