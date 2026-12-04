#!/usr/bin/env python3
"""Distill a compact, real-corpus Kneser-Ney U/B/T table from a TCSKNM03 5-gram
binary into `data/zh_lm.tsv`, while preserving all existing `W` and `X` rows.

Pure Python (`struct` + `mmap`), zero external dependencies.
"""

from __future__ import annotations

import argparse
import heapq
import math
import mmap
import os
import struct
import sys
import time
from pathlib import Path

MAGIC = b"TCSKNM03"
HEADER_SIZE = 256
BUCKET_META = 40
LN10 = math.log(10.0)

DEFAULT_FIVEGRAM = "/Users/p0ny/Library/Rime/models/sentence-fivegram-mobile.bin"
DEFAULT_LM_PATH = "data/zh_lm.tsv"
DEFAULT_TOP_BIGRAMS = 350_000
DEFAULT_TOP_TRIGRAMS = 150_000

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


def is_cjk_char(cp: int) -> bool:
    """Matches `crates/tiger-core/src/lm.rs::is_cjk_char` exactly."""
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )


def load_existing_uwx(path: Path) -> tuple[dict[str, float], list[str], list[str]]:
    """Read and preserve all existing U (true-frequency unigrams), W (word cohesion),
    and X (cross-lingual) rows from `data/zh_lm.tsv`.

    Why preserve existing U? In `TCSKNM03`, unigram scores are Kneser-Ney
    *continuation* probabilities (compressed so common chars like `的` are -6.74
    and rare chars like `寅` are -9.33), whereas `ZhLm::score_zh_char` uses `U`
    as true unigram `ln P(c)` for BOS scoring, interpolation, and backoff.
    True `ln P(c)` also gives much better joint-importance ranking for B/T!
    """
    u_map: dict[str, float] = {}
    w_rows: list[str] = []
    x_rows: list[str] = []
    if not path.exists():
        raise FileNotFoundError(f"Existing LM TSV not found: {path}")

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
                    u_map[ch] = val
            elif tag == "W":
                # Validate finite float
                val = float(parts[2].strip())
                if math.isfinite(val):
                    w_rows.append(f"W\t{parts[1].strip()}\t{parts[2].strip()}")
            elif tag == "X" and len(parts) >= 4:
                side = parts[1].strip()
                ch = parts[2]
                val = float(parts[3].strip())
                if side in ("L", "R") and len(ch) == 1 and math.isfinite(val):
                    x_rows.append(f"X\t{side}\t{ch}\t{parts[3].strip()}")
    return u_map, w_rows, x_rows


def parse_header_and_vocab(mm: mmap.mmap, existing_u: dict[str, float]):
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

    quant: list[tuple[float, float]] = []
    for i in range(5):
        pmin_raw, pstep_raw, _bmin_raw, _bstep_raw = struct.unpack_from("<iIiI", mm, 160 + i * 16)
        quant.append((pmin_raw / 1e7, pstep_raw / step_div))

    # Precompute ln(prob) lookup tables when qbytes == 1
    pmin0, pstep0 = quant[0]
    id_to_char: list[str | None] = [None] * vocab_count
    uni_ln: list[float] = [-20.0] * vocab_count
    merged_u: dict[str, float] = dict(existing_u)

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
        uni_ln[vid] = kn_ln_p

        if vid in special_ids:
            continue
        try:
            tok = tok_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(tok) == 1 and is_cjk_char(ord(tok)) and math.isfinite(kn_ln_p):
            id_to_char[vid] = tok
            true_ln_p = existing_u.get(tok)
            if true_ln_p is not None:
                uni_ln[vid] = true_ln_p
            else:
                # Supplement CJK chars absent from existing_u using TCSKNM03 unigram
                merged_u[tok] = kn_ln_p

    cjk_unigrams: list[tuple[float, str]] = [(ln_p, ch) for ch, ln_p in merged_u.items()]
    cjk_unigrams.sort(key=lambda item: (-item[0], item[1]))

    return {
        "qbytes": qbytes,
        "vocab_count": vocab_count,
        "dir_offsets": dir_offsets,
        "quant": quant,
        "id_to_char": id_to_char,
        "uni_ln": uni_ln,
        "cjk_unigrams": cjk_unigrams,
    }


def extract_bigrams(
    mm: mmap.mmap,
    info: dict,
    top_k: int,
    bi_joint_cutoff: float,
) -> tuple[list[tuple[float, int, int, float]], dict[int, float]]:
    """Scan order-2 buckets for top-K CJK bigrams by joint importance:
    `uni_ln[c1] + bi_ln(c2 | c1)`.

    Also returns `bi_joint_map[(id0 << 16) | id1] = joint_ln` for all CJK bigrams
    with `joint_ln >= bi_joint_cutoff`, used for exact trigram joint ranking.
    """
    qbytes = info["qbytes"]
    dir_off = info["dir_offsets"][0]
    pmin, pstep = info["quant"][1]
    id_to_char: list[str | None] = info["id_to_char"]
    uni_ln: list[float] = info["uni_ln"]

    if qbytes == 1:
        bi_lut = [(pmin + q * pstep) * LN10 for q in range(256)]
        max_bi_ln = bi_lut[255]
        succ_fmt = "<HB"
        succ_bytes = 3
        blk_hdr = 2 + 1 + 2
    else:
        bi_lut = None
        max_bi_ln = (pmin + 65535 * pstep) * LN10
        succ_fmt = "<HH"
        succ_bytes = 4
        blk_hdr = 2 + 2 + 2

    unpack_succ = struct.Struct(succ_fmt).iter_unpack
    unpack_u16 = struct.Struct("<H").unpack_from
    unpack_u64 = struct.Struct("<Q").unpack_from
    unpack_bmeta = struct.Struct("<QII").unpack_from

    heap: list[tuple[float, int, float]] = []
    heap_push = heapq.heappush
    heap_replace = heapq.heapreplace
    bi_joint_map: dict[int, float] = {}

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

            if id_to_char[id0] is None or cnt == 0:
                continue

            u0 = uni_ln[id0]
            min_needed = heap[0][0] if len(heap) >= top_k else -1e30
            eff_cutoff = bi_joint_cutoff if bi_joint_cutoff < min_needed else min_needed
            if u0 + max_bi_ln < eff_cutoff:
                continue

            key_hi = id0 << 16
            chunk = memoryview(mm)[succ_start:succ_end]
            if bi_lut is not None:
                for id1, pq in unpack_succ(chunk):
                    if id_to_char[id1] is None:
                        continue
                    bi_ln = bi_lut[pq]
                    joint = u0 + bi_ln
                    if joint >= bi_joint_cutoff:
                        bi_joint_map[key_hi | id1] = joint
                    if len(heap) < top_k:
                        heap_push(heap, (joint, key_hi | id1, bi_ln))
                    elif joint > heap[0][0]:
                        heap_replace(heap, (joint, key_hi | id1, bi_ln))
            else:
                for id1, pq in unpack_succ(chunk):
                    if id_to_char[id1] is None:
                        continue
                    bi_ln = (pmin + pq * pstep) * LN10
                    joint = u0 + bi_ln
                    if joint >= bi_joint_cutoff:
                        bi_joint_map[key_hi | id1] = joint
                    if len(heap) < top_k:
                        heap_push(heap, (joint, key_hi | id1, bi_ln))
                    elif joint > heap[0][0]:
                        heap_replace(heap, (joint, key_hi | id1, bi_ln))

    heap.sort(key=lambda item: (-item[0], item[1]))
    results = [(joint, key >> 16, key & 0xFFFF, bi_ln) for joint, key, bi_ln in heap]
    return results, bi_joint_map


def extract_trigrams(
    mm: mmap.mmap,
    info: dict,
    top_k: int,
    bi_joint_map: dict[int, float],
) -> tuple[list[tuple[float, int, int, int, float]], float]:
    """Scan order-3 buckets for top-K CJK trigrams by joint importance:
    `uni_ln[c1] + bi_ln(c2 | c1) + tri_ln(c3 | c1, c2)`.
    """
    qbytes = info["qbytes"]
    dir_off = info["dir_offsets"][1]
    pmin, pstep = info["quant"][2]
    id_to_char: list[str | None] = info["id_to_char"]

    if qbytes == 1:
        tri_lut = [(pmin + q * pstep) * LN10 for q in range(256)]
        max_tri_ln = tri_lut[255]
        succ_fmt = "<HB"
        succ_bytes = 3
        blk_hdr = 4 + 1 + 2
    else:
        tri_lut = None
        max_tri_ln = (pmin + 65535 * pstep) * LN10
        succ_fmt = "<HH"
        succ_bytes = 4
        blk_hdr = 4 + 2 + 2

    unpack_succ = struct.Struct(succ_fmt).iter_unpack
    unpack_ctx = struct.Struct("<HH").unpack_from
    unpack_u16 = struct.Struct("<H").unpack_from
    unpack_u64 = struct.Struct("<Q").unpack_from
    unpack_bmeta = struct.Struct("<QII").unpack_from

    heap: list[tuple[float, int, float]] = []
    heap_push = heapq.heappush
    heap_replace = heapq.heapreplace
    bi_get = bi_joint_map.get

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
            bi_joint = bi_get((id0 << 16) | id1)
            if bi_joint is None:
                continue

            if len(heap) >= top_k and bi_joint + max_tri_ln <= heap[0][0]:
                continue

            key_hi = (id0 << 32) | (id1 << 16)
            chunk = memoryview(mm)[succ_start:succ_end]
            if tri_lut is not None:
                for id2, pq in unpack_succ(chunk):
                    if id_to_char[id2] is None:
                        continue
                    tri_ln = tri_lut[pq]
                    joint = bi_joint + tri_ln
                    if len(heap) < top_k:
                        heap_push(heap, (joint, key_hi | id2, tri_ln))
                    elif joint > heap[0][0]:
                        heap_replace(heap, (joint, key_hi | id2, tri_ln))
            else:
                for id2, pq in unpack_succ(chunk):
                    if id_to_char[id2] is None:
                        continue
                    tri_ln = (pmin + pq * pstep) * LN10
                    joint = bi_joint + tri_ln
                    if len(heap) < top_k:
                        heap_push(heap, (joint, key_hi | id2, tri_ln))
                    elif joint > heap[0][0]:
                        heap_replace(heap, (joint, key_hi | id2, tri_ln))

    min_score = heap[0][0] if heap else -1e30
    heap.sort(key=lambda item: (-item[0], item[1]))
    results = [
        (joint, (key >> 32) & 0xFFFF, (key >> 16) & 0xFFFF, key & 0xFFFF, tri_ln)
        for joint, key, tri_ln in heap
    ]
    return results, min_score


def write_tsv(
    out_path: Path,
    unigrams: list[tuple[float, str]],
    bigrams: list[tuple[float, int, int, float]],
    trigrams: list[tuple[float, int, int, int, float]],
    w_rows: list[str],
    x_rows: list[str],
    id_to_char: list[str | None],
) -> None:
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Tiger Mixed IME - Chinese Statistical Language Model & Cross-Lingual Collocations\n")
        fh.write("# Distilled from TCSKNM03 real-corpus Kneser-Ney 5-gram (U/B/T) + preserved W/X\n")
        fh.write("# Record types:\n")
        fh.write("#   U\t<char>\t<ln_prob>\n")
        fh.write("#   B\t<c1><c2>\t<ln_cond_prob>\n")
        fh.write("#   T\t<c1><c2><c3>\t<ln_cond_prob>\n")
        fh.write("#   W\t<word>\t<cohesion_bonus>\n")
        fh.write("#   X\t<L_or_R>\t<zh_char>\t<bonus>\n")
        # Apply tiny curated IME / cross-lingual skip-bigram overlay (max with KN prob)
        bi_emitted: set[str] = set()
        bi_lines: list[str] = []
        for _joint, id0, id1, bi_ln in bigrams:
            c0 = id_to_char[id0]
            c1 = id_to_char[id1]
            if c0 is not None and c1 is not None and math.isfinite(bi_ln):
                pair = c0 + c1
                curated = CURATED_IME_BIGRAMS.get(pair)
                if curated is not None and curated > bi_ln:
                    bi_ln = curated
                bi_emitted.add(pair)
                bi_lines.append(f"B\t{pair}\t{bi_ln:.4f}\n")
        for pair, curated in CURATED_IME_BIGRAMS.items():
            if pair not in bi_emitted:
                bi_lines.append(f"B\t{pair}\t{curated:.4f}\n")

        tri_emitted: set[str] = set()
        tri_lines: list[str] = []
        for _joint, id0, id1, id2, tri_ln in trigrams:
            c0 = id_to_char[id0]
            c1 = id_to_char[id1]
            c2 = id_to_char[id2]
            if c0 is not None and c1 is not None and c2 is not None and math.isfinite(tri_ln):
                tri = c0 + c1 + c2
                curated = CURATED_IME_TRIGRAMS.get(tri)
                if curated is not None and curated > tri_ln:
                    tri_ln = curated
                tri_emitted.add(tri)
                tri_lines.append(f"T\t{tri}\t{tri_ln:.4f}\n")
        for tri, curated in CURATED_IME_TRIGRAMS.items():
            if tri not in tri_emitted:
                tri_lines.append(f"T\t{tri}\t{curated:.4f}\n")

        fh.write(
            f"# Counts: U={len(unigrams)} B={len(bi_lines)} T={len(tri_lines)} "
            f"W={len(w_rows)} X={len(x_rows)}\n"
        )

        for ln_p, ch in unigrams:
            fh.write(f"U\t{ch}\t{ln_p:.4f}\n")

        fh.writelines(bi_lines)
        fh.writelines(tri_lines)

        for row in w_rows:
            fh.write(row)
            fh.write("\n")

        for row in x_rows:
            fh.write(row)
            fh.write("\n")

    os.replace(tmp_path, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Distill compact real-corpus U/B/T LM from TCSKNM03 into data/zh_lm.tsv"
    )
    parser.add_argument("--fivegram", default=DEFAULT_FIVEGRAM, help="Path to TCSKNM03 binary")
    parser.add_argument("--existing-lm", default=DEFAULT_LM_PATH, help="Existing zh_lm.tsv (for W/X)")
    parser.add_argument("--out", default=DEFAULT_LM_PATH, help="Output zh_lm.tsv path")
    parser.add_argument("--top-bigrams", type=int, default=DEFAULT_TOP_BIGRAMS)
    parser.add_argument("--top-trigrams", type=int, default=DEFAULT_TOP_TRIGRAMS)
    parser.add_argument(
        "--bi-joint-cutoff",
        type=float,
        default=-21.0,
        help="Minimum bigram joint ln-prob kept for exact trigram ranking",
    )
    args = parser.parse_args()

    t0 = time.time()
    fivegram_path = Path(args.fivegram)
    existing_path = Path(args.existing_lm)
    out_path = Path(args.out)

    print(f"[1/5] Loading preserved U/W/X rows from {existing_path}...")
    existing_u, w_rows, x_rows = load_existing_uwx(existing_path)
    print(
        f"      Preserved U={len(existing_u)}, W={len(w_rows)}, X={len(x_rows)} "
        f"({time.time() - t0:.2f}s)"
    )

    print(f"[2/5] Mapping TCSKNM03 binary {fivegram_path}...")
    with fivegram_path.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            info = parse_header_and_vocab(mm, existing_u)
            print(
                f"      vocab={info['vocab_count']}, CJK unigrams={len(info['cjk_unigrams'])} "
                f"({time.time() - t0:.2f}s)"
            )

            print(f"[3/5] Extracting top {args.top_bigrams} CJK bigrams by joint importance...")
            bigrams, bi_joint_map = extract_bigrams(
                mm, info, args.top_bigrams, args.bi_joint_cutoff
            )
            bi_min = bigrams[-1][0] if bigrams else float("-inf")
            print(
                f"      Selected B={len(bigrams)} (min_joint={bi_min:.4f}, "
                f"bi_joint_map={len(bi_joint_map)}) ({time.time() - t0:.2f}s)"
            )

            print(f"[4/5] Extracting top {args.top_trigrams} CJK trigrams by joint importance...")
            trigrams, tri_min = extract_trigrams(mm, info, args.top_trigrams, bi_joint_map)
            print(
                f"      Selected T={len(trigrams)} (min_joint={tri_min:.4f}) "
                f"({time.time() - t0:.2f}s)"
            )
            if tri_min <= args.bi_joint_cutoff:
                print(
                    f"      WARNING: tri_min ({tri_min:.4f}) <= bi_joint_cutoff "
                    f"({args.bi_joint_cutoff:.4f}); re-run with a lower --bi-joint-cutoff "
                    f"for exact top-K trigrams.",
                    file=sys.stderr,
                )
        finally:
            mm.close()

    print(f"[5/5] Writing {out_path}...")
    write_tsv(
        out_path,
        info["cjk_unigrams"],
        bigrams,
        trigrams,
        w_rows,
        x_rows,
        info["id_to_char"],
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done in {time.time() - t0:.2f}s! Wrote {out_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
