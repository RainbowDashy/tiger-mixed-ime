#!/usr/bin/env python3
"""Download open-source IME sentence benchmark corpora into benchmarks/external/.

Sources:
  - tyrchen/chime           : dev_suite.tsv, test_holdout.tsv (and optional 10k suites)
  - LeafHW/hufu-ime-rust    : test_sentences_100.txt, test_sentences_50k.txt
  - amzxyz/rime-wanxiang-data: base/news/novel/prose/tech.txt -> wanxiang_suite.tsv

Usage:
  python3 tools/fetch_external_benchmarks.py
  python3 tools/fetch_external_benchmarks.py --with-10k
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "benchmarks" / "external"

CHIME_BASE = "https://raw.githubusercontent.com/tyrchen/chime/main/benchmarks"
HUFU_BASE = "https://raw.githubusercontent.com/LeafHW/hufu-ime-rust/master/docs/corpus"
WANXIANG_BASE = (
    "https://raw.githubusercontent.com/amzxyz/rime-wanxiang-data/wanxiang"
    "/tools/benchmark/rime-schema-compare/data/corpus"
)

WANXIANG_FILES = ["base.txt", "news.txt", "novel.txt", "prose.txt", "tech.txt"]

# Zero-width & formatting chars that occasionally appear in scraped prose
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u3000]")
# Split paragraphs into clauses/sentences on sentence-ending punctuation or newlines
SENT_SPLIT_RE = re.compile(r"[。！？；!?\n]+")
# Punctuation to strip inside a sentence for clean Hanzi/mixed benchmarking
STRIP_PUNCT_RE = re.compile(r"[，、：“”‘’（）《》【】—…\"'·,.:;()\[\]+%]")


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "tiger-mixed-ime-bench/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def build_wanxiang_suite(out_path: Path) -> int:
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()

    for fname in WANXIANG_FILES:
        category = fname.removesuffix(".txt")
        url = f"{WANXIANG_BASE}/{fname}"
        print(f"Fetching Wanxiang {fname} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "tiger-mixed-ime-bench/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="ignore")

        text = ZERO_WIDTH_RE.sub("", text)
        for seg in SENT_SPLIT_RE.split(text):
            # Also split overly long comma-chained sentences into natural clauses
            clauses = [seg] if len(seg) <= 32 else re.split(r"[，,：:]+", seg)
            for clause in clauses:
                cleaned = STRIP_PUNCT_RE.sub("", clause).strip()
                # Keep pure-CJK or CJK-dominant clauses (skip numeric-heavy/noisy fragments)
                if not cleaned or any(ch.isdigit() for ch in cleaned):
                    continue
                if not (4 <= len(cleaned) <= 35):
                    continue
                if cleaned in seen:
                    continue
                seen.add(cleaned)
                rows.append((category, cleaned))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# category\tsentence\n")
        for cat, sent in rows:
            f.write(f"{cat}\t{sent}\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch external IME sentence benchmark suites.")
    parser.add_argument(
        "--with-10k",
        action="store_true",
        help="Also download Chime's 10k dev & holdout TSVs (~2 MB each).",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Chime
    download(f"{CHIME_BASE}/dev_suite.tsv", OUT_DIR / "chime_dev.tsv")
    download(f"{CHIME_BASE}/test_holdout.tsv", OUT_DIR / "chime_holdout.tsv")
    if args.with_10k:
        download(f"{CHIME_BASE}/dev_suite_10k.tsv", OUT_DIR / "chime_dev_10k.tsv")
        download(f"{CHIME_BASE}/test_holdout_10k.tsv", OUT_DIR / "chime_holdout_10k.tsv")

    # 2. Hufu
    download(f"{HUFU_BASE}/test_sentences_100.txt", OUT_DIR / "hufu_100.txt")
    download(f"{HUFU_BASE}/test_sentences_50k.txt", OUT_DIR / "hufu_50k.txt")

    # 3. Wanxiang
    wx_count = build_wanxiang_suite(OUT_DIR / "wanxiang_suite.tsv")
    print(f"Built benchmarks/external/wanxiang_suite.tsv ({wx_count} sentences)")
    print("Done.")


if __name__ == "__main__":
    main()
