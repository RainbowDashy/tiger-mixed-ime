#!/usr/bin/env python3
"""Build companion IME assets (`tiger_roots.tsv`, `pinyin_lookup.tsv`, `quick_symbols.tsv`)."""

from __future__ import annotations

import argparse, os
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent


def parse_rime_dict_rows(path: str | Path) -> list[list[str]]:
    in_body, rows = False, []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            if not in_body:
                in_body = raw_line.strip() == "..."
            elif (s := raw_line.rstrip("\r\n").strip()) and not s.startswith("#"):
                rows.append(s.split("\t"))
    return rows

ROOT = TOOLS_DIR.parent
DATA_DIR = ROOT / "data"
HUFU_ASSETS = Path(os.environ.get("HUFU_ASSETS_DIR", str(ROOT / "assets")))

TONE_MAP = {
    "ā": "a", "á": "a", "ǎ": "a", "à": "a", "ē": "e", "é": "e", "ě": "e", "è": "e",
    "ī": "i", "í": "i", "ǐ": "i", "ì": "i", "ō": "o", "ó": "o", "ǒ": "o", "ò": "o",
    "ū": "u", "ú": "u", "ǔ": "u", "ù": "u", "ǖ": "v", "ǘ": "v", "ǚ": "v", "ǜ": "v",
    "ü": "v", "ń": "n", "ň": "n", "ǹ": "n", "ḿ": "m",
}


def strip_tones(syl: str) -> str:
    return "".join(TONE_MAP.get(ch, ch if "a" <= ch <= "z" else "") for ch in syl.lower())


def is_pua(ch: str) -> bool:
    cp = ord(ch)
    return (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0x10FFFF)


def annotate_roots(raw_roots: str, full_code: str) -> str:
    roots, fc = list(raw_roots), full_code or ""
    n, clen = len(roots), len(fc)
    parts: list[str] = []
    for idx, r in enumerate(roots):
        if n == 1:
            hint = fc
        elif n == 2:
            hint = fc[:1] if idx == 0 else fc[1:]
        elif n == 3:
            hint = fc[:1] if idx == 0 else (fc[1:2] if idx == 1 else fc[2:])
        elif n == 4:
            hint = fc[idx : idx + 1] if idx < clen else ""
        else:
            hint = fc[idx : idx + 1] if (idx < 3 and idx < clen) else (fc[3:] if idx == n - 1 and clen >= 4 else "")
        if is_pua(r):
            parts.append(f"⟨{hint}根⟩" if hint else "⟨字根⟩")
        else:
            parts.append(f"{r}[{hint}]" if hint else r)
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build companion IME TSV assets from tigress.dict.yaml and Hufu assets.")
    ap.add_argument("--assets-dir", type=Path, default=HUFU_ASSETS)
    hufu_assets: Path = ap.parse_args().assets_dir
    char_full: dict[str, str] = {}
    char_short: dict[str, str] = {}
    char_weight: dict[str, int] = {}

    for cols in parse_rime_dict_rows(DATA_DIR / "tigress.dict.yaml"):
        if len(cols) < 3 or len(cols[0]) != 1:
            continue
        text, code = cols[0], cols[2]
        w = int(cols[1]) if cols[1].isdigit() else 0
        stem = cols[3] if len(cols) > 3 else ""
        if w > char_weight.get(text, -1):
            char_weight[text] = w
        if len(code) >= len(char_full.get(text, "")):
            char_full[text] = code
        if len(code) == 1 and len(stem) == 2:
            char_short[text] = stem
        elif len(code) >= 2 and (text not in char_short or len(code) < len(char_short[text])):
            char_short[text] = code

    for ch in sorted(char_weight, key=lambda c: -char_weight[c])[:7000]:
        fc, cur_s = char_full.get(ch, ""), char_short.get(ch, "")
        if len(fc) >= 2 and (not cur_s or len(cur_s) > 2):
            char_short[ch] = fc[:2]

    tone_py: dict[str, str] = {}
    py_note_path = hufu_assets / "数据" / "注释" / "拼音.注释"
    if py_note_path.is_file():
        for line in py_note_path.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                ch, py = line.strip().split("\t", 1)
                if len(ch) == 1 and ch not in tone_py:
                    tone_py[ch] = py.strip()

    raw_splits: dict[str, str] = {}
    split_path = hufu_assets / "数据" / "拆分" / "虎码.拆分"
    if split_path.is_file():
        for line in split_path.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                ch, sp = line.rstrip("\r\n").split("\t", 1)
                if len(ch) == 1:
                    raw_splits[ch] = sp.strip()

    roots_lines = ["# char\tfull_code\tshort_code\tannotated_split\ttone_pinyin"]
    for ch in sorted(char_full, key=lambda c: (-char_weight.get(c, 0), c)):
        fc = char_full[ch]
        sp = raw_splits.get(ch, "")
        roots_lines.append(f"{ch}\t{fc}\t{char_short.get(ch, fc)}\t{annotate_roots(sp, fc) if sp else fc}\t{tone_py.get(ch, '')}")
    (DATA_DIR / "tiger_roots.tsv").write_text("\n".join(roots_lines) + "\n", encoding="utf-8", newline="\n")

    py_entries: dict[tuple[str, str], tuple[int, str]] = {}
    py_src_path = hufu_assets / "数据" / "拼音反查" / "拼音.txt"
    if py_src_path.is_file():
        for line in py_src_path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            text, py = cols[0].strip(), cols[1].strip().lower().replace("'", "")
            if not text or not py or not py.isalpha():
                continue
            w_raw = int(cols[2]) if len(cols) > 2 and cols[2].isdigit() else 10
            if len(text) == 1:
                real_w, t_hint = max(w_raw * 100, char_weight.get(text, w_raw)), tone_py.get(text, "")
            else:
                real_w = w_raw * 1200 + 5000
                t_hint = " ".join(tone_py[c].split(" ")[0] for c in text if c in tone_py)
            if (py, text) not in py_entries or real_w > py_entries[(py, text)][0]:
                py_entries[(py, text)] = (real_w, t_hint)

    for ch, tpy in tone_py.items():
        if ch not in char_full:
            continue
        real_w = max(10, char_weight.get(ch, 10))
        for raw_syl in tpy.split():
            asc = strip_tones(raw_syl)
            if not asc:
                continue
            if (asc, ch) not in py_entries or real_w > py_entries[(asc, ch)][0]:
                py_entries[(asc, ch)] = (real_w, raw_syl)
            if "v" in asc and (u_alt := asc.replace("v", "u")) and (u_alt, ch) not in py_entries:
                py_entries[(u_alt, ch)] = (max(1, real_w - 1), raw_syl)

    sorted_py = sorted(py_entries.items(), key=lambda kv: (kv[0][0], -kv[1][0], kv[0][1]))
    py_lines = ["# pinyin\ttext\tweight\ttone_pinyin", *(f"{py}\t{txt}\t{w}\t{th}" for (py, txt), (w, th) in sorted_py)]
    (DATA_DIR / "pinyin_lookup.tsv").write_text("\n".join(py_lines) + "\n", encoding="utf-8", newline="\n")

    sym_rows: list[tuple[str, str, str, int]] = []
    seen_sym: set[tuple[str, str]] = set()

    def add_sym(trig: str, surf: str, label: str, order: int) -> None:
        if (trig, surf) not in seen_sym:
            seen_sym.add((trig, surf))
            sym_rows.append((trig, surf, label, order))

    for trig, surf, label, order in [
        ("/rq", "{DATE_ISO}", "当前日期 (YYYY-MM-DD)", 1),
        ("/rq", "{DATE_CN}", "中文日期 (YYYY年MM月DD日)", 2),
        ("/rq", "{DATE_COMPACT}", "紧凑日期 (YYYYMMDD)", 3),
        ("/sj", "{TIME_HM}", "当前时间 (HH:MM)", 1),
        ("/sj", "{TIME_HMS}", "精确时间 (HH:MM:SS)", 2),
        ("/dt", "{DATETIME_ISO}", "日期时间", 1),
        ("/xq", "{WEEKDAY_CN}", "当前星期 (星期X)", 1),
        ("/xq", "{WEEKDAY_ZHOU}", "当前周几 (周X)", 2),
    ]:
        add_sym(trig, surf, label, order)

    kf_path = hufu_assets / "码表" / "虎整句" / "快符.txt"
    if kf_path.is_file():
        order = 1
        for line in kf_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith(("#", "{")) and "\t" in s:
                surf, trig = (p.strip() for p in s.split("\t")[:2])
                if trig == ";":
                    add_sym(";;", surf, "双击分号快符", 1)
                    add_sym(";", "；", "分号快符 (空格直出)", 1)
                elif trig.startswith((";", "/")):
                    add_sym(trig, surf, f"虎码快符 {trig}", order)
                    order += 1

    cy_path = hufu_assets / "码表" / "虎整句" / "常用符号.txt"
    if cy_path.is_file():
        per_trig_ord: dict[str, int] = {}
        for line in cy_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith(("#", "{")) and "\t" in s:
                surf, trig = (p.strip() for p in s.split("\t")[:2])
                if trig.startswith("/"):
                    idx = per_trig_ord.get(trig, 10)
                    add_sym(trig, surf, f"符号 {trig}", idx)
                    per_trig_ord[trig] = idx + 1

    sym_lines = ["# trigger\tsurface\tlabel\tsort_order", *(f"{t}\t{s}\t{lb}\t{o}" for t, s, lb, o in sym_rows)]
    (DATA_DIR / "quick_symbols.tsv").write_text("\n".join(sym_lines) + "\n", encoding="utf-8", newline="\n")

    print(f"Built tiger_roots.tsv: {len(roots_lines) - 1} chars")
    print(f"Built pinyin_lookup.tsv: {len(sorted_py)} entries")
    print(f"Built quick_symbols.tsv: {len(sym_rows)} symbol entries")


if __name__ == "__main__":
    main()
