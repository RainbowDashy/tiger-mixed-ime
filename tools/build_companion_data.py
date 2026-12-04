#!/usr/bin/env python3
"""Build companion IME assets:
1. data/tiger_roots.tsv   — char -> full_code, short_code, key-annotated root split, tone pinyin
2. data/pinyin_lookup.tsv — ascii_pinyin -> text, weight, tone_pinyin (single chars + phrases)
3. data/quick_symbols.tsv — ;a..;z quick symbols + /xx slash symbols & dynamic date/time macros
"""

import os
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
HUFU_ASSETS = os.environ.get("HUFU_ASSETS_DIR", os.path.join(ROOT, "assets"))

TONE_MAP = {
    "ā": ("a", "1"), "á": ("a", "2"), "ǎ": ("a", "3"), "à": ("a", "4"),
    "ē": ("e", "1"), "é": ("e", "2"), "ě": ("e", "3"), "è": ("e", "4"),
    "ī": ("i", "1"), "í": ("i", "2"), "ǐ": ("i", "3"), "ì": ("i", "4"),
    "ō": ("o", "1"), "ó": ("o", "2"), "ǒ": ("o", "3"), "ò": ("o", "4"),
    "ū": ("u", "1"), "ú": ("u", "2"), "ǔ": ("u", "3"), "ù": ("u", "4"),
    "ǖ": ("v", "1"), "ǘ": ("v", "2"), "ǚ": ("v", "3"), "ǜ": ("v", "4"),
    "ü": ("v", ""), "ń": ("n", "2"), "ň": ("n", "3"), "ǹ": ("n", "4"),
    "ḿ": ("m", "2"),
}


def strip_tones(syl: str) -> str:
    out = []
    for ch in syl.lower():
        if ch in TONE_MAP:
            out.append(TONE_MAP[ch][0])
        elif "a" <= ch <= "z":
            out.append(ch)
    return "".join(out)


def is_pua(ch: str) -> bool:
    cp = ord(ch)
    return (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0x10FFFF)


def annotate_roots(raw_roots: str, full_code: str) -> str:
    roots = list(raw_roots)
    n = len(roots)
    fc = full_code or ""
    clen = len(fc)
    parts = []

    for idx, r in enumerate(roots):
        # Align root index to Tiger Code's "前三末主，缺四末小" rule:
        # 1 root:  Aa -> root0 gets fc
        # 2 roots: ABb -> root0 gets fc[0], root1 gets fc[1:]
        # 3 roots: ABCc -> root0 gets fc[0], root1 gets fc[1], root2 gets fc[2:]
        # 4 roots: ABCD -> root0..3 get fc[0]..fc[3]
        # >4 roots: ABCZ -> root0..2 get fc[0..3], middle roots get "", last root gets fc[3:]
        key_hint = ""
        if n == 1:
            key_hint = fc
        elif n == 2:
            key_hint = fc[0:1] if idx == 0 else fc[1:]
        elif n == 3:
            if idx == 0:
                key_hint = fc[0:1]
            elif idx == 1:
                key_hint = fc[1:2]
            else:
                key_hint = fc[2:]
        elif n == 4:
            key_hint = fc[idx:idx + 1] if idx < clen else ""
        else:
            if idx < 3 and idx < clen:
                key_hint = fc[idx:idx + 1]
            elif idx == n - 1 and clen >= 4:
                key_hint = fc[3:]

        if is_pua(r):
            if key_hint:
                parts.append(f"⟨{key_hint}根⟩")
            else:
                parts.append("⟨字根⟩")
        else:
            if key_hint:
                parts.append(f"{r}[{key_hint}]")
            else:
                parts.append(r)

    return " ".join(parts)


def main():
    # 1. Load Tiger character codes & weights from tigress.dict.yaml
    tigress_path = os.path.join(DATA_DIR, "tigress.dict.yaml")
    char_full = {}
    char_short = {}
    char_weight = {}

    in_body = False
    with open(tigress_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "...":
                in_body = True
                continue
            if not in_body or not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 3:
                continue
            text, w_str, code = cols[0], cols[1], cols[2]
            stem = cols[3] if len(cols) > 3 else ""
            if len(text) != 1:
                continue
            try:
                w = int(w_str)
            except ValueError:
                w = 0
            if w > char_weight.get(text, -1):
                char_weight[text] = w
            if len(code) >= len(char_full.get(text, "")):
                char_full[text] = code
            if len(code) == 1 and stem and len(stem) == 2:
                char_short[text] = stem
            elif len(code) >= 2:
                prev = char_short.get(text)
                if prev is None or len(code) < len(prev):
                    char_short[text] = code

    # Fill derived 2-prefix for top 7000 chars if no explicit 2-short
    top_chars = set(sorted(char_weight.keys(), key=lambda c: -char_weight[c])[:7000])
    for ch in top_chars:
        fc = char_full.get(ch, "")
        if len(fc) >= 2:
            cur_s = char_short.get(ch, "")
            if not cur_s or len(cur_s) > 2:
                char_short[ch] = fc[:2]

    # 2. Load tone pinyin annotations
    tone_py = {}
    py_note_path = os.path.join(HUFU_ASSETS, "数据", "注释", "拼音.注释")
    if os.path.isfile(py_note_path):
        with open(py_note_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                ch, py = line.split("\t", 1)
                if len(ch) == 1 and ch not in tone_py:
                    tone_py[ch] = py.strip()

    # 3. Load 虎码.拆分 and write data/tiger_roots.tsv
    raw_splits = {}
    split_path = os.path.join(HUFU_ASSETS, "数据", "拆分", "虎码.拆分")
    if os.path.isfile(split_path):
        with open(split_path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line or "\t" not in line:
                    continue
                ch, sp = line.split("\t", 1)
                if len(ch) == 1:
                    raw_splits[ch] = sp.strip()

    roots_out_path = os.path.join(DATA_DIR, "tiger_roots.tsv")
    roots_count = 0
    with open(roots_out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("# char\tfull_code\tshort_code\tannotated_split\ttone_pinyin\n")
        for ch in sorted(char_full.keys(), key=lambda c: (-char_weight.get(c, 0), c)):
            fc = char_full.get(ch, "")
            sc = char_short.get(ch, fc)
            sp = raw_splits.get(ch, "")
            ann = annotate_roots(sp, fc) if sp else fc
            tpy = tone_py.get(ch, "")
            out.write(f"{ch}\t{fc}\t{sc}\t{ann}\t{tpy}\n")
            roots_count += 1

    # 4. Build data/pinyin_lookup.tsv (single chars weighted by real frequency + multi-char phrases)
    py_entries = {}  # (pinyin, text) -> (weight, tone_hint)
    py_src_path = os.path.join(HUFU_ASSETS, "数据", "拼音反查", "拼音.txt")
    if os.path.isfile(py_src_path):
        with open(py_src_path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) < 2:
                    continue
                text = cols[0].strip()
                py = cols[1].strip().lower().replace("'", "")
                if not text or not py or not py.isalpha():
                    continue
                w_raw = int(cols[2]) if len(cols) > 2 and cols[2].isdigit() else 10
                if len(text) == 1:
                    # Boost by true Tiger char frequency so common chars always rank first!
                    real_w = max(w_raw * 100, char_weight.get(text, w_raw))
                    t_hint = tone_py.get(text, "")
                else:
                    real_w = w_raw * 1200 + 5000
                    t_hint = " ".join(tone_py.get(c, "").split(" ")[0] for c in text if c in tone_py)
                prev = py_entries.get((py, text))
                if prev is None or real_w > prev[0]:
                    py_entries[(py, text)] = (real_w, t_hint)

    # Also ensure every char with tone_py has stripped ASCII pinyin (both 'v' and 'u' for ü!)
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
            if "v" in asc:
                u_alt = asc.replace("v", "u")
                if (u_alt, ch) not in py_entries:
                    py_entries[(u_alt, ch)] = (max(1, real_w - 1), raw_syl)

    py_out_path = os.path.join(DATA_DIR, "pinyin_lookup.tsv")
    sorted_py = sorted(py_entries.items(), key=lambda kv: (kv[0][0], -kv[1][0], kv[0][1]))
    with open(py_out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("# pinyin\ttext\tweight\ttone_pinyin\n")
        for (py, text), (w, th) in sorted_py:
            out.write(f"{py}\t{text}\t{w}\t{th}\n")

    # 5. Build data/quick_symbols.tsv (;a..;z quick symbols + /xx slash symbols & dynamic macros)
    sym_rows = []
    seen_sym = set()

    def add_sym(trig: str, surf: str, label: str, order: int):
        if (trig, surf) in seen_sym:
            return
        seen_sym.add((trig, surf))
        sym_rows.append((trig, surf, label, order))

    # Built-in dynamic date/time/weekday macros first
    add_sym("/rq", "{DATE_ISO}", "当前日期 (YYYY-MM-DD)", 1)
    add_sym("/rq", "{DATE_CN}", "中文日期 (YYYY年MM月DD日)", 2)
    add_sym("/rq", "{DATE_COMPACT}", "紧凑日期 (YYYYMMDD)", 3)
    add_sym("/sj", "{TIME_HM}", "当前时间 (HH:MM)", 1)
    add_sym("/sj", "{TIME_HMS}", "精确时间 (HH:MM:SS)", 2)
    add_sym("/dt", "{DATETIME_ISO}", "日期时间", 1)
    add_sym("/xq", "{WEEKDAY_CN}", "当前星期 (星期X)", 1)
    add_sym("/xq", "{WEEKDAY_ZHOU}", "当前周几 (周X)", 2)

    # Parse 快符.txt (;a .. ;z and ;)
    kf_path = os.path.join(HUFU_ASSETS, "码表", "虎整句", "快符.txt")
    if os.path.isfile(kf_path):
        order = 1
        with open(kf_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("{"):
                    continue
                cols = line.split("\t")
                if len(cols) >= 2:
                    surf, trig = cols[0].strip(), cols[1].strip()
                    if trig == ";":
                        add_sym(";;", surf, "双击分号快符", 1)
                        add_sym(";", surf, "分号快符 (空格直出)", 1)
                    elif trig.startswith(";") or trig.startswith("/"):
                        add_sym(trig, surf, f"虎码快符 {trig}", order)
                        order += 1

    # Parse 常用符号.txt (/xx)
    cy_path = os.path.join(HUFU_ASSETS, "码表", "虎整句", "常用符号.txt")
    if os.path.isfile(cy_path):
        per_trig_ord = {}
        with open(cy_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("{"):
                    continue
                cols = line.split("\t")
                if len(cols) >= 2:
                    surf, trig = cols[0].strip(), cols[1].strip()
                    if trig.startswith("/"):
                        idx = per_trig_ord.get(trig, 10)
                        add_sym(trig, surf, f"符号 {trig}", idx)
                        per_trig_ord[trig] = idx + 1

    sym_out_path = os.path.join(DATA_DIR, "quick_symbols.tsv")
    with open(sym_out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("# trigger\tsurface\tlabel\tsort_order\n")
        for trig, surf, label, order in sym_rows:
            out.write(f"{trig}\t{surf}\t{label}\t{order}\n")

    print(f"Built tiger_roots.tsv: {roots_count} chars")
    print(f"Built pinyin_lookup.tsv: {len(sorted_py)} entries")
    print(f"Built quick_symbols.tsv: {len(sym_rows)} symbol entries")


if __name__ == "__main__":
    main()
