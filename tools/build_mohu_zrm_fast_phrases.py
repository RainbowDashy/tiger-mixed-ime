#!/usr/bin/env python3
"""Generate data/mohu_zrm_fast_phrases.tsv from local Rime Mohu ZRM sources.

Ports original Mohu ZRM (魔虎·自然码) 简快码 (short-code quick phrases) strictly
isolated to `InputScheme::MohuZrm`, faithful to `mohu_zrm.dict.yaml`,
`mohu_zrm.schema.yaml` (default `动词` mode), and `mohu_express_translator.lua`
(v0.18.0 `composition_yields_to_secondary`):

1. 1-key (`g/h/j/k/m`):
   - All 5 original Mohu 1-key quick words (`感觉/还是/觉得/可以/没有`) pinned at
     `pin_slot = 2` so Mohu's 1-key single chars (`个/和/就/可/没`) stay `#1`.
2. 2-key (all multi-char rows from `mohu_zrm.dict.yaml`):
   - `pin_slot = 1` when `mohu_zrm.dict.yaml` is word-first (225 non-syllable
     ZRM initial pairs like `ab->啊不`, `cx->才行/操作系统`, `fs->发送/文件系统`,
     `hm->还没/后面/还没有`, plus 5 explicit word-first codes `cz/df/vy/vz/zj`).
   - `pin_slot = 2` when `mohu_zrm.dict.yaml` is char-first (`bc->保存`,
     `bh->不会`, `bj->比较/毕竟/背景`, `bn->不能`, etc.), keeping the single char `#1`.
3. 3-key (curated from `mohu_zrm.dict.yaml`, max 3 per code):
   - Includes all 2-char words (`nal->哪里`, `bbd->不必`), all 4+-char / mixed-ASCII
     entries (`ppt->PPT/PowerPoint`, `wrd->Word`, `eks->Excel`, `ofs->Office`,
     `knt->Keynote`, `ejw->二进制文件`), and all 3-char phrases attested in
     `data/zh_lm.tsv` (`W` table) or `data/tigress_ci.dict.yaml` (`weight >= 200`).
   - `pin_slot = 2` if `mohu_zrm.dict.yaml` puts a single char first OR if the code
     is a tech English word in `data/en_lexicon.tsv` whose top Mohu entry is not an
     ASCII/mixed expansion (`cli/cpu/gpu/gui/llm/sdk/sql/url/usb/ssd`), else `pin_slot = 1`.
4. 4-key (`len(text) > 2`, curated from `mohu_zrm.dict.yaml`, max 2 per code):
   - Includes all 3-char entries (`smdb->什么都`, `vmdo->这么多`, `vmda->这么大`,
     `vmdm->这么点`) and all >2-char idioms/phrases attested in `data/zh_lm.tsv` or
     `data/tigress_ci.dict.yaml` (`weight >= 200`).
   - Matches original Mohu 0.18.0 `动词` mode:
     * `pin_slot = 2` (secondary `⚡️` candidate after `#1`) whenever the 4-key code
       collides with ANY 2-char ZRM word (`mohu_zrm_word2_codes.lua` or `zh_lm.tsv`
       2-char ZRM pairs), ANY 4-key single char (`mohu_zrm.dict.yaml` /
       `data/mohu_zrm.dict.yaml`), or ANY English word in `data/en_lexicon.tsv`.
     * `pin_slot = 1` when no 2-char ZRM word, 4-key single char, or English word
       collides (e.g. `zusu->综上所述`, `zvyd->最重要的`, `smdb->什么都`,
       `vmdo->这么多`, `lmsd->两面三刀`, `figx->非常感谢`, `wlrh->无论如何`).
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RIME_DIR = Path.home() / "Library" / "Rime"

DEFAULT_DICT_YAML = RIME_DIR / "mohu_zrm.dict.yaml"
DEFAULT_WORD2_LUA = RIME_DIR / "lua" / "mohu_zrm_word2_codes.lua"
DEFAULT_OUTPUT = DATA_DIR / "mohu_zrm_fast_phrases.tsv"


def is_lower_ascii(s: str) -> bool:
    return bool(s) and s.isascii() and s.isalpha() and s.islower()


def has_ascii_alnum(s: str) -> bool:
    return any(ch.isascii() and ch.isalnum() for ch in s)


def load_word2_codes(
    lua_path: Path,
    mohu_dict_path: Path,
    zh_lm_path: Path,
    allow_missing_word2_lua: bool = False,
) -> set[str]:
    """Load 4-key codes that form valid 2-char ZRM words from Rime lua + zh_lm.tsv."""
    w2_codes: set[str] = set()
    if lua_path.is_file():
        raw = lua_path.read_text(encoding="utf-8")
        parts = raw.split('"')
        if len(parts) >= 2:
            w2_codes.update(c for c in parts[1].split() if len(c) == 4 and is_lower_ascii(c))
    elif allow_missing_word2_lua:
        print(
            f"warning: --word2-lua not found at {lua_path}; falling back to zh_lm.tsv 2-char pairs only",
            file=sys.stderr,
        )
    else:
        raise SystemExit(
            f"error: mohu_zrm_word2_codes.lua not found at {lua_path} "
            "(pass --allow-missing-word2-lua to proceed with zh_lm.tsv 2-char pairs only)"
        )

    # Also union with 2-char words in zh_lm.tsv using active MohuZrm YY readings so
    # collisions with our own decoder's 2-char words are guaranteed covered.
    yy_by_ch: dict[str, set[str]] = collections.defaultdict(set)
    if mohu_dict_path.is_file():
        for line in mohu_dict_path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) >= 3 and len(p[2]) >= 2 and p[1].isdigit() and int(p[1]) > 1:
                yy_by_ch[p[0]].add(p[2][:2])

    if zh_lm_path.is_file():
        for line in zh_lm_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("W\t"):
                continue
            p = line.split("\t")
            if len(p) >= 3 and len(p[1]) == 2:
                w = p[1]
                for c1 in yy_by_ch.get(w[0], ()):
                    for c2 in yy_by_ch.get(w[1], ()):
                        w2_codes.add(c1 + c2)

    return w2_codes


def load_our_active_char_codes(mohu_dict_path: Path) -> tuple[set[str], set[str], set[str]]:
    """Return (active_char2, active_char3, active_char4) matching TigerDict::from_mohu_zrm_yaml.

    `active_char2` excludes `cruise_only_prefix` Primary2 entries (weight == 0 or
    weight <= 1 with char_max_w >= 1000) because MohuZrm blocks them from bare 2-key decoding.
    """
    char_max_w24: dict[str, int] = {}
    char_max_w1: dict[str, int] = {}
    yy_max_w: dict[tuple[str, str], int] = {}
    active_char3: set[str] = set()
    active_char4: set[str] = set()

    if not mohu_dict_path.is_file():
        return set(), active_char3, active_char4

    for line in mohu_dict_path.read_text(encoding="utf-8").splitlines():
        if "\t" not in line or line.startswith("#"):
            continue
        p = line.split("\t")
        if len(p) < 3 or not p[1].isdigit():
            continue
        ch, w, code = p[0].strip(), int(p[1]), p[2].strip()
        if len(ch) != 1 or not (1 <= len(code) <= 4) or not is_lower_ascii(code):
            continue
        if len(code) == 1:
            if w > char_max_w1.get(ch, 0):
                char_max_w1[ch] = w
            continue
        if w > char_max_w24.get(ch, 0):
            char_max_w24[ch] = w
        yy = code[:2]
        if w > yy_max_w.get((ch, yy), -1):
            yy_max_w[(ch, yy)] = w
        if len(code) >= 3:
            active_char3.add(code[:3])
        if len(code) == 4:
            active_char4.add(code)

    active_char2: set[str] = set()
    for (ch, yy), w in yy_max_w.items():
        char_max_w = char_max_w24.get(ch, char_max_w1.get(ch, 0))
        cruise_only = (w == 0) or (w <= 1 and char_max_w >= 1000)
        if not cruise_only:
            active_char2.add(yy)

    return active_char2, active_char3, active_char4


def load_zh_lm_words(zh_lm_path: Path) -> dict[str, float]:
    lm_w: dict[str, float] = {}
    if not zh_lm_path.is_file():
        return lm_w
    for line in zh_lm_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("W\t"):
            continue
        p = line.split("\t")
        if len(p) >= 3:
            try:
                lm_w[p[1]] = float(p[2])
            except ValueError:
                pass
    return lm_w


def load_tigress_ci_weights(ci_path: Path) -> dict[str, int]:
    ci_w: dict[str, int] = {}
    if not ci_path.is_file():
        return ci_w
    for line in ci_path.read_text(encoding="utf-8").splitlines():
        if "\t" not in line or line.startswith("#"):
            continue
        p = line.split("\t")
        if len(p) >= 2 and p[1].strip().isdigit():
            w = int(p[1].strip())
            text = p[0].strip()
            if w > ci_w.get(text, 0):
                ci_w[text] = w
        elif len(p) >= 3 and p[2].strip().isdigit():
            w = int(p[2].strip())
            text = p[0].strip()
            if w > ci_w.get(text, 0):
                ci_w[text] = w
    return ci_w


def load_en_lexicon(en_path: Path) -> tuple[set[str], set[str]]:
    """Return (en_auto_4, en_auto_3) matching decoder.rs `allow_en_auto` gates:
    - 3-key auto-EN fires only when `is_tech && surface == slice` (lowercase surface).
    - 4-key auto-EN fires when `is_tech || surface == slice`.
    """
    en_auto_4: set[str] = set()
    en_auto_3: set[str] = set()
    if not en_path.is_file():
        return en_auto_4, en_auto_3
    for line in en_path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4:
            key = p[0].strip().lower()
            surface = p[1].strip()
            is_tech = p[3].strip() == "1"
            if not key:
                continue
            if len(key) == 3 and is_tech and surface == key:
                en_auto_3.add(key)
            elif len(key) == 4 and (is_tech or surface == key):
                en_auto_4.add(key)
    return en_auto_4, en_auto_3


def parse_rime_mohu_dict(dict_yaml: Path) -> dict[str, list[str]]:
    by_code: dict[str, list[str]] = collections.defaultdict(list)
    seen: dict[str, set[str]] = collections.defaultdict(set)
    in_body = False
    with dict_yaml.open("r", encoding="utf-8") as f:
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
            if not text or not (1 <= len(code) <= 4) or not is_lower_ascii(code):
                continue
            if text not in seen[code]:
                seen[code].add(text)
                by_code[code].append(text)
    return by_code


def build_mohu_fast_phrases(
    dict_yaml: Path,
    word2_lua: Path,
    output_path: Path,
    ci_min_weight: int = 200,
    max_per_code_3: int = 3,
    max_per_code_4: int = 2,
    allow_missing_word2_lua: bool = False,
) -> dict[str, int]:
    by_code = parse_rime_mohu_dict(dict_yaml)
    mohu_dict_path = DATA_DIR / "mohu_zrm.dict.yaml"
    zh_lm_path = DATA_DIR / "zh_lm.tsv"
    ci_path = DATA_DIR / "tigress_ci.dict.yaml"
    en_path = DATA_DIR / "en_lexicon.tsv"

    w2_codes = load_word2_codes(
        word2_lua,
        mohu_dict_path,
        zh_lm_path,
        allow_missing_word2_lua=allow_missing_word2_lua,
    )
    active_char2, active_char3, active_char4 = load_our_active_char_codes(mohu_dict_path)
    lm_w = load_zh_lm_words(zh_lm_path)
    ci_w = load_tigress_ci_weights(ci_path)
    en_auto_4, en_auto_3 = load_en_lexicon(en_path)

    rows_1: list[tuple[str, str, int]] = []
    rows_2: list[tuple[str, str, int]] = []
    rows_3: list[tuple[str, str, int]] = []
    rows_4: list[tuple[str, str, int]] = []

    for code in sorted(by_code):
        vals = by_code[code]
        klen = len(code)
        if klen == 1:
            for text in vals:
                if len(text) > 1:
                    rows_1.append((code, text, 2))
        elif klen == 2:
            char_first = (len(vals[0]) == 1) and (code in active_char2)
            pin = 2 if char_first else 1
            for text in vals:
                if len(text) > 1:
                    rows_2.append((code, text, pin))
        elif klen == 3:
            char_first = (len(vals[0]) == 1) and (code in active_char3)
            words = [t for t in vals if len(t) > 1]
            if not words:
                continue
            kept: list[str] = []
            for text in words:
                keep = (
                    len(text) == 2
                    or len(text) >= 4
                    or has_ascii_alnum(text)
                    or text in lm_w
                    or ci_w.get(text, 0) >= ci_min_weight
                )
                if keep:
                    kept.append(text)
                if len(kept) >= max_per_code_3:
                    break
            if not kept:
                continue
            # Only demote 3-key codes that actually fire `allow_en_auto` in decoder.rs
            # (`is_tech && surface == slice`, lowercase surface) unless Mohu's top entry
            # itself is an ASCII word.
            top_is_ascii_word = kept[0].isascii() and kept[0].isalpha()
            en_demote = (code in en_auto_3) and not top_is_ascii_word
            pin = 2 if (char_first or en_demote) else 1
            for text in kept:
                rows_3.append((code, text, pin))
        elif klen == 4:
            words = [t for t in vals if len(t) > 2]
            if not words:
                continue
            kept = []
            for text in words:
                keep = (
                    len(text) == 3
                    or text in lm_w
                    or ci_w.get(text, 0) >= ci_min_weight
                )
                if keep:
                    kept.append(text)
                if len(kept) >= max_per_code_4:
                    break
            if not kept:
                continue
            has_collision = (
                (code in w2_codes)
                or (code in active_char4)
                or (code in en_auto_4)
            )
            pin = 2 if has_collision else 1
            for text in kept:
                rows_4.append((code, text, pin))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        out.write("# Mohu ZRM (魔虎·自然码) 简快码 (short-code quick phrases) for tiger-mixed-ime\n")
        out.write("# Format: code<TAB>text<TAB>pin_slot   (1 = pin #1, 2 = secondary ⚡️ candidate after #1)\n")
        out.write("# Strictly isolated to InputScheme::MohuZrm; Tiger uses data/fast_phrases.tsv.\n")
        out.write("# User overrides in <user_dir>/mohu_zrm_fast_phrases.tsv overlay per-code (`code<TAB>-` disables).\n")
        out.write("# Generated by tools/build_mohu_zrm_fast_phrases.py from Rime mohu_zrm.dict.yaml.\n")
        out.write("\n# === 1-key Mohu quick words (pin_slot=2 behind 1-key single char) ===\n")
        for code, text, pin in rows_1:
            out.write(f"{code}\t{text}\t{pin}\n")
        out.write("\n# === 2-key Mohu quick phrases (pin_slot=1 non-syllable/word-first, pin_slot=2 char-first) ===\n")
        for code, text, pin in rows_2:
            out.write(f"{code}\t{text}\t{pin}\n")
        out.write("\n# === 3-key Mohu quick phrases ===\n")
        for code, text, pin in rows_3:
            out.write(f"{code}\t{text}\t{pin}\n")
        out.write("\n# === 4-key Mohu quick phrases (>2-char; pin_slot=2 on 2+2 word / char / EN collision) ===\n")
        for code, text, pin in rows_4:
            out.write(f"{code}\t{text}\t{pin}\n")

    return {
        "rows_1": len(rows_1),
        "rows_2": len(rows_2),
        "rows_2_pin1": sum(1 for _, _, p in rows_2 if p == 1),
        "rows_2_pin2": sum(1 for _, _, p in rows_2 if p == 2),
        "rows_3": len(rows_3),
        "rows_3_pin1": sum(1 for _, _, p in rows_3 if p == 1),
        "rows_3_pin2": sum(1 for _, _, p in rows_3 if p == 2),
        "rows_4": len(rows_4),
        "rows_4_pin1": sum(1 for _, _, p in rows_4 if p == 1),
        "rows_4_pin2": sum(1 for _, _, p in rows_4 if p == 2),
        "total": len(rows_1) + len(rows_2) + len(rows_3) + len(rows_4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/mohu_zrm_fast_phrases.tsv from Rime mohu_zrm.dict.yaml.")
    parser.add_argument("--dict-yaml", type=Path, default=DEFAULT_DICT_YAML)
    parser.add_argument("--word2-lua", type=Path, default=DEFAULT_WORD2_LUA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ci-min-weight", type=int, default=200)
    parser.add_argument(
        "--allow-missing-word2-lua",
        action="store_true",
        help="Allow running without mohu_zrm_word2_codes.lua (falls back to zh_lm.tsv 2-char pairs with a warning)",
    )
    args = parser.parse_args()

    if not args.dict_yaml.is_file():
        raise SystemExit(f"error: mohu_zrm.dict.yaml not found at {args.dict_yaml}")

    stats = build_mohu_fast_phrases(
        dict_yaml=args.dict_yaml,
        word2_lua=args.word2_lua,
        output_path=args.output,
        ci_min_weight=args.ci_min_weight,
        allow_missing_word2_lua=args.allow_missing_word2_lua,
    )
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Wrote {args.output} ({size_kb:.1f} KiB)")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
