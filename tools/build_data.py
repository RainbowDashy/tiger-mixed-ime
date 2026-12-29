#!/usr/bin/env python3
"""Reproducible dataset builder for Tiger Mixed IME (`tiger-mixed-ime`).

Reads official Tiger dictionaries (`data/tiger.dict.yaml`, `data/tigress.dict.yaml`,
`data/tigress_ci.dict.yaml`) and generates `data/en_lexicon.tsv`,
`data/packs/developer/{manifest.json,en.tsv,zh_phrases.tsv}`, and `data/demo_sentences.json`.
Production 7-column KN `data/zh_lm.tsv` is distilled by `tools/distill_builtin_lm.py`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Sequence, Set, Tuple
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent


def is_cjk_word(text: str) -> bool:
    return bool(text) and all(0x2E80 <= ord(ch) and not (0xFF00 <= ord(ch) <= 0xFFFF) for ch in text)


def parse_rime_dict_rows(path: str | Path) -> list[list[str]]:
    in_body, rows = False, []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            if not in_body:
                in_body = raw_line.strip() == "..."
            elif (s := raw_line.rstrip("\r\n").strip()) and not s.startswith("#"):
                rows.append(s.split("\t"))
    return rows

ROOT_DIR = TOOLS_DIR.parent
DATA_DIR = ROOT_DIR / "data"

NORVIG_URL = "https://norvig.com/ngrams/count_1w.txt"
GOOGLE_10K_NO_SWEARS_URL = (
    "https://raw.githubusercontent.com/first20hours/google-10000-english/"
    "master/google-10000-english-usa-no-swears.txt"
)

LOWER_KEY_RE = re.compile(r"^[a-z][a-z0-9._-]*$")
PURE_ALPHA_RE = re.compile(r"^[a-z]+$")
HAS_VOWEL_RE = re.compile(r"[aeiouy]")
TRIPLE_REPEAT_RE = re.compile(r"(.)\1\1")

GENUINE_2LETTER_ENGLISH: Set[str] = {
    "of", "to", "in", "is", "on", "by", "it", "or", "be", "at",
    "as", "an", "we", "us", "if", "my", "do", "no", "he", "up",
    "so", "me", "ok", "hi", "am", "pm", "vs", "oh", "ah", "mr",
    "ms", "dr", "uk", "eu", "tv", "pc", "ad",
}

BLOCKED_NONTECH_SHORT: Set[str] = {
    "uni", "ots", "hou", "isi", "ahb", "xdk", "ypd", "wof", "qot", "bdk",
    "uks", "rui", "dmb", "fsi", "elo", "yjv", "xhf", "jzj", "xyc", "wvf",
    "smg", "uib", "fmg", "ejk", "egy", "dgs", "jad", "ofd", "ppd", "efs",
    "pmm", "zhh", "tupg", "nggt", "shdp", "gyoy", "kvvv", "unid", "isid",
    "houc", "wofk", "qote",
    "iii", "vii", "viii", "xii", "xiii", "xiv", "xvi", "xvii", "xviii", "xix", "xxi",
    "nbsp", "http", "https", "href", "html", "aspx", "pmid", "isbn", "issn",
    "tuty", "wigg", "zhmn", "mnxh", "xhgj", "gjyj", "yjju", "juab", "abzi", "ziwi",
    "wfjp", "jpmn",
    "fuck", "shit", "porn", "slut", "dick", "cock", "cunt", "piss", "bitch",
}

SPECIALIST_DEV_EXCLUDE_FROM_CORE: Set[str] = {
    "chromium", "debian", "directx", "dom", "emacs", "freebsd", "glibc",
    "iptables", "jenkins", "latex", "localhost", "makefile", "matlab",
    "mysql", "nat", "opengl", "perl", "posix", "postgresql", "pty",
    "stderr", "stdin", "stdout", "uri",
}


def build_core_mainstream_lexicon() -> List[Tuple[str, str, float]]:
    """Unambiguous mainstream consumer/OS/brand/computing terms overlaid onto `en_lexicon.tsv` (`is_tech=1`)."""
    return [
        ("iphone", "iPhone", -5.35), ("ipad", "iPad", -5.55), ("macbook", "MacBook", -5.60),
        ("airpods", "AirPods", -5.75), ("airdrop", "AirDrop", -5.85), ("macos", "macOS", -5.20),
        ("ios", "iOS", -5.45), ("mac", "Mac", -5.55), ("windows", "Windows", -5.15),
        ("linux", "Linux", -5.15), ("android", "Android", -5.30), ("ubuntu", "Ubuntu", -5.55),
        ("chrome", "Chrome", -5.35), ("safari", "Safari", -5.55), ("firefox", "Firefox", -5.55),
        ("wechat", "WeChat", -5.25), ("alipay", "Alipay", -5.50), ("youtube", "YouTube", -5.45),
        ("twitter", "Twitter", -5.55), ("tiktok", "TikTok", -5.55), ("instagram", "Instagram", -5.65),
        ("whatsapp", "WhatsApp", -5.65), ("telegram", "Telegram", -5.65), ("discord", "Discord", -5.60),
        ("spotify", "Spotify", -5.70), ("netflix", "Netflix", -5.70), ("figma", "Figma", -5.55),
        ("github", "GitHub", -5.05), ("vscode", "VSCode", -5.30), ("chatgpt", "ChatGPT", -5.35),
        ("openai", "OpenAI", -5.25), ("claude", "Claude", -5.30), ("gemini", "Gemini", -5.35),
        ("deepseek", "DeepSeek", -5.40), ("qwen", "Qwen", -5.35), ("copilot", "Copilot", -5.55),
        ("wifi", "WiFi", -5.20), ("vpn", "VPN", -5.50), ("usb", "USB", -5.45), ("gps", "GPS", -5.65),
        ("nfc", "NFC", -5.85), ("oled", "OLED", -5.85), ("lcd", "LCD", -5.95), ("hdr", "HDR", -5.90),
        ("hdmi", "HDMI", -5.85), ("sim", "SIM", -5.90), ("esim", "eSIM", -6.00), ("sms", "SMS", -5.80),
        ("qr", "QR", -5.85), ("id", "ID", -5.50), ("ip", "IP", -5.65), ("url", "URL", -5.30),
        ("http", "HTTP", -5.20), ("https", "HTTPS", -5.25), ("html", "HTML", -5.25),
        ("css", "CSS", -5.35), ("xml", "XML", -5.65), ("json", "JSON", -5.15), ("csv", "CSV", -5.75),
        ("sql", "SQL", -5.35), ("pdf", "PDF", -5.35), ("ppt", "PPT", -5.40), ("pptx", "PPTX", -5.80),
        ("docx", "DOCX", -5.80), ("xlsx", "XLSX", -5.80), ("png", "PNG", -5.65), ("jpg", "JPG", -5.75),
        ("jpeg", "JPEG", -5.80), ("gif", "GIF", -5.95), ("svg", "SVG", -5.75), ("mp3", "MP3", -5.95),
        ("mp4", "MP4", -5.90), ("webp", "WebP", -5.90), ("utf8", "UTF-8", -5.55),
        ("utf-8", "UTF-8", -5.45), ("ascii", "ASCII", -5.65), ("unicode", "Unicode", -5.55),
        ("dns", "DNS", -5.65), ("tcp", "TCP", -5.55), ("udp", "UDP", -5.75), ("ssl", "SSL", -5.80),
        ("tls", "TLS", -5.70), ("cdn", "CDN", -5.75), ("lan", "LAN", -6.15), ("wan", "WAN", -6.35),
        ("cpu", "CPU", -5.30), ("gpu", "GPU", -5.30), ("ram", "RAM", -5.65), ("rom", "ROM", -6.40),
        ("ssd", "SSD", -5.80), ("hdd", "HDD", -6.40), ("os", "OS", -5.45), ("ui", "UI", -5.35),
        ("ux", "UX", -5.95), ("ai", "AI", -5.20), ("llm", "LLM", -5.15), ("vr", "VR", -6.10),
        ("ar", "AR", -6.20), ("ocr", "OCR", -5.95), ("ime", "IME", -5.50), ("api", "API", -5.05),
        ("sdk", "SDK", -5.45), ("cli", "CLI", -5.45), ("gui", "GUI", -5.75), ("ide", "IDE", -5.55),
        ("app", "App", -5.20), ("web", "Web", -5.20), ("pr", "PR", -5.45), ("ci", "CI", -5.65),
        ("cd", "CD", -5.85), ("db", "DB", -5.55), ("qa", "QA", -6.05), ("saas", "SaaS", -5.65),
        ("kpi", "KPI", -5.60), ("okr", "OKR", -5.75), ("roi", "ROI", -5.85), ("faq", "FAQ", -5.75),
        ("vip", "VIP", -5.60), ("atm", "ATM", -5.95), ("diy", "DIY", -5.85), ("gdp", "GDP", -5.70),
        ("cpi", "CPI", -5.95), ("ipo", "IPO", -5.85), ("ceo", "CEO", -5.55), ("cto", "CTO", -5.75),
        ("cfo", "CFO", -5.95), ("hr", "HR", -5.70), ("b2b", "B2B", -5.95), ("b2c", "B2C", -5.95),
        ("o2o", "O2O", -6.10), ("git", "git", -5.10), ("docker", "Docker", -5.20),
        ("python", "Python", -5.10), ("rust", "Rust", -5.05), ("java", "Java", -5.30),
        ("go", "Go", -5.45), ("golang", "Golang", -5.35), ("javascript", "JavaScript", -5.15),
        ("typescript", "TypeScript", -5.15), ("cpp", "C++", -5.70), ("csharp", "C#", -5.95),
        ("markdown", "Markdown", -5.30), ("bug", "bug", -5.30),
    ]


def build_developer_pack_en_lexicon(pack_dir: Path | None = None) -> List[Tuple[str, str, float]]:
    src = (pack_dir or (DATA_DIR / "packs" / "developer")) / "en.tsv"
    if not src.is_file():
        raise FileNotFoundError(f"Missing developer pack English lexicon: {src}")
    entries: List[Tuple[str, str, float]] = []
    for line_no, raw in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{src}:{line_no}: expected 3 columns, got {len(parts)}")
        k, surface, lp_s = parts[0].strip().lower(), parts[1].strip(), float(parts[2].strip())
        assert len(k) >= 2 and LOWER_KEY_RE.match(k), f"{src}:{line_no}: invalid lower_key {k!r}"
        assert -8.45 <= lp_s <= -5.0, f"{src}:{line_no}: log_prob {lp_s} outside [-8.45, -5.0]"
        entries.append((k, surface, lp_s))
    return entries


def build_developer_pack_zh_phrases(pack_dir: Path | None = None) -> List[Tuple[str, float]]:
    src = (pack_dir or (DATA_DIR / "packs" / "developer")) / "zh_phrases.tsv"
    if not src.is_file():
        raise FileNotFoundError(f"Missing developer pack Chinese phrases: {src}")
    entries: List[Tuple[str, float]] = []
    for line_no, raw in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"{src}:{line_no}: expected 2 columns, got {len(parts)}")
        phrase, weight = parts[0].strip(), float(parts[1].strip())
        assert 2 <= len(phrase) <= 6 and is_cjk_word(phrase), f"{src}:{line_no}: invalid phrase {phrase!r}"
        assert 1.35 <= weight <= 1.85, f"{src}:{line_no}: weight {weight} outside [1.35, 1.85]"
        entries.append((phrase, weight))
    return entries


def fetch_url_text(url: str, timeout: int = 20) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "tiger-mixed-ime-data-builder/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except OSError as exc:
        print(f"[WARN] Could not fetch {url}: {exc}")
        return None


def build_en_lexicon(out_path: Path) -> Tuple[int, int, int]:
    print("[1/3] Building core English lexicon ->", out_path)
    g10k_text = fetch_url_text(GOOGLE_10K_NO_SWEARS_URL)
    norvig_text = fetch_url_text(NORVIG_URL)

    g10k_set: Set[str] = set()
    g10k_ordered: List[str] = []
    if g10k_text:
        for line in g10k_text.splitlines():
            w = line.strip().lower()
            if w and w not in g10k_set:
                g10k_set.add(w)
                g10k_ordered.append(w)

    raw_counts: Dict[str, int] = {}
    if norvig_text:
        for line in norvig_text.splitlines():
            parts = line.strip().split("\t")
            if len(parts) == 2 and parts[1].isdigit():
                w = parts[0].strip().lower()
                if w not in raw_counts:
                    raw_counts[w] = int(parts[1])

    if not raw_counts and g10k_ordered:
        for rank, w in enumerate(g10k_ordered, start=1):
            raw_counts[w] = int(20_000_000_000 / ((rank + 2.5) ** 1.05))

    selected_general: List[Tuple[str, int]] = []
    candidates = sorted(
        raw_counts.items(),
        key=lambda kv: kv[1] * (1.25 if kv[0] in g10k_set else 1.0),
        reverse=True,
    )
    for w, cnt in candidates:
        if len(w) < 2 or len(w) > 22 or not PURE_ALPHA_RE.match(w):
            continue
        if w in BLOCKED_NONTECH_SHORT or w in SPECIALIST_DEV_EXCLUDE_FROM_CORE or TRIPLE_REPEAT_RE.search(w):
            continue
        if len(w) == 2 and w not in GENUINE_2LETTER_ENGLISH:
            continue
        if len(w) in (3, 4) and (w not in g10k_set or not HAS_VOWEL_RE.search(w)):
            continue
        if len(w) >= 5 and not HAS_VOWEL_RE.search(w):
            continue
        selected_general.append((w, cnt))
        if len(selected_general) >= 17500:
            break

    if not selected_general:
        raise RuntimeError("Failed to obtain English frequency list from network.")

    max_ln = math.log(max(cnt for _, cnt in selected_general))
    min_ln = math.log(min(cnt for _, cnt in selected_general))
    span_ln = max(max_ln - min_ln, 1e-6)

    lexicon: Dict[str, Tuple[str, float, int]] = {}
    for w, cnt in selected_general:
        frac = (math.log(cnt) - min_ln) / span_ln
        log_prob = max(-12.50, min(-4.50, -12.50 + frac * (12.50 - 4.50)))
        lexicon[w] = (w, round(log_prob, 4), 0)

    for lower_key, surface, log_prob in build_core_mainstream_lexicon():
        k = lower_key.strip().lower()
        assert len(k) >= 2 and LOWER_KEY_RE.match(k), f"Invalid core mainstream lower_key: {k!r}"
        lexicon[k] = (surface, round(log_prob, 4), 1)

    dev_dedup = {k: surface for k, surface, _ in build_developer_pack_en_lexicon()}
    cap_tail_count = 0
    for k, surface in dev_dedup.items():
        if k not in lexicon and any(ch.isupper() for ch in surface):
            lexicon[k] = (surface, -11.0, 0)
            cap_tail_count += 1

    sorted_rows = sorted(lexicon.items(), key=lambda item: (-item[1][1], item[0]))
    tech_count = sum(1 for _, (_, _, is_tech) in sorted_rows if is_tech == 1)
    lines = [
        "# Tiger Mixed IME - Core English & Mainstream Computing Lexicon",
        "# Format: lower_key\tsurface\tlog_prob\tis_tech",
        f"# Total entries: {len(sorted_rows)} (mainstream tech/OS/brand: {tech_count}, cap-tail proper nouns: {cap_tail_count})",
    ]
    for lower_key, (surface, log_prob, is_tech) in sorted_rows:
        lines.append(f"{lower_key}\t{surface}\t{log_prob:.4f}\t{is_tech}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(sorted_rows), tech_count, cap_tail_count


def build_developer_pack(pack_dir: Path) -> Tuple[int, int]:
    print("[2/3] Validating and writing opt-in Developer pack ->", pack_dir)
    en_entries = build_developer_pack_en_lexicon(pack_dir)
    zh_entries = build_developer_pack_zh_phrases(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "id": "developer",
        "name": "开发者技术词库",
        "description": "系统编程、AI/ML、云原生与前后端开发专属中英技术词库",
        "version": "1.1.0",
        "en_lexicon": "en.tsv",
        "zh_phrases": "zh_phrases.tsv",
    }
    (pack_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    en_map = {k: (surface, round(lp, 4)) for k, surface, lp in en_entries}
    sorted_en = sorted(en_map.items(), key=lambda item: (-item[1][1], item[0]))
    en_lines = [
        "# Developer Domain Pack - Specialist Technical English & Boosted Dev Vocabulary",
        "# Format: lower_key\tsurface\tlog_prob",
        f"# Total entries: {len(sorted_en)}",
        *(f"{k}\t{surf}\t{lp:.4f}" for k, (surf, lp) in sorted_en),
    ]
    (pack_dir / "en.tsv").write_text("\n".join(en_lines) + "\n", encoding="utf-8", newline="\n")

    zh_map = {p: round(w, 2) for p, w in zh_entries}
    sorted_zh = sorted(zh_map.items(), key=lambda item: (-item[1], item[0]))
    zh_lines = [
        "# Developer Domain Pack - Specialist Systems/AI/CS Chinese Compounds",
        "# Format: phrase\tweight (monotonic W curve in 1.35..=1.85; never >= 2.08)",
        f"# Total entries: {len(sorted_zh)}",
        *(f"{p}\t{w:.2f}" for p, w in sorted_zh),
    ]
    (pack_dir / "zh_phrases.tsv").write_text("\n".join(zh_lines) + "\n", encoding="utf-8", newline="\n")
    return len(sorted_en), len(sorted_zh)


def load_en_surface_map(en_lexicon_path: Path) -> Dict[str, str]:
    surface_map = {k.strip().lower(): surf for k, surf, _ in build_core_mainstream_lexicon()}
    if en_lexicon_path.is_file():
        for raw in en_lexicon_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s and not s.startswith("#"):
                parts = s.split("\t")
                if len(parts) >= 2:
                    surface_map[parts[0].strip().lower()] = parts[1].strip()
    return surface_map


class TigressCodeTable:
    """Official Tiger Code lookup built from `tigress.dict.yaml`."""

    def __init__(self, rows: Sequence[Sequence[str]], en_surfaces: Dict[str, str] | None = None) -> None:
        self.char_entries: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
        self.code_slots: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self.en_surfaces = en_surfaces or {}
        for r in rows:
            if len(r) < 3:
                continue
            ch, w, code = r[0], int(r[1]), r[2]
            stem = r[3] if len(r) >= 4 else ""
            self.char_entries[ch].append((code, w, stem))
            self.code_slots[code].append((ch, w))
        self.code_ranked: Dict[str, List[Tuple[str, int]]] = {
            c: sorted(items, key=lambda x: x[1], reverse=True) for c, items in self.code_slots.items()
        }

    def primary_code(self, ch: str, enable_stem2: bool = False) -> str:
        ents = self.char_entries[ch]
        if not ents:
            raise KeyError(f"Character {ch!r} not found in tigress.dict.yaml")
        c1 = [(c, w, st) for c, w, st in ents if len(c) == 1]
        ge2 = [(c, w, st) for c, w, st in ents if len(c) >= 2]
        if c1:
            return c1[0][2] if (enable_stem2 and c1[0][2]) else min(ge2, key=lambda x: len(x[0]))[0]
        return max(ge2, key=lambda x: (x[1], -len(x[0])))[0]

    def full_code(self, ch: str) -> str:
        return max((c for c, _, _ in self.char_entries[ch] if len(c) >= 2), key=len)

    def prefix2_code(self, ch: str) -> str:
        return self.primary_code(ch, enable_stem2=True)[:2]

    def rank_in_code(self, ch: str, code: str) -> int:
        for idx, (cand_ch, _) in enumerate(self.code_ranked.get(code, []), start=1):
            if cand_ch == ch:
                return idx
        return 0

    def encode_segments(
        self, segments: Sequence[Tuple[str, str]], enable_stem2: bool = False
    ) -> Tuple[str, List[Dict[str, object]]]:
        raw_parts: List[str] = []
        breakdown: List[Dict[str, object]] = []
        for kind, val in segments:
            if kind == "zh":
                for ch in val:
                    c_std = self.primary_code(ch, enable_stem2=False)
                    c_st2 = self.primary_code(ch, enable_stem2=True)
                    used = c_st2 if enable_stem2 else c_std
                    raw_parts.append(used)
                    breakdown.append({
                        "token": ch,
                        "code": c_std,
                        "code_stem2": c_st2,
                        "code_prefix2": self.prefix2_code(ch),
                        "tier": "stem2" if (enable_stem2 and used != c_std) else f"primary{len(used)}",
                        "rank": self.rank_in_code(ch, used),
                    })
            elif kind == "zh_p2":
                for ch in val:
                    c_p2, c_std = self.prefix2_code(ch), self.primary_code(ch, enable_stem2=False)
                    raw_parts.append(c_p2)
                    breakdown.append({
                        "token": ch,
                        "code": c_p2,
                        "primary_code": c_std,
                        "code_stem2": c_p2,
                        "tier": "primary2" if len(c_std) == 2 and c_p2 == c_std else "prefix2",
                        "rank": self.rank_in_code(ch, c_p2),
                    })
            elif kind == "zh_full4":
                for ch in val:
                    c_opt, c_full = self.primary_code(ch, enable_stem2=enable_stem2), self.full_code(ch)
                    assert len(c_full) == 4 and len(c_opt) == 2
                    raw_parts.append(c_full)
                    breakdown.append({
                        "token": ch,
                        "code": c_full,
                        "optimal_code": c_opt,
                        "code_stem2": c_full,
                        "tier": "redundant4",
                        "rank": self.rank_in_code(ch, c_full),
                    })
            elif kind == "zh_disambig4":
                assert len(val) == 1
                ch = val
                c_std, c_full = self.primary_code(ch, False), self.full_code(ch)
                assert len(c_full) == 4 and self.rank_in_code(ch, c_std) == 2
                raw_parts.append(c_full)
                breakdown.append({
                    "token": ch,
                    "code": c_full,
                    "optimal_code": c_std,
                    "code_stem2": c_full,
                    "tier": "redundant4",
                    "rank": self.rank_in_code(ch, c_full),
                    "competing_rank1": self.code_ranked[c_std][0][0],
                })
            elif kind in ("en_auto", "en_cap", "en_verbatim"):
                raw_parts.append(val)
                clean = val.strip("'")
                if kind == "en_auto":
                    clean = self.en_surfaces.get(clean.lower(), clean)
                breakdown.append({"token": clean, "code": val, "code_stem2": val, "tier": kind, "rank": 1})
            else:
                raise ValueError(f"Unknown segment kind: {kind}")
        return "".join(raw_parts), breakdown


def build_demo_sentences(tigress_rows: Sequence[Sequence[str]], out_path: Path) -> List[Dict[str, object]]:
    print("[3/3] Computing authentic Tiger Code demo sentences ->", out_path)
    table = TigressCodeTable(tigress_rows, en_surfaces=load_en_surface_map(DATA_DIR / "en_lexicon.tsv"))
    for ch, exp_std, exp_st2 in [("的", "uni", "un"), ("我", "tupg", "tu"), ("是", "ots", "ot"), ("不", "cb", "cb"), ("一", "fi", "fi")]:
        assert table.primary_code(ch, False) == exp_std and table.primary_code(ch, True) == exp_st2
    assert table.primary_code("个", False) == "jg" and table.primary_code("这", False) == "vu"

    s1_p2_ks, s1_p2_bd = table.encode_segments([("zh_p2", "我用虎码整句输入效率很高")], True)
    assert s1_p2_ks == "tutyzhmnxhgjyjjuabziwigg"
    s1_234_ks, s1_234_bd = table.encode_segments([("zh", "我用虎码整句输入效率很高")], False)
    s1_234_st2, _ = table.encode_segments([("zh", "我用虎码整句输入效率很高")], True)
    s1_red4_ks, s1_red4_bd = table.encode_segments([("zh_p2", "我用虎码整句输入效"), ("zh_full4", "率"), ("zh_p2", "很高")], True)
    s1_m_opt_ks, _ = table.encode_segments([("zh", "我用虎码输入法测试整句模型")], False)
    s1_m_red4_ks, s1_m_red4_bd = table.encode_segments([("zh", "我用虎码输入"), ("zh_full4", "法"), ("zh", "测试整句模型")], False)

    s2_segs_a = [("zh", "帮我"), ("en_auto", "review"), ("zh", "这个"), ("en_auto", "github"), ("zh", "仓库")]
    s2_segs_a_p2 = [("zh_p2", "帮我"), ("en_auto", "review"), ("zh_p2", "这个"), ("en_auto", "github"), ("zh_p2", "仓库")]
    s2a_ks, s2a_bd = table.encode_segments(s2_segs_a, False)
    s2a_ks_st2, _ = table.encode_segments(s2_segs_a, True)
    s2a_ks_p2, _ = table.encode_segments(s2_segs_a_p2, True)
    s2b_ks, s2b_bd = table.encode_segments([("zh_p2", "我用虎码整句和"), ("en_auto", "rust"), ("zh_p2", "写代码")], True)
    s2b_ks_234, _ = table.encode_segments([("zh", "我用虎码整句和"), ("en_auto", "rust"), ("zh", "写代码")], False)
    s2c_ks, s2c_bd = table.encode_segments([("zh", "我用"), ("en_auto", "rust"), ("zh", "写了个输入法")], False)
    s2c_ks_st2, _ = table.encode_segments([("zh", "我用"), ("en_auto", "rust"), ("zh", "写了个输入法")], True)

    s3_segs = [("zh", "写一个"), ("en_verbatim", "'go'"), ("zh", "微服务调用"), ("en_cap", "MyRpc'"), ("zh", "接口再提交"), ("en_verbatim", "'pr")]
    s3_segs_p2 = [("zh_p2", "写一个"), ("en_verbatim", "'go'"), ("zh_p2", "微服务调用"), ("en_cap", "MyRpc'"), ("zh_p2", "接口再提交"), ("en_verbatim", "'pr")]
    s3_ks, s3_bd = table.encode_segments(s3_segs, False)
    s3_ks_st2, _ = table.encode_segments(s3_segs, True)
    s3_ks_p2, _ = table.encode_segments(s3_segs_p2, True)

    s4_disambig = [("zh", "检测水样中的"), ("zh_disambig4", "汞"), ("zh", "含量是否超标")]
    s4_alt = [("zh", "拉开"), ("zh_disambig4", "帷"), ("zh", "幕开启整句混输演示")]
    s4_ks, s4_bd = table.encode_segments(s4_disambig, False)
    s4_ks_st2, _ = table.encode_segments(s4_disambig, True)
    s4_un_ks, _ = table.encode_segments([("zh", "检测水样中的汞含量是否超标")], False)
    s4_un_ks_st2, _ = table.encode_segments([("zh", "检测水样中的汞含量是否超标")], True)
    s4_alt_ks, s4_alt_bd = table.encode_segments(s4_alt, False)
    s4_alt_ks_st2, _ = table.encode_segments(s4_alt, True)

    s5_segs = [("zh", "我们在"), ("en_auto", "macos"), ("zh", "上用"), ("en_auto", "rust"), ("zh", "开发虎码输入法")]
    s5_segs_p2 = [("zh_p2", "我们在"), ("en_auto", "macos"), ("zh_p2", "上用"), ("en_auto", "rust"), ("zh_p2", "开发虎码输入法")]
    s5_ks, s5_bd = table.encode_segments(s5_segs, False)
    s5_ks_st2, _ = table.encode_segments(s5_segs, True)
    s5_ks_p2, s5_bd_p2 = table.encode_segments(s5_segs_p2, True)

    scenarios: List[Dict[str, object]] = [
        {
            "id": "scenario_1_tiered_codes",
            "index": 1,
            "title": "二三四码单字混打 + 全二码整句 + 柔性降权兜底",
            "category": "二三四码自由混打",
            "target_text": "我用虎码整句输入效率很高",
            "expected_output": "我用虎码整句输入效率很高",
            "expected_output_no_pangu": "我用虎码整句输入效率很高",
            "keystrokes": s1_p2_ks,
            "keystrokes_2code": s1_p2_ks,
            "keystrokes_mixed_234": s1_234_ks,
            "keystrokes_stem2": s1_234_st2,
            "commit_key": "Space",
            "description": (
                "支持全二码前缀极速整句（24键 tutyzhmnxhgjyjjuabziwigg：我=tu、虎=zh、整=xh、输=yj、效=ab 全部两键直打），"
                "同时无缝兼容二三四码混打（我=tupg、虎=zhh、整=xhf、输=yjv、效=abh）与偶忘二简改打四码全码（如「率=zi」打全码「ziwn」或「法=kg」打「kgks」）柔性降权兜底。"
            ),
            "token_breakdown": s1_p2_bd,
            "variants": [
                {"label": "全二码前缀极速整句 (24键: tutyzhmnxhgjyjjuabziwigg)", "expected_output": "我用虎码整句输入效率很高", "keystrokes": s1_p2_ks, "keystrokes_stem2": s1_p2_ks, "token_breakdown": s1_p2_bd},
                {"label": "二三四码标准混打 (我=tupg, 虎=zhh, 整=xhf, 输=yjv, 效=abh)", "expected_output": "我用虎码整句输入效率很高", "keystrokes": s1_234_ks, "keystrokes_stem2": s1_234_st2, "token_breakdown": s1_234_bd},
                {"label": "偶忘二简改打四码全码兜底 (率: zi -> ziwn)", "expected_output": "我用虎码整句输入效率很高", "keystrokes": s1_red4_ks, "keystrokes_stem2": s1_red4_ks, "token_breakdown": s1_red4_bd},
                {"label": "含原生四码字「型(flpg)」+「法(kg->kgks)」全码兜底", "expected_output": "我用虎码输入法测试整句模型", "keystrokes": s1_m_red4_ks, "optimal_keystrokes": s1_m_opt_ks, "keystrokes_stem2": s1_m_red4_ks, "token_breakdown": s1_m_red4_bd},
            ],
        },
        {
            "id": "scenario_2_modeless_english",
            "index": 2,
            "title": "全小写英文免切换 + 后文救前文",
            "category": "免切换中英混输",
            "target_text": "帮我review这个github仓库",
            "expected_output": "帮我 review 这个 GitHub 仓库",
            "expected_output_no_pangu": "帮我review这个GitHub仓库",
            "keystrokes": s2a_ks,
            "keystrokes_2code": s2a_ks_p2,
            "keystrokes_stem2": s2a_ks_st2,
            "commit_key": "Space",
            "description": (
                "全程无需按 Shift 或切换输入法模式，全小写直打 review、github、rust；"
                "输入前缀时虎码单字路径与英文路径并行竞争，随着完整词命中与跨语言锚点生效，"
                "后文自动救回前文并还原规范大小写（GitHub / Rust）与盘古间距。"
            ),
            "token_breakdown": s2a_bd,
            "variants": [
                {"label": "示例 A：帮我 review 这个 GitHub 仓库", "expected_output": "帮我 review 这个 GitHub 仓库", "keystrokes": s2a_ks, "keystrokes_2code": s2a_ks_p2, "keystrokes_stem2": s2a_ks_st2, "token_breakdown": s2a_bd},
                {"label": "示例 B：二码整句 + 全小写英文 (我用虎码整句和 Rust 写代码)", "expected_output": "我用虎码整句和 Rust 写代码", "keystrokes": s2b_ks, "keystrokes_mixed_234": s2b_ks_234, "keystrokes_stem2": s2b_ks, "token_breakdown": s2b_bd},
                {"label": "示例 C：我用 Rust 写了个输入法", "expected_output": "我用 Rust 写了个输入法", "keystrokes": s2c_ks, "keystrokes_stem2": s2c_ks_st2, "token_breakdown": s2c_bd},
            ],
        },
        {
            "id": "scenario_3_quote_capsules",
            "index": 3,
            "title": "单引号 ' 轻量包裹短词与大写收尾",
            "category": "单引号胶囊与大写锚点",
            "target_text": "写一个go微服务调用MyRpc接口再提交pr",
            "expected_output": "写一个 go 微服务调用 MyRpc 接口再提交 pr",
            "expected_output_no_pangu": "写一个go微服务调用MyRpc接口再提交pr",
            "keystrokes": s3_ks,
            "keystrokes_2code": s3_ks_p2,
            "keystrokes_stem2": s3_ks_st2,
            "commit_key": "Space",
            "description": (
                "展示三种零打断内联英文边界控制：(1) 用 'go' 轻量包裹 2 字母短词屏蔽虎码竞争；"
                "(2) 大写字母触发 MyRpc 后用单引号 MyRpc' 显式收尾，无缝切回小写虎码「接口(uibdk)」；"
                "(3) 句尾输入 'pr 后直接按空格自动闭合胶囊并整句上屏。"
            ),
            "token_breakdown": s3_bd,
            "variants": [
                {"label": "完整混合胶囊链路 ('go' + MyRpc' + 句尾 'pr 空格自动闭合)", "expected_output": "写一个 go 微服务调用 MyRpc 接口再提交 pr", "keystrokes": s3_ks, "keystrokes_2code": s3_ks_p2, "keystrokes_stem2": s3_ks_st2, "token_breakdown": s3_bd},
            ],
        },
        {
            "id": "scenario_4_fourth_code_disambiguation",
            "index": 4,
            "title": "四码补码精准消歧不断流",
            "category": "补码免看消歧",
            "target_text": "检测水样中的汞含量是否超标",
            "expected_output": "检测水样中的汞含量是否超标",
            "expected_output_no_pangu": "检测水样中的汞含量是否超标",
            "keystrokes": s4_ks,
            "keystrokes_stem2": s4_ks_st2,
            "commit_key": "Space",
            "description": (
                "虎码三码 uks 下首选 #1 为高频字「泉(权重13734)」，次选 #2 为「汞(权重1053)」。"
                "在句中补打第 4 码 uksg 即可免看屏盲打钉死唯一全码字「汞」，无需选重断流，随后继续顺畅输入「含量是否超标」整句解码。"
            ),
            "token_breakdown": s4_bd,
            "variants": [
                {"label": "句中补第 4 码 uksg 精准消歧「汞」(盲打不断流)", "expected_output": "检测水样中的汞含量是否超标", "keystrokes": s4_ks, "keystrokes_stem2": s4_ks_st2, "token_breakdown": s4_bd},
                {"label": "对比：不补第 4 码直打三码 uks (语言模型上下文自由消歧)", "expected_output": "检测水样中的汞含量是否超标", "keystrokes": s4_un_ks, "keystrokes_stem2": s4_un_ks_st2},
                {"label": "示例 B：拉开帷(ruij)幕开启整句混输演示 (rui: #1 难 / #2 帷，补第 4 码 ruij)", "expected_output": "拉开帷幕开启整句混输演示", "keystrokes": s4_alt_ks, "keystrokes_stem2": s4_alt_ks_st2, "token_breakdown": s4_alt_bd},
            ],
        },
        {
            "id": "scenario_5_long_mixed_sentence",
            "index": 5,
            "title": "长句中英连续混输与增量缓存",
            "category": "长句连续混输",
            "target_text": "我们在macOS上用Rust开发虎码输入法",
            "expected_output": "我们在 macOS 上用 Rust 开发虎码输入法",
            "expected_output_no_pangu": "我们在macOS上用Rust开发虎码输入法",
            "keystrokes": s5_ks,
            "keystrokes_2code": s5_ks_p2,
            "keystrokes_stem2": s5_ks_st2,
            "commit_key": "Space",
            "description": (
                "14 个中英语义单元的长句连续混输（标准码 39 键 / 全二码前缀 33 键）："
                "整句保持全局语义上下文连贯（我们在 -> macOS -> 上用 -> Rust），"
                "依靠增量前缀 DP 复用保持毫秒级束搜索解码。"
            ),
            "token_breakdown": s5_bd,
            "variants": [
                {"label": "二三四码长句混输 (39 键)", "expected_output": "我们在 macOS 上用 Rust 开发虎码输入法", "keystrokes": s5_ks, "keystrokes_stem2": s5_ks_st2, "token_breakdown": s5_bd},
                {"label": "全二码前缀长句混输 (33 键)", "expected_output": "我们在 macOS 上用 Rust 开发虎码输入法", "keystrokes": s5_ks_p2, "keystrokes_stem2": s5_ks_p2, "token_breakdown": s5_bd_p2},
            ],
        },
    ]

    out_path.write_text(json.dumps(scenarios, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tiger Mixed IME core and pack datasets.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["all", "en", "en_lexicon", "packs", "developer_pack", "zh_lm_bootstrap", "demos", "demo_sentences"],
        default=["all"],
        help="Subset of targets to build (default: all = en + packs + demos).",
    )
    args = parser.parse_args()
    targets = set(args.only)

    if "zh_lm_bootstrap" in targets:
        raise SystemExit(
            "[ERROR] Legacy 3-column zh_lm_bootstrap has been retired to protect 7-column KN data/zh_lm.tsv.\n"
            "Run `python3 tools/distill_builtin_lm.py` to distill data/zh_lm.tsv."
        )

    build_all = "all" in targets
    do_en = build_all or bool(targets & {"en", "en_lexicon"})
    do_packs = build_all or bool(targets & {"packs", "developer_pack"})
    do_demos = build_all or bool(targets & {"demos", "demo_sentences"})

    tigress_rows: List[List[str]] = []
    if do_demos:
        for p in (DATA_DIR / "tiger.dict.yaml", DATA_DIR / "tigress.dict.yaml", DATA_DIR / "tigress_ci.dict.yaml"):
            if not p.exists():
                raise FileNotFoundError(f"Missing required official Tiger dictionary: {p}")
        tigress_rows = parse_rime_dict_rows(DATA_DIR / "tigress.dict.yaml")
        print(f"Loaded official Tiger tables: tigress={len(tigress_rows)} entries")

    summary: List[str] = []
    if do_en:
        en_total, en_tech, en_cap_tail = build_en_lexicon(DATA_DIR / "en_lexicon.tsv")
        summary.append(f"  data/en_lexicon.tsv          : {en_total} words ({en_tech} mainstream tech/OS/brand, {en_cap_tail} cap-tail proper nouns)")
    if do_packs:
        dev_en, dev_zh = build_developer_pack(DATA_DIR / "packs" / "developer")
        summary.append(f"  data/packs/developer/*       : {dev_en} EN words, {dev_zh} ZH phrases (W in 1.35..=1.85)")
    if do_demos:
        scenarios = build_demo_sentences(tigress_rows, DATA_DIR / "demo_sentences.json")
        summary.append(f"  data/demo_sentences.json     : {len(scenarios)} scenarios")

    cache_path = DATA_DIR / "core.tigerdict"
    if cache_path.exists():
        cache_path.unlink()
        summary.append("  data/core.tigerdict          : removed stale compiled cache")

    print("\n=== Build Complete ===")
    for line in summary:
        print(line)


if __name__ == "__main__":
    main()
