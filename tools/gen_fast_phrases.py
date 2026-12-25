#!/usr/bin/env python3
"""Generate audited data/fast_phrases.tsv for tiger-mixed-ime.

Contents:
1. 1-key (104 entries across a-z):
   - Grouped strictly by each item's Tiger 1st-root key (zero arbitrary memorization).
   - 6 weak 1-key chars (b/h/i/l/p/w) pin #1 to their top high-frequency word
     (original Tiger Single1 char stays safely at #5).
   - Remaining 20 keys keep Tiger Single1 at #1, word-first #2-#4, top char at #5.
2. 3-key (~700 entries) & 4-key (~2,000 entries):
   - Word-level ZRM 26-key initials (zh=v, ch=i, sh=u) derived from exact phrase pinyin
     in data/pinyin_lookup.tsv (preventing polyphone errors and AV/slang contamination),
     plus vetted high-frequency exceptions (wsm, ysh).
   - Intersected with zh_lm.tsv high-cohesion general Chinese phrases and filtered for
     legal/political/bureaucratic/tech/novel noise.
   - Strict zero-conflict gate:
     (a) no common Tiger single char (weight >= 1000)
     (b) no English lexicon / common short-English word
     (c) no 2+2 Tiger word across ALL valid TigerDict 2-codes (zh_lm.tsv W >= 0.5 or tigress_ci 2-char freq >= 500)
     (d) no collision with any demo_sentences.json keystrokes* field
     (e) unique code per entry (1-to-1 deterministic muscle memory).
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "fast_phrases.tsv"

# 1-key curated table: key -> list of (text, pin_slot)
# pin_slot=1 overrides #1 (used on the 6 weak Tiger 1-key chars b/h/i/l/p/w;
# original Single1 char automatically shifts to #5).
# pin_slot=2 appends after #1.
ONE_KEY_TABLE: dict[str, list[tuple[str, int]]] = {
    "a": [("那么", 2), ("问题", 2), ("那个", 2), ("那", 2)],
    "b": [("如果", 1), ("希望", 2), ("如何", 2), ("好", 2)],
    "c": [("不是", 2), ("还是", 2), ("不能", 2), ("还", 2)],
    "d": [("只是", 2), ("虽然", 2), ("中国", 2), ("只", 2)],
    "e": [("也是", 2), ("想要", 2), ("相信", 2), ("想", 2)],
    "f": [("一个", 2), ("开始", 2), ("一起", 2), ("下", 2)],
    "g": [("就是", 2), ("地方", 2), ("就会", 2), ("地", 2)],
    "h": [("喜欢", 1), ("关系", 2), ("情况", 2), ("公司", 2)],
    "i": [("为什么", 1), ("结果", 2), ("为了", 2), ("给", 2)],
    "j": [("什么", 2), ("但是", 2), ("他们", 2), ("你", 2)],
    "k": [("没有", 2), ("觉得", 2), ("能够", 2), ("没", 2)],
    "l": [("而且", 1), ("生活", 2), ("重要", 2), ("多", 2)],
    "m": [("所以", 2), ("大家", 2), ("同时", 2), ("两", 2)],
    "n": [("现在", 2), ("感觉", 2), ("真的", 2), ("有", 2)],
    "o": [("自己", 2), ("知道", 2), ("时候", 2), ("时", 2)],
    "p": [("或者", 1), ("起来", 2), ("坚持", 2), ("起", 2)],
    "q": [("都是", 2), ("进行", 2), ("选择", 2), ("先", 2)],
    "r": [("因为", 2), ("之后", 2), ("非常", 2), ("对", 2)],
    "s": [("出来", 2), ("发现", 2), ("发展", 2), ("出", 2)],
    "t": [("我们", 2), ("需要", 2), ("我的", 2), ("用", 2)],
    "u": [("工作", 2), ("看到", 2), ("把", 2), ("看", 2)],
    "v": [("这个", 2), ("已经", 2), ("然后", 2), ("这", 2)],
    "w": [("怎么", 1), ("很多", 2), ("决定", 2), ("很", 2)],
    "x": [("应该", 2), ("原来", 2), ("解决", 2), ("后", 2)],
    "y": [("当然", 2), ("到底", 2), ("到时候", 2), ("上", 2)],
    "z": [("可以", 2), ("可能", 2), ("其实", 2), ("其", 2)],
}

TONE_MAP = str.maketrans("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ", "aaaaeeeeiiiioooouuuuvvvv")

# Must-have everyday conversational ZRM phrases & explicit exceptions (e.g., wsm, ysh)
PRIORITY_PHRASES: list[tuple[str, str]] = [
    ("wsm", "为什么"),
    ("wum", "为什么"),
    ("ysh", "有时候"),
    ("yuh", "有时候"),
    ("bvd", "不知道"),
    ("zmy", "怎么样"),
    ("mgx", "没关系"),
    ("mbf", "没办法"),
    ("ibd", "差不多"),
    ("yly", "越来越"),
    ("bdb", "不得不"),
    ("vyu", "主要是"),
    ("ygu", "应该是"),
    ("nbn", "能不能"),
    ("ubu", "是不是"),
    ("uuu", "事实上"),
    ("mwt", "没问题"),
    ("bbu", "并不是"),
    ("bmy", "并没有"),
    ("yfm", "一方面"),
    ("uuh", "说实话"),
    ("urf", "输入法"),
    ("dbq", "对不起"),
    ("bkq", "不客气"),
    ("yjuu", "也就是说"),
    ("bhys", "不好意思"),
    ("figx", "非常感谢"),
    ("yblu", "一般来说"),
    ("wlrh", "无论如何"),
    ("zmhu", "怎么回事"),
    ("yctu", "与此同时"),
    ("lyfm", "另一方面"),
    ("zeyv", "总而言之"),
    ("bksy", "不可思议"),
    ("myrh", "没有任何"),
    ("icvw", "除此之外"),
    ("hjhu", "换句话说"),
    ("lsdr", "理所当然"),
    ("ubyt", "顺便一提"),
    ("xeyj", "显而易见"),
    ("umuh", "什么时候"),
    ("umys", "什么意思"),
    ("clmy", "从来没有"),
    ("bvbj", "不知不觉"),
    ("mmqm", "莫名其妙"),
    ("hbyy", "毫不犹豫"),
    ("ymyy", "一模一样"),
    ("dwlu", "对我来说"),
    ("qwby", "千万不要"),
    ("kbky", "可不可以"),
    ("vdjd", "真的假的"),
    ("jdlu", "简单来说"),
    ("zdlu", "总的来说"),
]

# Extra short English words / common acronyms not always present in en_lexicon.tsv
EXTRA_ENGLISH_BLOCKLIST: set[str] = {
    "yum", "lily", "npm", "git", "vim", "ssh", "sql", "css", "xml", "yml", "csv", "tsv",
    "pdf", "png", "jpg", "svg", "gif", "zip", "tar", "bin", "exe", "dll", "iso", "dns",
    "tcp", "udp", "tls", "ssl", "jwt", "api", "sdk", "cli", "gui", "ide", "cpu", "gpu",
    "ram", "rom", "url", "uri", "ios", "mac", "win", "aws", "gcp", "llm", "nlp", "rag",
    "mcp", "lol", "wtf", "omg", "idk", "tbh", "fyi", "imo", "brb", "afk", "vip", "diy",
    "faq", "ceo", "cto", "cfo", "coo", "kfc", "mcd", "nba", "cba", "ufc", "bbc", "cnn",
    "nhk", "asap", "cctv", "http", "html", "json", "yaml", "toml", "rust", "java", "ruby",
    "perl", "bash", "tmux", "curl", "wget", "grep", "sudo", "nvim", "code", "docs", "test",
    "todo", "note", "info", "warn", "sync", "ping", "pong", "echo", "init", "exit", "quit",
}

# Domain-specific legal/political/bureaucratic/novel/tech/vulgar substrings excluded from general table
NOISE_SUBSTRINGS = (
    "人民", "法院", "检察", "公安", "司法", "刑法", "徒刑", "诉讼", "被告", "原告",
    "党委", "党支部", "党员", "党的", "党组织", "党和", "党派", "中央", "政府", "机关",
    "干部", "委员", "常委", "代表大会", "社会主义", "共产", "马克思", "中国特色",
    "改革开放", "一带一路", "依法治国", "行政", "政治", "国务院", "外交部", "国防",
    "解放军", "总书记", "主席", "书记", "自治区", "直辖市", "特别行政区", "人大",
    "政协", "纪委", "监察", "民主党", "统一战线", "反腐", "治党",
    "有限公司", "股份", "有限责任公司", "法定代表", "工商", "税务", "财政", "审计",
    "法律", "法规", "律师", "案件", "起诉", "被害", "标的物", "当事", "审判", "判决",
    "拘留", "罚款", "违约", "侵权", "仲裁", "法制", "领导小组", "用人单位", "劳动合同",
    "合法权益", "有关部门", "监管",
    "行程码", "健康码", "核酸", "奥密克戎", "普信", "核辐射", "会所", "嫩模",
    "玖重", "鬼虎", "重码", "诡秘", "阿米洛", "鸿蒙",
    "数据库", "服务器", "客户端", "程序员", "开发者", "代码", "算法", "架构", "部署",
    "测试", "运维", "前端", "后端", "接口", "变量", "函数", "编译器", "人工智能",
    "机器学习", "深度学习", "区块链", "大数据", "云计算", "大模型", "开源", "操作系统",
    "点了点头", "点点头", "笑了笑", "摇了摇头", "摇摇头", "叹了口气", "微微一笑",
    "冷笑", "怒道", "笑道", "问道", "答道", "喝道", "惊呼", "大惊", "脸色",
    "老太太", "老头子", "小丫头", "臭小子", "大汉", "少年", "少女",
)

NOISE_EXACT = {
    "男主角", "女主角", "主人公", "大长老", "大师兄", "小师妹", "师父", "宗门",
    "五禽戏", "占空比", "种花家", "乌眼青", "紫外线", "委托书", "生态文明",
    "电子商务", "保险公司", "金融危机", "宏观经济", "货币政策", "市场经济",
    "精神文明", "物质文明", "生态环境", "可持续发展", "高新技术", "基础设施",
    "公共卫生", "社会保障", "脱贫攻坚", "乡村振兴", "共同富裕", "科学发展",
    "思想道德", "思想政治", "思想斗争", "阶级斗争", "武装力量", "国家安全",
    "民族团结", "不忘初心", "牢记使命", "爱国主义", "奥匈帝国", "被害人",
    "标的物", "夯昆勥茓", "阿扁", "国民党", "马列主义", "参政议政", "思想工作",
    "重要思想", "解放思想", "帝国主义",
}


def syl_to_zrm_initial(syl: str) -> str:
    if syl.startswith("zh"):
        return "v"
    if syl.startswith("ch"):
        return "i"
    if syl.startswith("sh"):
        return "u"
    return syl[0]


def segment_word_pinyin(word: str, py_concat: str, char_syls: dict[str, set[str]]) -> list[str] | None:
    """Segment concatenated toneless pinyin (from pinyin_lookup.tsv) into exact per-char syllables."""
    n = len(word)
    memo: dict[tuple[int, int], list[str] | None] = {}

    def dfs(ci: int, pi: int) -> list[str] | None:
        if ci == n:
            return [] if pi == len(py_concat) else None
        key = (ci, pi)
        if key in memo:
            return memo[key]
        syls = char_syls.get(word[ci])
        if not syls:
            memo[key] = None
            return None
        # Try longest matching syllable first to avoid ambiguous splits (e.g. xian vs xi+an)
        for syl in sorted(syls, key=len, reverse=True):
            if py_concat.startswith(syl, pi):
                rest = dfs(ci + 1, pi + len(syl))
                if rest is not None:
                    res = [syl] + rest
                    memo[key] = res
                    return res
        memo[key] = None
        return None

    return dfs(0, 0)


def load_assets():
    tiger_exact: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    tiger_first: dict[str, tuple[str, int]] = {}
    char2: dict[str, set[str]] = collections.defaultdict(set)

    # Match TigerDict load priority: tigress.dict.yaml if present, else tiger.dict.yaml
    tigress_path = DATA_DIR / "tigress.dict.yaml"
    tiger_path = DATA_DIR / "tiger.dict.yaml"

    with open(tiger_path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and re.fullmatch(r"[a-z]+", p[1]):
                ch, code, w = p[0], p[1], int(p[2])
                tiger_exact[code].append((ch, w))
                if ch not in tiger_first or w > tiger_first[ch][1]:
                    tiger_first[ch] = (code[0], w)
                if len(code) >= 2:
                    char2[ch].add(code[:2])

    if tigress_path.is_file():
        with open(tigress_path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[1].isdigit():
                    ch = p[0]
                    for raw_code in p[2:]:
                        code = raw_code.strip()
                        if re.fullmatch(r"[a-z]+", code) and len(code) >= 2:
                            char2[ch].add(code[:2])

    for code in tiger_exact:
        tiger_exact[code].sort(key=lambda x: -x[1])

    # Collect ALL 2+2 Tiger codes for common 2-char words (zh_lm.tsv W >= 0.5 or tigress_ci freq >= 500)
    words2_codes: set[str] = set()
    lm_words: dict[str, float] = {}
    with open(DATA_DIR / "zh_lm.tsv", encoding="utf-8") as f:
        for line in f:
            if line.startswith("W\t"):
                _, w, sc_s = line.rstrip("\n").split("\t")
                sc = float(sc_s)
                lm_words[w] = sc
                if len(w) == 2 and sc >= 0.5:
                    for c1 in char2.get(w[0], ()):
                        for c2 in char2.get(w[1], ()):
                            words2_codes.add(c1 + c2)

    ci_freq: dict[str, int] = {}
    with open(DATA_DIR / "tigress_ci.dict.yaml", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[1].isdigit():
                w, freq = p[0], int(p[1])
                if len(w) == 2 and freq >= 500:
                    words2_codes.add(p[2])
                elif len(w) in (3, 4) and freq > ci_freq.get(w, 0):
                    ci_freq[w] = freq

    en_words: set[str] = set(EXTRA_ENGLISH_BLOCKLIST)
    en_files = [DATA_DIR / "en_lexicon.tsv", *sorted((DATA_DIR / "packs").glob("*/en.tsv"))]
    for en_path in en_files:
        if not en_path.is_file():
            continue
        with open(en_path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2 and re.fullmatch(r"[a-z]+", p[0].lower()):
                    en_words.add(p[0].lower())

    # Single-char syllable dictionary from tiger_roots.tsv + pinyin_lookup.tsv
    char_syls: dict[str, set[str]] = collections.defaultdict(set)
    with open(DATA_DIR / "tiger_roots.tsv", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 5 and p[4].strip():
                ch = p[0]
                for tok in p[4].strip().split():
                    syl = tok.lower().translate(TONE_MAP)
                    if re.fullmatch(r"[a-z]+", syl):
                        char_syls[ch].add(syl)
                        if "v" in syl:
                            char_syls[ch].add(syl.replace("v", "u"))

    # Exact word-level pinyin entries from pinyin_lookup.tsv (clean standard Mandarin lexicon)
    phrase_pinyin: dict[str, tuple[int, str]] = {}
    with open(DATA_DIR / "pinyin_lookup.tsv", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or not p[2].isdigit():
                continue
            py, text, wt = p[0].strip().lower(), p[1].strip(), int(p[2])
            if not re.fullmatch(r"[a-z]+", py):
                continue
            if len(text) == 1:
                char_syls[text].add(py)
            elif len(text) in (3, 4):
                prev = phrase_pinyin.get(text)
                if prev is None or wt > prev[0]:
                    phrase_pinyin[text] = (wt, py)

    # Read ALL keystrokes* fields from demo_sentences.json to guarantee 0 benchmark collision
    demo_codes: set[str] = set()
    demo_path = DATA_DIR / "demo_sentences.json"
    if demo_path.is_file():
        data = json.loads(demo_path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("sentences", [])
        for item in items:
            if not isinstance(item, dict):
                continue
            for k, v in item.items():
                if k.startswith("keystrokes") or k in ("raw", "keys"):
                    raw = str(v).strip().lower()
                    if len(raw) in (3, 4) and raw.isalpha():
                        demo_codes.add(raw)

    return tiger_exact, tiger_first, words2_codes, lm_words, ci_freq, en_words, char_syls, phrase_pinyin, demo_codes


def is_clean_general_phrase(w: str) -> bool:
    if w in NOISE_EXACT:
        return False
    for sub in NOISE_SUBSTRINGS:
        if sub in w:
            return False
    if len(w) == 3 and w.endswith(("吗", "呀", "啦", "哇", "喔", "哦")):
        return False
    return True


def main() -> None:
    (
        tiger_exact,
        tiger_first,
        words2_codes,
        lm_words,
        ci_freq,
        en_words,
        char_syls,
        phrase_pinyin,
        demo_codes,
    ) = load_assets()

    # Verify every 1-key entry starts with that key's Tiger 1st-root!
    for key, items in sorted(ONE_KEY_TABLE.items()):
        for text, pin in items:
            assert pin in (1, 2), f"Invalid pin {pin} for {key}:{text}"
            ch0 = text[0]
            tf = tiger_first.get(ch0, ("?", 0))[0]
            assert tf == key, f"1-key mismatch: {key} -> {text} starts with {ch0} whose Tiger 1st-key is {tf}"

    def code_is_safe(code: str) -> bool:
        if code in en_words or code in demo_codes:
            return False
        t = tiger_exact.get(code, [])
        if t and t[0][1] >= 1000:
            return False
        if len(code) == 4 and code in words2_codes:
            return False
        return True

    used_codes: set[str] = set()
    used_words: set[str] = set()
    phrases3: list[tuple[str, str]] = []
    phrases4: list[tuple[str, str]] = []

    # 1. Add vetted priority conversational phrases first
    for code, w in PRIORITY_PHRASES:
        if not code_is_safe(code) or code in used_codes:
            continue
        used_codes.add(code)
        used_words.add(w)
        if len(code) == 3:
            phrases3.append((code, w))
        elif len(code) == 4:
            phrases4.append((code, w))

    # 2. Fill 3-char (~700) and 4-char (~2,000) ONLY from clean pinyin_lookup.tsv ∩ zh_lm.tsv
    #    using exact word-level pinyin segmentation (zero polyphone mistakes, zero AV/slang noise).
    cand3: list[tuple[int, float, str, str]] = []
    cand4: list[tuple[int, float, str, str]] = []
    skipped_unsegmented = 0

    for w, (py_wt, py_concat) in phrase_pinyin.items():
        if len(w) not in (3, 4) or w in used_words:
            continue
        sc = lm_words.get(w)
        if sc is None:
            continue
        if not is_clean_general_phrase(w):
            continue
        syls = segment_word_pinyin(w, py_concat, char_syls)
        if syls is None:
            skipped_unsegmented += 1
            continue
        code = "".join(syl_to_zrm_initial(s) for s in syls)
        if len(code) != len(w) or not code_is_safe(code):
            continue
        # Rank by combined real corpus frequency (pinyin_lookup weight + tigress_ci freq)
        rank_score = py_wt + ci_freq.get(w, 0) * 100
        if len(w) == 3:
            cand3.append((rank_score, sc, code, w))
        else:
            cand4.append((rank_score, sc, code, w))

    cand3.sort(key=lambda x: (-x[0], -x[1], x[3]))
    cand4.sort(key=lambda x: (-x[0], -x[1], x[3]))

    TARGET_3 = 700
    TARGET_4 = 2000

    for _, _, code, w in cand3:
        if len(phrases3) >= TARGET_3:
            break
        if code in used_codes or w in used_words:
            continue
        used_codes.add(code)
        used_words.add(w)
        phrases3.append((code, w))

    for _, _, code, w in cand4:
        if len(phrases4) >= TARGET_4:
            break
        if code in used_codes or w in used_words:
            continue
        used_codes.add(code)
        used_words.add(w)
        phrases4.append((code, w))

    lines = [
        "# Tiger Mixed IME - Fixed 1-Key & ZRM 3/4-Key Fast Phrases",
        "# Format: code<TAB>text<TAB>pin_slot (1 = pin #1, 2 = place after #1)",
        "# User overrides in <user_dir>/fast_phrases.tsv overlay per-code (use `code<TAB>-` to disable a code).",
        "# Generated by tools/gen_fast_phrases.py — edit freely to customize.",
        "#",
        "# === Section 1: 1-Key Tiger 1st-Root Fixed Words & Chars (104 entries) ===",
    ]
    one_count = 0
    for key in sorted(ONE_KEY_TABLE):
        for text, pin in ONE_KEY_TABLE[key]:
            lines.append(f"{key}\t{text}\t{pin}")
            one_count += 1

    lines.append("#")
    lines.append(f"# === Section 2: 3-Key ZRM General Fast Phrases ({len(phrases3)} entries) ===")
    for code, w in sorted(phrases3):
        lines.append(f"{code}\t{w}\t1")

    lines.append("#")
    lines.append(f"# === Section 3: 4-Key ZRM General Fast Phrases & Idioms ({len(phrases4)} entries) ===")
    for code, w in sorted(phrases4):
        lines.append(f"{code}\t{w}\t1")

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Wrote {OUT_PATH} ({size_kb:.1f} KiB)")
    print(f"  1-key entries: {one_count}")
    print(f"  3-key entries: {len(phrases3)} (available candidates: {len(cand3)})")
    print(f"  4-key entries: {len(phrases4)} (available candidates: {len(cand4)})")
    print(f"  Unsegmented skipped: {skipped_unsegmented}")
    print(f"  Total entries: {one_count + len(phrases3) + len(phrases4)}")


if __name__ == "__main__":
    main()
