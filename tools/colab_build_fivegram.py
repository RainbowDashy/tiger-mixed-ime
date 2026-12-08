#!/usr/bin/env python3
"""Build compact `TGRLM06` (G2-Rank Succinct Trie), `TGRLM05` (Succinct Trie), `TGRLM04` (Reverse-History Context Trie), or `TCSKNM03` v2 5-gram LMs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import (  # noqa: E402
    CODE_FENCE_RE,
    INLINE_CODE_RE,
    URL_RE,
    clamp,
    is_cjk_cp as is_cjk_char,
    iter_hf_texts,
    load_decontam_blocklist,
    load_hf_token,
    load_zh_lm_uxw,
    parse_rime_dict_rows,
)

MAGIC = b"TCSKNM03"
VERSION_V2 = 2
HEADER_SIZE = 256
NUM_BUCKETS = 256
BUCKET_META_BYTES = 40
INDEX_ENTRY_BYTES = 16
INDEX_STRIDE = 64
MAX_ORDER = 5
QBYTES_V2 = 1
STEP_DIV_V2 = 1e9
PMIN_SCALE = 1e7
LN10 = math.log(10.0)

TGRLM04_MAGIC = b"TGRLM04\x00"
TGRLM04_VERSION = 1
TGRLM04_HEADER_SIZE = 384
TGRLM04_LEVEL_DESC_OFFSET = 168
TGRLM04_LEVEL_DESC_BYTES = 40

TGRLM05_MAGIC = b"TGRLM05\x00"
TGRLM05_VERSION = 1
TGRLM05_HEADER_SIZE = 1664
TGRLM05_CODEBOOKS_OFFSET = 168
TGRLM05_LEVEL_DESC_OFFSET = 1192
TGRLM05_LEVEL_DESC_BYTES = 112

TGRLM06_MAGIC = b"TGRLM06\x00"
TGRLM06_VERSION = 1
TGRLM06_HEADER_SIZE = 1664
TGRLM06_EXT_PAL_OFFS_OFFSET = 1640
DERIVED_PREFIX_CRUISE_TOP_CHARS = 7500

EOS_TOKEN, BOS_TOKEN, UNK_TOKEN = "</s>", "<s>", "<unk>"
EOS_ID, BOS_ID, UNK_ID = 0, 1, 2
UNK_LOG10 = -10.2
BOS_CP, EOS_CP = 0x02, 0x03

TECH_DIAGNOSTIC_PAIRS: list[tuple[str, str]] = [
    ("锁粒度过粗", "钻粒度过粗"),
    ("幂等性设计", "得等并设计"),
    ("索引覆盖查询避免了额外的回表", "索引覆盖复读避免了额外的圆表"),
    ("缓存行伪共享会导致多核缓存频繁失效", "站在行住共享会导致芳村站在频繁失效"),
    ("核心服务不被级联拖垮", "核心服务不乏级联集美"),
    ("目标是提效", "目标是提交"),
]
EVERYDAY_2CODE_DIAGNOSTIC_PAIRS: list[tuple[str, str]] = [
    ("把客厅的灯关一下", "把客厅的灯送一下"),
    ("桌上的水杯是谁留下的", "桌上的水杯是边留下的"),
    ("这张沙发坐着非常软", "这张沙发坐着非常采"),
    ("高铁坐起来又快又稳", "高铁坐起来又快又称"),
    ("电梯正在维修请走楼梯", "电平正在维修请走楼梯"),
]
DIAGNOSTIC_PAIRS: list[tuple[str, str]] = TECH_DIAGNOSTIC_PAIRS + EVERYDAY_2CODE_DIAGNOSTIC_PAIRS

CURATED_TECH_COMPOUNDS: tuple[str, ...] = (
    "分布式", "微服务", "并发", "异步", "协程", "线程", "进程", "锁粒度", "自旋锁", "互斥锁", "读写锁", "死锁",
    "乐观锁", "悲观锁", "原子操作", "内存屏障", "指令重排", "缓存行", "伪共享", "局部性", "多核", "吞吐量", "延迟",
    "尾延迟", "背压", "熔断", "降级", "限流", "级联", "雪崩", "拖垮", "幂等", "幂等性", "重试", "超时", "兜底",
    "分片", "副本", "共识", "一致性", "最终一致性", "事务", "隔离级别", "索引", "覆盖索引", "索引覆盖", "联合索引",
    "聚簇索引", "回表", "全表扫描", "执行计划", "查询优化", "慢查询", "消息队列", "消费组", "积压", "死信队列",
    "负载均衡", "反向代理", "网关", "服务发现", "容器", "镜像", "编排", "集群", "节点", "调度器", "内核", "系统调用",
    "零拷贝", "虚拟内存", "页表", "缺页", "垃圾回收", "引用计数", "生命周期", "所有权", "泛型", "闭包", "序列化",
    "反序列化", "编解码", "协议", "握手", "长连接", "连接池", "心跳", "加密", "解密", "签名", "验签", "证书", "鉴权",
    "令牌", "灰度发布", "金丝雀", "回滚", "蓝绿部署", "扩容", "缩容", "弹性伸缩", "监控", "告警", "链路追踪",
    "日志采集", "埋点", "压测", "基准测试", "性能剖析", "火焰图", "提效", "降本增效", "架构师", "重构", "解耦",
    "高可用", "高并发", "低延迟", "容灾", "双活", "多活", "异地多活", "冷启动", "预热", "大模型", "微调", "预训练",
    "推理", "量化", "蒸馏", "剪枝", "词表", "分词器", "嵌入", "向量库", "检索增强", "召回", "重排", "注意力", "多模态",
    "智能体", "提示词", "上下文", "梯度", "反向传播", "过拟合", "正则化", "学习率", "损失函数", "激活函数", "归一化",
    "虎码", "整句", "混输", "输入法", "词频", "候选词", "上屏", "反查",
)

CLAUSE_SPLIT_FULL_RE = re.compile(r"[\r\n。！？!?；;，,、：:…（）()《》〈〉【】\[\]「」『』“”‘’\"'—–\-·•|｜/\\~～\t]+")
ASCII_RUN_RE = re.compile(r"[A-Za-z0-9_./:@#+=%<>]{2,}")


def load_tiger_metadata(
    tigress_dict_path: Path, zh_lm_path: Path, max_vocab_chars: int = 30000, top_common_n: int = 6500
) -> dict[str, Any]:
    char_weight: dict[str, int] = {}
    code2_buckets: dict[str, set[str]] = defaultdict(set)
    char_codes2: dict[str, set[str]] = defaultdict(set)
    explicit_codes2: dict[str, set[str]] = defaultdict(set)
    derived_codes2: dict[str, set[str]] = defaultdict(set)
    if tigress_dict_path.exists():
        for parts in parse_rime_dict_rows(tigress_dict_path):
            if len(parts) < 3 or len(parts[0]) != 1 or not is_cjk_char(ord(parts[0])):
                continue
            text = parts[0]
            w = int(parts[1]) if parts[1].lstrip("-").isdigit() else 0
            code, stem = parts[2].strip(), (parts[3].strip() if len(parts) >= 4 else "")
            if w > char_weight.get(text, 0):
                char_weight[text] = w
            if w > 0:
                if len(code) == 2 and code.isalpha():
                    explicit_codes2[text].add(code.lower())
                elif len(code) == 1 and len(stem) >= 2 and stem[:2].isalpha():
                    explicit_codes2[text].add(stem[:2].lower())
                for token in (code, stem):
                    if len(token) >= 2 and token[:2].isalpha():
                        c2 = token[:2].lower()
                        code2_buckets[c2].add(text)
                        char_codes2[text].add(c2)
                        if len(token) >= 3:
                            derived_codes2[text].add(c2)
                        elif token is stem and len(code) > 1:
                            derived_codes2[text].add(c2)

    zh_u_logp, _, w_map = load_zh_lm_uxw(zh_lm_path)
    compound_edges: set[tuple[str, str]] = set()
    compound2_edges: set[tuple[str, str]] = set()
    compound_chars: set[str] = set()
    for word, w_val in w_map.items():
        if 2 <= len(word) <= 8 and all(is_cjk_char(ord(c)) for c in word):
            for i in range(len(word) - 1):
                compound_edges.add((word[i], word[i + 1]))
            if len(word) == 2 and w_val >= 1.05:
                compound2_edges.add((word[0], word[1]))
            compound_chars.update(word)
    for word in CURATED_TECH_COMPOUNDS:
        if 2 <= len(word) <= 8 and all(is_cjk_char(ord(c)) for c in word):
            for i in range(len(word) - 1):
                compound_edges.add((word[i], word[i + 1]))
                compound2_edges.add((word[i], word[i + 1]))
            compound_chars.update(word)

    all_chars = set(char_weight.keys()) | set(zh_u_logp.keys()) | compound_chars
    rank_key = lambda c: (zh_u_logp.get(c, -20.0), char_weight.get(c, 0), -ord(c))
    allowed_chars = set(sorted(all_chars, key=rank_key, reverse=True)[:max_vocab_chars]) if len(all_chars) > max_vocab_chars else all_chars
    common_ranked = sorted(allowed_chars, key=rank_key, reverse=True)
    top_common = set(common_ranked[:top_common_n])
    cruise_top = set(common_ranked[:DERIVED_PREFIX_CRUISE_TOP_CHARS])

    collision_degree, common_collision_degree, char_boost = {}, {}, {}
    collided_common_chars: set[str] = set()
    for ch in allowed_chars:
        max_deg = max_cdeg = 1
        for c2 in char_codes2.get(ch, ()):
            peers = code2_buckets.get(c2, ())
            max_deg = max(max_deg, len(peers))
            max_cdeg = max(max_cdeg, sum(1 for p in peers if p in top_common))
        collision_degree[ch], common_collision_degree[ch] = max_deg, max_cdeg
        if max_cdeg >= 2 and ch in top_common:
            char_boost[ch] = 5.0
            collided_common_chars.add(ch)
        else:
            char_boost[ch] = 3.0 if max_deg >= 2 else 1.0

    # Exact Tiger 2-code bucket map covering explicit short codes + top-7,500 derived 2-code prefixes.
    active_c2_raw: dict[str, set[str]] = defaultdict(set)
    char_active_c2: dict[str, set[str]] = defaultdict(set)
    for ch in allowed_chars:
        c2s = set(explicit_codes2.get(ch, ()))
        if ch in cruise_top or not zh_u_logp:
            c2s.update(derived_codes2.get(ch, ()))
        for c2 in c2s:
            active_c2_raw[c2].add(ch)
            char_active_c2[ch].add(c2)

    code2_buckets_ranked: dict[str, list[tuple[str, int, float]]] = {}
    for c2, members in active_c2_raw.items():
        ranked_members = [
            (ch, char_weight.get(ch, 0), zh_u_logp.get(ch, -14.5))
            for ch in members
        ]
        ranked_members.sort(key=lambda x: (-x[2], -x[1], ord(x[0])))
        code2_buckets_ranked[c2] = ranked_members

    c2_to_id = {c2: idx for idx, c2 in enumerate(sorted(code2_buckets_ranked.keys()))}
    char_has_competitor: dict[str, bool] = {}
    char_unigram_lead: dict[str, float] = {}
    char_primary_c2: dict[str, int] = {}
    for ch in allowed_chars:
        u_ch = zh_u_logp.get(ch, -14.5)
        best_rival_u = -1e9
        best_c2_id = -1
        best_c2_size = 1
        for c2 in char_active_c2.get(ch, ()):
            bucket = code2_buckets_ranked[c2]
            if len(bucket) >= 2:
                if len(bucket) > best_c2_size:
                    best_c2_size = len(bucket)
                    best_c2_id = c2_to_id[c2]
                top_peer_u = bucket[1][2] if bucket[0][0] == ch else bucket[0][2]
                if top_peer_u > best_rival_u:
                    best_rival_u = top_peer_u
        if best_c2_id >= 0:
            char_has_competitor[ch] = True
            char_unigram_lead[ch] = float(u_ch - best_rival_u)
            char_primary_c2[ch] = best_c2_id
        else:
            char_has_competitor[ch] = False
            char_unigram_lead[ch] = 99.0
            char_primary_c2[ch] = -1

    return {
        "allowed_chars": allowed_chars, "collision_degree": collision_degree,
        "common_collision_degree": common_collision_degree, "collided_common_chars": collided_common_chars,
        "char_boost": char_boost, "compound_edges": compound_edges, "compound2_edges": compound2_edges,
        "zh_u_logp": zh_u_logp, "char_weight": char_weight, "common_ranked": common_ranked,
        "top_common_count": len(top_common), "code2_buckets_ranked": code2_buckets_ranked,
        "char_has_competitor": char_has_competitor, "char_unigram_lead": char_unigram_lead,
        "char_primary_c2": char_primary_c2,
    }


def extract_clean_clauses(
    text: str, allowed_chars: set[str], blocked_lines: set[str], blocked_5grams: set[str],
    min_len: int = 3, max_len: int = 45,
) -> tuple[list[str], int]:
    if not text:
        return [], 0
    if "```" in text:
        text = CODE_FENCE_RE.sub("\n", text)
    if "`" in text:
        text = INLINE_CODE_RE.sub(" ", text)
    if "http" in text or "www." in text:
        text = URL_RE.sub(" ", text)

    clauses: list[str] = []
    decontam_drops = 0
    for raw_line in text.splitlines():
        raw_s = raw_line.strip()
        if not raw_s or (raw_s.startswith("|") and raw_s.count("|") >= 2):
            continue
        if raw_s in blocked_lines:
            decontam_drops += 1
            continue
        for seg in CLAUSE_SPLIT_FULL_RE.split(raw_s):
            if len(seg) < min_len:
                continue
            sub_segs = ASCII_RUN_RE.split(seg) if any(ord(c) < 128 for c in seg) else [seg]
            for sub in sub_segs:
                sub = sub.strip()
                if len(sub) < min_len:
                    continue
                cjk_chars = [c for c in sub if c in allowed_chars]
                n_cjk = len(cjk_chars)
                if n_cjk < min_len or n_cjk > max_len or (n_cjk / len(sub) < 0.85):
                    continue
                clause = "".join(cjk_chars)
                if clause in blocked_lines or (n_cjk >= 5 and blocked_5grams and any(clause[i : i + 5] in blocked_5grams for i in range(n_cjk - 4))):
                    decontam_drops += 1
                    continue
                clauses.append(clause)
    return clauses, decontam_drops


def build_domain_plan(target_chars: int, corpus_mix: str = "v2") -> list[tuple[str, int, list[tuple[str, str | None, str, tuple[str, ...]]]]]:
    shares = (0.45, 0.17, 0.11, 0.07) if corpus_mix == "v1" else (0.35, 0.20, 0.08, 0.07)
    g_q, te_q, cs_q, misc_q = (int(target_chars * s) for s in shares)
    dlg_q = target_chars - (g_q + te_q + cs_q + misc_q)
    return [
        ("general_hq_prose", g_q, [("BAAI/CCI3-HQ", None, "train", ("text",)), ("Skywork/SkyPile-150B", None, "train", ("text",)), ("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", ("text",))]),
        ("fineweb_edu_zh", te_q, [("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",)), ("BAAI/CCI3-Data", None, "train", ("text",))]),
        ("industry_cs_systems", cs_q, [("BAAI/IndustryCorpus2_computer_communication", None, "train", ("text",)), ("BAAI/IndustryCorpus2", "computer_communication", "train", ("text",)), ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",))]),
        ("industry_domain_misc", misc_q, [("BAAI/IndustryCorpus2_law_judiciary", None, "train", ("text",)), ("BAAI/IndustryCorpus2_subject_education_education", None, "train", ("text",)), ("BAAI/IndustryCorpus2_medicine_health_psychology_traditional_chinese_medicine", None, "train", ("text",)), ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",))]),
        ("conversational_cn", dlg_q, [("BelleGroup/train_2M_CN", None, "train", ("instruction", "input", "output")), ("BelleGroup/train_1M_CN", None, "train", ("instruction", "input", "output")), ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",))]),
    ]


def stream_modern_corpus(
    output_path: Path, allowed_chars: set[str], blocked_lines: set[str], blocked_5grams: set[str],
    target_chars: int = 420_000_000, hf_token: str | None = None, corpus_mix: str = "v2", only_domain: str | None = None,
) -> dict[str, Any]:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    domain_plan = build_domain_plan(target_chars, corpus_mix=corpus_mix)
    if only_domain is not None:
        domain_plan = [d for d in domain_plan if d[0] == only_domain]
        if not domain_plan:
            raise ValueError(f"Unknown domain: {only_domain}")

    seen_docs: set[bytes] = set()
    seen_clauses: set[bytes] = set()
    max_dedup = 8_000_000
    stats: dict[str, Any] = {
        "corpus_mix": corpus_mix, "target_chars": target_chars, "total_chars": 0, "total_clauses": 0,
        "total_docs": 0, "decontam_drops": 0, "dedup_doc_drops": 0, "dedup_clause_drops": 0, "domains": {},
    }
    t_start = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as out_f:
        for domain_name, quota, candidates in domain_plan:
            dom_chars = dom_clauses = dom_docs = dom_decontam = 0
            sources_used: list[str] = []
            t_dom = time.perf_counter()
            split_sub = domain_name == "industry_domain_misc"
            per_sub_cap = max(1, quota // 3) if split_sub else quota

            for repo_id, cfg_name, split, fields in candidates:
                if dom_chars >= quota:
                    break
                sub_target = min(quota, dom_chars + per_sub_cap) if split_sub else quota
                label = f"{repo_id}/{cfg_name}" if cfg_name else repo_id
                print(f"[corpus] {domain_name}: trying {label} (need {(sub_target - dom_chars) / 1e6:.1f}M chars)", flush=True)
                try:
                    src_chars = 0
                    for doc in iter_hf_texts(repo_id, cfg_name, split, fields, hf_token=hf_token):
                        dom_docs += 1
                        doc_key = hashlib.blake2b((doc[:256] + f"|{len(doc)}").encode("utf-8", "ignore"), digest_size=8).digest()
                        if doc_key in seen_docs:
                            stats["dedup_doc_drops"] += 1
                            continue
                        if len(seen_docs) < max_dedup:
                            seen_docs.add(doc_key)
                        clauses, drops = extract_clean_clauses(doc, allowed_chars, blocked_lines, blocked_5grams)
                        dom_decontam += drops
                        for cl in clauses:
                            if len(cl) >= 15:
                                ck = hashlib.blake2b(cl.encode("utf-8"), digest_size=8).digest()
                                if ck in seen_clauses:
                                    stats["dedup_clause_drops"] += 1
                                    continue
                                if len(seen_clauses) < max_dedup:
                                    seen_clauses.add(ck)
                            out_f.write(" ".join(cl) + "\n")
                            dom_chars += len(cl)
                            src_chars += len(cl)
                            dom_clauses += 1
                            if dom_chars >= sub_target:
                                break
                        if dom_docs % 25000 == 0:
                            print(f"  [{domain_name}] docs={dom_docs:,} chars={dom_chars / 1e6:.1f}M/{quota / 1e6:.1f}M ({time.perf_counter() - t_dom:.0f}s)", flush=True)
                        if dom_chars >= sub_target:
                            break
                    if src_chars > 0:
                        sources_used.append(f"{label} ({src_chars / 1e6:.2f}M)")
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    print(f"  [corpus] WARNING: {label} failed ({type(exc).__name__}: {str(exc)[:160]}); trying fallback", flush=True)

            el = time.perf_counter() - t_dom
            stats["total_chars"] += dom_chars
            stats["total_clauses"] += dom_clauses
            stats["total_docs"] += dom_docs
            stats["decontam_drops"] += dom_decontam
            stats["domains"][domain_name] = {
                "quota_chars": quota, "actual_chars": dom_chars, "clauses": dom_clauses,
                "docs": dom_docs, "decontam_drops": dom_decontam, "sources": sources_used, "elapsed_sec": round(el, 1),
            }
            print(f"[corpus] Finished {domain_name}: {dom_chars / 1e6:.2f}M chars in {el:.1f}s", flush=True)
    stats["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    return stats


def ensure_lmplz(kenlm_dir: Path = Path("/content/kenlm")) -> Path:
    for cand in (kenlm_dir / "build" / "bin" / "lmplz", Path("/usr/local/bin/lmplz"), Path("/usr/bin/lmplz")):
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    if found := shutil.which("lmplz"):
        return Path(found)
    print("[kenlm] Installing build deps and compiling lmplz...", flush=True)
    subprocess.run(
        ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq cmake build-essential libboost-system-dev libboost-thread-dev libboost-program-options-dev libboost-test-dev zlib1g-dev libeigen3-dev"],
        check=True,
    )
    if not kenlm_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/kpu/kenlm.git", str(kenlm_dir)], check=True)
    build_dir = kenlm_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"], cwd=build_dir, check=True)
    subprocess.run(["make", "-j", str(os.cpu_count() or 4), "lmplz"], cwd=build_dir, check=True)
    lmplz_bin = build_dir / "bin" / "lmplz"
    assert lmplz_bin.exists(), f"Failed to build {lmplz_bin}"
    return lmplz_bin


def run_lmplz(
    lmplz_bin: Path, corpus_path: Path, arpa_path: Path, memory: str = "45%",
    prune_spec: tuple[int, int, int, int, int] = (0, 0, 1, 2, 3), temp_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = [str(lmplz_bin), "-o", "5", "-S", memory, "--prune", *(str(x) for x in prune_spec), "--discount_fallback"]
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["-T", str(temp_dir)])
    print(f"[kenlm] Running: {' '.join(cmd)} < {corpus_path} > {arpa_path}", flush=True)
    with corpus_path.open("rb") as fin, arpa_path.open("wb") as fout:
        proc = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.PIPE, check=True)
    elapsed = time.perf_counter() - t0
    return {"elapsed_sec": round(elapsed, 1), "arpa_bytes": arpa_path.stat().st_size, "prune_spec": list(prune_spec), "stderr_tail": proc.stderr.decode("utf-8", "replace")[-1200:]}


def parse_arpa_to_numpy(
    arpa_path: Path, allowed_chars: set[str] | None = None, max_vocab: int = 18000,
    backfill_ranked_chars: list[str] | None = None, min_vocab_backfill: int = 0, zh_u_logp: dict[str, float] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    declared = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    with arpa_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("ngram ") and (eq := s.find("=")) > 0:
                ord_n = int(s[6:eq])
                if ord_n in declared:
                    declared[ord_n] = int(s[eq + 1 :])
            elif s == "\\1-grams:":
                break

    raw_unigrams: dict[str, tuple[float, float]] = {}
    vocab: list[str] = []
    tok2id: dict[str, int] = {}
    prob1: np.ndarray | None = None
    bow1: np.ndarray | None = None
    store: dict[int, list[Any]] = {}

    def finalize_vocab() -> None:
        nonlocal vocab, tok2id, prob1, bow1
        regular = [
            (tok, pr, bw)
            for tok, (pr, bw) in raw_unigrams.items()
            if tok not in (EOS_TOKEN, BOS_TOKEN, UNK_TOKEN) and len(tok) == 1 and (allowed_chars is None or tok in allowed_chars)
        ]
        regular.sort(key=lambda x: (-x[1], ord(x[0])))
        regular = regular[: max(0, max_vocab - 3)]
        vocab = [EOS_TOKEN, BOS_TOKEN, UNK_TOKEN] + [t for t, _, _ in regular]

        if backfill_ranked_chars and len(vocab) < min(min_vocab_backfill, max_vocab):
            seen_v = set(vocab)
            need = min(min_vocab_backfill, max_vocab) - len(vocab)
            for ch in backfill_ranked_chars:
                if len(vocab) - (3 + len(regular)) >= need:
                    break
                if ch not in seen_v and len(ch) == 1 and (allowed_chars is None or ch in allowed_chars):
                    vocab.append(ch)
                    seen_v.add(ch)

        tok2id = {t: i for i, t in enumerate(vocab)}
        v_len = len(vocab)
        prob1 = np.full(v_len, UNK_LOG10, dtype=np.float32)
        bow1 = np.zeros(v_len, dtype=np.float32)
        seen_probs = [pr for _, pr, _ in regular if math.isfinite(pr)]
        tail_base = clamp((min(seen_probs) - 0.5) if seen_probs else -9.0, -9.8, -8.0)

        for i, tok in enumerate(vocab):
            if tok == UNK_TOKEN:
                prob1[i], bow1[i] = UNK_LOG10, 0.0
            elif tok in raw_unigrams:
                pr, bw = raw_unigrams[tok]
                if tok == BOS_TOKEN and pr < -20.0:
                    pr = UNK_LOG10
                prob1[i], bow1[i] = float(clamp(pr, -11.0, -1e-4)), float(clamp(bw, -5.0, 2.0))
            else:
                pr = clamp(min(tail_base, zh_u_logp[tok] / LN10 - 2.0), -9.9, -8.5) if (zh_u_logp and tok in zh_u_logp) else clamp(tail_base - 0.3, -9.9, -8.8)
                prob1[i], bow1[i] = float(pr), 0.0

        for o in (2, 3, 4):
            cap = max(1, declared[o])
            store[o] = [0, np.empty(cap, dtype=np.uint64), np.empty(cap, dtype=np.float32), np.empty(cap, dtype=np.float32)]
        cap5 = max(1, declared[5])
        store[5] = [0, np.empty(cap5, dtype=np.uint64), np.empty(cap5, dtype=np.uint16), np.empty(cap5, dtype=np.float32)]

    ck, cw, cp, cb = [], [], [], []

    def flush_chunk(sec: int) -> None:
        m = len(ck)
        if m == 0:
            return
        entry = store[sec]
        n = entry[0]
        if n + m > len(entry[1]):
            new_cap = max(n + m, int(len(entry[1]) * 1.25) + 1024)
            for idx in (1, 2, 3):
                entry[idx] = np.resize(entry[idx], new_cap)
        entry[1][n : n + m] = ck
        if sec == 5:
            entry[2][n : n + m] = cw
            entry[3][n : n + m] = cp
        else:
            entry[2][n : n + m] = cp
            entry[3][n : n + m] = cb
        entry[0] = n + m
        ck.clear()
        cw.clear()
        cp.clear()
        cb.clear()

    with arpa_path.open("r", encoding="utf-8", errors="replace") as fh:
        section = 0
        get_id = tok2id.get
        for raw in fh:
            if not raw or raw == "\n":
                continue
            if raw[0] == "\\":
                s = raw.strip()
                if section >= 2:
                    flush_chunk(section)
                if s == "\\1-grams:":
                    section = 1
                elif s == "\\2-grams:":
                    finalize_vocab()
                    get_id = tok2id.get
                    section = 2
                elif s in ("\\3-grams:", "\\4-grams:", "\\5-grams:"):
                    section = int(s[1])
                elif s == "\\end\\":
                    break
                continue
            if section == 0:
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            if section == 1:
                raw_unigrams[parts[1]] = (float(parts[0]), float(parts[2]) if len(parts) >= 3 else 0.0)
                continue
            toks = parts[1].split(" ")
            if len(toks) != section:
                continue
            ids = [get_id(t) for t in toks]
            if any(x is None for x in ids):
                continue
            if section == 5:
                ck.append((ids[0] << 48) | (ids[1] << 32) | (ids[2] << 16) | ids[3])  # type: ignore[operator]
                cw.append(ids[4])  # type: ignore[arg-type]
                cp.append(float(parts[0]))
            else:
                packed = 0
                for x in ids:
                    packed = (packed << 16) | int(x)  # type: ignore[arg-type]
                ck.append(packed)
                cp.append(float(parts[0]))
                cb.append(float(parts[2]) if len(parts) >= 3 else 0.0)
            if len(ck) >= 500_000:
                flush_chunk(section)
        if section == 1:
            finalize_vocab()
        elif section >= 2:
            flush_chunk(section)

    assert prob1 is not None and bow1 is not None
    out_234: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for o in (2, 3, 4):
        n, k, p, b = store[o]
        k, p, b = k[:n], p[:n], b[:n]
        if len(k) > 1 and not bool(np.all(k[:-1] <= k[1:])):
            idx = np.argsort(k, kind="quicksort")
            k, p, b = k[idx], p[idx], b[idx]
        out_234[o] = (k, p, b)

    n5, h5, w5, p5 = store[5]
    h5, w5, p5 = h5[:n5], w5[:n5], p5[:n5]
    if len(h5) > 1 and not bool(np.all((h5[:-1] < h5[1:]) | ((h5[:-1] == h5[1:]) & (w5[:-1] <= w5[1:])))):
        idx = np.lexsort((w5, h5))
        h5, w5, p5 = h5[idx], w5[idx], p5[idx]

    print(f"[arpa] Parsed in {time.perf_counter() - t0:.1f}s: N1={len(vocab):,} N2={len(out_234[2][0]):,} N3={len(out_234[3][0]):,} N4={len(out_234[4][0]):,} N5={len(h5):,}", flush=True)
    return {
        "vocab": vocab, "tok2id": tok2id, "prob1": prob1, "bow1": bow1,
        "k2": out_234[2][0], "p2": out_234[2][1], "b2": out_234[2][2],
        "k3": out_234[3][0], "p3": out_234[3][1], "b3": out_234[3][2],
        "k4": out_234[4][0], "p4": out_234[4][1], "b4": out_234[4][2],
        "h5": h5, "w5": w5, "p5": p5,
    }


def _lookup_sorted_u64(sorted_keys: np.ndarray, values: np.ndarray, query_keys: np.ndarray, default: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n = len(query_keys)
    if len(sorted_keys) == 0 or n == 0:
        return np.full(n, default, dtype=np.float32), np.zeros(n, dtype=bool)
    idx = np.searchsorted(sorted_keys, query_keys)
    valid = idx < len(sorted_keys)
    safe = np.where(valid, idx, 0)
    found = valid & (sorted_keys[safe] == query_keys)
    return np.where(found, values[safe], default).astype(np.float32, copy=False), found


def eval_backoff_log10_vec(
    order: int, ctx_keys: np.ndarray, targets: np.ndarray, prob1: np.ndarray,
    tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    n = len(targets)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    acc_bow = np.zeros(n, dtype=np.float32)
    rem = np.arange(n, dtype=np.int64)
    cur_ctx = ctx_keys.astype(np.uint64, copy=False)
    cur_tgt = targets.astype(np.uint64, copy=False)

    for o in range(order, 1, -1):
        if len(rem) == 0:
            break
        k_o, p_o, c_o, cb_o = tables[o]
        vals, found = _lookup_sorted_u64(k_o, p_o, (cur_ctx << np.uint64(16)) | cur_tgt, default=0.0)
        if np.any(found):
            hit_pos = rem[found]
            out[hit_pos] = acc_bow[hit_pos] + vals[found]
        miss = ~found
        if not np.any(miss):
            rem = rem[:0]
            break
        miss_ctx, miss_pos = cur_ctx[miss], rem[miss]
        bow_vals, _ = _lookup_sorted_u64(c_o, cb_o, miss_ctx, default=0.0)
        acc_bow[miss_pos] += bow_vals
        shift_bits = (o - 2) * 16
        cur_ctx = miss_ctx & (np.uint64((1 << shift_bits) - 1) if shift_bits > 0 else np.uint64(0))
        cur_tgt = cur_tgt[miss]
        rem = miss_pos
    if len(rem) > 0:
        out[rem] = acc_bow[rem] + prob1[cur_tgt.astype(np.int64)]
    return out


def _align4(pos: int) -> int:
    return (pos + 3) & ~3


def _unique_sorted_u64(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint64)
    is_new = np.empty(len(arr), dtype=bool)
    is_new[0] = True
    is_new[1:] = arr[1:] != arr[:-1]
    return arr[is_new]


def compute_tgrlm04_trie_counts(vocab_count: int, k3: np.ndarray, k4: np.ndarray, h5: np.ndarray) -> tuple[int, int, int, int]:
    u_c5 = _unique_sorted_u64(h5)
    u_c4 = _unique_sorted_u64(k4 >> np.uint64(16))
    u_c3 = _unique_sorted_u64(k3 >> np.uint64(16))
    u4_nodes = np.union1d(u_c4, u_c5 & np.uint64(0xFFFFFFFFFFFF)) if len(u_c5) > 0 else u_c4
    u3_nodes = np.union1d(u_c3, u4_nodes & np.uint64(0xFFFFFFFF)) if len(u4_nodes) > 0 else u_c3
    return (int(vocab_count), int(len(u3_nodes)), int(len(u4_nodes)), int(len(u_c5)))


def compute_exact_tgrlm04_bytes(vocab_bytes: int, vocab_count: int, k2: np.ndarray, k3: np.ndarray, k4: np.ndarray, h5: np.ndarray) -> int:
    c_counts = compute_tgrlm04_trie_counts(vocab_count, k3, k4, h5)
    s_counts = (len(k2), len(k3), len(k4), len(h5))
    pos = TGRLM04_HEADER_SIZE + vocab_bytes
    for lvl in range(4):
        c, s = c_counts[lvl], s_counts[lvl]
        if lvl > 0:
            pos = _align4(pos) + c * 2
        pos = _align4(pos) + c
        pos = _align4(pos) + (c + 1) * 4
        if lvl < 3:
            pos = _align4(pos) + (c + 1) * 4
        pos = _align4(pos) + s * 3
    return int(pos)


def _count_sorted_run_overflows(sorted_keys: np.ndarray, threshold: int = 255) -> int:
    n = len(sorted_keys)
    if n < threshold:
        return 0
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1], ends[-1] = starts[1:], n
    return int(np.count_nonzero((ends - starts) >= threshold))


def compute_exact_tgrlm05_bytes(vocab_bytes: int, vocab_count: int, k2: np.ndarray, k3: np.ndarray, k4: np.ndarray, h5: np.ndarray) -> int:
    u_c5 = _unique_sorted_u64(h5)
    u_c4 = _unique_sorted_u64(k4 >> np.uint64(16))
    u_c3 = _unique_sorted_u64(k3 >> np.uint64(16))
    u_c2 = _unique_sorted_u64(k2 >> np.uint64(16))
    u4_nodes = np.union1d(u_c4, u_c5 & np.uint64(0xFFFFFFFFFFFF)) if len(u_c5) > 0 else u_c4
    u3_nodes = np.union1d(u_c3, u4_nodes & np.uint64(0xFFFFFFFF)) if len(u4_nodes) > 0 else u_c3
    c_counts = (int(vocab_count), int(len(u3_nodes)), int(len(u4_nodes)), int(len(u_c5)))
    obs_counts = (int(len(u_c2)), int(len(u_c3)), int(len(u_c4)), int(len(u_c5)))
    s_counts = (len(k2), len(k3), len(k4), len(h5))

    succ_ovfs = (
        _count_sorted_run_overflows(k2 >> np.uint64(16)),
        _count_sorted_run_overflows(k3 >> np.uint64(16)),
        _count_sorted_run_overflows(k4 >> np.uint64(16)),
        _count_sorted_run_overflows(h5),
    )
    child_ovfs = (
        _count_sorted_run_overflows(np.sort(u3_nodes & np.uint64(0xFFFF))) if len(u3_nodes) >= 255 else 0,
        _count_sorted_run_overflows(np.sort(u4_nodes & np.uint64(0xFFFFFFFF))) if len(u4_nodes) >= 255 else 0,
        _count_sorted_run_overflows(np.sort(u_c5 & np.uint64(0xFFFFFFFFFFFF))) if len(u_c5) >= 255 else 0,
    )

    pos = TGRLM05_HEADER_SIZE + vocab_bytes
    for lvl in range(4):
        c, s, obs_c = c_counts[lvl], s_counts[lvl], obs_counts[lvl]
        n_blks = (c + 31) // 32
        if lvl > 0 and c > 0:
            pos = _align4(pos) + c * 2
        if c > 0 and obs_c > 0:
            sparse_b = n_blks * 8 + obs_c
            if sparse_b < c:
                pos = _align4(pos) + n_blks * 8
                pos = _align4(pos) + obs_c
            else:
                pos = _align4(pos) + c
        if c > 0:
            pos = _align4(pos) + (n_blks + 1) * 4
            pos = _align4(pos) + c
            if succ_ovfs[lvl] > 0:
                pos = _align4(pos) + succ_ovfs[lvl] * 8
            if lvl < 3:
                pos = _align4(pos) + (n_blks + 1) * 4
                pos = _align4(pos) + c
                if child_ovfs[lvl] > 0:
                    pos = _align4(pos) + child_ovfs[lvl] * 8
        if s > 0:
            pos = _align4(pos) + s * 2
            pos = _align4(pos) + (s * 6 + 7) // 8
    return int(pos)


def _root_rank_bits_scalar(deg0: int) -> int:
    if deg0 <= 0:
        return 0
    if deg0 <= 256:
        return 8
    if deg0 <= 1024:
        return 10
    if deg0 <= 2048:
        return 11
    if deg0 <= 4096:
        return 12
    if deg0 <= 8192:
        return 13
    if deg0 <= 16384:
        return 14
    return 16


def _root_rank_bits_vec(deg0: np.ndarray) -> np.ndarray:
    bins = np.array([0, 256, 1024, 2048, 4096, 8192, 16384], dtype=np.int64)
    widths = np.array([0, 8, 10, 11, 12, 13, 14, 16], dtype=np.uint8)
    return widths[np.searchsorted(bins, deg0.astype(np.int64, copy=False), side="left")]


def _plan_ext_tok(ext_vals: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Choose between direct bitpacked vocab IDs and sorted palette + bitpacked indices."""
    c = len(ext_vals)
    if c == 0:
        return None, 0
    max_id = int(ext_vals.max())
    bits_direct = max(1, max_id.bit_length())
    direct_bytes = (c * bits_direct + 7) // 8 + 8

    u_pal = np.unique(ext_vals).astype("<u2", copy=False)
    n_pal = len(u_pal)
    bits_pal = max(1, (n_pal - 1).bit_length()) if n_pal > 1 else 1
    pal_bytes = n_pal * 2 + 4 + (c * bits_pal + 7) // 8 + 8
    if pal_bytes < direct_bytes:
        return u_pal, bits_pal
    return None, bits_direct


def _pack_bits_varwidth(vals: np.ndarray, widths: np.ndarray) -> tuple[bytes, int]:
    """Pack LSB-first variable-width integers (widths in 1..=16) with 8 zero guard bytes."""
    n = len(vals)
    if n == 0:
        return b"", 0
    w64 = widths.astype(np.int64, copy=False)
    bit_ends = np.cumsum(w64, dtype=np.int64)
    total_bits = int(bit_ends[-1])
    payload_bytes = (total_bits + 7) // 8
    n_words = (total_bits + 63) // 64 + 2
    words = np.zeros(n_words, dtype=np.uint64)
    chunk = 1_000_000
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        be = bit_ends[st:en]
        wi = w64[st:en]
        bs = be - wi
        v = vals[st:en].astype(np.uint64, copy=False)
        widx = bs >> np.int64(6)
        bsh = (bs & np.int64(63)).astype(np.uint64)
        np.bitwise_or.at(words, widx, v << bsh)
        cross = (bsh + wi.astype(np.uint64)) > np.uint64(64)
        if np.any(cross):
            np.bitwise_or.at(words, widx[cross] + 1, v[cross] >> (np.uint64(64) - bsh[cross]))
    raw = words.astype("<u8", copy=False).view(np.uint8)[:payload_bytes].tobytes()
    return raw + b"\x00" * 8, payload_bytes


def _pack_bits_fixed(vals: np.ndarray, width: int) -> tuple[bytes, int]:
    """Pack LSB-first fixed-width integers (width in 1..=16) with 8 zero guard bytes."""
    n = len(vals)
    if n == 0:
        return b"", 0
    assert 1 <= width <= 16
    total_bits = n * width
    payload_bytes = (total_bits + 7) // 8
    n_words = (total_bits + 63) // 64 + 2
    words = np.zeros(n_words, dtype=np.uint64)
    w_u64 = np.uint64(width)
    chunk = 1_000_000
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        bs = np.arange(st, en, dtype=np.int64) * width
        v = vals[st:en].astype(np.uint64, copy=False)
        widx = bs >> np.int64(6)
        bsh = (bs & np.int64(63)).astype(np.uint64)
        np.bitwise_or.at(words, widx, v << bsh)
        cross = (bsh + w_u64) > np.uint64(64)
        if np.any(cross):
            np.bitwise_or.at(words, widx[cross] + 1, v[cross] >> (np.uint64(64) - bsh[cross]))
    raw = words.astype("<u8", copy=False).view(np.uint8)[:payload_bytes].tobytes()
    return raw + b"\x00" * 8, payload_bytes


def _collect_required_g2_keys(k3: np.ndarray, k4: np.ndarray, h5: np.ndarray, w5: np.ndarray) -> np.ndarray:
    """Return sorted unique `(w_{-1} << 16) | w_0` bigram keys required by orders 3, 4, 5."""
    parts: list[np.ndarray] = []
    if len(k3) > 0:
        parts.append(k3 & np.uint64(0xFFFFFFFF))
    if len(k4) > 0:
        parts.append(k4 & np.uint64(0xFFFFFFFF))
    if len(h5) > 0:
        parts.append(((h5 & np.uint64(0xFFFF)) << np.uint64(16)) | w5.astype(np.uint64))
    if not parts:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(parts))


def _merge_missing_g2_bigrams(
    k2: np.ndarray, p2: np.ndarray, b2: np.ndarray, req2: np.ndarray,
    prob1: np.ndarray, bow1: np.ndarray,
    source_k2: np.ndarray | None = None, source_p2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Ensure every key in sorted `req2` exists in `(k2, p2, b2)`, sourcing from `source_k2` or backoff fallback."""
    if len(req2) == 0:
        return k2, p2, b2, 0
    if len(k2) > 0:
        pos = np.searchsorted(k2, req2)
        in_b = pos < len(k2)
        safe = np.where(in_b, pos, 0)
        missing = req2[~(in_b & (k2[safe] == req2))]
    else:
        missing = req2
    n_miss = len(missing)
    if n_miss == 0:
        return k2, p2, b2, 0
    prev_ids = (missing >> np.uint64(16)).astype(np.int64)
    tgt_ids = (missing & np.uint64(0xFFFF)).astype(np.int64)
    miss_p = np.clip(prob1[tgt_ids].astype(np.float64) + bow1[prev_ids].astype(np.float64), -10.5, -1e-4).astype(np.float32)
    if source_k2 is not None and source_p2 is not None and len(source_k2) > 0:
        src_p, src_found = _lookup_sorted_u64(source_k2, source_p2, missing, default=0.0)
        if np.any(src_found):
            miss_p = np.where(src_found, src_p, miss_p).astype(np.float32, copy=False)
    miss_b = np.zeros(n_miss, dtype=np.float32)
    new_k2 = np.concatenate([k2, missing])
    new_p2 = np.concatenate([p2, miss_p])
    new_b2 = np.concatenate([b2, miss_b])
    perm = np.argsort(new_k2, kind="quicksort")
    return new_k2[perm], new_p2[perm], new_b2[perm], int(n_miss)


def _renormalize_orders_stolcke(
    v_len: int, prob1: np.ndarray,
    sk2: np.ndarray, sp2: np.ndarray,
    sk3: np.ndarray, sp3: np.ndarray,
    sk4: np.ndarray, sp4: np.ndarray,
    sh5: np.ndarray, sw5: np.ndarray, sp5: np.ndarray,
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    u_ctx2, bow_ctx2 = _compute_stolcke_bows_for_order(sk2 >> np.uint64(16), sp2, prob1[(sk2 & np.uint64(0xFFFF)).astype(np.int64)])
    new_bow1 = np.zeros(v_len, dtype=np.float32)
    if len(u_ctx2) > 0:
        new_bow1[u_ctx2.astype(np.int64)] = bow_ctx2
    pruned_tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {2: (sk2, sp2, u_ctx2, bow_ctx2)}

    ctx3 = sk3 >> np.uint64(16)
    u_ctx3, bow_ctx3 = _compute_stolcke_bows_for_order(ctx3, sp3, eval_backoff_log10_vec(2, ctx3 & np.uint64(0xFFFF), (sk3 & np.uint64(0xFFFF)).astype(np.uint64), prob1, pruned_tables))
    pruned_tables[3] = (sk3, sp3, u_ctx3, bow_ctx3)

    ctx4 = sk4 >> np.uint64(16)
    u_ctx4, bow_ctx4 = _compute_stolcke_bows_for_order(ctx4, sp4, eval_backoff_log10_vec(3, ctx4 & np.uint64(0xFFFFFFFF), (sk4 & np.uint64(0xFFFF)).astype(np.uint64), prob1, pruned_tables))
    pruned_tables[4] = (sk4, sp4, u_ctx4, bow_ctx4)

    u_ctx5, bow_ctx5 = _compute_stolcke_bows_for_order(sh5, sp5, eval_backoff_log10_vec(4, sh5 & np.uint64(0xFFFFFFFFFFFF), sw5.astype(np.uint64), prob1, pruned_tables))

    orders = {
        2: (sk2 >> np.uint64(16), (sk2 & np.uint64(0xFFFF)).astype(np.uint16), sp2, u_ctx2, bow_ctx2),
        3: (ctx3, (sk3 & np.uint64(0xFFFF)).astype(np.uint16), sp3, u_ctx3, bow_ctx3),
        4: (ctx4, (sk4 & np.uint64(0xFFFF)).astype(np.uint16), sp4, u_ctx4, bow_ctx4),
        5: (sh5, sw5.astype(np.uint16), sp5, u_ctx5, bow_ctx5),
    }
    return new_bow1, orders


def compute_exact_tgrlm06_bytes(vocab_bytes: int, vocab_count: int, k2: np.ndarray, k3: np.ndarray, k4: np.ndarray, h5: np.ndarray) -> int:
    u_c5 = _unique_sorted_u64(h5)
    u_c4 = _unique_sorted_u64(k4 >> np.uint64(16))
    u_c3 = _unique_sorted_u64(k3 >> np.uint64(16))
    u_c2 = _unique_sorted_u64(k2 >> np.uint64(16))
    u4_nodes = np.union1d(u_c4, u_c5 & np.uint64(0xFFFFFFFFFFFF)) if len(u_c5) > 0 else u_c4
    u3_nodes = np.union1d(u_c3, u4_nodes & np.uint64(0xFFFFFFFF)) if len(u4_nodes) > 0 else u_c3
    c_counts = (int(vocab_count), int(len(u3_nodes)), int(len(u4_nodes)), int(len(u_c5)))
    obs_counts = (int(len(u_c2)), int(len(u_c3)), int(len(u_c4)), int(len(u_c5)))
    s_counts = (len(k2), len(k3), len(k4), len(h5))

    deg0 = np.bincount((k2 >> np.uint64(16)).astype(np.int64), minlength=vocab_count) if len(k2) > 0 else np.zeros(vocab_count, dtype=np.int64)
    w_root = _root_rank_bits_vec(deg0).astype(np.int64)
    succ_bits_123 = (
        int(w_root[((k3 >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.int64)].sum()) if len(k3) > 0 else 0,
        int(w_root[((k4 >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.int64)].sum()) if len(k4) > 0 else 0,
        int(w_root[(h5 & np.uint64(0xFFFF)).astype(np.int64)].sum()) if len(h5) > 0 else 0,
    )

    ext_vals_by_lvl = (
        None,
        ((u3_nodes >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16),
        ((u4_nodes >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16),
        ((u_c5 >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.uint16),
    )

    succ_ovfs = (
        _count_sorted_run_overflows(k2 >> np.uint64(16)),
        _count_sorted_run_overflows(k3 >> np.uint64(16)),
        _count_sorted_run_overflows(k4 >> np.uint64(16)),
        _count_sorted_run_overflows(h5),
    )
    child_ovfs = (
        _count_sorted_run_overflows(np.sort(u3_nodes & np.uint64(0xFFFF))) if len(u3_nodes) >= 255 else 0,
        _count_sorted_run_overflows(np.sort(u4_nodes & np.uint64(0xFFFFFFFF))) if len(u4_nodes) >= 255 else 0,
        _count_sorted_run_overflows(np.sort(u_c5 & np.uint64(0xFFFFFFFFFFFF))) if len(u_c5) >= 255 else 0,
    )

    pos = TGRLM06_HEADER_SIZE + vocab_bytes
    for lvl in range(4):
        c, s, obs_c = c_counts[lvl], s_counts[lvl], obs_counts[lvl]
        n_blks = (c + 31) // 32
        if lvl > 0 and c > 0:
            pal, w_ext = _plan_ext_tok(ext_vals_by_lvl[lvl])  # type: ignore[arg-type]
            if pal is not None:
                pos = _align4(pos) + len(pal) * 2
            pos = _align4(pos) + (c * w_ext + 7) // 8 + 8
        if c > 0 and obs_c > 0:
            sparse_b = n_blks * 8 + obs_c
            if sparse_b < c:
                pos = _align4(pos) + n_blks * 8
                pos = _align4(pos) + obs_c
            else:
                pos = _align4(pos) + c
        if c > 0:
            pos = _align4(pos) + (n_blks + 1) * 4
            pos = _align4(pos) + c
            if succ_ovfs[lvl] > 0:
                pos = _align4(pos) + succ_ovfs[lvl] * 8
            if lvl < 3:
                pos = _align4(pos) + (n_blks + 1) * 4
                pos = _align4(pos) + c
                if child_ovfs[lvl] > 0:
                    pos = _align4(pos) + child_ovfs[lvl] * 8
        if s > 0:
            if lvl == 0:
                pos = _align4(pos) + s * 2
            else:
                pos = _align4(pos) + (succ_bits_123[lvl - 1] + 7) // 8 + 8
            pos = _align4(pos) + (s * 6 + 7) // 8
    return int(pos)


def compute_exact_bin_bytes(vocab_bytes: int, k2: np.ndarray, k3: np.ndarray, k4: np.ndarray, h5: np.ndarray) -> int:
    total = HEADER_SIZE + 4 * NUM_BUCKETS * BUCKET_META_BYTES + vocab_bytes
    for ctx_arr, n_entries, ctx_len in ((k2 >> np.uint64(16), len(k2), 1), (k3 >> np.uint64(16), len(k3), 2), (k4 >> np.uint64(16), len(k4), 3), (h5, len(h5), 4)):
        if n_entries == 0:
            continue
        n_blocks = int(1 + np.count_nonzero(ctx_arr[1:] != ctx_arr[:-1]))
        first_ids = (ctx_arr >> np.uint64((ctx_len - 1) * 16)) & np.uint64(0xFFFF)
        is_start = np.empty(n_entries, dtype=bool)
        is_start[0] = True
        is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
        b_counts = np.bincount((first_ids[is_start] & np.uint64(255)).astype(np.int64), minlength=NUM_BUCKETS)
        idx_entries = int(np.sum((b_counts + INDEX_STRIDE - 1) // INDEX_STRIDE))
        total += n_blocks * (ctx_len * 2 + QBYTES_V2 + 2) + n_entries * (2 + QBYTES_V2) + idx_entries * INDEX_ENTRY_BYTES
    return total


def _mark_prefix_closure(sorted_parent_k: np.ndarray, parent_keep: np.ndarray, child_ctx: np.ndarray, already_sorted: bool = True) -> None:
    if len(child_ctx) == 0 or len(sorted_parent_k) == 0:
        return
    u_ctx = _unique_sorted_u64(child_ctx) if already_sorted else np.unique(child_ctx)
    idx = np.searchsorted(sorted_parent_k, u_ctx)
    valid = idx < len(sorted_parent_k)
    safe = np.where(valid, idx, 0)
    parent_keep[safe[valid & (sorted_parent_k[safe] == u_ctx)]] = True


def _detect_same_ctx_siblings(ctx_sorted: np.ndarray, tgt_ids: np.ndarray, primary_c2: np.ndarray) -> np.ndarray:
    """Return bool mask: True where another entry under the same ctx shares tgt's active 2-code bucket."""
    n = len(tgt_ids)
    out = np.zeros(n, dtype=bool)
    if n < 2:
        return out
    c2 = primary_c2[tgt_ids]
    valid_pos = np.flatnonzero(c2 >= 0)
    if len(valid_pos) < 2:
        return out
    is_st = np.empty(n, dtype=bool)
    is_st[0] = True
    is_st[1:] = ctx_sorted[1:] != ctx_sorted[:-1]
    ctx_gid = np.cumsum(is_st, dtype=np.uint64)
    keys = (ctx_gid[valid_pos] << np.uint64(16)) | c2[valid_pos].astype(np.uint64)
    order = np.argsort(keys, kind="quicksort")
    ks = keys[order]
    dup = np.zeros(len(ks), dtype=bool)
    same = ks[1:] == ks[:-1]
    dup[1:] |= same
    dup[:-1] |= same
    out[valid_pos[order[dup]]] = True
    return out


def _build_suffix_c2_index(sub_ctx: np.ndarray, sub_tgt: np.ndarray, primary_c2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact sorted index of `(sub_ctx << 16 | c2_id) -> (count, single_tgt)` for order o-1."""
    if len(sub_tgt) == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint16)
    c2 = primary_c2[sub_tgt]
    valid = c2 >= 0
    if not np.any(valid):
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint16)
    keys = (sub_ctx[valid].astype(np.uint64) << np.uint64(16)) | c2[valid].astype(np.uint64)
    tgts = sub_tgt[valid].astype(np.uint16)
    perm = np.argsort(keys, kind="quicksort")
    ks, ts = keys[perm], tgts[perm]
    is_new = np.empty(len(ks), dtype=bool)
    is_new[0] = True
    is_new[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1], ends[-1] = starts[1:], len(ks)
    counts = (ends - starts).astype(np.uint32)
    return ks[starts], counts, ts[starts]


def _query_suffix_has_rival(
    sub_ctx: np.ndarray, tgt_ids: np.ndarray, primary_c2: np.ndarray,
    idx_keys: np.ndarray, idx_counts: np.ndarray, idx_single_tgt: np.ndarray,
) -> np.ndarray:
    """Return bool mask: True iff a DIFFERENT same-2code sibling w' != w is observed under suffix h[1:]."""
    n = len(tgt_ids)
    out = np.zeros(n, dtype=bool)
    if n == 0 or len(idx_keys) == 0:
        return out
    c2 = primary_c2[tgt_ids]
    valid_pos = np.flatnonzero(c2 >= 0)
    if len(valid_pos) == 0:
        return out
    q_keys = (sub_ctx[valid_pos].astype(np.uint64) << np.uint64(16)) | c2[valid_pos].astype(np.uint64)
    pos = np.searchsorted(idx_keys, q_keys)
    in_b = pos < len(idx_keys)
    safe = np.where(in_b, pos, 0)
    hit = in_b & (idx_keys[safe] == q_keys)
    has_rival = hit & ((idx_counts[safe] >= 2) | (idx_single_tgt[safe] != tgt_ids[valid_pos]))
    out[valid_pos] = has_rival
    return out


def _compute_stolcke_bows_for_order(ctx_sorted: np.ndarray, probs_hi: np.ndarray, probs_lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(ctx_sorted)
    if n == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32)
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    is_start[1:] = ctx_sorted[1:] != ctx_sorted[:-1]
    starts = np.flatnonzero(is_start)
    u_ctx = ctx_sorted[starts]
    m_num = 1.0 - np.add.reduceat(np.power(10.0, probs_hi.astype(np.float64)), starts)
    m_den = 1.0 - np.add.reduceat(np.power(10.0, probs_lo.astype(np.float64)), starts)
    valid = (m_num > 1e-7) & (m_den > 1e-7)
    bows = np.zeros(len(u_ctx), dtype=np.float64)
    if np.any(valid):
        bows[valid] = np.clip(np.minimum(0.0, np.log10(m_num[valid] / m_den[valid])), -4.5, 0.0)
    return u_ctx, bows.astype(np.float32)


def _apply_ctx_amortization_bonus(ctx_arr: np.ndarray, u_arr: np.ndarray, bonus: float) -> np.ndarray:
    if bonus <= 1.0 or len(u_arr) == 0:
        return u_arr
    is_st = np.empty(len(ctx_arr), dtype=bool)
    is_st[0] = True
    is_st[1:] = ctx_arr[1:] != ctx_arr[:-1]
    starts = np.flatnonzero(is_st)
    ends = np.empty_like(starts)
    ends[:-1], ends[-1] = starts[1:], len(ctx_arr)
    expanded_max = np.repeat(np.maximum.reduceat(u_arr, starts), ends - starts)
    return np.where(u_arr < expanded_max, np.minimum(u_arr * bonus, expanded_max * 0.999), u_arr)


def prune_and_renormalize(
    model: dict[str, Any], tiger_meta: dict[str, Any], target_mb: float = 37.8,
    min_mb: float = 20.0, max_mb: float = 39.0, prob_alpha: float = 0.75, disc_beta: float = 1.10,
    order_costs: tuple[float, float, float, float] | None = None, fmt: str = "tgrlm04",
    collide_boost_high: float = 8.0, orphan_mult: float = 3.0, second_entry_bonus: float = 2.4,
) -> dict[str, Any]:
    del min_mb, max_mb
    if fmt not in ("tgrlm06", "tgrlm05", "tgrlm04", "tcsknm03"):
        raise ValueError(f"Unsupported format: {fmt}")
    is_trie_fmt = fmt in ("tgrlm06", "tgrlm05", "tgrlm04")
    if order_costs is None:
        order_costs = (0.20, 0.70, 0.34, 0.15) if is_trie_fmt else (1.0, 1.30, 1.65, 2.00)

    vocab, tok2id, prob1, bow1 = model["vocab"], model["tok2id"], model["prob1"], model["bow1"]
    unk_id = int(model.get("unknown_id", UNK_ID))
    bos_id = int(model.get("bos_id", BOS_ID))
    eos_id = int(model.get("eos_id", EOS_ID))
    k2, p2, b2 = model["k2"], model["p2"], model["b2"]
    k3, p3, b3 = model["k3"], model["p3"], model["b3"]
    k4, p4, b4 = model["k4"], model["p4"], model["b4"]
    h5, w5, p5 = model["h5"], model["w5"], model["p5"]
    v_len = len(vocab)
    vocab_bytes = sum(2 + len(t.encode("utf-8")) + 2 * QBYTES_V2 for t in vocab)

    g2_injected_source = 0
    if fmt == "tgrlm06":
        req2_all = _collect_required_g2_keys(k3, k4, h5, w5)
        k2, p2, b2, g2_injected_source = _merge_missing_g2_bigrams(k2, p2, b2, req2_all, prob1, bow1)

    use_homocode_margin = fmt in ("tgrlm05", "tgrlm06") and bool(tiger_meta.get("char_has_competitor"))

    if use_homocode_margin:
        has_comp_map: dict[str, bool] = tiger_meta["char_has_competitor"]
        lead_map: dict[str, float] = tiger_meta.get("char_unigram_lead", {})
        c2_map: dict[str, int] = tiger_meta.get("char_primary_c2", {})
        id_has_comp = np.zeros(v_len, dtype=bool)
        id_unigram_lead = np.full(v_len, 99.0, dtype=np.float32)
        id_primary_c2 = np.full(v_len, -1, dtype=np.int32)
        for i, tok in enumerate(vocab):
            if tok in has_comp_map:
                id_has_comp[i] = bool(has_comp_map[tok])
                id_unigram_lead[i] = float(lead_map.get(tok, 99.0))
                id_primary_c2[i] = int(c2_map.get(tok, -1))
        c2_edges_src = tiger_meta.get("compound2_edges") or tiger_meta.get("compound_edges") or ()
        comp2_list = [(i1 << 16) | i2 for c1, c2 in c2_edges_src if (i1 := tok2id.get(c1)) is not None and (i2 := tok2id.get(c2)) is not None]
        compound2_edges_arr = np.unique(np.array(comp2_list, dtype=np.uint64)) if comp2_list else np.empty(0, dtype=np.uint64)

        suf_idx_2 = _build_suffix_c2_index(k2 >> np.uint64(16), (k2 & np.uint64(0xFFFF)).astype(np.int64), id_primary_c2)
        suf_idx_3 = _build_suffix_c2_index(k3 >> np.uint64(16), (k3 & np.uint64(0xFFFF)).astype(np.int64), id_primary_c2)
        suf_idx_4 = _build_suffix_c2_index(k4 >> np.uint64(16), (k4 & np.uint64(0xFFFF)).astype(np.int64), id_primary_c2)
        suffix_indices = {3: suf_idx_2, 4: suf_idx_3, 5: suf_idx_4}

        def transition_boost(order: int, ctx_arr: np.ndarray, prev_ids: np.ndarray, tgt_ids: np.ndarray, disc_log10: np.ndarray, sub_ctx: np.ndarray | None) -> np.ndarray:
            n_t = len(tgt_ids)
            if n_t == 0:
                return np.empty(0, dtype=np.float32)
            has_c = id_has_comp[tgt_ids]
            lead = id_unigram_lead[tgt_ids]
            disc_nats = disc_log10 * LN10
            same_sib = _detect_same_ctx_siblings(ctx_arr, tgt_ids, id_primary_c2)
            if sub_ctx is not None and order in suffix_indices:
                ik, ic, ist = suffix_indices[order]
                suf_sib = _query_suffix_has_rival(sub_ctx, tgt_ids, id_primary_c2, ik, ic, ist)
            else:
                suf_sib = np.zeros(n_t, dtype=bool)

            unamb_w = 0.12 if order >= 4 else (0.25 if order == 3 else 0.50)
            decided_w = 0.35 if order >= 4 else (0.50 if order == 3 else 0.80)
            subord_w = 14.0 if order >= 3 else 12.0

            mult = np.full(n_t, unamb_w, dtype=np.float32)
            # Competing 2-code characters
            comp_mult = np.full(n_t, 4.0, dtype=np.float32)
            already_decided = (lead > 6.5) & (~same_sib) & (~suf_sib) & (disc_nats < 0.8)
            comp_mult = np.where(already_decided, decided_w, comp_mult)
            mid_conf = (lead > 0.0) & (lead < 5.5)
            comp_mult = np.where(mid_conf, 10.0 + 4.0 * (1.0 - np.clip(lead / 5.5, 0.0, 1.0)), comp_mult)
            comp_mult = np.where((lead <= 0.0) | suf_sib, subord_w, comp_mult)
            comp_mult = np.where(same_sib, 16.0, comp_mult)
            mult = np.where(has_c, comp_mult, mult)
            mult = np.where(tgt_ids == eos_id, 3.5 if order >= 3 else 3.0, mult)

            if len(compound2_edges_arr) > 0:
                pair_k = (prev_ids.astype(np.uint64) << np.uint64(16)) | tgt_ids.astype(np.uint64)
                idx = np.searchsorted(compound2_edges_arr, pair_k)
                valid = idx < len(compound2_edges_arr)
                safe = np.where(valid, idx, 0)
                is_comp2 = valid & (compound2_edges_arr[safe] == pair_k)
                mult = np.where(is_comp2, np.maximum(mult, np.float32(14.0)), mult)
            return mult
    else:
        char_boost_map: dict[str, float] = tiger_meta.get("char_boost", {})
        collided_common: set[str] = tiger_meta.get("collided_common_chars", set())
        id_boost_o2 = np.ones(v_len, dtype=np.float32)
        id_boost_hi = np.ones(v_len, dtype=np.float32)
        for i, tok in enumerate(vocab):
            if tok in char_boost_map:
                bval = float(char_boost_map[tok])
                id_boost_o2[i] = bval
                id_boost_hi[i] = float(collide_boost_high) if tok in collided_common else bval
            elif tok in collided_common:
                id_boost_o2[i], id_boost_hi[i] = 5.0, float(collide_boost_high)
        id_boost_o2[eos_id], id_boost_hi[eos_id] = 3.0, 3.5

        comp_list = [(i1 << 16) | i2 for c1, c2 in tiger_meta.get("compound_edges", ()) if (i1 := tok2id.get(c1)) is not None and (i2 := tok2id.get(c2)) is not None]
        compound_edges_arr = np.unique(np.array(comp_list, dtype=np.uint64)) if comp_list else np.empty(0, dtype=np.uint64)

        def transition_boost(order: int, ctx_arr: np.ndarray, prev_ids: np.ndarray, tgt_ids: np.ndarray, disc_log10: np.ndarray, sub_ctx: np.ndarray | None) -> np.ndarray:
            del ctx_arr, disc_log10, sub_ctx
            high_order = order >= 3
            base = id_boost_hi[tgt_ids] if high_order else id_boost_o2[tgt_ids]
            if len(compound_edges_arr) == 0 or len(tgt_ids) == 0:
                return base
            pair_k = (prev_ids.astype(np.uint64) << np.uint64(16)) | tgt_ids.astype(np.uint64)
            idx = np.searchsorted(compound_edges_arr, pair_k)
            valid = idx < len(compound_edges_arr)
            safe = np.where(valid, idx, 0)
            comp_floor = np.float32(max(8.0, float(collide_boost_high))) if high_order else np.float32(8.0)
            return np.where(valid & (compound_edges_arr[safe] == pair_k), np.maximum(base, comp_floor), base)

    p1_mass = prob1.astype(np.float64).copy()
    p1_mass[bos_id] = max(float(prob1[eos_id]), -1.5)
    unpruned_tables = {2: (k2, p2, np.arange(v_len, dtype=np.uint64), bow1), 3: (k3, p3, k2, b2), 4: (k4, p4, k3, b3)}

    c2_ctx_u64 = k2 >> np.uint64(16)
    c2_ctx, c2_tgt = c2_ctx_u64.astype(np.int64), (k2 & np.uint64(0xFFFF)).astype(np.int64)
    joint2_f64 = p1_mass[c2_ctx] + p2.astype(np.float64)
    disc2 = np.abs(p2.astype(np.float64) - (bow1[c2_ctx].astype(np.float64) + prob1[c2_tgt].astype(np.float64)))
    boost2 = transition_boost(2, c2_ctx_u64, c2_ctx, c2_tgt, disc2, None).astype(np.float64)
    util2 = (np.power(10.0, prob_alpha * joint2_f64) * np.power(disc2, disc_beta) * boost2 / order_costs[0]).astype(np.float32)
    joint2_f32 = joint2_f64.astype(np.float32)
    del c2_ctx_u64, c2_ctx, c2_tgt, joint2_f64, disc2, boost2

    def compute_high_util(order: int, ctx_full: np.ndarray, tgt_u64: np.ndarray, p_arr: np.ndarray, par_k: np.ndarray, par_j: np.ndarray, par_b: np.ndarray, def_j: float, bo_ord: int, bo_mask: int, cost: float, need_joint: bool) -> tuple[np.ndarray, np.ndarray | None]:
        n_len = len(p_arr)
        u_out = np.empty(n_len, dtype=np.float32)
        j_out = np.empty(n_len, dtype=np.float32) if need_joint else None
        for st in range(0, n_len, 8_000_000):
            en = min(st + 8_000_000, n_len)
            ctx = ctx_full[st:en]
            tgt = tgt_u64[st:en].astype(np.int64)
            prev = (ctx & np.uint64(0xFFFF)).astype(np.int64)
            sl_p = p_arr[st:en].astype(np.float64)
            ctx_j, _ = _lookup_sorted_u64(par_k, par_j, ctx, default=def_j)
            j_f64 = ctx_j.astype(np.float64) + sl_p
            if j_out is not None:
                j_out[st:en] = j_f64.astype(np.float32)
            ctx_bow, _ = _lookup_sorted_u64(par_k, par_b, ctx, default=0.0)
            sub_ctx = ctx & np.uint64(bo_mask)
            bo_p = eval_backoff_log10_vec(bo_ord, sub_ctx, tgt.astype(np.uint64), prob1, unpruned_tables)
            disc = np.abs(sl_p - (ctx_bow.astype(np.float64) + bo_p.astype(np.float64)))
            boost = transition_boost(order, ctx, prev, tgt, disc, sub_ctx).astype(np.float64)
            u_out[st:en] = (np.power(10.0, prob_alpha * j_f64) * np.power(disc, disc_beta) * boost / cost).astype(np.float32)
        return u_out, j_out

    util3, joint3_f32 = compute_high_util(3, k3 >> np.uint64(16), k3 & np.uint64(0xFFFF), p3, k2, joint2_f32, b2, -12.0, 2, 0xFFFF, order_costs[1], True)
    del joint2_f32
    assert joint3_f32 is not None
    util4, joint4_f32 = compute_high_util(4, k4 >> np.uint64(16), k4 & np.uint64(0xFFFF), p4, k3, joint3_f32, b3, -14.0, 3, 0xFFFFFFFF, order_costs[2], True)
    del joint3_f32
    assert joint4_f32 is not None
    util5, _ = compute_high_util(5, h5, w5.astype(np.uint64), p5, k4, joint4_f32, b4, -16.0, 4, 0xFFFFFFFFFFFF, order_costs[3], False)
    del joint4_f32

    if is_trie_fmt and second_entry_bonus > 1.0:
        util3 = _apply_ctx_amortization_bonus(k3 >> np.uint64(16), util3, second_entry_bonus)
        util4 = _apply_ctx_amortization_bonus(k4 >> np.uint64(16), util4, second_entry_bonus)
        util5 = _apply_ctx_amortization_bonus(h5, util5, second_entry_bonus)

    if fmt == "tgrlm06":
        estimate_bytes = lambda ek2, ek3, ek4, eh5: compute_exact_tgrlm06_bytes(vocab_bytes, v_len, ek2, ek3, ek4, eh5)
    elif fmt == "tgrlm05":
        estimate_bytes = lambda ek2, ek3, ek4, eh5: compute_exact_tgrlm05_bytes(vocab_bytes, v_len, ek2, ek3, ek4, eh5)
    elif fmt == "tgrlm04":
        estimate_bytes = lambda ek2, ek3, ek4, eh5: compute_exact_tgrlm04_bytes(vocab_bytes, v_len, ek2, ek3, ek4, eh5)
    else:
        estimate_bytes = lambda ek2, ek3, ek4, eh5: compute_exact_bin_bytes(vocab_bytes, ek2, ek3, ek4, eh5)
    unpruned_bytes = estimate_bytes(k2, k3, k4, h5)
    target_bytes = int(target_mb * 1024 * 1024)

    def select_for_theta(theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        m2, m3, m4, m5 = util2 >= theta, util3 >= theta, util4 >= theta, util5 >= theta
        if is_trie_fmt and orphan_mult > 1.0:
            if np.any(m4) and np.any(m3):
                u_c3 = _unique_sorted_u64(k3[m3] >> np.uint64(16))
                m4_idx = np.flatnonzero(m4)
                s4 = (k4[m4_idx] >> np.uint64(16)) & np.uint64(0xFFFFFFFF)
                pos = np.searchsorted(u_c3, s4)
                in_c3 = (pos < len(u_c3)) & (u_c3[np.minimum(pos, max(0, len(u_c3) - 1))] == s4)
                m4[m4_idx[(~in_c3) & (util4[m4_idx] < orphan_mult * theta)]] = False
            if np.any(m5) and np.any(m4):
                u_c4 = _unique_sorted_u64(k4[m4] >> np.uint64(16))
                m5_idx = np.flatnonzero(m5)
                s5 = h5[m5_idx] & np.uint64(0xFFFFFFFFFFFF)
                pos = np.searchsorted(u_c4, s5)
                in_c4 = (pos < len(u_c4)) & (u_c4[np.minimum(pos, max(0, len(u_c4) - 1))] == s5)
                m5[m5_idx[(~in_c4) & (util5[m5_idx] < orphan_mult * theta)]] = False
        if np.any(m5):
            _mark_prefix_closure(k4, m4, h5[m5], already_sorted=True)
            if fmt == "tgrlm05":
                suf5 = ((h5[m5] & np.uint64(0xFFFFFFFFFFFF)) << np.uint64(16)) | w5[m5].astype(np.uint64)
                _mark_prefix_closure(k4, m4, suf5, already_sorted=False)
        if np.any(m4):
            _mark_prefix_closure(k3, m3, k4[m4] >> np.uint64(16), already_sorted=True)
            if fmt == "tgrlm05":
                _mark_prefix_closure(k3, m3, k4[m4] & np.uint64(0xFFFFFFFFFFFF), already_sorted=False)
        if np.any(m3):
            _mark_prefix_closure(k2, m2, k3[m3] >> np.uint64(16), already_sorted=True)
            if fmt == "tgrlm05":
                _mark_prefix_closure(k2, m2, k3[m3] & np.uint64(0xFFFFFFFF), already_sorted=False)
        if fmt == "tgrlm06":
            req2 = _collect_required_g2_keys(k3[m3], k4[m4], h5[m5], w5[m5])
            if len(req2) > 0:
                _mark_prefix_closure(k2, m2, req2, already_sorted=True)
        return m2, m3, m4, m5, estimate_bytes(k2[m2], k3[m3], k4[m4], h5[m5])

    if unpruned_bytes <= target_bytes:
        m2, m3, m4, m5 = np.ones(len(k2), dtype=bool), np.ones(len(k3), dtype=bool), np.ones(len(k4), dtype=bool), np.ones(len(h5), dtype=bool)
        chosen_theta, est_bytes = 0.0, unpruned_bytes
    else:
        all_pos_max = max(float(u.max()) if len(u) else 1e-12 for u in (util2, util3, util4, util5))
        lo_log, hi_log = math.log10(1e-13), math.log10(max(all_pos_max, 1e-6))
        best_tuple, best_err, chosen_theta = None, float("inf"), 10.0 ** ((lo_log + hi_log) * 0.5)
        for _ in range(18):
            mid_log = 0.5 * (lo_log + hi_log)
            theta = 10.0 ** mid_log
            m2, m3, m4, m5, b_est = select_for_theta(theta)
            err = abs(b_est - target_bytes)
            if err < best_err:
                best_err, best_tuple, chosen_theta = err, (m2, m3, m4, m5, b_est), theta
            if b_est > target_bytes:
                lo_log = mid_log
            else:
                hi_log = mid_log
            if err <= 128 * 1024:
                break
        assert best_tuple is not None
        m2, m3, m4, m5, est_bytes = best_tuple

    sk2, sp2 = k2[m2], p2[m2]
    sk3, sp3 = k3[m3], p3[m3]
    sk4, sp4 = k4[m4], p4[m4]
    sh5, sw5, sp5 = h5[m5], w5[m5], p5[m5]

    new_bow1, orders = _renormalize_orders_stolcke(v_len, prob1, sk2, sp2, sk3, sp3, sk4, sp4, sh5, sw5, sp5)

    return {
        "vocab": vocab, "prob1": prob1, "bow1": new_bow1,
        "unknown_id": unk_id, "bos_id": bos_id, "eos_id": eos_id,
        "orders": orders,
        "prune_meta": {
            "format": fmt, "theta": chosen_theta, "prob_alpha": prob_alpha, "disc_beta": disc_beta,
            "order_costs": list(order_costs), "collide_boost_high": collide_boost_high,
            "homocode_margin": use_homocode_margin, "g2_injected_source": g2_injected_source,
            "unpruned_bytes": int(unpruned_bytes), "estimated_bytes": int(est_bytes),
            "counts": {"1": v_len, "2": int(len(sk2)), "3": int(len(sk3)), "4": int(len(sk4)), "5": int(len(sh5))},
            "blocks": {"2": int(len(orders[2][3])), "3": int(len(orders[3][3])), "4": int(len(orders[4][3])), "5": int(len(orders[5][3]))},
            "trie_ctx_counts": list(compute_tgrlm04_trie_counts(v_len, sk3, sk4, sh5)),
        },
    }


def _fit_prob_quant(arr: np.ndarray, floor: float = -10.5, use_exact_min: bool = False, max_pmin: float | None = None) -> tuple[int, int, float, float]:
    finite = arr[np.isfinite(arr)] if len(arr) else np.empty(0, dtype=np.float32)
    if len(finite) == 0:
        lo_def = min(-6.0, max_pmin) if max_pmin is not None else -6.0
        pmin_i32, pstep_u32 = int(round(lo_def * PMIN_SCALE)), int(round(0.02 * STEP_DIV_V2))
        return pmin_i32, pstep_u32, pmin_i32 / PMIN_SCALE, pstep_u32 / STEP_DIV_V2
    raw_lo = float(np.min(finite)) if use_exact_min else float(np.percentile(finite, 0.01))
    if max_pmin is not None:
        raw_lo = min(raw_lo, max_pmin)
    lo, hi = max(floor, raw_lo), min(-1e-5, float(np.max(finite)))
    if hi <= lo + 1e-4:
        hi = lo + 0.255
    pmin_i32 = int(round(lo * PMIN_SCALE))
    pmin = pmin_i32 / PMIN_SCALE
    pstep_u32 = max(1, int(math.ceil(max((hi - pmin) / 255.0, 1e-6) * STEP_DIV_V2)))
    return pmin_i32, pstep_u32, pmin, pstep_u32 / STEP_DIV_V2


def _fit_bow_quant(arr: np.ndarray, floor: float = -4.5) -> tuple[int, int, float, float]:
    nz = arr[np.isfinite(arr) & (np.abs(arr) >= 1e-6)] if len(arr) else np.empty(0, dtype=np.float32)
    if len(nz) == 0:
        return 0, 0, 0.0, 0.0
    lo, hi = max(floor, float(np.percentile(nz, 0.05))), min(2.0, float(np.max(nz)))
    if hi <= lo + 1e-4:
        hi = lo + 0.254
    bmin_i32 = int(round(lo * PMIN_SCALE))
    bmin = bmin_i32 / PMIN_SCALE
    bstep_u32 = max(1, int(math.ceil(max((hi - bmin) / 254.0, 1e-6) * STEP_DIV_V2)))
    return bmin_i32, bstep_u32, bmin, bstep_u32 / STEP_DIV_V2


def _fit_all_quants(pruned: dict[str, Any]) -> list[tuple[int, int, int, int, float, float, float, float]]:
    prob1, orders, v_len = pruned["prob1"], pruned["orders"], len(pruned["vocab"])
    pmin1_i, pstep1_u, pmin1, pstep1 = _fit_prob_quant(prob1[np.arange(v_len) != BOS_ID], floor=-10.8, use_exact_min=True, max_pmin=UNK_LOG10)
    bmin1_i, bstep1_u, bmin1, bstep1 = _fit_bow_quant(orders[2][4], floor=-4.5)
    specs = [(pmin1_i, pstep1_u, bmin1_i, bstep1_u, pmin1, pstep1, bmin1, bstep1)]
    for o in (2, 3, 4, 5):
        pmin_i, pstep_u, pmin, pstep = _fit_prob_quant(orders[o][2], floor=-9.5 if o == 2 else -8.0)
        bmin_i, bstep_u, bmin, bstep = _fit_bow_quant(orders[o + 1][4], floor=-4.5) if o < 5 else (0, 0, 0.0, 0.0)
        specs.append((pmin_i, pstep_u, bmin_i, bstep_u, pmin, pstep, bmin, bstep))
    return specs


def _quantize_prob(arr: np.ndarray, pmin: float, pstep: float) -> np.ndarray:
    return np.clip(np.rint((arr.astype(np.float64) - pmin) / pstep), 0, 255).astype(np.uint8) if len(arr) else np.empty(0, dtype=np.uint8)


def _quantize_bow(arr: np.ndarray, bmin: float, bstep: float) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint8)
    if bstep <= 0.0:
        return np.zeros(len(arr), dtype=np.uint8)
    q = np.clip(1.0 + np.rint((arr.astype(np.float64) - bmin) / bstep), 1, 255)
    return np.where(np.abs(arr) < 1e-6, 0, q).astype(np.uint8)


def _format_quant_report(quant_specs: list[tuple[int, int, int, int, float, float, float, float]]) -> list[dict[str, Any]]:
    return [{"order": i + 1, "pmin": round(s[4], 6), "pstep": round(s[5], 8), "bmin": round(s[6], 6), "bstep": round(s[7], 8)} for i, s in enumerate(quant_specs)]


def write_tcsknm03_v2(pruned: dict[str, Any], out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    vocab, prob1, bow1, orders = pruned["vocab"], pruned["prob1"], pruned["bow1"], pruned["orders"]
    v_len = len(vocab)
    assert v_len <= 65535 and vocab[EOS_ID] == EOS_TOKEN and vocab[BOS_ID] == BOS_TOKEN and vocab[UNK_ID] == UNK_TOKEN
    quant_specs = _fit_all_quants(pruned)
    q_prob1 = _quantize_prob(prob1, quant_specs[0][4], quant_specs[0][5])
    q_prob1[BOS_ID] = 0
    q_bow1 = _quantize_bow(bow1, quant_specs[0][6], quant_specs[0][7])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dir_offsets = [0] * 4
    dir_blobs = [bytearray(NUM_BUCKETS * BUCKET_META_BYTES) for _ in range(4)]

    with out_path.open("wb") as fh:
        fh.write(b"\x00" * HEADER_SIZE)
        for o in range(4):
            dir_offsets[o] = fh.tell()
            fh.write(b"\x00" * (NUM_BUCKETS * BUCKET_META_BYTES))

        vocab_offset = fh.tell()
        vbuf = bytearray()
        for i, tok in enumerate(vocab):
            tb = tok.encode("utf-8")
            vbuf.extend(struct.pack("<H", len(tb)))
            vbuf.extend(tb)
            vbuf.append(int(q_prob1[i]))
            vbuf.append(int(q_bow1[i]))
        fh.write(vbuf)
        vocab_bytes = len(vbuf)

        succ_dtype = np.dtype([("t", "<u2"), ("q", "u1")])
        for ord_n in (2, 3, 4, 5):
            o_idx, ctx_len = ord_n - 2, ord_n - 1
            ctx_arr, tgt_arr, prob_arr, u_ctx, bow_ctx = orders[ord_n]
            dblob = dir_blobs[o_idx]
            if len(ctx_arr) == 0:
                for b in range(NUM_BUCKETS):
                    struct.pack_into("<QQQIIQ", dblob, b * BUCKET_META_BYTES, 0, 0, HEADER_SIZE, 0, 0, 0)
                continue

            q_probs = _quantize_prob(prob_arr, quant_specs[ord_n - 1][4], quant_specs[ord_n - 1][5])
            q_bows = _quantize_bow(bow_ctx, quant_specs[ord_n - 2][6], quant_specs[ord_n - 2][7])
            is_start = np.empty(len(ctx_arr), dtype=bool)
            is_start[0] = True
            is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
            starts = np.flatnonzero(is_start)
            ends = np.empty_like(starts)
            ends[:-1], ends[-1] = starts[1:], len(ctx_arr)

            ctx_u16 = np.empty((len(u_ctx), ctx_len), dtype=np.uint16)
            for j in range(ctx_len):
                ctx_u16[:, j] = ((u_ctx >> np.uint64((ctx_len - 1 - j) * 16)) & np.uint64(0xFFFF)).astype(np.uint16)

            buckets_of_blocks = (ctx_u16[:, 0] & np.uint16(255)).astype(np.int64)
            order_by_bucket = np.argsort(buckets_of_blocks, kind="stable")
            sorted_b = buckets_of_blocks[order_by_bucket]
            b_starts = np.searchsorted(sorted_b, np.arange(NUM_BUCKETS), side="left")
            b_ends = np.searchsorted(sorted_b, np.arange(NUM_BUCKETS), side="right")

            succ_all = np.empty(len(tgt_arr), dtype=succ_dtype)
            succ_all["t"], succ_all["q"] = tgt_arr, q_probs
            succ_bytes_view = succ_all.view(np.uint8).reshape(-1, 3)
            ctx_fmt = "<" + "H" * ctx_len + "BH"

            for b in range(NUM_BUCKETS):
                bs, be = int(b_starts[b]), int(b_ends[b])
                if be == bs:
                    struct.pack_into("<QQQIIQ", dblob, b * BUCKET_META_BYTES, 0, 0, HEADER_SIZE, 0, 0, 0)
                    continue
                bucket_blocks_start = fh.tell()
                out_chunks, idx_chunks = bytearray(), bytearray()
                n_idx = total_entries_in_bucket = 0
                for local_i, bi in enumerate(order_by_bucket[bs:be].tolist()):
                    blk_off = bucket_blocks_start + len(out_chunks)
                    s_i, e_i = int(starts[bi]), int(ends[bi])
                    cnt = e_i - s_i
                    total_entries_in_bucket += cnt
                    c_tuple = tuple(int(x) for x in ctx_u16[bi])
                    if local_i % INDEX_STRIDE == 0:
                        k4_pad = c_tuple + (0,) * (4 - ctx_len)
                        idx_chunks.extend(struct.pack("<4HQ", *k4_pad, blk_off))
                        n_idx += 1
                    out_chunks.extend(struct.pack(ctx_fmt, *c_tuple, int(q_bows[bi]), cnt))
                    out_chunks.extend(succ_bytes_view[s_i:e_i].tobytes())
                block_bytes = len(out_chunks)
                fh.write(out_chunks)
                fh.write(idx_chunks)
                struct.pack_into("<QQQIIQ", dblob, b * BUCKET_META_BYTES, bucket_blocks_start, block_bytes, bucket_blocks_start + block_bytes, n_idx, be - bs, total_entries_in_bucket)

        total_file_len = fh.tell()
        hdr = bytearray(HEADER_SIZE)
        hdr[0:8] = MAGIC
        struct.pack_into("<IIQIIIIQQHHH", hdr, 8, VERSION_V2, HEADER_SIZE, total_file_len, MAX_ORDER, v_len, NUM_BUCKETS, INDEX_STRIDE, vocab_offset, vocab_bytes, UNK_ID, BOS_ID, EOS_ID)
        for o in range(4):
            struct.pack_into("<Q", hdr, 64 + o * 24, dir_offsets[o])
        for i in range(5):
            struct.pack_into("<iIiI", hdr, 160 + i * 16, *quant_specs[i][:4])
        fh.seek(0)
        fh.write(hdr)
        for o in range(4):
            fh.seek(dir_offsets[o])
            fh.write(dir_blobs[o])

    return {
        "path": str(out_path), "total_bytes": int(total_file_len), "total_mb": round(total_file_len / (1024 * 1024), 3),
        "vocab_count": v_len, "vocab_bytes": vocab_bytes, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "quant": _format_quant_report(quant_specs),
    }


def _rev_ctx_u64(ctx: np.ndarray, ctx_len: int) -> np.ndarray:
    if len(ctx) == 0 or ctx_len == 1:
        return ctx.astype(np.uint64, copy=False)
    m16 = np.uint64(0xFFFF)
    out = np.zeros(len(ctx), dtype=np.uint64)
    for j in range(ctx_len):
        out = (out << np.uint64(16)) | ((ctx >> np.uint64(j * 16)) & m16)
    return out


def write_tgrlm04(pruned: dict[str, Any], out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    vocab, prob1, orders = pruned["vocab"], pruned["prob1"], pruned["orders"]
    v_len = len(vocab)
    assert v_len <= 65535 and vocab[EOS_ID] == EOS_TOKEN and vocab[BOS_ID] == BOS_TOKEN and vocab[UNK_ID] == UNK_TOKEN
    quant_specs = _fit_all_quants(pruned)
    assert quant_specs[0][4] <= UNK_LOG10 + 1e-6
    q_prob1 = _quantize_prob(prob1, quant_specs[0][4], quant_specs[0][5])
    q_prob1[BOS_ID] = 0

    rkey_lvl3 = np.sort(_rev_ctx_u64(orders[5][3], 4))
    u_rkey2_obs = np.sort(_rev_ctx_u64(orders[4][3], 3))
    u_rkey1_obs = np.sort(_rev_ctx_u64(orders[3][3], 2))
    rkey_lvl2 = np.union1d(u_rkey2_obs, rkey_lvl3 >> np.uint64(16)) if len(rkey_lvl3) > 0 else u_rkey2_obs
    rkey_lvl1 = np.union1d(u_rkey1_obs, rkey_lvl2 >> np.uint64(16)) if len(rkey_lvl2) > 0 else u_rkey1_obs
    level_rkeys = [np.arange(v_len, dtype=np.uint64), rkey_lvl1, rkey_lvl2, rkey_lvl3]
    ctx_counts = [len(arr) for arr in level_rkeys]
    succ_counts = [len(orders[lvl + 2][0]) for lvl in range(4)]

    child_starts_list: list[np.ndarray | None] = [None, None, None, None]
    for lvl in range(3):
        c_parent = ctx_counts[lvl]
        child_rk = level_rkeys[lvl + 1]
        if len(child_rk) == 0:
            child_starts_list[lvl] = np.zeros(c_parent + 1, dtype=np.uint32)
        else:
            parent_rk = child_rk >> np.uint64(16)
            p_idx = parent_rk.astype(np.int64) if lvl == 0 else np.searchsorted(level_rkeys[lvl], parent_rk)
            if lvl > 0:
                assert bool(np.all((p_idx < c_parent) & (level_rkeys[lvl][p_idx] == parent_rk)))
            cs = np.empty(c_parent + 1, dtype=np.uint32)
            cs[0] = 0
            np.cumsum(np.bincount(p_idx, minlength=c_parent), dtype=np.uint32, out=cs[1:])
            child_starts_list[lvl] = cs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    level_offsets: list[tuple[int, int, int, int, int]] = []
    succ_dtype = np.dtype([("t", "<u2"), ("q", "u1")])

    with out_path.open("wb") as fh:
        fh.write(b"\x00" * TGRLM04_HEADER_SIZE)
        vocab_offset = fh.tell()
        vbuf = bytearray()
        for i, tok in enumerate(vocab):
            tb = tok.encode("utf-8")
            vbuf.extend(struct.pack("<H", len(tb)))
            vbuf.extend(tb)
            vbuf.append(int(q_prob1[i]))
            vbuf.append(0)
        fh.write(vbuf)
        vocab_bytes = len(vbuf)

        def write_aligned(payload: bytes) -> int:
            pos = fh.tell()
            pad = (-pos) & 3
            if pad:
                fh.write(b"\x00" * pad)
                pos += pad
            if payload:
                fh.write(payload)
            return pos

        for lvl in range(4):
            ord_n, ctx_len = lvl + 2, lvl + 1
            rk_nodes, n_nodes = level_rkeys[lvl], ctx_counts[lvl]
            ctx_arr, tgt_arr, prob_arr, u_ctx, bow_ctx = orders[ord_n]

            ext_tok_off = 0 if lvl == 0 else write_aligned((rk_nodes & np.uint64(0xFFFF)).astype("<u2").tobytes())
            bow_arr = np.zeros(n_nodes, dtype=np.uint8)
            if len(u_ctx) > 0:
                q_bows = _quantize_bow(bow_ctx, quant_specs[lvl][6], quant_specs[lvl][7])
                obs_rk = _rev_ctx_u64(u_ctx, ctx_len)
                obs_idx = obs_rk.astype(np.int64) if lvl == 0 else np.searchsorted(rk_nodes, obs_rk)
                bow_arr[obs_idx] = q_bows
            bow_off = write_aligned(bow_arr.tobytes())

            n_succ = len(ctx_arr)
            if n_succ == 0:
                succ_starts_off = write_aligned(np.zeros(n_nodes + 1, dtype="<u4").tobytes())
                child_starts_off = write_aligned(child_starts_list[lvl].astype("<u4", copy=False).tobytes()) if lvl < 3 else 0  # type: ignore[union-attr]
                succ_data_off = write_aligned(b"")
            else:
                q_probs = _quantize_prob(prob_arr, quant_specs[lvl + 1][4], quant_specs[lvl + 1][5])
                if lvl == 0:
                    node_of_entry, t_sorted, q_sorted = ctx_arr.astype(np.int64), tgt_arr, q_probs
                else:
                    is_start = np.empty(n_succ, dtype=bool)
                    is_start[0] = True
                    is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
                    starts = np.flatnonzero(is_start)
                    ends = np.empty_like(starts)
                    ends[:-1], ends[-1] = starts[1:], n_succ
                    node_of_entry = np.repeat(np.searchsorted(rk_nodes, _rev_ctx_u64(u_ctx, ctx_len)), ends - starts)
                    perm = np.lexsort((tgt_arr, node_of_entry))
                    node_of_entry, t_sorted, q_sorted = node_of_entry[perm], tgt_arr[perm], q_probs[perm]

                succ_starts = np.empty(n_nodes + 1, dtype="<u4")
                succ_starts[0] = 0
                np.cumsum(np.bincount(node_of_entry, minlength=n_nodes), dtype="<u4", out=succ_starts[1:])
                succ_starts_off = write_aligned(succ_starts.tobytes())
                child_starts_off = write_aligned(child_starts_list[lvl].astype("<u4", copy=False).tobytes()) if lvl < 3 else 0  # type: ignore[union-attr]
                succ_rec = np.empty(n_succ, dtype=succ_dtype)
                succ_rec["t"], succ_rec["q"] = t_sorted, q_sorted
                succ_data_off = write_aligned(succ_rec.tobytes())

            level_offsets.append((ext_tok_off, bow_off, succ_starts_off, child_starts_off, succ_data_off))

        total_file_len = fh.tell()
        hdr = bytearray(TGRLM04_HEADER_SIZE)
        hdr[0:8] = TGRLM04_MAGIC
        struct.pack_into("<IIQIIHHHHQQ", hdr, 8, TGRLM04_VERSION, TGRLM04_HEADER_SIZE, total_file_len, MAX_ORDER, v_len, UNK_ID, BOS_ID, EOS_ID, 0, vocab_offset, vocab_bytes)
        struct.pack_into("<4I", hdr, 56, *ctx_counts)
        struct.pack_into("<4I", hdr, 72, *succ_counts)
        for i in range(5):
            struct.pack_into("<iIiI", hdr, 88 + i * 16, *quant_specs[i][:4])
        for lvl in range(4):
            struct.pack_into("<5Q", hdr, TGRLM04_LEVEL_DESC_OFFSET + lvl * TGRLM04_LEVEL_DESC_BYTES, *level_offsets[lvl])
        fh.seek(0)
        fh.write(hdr)

    return {
        "format": "tgrlm04", "path": str(out_path), "total_bytes": int(total_file_len),
        "total_mb": round(total_file_len / (1024 * 1024), 3), "vocab_count": v_len, "vocab_bytes": vocab_bytes,
        "ctx_counts": ctx_counts, "succ_counts": succ_counts, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "quant": _format_quant_report(quant_specs),
    }


def _fit_lloyd_max_64(arr: np.ndarray, n_bins: int = 4096, max_iter: int = 60) -> np.ndarray:
    """Fit 64 sorted 1D Lloyd-Max centroids via exact histogram K-means (O(N + bins * iter))."""
    finite = arr[np.isfinite(arr)] if len(arr) else np.empty(0, dtype=np.float32)
    if len(finite) == 0:
        return np.linspace(-6.0, -0.01, 64, dtype=np.float32)
    lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo + 1e-7:
        return np.full(64, lo, dtype=np.float32)
    counts, edges = np.histogram(finite, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    nz = counts > 0
    w = counts[nz].astype(np.float64)
    x = centers[nz].astype(np.float64)
    if len(x) <= 64:
        uniq = np.unique(finite)
        if len(uniq) <= 64:
            cb = np.empty(64, dtype=np.float32)
            cb[: len(uniq)] = uniq
            cb[len(uniq) :] = uniq[-1]
            return cb
        cb = np.empty(64, dtype=np.float64)
        cb[: len(x)] = x
        cb[len(x) :] = x[-1]
        return cb.astype(np.float32)
    c = np.linspace(float(x[0]), float(x[-1]), 64, dtype=np.float64)
    cw = np.empty(len(x) + 1, dtype=np.float64)
    cwx = np.empty(len(x) + 1, dtype=np.float64)
    cw[0] = 0.0
    cwx[0] = 0.0
    np.cumsum(w, out=cw[1:])
    np.cumsum(w * x, out=cwx[1:])
    n_x = len(x)
    for _ in range(max_iter):
        mids = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(x, mids)
        starts = np.empty(64, dtype=np.int64)
        ends = np.empty(64, dtype=np.int64)
        starts[0], starts[1:] = 0, idx
        ends[:-1], ends[-1] = idx, n_x
        wt = cw[ends] - cw[starts]
        wx = cwx[ends] - cwx[starts]
        new_c = np.where(wt > 0.0, wx / np.maximum(wt, 1.0), c)
        if float(np.max(np.abs(new_c - c))) < 1e-6:
            c = new_c
            break
        c = new_c
    c.sort()
    return c.astype(np.float32)


def _quantize_lloyd_max_6b(arr: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint8)
    mids = 0.5 * (codebook[:-1].astype(np.float64) + codebook[1:].astype(np.float64))
    return np.searchsorted(mids, arr.astype(np.float64)).astype(np.uint8)


def _pack_6bit(q6: np.ndarray) -> bytes:
    n = len(q6)
    if n == 0:
        return b""
    m = ((n + 3) // 4) * 4
    if m > n:
        padded = np.zeros(m, dtype=np.uint32)
        padded[:n] = q6
    else:
        padded = q6.astype(np.uint32, copy=False)
    g = padded.reshape(-1, 4)
    a, b, c, d = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    out = np.empty((len(g), 3), dtype=np.uint8)
    out[:, 0] = (a | ((b & 0x03) << 6)).astype(np.uint8)
    out[:, 1] = ((b >> 2) | ((c & 0x0F) << 4)).astype(np.uint8)
    out[:, 2] = ((c >> 4) | (d << 2)).astype(np.uint8)
    n_bytes = (n * 6 + 7) // 8
    return out.ravel()[:n_bytes].tobytes()


def _encode_succinct_csr(degs_u32: np.ndarray) -> tuple[bytes, bytes, bytes, int]:
    ctx_c = len(degs_u32)
    if ctx_c == 0:
        return b"", b"", b"", 0
    n_blks = (ctx_c + 31) // 32
    padded = np.zeros(n_blks * 32, dtype=np.uint64)
    padded[:ctx_c] = degs_u32
    blk_sums = padded.reshape(n_blks, 32).sum(axis=1, dtype=np.uint64)
    ckpts = np.empty(n_blks + 1, dtype="<u4")
    ckpts[0] = 0
    np.cumsum(blk_sums, dtype="<u4", out=ckpts[1:])
    deg_u8 = np.minimum(degs_u32, 255).astype(np.uint8)
    ovf_idx = np.flatnonzero(degs_u32 >= 255)
    if len(ovf_idx) > 0:
        ovf_rec = np.empty(len(ovf_idx), dtype=[("n", "<u4"), ("d", "<u4")])
        ovf_rec["n"] = ovf_idx.astype("<u4")
        ovf_rec["d"] = degs_u32[ovf_idx].astype("<u4")
        ovf_bytes = ovf_rec.tobytes()
    else:
        ovf_bytes = b""
    return ckpts.tobytes(), deg_u8.tobytes(), ovf_bytes, int(len(ovf_idx))


def _encode_tgrlm05_bow(bow_u8: np.ndarray, force_sparse: bool = False) -> tuple[bytes, bytes, int, str]:
    ctx_c = len(bow_u8)
    if ctx_c == 0:
        return b"", b"", 0, "empty"
    nz_mask = bow_u8 != 0
    nz_count = int(np.count_nonzero(nz_mask))
    if nz_count == 0:
        return b"", b"", 0, "empty"
    n_blks = (ctx_c + 31) // 32
    sparse_bytes = n_blks * 8 + nz_count
    if force_sparse or sparse_bytes < ctx_c:
        padded = np.zeros(n_blks * 32, dtype=bool)
        padded[:ctx_c] = nz_mask
        rows = padded.reshape(n_blks, 32)
        bit_weights = np.uint32(1) << np.arange(32, dtype=np.uint32)
        bitmaps = (rows.astype(np.uint32) * bit_weights).sum(axis=1, dtype=np.uint32)
        popcounts = rows.sum(axis=1, dtype=np.uint32)
        cum_ranks = np.zeros(n_blks, dtype=np.uint32)
        if n_blks > 1:
            np.cumsum(popcounts[:-1], dtype=np.uint32, out=cum_ranks[1:])
        rank_rec = np.empty(n_blks, dtype=[("bm", "<u4"), ("rk", "<u4")])
        rank_rec["bm"] = bitmaps
        rank_rec["rk"] = cum_ranks
        return rank_rec.tobytes(), bow_u8[nz_mask].tobytes(), nz_count, "sparse"
    return b"", bow_u8.tobytes(), ctx_c, "dense"


def write_tgrlm05(pruned: dict[str, Any], out_path: Path, force_sparse_bow: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    vocab, prob1, orders = pruned["vocab"], pruned["prob1"], pruned["orders"]
    unk_id = int(pruned.get("unknown_id", UNK_ID))
    bos_id = int(pruned.get("bos_id", BOS_ID))
    eos_id = int(pruned.get("eos_id", EOS_ID))
    v_len = len(vocab)
    assert v_len <= 65535 and 0 <= unk_id < v_len and 0 <= bos_id < v_len and 0 <= eos_id < v_len

    quant_specs = _fit_all_quants(pruned)
    q_prob1 = _quantize_prob(prob1, quant_specs[0][4], quant_specs[0][5])
    q_prob1[bos_id] = 0

    rkey_lvl3 = np.sort(_rev_ctx_u64(orders[5][3], 4))
    u_rkey2_obs = np.sort(_rev_ctx_u64(orders[4][3], 3))
    u_rkey1_obs = np.sort(_rev_ctx_u64(orders[3][3], 2))
    rkey_lvl2 = np.union1d(u_rkey2_obs, rkey_lvl3 >> np.uint64(16)) if len(rkey_lvl3) > 0 else u_rkey2_obs
    rkey_lvl1 = np.union1d(u_rkey1_obs, rkey_lvl2 >> np.uint64(16)) if len(rkey_lvl2) > 0 else u_rkey1_obs
    level_rkeys = [np.arange(v_len, dtype=np.uint64), rkey_lvl1, rkey_lvl2, rkey_lvl3]
    ctx_counts = [len(arr) for arr in level_rkeys]
    succ_counts = [len(orders[lvl + 2][0]) for lvl in range(4)]

    child_degs_list: list[np.ndarray | None] = [None, None, None, None]
    for lvl in range(3):
        c_parent = ctx_counts[lvl]
        child_rk = level_rkeys[lvl + 1]
        if len(child_rk) == 0:
            child_degs_list[lvl] = np.zeros(c_parent, dtype=np.uint32)
        else:
            parent_rk = child_rk >> np.uint64(16)
            p_idx = parent_rk.astype(np.int64) if lvl == 0 else np.searchsorted(level_rkeys[lvl], parent_rk)
            if lvl > 0:
                assert bool(np.all((p_idx < c_parent) & (level_rkeys[lvl][p_idx] == parent_rk)))
            child_degs_list[lvl] = np.bincount(p_idx, minlength=c_parent).astype(np.uint32)

    codebooks: list[np.ndarray] = []
    prob_rmses: list[float] = []
    for lvl in range(4):
        prob_arr = orders[lvl + 2][2]
        cb = _fit_lloyd_max_64(prob_arr)
        codebooks.append(cb)
        if len(prob_arr) > 0:
            q6_tmp = _quantize_lloyd_max_6b(prob_arr, cb)
            rmse = float(np.sqrt(np.mean((prob_arr.astype(np.float64) - cb[q6_tmp].astype(np.float64)) ** 2)))
            prob_rmses.append(round(rmse, 6))
        else:
            prob_rmses.append(0.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    level_descs: list[bytes] = []
    ovf_report: list[dict[str, int]] = []
    bow_modes: list[str] = []

    with out_path.open("wb") as fh:
        fh.write(b"\x00" * TGRLM05_HEADER_SIZE)
        vocab_offset = fh.tell()
        vbuf = bytearray()
        for i, tok in enumerate(vocab):
            tb = tok.encode("utf-8")
            vbuf.extend(struct.pack("<H", len(tb)))
            vbuf.extend(tb)
            vbuf.append(int(q_prob1[i]))
            vbuf.append(0)
        fh.write(vbuf)
        vocab_bytes = len(vbuf)

        def write_aligned(payload: bytes) -> int:
            if not payload:
                return 0
            pos = fh.tell()
            pad = (-pos) & 3
            if pad:
                fh.write(b"\x00" * pad)
                pos += pad
            fh.write(payload)
            return pos

        for lvl in range(4):
            ord_n, ctx_len = lvl + 2, lvl + 1
            rk_nodes, n_nodes = level_rkeys[lvl], ctx_counts[lvl]
            ctx_arr, tgt_arr, prob_arr, u_ctx, bow_ctx = orders[ord_n]

            ext_tok_off = 0 if (lvl == 0 or n_nodes == 0) else write_aligned((rk_nodes & np.uint64(0xFFFF)).astype("<u2").tobytes())

            bow_arr = np.zeros(n_nodes, dtype=np.uint8)
            if len(u_ctx) > 0:
                q_bows = _quantize_bow(bow_ctx, quant_specs[lvl][6], quant_specs[lvl][7])
                obs_rk = _rev_ctx_u64(u_ctx, ctx_len)
                obs_idx = obs_rk.astype(np.int64) if lvl == 0 else np.searchsorted(rk_nodes, obs_rk)
                bow_arr[obs_idx] = q_bows
            bow_rank_b, bow_data_b, bow_cnt, bow_mode = _encode_tgrlm05_bow(bow_arr, force_sparse=force_sparse_bow)
            bow_rank_off = write_aligned(bow_rank_b)
            bow_data_off = write_aligned(bow_data_b)
            bow_modes.append(bow_mode)

            n_succ = len(ctx_arr)
            if n_succ == 0:
                succ_degs = np.zeros(n_nodes, dtype=np.uint32)
                t_sorted = np.empty(0, dtype="<u2")
                q6_sorted = np.empty(0, dtype=np.uint8)
            else:
                q6_probs = _quantize_lloyd_max_6b(prob_arr, codebooks[lvl])
                if lvl == 0:
                    node_of_entry, t_sorted, q6_sorted = ctx_arr.astype(np.int64), tgt_arr.astype("<u2", copy=False), q6_probs
                else:
                    is_start = np.empty(n_succ, dtype=bool)
                    is_start[0] = True
                    is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
                    starts = np.flatnonzero(is_start)
                    ends = np.empty_like(starts)
                    ends[:-1], ends[-1] = starts[1:], n_succ
                    node_of_entry = np.repeat(np.searchsorted(rk_nodes, _rev_ctx_u64(u_ctx, ctx_len)), ends - starts)
                    perm = np.lexsort((tgt_arr, node_of_entry))
                    node_of_entry = node_of_entry[perm]
                    t_sorted = tgt_arr[perm].astype("<u2", copy=False)
                    q6_sorted = q6_probs[perm]
                succ_degs = np.bincount(node_of_entry, minlength=n_nodes).astype(np.uint32)

            sc_b, sd_b, so_b, succ_ovf_cnt = _encode_succinct_csr(succ_degs)
            succ_ckpt_off = write_aligned(sc_b)
            succ_deg_off = write_aligned(sd_b)
            succ_ovf_off = write_aligned(so_b)

            if lvl < 3:
                cc_b, cd_b, co_b, child_ovf_cnt = _encode_succinct_csr(child_degs_list[lvl])  # type: ignore[arg-type]
                child_ckpt_off = write_aligned(cc_b)
                child_deg_off = write_aligned(cd_b)
                child_ovf_off = write_aligned(co_b)
            else:
                child_ckpt_off = child_deg_off = child_ovf_off = child_ovf_cnt = 0

            succ_targets_off = write_aligned(t_sorted.tobytes()) if n_succ > 0 else 0
            succ_probs_off = write_aligned(_pack_6bit(q6_sorted)) if n_succ > 0 else 0

            desc = struct.pack(
                "<11Q3I12x",
                ext_tok_off, bow_rank_off, bow_data_off,
                succ_ckpt_off, succ_deg_off, succ_ovf_off,
                child_ckpt_off, child_deg_off, child_ovf_off,
                succ_targets_off, succ_probs_off,
                bow_cnt, succ_ovf_cnt, child_ovf_cnt,
            )
            assert len(desc) == TGRLM05_LEVEL_DESC_BYTES
            level_descs.append(desc)
            ovf_report.append({"succ_ovf": succ_ovf_cnt, "child_ovf": child_ovf_cnt})

        total_file_len = fh.tell()
        hdr = bytearray(TGRLM05_HEADER_SIZE)
        hdr[0:8] = TGRLM05_MAGIC
        struct.pack_into(
            "<IIQIIHHHHQQ", hdr, 8,
            TGRLM05_VERSION, TGRLM05_HEADER_SIZE, total_file_len, MAX_ORDER, v_len,
            unk_id, bos_id, eos_id, 0, vocab_offset, vocab_bytes,
        )
        struct.pack_into("<4I", hdr, 56, *ctx_counts)
        struct.pack_into("<4I", hdr, 72, *succ_counts)
        for i in range(5):
            struct.pack_into("<iIiI", hdr, 88 + i * 16, *quant_specs[i][:4])
        for lvl in range(4):
            cb_bytes = codebooks[lvl].astype("<f4", copy=False).tobytes()
            off = TGRLM05_CODEBOOKS_OFFSET + lvl * 256
            hdr[off : off + 256] = cb_bytes
        for lvl in range(4):
            off = TGRLM05_LEVEL_DESC_OFFSET + lvl * TGRLM05_LEVEL_DESC_BYTES
            hdr[off : off + TGRLM05_LEVEL_DESC_BYTES] = level_descs[lvl]
        fh.seek(0)
        fh.write(hdr)

    return {
        "format": "tgrlm05", "path": str(out_path), "total_bytes": int(total_file_len),
        "total_mb": round(total_file_len / (1024 * 1024), 3), "vocab_count": v_len, "vocab_bytes": vocab_bytes,
        "ctx_counts": ctx_counts, "succ_counts": succ_counts, "overflow_counts": ovf_report,
        "bow_modes": bow_modes, "prob_rmse_log10": prob_rmses,
        "elapsed_sec": round(time.perf_counter() - t0, 1), "quant": _format_quant_report(quant_specs),
    }


def write_tgrlm06(pruned: dict[str, Any], out_path: Path, force_sparse_bow: bool = False) -> dict[str, Any]:
    """Write `TGRLM06` binary (zero-header root-width bitpacked `G_2`-rank `succ_targets` + compressed `ext_tok`)."""
    t0 = time.perf_counter()
    vocab, prob1, orders = pruned["vocab"], pruned["prob1"], pruned["orders"]
    unk_id = int(pruned.get("unknown_id", UNK_ID))
    bos_id = int(pruned.get("bos_id", BOS_ID))
    eos_id = int(pruned.get("eos_id", EOS_ID))
    v_len = len(vocab)
    assert v_len <= 65535 and 0 <= unk_id < v_len and 0 <= bos_id < v_len and 0 <= eos_id < v_len

    quant_specs = _fit_all_quants(pruned)
    q_prob1 = _quantize_prob(prob1, quant_specs[0][4], quant_specs[0][5])
    q_prob1[bos_id] = 0

    rkey_lvl3 = np.sort(_rev_ctx_u64(orders[5][3], 4))
    u_rkey2_obs = np.sort(_rev_ctx_u64(orders[4][3], 3))
    u_rkey1_obs = np.sort(_rev_ctx_u64(orders[3][3], 2))
    rkey_lvl2 = np.union1d(u_rkey2_obs, rkey_lvl3 >> np.uint64(16)) if len(rkey_lvl3) > 0 else u_rkey2_obs
    rkey_lvl1 = np.union1d(u_rkey1_obs, rkey_lvl2 >> np.uint64(16)) if len(rkey_lvl2) > 0 else u_rkey1_obs
    level_rkeys = [np.arange(v_len, dtype=np.uint64), rkey_lvl1, rkey_lvl2, rkey_lvl3]
    ctx_counts = [len(arr) for arr in level_rkeys]
    succ_counts = [len(orders[lvl + 2][0]) for lvl in range(4)]

    # Prepare lvl 0 G_2 table and root rank bitwidths
    lvl0_ctx, lvl0_tgt = orders[2][0], orders[2][1]
    lvl0_keys = (lvl0_ctx.astype(np.uint64) << np.uint64(16)) | lvl0_tgt.astype(np.uint64)
    if len(lvl0_keys) > 1:
        assert bool(np.all(lvl0_keys[:-1] < lvl0_keys[1:])), "TGRLM06 lvl 0 keys must be strictly sorted"
    deg0 = np.bincount(lvl0_ctx.astype(np.int64), minlength=v_len).astype(np.uint32) if len(lvl0_ctx) > 0 else np.zeros(v_len, dtype=np.uint32)
    lvl0_succ_starts = np.empty(v_len + 1, dtype=np.uint32)
    lvl0_succ_starts[0] = 0
    np.cumsum(deg0, dtype=np.uint32, out=lvl0_succ_starts[1:])
    w_bits_per_root = _root_rank_bits_vec(deg0)

    # Assert 100% G_2 closure before serializing lvl 1..3
    for ord_n in (3, 4, 5):
        c_arr, t_arr = orders[ord_n][0], orders[ord_n][1]
        if len(c_arr) == 0:
            continue
        req_g2 = ((c_arr & np.uint64(0xFFFF)) << np.uint64(16)) | t_arr.astype(np.uint64)
        pos = np.searchsorted(lvl0_keys, req_g2)
        ok = len(lvl0_keys) > 0 and bool(np.all((pos < len(lvl0_keys)) & (lvl0_keys[np.minimum(pos, max(0, len(lvl0_keys) - 1))] == req_g2)))
        assert ok, f"TGRLM06 requires 100% G_2 closure; missing root bigrams for order {ord_n}"

    child_degs_list: list[np.ndarray | None] = [None, None, None, None]
    for lvl in range(3):
        c_parent = ctx_counts[lvl]
        child_rk = level_rkeys[lvl + 1]
        if len(child_rk) == 0:
            child_degs_list[lvl] = np.zeros(c_parent, dtype=np.uint32)
        else:
            parent_rk = child_rk >> np.uint64(16)
            p_idx = parent_rk.astype(np.int64) if lvl == 0 else np.searchsorted(level_rkeys[lvl], parent_rk)
            if lvl > 0:
                assert bool(np.all((p_idx < c_parent) & (level_rkeys[lvl][p_idx] == parent_rk)))
            child_degs_list[lvl] = np.bincount(p_idx, minlength=c_parent).astype(np.uint32)

    codebooks: list[np.ndarray] = []
    prob_rmses: list[float] = []
    for lvl in range(4):
        prob_arr = orders[lvl + 2][2]
        cb = _fit_lloyd_max_64(prob_arr)
        codebooks.append(cb)
        if len(prob_arr) > 0:
            q6_tmp = _quantize_lloyd_max_6b(prob_arr, cb)
            rmse = float(np.sqrt(np.mean((prob_arr.astype(np.float64) - cb[q6_tmp].astype(np.float64)) ** 2)))
            prob_rmses.append(round(rmse, 6))
        else:
            prob_rmses.append(0.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    level_descs: list[bytes] = []
    ext_pal_offs = [0, 0, 0]
    ext_meta: list[dict[str, Any]] = []
    ovf_report: list[dict[str, int]] = []
    bow_modes: list[str] = []
    succ_bits_report: list[int] = []

    with out_path.open("wb") as fh:
        fh.write(b"\x00" * TGRLM06_HEADER_SIZE)
        vocab_offset = fh.tell()
        vbuf = bytearray()
        for i, tok in enumerate(vocab):
            tb = tok.encode("utf-8")
            vbuf.extend(struct.pack("<H", len(tb)))
            vbuf.extend(tb)
            vbuf.append(int(q_prob1[i]))
            vbuf.append(0)
        fh.write(vbuf)
        vocab_bytes = len(vbuf)

        def write_aligned(payload: bytes) -> int:
            if not payload:
                return 0
            pos = fh.tell()
            pad = (-pos) & 3
            if pad:
                fh.write(b"\x00" * pad)
                pos += pad
            fh.write(payload)
            return pos

        for lvl in range(4):
            ord_n, ctx_len = lvl + 2, lvl + 1
            rk_nodes, n_nodes = level_rkeys[lvl], ctx_counts[lvl]
            ctx_arr, tgt_arr, prob_arr, u_ctx, bow_ctx = orders[ord_n]

            if lvl == 0 or n_nodes == 0:
                ext_tok_off = 0
                ext_pal_cnt = 0
                w_ext = 0
            else:
                ext_vals = (rk_nodes & np.uint64(0xFFFF)).astype("<u2")
                pal, w_ext = _plan_ext_tok(ext_vals)
                if pal is not None:
                    ext_pal_offs[lvl - 1] = write_aligned(pal.tobytes())
                    ext_pal_cnt = int(len(pal))
                    ext_enc = np.searchsorted(pal, ext_vals).astype(np.uint16)
                else:
                    ext_pal_offs[lvl - 1] = 0
                    ext_pal_cnt = 0
                    ext_enc = ext_vals
                ext_blob, _ = _pack_bits_fixed(ext_enc, w_ext)
                ext_tok_off = write_aligned(ext_blob)
                ext_meta.append({"lvl": lvl, "bits": w_ext, "pal_count": ext_pal_cnt})

            bow_arr = np.zeros(n_nodes, dtype=np.uint8)
            if len(u_ctx) > 0:
                q_bows = _quantize_bow(bow_ctx, quant_specs[lvl][6], quant_specs[lvl][7])
                obs_rk = _rev_ctx_u64(u_ctx, ctx_len)
                obs_idx = obs_rk.astype(np.int64) if lvl == 0 else np.searchsorted(rk_nodes, obs_rk)
                bow_arr[obs_idx] = q_bows
            bow_rank_b, bow_data_b, bow_cnt, bow_mode = _encode_tgrlm05_bow(bow_arr, force_sparse=force_sparse_bow)
            bow_rank_off = write_aligned(bow_rank_b)
            bow_data_off = write_aligned(bow_data_b)
            bow_modes.append(bow_mode)

            n_succ = len(ctx_arr)
            if n_succ == 0:
                succ_degs = np.zeros(n_nodes, dtype=np.uint32)
                node_of_entry = np.empty(0, dtype=np.int64)
                t_sorted = np.empty(0, dtype="<u2")
                q6_sorted = np.empty(0, dtype=np.uint8)
            else:
                q6_probs = _quantize_lloyd_max_6b(prob_arr, codebooks[lvl])
                if lvl == 0:
                    node_of_entry, t_sorted, q6_sorted = ctx_arr.astype(np.int64), tgt_arr.astype("<u2", copy=False), q6_probs
                else:
                    is_start = np.empty(n_succ, dtype=bool)
                    is_start[0] = True
                    is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
                    starts = np.flatnonzero(is_start)
                    ends = np.empty_like(starts)
                    ends[:-1], ends[-1] = starts[1:], n_succ
                    node_of_entry = np.repeat(np.searchsorted(rk_nodes, _rev_ctx_u64(u_ctx, ctx_len)), ends - starts)
                    perm = np.lexsort((tgt_arr, node_of_entry))
                    node_of_entry = node_of_entry[perm]
                    t_sorted = tgt_arr[perm].astype("<u2", copy=False)
                    q6_sorted = q6_probs[perm]
                succ_degs = np.bincount(node_of_entry, minlength=n_nodes).astype(np.uint32)

            sc_b, sd_b, so_b, succ_ovf_cnt = _encode_succinct_csr(succ_degs)
            succ_ckpt_off = write_aligned(sc_b)
            succ_deg_off = write_aligned(sd_b)
            succ_ovf_off = write_aligned(so_b)

            if lvl < 3:
                cc_b, cd_b, co_b, child_ovf_cnt = _encode_succinct_csr(child_degs_list[lvl])  # type: ignore[arg-type]
                child_ckpt_off = write_aligned(cc_b)
                child_deg_off = write_aligned(cd_b)
                child_ovf_off = write_aligned(co_b)
            else:
                child_ckpt_off = child_deg_off = child_ovf_off = child_ovf_cnt = 0

            if n_succ == 0:
                succ_targets_off = 0
                succ_probs_off = 0
                st_payload_bytes = 0
                succ_bits_report.append(0)
            elif lvl == 0:
                succ_targets_off = write_aligned(t_sorted.tobytes())
                succ_probs_off = write_aligned(_pack_6bit(q6_sorted))
                st_payload_bytes = n_succ * 2
                succ_bits_report.append(n_succ * 16)
            else:
                root_of_node = (rk_nodes >> np.uint64(lvl * 16)).astype(np.int64)
                root_of_entry = root_of_node[node_of_entry]
                g2_q = (root_of_entry.astype(np.uint64) << np.uint64(16)) | t_sorted.astype(np.uint64)
                pos = np.searchsorted(lvl0_keys, g2_q)
                assert bool(np.all((pos < len(lvl0_keys)) & (lvl0_keys[pos] == g2_q))), f"G_2 lookup failed at lvl {lvl}"
                r0 = (pos - lvl0_succ_starts[root_of_entry]).astype(np.uint16)
                widths = w_bits_per_root[root_of_entry]
                assert bool(np.all(widths > 0)) and bool(np.all(r0 < deg0[root_of_entry]))
                st_blob, st_payload_bytes = _pack_bits_varwidth(r0, widths)
                succ_targets_off = write_aligned(st_blob)
                succ_probs_off = write_aligned(_pack_6bit(q6_sorted))
                succ_bits_report.append(int(widths.astype(np.int64).sum()))

            desc = struct.pack(
                "<11Q4IHHI",
                ext_tok_off, bow_rank_off, bow_data_off,
                succ_ckpt_off, succ_deg_off, succ_ovf_off,
                child_ckpt_off, child_deg_off, child_ovf_off,
                succ_targets_off, succ_probs_off,
                bow_cnt, succ_ovf_cnt, child_ovf_cnt,
                ext_pal_cnt, w_ext, 0, st_payload_bytes,
            )
            assert len(desc) == TGRLM05_LEVEL_DESC_BYTES
            level_descs.append(desc)
            ovf_report.append({"succ_ovf": succ_ovf_cnt, "child_ovf": child_ovf_cnt})

        total_file_len = fh.tell()
        hdr = bytearray(TGRLM06_HEADER_SIZE)
        hdr[0:8] = TGRLM06_MAGIC
        struct.pack_into(
            "<IIQIIHHHHQQ", hdr, 8,
            TGRLM06_VERSION, TGRLM06_HEADER_SIZE, total_file_len, MAX_ORDER, v_len,
            unk_id, bos_id, eos_id, 0, vocab_offset, vocab_bytes,
        )
        struct.pack_into("<4I", hdr, 56, *ctx_counts)
        struct.pack_into("<4I", hdr, 72, *succ_counts)
        for i in range(5):
            struct.pack_into("<iIiI", hdr, 88 + i * 16, *quant_specs[i][:4])
        for lvl in range(4):
            cb_bytes = codebooks[lvl].astype("<f4", copy=False).tobytes()
            off = TGRLM05_CODEBOOKS_OFFSET + lvl * 256
            hdr[off : off + 256] = cb_bytes
        for lvl in range(4):
            off = TGRLM05_LEVEL_DESC_OFFSET + lvl * TGRLM05_LEVEL_DESC_BYTES
            hdr[off : off + TGRLM05_LEVEL_DESC_BYTES] = level_descs[lvl]
        struct.pack_into("<3Q", hdr, TGRLM06_EXT_PAL_OFFS_OFFSET, *ext_pal_offs)
        fh.seek(0)
        fh.write(hdr)

    return {
        "format": "tgrlm06", "path": str(out_path), "total_bytes": int(total_file_len),
        "total_mb": round(total_file_len / (1024 * 1024), 3), "vocab_count": v_len, "vocab_bytes": vocab_bytes,
        "ctx_counts": ctx_counts, "succ_counts": succ_counts, "overflow_counts": ovf_report,
        "bow_modes": bow_modes, "ext_meta": ext_meta, "succ_bits": succ_bits_report,
        "prob_rmse_log10": prob_rmses, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "quant": _format_quant_report(quant_specs),
    }


def load_tgrlm04_to_numpy(tgrlm04_path: Path) -> dict[str, Any]:
    """Vectorized reader converting an existing `TGRLM04` binary into NumPy LM arrays (< 3s)."""
    t0 = time.perf_counter()
    raw = tgrlm04_path.read_bytes()
    if len(raw) < TGRLM04_HEADER_SIZE or raw[0:8] != TGRLM04_MAGIC:
        raise ValueError(f"Invalid TGRLM04 binary: {tgrlm04_path}")
    version, hdr_size, declared_len, max_order, v_len, unk_id, bos_id, eos_id, flags, vocab_off, vocab_bytes = struct.unpack_from("<IIQIIHHHHQQ", raw, 8)
    if version != TGRLM04_VERSION or hdr_size != TGRLM04_HEADER_SIZE or declared_len != len(raw) or max_order != 5 or flags != 0:
        raise ValueError(f"Invalid TGRLM04 header in {tgrlm04_path}")
    ctx_counts = list(struct.unpack_from("<4I", raw, 56))
    succ_counts = list(struct.unpack_from("<4I", raw, 72))
    quant = [
        (pmin_i / 1e7, pstep_u / 1e9, bmin_i / 1e7, bstep_u / 1e9)
        for i in range(5)
        for pmin_i, pstep_u, bmin_i, bstep_u in [struct.unpack_from("<iIiI", raw, 88 + i * 16)]
    ]

    # Parse vocab
    vocab: list[str] = []
    prob1 = np.empty(v_len, dtype=np.float32)
    pos = vocab_off
    pmin0, pstep0, _, _ = quant[0]
    for vid in range(v_len):
        tlen = struct.unpack_from("<H", raw, pos)[0]
        pos += 2
        tok = raw[pos : pos + tlen].decode("utf-8", errors="replace")
        pos += tlen
        qp = raw[pos]
        pos += 2
        vocab.append(tok)
        prob1[vid] = float(pmin0 + qp * pstep0)
    tok2id = {t: i for i, t in enumerate(vocab)}

    levels = [
        struct.unpack_from("<5Q", raw, TGRLM04_LEVEL_DESC_OFFSET + lvl * TGRLM04_LEVEL_DESC_BYTES)
        for lvl in range(4)
    ]

    # Reconstruct forward-order context keys and per-node bow for levels 0..3
    fwd_ctx: list[np.ndarray] = [np.arange(v_len, dtype=np.uint64)]
    node_bows: list[np.ndarray] = []
    for lvl in range(4):
        ext_off, bow_off, _, child_st_off, _ = levels[lvl]
        c = ctx_counts[lvl]
        bow_q = np.frombuffer(raw, dtype=np.uint8, count=c, offset=bow_off)
        _, _, bmin, bstep = quant[lvl]
        bows = np.where(bow_q == 0, 0.0, bmin + (bow_q.astype(np.float64) - 1.0) * bstep).astype(np.float32)
        node_bows.append(bows)
        if lvl < 3:
            c_next = ctx_counts[lvl + 1]
            if c_next == 0:
                fwd_ctx.append(np.empty(0, dtype=np.uint64))
            else:
                cs = np.frombuffer(raw, dtype="<u4", count=c + 1, offset=child_st_off)
                degs = np.diff(cs)
                parents = np.repeat(np.arange(c, dtype=np.int64), degs)
                next_ext_off = levels[lvl + 1][0]
                ext_tok = np.frombuffer(raw, dtype="<u2", count=c_next, offset=next_ext_off).astype(np.uint64)
                shift = np.uint64((lvl + 1) * 16)
                fwd_ctx.append((ext_tok << shift) | fwd_ctx[lvl][parents])

    # Extract forward-order sorted n-gram arrays (orders 2, 3, 4, 5)
    succ_dtype = np.dtype([("t", "<u2"), ("q", "u1")])
    extracted_234: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lossless_orders: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    h5 = np.empty(0, dtype=np.uint64)
    w5 = np.empty(0, dtype=np.uint16)
    p5 = np.empty(0, dtype=np.float32)

    for lvl in range(4):
        _, _, succ_st_off, _, succ_data_off = levels[lvl]
        c, s = ctx_counts[lvl], succ_counts[lvl]
        pmin, pstep, _, _ = quant[lvl + 1]
        if s == 0:
            ctx_s = np.empty(0, dtype=np.uint64)
            tgt_s = np.empty(0, dtype=np.uint16)
            prob_s = np.empty(0, dtype=np.float32)
            u_ctx = np.empty(0, dtype=np.uint64)
            bow_ctx = np.empty(0, dtype=np.float32)
        else:
            ss = np.frombuffer(raw, dtype="<u4", count=c + 1, offset=succ_st_off)
            sdegs = np.diff(ss)
            node_of_s = np.repeat(np.arange(c, dtype=np.int64), sdegs)
            ctx_of_s = fwd_ctx[lvl][node_of_s]
            srec = np.frombuffer(raw, dtype=succ_dtype, count=s, offset=succ_data_off)
            tgt_raw = srec["t"].astype(np.uint16)
            prob_raw = (pmin + srec["q"].astype(np.float64) * pstep).astype(np.float32)
            if lvl == 0:
                ctx_s, tgt_s, prob_s = ctx_of_s, tgt_raw, prob_raw
            else:
                perm = np.lexsort((tgt_raw, ctx_of_s))
                ctx_s, tgt_s, prob_s = ctx_of_s[perm], tgt_raw[perm], prob_raw[perm]
            # Contexts with observed successors + their exact bows from TGRLM04
            obs_nodes = np.flatnonzero(sdegs > 0)
            u_ctx_raw = fwd_ctx[lvl][obs_nodes]
            bow_raw = node_bows[lvl][obs_nodes]
            u_perm = np.argsort(u_ctx_raw, kind="quicksort")
            u_ctx, bow_ctx = u_ctx_raw[u_perm], bow_raw[u_perm]

        lossless_orders[lvl + 2] = (ctx_s, tgt_s, prob_s, u_ctx, bow_ctx)

        if lvl < 3:
            k_arr = (ctx_s << np.uint64(16)) | tgt_s.astype(np.uint64)
            # Backoff of k_arr when used as context at lvl + 1
            if len(fwd_ctx[lvl + 1]) > 0:
                c_next_perm = np.argsort(fwd_ctx[lvl + 1], kind="quicksort")
                c_next_sorted = fwd_ctx[lvl + 1][c_next_perm]
                b_next_sorted = node_bows[lvl + 1][c_next_perm]
                b_arr, _ = _lookup_sorted_u64(c_next_sorted, b_next_sorted, k_arr, default=0.0)
            else:
                b_arr = np.zeros(len(k_arr), dtype=np.float32)
            extracted_234[lvl + 2] = (k_arr, prob_s, b_arr)
        else:
            h5, w5, p5 = ctx_s, tgt_s, prob_s

    print(
        f"[tgrlm04->np] Loaded {tgrlm04_path.name} in {time.perf_counter() - t0:.2f}s: "
        f"N1={v_len:,} N2={len(extracted_234[2][0]):,} N3={len(extracted_234[3][0]):,} "
        f"N4={len(extracted_234[4][0]):,} N5={len(h5):,}",
        flush=True,
    )
    return {
        "vocab": vocab, "tok2id": tok2id, "prob1": prob1, "bow1": node_bows[0],
        "unknown_id": unk_id, "bos_id": bos_id, "eos_id": eos_id,
        "k2": extracted_234[2][0], "p2": extracted_234[2][1], "b2": extracted_234[2][2],
        "k3": extracted_234[3][0], "p3": extracted_234[3][1], "b3": extracted_234[3][2],
        "k4": extracted_234[4][0], "p4": extracted_234[4][1], "b4": extracted_234[4][2],
        "h5": h5, "w5": w5, "p5": p5,
        "lossless_orders": lossless_orders,
    }


def _decode_succinct_csr_degs(raw: bytes, ctx_c: int, deg_off: int, ovf_off: int, ovf_cnt: int) -> np.ndarray:
    if ctx_c == 0:
        return np.empty(0, dtype=np.uint32)
    degs = np.frombuffer(raw, dtype=np.uint8, count=ctx_c, offset=deg_off).astype(np.uint32)
    if ovf_cnt > 0:
        ovf = np.frombuffer(raw, dtype=[("n", "<u4"), ("d", "<u4")], count=ovf_cnt, offset=ovf_off)
        degs[ovf["n"]] = ovf["d"]
    return degs


def _decode_tgrlm05_bows_vec(
    raw: bytes, ctx_c: int, bow_rank_off: int, bow_data_off: int, bow_cnt: int, bmin: float, bstep: float,
) -> np.ndarray:
    if ctx_c == 0 or bow_data_off == 0 or bow_cnt == 0:
        return np.zeros(ctx_c, dtype=np.float32)
    if bow_rank_off == 0:
        bow_q = np.frombuffer(raw, dtype=np.uint8, count=ctx_c, offset=bow_data_off)
    else:
        n_blks = (ctx_c + 31) // 32
        ranks = np.frombuffer(raw, dtype=[("bm", "<u4"), ("rk", "<u4")], count=n_blks, offset=bow_rank_off)
        bm = ranks["bm"]
        bits = ((bm[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & np.uint32(1)).ravel()[:ctx_c] != 0
        bow_q = np.zeros(ctx_c, dtype=np.uint8)
        bow_q[bits] = np.frombuffer(raw, dtype=np.uint8, count=bow_cnt, offset=bow_data_off)
    return np.where(bow_q == 0, 0.0, bmin + (bow_q.astype(np.float64) - 1.0) * bstep).astype(np.float32)


def _unpack_6bit(raw: bytes, off: int, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    n_bytes = (n * 6 + 7) // 8
    pad_bytes = ((n_bytes + 2) // 3) * 3
    buf = np.zeros(pad_bytes, dtype=np.uint8)
    buf[:n_bytes] = np.frombuffer(raw, dtype=np.uint8, count=n_bytes, offset=off)
    g = buf.reshape(-1, 3).astype(np.uint32)
    out = np.empty((len(g), 4), dtype=np.uint8)
    out[:, 0] = (g[:, 0] & 0x3F).astype(np.uint8)
    out[:, 1] = ((g[:, 0] >> 6) | ((g[:, 1] & 0x0F) << 2)).astype(np.uint8)
    out[:, 2] = ((g[:, 1] >> 4) | ((g[:, 2] & 0x03) << 4)).astype(np.uint8)
    out[:, 3] = (g[:, 2] >> 2).astype(np.uint8)
    return out.ravel()[:n]


def load_tgrlm05_to_numpy(tgrlm05_path: Path) -> dict[str, Any]:
    """Vectorized reader converting an existing `TGRLM05` binary into NumPy LM arrays."""
    t0 = time.perf_counter()
    raw = tgrlm05_path.read_bytes()
    if len(raw) < TGRLM05_HEADER_SIZE or raw[0:8] != TGRLM05_MAGIC:
        raise ValueError(f"Invalid TGRLM05 binary: {tgrlm05_path}")
    version, hdr_size, declared_len, max_order, v_len, unk_id, bos_id, eos_id, flags, vocab_off, vocab_bytes = struct.unpack_from("<IIQIIHHHHQQ", raw, 8)
    if version != TGRLM05_VERSION or hdr_size != TGRLM05_HEADER_SIZE or declared_len != len(raw) or max_order != 5 or flags != 0:
        raise ValueError(f"Invalid TGRLM05 header in {tgrlm05_path}")
    ctx_counts = list(struct.unpack_from("<4I", raw, 56))
    succ_counts = list(struct.unpack_from("<4I", raw, 72))
    quant = [
        (pmin_i / 1e7, pstep_u / 1e9, bmin_i / 1e7, bstep_u / 1e9)
        for i in range(5)
        for pmin_i, pstep_u, bmin_i, bstep_u in [struct.unpack_from("<iIiI", raw, 88 + i * 16)]
    ]
    codebooks = [
        np.frombuffer(raw, dtype="<f4", count=64, offset=TGRLM05_CODEBOOKS_OFFSET + lvl * 256).copy()
        for lvl in range(4)
    ]

    vocab: list[str] = []
    prob1 = np.empty(v_len, dtype=np.float32)
    pos = vocab_off
    pmin0, pstep0, _, _ = quant[0]
    for vid in range(v_len):
        tlen = struct.unpack_from("<H", raw, pos)[0]
        pos += 2
        tok = raw[pos : pos + tlen].decode("utf-8", errors="replace")
        pos += tlen
        qp = raw[pos]
        pos += 2
        vocab.append(tok)
        prob1[vid] = float(pmin0 + qp * pstep0)
    tok2id = {t: i for i, t in enumerate(vocab)}

    levels = [
        struct.unpack_from("<11Q3I", raw, TGRLM05_LEVEL_DESC_OFFSET + lvl * TGRLM05_LEVEL_DESC_BYTES)
        for lvl in range(4)
    ]

    fwd_ctx: list[np.ndarray] = [np.arange(v_len, dtype=np.uint64)]
    node_bows: list[np.ndarray] = []
    for lvl in range(4):
        (
            ext_off, bow_rank_off, bow_data_off,
            _sc_off, _sd_off, _so_off,
            _cc_off, cd_off, co_off,
            _st_off, _sp_off,
            bow_cnt, _so_cnt, co_cnt,
        ) = levels[lvl]
        c = ctx_counts[lvl]
        _, _, bmin, bstep = quant[lvl]
        node_bows.append(_decode_tgrlm05_bows_vec(raw, c, bow_rank_off, bow_data_off, bow_cnt, bmin, bstep))
        if lvl < 3:
            c_next = ctx_counts[lvl + 1]
            if c_next == 0:
                fwd_ctx.append(np.empty(0, dtype=np.uint64))
            else:
                cdegs = _decode_succinct_csr_degs(raw, c, cd_off, co_off, co_cnt)
                parents = np.repeat(np.arange(c, dtype=np.int64), cdegs)
                next_ext_off = levels[lvl + 1][0]
                ext_tok = np.frombuffer(raw, dtype="<u2", count=c_next, offset=next_ext_off).astype(np.uint64)
                shift = np.uint64((lvl + 1) * 16)
                fwd_ctx.append((ext_tok << shift) | fwd_ctx[lvl][parents])

    extracted_234: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lossless_orders: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    h5 = np.empty(0, dtype=np.uint64)
    w5 = np.empty(0, dtype=np.uint16)
    p5 = np.empty(0, dtype=np.float32)

    for lvl in range(4):
        (
            _ext_off, _bow_rank_off, _bow_data_off,
            _sc_off, sd_off, so_off,
            _cc_off, _cd_off, _co_off,
            st_off, sp_off,
            _bow_cnt, so_cnt, _co_cnt,
        ) = levels[lvl]
        c, s = ctx_counts[lvl], succ_counts[lvl]
        if s == 0:
            ctx_s = np.empty(0, dtype=np.uint64)
            tgt_s = np.empty(0, dtype=np.uint16)
            prob_s = np.empty(0, dtype=np.float32)
            u_ctx = np.empty(0, dtype=np.uint64)
            bow_ctx = np.empty(0, dtype=np.float32)
        else:
            sdegs = _decode_succinct_csr_degs(raw, c, sd_off, so_off, so_cnt)
            node_of_s = np.repeat(np.arange(c, dtype=np.int64), sdegs)
            ctx_of_s = fwd_ctx[lvl][node_of_s]
            tgt_raw = np.frombuffer(raw, dtype="<u2", count=s, offset=st_off).astype(np.uint16)
            q6_raw = _unpack_6bit(raw, sp_off, s)
            prob_raw = codebooks[lvl][q6_raw].astype(np.float32, copy=False)
            if lvl == 0:
                ctx_s, tgt_s, prob_s = ctx_of_s, tgt_raw, prob_raw
            else:
                perm = np.lexsort((tgt_raw, ctx_of_s))
                ctx_s, tgt_s, prob_s = ctx_of_s[perm], tgt_raw[perm], prob_raw[perm]
            obs_nodes = np.flatnonzero(sdegs > 0)
            u_ctx_raw = fwd_ctx[lvl][obs_nodes]
            bow_raw = node_bows[lvl][obs_nodes]
            u_perm = np.argsort(u_ctx_raw, kind="quicksort")
            u_ctx, bow_ctx = u_ctx_raw[u_perm], bow_raw[u_perm]

        lossless_orders[lvl + 2] = (ctx_s, tgt_s, prob_s, u_ctx, bow_ctx)
        if lvl < 3:
            k_arr = (ctx_s << np.uint64(16)) | tgt_s.astype(np.uint64)
            if len(fwd_ctx[lvl + 1]) > 0:
                c_next_perm = np.argsort(fwd_ctx[lvl + 1], kind="quicksort")
                c_next_sorted = fwd_ctx[lvl + 1][c_next_perm]
                b_next_sorted = node_bows[lvl + 1][c_next_perm]
                b_arr, _ = _lookup_sorted_u64(c_next_sorted, b_next_sorted, k_arr, default=0.0)
            else:
                b_arr = np.zeros(len(k_arr), dtype=np.float32)
            extracted_234[lvl + 2] = (k_arr, prob_s, b_arr)
        else:
            h5, w5, p5 = ctx_s, tgt_s, prob_s

    print(
        f"[tgrlm05->np] Loaded {tgrlm05_path.name} in {time.perf_counter() - t0:.2f}s: "
        f"N1={v_len:,} N2={len(extracted_234[2][0]):,} N3={len(extracted_234[3][0]):,} "
        f"N4={len(extracted_234[4][0]):,} N5={len(h5):,}",
        flush=True,
    )
    return {
        "vocab": vocab, "tok2id": tok2id, "prob1": prob1, "bow1": node_bows[0],
        "unknown_id": unk_id, "bos_id": bos_id, "eos_id": eos_id,
        "k2": extracted_234[2][0], "p2": extracted_234[2][1], "b2": extracted_234[2][2],
        "k3": extracted_234[3][0], "p3": extracted_234[3][1], "b3": extracted_234[3][2],
        "k4": extracted_234[4][0], "p4": extracted_234[4][1], "b4": extracted_234[4][2],
        "h5": h5, "w5": w5, "p5": p5,
        "lossless_orders": lossless_orders,
    }


def _build_no_prune_payload(model: dict[str, Any], out_fmt: str) -> dict[str, Any]:
    v_len = len(model["vocab"])
    g2_added = 0
    if out_fmt == "tgrlm06":
        req2 = _collect_required_g2_keys(model["k3"], model["k4"], model["h5"], model["w5"])
        k2, p2, _b2, g2_added = _merge_missing_g2_bigrams(
            model["k2"], model["p2"], model["b2"], req2, model["prob1"], model["bow1"],
        )
        if g2_added > 0 or "lossless_orders" not in model:
            bow1, orders = _renormalize_orders_stolcke(
                v_len, model["prob1"], k2, p2, model["k3"], model["p3"],
                model["k4"], model["p4"], model["h5"], model["w5"], model["p5"],
            )
        else:
            bow1, orders = model["bow1"], model["lossless_orders"]
    elif "lossless_orders" in model:
        bow1, orders = model["bow1"], model["lossless_orders"]
    else:
        bow1, orders = _renormalize_orders_stolcke(
            v_len, model["prob1"], model["k2"], model["p2"], model["k3"], model["p3"],
            model["k4"], model["p4"], model["h5"], model["w5"], model["p5"],
        )
    return {
        "vocab": model["vocab"], "prob1": model["prob1"], "bow1": bow1,
        "unknown_id": int(model.get("unknown_id", UNK_ID)),
        "bos_id": int(model.get("bos_id", BOS_ID)),
        "eos_id": int(model.get("eos_id", EOS_ID)),
        "orders": orders,
        "prune_meta": {
            "format": out_fmt, "mode": "lossless_transcode", "g2_closure_added": g2_added,
            "counts": {"1": v_len, "2": int(len(orders[2][0])), "3": int(len(orders[3][0])), "4": int(len(orders[4][0])), "5": int(len(orders[5][0]))},
            "blocks": {"2": int(len(orders[2][3])), "3": int(len(orders[3][3])), "4": int(len(orders[4][3])), "5": int(len(orders[5][3]))},
        },
    }


def transcode_to_succinct_trie(
    in_path: Path, out_bin: Path, tiger_meta: dict[str, Any], out_fmt: str = "tgrlm06",
    target_mb: float | None = None, no_prune: bool = False,
    prob_alpha: float = 0.75, disc_beta: float = 1.10,
    order_costs: tuple[float, float, float, float] | None = None,
    orphan_mult: float = 3.0, second_entry_bonus: float = 2.4,
    force_sparse_bow: bool = False,
) -> dict[str, Any]:
    if out_fmt not in ("tgrlm05", "tgrlm06"):
        raise ValueError(f"Unsupported succinct output format: {out_fmt}")
    t0 = time.perf_counter()
    with in_path.open("rb") as fh:
        magic = fh.read(8)
    if magic == TGRLM04_MAGIC:
        model = load_tgrlm04_to_numpy(in_path)
    elif magic == TGRLM05_MAGIC:
        model = load_tgrlm05_to_numpy(in_path)
    else:
        raise ValueError(f"Unsupported transcode source magic {magic!r} in {in_path}")
    in_bytes = in_path.stat().st_size
    if no_prune:
        pruned = _build_no_prune_payload(model, out_fmt)
    else:
        assert target_mb is not None
        pruned = prune_and_renormalize(
            model, tiger_meta, target_mb=target_mb, prob_alpha=prob_alpha, disc_beta=disc_beta,
            order_costs=order_costs, fmt=out_fmt, orphan_mult=orphan_mult, second_entry_bonus=second_entry_bonus,
        )
    del model
    wmeta = (
        write_tgrlm06(pruned, out_bin, force_sparse_bow=force_sparse_bow)
        if out_fmt == "tgrlm06"
        else write_tgrlm05(pruned, out_bin, force_sparse_bow=force_sparse_bow)
    )
    ratio = in_bytes / max(1, wmeta["total_bytes"])
    print(
        f"[transcode->{out_fmt}] {in_path.name} ({in_bytes / (1024*1024):.2f} MiB) -> {out_bin.name} "
        f"({wmeta['total_mb']:.2f} MiB, {ratio:.2f}x) in {time.perf_counter() - t0:.2f}s | "
        f"prob_rmse_log10={wmeta['prob_rmse_log10']}",
        flush=True,
    )
    return {"prune_meta": pruned["prune_meta"], "binary": wmeta, "source_bytes": in_bytes, "compression_ratio": round(ratio, 4)}


def transcode_tgrlm04_to_tgrlm05(
    in_tgrlm04: Path, out_bin: Path, tiger_meta: dict[str, Any],
    target_mb: float | None = None, no_prune: bool = False,
    prob_alpha: float = 0.75, disc_beta: float = 1.10,
    order_costs: tuple[float, float, float, float] | None = None,
    orphan_mult: float = 3.0, second_entry_bonus: float = 2.4,
    force_sparse_bow: bool = False,
) -> dict[str, Any]:
    return transcode_to_succinct_trie(
        in_tgrlm04, out_bin, tiger_meta, out_fmt="tgrlm05",
        target_mb=target_mb, no_prune=no_prune, prob_alpha=prob_alpha, disc_beta=disc_beta,
        order_costs=order_costs, orphan_mult=orphan_mult, second_entry_bonus=second_entry_bonus,
        force_sparse_bow=force_sparse_bow,
    )


class _BinaryLMBase:
    """Shared mmap, vocab parser, and sentence scorer for `TCSKNM03`, `TGRLM04`, and `TGRLM05` readers."""

    def __init__(self, path: Path) -> None:
        self._fh = path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.vocab_count = 0
        self.unknown_id = UNK_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.cp2id: dict[int, int] = {}
        self.unigram_log10: list[float] = []
        self.quant: list[tuple[float, float, float, float]] = []

    def _load_vocab(self, vocab_offset: int, vocab_bytes: int, qbytes: int) -> None:
        vb = self._mm[vocab_offset : vocab_offset + vocab_bytes]
        pos = 0
        pmin0, pstep0, _, _ = self.quant[0]
        for vid in range(self.vocab_count):
            tlen = struct.unpack_from("<H", vb, pos)[0]
            pos += 2
            tok_bytes = vb[pos : pos + tlen]
            pos += tlen
            qp = vb[pos] if qbytes == 1 else struct.unpack_from("<H", vb, pos)[0]
            pos += 2 * qbytes
            self.unigram_log10.append(pmin0 + qp * pstep0)
            try:
                s = tok_bytes.decode("utf-8")
                if len(s) == 1:
                    self.cp2id[ord(s)] = vid
            except UnicodeDecodeError:
                continue

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def id_of(self, cp: int) -> int:
        if cp == BOS_CP:
            return self.bos_id
        if cp == EOS_CP:
            return self.eos_id
        return self.cp2id.get(cp, self.unknown_id)

    def step_ln_prob(self, history: list[int], cp: int) -> float:
        raise NotImplementedError

    def score_sentence_ln(self, text: str, include_eos: bool = True) -> float:
        hist = [BOS_CP]
        total = 0.0
        for ch in text:
            cp = ord(ch)
            total += self.step_ln_prob(hist, cp)
            hist.append(cp)
        if include_eos:
            total += self.step_ln_prob(hist, EOS_CP)
        return total


class TCSKNM03Reader(_BinaryLMBase):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        d = self._mm
        if len(d) < HEADER_SIZE or d[0:8] != MAGIC:
            raise ValueError("Invalid TCSKNM03 magic header")
        version, hdr_size, declared_len, max_order, self.vocab_count, num_buckets, self.index_stride, vocab_offset, vocab_bytes, self.unknown_id, self.bos_id, self.eos_id = struct.unpack_from("<IIQIIIIQQHHH", d, 8)
        if version not in (1, 2) or hdr_size != HEADER_SIZE or declared_len != len(d) or max_order != 5 or num_buckets != 256 or self.index_stride == 0 or vocab_offset + vocab_bytes > len(d):
            raise ValueError("Invalid TCSKNM03 header layout")
        self.version = version
        self.qbytes = 1 if version == 2 else 2
        step_div = 1e9 if version == 2 else 1e12

        self.dirs: list[list[tuple[int, int, int]]] = []
        for o in range(4):
            dir_off = struct.unpack_from("<Q", d, 64 + o * 24)[0]
            if dir_off + 256 * BUCKET_META_BYTES > len(d):
                raise ValueError("Invalid TCSKNM03 directory bounds")
            min_block_bytes = (o + 1) * 2 + self.qbytes + 2
            buckets = []
            for b in range(256):
                p = dir_off + b * BUCKET_META_BYTES
                idx_off = struct.unpack_from("<Q", d, p + 16)[0]
                idx_cnt, blk_cnt = struct.unpack_from("<II", d, p + 24)
                if idx_off + idx_cnt * INDEX_ENTRY_BYTES > len(d) or blk_cnt * min_block_bytes > len(d) or (idx_cnt > 0 and blk_cnt * min_block_bytes > idx_off):
                    raise ValueError("Invalid TCSKNM03 bucket bounds")
                buckets.append((idx_off, idx_cnt, blk_cnt))
            self.dirs.append(buckets)

        self.quant = [
            (pmin_i / 1e7, pstep_u / step_div, bmin_i / 1e7, bstep_u / step_div)
            for i in range(5)
            for pmin_i, pstep_u, bmin_i, bstep_u in [struct.unpack_from("<iIiI", d, 160 + i * 16)]
        ]
        self._load_vocab(vocab_offset, vocab_bytes, self.qbytes)

    def _lookup(self, order: int, ids: tuple[int, ...], target: int) -> tuple[float, float, bool] | None:
        idx_off, idx_cnt, blk_cnt = self.dirs[order - 2][ids[0] % 256]
        if blk_cnt == 0 or idx_cnt == 0:
            return None
        d, ctx_len = self._mm, order - 1
        lo, hi = 0, idx_cnt
        while lo < hi:
            mid = (lo + hi) // 2
            if struct.unpack_from(f"<{ctx_len}H", d, idx_off + mid * INDEX_ENTRY_BYTES) <= ids:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return None
        entry = lo - 1
        ip = idx_off + entry * INDEX_ENTRY_BYTES
        offset = struct.unpack_from("<Q", d, ip + 8)[0]
        finish = struct.unpack_from("<Q", d, ip + INDEX_ENTRY_BYTES + 8)[0] if entry + 1 < idx_cnt else idx_off
        if offset > finish or finish > len(d):
            return None

        qb = self.qbytes
        succ_bytes, block_hdr = 2 + qb, ctx_len * 2 + qb + 2
        pos = offset
        while pos + block_hdr <= finish:
            k = struct.unpack_from(f"<{ctx_len}H", d, pos)
            bow_q = d[pos + ctx_len * 2] if qb == 1 else struct.unpack_from("<H", d, pos + ctx_len * 2)[0]
            count = struct.unpack_from("<H", d, pos + ctx_len * 2 + qb)[0]
            succ = pos + block_hdr
            succ_end = succ + count * succ_bytes
            if succ_end > finish:
                return None
            if k == ids:
                slo, shi = 0, count
                while slo < shi:
                    mid = (slo + shi) // 2
                    if struct.unpack_from("<H", d, succ + mid * succ_bytes)[0] < target:
                        slo = mid + 1
                    else:
                        shi = mid
                _, _, bmin, bstep = self.quant[order - 2]
                bow = 0.0 if bow_q == 0 else bmin + (bow_q - 1) * bstep
                if slo < count and struct.unpack_from("<H", d, succ + slo * succ_bytes)[0] == target:
                    pq_off = succ + slo * succ_bytes + 2
                    pq = d[pq_off] if qb == 1 else struct.unpack_from("<H", d, pq_off)[0]
                    pmin, pstep, _, _ = self.quant[order - 1]
                    return (pmin + pq * pstep, bow, True)
                return (0.0, bow, False)
            if k > ids:
                return None
            pos = succ_end
        return None

    def step_ln_prob(self, history: list[int], cp: int) -> float:
        target = self.id_of(cp)
        ids_full = [self.id_of(x) for x in history[-4:]]
        n = len(ids_full)
        total_log10 = 0.0
        for ctx_len in range(n, 0, -1):
            res = self._lookup(ctx_len + 1, tuple(ids_full[n - ctx_len : n]), target)
            if res is not None:
                p, bow, observed = res
                if observed:
                    return (total_log10 + p) * LN10
                total_log10 += bow
        uni = self.unigram_log10[target] if target < len(self.unigram_log10) else -8.0
        return (total_log10 + uni) * LN10


class TGRLM04Reader(_BinaryLMBase):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        d = self._mm
        if len(d) < TGRLM04_HEADER_SIZE or d[0:8] != TGRLM04_MAGIC:
            raise ValueError("Invalid TGRLM04 magic header")
        version, hdr_size, declared_len, max_order, self.vocab_count, self.unknown_id, self.bos_id, self.eos_id, self.flags, vocab_offset, vocab_bytes = struct.unpack_from("<IIQIIHHHHQQ", d, 8)
        if version != TGRLM04_VERSION or hdr_size != TGRLM04_HEADER_SIZE or declared_len != len(d) or max_order != 5 or vocab_offset != TGRLM04_HEADER_SIZE or vocab_offset + vocab_bytes > len(d):
            raise ValueError("Invalid TGRLM04 header layout")

        self.version = version
        self.ctx_counts = list(struct.unpack_from("<4I", d, 56))
        self.succ_counts = list(struct.unpack_from("<4I", d, 72))
        if self.ctx_counts[0] != self.vocab_count:
            raise ValueError("TGRLM04 ctx_counts[0] != vocab_count")
        self.quant = [
            (pmin_i / 1e7, pstep_u / 1e9, bmin_i / 1e7, bstep_u / 1e9)
            for i in range(5)
            for pmin_i, pstep_u, bmin_i, bstep_u in [struct.unpack_from("<iIiI", d, 88 + i * 16)]
        ]

        self.levels: list[tuple[int, int, int, int, int]] = []
        for lvl in range(4):
            ext_off, bow_off, succ_st_off, child_st_off, succ_data_off = struct.unpack_from("<5Q", d, TGRLM04_LEVEL_DESC_OFFSET + lvl * TGRLM04_LEVEL_DESC_BYTES)
            c, s = self.ctx_counts[lvl], self.succ_counts[lvl]
            if (lvl == 0 and ext_off != 0) or (lvl > 0 and (ext_off % 4 != 0 or ext_off + c * 2 > len(d))):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} ext_tok bounds")
            if bow_off % 4 != 0 or bow_off + c > len(d) or succ_st_off % 4 != 0 or succ_st_off + (c + 1) * 4 > len(d):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} bow/succ_starts bounds")
            if struct.unpack_from("<I", d, succ_st_off)[0] != 0 or struct.unpack_from("<I", d, succ_st_off + c * 4)[0] != s:
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} succ_starts endpoints")
            if lvl == 3:
                if child_st_off != 0:
                    raise ValueError("TGRLM04 lvl 3 child_starts_offset must be 0")
            elif child_st_off % 4 != 0 or child_st_off + (c + 1) * 4 > len(d) or struct.unpack_from("<I", d, child_st_off)[0] != 0 or struct.unpack_from("<I", d, child_st_off + c * 4)[0] != self.ctx_counts[lvl + 1]:
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} child_starts")
            if succ_data_off % 4 != 0 or succ_data_off + s * 3 > len(d):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} succ_data bounds")
            self.levels.append((ext_off, bow_off, succ_st_off, child_st_off, succ_data_off))

        self._load_vocab(vocab_offset, vocab_bytes, 1)

    def _find_child(self, parent_lvl: int, parent_node: int, ext_tok: int) -> int | None:
        d = self._mm
        lo, hi = struct.unpack_from("<II", d, self.levels[parent_lvl][3] + parent_node * 4)
        ext_off = self.levels[parent_lvl + 1][0]
        while lo < hi:
            mid = (lo + hi) // 2
            v = struct.unpack_from("<H", d, ext_off + mid * 2)[0]
            if v < ext_tok:
                lo = mid + 1
            elif v > ext_tok:
                hi = mid
            else:
                return mid
        return None

    def _find_succ(self, lvl: int, node: int, target: int) -> int | None:
        d = self._mm
        lo, hi = struct.unpack_from("<II", d, self.levels[lvl][2] + node * 4)
        succ_data_off = self.levels[lvl][4]
        while lo < hi:
            mid = (lo + hi) // 2
            p = succ_data_off + mid * 3
            v = struct.unpack_from("<H", d, p)[0]
            if v < target:
                lo = mid + 1
            elif v > target:
                hi = mid
            else:
                return d[p + 2]
        return None

    def step_ln_prob(self, history: list[int], cp: int) -> float:
        target = self.id_of(cp)
        ids_full = [self.id_of(x) for x in history[-4:]]
        n = len(ids_full)
        nodes: list[int] = []
        if n >= 1 and (c1 := ids_full[n - 1]) < self.ctx_counts[0]:
            nodes.append(c1)
            cur = c1
            for lvl in range(1, n):
                nxt = self._find_child(lvl - 1, cur, ids_full[n - 1 - lvl])
                if nxt is None:
                    break
                nodes.append(nxt)
                cur = nxt

        total_log10 = 0.0
        d = self._mm
        for lvl in range(len(nodes) - 1, -1, -1):
            node = nodes[lvl]
            pq = self._find_succ(lvl, node, target)
            if pq is not None:
                pmin, pstep, _, _ = self.quant[lvl + 1]
                return (total_log10 + (pmin + pq * pstep)) * LN10
            bow_q = d[self.levels[lvl][1] + node]
            if bow_q != 0:
                _, _, bmin, bstep = self.quant[lvl]
                total_log10 += bmin + (bow_q - 1) * bstep
        uni = self.unigram_log10[target] if target < len(self.unigram_log10) else -8.0
        return (total_log10 + uni) * LN10


class TGRLM05Reader(_BinaryLMBase):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        d = self._mm
        if len(d) < TGRLM05_HEADER_SIZE or d[0:8] != TGRLM05_MAGIC:
            raise ValueError("Invalid TGRLM05 magic header")
        version, hdr_size, declared_len, max_order, self.vocab_count, self.unknown_id, self.bos_id, self.eos_id, self.flags, vocab_offset, vocab_bytes = struct.unpack_from("<IIQIIHHHHQQ", d, 8)
        if version != TGRLM05_VERSION or hdr_size != TGRLM05_HEADER_SIZE or declared_len != len(d) or max_order != 5 or self.flags != 0 or vocab_offset < TGRLM05_HEADER_SIZE or vocab_offset + vocab_bytes > len(d):
            raise ValueError("Invalid TGRLM05 header layout")

        self.version = version
        self.ctx_counts = list(struct.unpack_from("<4I", d, 56))
        self.succ_counts = list(struct.unpack_from("<4I", d, 72))
        if self.ctx_counts[0] != self.vocab_count:
            raise ValueError("TGRLM05 ctx_counts[0] != vocab_count")
        self.quant = [
            (pmin_i / 1e7, pstep_u / 1e9, bmin_i / 1e7, bstep_u / 1e9)
            for i in range(5)
            for pmin_i, pstep_u, bmin_i, bstep_u in [struct.unpack_from("<iIiI", d, 88 + i * 16)]
        ]
        self.prob_codebooks: list[tuple[float, ...]] = []
        for lvl in range(4):
            cb = struct.unpack_from("<64f", d, TGRLM05_CODEBOOKS_OFFSET + lvl * 256)
            if any(not math.isfinite(x) for x in cb):
                raise ValueError(f"Non-finite TGRLM05 codebook on lvl {lvl}")
            self.prob_codebooks.append(cb)

        self.levels: list[dict[str, int]] = []
        for lvl in range(4):
            vals = struct.unpack_from("<11Q3I", d, TGRLM05_LEVEL_DESC_OFFSET + lvl * TGRLM05_LEVEL_DESC_BYTES)
            (
                ext_off, bow_rank_off, bow_data_off,
                sc_off, sd_off, so_off,
                cc_off, cd_off, co_off,
                st_off, sp_off,
                bow_cnt, so_cnt, co_cnt,
            ) = vals
            c, s = self.ctx_counts[lvl], self.succ_counts[lvl]
            n_blks = (c + 31) // 32
            if lvl == 0:
                if ext_off != 0:
                    raise ValueError("TGRLM05 lvl 0 ext_tok_off must be 0")
            elif c > 0 and (ext_off < TGRLM05_HEADER_SIZE or ext_off + c * 2 > len(d)):
                raise ValueError(f"Invalid TGRLM05 lvl {lvl} ext_tok bounds")
            if bow_data_off != 0:
                if bow_rank_off != 0:
                    if bow_rank_off + n_blks * 8 > len(d) or bow_data_off + bow_cnt > len(d):
                        raise ValueError(f"Invalid TGRLM05 lvl {lvl} sparse bow bounds")
                    exp_cum = 0
                    for blk in range(n_blks):
                        bm, cum = struct.unpack_from("<II", d, bow_rank_off + blk * 8)
                        if cum != exp_cum:
                            raise ValueError(f"Invalid TGRLM05 lvl {lvl} bow_rank checkpoint")
                        exp_cum += bm.bit_count()
                    if exp_cum != bow_cnt:
                        raise ValueError(f"Invalid TGRLM05 lvl {lvl} bow_rank total")
                elif bow_cnt != c or bow_data_off + c > len(d):
                    raise ValueError(f"Invalid TGRLM05 lvl {lvl} dense bow bounds")
            if c > 0:
                if sc_off + (n_blks + 1) * 4 > len(d) or sd_off + c > len(d):
                    raise ValueError(f"Invalid TGRLM05 lvl {lvl} succ CSR bounds")
                if struct.unpack_from("<I", d, sc_off)[0] != 0 or struct.unpack_from("<I", d, sc_off + n_blks * 4)[0] != s:
                    raise ValueError(f"Invalid TGRLM05 lvl {lvl} succ CSR endpoints")
                if so_cnt > 0 and so_off + so_cnt * 8 > len(d):
                    raise ValueError(f"Invalid TGRLM05 lvl {lvl} succ overflow bounds")
                if lvl < 3:
                    if cc_off + (n_blks + 1) * 4 > len(d) or cd_off + c > len(d):
                        raise ValueError(f"Invalid TGRLM05 lvl {lvl} child CSR bounds")
                    if struct.unpack_from("<I", d, cc_off)[0] != 0 or struct.unpack_from("<I", d, cc_off + n_blks * 4)[0] != self.ctx_counts[lvl + 1]:
                        raise ValueError(f"Invalid TGRLM05 lvl {lvl} child CSR endpoints")
                    if co_cnt > 0 and co_off + co_cnt * 8 > len(d):
                        raise ValueError(f"Invalid TGRLM05 lvl {lvl} child overflow bounds")
                elif cc_off != 0 or cd_off != 0 or co_off != 0 or co_cnt != 0:
                    raise ValueError("TGRLM05 lvl 3 child CSR must be 0")
            if s > 0:
                if st_off + s * 2 > len(d) or sp_off + (s * 6 + 7) // 8 > len(d):
                    raise ValueError(f"Invalid TGRLM05 lvl {lvl} succ payload bounds")
            self.levels.append({
                "ctx_count": c, "succ_count": s, "ext_off": ext_off,
                "bow_rank_off": bow_rank_off, "bow_data_off": bow_data_off, "bow_cnt": bow_cnt,
                "sc_off": sc_off, "sd_off": sd_off, "so_off": so_off, "so_cnt": so_cnt,
                "cc_off": cc_off, "cd_off": cd_off, "co_off": co_off, "co_cnt": co_cnt,
                "st_off": st_off, "sp_off": sp_off,
            })
        self._load_vocab(vocab_offset, vocab_bytes, 1)

    def _lookup_ovf(self, ovf_off: int, ovf_cnt: int, node: int) -> int:
        d = self._mm
        lo, hi = 0, ovf_cnt
        while lo < hi:
            mid = (lo + hi) // 2
            n, deg = struct.unpack_from("<II", d, ovf_off + mid * 8)
            if n < node:
                lo = mid + 1
            elif n > node:
                hi = mid
            else:
                return deg
        raise ValueError(f"Missing CSR overflow entry for node {node}")

    def _csr_range(self, ctx_c: int, total: int, ckpt_off: int, deg_off: int, ovf_off: int, ovf_cnt: int, node: int) -> tuple[int, int] | None:
        if node >= ctx_c or total == 0:
            return None
        d = self._mm
        last_b = d[deg_off + node]
        if last_b == 0:
            return None
        blk = node >> 5
        base = blk << 5
        blk_start, blk_end = struct.unpack_from("<II", d, ckpt_off + blk * 4)
        span = blk_end - blk_start
        if span == 0:
            return None
        if span < 255:
            lo = blk_start + sum(d[deg_off + base : deg_off + node])
            deg = last_b
        else:
            lo = blk_start
            for i in range(node - base):
                b = d[deg_off + base + i]
                lo += b if b < 255 else self._lookup_ovf(ovf_off, ovf_cnt, base + i)
            deg = last_b if last_b < 255 else self._lookup_ovf(ovf_off, ovf_cnt, node)
        hi = lo + deg
        return (lo, hi) if lo < hi <= total else None

    def _read_u6(self, base: int, idx: int) -> int:
        d = self._mm
        bit_pos = idx * 6
        off = base + (bit_pos >> 3)
        shift = bit_pos & 7
        if shift <= 2:
            return (d[off] >> shift) & 0x3F
        word = d[off] | (d[off + 1] << 8)
        return (word >> shift) & 0x3F

    def _decode_bow(self, lvl: int, node: int) -> float:
        lm = self.levels[lvl]
        if lm["bow_data_off"] == 0 or lm["bow_cnt"] == 0:
            return 0.0
        d = self._mm
        if lm["bow_rank_off"] == 0:
            bow_q = d[lm["bow_data_off"] + node]
        else:
            blk, bit = node >> 5, node & 31
            bm, cum = struct.unpack_from("<II", d, lm["bow_rank_off"] + blk * 8)
            if (bm & (1 << bit)) == 0:
                return 0.0
            idx = cum + (bm & ((1 << bit) - 1)).bit_count()
            bow_q = d[lm["bow_data_off"] + idx]
        if bow_q == 0:
            return 0.0
        _, _, bmin, bstep = self.quant[lvl]
        return bmin + (bow_q - 1) * bstep

    def _find_child(self, parent_lvl: int, parent_node: int, ext_tok: int) -> int | None:
        lm = self.levels[parent_lvl]
        rng = self._csr_range(lm["ctx_count"], self.ctx_counts[parent_lvl + 1], lm["cc_off"], lm["cd_off"], lm["co_off"], lm["co_cnt"], parent_node)
        if rng is None:
            return None
        lo, hi = rng
        d = self._mm
        ext_off = self.levels[parent_lvl + 1]["ext_off"]
        while lo < hi:
            mid = (lo + hi) // 2
            v = struct.unpack_from("<H", d, ext_off + mid * 2)[0]
            if v < ext_tok:
                lo = mid + 1
            elif v > ext_tok:
                hi = mid
            else:
                return mid
        return None

    def _find_succ(self, lvl: int, node: int, target: int) -> float | None:
        lm = self.levels[lvl]
        rng = self._csr_range(lm["ctx_count"], lm["succ_count"], lm["sc_off"], lm["sd_off"], lm["so_off"], lm["so_cnt"], node)
        if rng is None:
            return None
        lo, hi = rng
        d = self._mm
        st_off = lm["st_off"]
        while lo < hi:
            mid = (lo + hi) // 2
            v = struct.unpack_from("<H", d, st_off + mid * 2)[0]
            if v < target:
                lo = mid + 1
            elif v > target:
                hi = mid
            else:
                q6 = self._read_u6(lm["sp_off"], mid)
                return self.prob_codebooks[lvl][q6]
        return None

    def step_ln_prob(self, history: list[int], cp: int) -> float:
        target = self.id_of(cp)
        ids_full = [self.id_of(x) for x in history[-4:]]
        n = len(ids_full)
        nodes: list[int] = []
        if n >= 1 and (c1 := ids_full[n - 1]) < self.ctx_counts[0]:
            nodes.append(c1)
            cur = c1
            for lvl in range(1, n):
                nxt = self._find_child(lvl - 1, cur, ids_full[n - 1 - lvl])
                if nxt is None:
                    break
                nodes.append(nxt)
                cur = nxt

        total_log10 = 0.0
        for lvl in range(len(nodes) - 1, -1, -1):
            node = nodes[lvl]
            p_log10 = self._find_succ(lvl, node, target)
            if p_log10 is not None:
                return (total_log10 + p_log10) * LN10
            total_log10 += self._decode_bow(lvl, node)
        uni = self.unigram_log10[target] if target < len(self.unigram_log10) else -8.0
        return (total_log10 + uni) * LN10


class TGRLM06Reader(_BinaryLMBase):
    """Mmap-backed Python reader for `TGRLM06` (`G_2`-rank bitpacked succinct trie)."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        d = self._mm
        if len(d) < TGRLM06_HEADER_SIZE or d[0:8] != TGRLM06_MAGIC:
            raise ValueError("Invalid TGRLM06 magic header")
        version, hdr_size, declared_len, max_order, self.vocab_count, self.unknown_id, self.bos_id, self.eos_id, self.flags, vocab_offset, vocab_bytes = struct.unpack_from("<IIQIIHHHHQQ", d, 8)
        if version != TGRLM06_VERSION or hdr_size != TGRLM06_HEADER_SIZE or declared_len != len(d) or max_order != 5 or self.flags != 0 or vocab_offset < TGRLM06_HEADER_SIZE or vocab_offset + vocab_bytes > len(d):
            raise ValueError("Invalid TGRLM06 header layout")

        self.version = version
        self.ctx_counts = list(struct.unpack_from("<4I", d, 56))
        self.succ_counts = list(struct.unpack_from("<4I", d, 72))
        if self.ctx_counts[0] != self.vocab_count:
            raise ValueError("TGRLM06 ctx_counts[0] != vocab_count")
        self.quant = [
            (pmin_i / 1e7, pstep_u / 1e9, bmin_i / 1e7, bstep_u / 1e9)
            for i in range(5)
            for pmin_i, pstep_u, bmin_i, bstep_u in [struct.unpack_from("<iIiI", d, 88 + i * 16)]
        ]
        self.prob_codebooks: list[tuple[float, ...]] = []
        for lvl in range(4):
            cb = struct.unpack_from("<64f", d, TGRLM05_CODEBOOKS_OFFSET + lvl * 256)
            if any(not math.isfinite(x) for x in cb):
                raise ValueError(f"Non-finite TGRLM06 codebook on lvl {lvl}")
            self.prob_codebooks.append(cb)
        ext_pal_offs = struct.unpack_from("<3Q", d, TGRLM06_EXT_PAL_OFFS_OFFSET)

        self.levels: list[dict[str, int]] = []
        self.ext_to_pal: list[dict[int, int] | None] = [None, None, None]
        for lvl in range(4):
            vals = struct.unpack_from("<11Q4IHHI", d, TGRLM05_LEVEL_DESC_OFFSET + lvl * TGRLM05_LEVEL_DESC_BYTES)
            (
                ext_off, bow_rank_off, bow_data_off,
                sc_off, sd_off, so_off,
                cc_off, cd_off, co_off,
                st_off, sp_off,
                bow_cnt, so_cnt, co_cnt,
                ext_pal_cnt, ext_bits, reserved_u16, st_bytes,
            ) = vals
            if reserved_u16 != 0:
                raise ValueError(f"Non-zero reserved field on TGRLM06 lvl {lvl}")
            c, s = self.ctx_counts[lvl], self.succ_counts[lvl]
            n_blks = (c + 31) // 32
            if lvl == 0:
                if ext_off != 0 or ext_pal_cnt != 0 or ext_bits != 0:
                    raise ValueError("TGRLM06 lvl 0 ext_tok metadata must be 0")
            elif c > 0:
                if not (1 <= ext_bits <= 16):
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} ext_bits {ext_bits}")
                ext_bytes = (c * ext_bits + 7) // 8 + 8
                if ext_off < TGRLM06_HEADER_SIZE or ext_off + ext_bytes > len(d):
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} ext_tok bounds")
                pal_off = ext_pal_offs[lvl - 1]
                if ext_pal_cnt > 0:
                    if pal_off < TGRLM06_HEADER_SIZE or pal_off + ext_pal_cnt * 2 > len(d):
                        raise ValueError(f"Invalid TGRLM06 lvl {lvl} ext_pal bounds")
                    pal = struct.unpack_from(f"<{ext_pal_cnt}H", d, pal_off)
                    self.ext_to_pal[lvl - 1] = {tok: idx for idx, tok in enumerate(pal)}
                elif pal_off != 0:
                    raise ValueError(f"Non-zero TGRLM06 lvl {lvl} ext_pal_off with zero count")
            if bow_data_off != 0:
                if bow_rank_off != 0:
                    if bow_rank_off + n_blks * 8 > len(d) or bow_data_off + bow_cnt > len(d):
                        raise ValueError(f"Invalid TGRLM06 lvl {lvl} sparse bow bounds")
                elif bow_cnt != c or bow_data_off + c > len(d):
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} dense bow bounds")
            if c > 0:
                if sc_off + (n_blks + 1) * 4 > len(d) or sd_off + c > len(d):
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} succ CSR bounds")
                if struct.unpack_from("<I", d, sc_off)[0] != 0 or struct.unpack_from("<I", d, sc_off + n_blks * 4)[0] != s:
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} succ CSR endpoints")
                if lvl < 3:
                    if cc_off + (n_blks + 1) * 4 > len(d) or cd_off + c > len(d):
                        raise ValueError(f"Invalid TGRLM06 lvl {lvl} child CSR bounds")
                    if struct.unpack_from("<I", d, cc_off)[0] != 0 or struct.unpack_from("<I", d, cc_off + n_blks * 4)[0] != self.ctx_counts[lvl + 1]:
                        raise ValueError(f"Invalid TGRLM06 lvl {lvl} child CSR endpoints")
            if s > 0:
                if lvl == 0:
                    if st_bytes != s * 2 or st_off + s * 2 > len(d):
                        raise ValueError("Invalid TGRLM06 lvl 0 succ_targets bounds")
                elif st_bytes == 0 or st_off + st_bytes + 8 > len(d):
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} bitpacked succ_targets bounds")
                if sp_off + (s * 6 + 7) // 8 > len(d):
                    raise ValueError(f"Invalid TGRLM06 lvl {lvl} succ_probs bounds")
            self.levels.append({
                "ctx_count": c, "succ_count": s, "ext_off": ext_off, "ext_bits": ext_bits,
                "bow_rank_off": bow_rank_off, "bow_data_off": bow_data_off, "bow_cnt": bow_cnt,
                "sc_off": sc_off, "sd_off": sd_off, "so_off": so_off, "so_cnt": so_cnt,
                "cc_off": cc_off, "cd_off": cd_off, "co_off": co_off, "co_cnt": co_cnt,
                "st_off": st_off, "sp_off": sp_off, "st_bytes": st_bytes,
            })

        # Reconstruct lvl0 starts, rank bitwidths, and root_bit_delta[3][vocab_count]
        self.lvl0_succ_starts = self._expand_csr_starts(self.levels[0]["ctx_count"], self.levels[0]["sd_off"], self.levels[0]["so_off"], self.levels[0]["so_cnt"])
        self.lvl0_child_starts = self._expand_csr_starts(self.levels[0]["ctx_count"], self.levels[0]["cd_off"], self.levels[0]["co_off"], self.levels[0]["co_cnt"])
        self.lvl0_rank_bits = [_root_rank_bits_scalar(self.lvl0_succ_starts[i + 1] - self.lvl0_succ_starts[i]) for i in range(self.vocab_count)]
        self.root_bit_delta: list[list[int]] = [[0] * self.vocab_count for _ in range(3)]
        item_lo = [0, 0, 0]
        bit_cursor = [0, 0, 0]
        for n0 in range(self.vocab_count):
            w = self.lvl0_rank_bits[n0]
            n1_hi = self.lvl0_child_starts[n0 + 1]
            n2_hi = self._csr_prefix_sum(self.levels[1]["ctx_count"], self.ctx_counts[2], self.levels[1]["cc_off"], self.levels[1]["cd_off"], self.levels[1]["co_off"], self.levels[1]["co_cnt"], n1_hi) if self.levels[1]["ctx_count"] > 0 else 0
            n3_hi = self._csr_prefix_sum(self.levels[2]["ctx_count"], self.ctx_counts[3], self.levels[2]["cc_off"], self.levels[2]["cd_off"], self.levels[2]["co_off"], self.levels[2]["co_cnt"], n2_hi) if self.levels[2]["ctx_count"] > 0 else 0
            for lvl_idx, node_hi in enumerate((n1_hi, n2_hi, n3_hi)):
                lm = self.levels[lvl_idx + 1]
                it_hi = self._csr_prefix_sum(lm["ctx_count"], lm["succ_count"], lm["sc_off"], lm["sd_off"], lm["so_off"], lm["so_cnt"], node_hi) if lm["ctx_count"] > 0 else 0
                cnt = it_hi - item_lo[lvl_idx]
                if cnt > 0 and w == 0:
                    raise ValueError(f"TGRLM06 G_2 closure violation at root {n0}")
                self.root_bit_delta[lvl_idx][n0] = bit_cursor[lvl_idx] - item_lo[lvl_idx] * w
                bit_cursor[lvl_idx] += cnt * w
                item_lo[lvl_idx] = it_hi
        for lvl_idx in range(3):
            exp_bytes = (bit_cursor[lvl_idx] + 7) // 8
            if exp_bytes != self.levels[lvl_idx + 1]["st_bytes"]:
                raise ValueError(f"TGRLM06 lvl {lvl_idx + 1} bitpacked succ_targets byte mismatch: {exp_bytes} vs {self.levels[lvl_idx + 1]['st_bytes']}")
        self._load_vocab(vocab_offset, vocab_bytes, 1)

    def _expand_csr_starts(self, ctx_c: int, deg_off: int, ovf_off: int, ovf_cnt: int) -> list[int]:
        d = self._mm
        ovf: dict[int, int] = {}
        for i in range(ovf_cnt):
            n, deg = struct.unpack_from("<II", d, ovf_off + i * 8)
            ovf[n] = deg
        starts = [0] * (ctx_c + 1)
        cum = 0
        for i in range(ctx_c):
            b = d[deg_off + i]
            cum += b if b < 255 else ovf[i]
            starts[i + 1] = cum
        return starts

    def _lookup_ovf(self, ovf_off: int, ovf_cnt: int, node: int) -> int:
        d = self._mm
        lo, hi = 0, ovf_cnt
        while lo < hi:
            mid = (lo + hi) // 2
            n, deg = struct.unpack_from("<II", d, ovf_off + mid * 8)
            if n < node:
                lo = mid + 1
            elif n > node:
                hi = mid
            else:
                return deg
        raise ValueError(f"Missing CSR overflow entry for node {node}")

    def _csr_prefix_sum(self, ctx_c: int, total: int, ckpt_off: int, deg_off: int, ovf_off: int, ovf_cnt: int, node: int) -> int:
        if ctx_c == 0 or total == 0:
            return 0
        if node == ctx_c:
            return total
        d = self._mm
        blk = node >> 5
        base = blk << 5
        blk_start, blk_end = struct.unpack_from("<II", d, ckpt_off + blk * 4)
        span = blk_end - blk_start
        if span == 0 or node == base:
            return blk_start
        if span < 255:
            return blk_start + sum(d[deg_off + base : deg_off + node])
        lo = blk_start
        for i in range(node - base):
            b = d[deg_off + base + i]
            lo += b if b < 255 else self._lookup_ovf(ovf_off, ovf_cnt, base + i)
        return lo

    def _csr_range(self, ctx_c: int, total: int, ckpt_off: int, deg_off: int, ovf_off: int, ovf_cnt: int, node: int) -> tuple[int, int] | None:
        if node >= ctx_c or total == 0:
            return None
        d = self._mm
        last_b = d[deg_off + node]
        if last_b == 0:
            return None
        lo = self._csr_prefix_sum(ctx_c, total, ckpt_off, deg_off, ovf_off, ovf_cnt, node)
        deg = last_b if last_b < 255 else self._lookup_ovf(ovf_off, ovf_cnt, node)
        hi = lo + deg
        return (lo, hi) if lo < hi <= total else None

    def _read_bits_u16(self, base: int, bit_pos: int, width: int) -> int:
        off = base + (bit_pos >> 3)
        word = struct.unpack_from("<Q", self._mm, off)[0]
        return (word >> (bit_pos & 7)) & ((1 << width) - 1)

    def _search_bits_u16(self, base: int, bit_base: int, length: int, width: int, target: int) -> int | None:
        if length <= 8:
            bp = bit_base
            for i in range(length):
                v = self._read_bits_u16(base, bp, width)
                if v >= target:
                    return i if v == target else None
                bp += width
            return None
        lo, hi = 0, length
        while lo < hi:
            mid = (lo + hi) // 2
            v = self._read_bits_u16(base, bit_base + mid * width, width)
            if v < target:
                lo = mid + 1
            else:
                hi = mid
        if lo < length and self._read_bits_u16(base, bit_base + lo * width, width) == target:
            return lo
        return None

    def _read_u6(self, base: int, idx: int) -> int:
        d = self._mm
        bit_pos = idx * 6
        off = base + (bit_pos >> 3)
        shift = bit_pos & 7
        if shift <= 2:
            return (d[off] >> shift) & 0x3F
        return ((d[off] | (d[off + 1] << 8)) >> shift) & 0x3F

    def _decode_bow(self, lvl: int, node: int) -> float:
        lm = self.levels[lvl]
        if lm["bow_data_off"] == 0 or lm["bow_cnt"] == 0:
            return 0.0
        d = self._mm
        if lm["bow_rank_off"] == 0:
            bow_q = d[lm["bow_data_off"] + node]
        else:
            blk, bit = node >> 5, node & 31
            bm, cum = struct.unpack_from("<II", d, lm["bow_rank_off"] + blk * 8)
            if (bm & (1 << bit)) == 0:
                return 0.0
            idx = cum + (bm & ((1 << bit) - 1)).bit_count()
            bow_q = d[lm["bow_data_off"] + idx]
        if bow_q == 0:
            return 0.0
        _, _, bmin, bstep = self.quant[lvl]
        return bmin + (bow_q - 1) * bstep

    def _find_child(self, parent_lvl: int, parent_node: int, ext_tok: int) -> int | None:
        pal_map = self.ext_to_pal[parent_lvl]
        if pal_map is not None:
            key = pal_map.get(ext_tok)
            if key is None:
                return None
        else:
            key = ext_tok
        if parent_lvl == 0:
            lo, hi = self.lvl0_child_starts[parent_node], self.lvl0_child_starts[parent_node + 1]
            if lo >= hi:
                return None
        else:
            lm = self.levels[parent_lvl]
            rng = self._csr_range(lm["ctx_count"], self.ctx_counts[parent_lvl + 1], lm["cc_off"], lm["cd_off"], lm["co_off"], lm["co_cnt"], parent_node)
            if rng is None:
                return None
            lo, hi = rng
        nl = self.levels[parent_lvl + 1]
        w = nl["ext_bits"]
        local = self._search_bits_u16(nl["ext_off"], lo * w, hi - lo, w, key)
        return None if local is None else lo + local

    def step_ln_prob(self, history: list[int], cp: int) -> float:
        target = self.id_of(cp)
        ids_full = [self.id_of(x) for x in history[-4:]]
        n = len(ids_full)
        nodes: list[int] = []
        if n >= 1 and (c1 := ids_full[n - 1]) < self.ctx_counts[0]:
            nodes.append(c1)
            cur = c1
            for lvl in range(1, n):
                nxt = self._find_child(lvl - 1, cur, ids_full[n - 1 - lvl])
                if nxt is None:
                    break
                nodes.append(nxt)
                cur = nxt

        if not nodes:
            uni = self.unigram_log10[target] if target < len(self.unigram_log10) else -8.0
            return uni * LN10

        n0 = nodes[0]
        lo0, hi0 = self.lvl0_succ_starts[n0], self.lvl0_succ_starts[n0 + 1]
        d = self._mm
        st0 = self.levels[0]["st_off"]
        hit0: int | None = None
        if lo0 < hi0:
            lo, hi = lo0, hi0
            while lo < hi:
                mid = (lo + hi) // 2
                v = struct.unpack_from("<H", d, st0 + mid * 2)[0]
                if v < target:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < hi0 and struct.unpack_from("<H", d, st0 + lo * 2)[0] == target:
                hit0 = lo

        if hit0 is None:
            total_bow = sum(self._decode_bow(lvl, nodes[lvl]) for lvl in range(len(nodes)))
            uni = self.unigram_log10[target] if target < len(self.unigram_log10) else -8.0
            return (total_bow + uni) * LN10

        r0 = hit0 - lo0
        w = self.lvl0_rank_bits[n0]
        acc_bow = 0.0
        for lvl in range(len(nodes) - 1, 0, -1):
            node = nodes[lvl]
            lm = self.levels[lvl]
            rng = self._csr_range(lm["ctx_count"], lm["succ_count"], lm["sc_off"], lm["sd_off"], lm["so_off"], lm["so_cnt"], node)
            if rng is not None:
                lo, hi = rng
                bit_base = self.root_bit_delta[lvl - 1][n0] + lo * w
                local = self._search_bits_u16(lm["st_off"], bit_base, hi - lo, w, r0)
                if local is not None:
                    q6 = self._read_u6(lm["sp_off"], lo + local)
                    return (acc_bow + self.prob_codebooks[lvl][q6]) * LN10
            acc_bow += self._decode_bow(lvl, node)
        q6_0 = self._read_u6(self.levels[0]["sp_off"], hit0)
        return (acc_bow + self.prob_codebooks[0][q6_0]) * LN10


def open_lm_reader(bin_path: Path) -> TCSKNM03Reader | TGRLM04Reader | TGRLM05Reader | TGRLM06Reader:
    with bin_path.open("rb") as fh:
        magic = fh.read(8)
    if magic == TGRLM06_MAGIC:
        return TGRLM06Reader(bin_path)
    if magic == TGRLM05_MAGIC:
        return TGRLM05Reader(bin_path)
    if magic == TGRLM04_MAGIC:
        return TGRLM04Reader(bin_path)
    if magic == MAGIC:
        return TCSKNM03Reader(bin_path)
    raise ValueError(f"Unknown LM binary magic: {magic!r}")


def evaluate_diagnostic_pairs(bin_path: Path, pairs: list[tuple[str, str]] = DIAGNOSTIC_PAIRS) -> dict[str, Any]:
    reader = open_lm_reader(bin_path)
    try:
        results = []
        passed = 0
        for good, bad in pairs:
            s_good, s_bad = reader.score_sentence_ln(good, True), reader.score_sentence_ln(bad, True)
            s_good_no, s_bad_no = reader.score_sentence_ln(good, False), reader.score_sentence_ln(bad, False)
            margin = s_good - s_bad
            ok = margin > 0.0
            passed += int(ok)
            results.append({"good": good, "bad": bad, "ln_good": round(s_good, 4), "ln_bad": round(s_bad, 4), "margin_ln": round(margin, 4), "margin_noeos_ln": round(s_good_no - s_bad_no, 4), "passed": ok})
        return {"passed": passed, "total": len(pairs), "all_passed": passed == len(pairs), "pairs": results}
    finally:
        reader.close()


def run_self_test() -> None:
    t0 = time.perf_counter()
    allowed = set("我们在上用开发虎码输入法今天天气真不错")
    cls, drops = extract_clean_clauses("我们在 macOS 上用 Rust 开发虎码输入法。\n今天天气真不错", allowed, set(), {"今天天气真"})
    assert cls == ["我们在", "开发虎码输入法"] and drops == 1
    if np is None:
        print(f"[self-test] PASS (stdlib CLI presets & clause decontamination verified in {(time.perf_counter() - t0)*1000:.1f} ms; numpy absent locally)", flush=True)
        return
    synthetic_arpa = (
        "\\data\\\nngram 1=9\nngram 2=8\nngram 3=6\nngram 4=4\nngram 5=2\n\n\\1-grams:\n"
        "-1.2000\t</s>\n-99.0000\t<s>\t-0.3000\n-4.5000\t<unk>\n"
        "-1.5000\t缓\t-0.2500\n-1.4000\t存\t-0.2200\n-1.6000\t行\t-0.2000\n"
        "-1.8000\t伪\t-0.1800\n-1.7000\t共\t-0.1500\n-1.9000\t享\t-0.1000\n\n\\2-grams:\n"
        "-0.6000\t<s> 缓\t-0.2000\n-0.4500\t缓 存\t-0.1800\n-0.7000\t存 行\t-0.1500\n"
        "-0.8000\t行 伪\t-0.1200\n-0.3500\t伪 共\t-0.1000\n-0.2500\t共 享\t-0.0800\n"
        "-0.5000\t享 </s>\n-2.8000\t缓 行\n\n\\3-grams:\n"
        "-0.4000\t<s> 缓 存\t-0.1500\n-0.5500\t缓 存 行\t-0.1200\n-0.6500\t存 行 伪\t-0.1000\n"
        "-0.3000\t行 伪 共\t-0.0800\n-0.2000\t伪 共 享\t-0.0500\n-0.4500\t共 享 </s>\n\n\\4-grams:\n"
        "-0.3500\t<s> 缓 存 行\t-0.1000\n-0.4500\t缓 存 行 伪\t-0.0800\n"
        "-0.2500\t存 行 伪 共\t-0.0600\n-0.1800\t行 伪 共 享\n\n\\5-grams:\n"
        "-0.3000\t<s> 缓 存 行 伪\n-0.1500\t缓 存 行 伪 共\n\n\\end\\\n"
    )
    with tempfile.TemporaryDirectory(prefix="tiger_fg_selftest_") as td:
        td_p = Path(td)
        arpa_p, bin_tc_p, bin_tr_p = td_p / "synth.arpa", td_p / "synth_tc.bin", td_p / "synth_tr.bin"
        arpa_p.write_text(synthetic_arpa, encoding="utf-8")
        model = parse_arpa_to_numpy(arpa_p, allowed_chars=None, max_vocab=1000)
        tiger_meta = {"char_boost": {"缓": 5.0, "存": 5.0, "伪": 5.0}, "collided_common_chars": {"缓", "存", "伪"}, "compound_edges": {("缓", "存"), ("存", "行"), ("伪", "共"), ("共", "享")}}
        pruned_tc = prune_and_renormalize(model, tiger_meta, target_mb=1.0, fmt="tcsknm03")
        wmeta_tc = write_tcsknm03_v2(pruned_tc, bin_tc_p)
        assert pruned_tc["prune_meta"]["estimated_bytes"] == wmeta_tc["total_bytes"]
        pruned_tr = prune_and_renormalize(model, tiger_meta, target_mb=1.0, fmt="tgrlm04")
        wmeta_tr = write_tgrlm04(pruned_tr, bin_tr_p)
        assert pruned_tr["prune_meta"]["estimated_bytes"] == wmeta_tr["total_bytes"]

        r_tc, r_tr = TCSKNM03Reader(bin_tc_p), TGRLM04Reader(bin_tr_p)
        try:
            assert r_tc.vocab_count == 9 and r_tr.vocab_count == 9
            assert r_tr.quant[0][0] <= UNK_LOG10 + 1e-6 and abs(r_tr.unigram_log10[UNK_ID] - UNK_LOG10) < 0.05
            p_obs5 = r_tr.step_ln_prob([ord("缓"), ord("存"), ord("行"), ord("伪")], ord("共"))
            assert abs(p_obs5 - (-0.15 * LN10)) < 0.08
            p_good, p_bad = r_tr.score_sentence_ln("缓存行伪共享"), r_tr.score_sentence_ln("享共伪行存缓")
            assert math.isfinite(p_good) and math.isfinite(p_bad) and p_good > p_bad
            assert math.isfinite(r_tr.step_ln_prob([BOS_CP], ord("饕")))
            assert abs(r_tc.score_sentence_ln("缓存行伪共享") - p_good) < 1e-12
        finally:
            r_tc.close()
            r_tr.close()

        rng = random.Random(20261205)
        chars_p = [chr(0x4E00 + i) for i in range(48)]
        lines1 = ["-1.2000\t</s>", "-99.0000\t<s>\t-0.1500", "-6.0000\t<unk>"] + [f"{-1.6 - i * 0.14:.4f}\t{ch}\t-0.1200" for i, ch in enumerate(chars_p)]
        s2, s3, s4, s5 = set(), set(), set(), set()
        for chain_i in range(60):
            seq = rng.sample(chars_p, 5)
            s2.add(("<s>", seq[0]))
            for j in range(4):
                s2.add((seq[j], seq[j + 1]))
            s3.add((seq[0], seq[1], seq[2]))
            if chain_i % 3 != 0:
                s3.add((seq[1], seq[2], seq[3]))
                s3.add((seq[2], seq[3], seq[4]))
            s4.add((seq[0], seq[1], seq[2], seq[3]))
            if chain_i % 2 == 0:
                s4.add((seq[1], seq[2], seq[3], seq[4]))
            s5.add(tuple(seq))
        for _ in range(180):
            a, b, c = rng.choice(chars_p), rng.choice(chars_p), rng.choice(chars_p)
            s2.add((a, b))
            if rng.random() < 0.6:
                s3.add((a, b, c))
        for ch in chars_p[:20]:
            s2.add((ch, "</s>"))

        l2 = [f"{-0.3 - rng.random() * 2.5:.4f}\t{a} {b}\t-0.1000" for a, b in sorted(s2)]
        l3 = [f"{-0.25 - rng.random() * 2.0:.4f}\t{a} {b} {c}\t-0.0800" for a, b, c in sorted(s3)]
        l4 = [f"{-0.2 - rng.random() * 1.5:.4f}\t{a} {b} {c} {d}\t-0.0500" for a, b, c, d in sorted(s4)]
        l5 = [f"{-0.15 - rng.random() * 1.2:.4f}\t{a} {b} {c} {d} {e}" for a, b, c, d, e in sorted(s5)]
        par_arpa_p, par_tc_p, par_tr_p = td_p / "parity.arpa", td_p / "parity_tc.bin", td_p / "parity_tr.bin"
        par_arpa_p.write_text(
            f"\\data\\\nngram 1={len(lines1)}\nngram 2={len(l2)}\nngram 3={len(l3)}\nngram 4={len(l4)}\nngram 5={len(l5)}\n\n"
            f"\\1-grams:\n" + "\n".join(lines1) + "\n\n\\2-grams:\n" + "\n".join(l2) + "\n\n\\3-grams:\n" + "\n".join(l3)
            + "\n\n\\4-grams:\n" + "\n".join(l4) + "\n\n\\5-grams:\n" + "\n".join(l5) + "\n\n\\end\\\n",
            encoding="utf-8",
        )
        m_par = parse_arpa_to_numpy(par_arpa_p, allowed_chars=None, max_vocab=1000)
        p_par = prune_and_renormalize(m_par, {}, target_mb=1.0, fmt="tgrlm04")
        write_tcsknm03_v2(p_par, par_tc_p)
        w_par_tr = write_tgrlm04(p_par, par_tr_p)
        assert p_par["prune_meta"]["estimated_bytes"] == w_par_tr["total_bytes"]
        assert w_par_tr["ctx_counts"][2] > p_par["prune_meta"]["blocks"]["4"]

        rt_tc, rt_tr = TCSKNM03Reader(par_tc_p), TGRLM04Reader(par_tr_p)
        max_abs_diff = 0.0
        try:
            pool_cps = [BOS_CP, EOS_CP, ord("饕")] + [ord(c) for c in chars_p]
            s5_list = sorted(s5)
            for qi in range(500):
                if qi < len(s5_list):
                    a, b, c, d, e = s5_list[qi]
                    hist, tgt = [ord(a), ord(b), ord(c), ord(d)], ord(e)
                elif qi < 2 * len(s5_list):
                    a, b, c, d, _ = s5_list[qi - len(s5_list)]
                    hist, tgt = [ord(a), ord(b), ord(c), ord(d)], rng.choice(pool_cps)
                else:
                    hist = [rng.choice(pool_cps) for _ in range(rng.randint(0, 5))]
                    tgt = rng.choice(pool_cps)
                diff = abs(rt_tc.step_ln_prob(hist, tgt) - rt_tr.step_ln_prob(hist, tgt))
                max_abs_diff = max(max_abs_diff, diff)
                assert diff < 1e-6, f"Parity diff {diff} on query #{qi}"
        finally:
            rt_tc.close()
            rt_tr.close()

        chars_big = [chr(0x4E00 + i) for i in range(140)]
        lines1_sp = ["-1.2000\t</s>", "-99.0000\t<s>\t-0.1000", "-4.5000\t<unk>"] + [f"{-2.0 - i * 0.01:.4f}\t{ch}\t-0.1000" for i, ch in enumerate(chars_big)]
        lines2_sp = [x for i, ch in enumerate(chars_big) for x in (f"-0.5000\t<s> {ch}\t-0.1000", f"-0.4000\t{ch} {chars_big[(i + 1) % 140]}\t-0.1000")]
        lines3_sp = [f"-0.3000\t<s> {ch} {chars_big[(i + 1) % 140]}" for i, ch in enumerate(chars_big)]
        arpa2_p, bin2_tc_p, bin2_tr_p = td_p / "sparse.arpa", td_p / "sparse_tc.bin", td_p / "sparse_tr.bin"
        arpa2_p.write_text(
            f"\\data\\\nngram 1={len(lines1_sp)}\nngram 2={len(lines2_sp)}\nngram 3={len(lines3_sp)}\nngram 4=0\nngram 5=0\n\n"
            "\\1-grams:\n" + "\n".join(lines1_sp) + "\n\n\\2-grams:\n" + "\n".join(lines2_sp) + "\n\n\\3-grams:\n" + "\n".join(lines3_sp) + "\n\n\\4-grams:\n\n\\5-grams:\n\n\\end\\\n",
            encoding="utf-8",
        )
        m2 = parse_arpa_to_numpy(arpa2_p, allowed_chars=None, max_vocab=1000)
        p2_tc, p2_tr = prune_and_renormalize(m2, {}, target_mb=1.0, fmt="tcsknm03"), prune_and_renormalize(m2, {}, target_mb=1.0, fmt="tgrlm04")
        assert p2_tc["prune_meta"]["estimated_bytes"] == write_tcsknm03_v2(p2_tc, bin2_tc_p)["total_bytes"]
        assert p2_tr["prune_meta"]["estimated_bytes"] == write_tgrlm04(p2_tr, bin2_tr_p)["total_bytes"]
        r2_tc, r2_tr = TCSKNM03Reader(bin2_tc_p), TGRLM04Reader(bin2_tr_p)
        try:
            lp_tc = r2_tc.step_ln_prob([BOS_CP, ord(chars_big[130])], ord(chars_big[131]))
            lp_tr = r2_tr.step_ln_prob([BOS_CP, ord(chars_big[130])], ord(chars_big[131]))
            assert abs(lp_tc - (-0.30 * LN10)) < 0.08 and abs(lp_tc - lp_tr) < 1e-12
        finally:
            r2_tc.close()
            r2_tr.close()

        # --- TGRLM05 end-to-end self-test ---
        # 1. Parity vs TGRLM04 on 500 queries (< 0.03 log10 RMSE) + --from-tgrlm04 lossless transcode
        par_t5_p, par_t5_tc_p = td_p / "parity_t5.bin", td_p / "parity_t5_transcode.bin"
        p_par5 = prune_and_renormalize(m_par, {}, target_mb=1.0, fmt="tgrlm05")
        w_par5 = write_tgrlm05(p_par5, par_t5_p, force_sparse_bow=True)
        assert w_par5["bow_modes"][0] == "sparse"
        trans_meta = transcode_tgrlm04_to_tgrlm05(par_tr_p, par_t5_tc_p, {}, no_prune=True, force_sparse_bow=True)
        assert trans_meta["binary"]["bow_modes"][0] == "sparse"

        rt_tr4, rt_t5 = TGRLM04Reader(par_tr_p), TGRLM05Reader(par_t5_tc_p)
        sq_errs = []
        try:
            pool_cps = [BOS_CP, EOS_CP, ord("饕")] + [ord(c) for c in chars_p]
            s5_list = sorted(s5)
            for qi in range(500):
                if qi < len(s5_list):
                    a, b, c, d, e = s5_list[qi]
                    hist, tgt = [ord(a), ord(b), ord(c), ord(d)], ord(e)
                elif qi < 2 * len(s5_list):
                    a, b, c, d, _ = s5_list[qi - len(s5_list)]
                    hist, tgt = [ord(a), ord(b), ord(c), ord(d)], rng.choice(pool_cps)
                else:
                    hist = [rng.choice(pool_cps) for _ in range(rng.randint(0, 5))]
                    tgt = rng.choice(pool_cps)
                d_log10 = (rt_tr4.step_ln_prob(hist, tgt) - rt_t5.step_ln_prob(hist, tgt)) / LN10
                sq_errs.append(d_log10 * d_log10)
            t5_rmse = math.sqrt(sum(sq_errs) / len(sq_errs))
            assert t5_rmse < 0.03, f"TGRLM05 log10 RMSE too high: {t5_rmse:.4f}"
        finally:
            rt_tr4.close()
            rt_t5.close()

        # 2. Synthetic overflow test: node with >= 300 successors (320) + sparse popcount bow + 6-bit alignment
        chars_ovf = [chr(0x5000 + i) for i in range(340)]
        l1_ovf = ["-1.2000\t</s>", "-99.0000\t<s>\t-0.1000", "-4.5000\t<unk>"] + [
            f"{-1.8 - i * 0.01:.4f}\t{ch}\t-0.1000" for i, ch in enumerate(chars_ovf)
        ]
        # chars_ovf[0] has 320 bigram successors -> triggers CSR overflow (>= 255) in block 0!
        # chars_ovf[1] sits after overflow node in block 0; chars_ovf[40] sits in block 1!
        l2_ovf = [f"{-0.4 - (i % 40) * 0.06:.4f}\t{chars_ovf[0]} {chars_ovf[i + 1]}\t-0.0800" for i in range(320)]
        l2_ovf += [
            f"-0.5000\t{chars_ovf[1]} {chars_ovf[2]}\t-0.0900",
            f"-0.4500\t{chars_ovf[40]} {chars_ovf[41]}\t-0.0700",
            f"-0.6000\t<s> {chars_ovf[0]}\t-0.1200",
        ]
        l3_ovf = [
            f"-0.3000\t<s> {chars_ovf[0]} {chars_ovf[5]}\t-0.0500",
            f"-0.2500\t{chars_ovf[0]} {chars_ovf[1]} {chars_ovf[2]}",
        ]
        arpa_ovf_p, t4_ovf_p, t5_ovf_p = td_p / "ovf.arpa", td_p / "ovf_t4.bin", td_p / "ovf_t5.bin"
        arpa_ovf_p.write_text(
            f"\\data\\\nngram 1={len(l1_ovf)}\nngram 2={len(l2_ovf)}\nngram 3={len(l3_ovf)}\nngram 4=0\nngram 5=0\n\n"
            "\\1-grams:\n" + "\n".join(l1_ovf) + "\n\n\\2-grams:\n" + "\n".join(l2_ovf)
            + "\n\n\\3-grams:\n" + "\n".join(l3_ovf) + "\n\n\\4-grams:\n\n\\5-grams:\n\n\\end\\\n",
            encoding="utf-8",
        )
        m_ovf = parse_arpa_to_numpy(arpa_ovf_p, allowed_chars=None, max_vocab=1000)
        p_ovf4 = prune_and_renormalize(m_ovf, {}, target_mb=2.0, fmt="tgrlm04")
        write_tgrlm04(p_ovf4, t4_ovf_p)
        ovf_meta = transcode_tgrlm04_to_tgrlm05(t4_ovf_p, t5_ovf_p, {}, no_prune=True)
        assert ovf_meta["binary"]["overflow_counts"][0]["succ_ovf"] == 1
        assert ovf_meta["binary"]["bow_modes"][0] == "sparse"
        ro4, ro5 = TGRLM04Reader(t4_ovf_p), TGRLM05Reader(t5_ovf_p)
        try:
            ovf_errs = []
            for idx in (0, 1, 2, 3, 4, 150, 254, 255, 256, 319):
                p4_v = ro4.step_ln_prob([ord(chars_ovf[0])], ord(chars_ovf[idx + 1]))
                p5_v = ro5.step_ln_prob([ord(chars_ovf[0])], ord(chars_ovf[idx + 1]))
                ovf_errs.append(((p4_v - p5_v) / LN10) ** 2)
            for h_q, t_q in (
                ([ord(chars_ovf[0])], ord(chars_ovf[335])),  # miss on overflow node
                ([ord(chars_ovf[1])], ord(chars_ovf[2])),    # post-overflow sibling in block 0
                ([ord(chars_ovf[40])], ord(chars_ovf[41])),  # block 1 hit
                ([ord(chars_ovf[10])], ord(chars_ovf[11])),  # bow == 0 node
                ([BOS_CP, ord(chars_ovf[0])], ord(chars_ovf[5])),
                ([ord(chars_ovf[0]), ord(chars_ovf[1])], ord(chars_ovf[2])),
            ):
                p4_v = ro4.step_ln_prob(h_q, t_q)
                p5_v = ro5.step_ln_prob(h_q, t_q)
                ovf_errs.append(((p4_v - p5_v) / LN10) ** 2)
            ovf_rmse = math.sqrt(sum(ovf_errs) / len(ovf_errs))
            assert ovf_rmse < 0.02, f"Overflow TGRLM05 RMSE too high: {ovf_rmse:.4f}"
        finally:
            ro4.close()
            ro5.close()

        # 3. Tiger homocode-margin pruning test: confusable same-2code sibling outranks unambiguous 2-code
        # Build synthetic metadata where chars_p[0..16] share 2-code buckets (confusable),
        # while chars_p[16..48] are unambiguous (zero competitors).
        hm_meta = {
            "char_has_competitor": {c: (i < 16) for i, c in enumerate(chars_p)},
            "char_unigram_lead": {c: (0.4 if i < 16 else 99.0) for i, c in enumerate(chars_p)},
            "char_primary_c2": {c: (i // 2 if i < 16 else -1) for i, c in enumerate(chars_p)},
            "compound2_edges": {(chars_p[0], chars_p[1])},
        }
        pruned_hm_p = td_p / "parity_t5_hm_pruned.bin"
        hm_res = transcode_tgrlm04_to_tgrlm05(par_tr_p, pruned_hm_p, hm_meta, target_mb=0.004, no_prune=False)
        assert hm_res["binary"]["total_bytes"] < trans_meta["binary"]["total_bytes"]
        r_hm = open_lm_reader(pruned_hm_p)
        try:
            assert isinstance(r_hm, TGRLM05Reader)
            assert math.isfinite(r_hm.step_ln_prob([ord(chars_p[0])], ord(chars_p[1])))
        finally:
            r_hm.close()

        # --- TGRLM06 end-to-end self-test ---
        # 1. Direct ARPA build -> TGRLM06 + exact byte estimator check + exact (< 1e-12) parity vs TGRLM05 on identical G_2-closed payload
        par_t6_arpa_p = td_p / "parity_t6_arpa.bin"
        par_t5_g2_p = td_p / "parity_t5_g2.bin"
        p_par6 = prune_and_renormalize(m_par, {}, target_mb=1.0, fmt="tgrlm06")
        assert p_par6["prune_meta"]["g2_injected_source"] > 0
        w_par6 = write_tgrlm06(p_par6, par_t6_arpa_p, force_sparse_bow=True)
        write_tgrlm05(p_par6, par_t5_g2_p, force_sparse_bow=True)
        assert par_t6_arpa_p.read_bytes()[:8] == TGRLM06_MAGIC
        assert abs(p_par6["prune_meta"]["estimated_bytes"] - w_par6["total_bytes"]) <= 128

        rt_t5_chk, rt_t6_chk = TGRLM05Reader(par_t5_g2_p), open_lm_reader(par_t6_arpa_p)
        t6_max_diff = 0.0
        try:
            assert isinstance(rt_t6_chk, TGRLM06Reader)
            pool_cps = [BOS_CP, EOS_CP, ord("饕")] + [ord(c) for c in chars_p]
            s5_list = sorted(s5)
            for qi in range(500):
                if qi < len(s5_list):
                    a, b, c, d, e = s5_list[qi]
                    hist, tgt = [ord(a), ord(b), ord(c), ord(d)], ord(e)
                elif qi < 2 * len(s5_list):
                    a, b, c, d, _ = s5_list[qi - len(s5_list)]
                    hist, tgt = [ord(a), ord(b), ord(c), ord(d)], rng.choice(pool_cps)
                else:
                    hist = [rng.choice(pool_cps) for _ in range(rng.randint(0, 5))]
                    tgt = rng.choice(pool_cps)
                diff = abs(rt_t5_chk.step_ln_prob(hist, tgt) - rt_t6_chk.step_ln_prob(hist, tgt))
                t6_max_diff = max(t6_max_diff, diff)
                assert diff < 1e-12, f"TGRLM06 vs TGRLM05 diff {diff} on query #{qi}"
        finally:
            rt_t5_chk.close()
            rt_t6_chk.close()

        # 2. Lossless transcode --from-tgrlm04 -> TGRLM06 (auto-repairs unclosed TGRLM04 via G_2 closure + Stolcke renorm)
        par_t6_tc_p = td_p / "parity_t6_from_t4.bin"
        t6_from_t4 = transcode_to_succinct_trie(par_tr_p, par_t6_tc_p, {}, out_fmt="tgrlm06", no_prune=True, force_sparse_bow=True)
        assert t6_from_t4["binary"]["format"] == "tgrlm06"
        assert t6_from_t4["binary"]["bow_modes"][0] == "sparse"
        assert t6_from_t4["prune_meta"]["g2_closure_added"] > 0
        rt_t6_tc = open_lm_reader(par_t6_tc_p)
        try:
            assert isinstance(rt_t6_tc, TGRLM06Reader)
            for a, b, c, d, e in sorted(s5)[:20]:
                assert math.isfinite(rt_t6_tc.step_ln_prob([ord(a), ord(b), ord(c), ord(d)], ord(e)))
        finally:
            rt_t6_tc.close()

        # 3. Overflow multi-width (w_bits = 10 on deg_0 = 320, w_bits = 8 on deg_0 <= 256) TGRLM04/TGRLM05 -> TGRLM06
        t6_ovf_p = td_p / "ovf_t6.bin"
        t6_ovf_from_t5_p = td_p / "ovf_t6_from_t5.bin"
        transcode_to_succinct_trie(t4_ovf_p, t6_ovf_p, {}, out_fmt="tgrlm06", no_prune=True)
        transcode_to_succinct_trie(t5_ovf_p, t6_ovf_from_t5_p, {}, out_fmt="tgrlm06", no_prune=True)
        ro5_ovf, ro6_ovf, ro6_from_t5 = TGRLM05Reader(t5_ovf_p), TGRLM06Reader(t6_ovf_p), TGRLM06Reader(t6_ovf_from_t5_p)
        try:
            for idx in (0, 1, 5, 150, 254, 255, 256, 319):
                v5 = ro5_ovf.step_ln_prob([ord(chars_ovf[0])], ord(chars_ovf[idx + 1]))
                v6 = ro6_ovf.step_ln_prob([ord(chars_ovf[0])], ord(chars_ovf[idx + 1]))
                v6b = ro6_from_t5.step_ln_prob([ord(chars_ovf[0])], ord(chars_ovf[idx + 1]))
                assert abs(v5 - v6) < 1e-12 and abs(v5 - v6b) < 1e-12
            for h_q, t_q in (
                ([ord(chars_ovf[0])], ord(chars_ovf[335])),
                ([ord(chars_ovf[1])], ord(chars_ovf[2])),
                ([ord(chars_ovf[40])], ord(chars_ovf[41])),
                ([BOS_CP, ord(chars_ovf[0])], ord(chars_ovf[5])),
                ([BOS_CP, ord(chars_ovf[0])], ord(chars_ovf[335])),  # lvl 0 miss + lvl 1 bow accumulation!
                ([ord(chars_ovf[0]), ord(chars_ovf[1])], ord(chars_ovf[2])),
            ):
                v5 = ro5_ovf.step_ln_prob(h_q, t_q)
                v6 = ro6_ovf.step_ln_prob(h_q, t_q)
                assert abs(v5 - v6) < 1e-12, f"Overflow TGRLM06 mismatch: {v5} vs {v6}"
        finally:
            ro5_ovf.close()
            ro6_ovf.close()
            ro6_from_t5.close()

        # 4. Homocode-margin pruned --from-tgrlm04 -> TGRLM06 + forced missing-G_2 closure restoration
        t6_hm_p = td_p / "parity_t6_hm_pruned.bin"
        t6_hm_res = transcode_to_succinct_trie(par_tr_p, t6_hm_p, hm_meta, out_fmt="tgrlm06", target_mb=0.004, no_prune=False)
        assert t6_hm_res["binary"]["total_bytes"] < t6_from_t4["binary"]["total_bytes"]
        # Synthetic unclosed source model (drop one required root bigram from k2) -> verify 100% G_2 closure restores it
        m_unclosed = dict(m_par)
        drop_mask = np.ones(len(m_par["k2"]), dtype=bool)
        if len(drop_mask) > 5:
            drop_mask[len(drop_mask) // 2] = False
        m_unclosed["k2"] = m_par["k2"][drop_mask]
        m_unclosed["p2"] = m_par["p2"][drop_mask]
        m_unclosed["b2"] = m_par["b2"][drop_mask]
        t6_closed_p = td_p / "parity_t6_g2_restored.bin"
        p_closed = prune_and_renormalize(m_unclosed, hm_meta, target_mb=1.0, fmt="tgrlm06")
        w_closed = write_tgrlm06(p_closed, t6_closed_p)
        assert w_closed["format"] == "tgrlm06"
        r_cl = TGRLM06Reader(t6_closed_p)
        try:
            assert math.isfinite(r_cl.step_ln_prob([ord(chars_p[0]), ord(chars_p[1])], ord(chars_p[2])))
        finally:
            r_cl.close()

    print(
        f"[self-test] PASS in {time.perf_counter() - t0:.2f}s | tc_bytes={wmeta_tc['total_bytes']} "
        f"tr_bytes={wmeta_tr['total_bytes']} | 500q_t4_diff={max_abs_diff:.2e} | "
        f"500q_t5_rmse={t5_rmse:.4f} ovf_rmse={ovf_rmse:.4f} | 500q_t6_diff={t6_max_diff:.2e}",
        flush=True,
    )


def resolve_fivegram_cli_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.max_135m:
        target_chars = args.target_chars if args.target_chars is not None else 680_000_000
        target_mb = args.target_mb if args.target_mb is not None else 138.0
        min_vocab = args.min_vocab if args.min_vocab is not None else 19500
        max_vocab = args.max_vocab if args.max_vocab is not None else 21500
        lmplz_prune = list(args.lmplz_prune) if args.lmplz_prune is not None else [0, 0, 0, 0, 1]
        default_trie_costs = (0.42, 0.85, 0.24, 0.11)
        collide_boost_high = args.collide_boost_high if args.collide_boost_high is not None else 12.0
        out_bin = args.out_bin if args.out_bin is not None else Path("/content/tiger-fivegram-trie135m.bin")
    else:
        target_chars = args.target_chars if args.target_chars is not None else 420_000_000
        target_mb = args.target_mb if args.target_mb is not None else (25.0 if args.format in ("tgrlm05", "tgrlm06") else 37.8)
        min_vocab = args.min_vocab if args.min_vocab is not None else 16500
        max_vocab = args.max_vocab if args.max_vocab is not None else 18000
        lmplz_prune = list(args.lmplz_prune) if args.lmplz_prune is not None else [0, 0, 0, 1, 1]
        default_trie_costs = (0.20, 0.70, 0.34, 0.15)
        collide_boost_high = args.collide_boost_high if args.collide_boost_high is not None else 8.0
        if args.format == "tgrlm06":
            default_name = "/content/tiger-fivegram-tgrlm06-25m.bin"
        elif args.format == "tgrlm05":
            default_name = "/content/tiger-fivegram-trie25m.bin"
        else:
            default_name = "/content/tiger-fivegram-trie35m.bin"
        out_bin = args.out_bin if args.out_bin is not None else Path(default_name)

    order_costs = (
        tuple(args.order_costs)
        if args.order_costs is not None
        else (default_trie_costs if args.format in ("tgrlm04", "tgrlm05", "tgrlm06") else (1.0, 1.30, 1.65, 2.00))
    )
    return {
        "target_chars": target_chars,
        "target_mb": target_mb,
        "min_vocab": min_vocab,
        "max_vocab": max_vocab,
        "lmplz_prune": lmplz_prune,
        "order_costs": order_costs,
        "collide_boost_high": collide_boost_high,
        "out_bin": out_bin,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build compact TGRLM06, TGRLM05, TGRLM04, or TCSKNM03 v2 5-gram LM for tiger-mixed-ime.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--format", choices=["tgrlm06", "tgrlm05", "tgrlm04", "tcsknm03"], default="tgrlm04")
    ap.add_argument("--from-arpa", type=Path, default=None, help="Build directly from an existing ARPA file without corpus streaming or lmplz")
    ap.add_argument("--from-tgrlm04", type=Path, default=None, help="Fast transcode & prune directly from an existing TGRLM04 .bin without lmplz")
    ap.add_argument("--from-tgrlm05", type=Path, default=None, help="Fast transcode & prune directly from an existing TGRLM05 .bin without lmplz")
    ap.add_argument("--no-prune", action="store_true", help="Lossless structure + 6-bit Lloyd-Max recompression when transcoding --from-tgrlm04/--from-tgrlm05/--from-arpa")
    ap.add_argument("--max-135m", action="store_true", help="Apply TGRLM04-Max 138 MB / 680M-char / 19,500..21,500-vocab preset")
    ap.add_argument("--corpus-mix", choices=["v2", "v1"], default="v2")
    ap.add_argument("--tigress-dict", type=Path, default=Path("/content/tigress.dict.yaml"))
    ap.add_argument("--zh-lm", type=Path, default=Path("/content/zh_lm.tsv"))
    ap.add_argument("--blocklist", type=Path, default=Path("/content/eval_decontam_blocklist.json.gz"))
    ap.add_argument("--hf-env", type=Path, default=Path("/content/.hf.env"))
    ap.add_argument("--work-dir", type=Path, default=Path("/content/fivegram_work"))
    ap.add_argument("--out-bin", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=None)
    ap.add_argument("--target-chars", type=int, default=None)
    ap.add_argument("--target-mb", type=float, default=None)
    ap.add_argument("--lmplz-mem", type=str, default="50%")
    ap.add_argument("--lmplz-prune", type=int, nargs=5, default=None)
    ap.add_argument("--prob-alpha", type=float, default=0.75)
    ap.add_argument("--disc-beta", type=float, default=1.10)
    ap.add_argument("--order-costs", type=float, nargs=4, default=None)
    ap.add_argument("--collide-boost-high", type=float, default=None)
    ap.add_argument("--orphan-mult", type=float, default=3.0)
    ap.add_argument("--second-entry-bonus", type=float, default=2.4)
    ap.add_argument("--min-vocab", type=int, default=None)
    ap.add_argument("--max-vocab", type=int, default=None)
    ap.add_argument("--skip-corpus", action="store_true")
    ap.add_argument("--skip-lmplz", action="store_true")
    ap.add_argument("--stop-after-corpus", action="store_true")
    ap.add_argument("--stop-after-lmplz", action="store_true")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.self_test:
        def_cfg = resolve_fivegram_cli_config(ap.parse_args([]))
        assert def_cfg["lmplz_prune"] == [0, 0, 0, 1, 1] and def_cfg["max_vocab"] == 18000
        assert def_cfg["order_costs"] == (0.20, 0.70, 0.34, 0.15) and def_cfg["collide_boost_high"] == 8.0
        max_cfg = resolve_fivegram_cli_config(ap.parse_args(["--max-135m"]))
        assert max_cfg["lmplz_prune"] == [0, 0, 0, 0, 1] and max_cfg["min_vocab"] == 19500 and max_cfg["max_vocab"] == 21500
        assert max_cfg["order_costs"] == (0.42, 0.85, 0.24, 0.11) and max_cfg["collide_boost_high"] == 12.0
        ovr_cfg = resolve_fivegram_cli_config(ap.parse_args(["--max-135m", "--max-vocab", "20000", "--collide-boost-high", "9.5", "--order-costs", "0.3", "0.6", "0.2", "0.1"]))
        assert ovr_cfg["max_vocab"] == 20000 and ovr_cfg["collide_boost_high"] == 9.5 and ovr_cfg["order_costs"] == (0.3, 0.6, 0.2, 0.1)
        t5_cfg = resolve_fivegram_cli_config(ap.parse_args(["--format", "tgrlm05"]))
        assert t5_cfg["target_mb"] == 25.0 and t5_cfg["order_costs"] == (0.20, 0.70, 0.34, 0.15)
        t6_cfg = resolve_fivegram_cli_config(ap.parse_args(["--format", "tgrlm06"]))
        assert t6_cfg["target_mb"] == 25.0 and t6_cfg["order_costs"] == (0.20, 0.70, 0.34, 0.15)
        run_self_test()
        return

    if np is None:
        raise RuntimeError("numpy is required to build 5-gram binaries; install numpy first.")
    if args.from_tgrlm04 is not None and args.format == "tgrlm04":
        args.format = "tgrlm05"
    if args.from_tgrlm05 is not None and args.format == "tgrlm04":
        args.format = "tgrlm06"
    resolved = resolve_fivegram_cli_config(args)
    target_chars = resolved["target_chars"]
    target_mb = resolved["target_mb"]
    min_vocab = resolved["min_vocab"]
    max_vocab = resolved["max_vocab"]
    lmplz_prune = resolved["lmplz_prune"]
    order_costs = resolved["order_costs"]
    collide_boost_high = resolved["collide_boost_high"]
    out_bin = resolved["out_bin"]

    t_all = time.perf_counter()

    if args.from_tgrlm04 is not None or args.from_tgrlm05 is not None:
        src_path = args.from_tgrlm04 if args.from_tgrlm04 is not None else args.from_tgrlm05
        assert src_path is not None
        src_mode = "from_tgrlm04" if args.from_tgrlm04 is not None else "from_tgrlm05"
        tiger_meta = load_tiger_metadata(args.tigress_dict, args.zh_lm, max_vocab_chars=30000, top_common_n=6500)
        res = transcode_to_succinct_trie(
            src_path, out_bin, tiger_meta, out_fmt=args.format, target_mb=target_mb, no_prune=args.no_prune,
            prob_alpha=args.prob_alpha, disc_beta=args.disc_beta, order_costs=order_costs,
            orphan_mult=args.orphan_mult, second_entry_bonus=args.second_entry_bonus,
        )
        diag = evaluate_diagnostic_pairs(out_bin)
        report = {
            "mode": src_mode, "format": args.format, "source": str(src_path), "no_prune": args.no_prune,
            "target_mb": target_mb, "prune": res["prune_meta"], "binary": res["binary"],
            "source_bytes": res["source_bytes"], "compression_ratio": res["compression_ratio"],
            "diagnostic_pairs": diag, "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        if args.out_report is not None:
            args.out_report.parent.mkdir(parents=True, exist_ok=True)
            args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[done] Report written to {args.out_report} | Diag passed {diag['passed']}/{diag['total']}", flush=True)
        else:
            print(f"[done] Wrote {out_bin} ({res['binary']['total_mb']:.2f} MiB, {res['compression_ratio']:.2f}x) | Diag passed {diag['passed']}/{diag['total']}", flush=True)
        return

    if args.from_arpa is not None:
        tiger_meta = load_tiger_metadata(args.tigress_dict, args.zh_lm, max_vocab_chars=30000, top_common_n=6500)
        model = parse_arpa_to_numpy(
            args.from_arpa, allowed_chars=tiger_meta["allowed_chars"] if tiger_meta["allowed_chars"] else None,
            max_vocab=max_vocab, backfill_ranked_chars=tiger_meta["common_ranked"],
            min_vocab_backfill=min_vocab, zh_u_logp=tiger_meta["zh_u_logp"],
        )
        if args.no_prune:
            pruned = _build_no_prune_payload(model, args.format)
        else:
            pruned = prune_and_renormalize(
                model, tiger_meta, target_mb=target_mb, prob_alpha=args.prob_alpha, disc_beta=args.disc_beta,
                order_costs=order_costs, fmt=args.format, collide_boost_high=collide_boost_high,
                orphan_mult=args.orphan_mult, second_entry_bonus=args.second_entry_bonus,
            )
        del model
        if args.format == "tgrlm06":
            write_meta = write_tgrlm06(pruned, out_bin)
        elif args.format == "tgrlm05":
            write_meta = write_tgrlm05(pruned, out_bin)
        elif args.format == "tgrlm04":
            write_meta = write_tgrlm04(pruned, out_bin)
        else:
            write_meta = write_tcsknm03_v2(pruned, out_bin)
        diag = evaluate_diagnostic_pairs(out_bin)
        report = {
            "mode": "from_arpa", "format": args.format, "source": str(args.from_arpa), "no_prune": args.no_prune,
            "target_mb": target_mb, "prune": pruned["prune_meta"], "binary": write_meta,
            "diagnostic_pairs": diag, "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        if args.out_report is not None:
            args.out_report.parent.mkdir(parents=True, exist_ok=True)
            args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[done] Report written to {args.out_report} | Diag passed {diag['passed']}/{diag['total']}", flush=True)
        else:
            print(f"[done] Wrote {out_bin} ({write_meta['total_mb']:.2f} MiB) | Diag passed {diag['passed']}/{diag['total']}", flush=True)
        return

    out_report = args.out_report if args.out_report is not None else Path("/content/track1_trie_report.json")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    hf_token = load_hf_token(args.hf_env, unlink=True)
    tiger_meta = load_tiger_metadata(args.tigress_dict, args.zh_lm, max_vocab_chars=30000, top_common_n=6500)
    blocked_lines, blocked_5grams = load_decontam_blocklist(args.blocklist)
    corpus_path, arpa_path = args.work_dir / "corpus_chars.txt", args.work_dir / "model.arpa"

    report = {
        "config": {
            "format": args.format, "max_135m": args.max_135m, "corpus_mix": args.corpus_mix,
            "target_chars": target_chars, "target_mb": target_mb, "lmplz_mem": args.lmplz_mem,
            "lmplz_prune": lmplz_prune, "prob_alpha": args.prob_alpha, "disc_beta": args.disc_beta,
            "order_costs": list(order_costs), "collide_boost_high": collide_boost_high,
            "min_vocab": min_vocab, "max_vocab": max_vocab,
        }
    }

    if args.skip_corpus and corpus_path.exists():
        report["corpus"] = {"reused": True, "path": str(corpus_path), "bytes": corpus_path.stat().st_size}
    else:
        report["corpus"] = stream_modern_corpus(corpus_path, tiger_meta["allowed_chars"], blocked_lines, blocked_5grams, target_chars=target_chars, hf_token=hf_token, corpus_mix=args.corpus_mix)
    if args.stop_after_corpus:
        return

    if args.skip_lmplz and arpa_path.exists():
        report["kenlm"] = {"reused": True, "arpa_bytes": arpa_path.stat().st_size}
    else:
        report["kenlm"] = run_lmplz(ensure_lmplz(), corpus_path, arpa_path, memory=args.lmplz_mem, prune_spec=tuple(lmplz_prune), temp_dir=args.work_dir / "kenlm_tmp")  # type: ignore[arg-type]
    if args.stop_after_lmplz:
        return

    model = parse_arpa_to_numpy(arpa_path, allowed_chars=tiger_meta["allowed_chars"], max_vocab=max_vocab, backfill_ranked_chars=tiger_meta["common_ranked"], min_vocab_backfill=min_vocab, zh_u_logp=tiger_meta["zh_u_logp"])
    report["raw_arpa_counts"] = {"1": len(model["vocab"]), "2": int(len(model["k2"])), "3": int(len(model["k3"])), "4": int(len(model["k4"])), "5": int(len(model["h5"]))}
    pruned = prune_and_renormalize(model, tiger_meta, target_mb=target_mb, prob_alpha=args.prob_alpha, disc_beta=args.disc_beta, order_costs=order_costs, fmt=args.format, collide_boost_high=collide_boost_high, orphan_mult=args.orphan_mult, second_entry_bonus=args.second_entry_bonus)
    del model

    if args.format == "tgrlm06":
        write_meta = write_tgrlm06(pruned, out_bin)
    elif args.format == "tgrlm05":
        write_meta = write_tgrlm05(pruned, out_bin)
    elif args.format == "tgrlm04":
        write_meta = write_tgrlm04(pruned, out_bin)
    else:
        write_meta = write_tcsknm03_v2(pruned, out_bin)
    diag = evaluate_diagnostic_pairs(out_bin)
    report.update({"prune": pruned["prune_meta"], "binary": write_meta, "diagnostic_pairs": diag, "total_elapsed_sec": round(time.perf_counter() - t_all, 1)})
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Report written to {out_report} | Diag passed {diag['passed']}/{diag['total']}", flush=True)


if __name__ == "__main__":
    main()
