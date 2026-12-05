#!/usr/bin/env python3
"""Build a compact (~25-39 MB) 2025-2026 modern Chinese 5-gram LM in native
`TGRLM04` (Reverse-History Context Trie) or `TCSKNM03` v2 (`8-bit`, `qbytes=1`)
format for `tiger-mixed-ime`.

Pipeline stages (designed to run on Google Colab `VARIANT_CPU` + `SHAPE_HIGHMEM`):
  1. Load allowed CJK character set & Tiger 2-code collision map from
     `data/tigress.dict.yaml` + `data/zh_lm.tsv`, plus strict evaluation
     decontamination blocklist (`eval_decontam_blocklist.json.gz`).
  2. Stream ~300M-450M clean, decontaminated CJK characters across modern
     general prose, CS/systems/domain prose, and conversational Chinese corpora.
  3. Train a 5-gram Modified Kneser-Ney ARPA model via KenLM `lmplz -o 5`.
  4. Apply Tiger 2-code-collision-weighted Stolcke entropy pruning with
     topological prefix closure + exact bottom-up Stolcke backoff
     renormalization, binary-searching the threshold to hit the target byte budget.
  5. Compile `TGRLM04` (reverse-history context trie with mandatory suffix closure)
     or `TCSKNM03` v2 (`qbytes=1`, `index_stride=64`, 256 buckets/order)
     and verify round-trip loading + diagnostic pair log-prob margins.

Local usage (synthetic <1s round-trip + parity check ONLY):
    python3 tools/colab_build_fivegram.py --self-test
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import mmap
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# ---------------------------------------------------------------------------
# TCSKNM03 v2 Format Constants (matches `crates/tiger-core/src/fivegram.rs`)
# ---------------------------------------------------------------------------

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

# TGRLM04 Reverse-History Context Trie Format Constants
TGRLM04_MAGIC = b"TGRLM04\x00"
TGRLM04_VERSION = 1
TGRLM04_HEADER_SIZE = 384
TGRLM04_LEVEL_DESC_OFFSET = 168
TGRLM04_LEVEL_DESC_BYTES = 40

EOS_TOKEN = "</s>"
BOS_TOKEN = "<s>"
UNK_TOKEN = "<unk>"
EOS_ID = 0
BOS_ID = 1
UNK_ID = 2
UNK_LOG10 = -10.2

BOS_CP = 0x02
EOS_CP = 0x03

# Diagnostic pairs for post-build sanity checking (never trained/hardcoded).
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

# General CS / systems / modern AI vocabulary lexicon whose internal character
# transitions receive pruning-retention priority alongside `zh_lm.tsv` `W` words.
CURATED_TECH_COMPOUNDS: tuple[str, ...] = (
    "分布式", "微服务", "并发", "异步", "协程", "线程", "进程", "锁粒度", "自旋锁",
    "互斥锁", "读写锁", "死锁", "乐观锁", "悲观锁", "原子操作", "内存屏障", "指令重排",
    "缓存行", "伪共享", "局部性", "多核", "吞吐量", "延迟", "尾延迟", "背压", "熔断",
    "降级", "限流", "级联", "雪崩", "拖垮", "幂等", "幂等性", "重试", "超时", "兜底",
    "分片", "副本", "共识", "一致性", "最终一致性", "事务", "隔离级别", "索引", "覆盖索引",
    "索引覆盖", "联合索引", "聚簇索引", "回表", "全表扫描", "执行计划", "查询优化", "慢查询",
    "消息队列", "消费组", "积压", "死信队列", "负载均衡", "反向代理", "网关", "服务发现",
    "容器", "镜像", "编排", "集群", "节点", "调度器", "内核", "系统调用", "零拷贝",
    "虚拟内存", "页表", "缺页", "垃圾回收", "引用计数", "生命周期", "所有权", "泛型",
    "闭包", "序列化", "反序列化", "编解码", "协议", "握手", "长连接", "连接池", "心跳",
    "加密", "解密", "签名", "验签", "证书", "鉴权", "令牌", "灰度发布", "金丝雀", "回滚",
    "蓝绿部署", "扩容", "缩容", "弹性伸缩", "监控", "告警", "链路追踪", "日志采集", "埋点",
    "压测", "基准测试", "性能剖析", "火焰图", "提效", "降本增效", "架构师", "重构", "解耦",
    "高可用", "高并发", "低延迟", "容灾", "双活", "多活", "异地多活", "冷启动", "预热",
    "大模型", "微调", "预训练", "推理", "量化", "蒸馏", "剪枝", "词表", "分词器", "嵌入",
    "向量库", "检索增强", "召回", "重排", "注意力", "多模态", "智能体", "提示词", "上下文",
    "梯度", "反向传播", "过拟合", "正则化", "学习率", "损失函数", "激活函数", "归一化",
    "虎码", "整句", "混输", "输入法", "词频", "候选词", "上屏", "反查",
)

# Clause boundary punctuation & non-CJK cleanup regexes
CLAUSE_SPLIT_RE = re.compile(
    r"[\r\n。！？!?；;，,、：:…（）()《》〈〉【】\[\]「」『』“”‘’\"'—–\-·•|｜/\\~～\t]+"
)
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]{1,120}`")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
ASCII_RUN_RE = re.compile(r"[A-Za-z0-9_./:@#+=%<>]{2,}")


def is_cjk_char(cp: int) -> bool:
    """Matches `crates/tiger-core/src/lm.rs::is_cjk_char` exactly."""
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


# ---------------------------------------------------------------------------
# 1. Dictionary, Collision Map & Evaluation Decontamination Blocklist
# ---------------------------------------------------------------------------


def load_tiger_metadata(
    tigress_dict_path: Path,
    zh_lm_path: Path,
    max_vocab_chars: int = 30000,
    top_common_n: int = 6500,
) -> dict[str, Any]:
    """Load allowed CJK characters, Tiger 2-code collision degrees, char freq
    ranking, and compound character-transition edges from `tigress.dict.yaml`
    and `zh_lm.tsv`.
    """
    char_weight: dict[str, int] = {}
    code2_buckets: dict[str, set[str]] = defaultdict(set)
    char_codes2: dict[str, set[str]] = defaultdict(set)

    if tigress_dict_path.exists():
        in_body = False
        with tigress_dict_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not in_body:
                    if line.strip() == "...":
                        in_body = True
                    continue
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                text = parts[0]
                if len(text) != 1 or not is_cjk_char(ord(text)):
                    continue
                try:
                    w = int(parts[1])
                except ValueError:
                    w = 0
                code = parts[2].strip()
                stem = parts[3].strip() if len(parts) >= 4 else ""
                if w > char_weight.get(text, 0):
                    char_weight[text] = w
                if w > 0:
                    if len(code) >= 2 and code[:2].isalpha():
                        c2 = code[:2].lower()
                        code2_buckets[c2].add(text)
                        char_codes2[text].add(c2)
                    if len(stem) >= 2 and stem[:2].isalpha():
                        s2 = stem[:2].lower()
                        code2_buckets[s2].add(text)
                        char_codes2[text].add(s2)

    zh_u_logp: dict[str, float] = {}
    compound_edges: set[tuple[str, str]] = set()
    compound_chars: set[str] = set()

    if zh_lm_path.exists():
        with zh_lm_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                if not raw or raw.startswith("#"):
                    continue
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    continue
                tag = parts[0]
                if tag == "U":
                    ch = parts[1]
                    if len(ch) == 1 and is_cjk_char(ord(ch)):
                        try:
                            zh_u_logp[ch] = float(parts[2])
                        except ValueError:
                            pass
                elif tag == "W":
                    word = parts[1]
                    if 2 <= len(word) <= 8 and all(is_cjk_char(ord(c)) for c in word):
                        for i in range(len(word) - 1):
                            compound_edges.add((word[i], word[i + 1]))
                        for c in word:
                            compound_chars.add(c)

    for word in CURATED_TECH_COMPOUNDS:
        if len(word) >= 2:
            for i in range(len(word) - 1):
                compound_edges.add((word[i], word[i + 1]))
            for c in word:
                compound_chars.add(c)

    # Allowed character set = tigress single CJK chars union zh_lm U chars
    all_chars = set(char_weight.keys()) | set(zh_u_logp.keys()) | compound_chars
    if len(all_chars) > max_vocab_chars:
        ranked = sorted(
            all_chars,
            key=lambda c: (
                zh_u_logp.get(c, -20.0),
                char_weight.get(c, 0),
                -ord(c),
            ),
            reverse=True,
        )
        allowed_chars = set(ranked[:max_vocab_chars])
    else:
        allowed_chars = all_chars

    # Top-N common characters (default 6500) by zh_lm unigram (or tigress weight fallback)
    common_ranked = sorted(
        allowed_chars,
        key=lambda c: (zh_u_logp.get(c, -20.0), char_weight.get(c, 0), -ord(c)),
        reverse=True,
    )
    top_common = set(common_ranked[:top_common_n])

    # Compute Tiger 2-code collision degree per character (weighted by common peers)
    collision_degree: dict[str, int] = {}
    common_collision_degree: dict[str, int] = {}
    char_boost: dict[str, float] = {}
    collided_common_chars: set[str] = set()
    for ch in allowed_chars:
        max_deg = 1
        max_common_deg = 1
        for c2 in char_codes2.get(ch, ()):
            peers = code2_buckets.get(c2, ())
            deg = len(peers)
            if deg > max_deg:
                max_deg = deg
            cdeg = sum(1 for p in peers if p in top_common)
            if cdeg > max_common_deg:
                max_common_deg = cdeg
        collision_degree[ch] = max_deg
        common_collision_degree[ch] = max_common_deg
        if max_common_deg >= 2 and ch in top_common:
            char_boost[ch] = 5.0
            collided_common_chars.add(ch)
        elif max_deg >= 2:
            char_boost[ch] = 3.0
        else:
            char_boost[ch] = 1.0

    return {
        "allowed_chars": allowed_chars,
        "collision_degree": collision_degree,
        "common_collision_degree": common_collision_degree,
        "collided_common_chars": collided_common_chars,
        "char_boost": char_boost,
        "compound_edges": compound_edges,
        "zh_u_logp": zh_u_logp,
        "char_weight": char_weight,
        "common_ranked": common_ranked,
        "top_common_count": len(top_common),
    }


def load_decontam_blocklist(path: Path) -> tuple[set[str], set[str]]:
    """Load `eval_decontam_blocklist.json.gz` into `(blocked_lines_cjk, blocked_5grams)`."""
    if not path.exists():
        return set(), set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    blocked_lines: set[str] = set()
    for line in obj.get("blocked_lines", []):
        s = str(line).strip()
        if s:
            blocked_lines.add(s)
            cjk = "".join(c for c in s if is_cjk_char(ord(c)))
            if len(cjk) >= 3:
                blocked_lines.add(cjk)
    blocked_5grams: set[str] = {str(g) for g in obj.get("blocked_5grams", []) if len(str(g)) == 5}
    return blocked_lines, blocked_5grams


# ---------------------------------------------------------------------------
# 2. Corpus Streaming, Normalization & Decontamination
# ---------------------------------------------------------------------------


def extract_clean_clauses(
    text: str,
    allowed_chars: set[str],
    blocked_lines: set[str],
    blocked_5grams: set[str],
    min_len: int = 3,
    max_len: int = 45,
) -> tuple[list[str], int]:
    """Extract clean, CJK-only, strictly decontaminated clauses from a raw doc.

    Returns `(clauses, decontam_drop_count)`.
    """
    if not text:
        return [], 0
    # Strip markdown code blocks, inline code, URLs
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
        if not raw_s:
            continue
        # Skip markdown table rows
        if raw_s.startswith("|") and raw_s.count("|") >= 2:
            continue
        if raw_s in blocked_lines:
            decontam_drops += 1
            continue

        # Split on punctuation + long ASCII runs so we never fuse unrelated words across English/numbers
        for seg in CLAUSE_SPLIT_RE.split(raw_s):
            if len(seg) < min_len:
                continue
            sub_segs = ASCII_RUN_RE.split(seg) if any(ord(c) < 128 for c in seg) else [seg]
            for sub in sub_segs:
                sub = sub.strip()
                if len(sub) < min_len:
                    continue
                cjk_chars = [c for c in sub if c in allowed_chars]
                n_cjk = len(cjk_chars)
                if n_cjk < min_len or n_cjk > max_len:
                    continue
                if n_cjk / len(sub) < 0.85:
                    continue
                clause = "".join(cjk_chars)
                # Strict decontamination check against blocked lines & all 5-char windows
                if clause in blocked_lines:
                    decontam_drops += 1
                    continue
                if n_cjk >= 5 and blocked_5grams:
                    hit = False
                    for i in range(n_cjk - 4):
                        if clause[i : i + 5] in blocked_5grams:
                            hit = True
                            break
                    if hit:
                        decontam_drops += 1
                        continue
                clauses.append(clause)
    return clauses, decontam_drops


def _iter_hf_texts(
    repo_id: str,
    config_name: str | None,
    split: str,
    hf_token: str | None,
    text_fields: tuple[str, ...],
) -> Iterable[str]:
    """Stream text records from a HuggingFace dataset."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    ds = load_dataset(repo_id, config_name, **kwargs) if config_name else load_dataset(repo_id, **kwargs)

    for row in ds:
        if not isinstance(row, dict):
            continue
        chunks: list[str] = []
        for field in text_fields:
            val = row.get(field)
            if isinstance(val, str) and val:
                chunks.append(val)
        if chunks:
            yield "\n".join(chunks)


def build_domain_plan(
    target_chars: int,
    corpus_mix: str = "v2",
) -> list[tuple[str, int, list[tuple[str, str | None, str, tuple[str, ...]]]]]:
    """Build domain quota plan (`v2`: 35% CCI3-HQ / 30% Belle / 20% Fineweb-Edu / 15% IndustryCorpus2)."""
    if corpus_mix == "v1":
        general_quota = int(target_chars * 0.45)
        tech_edu_quota = int(target_chars * 0.17)
        industry_cs_quota = int(target_chars * 0.11)
        industry_misc_quota = int(target_chars * 0.07)
        dialogue_quota = target_chars - (general_quota + tech_edu_quota + industry_cs_quota + industry_misc_quota)
    else:
        # v2: higher conversational share (30%) for everyday 2-code 4/5-gram recall
        general_quota = int(target_chars * 0.35)
        tech_edu_quota = int(target_chars * 0.20)
        industry_cs_quota = int(target_chars * 0.08)
        industry_misc_quota = int(target_chars * 0.07)
        dialogue_quota = target_chars - (general_quota + tech_edu_quota + industry_cs_quota + industry_misc_quota)

    return [
        (
            "general_hq_prose",
            general_quota,
            [
                ("BAAI/CCI3-HQ", None, "train", ("text",)),
                ("Skywork/SkyPile-150B", None, "train", ("text",)),
                ("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", ("text",)),
            ],
        ),
        (
            "fineweb_edu_zh",
            tech_edu_quota,
            [
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",)),
                ("BAAI/CCI3-Data", None, "train", ("text",)),
            ],
        ),
        (
            "industry_cs_systems",
            industry_cs_quota,
            [
                ("BAAI/IndustryCorpus2_computer_communication", None, "train", ("text",)),
                ("BAAI/IndustryCorpus2", "computer_communication", "train", ("text",)),
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",)),
            ],
        ),
        (
            "industry_domain_misc",
            industry_misc_quota,
            [
                ("BAAI/IndustryCorpus2_law_judiciary", None, "train", ("text",)),
                ("BAAI/IndustryCorpus2_subject_education_education", None, "train", ("text",)),
                (
                    "BAAI/IndustryCorpus2_medicine_health_psychology_traditional_chinese_medicine",
                    None,
                    "train",
                    ("text",),
                ),
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",)),
            ],
        ),
        (
            "conversational_cn",
            dialogue_quota,
            [
                ("BelleGroup/train_2M_CN", None, "train", ("instruction", "input", "output")),
                ("BelleGroup/train_1M_CN", None, "train", ("instruction", "input", "output")),
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",)),
            ],
        ),
    ]


def stream_modern_corpus(
    output_path: Path,
    allowed_chars: set[str],
    blocked_lines: set[str],
    blocked_5grams: set[str],
    target_chars: int = 420_000_000,
    hf_token: str | None = None,
    corpus_mix: str = "v2",
    only_domain: str | None = None,
) -> dict[str, Any]:
    """Stream ~300M-450M clean, decontaminated CJK chars into space-separated
    character lines ready for `lmplz -o 5`.
    """
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    domain_plan = build_domain_plan(target_chars, corpus_mix=corpus_mix)
    if only_domain is not None:
        domain_plan = [d for d in domain_plan if d[0] == only_domain]
        if not domain_plan:
            raise ValueError(f"Unknown domain: {only_domain}")

    seen_doc_hashes: set[bytes] = set()
    seen_long_clauses: set[bytes] = set()
    max_dedup_entries = 8_000_000

    stats: dict[str, Any] = {
        "corpus_mix": corpus_mix,
        "target_chars": target_chars,
        "total_chars": 0,
        "total_clauses": 0,
        "total_docs": 0,
        "decontam_drops": 0,
        "dedup_doc_drops": 0,
        "dedup_clause_drops": 0,
        "domains": {},
    }

    t_start = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as out_f:
        for domain_name, quota, candidates in domain_plan:
            dom_chars = 0
            dom_clauses = 0
            dom_docs = 0
            dom_decontam = 0
            sources_used: list[str] = []
            t_dom = time.perf_counter()

            # For industry_domain_misc, try splitting across multiple sub-datasets if available
            split_sub = domain_name == "industry_domain_misc"
            per_sub_cap = max(1, quota // 3) if split_sub else quota

            for repo_id, cfg_name, split, fields in candidates:
                if dom_chars >= quota:
                    break
                sub_target = min(quota, dom_chars + per_sub_cap) if split_sub else quota
                label = f"{repo_id}" + (f"/{cfg_name}" if cfg_name else "")
                print(
                    f"[corpus] {domain_name}: trying {label} (need {(sub_target - dom_chars) / 1e6:.1f}M chars)...",
                    flush=True,
                )
                try:
                    it = _iter_hf_texts(repo_id, cfg_name, split, hf_token, fields)
                    src_chars = 0
                    for doc in it:
                        dom_docs += 1
                        # Document-level dedup using head+length digest
                        doc_key = hashlib.blake2b(
                            (doc[:256] + f"|{len(doc)}").encode("utf-8", "ignore"),
                            digest_size=8,
                        ).digest()
                        if doc_key in seen_doc_hashes:
                            stats["dedup_doc_drops"] += 1
                            continue
                        if len(seen_doc_hashes) < max_dedup_entries:
                            seen_doc_hashes.add(doc_key)

                        clauses, drops = extract_clean_clauses(
                            doc, allowed_chars, blocked_lines, blocked_5grams
                        )
                        dom_decontam += drops
                        for cl in clauses:
                            # Deduplicate long boilerplate clauses globally; preserve natural frequency of short clauses
                            if len(cl) >= 15:
                                ck = hashlib.blake2b(cl.encode("utf-8"), digest_size=8).digest()
                                if ck in seen_long_clauses:
                                    stats["dedup_clause_drops"] += 1
                                    continue
                                if len(seen_long_clauses) < max_dedup_entries:
                                    seen_long_clauses.add(ck)

                            out_f.write(" ".join(cl))
                            out_f.write("\n")
                            n = len(cl)
                            dom_chars += n
                            src_chars += n
                            dom_clauses += 1
                            if dom_chars >= sub_target:
                                break
                        if dom_docs % 25000 == 0:
                            elapsed = time.perf_counter() - t_dom
                            print(
                                f"  [{domain_name}] docs={dom_docs:,} clauses={dom_clauses:,} "
                                f"chars={dom_chars / 1e6:.1f}M/{quota / 1e6:.1f}M "
                                f"decontam_drops={dom_decontam:,} ({elapsed:.0f}s)",
                                flush=True,
                            )
                        if dom_chars >= sub_target:
                            break
                    if src_chars > 0:
                        sources_used.append(f"{label} ({src_chars / 1e6:.2f}M)")
                except Exception as exc:
                    print(
                        f"  [corpus] WARNING: {label} failed ({type(exc).__name__}: {str(exc)[:180]}); trying fallback...",
                        flush=True,
                    )
                    continue

            elapsed_dom = time.perf_counter() - t_dom
            stats["total_chars"] += dom_chars
            stats["total_clauses"] += dom_clauses
            stats["total_docs"] += dom_docs
            stats["decontam_drops"] += dom_decontam
            stats["domains"][domain_name] = {
                "quota_chars": quota,
                "actual_chars": dom_chars,
                "clauses": dom_clauses,
                "docs": dom_docs,
                "decontam_drops": dom_decontam,
                "sources": sources_used,
                "elapsed_sec": round(elapsed_dom, 1),
            }
            print(
                f"[corpus] Finished {domain_name}: {dom_chars / 1e6:.2f}M chars, "
                f"{dom_clauses:,} clauses, {dom_decontam:,} decontam drops in {elapsed_dom:.1f}s",
                flush=True,
            )

    stats["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    return stats


# ---------------------------------------------------------------------------
# 3. KenLM `lmplz` Builder & Runner
# ---------------------------------------------------------------------------


def ensure_lmplz(kenlm_dir: Path = Path("/content/kenlm")) -> Path:
    """Locate or build KenLM `lmplz` binary."""
    for cand in [
        kenlm_dir / "build" / "bin" / "lmplz",
        Path("/usr/local/bin/lmplz"),
        Path("/usr/bin/lmplz"),
    ]:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("lmplz")
    if found:
        return Path(found)

    print("[kenlm] Installing build deps and compiling lmplz...", flush=True)
    subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && apt-get install -y -qq cmake build-essential "
            "libboost-system-dev libboost-thread-dev libboost-program-options-dev "
            "libboost-test-dev zlib1g-dev libeigen3-dev",
        ],
        check=True,
    )
    if not kenlm_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/kpu/kenlm.git", str(kenlm_dir)],
            check=True,
        )
    build_dir = kenlm_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"], cwd=build_dir, check=True)
    nproc = str(os.cpu_count() or 4)
    subprocess.run(["make", "-j", nproc, "lmplz"], cwd=build_dir, check=True)
    lmplz_bin = build_dir / "bin" / "lmplz"
    assert lmplz_bin.exists(), f"Failed to build {lmplz_bin}"
    return lmplz_bin


def run_lmplz(
    lmplz_bin: Path,
    corpus_path: Path,
    arpa_path: Path,
    memory: str = "45%",
    prune_spec: tuple[int, int, int, int, int] = (0, 0, 1, 2, 3),
    temp_dir: Path | None = None,
) -> dict[str, Any]:
    """Run `lmplz -o 5` on space-separated character corpus to produce MKN ARPA."""
    t0 = time.perf_counter()
    cmd = [
        str(lmplz_bin),
        "-o",
        "5",
        "-S",
        memory,
        "--prune",
        *[str(x) for x in prune_spec],
        "--discount_fallback",
    ]
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["-T", str(temp_dir)])

    print(f"[kenlm] Running: {' '.join(cmd)} < {corpus_path} > {arpa_path}", flush=True)
    with corpus_path.open("rb") as fin, arpa_path.open("wb") as fout:
        proc = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.PIPE, check=True)
    elapsed = time.perf_counter() - t0
    stderr_tail = proc.stderr.decode("utf-8", "replace")[-1200:]
    print(f"[kenlm] lmplz finished in {elapsed:.1f}s | ARPA size={arpa_path.stat().st_size / 1e6:.1f} MB", flush=True)
    return {
        "elapsed_sec": round(elapsed, 1),
        "arpa_bytes": arpa_path.stat().st_size,
        "prune_spec": list(prune_spec),
        "stderr_tail": stderr_tail,
    }


# ---------------------------------------------------------------------------
# 4. Compact NumPy ARPA Loader, Tiger-Weighted Pruner & Stolcke Renormalizer
# ---------------------------------------------------------------------------


def parse_arpa_to_numpy(
    arpa_path: Path,
    allowed_chars: set[str] | None = None,
    max_vocab: int = 18000,
    backfill_ranked_chars: list[str] | None = None,
    min_vocab_backfill: int = 0,
    zh_u_logp: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Stream-parse an order-<=5 ARPA file into packed NumPy arrays.

    Key packing (all IDs fit in u16):
      - order 1: `prob1[V]`, `bow1[V]`
      - order 2: `k2 = (w1 << 16) | w2` (uint64)
      - order 3: `k3 = (w1 << 32) | (w2 << 16) | w3` (uint64)
      - order 4: `k4 = (w1 << 48) | (w2 << 32) | (w3 << 16) | w4` (uint64)
      - order 5: `h5 = (w1 << 48) | (w2 << 32) | (w3 << 16) | w4` (uint64), `w5` (uint16)
    """
    t0 = time.perf_counter()
    declared_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    # First pass over header only to read \data\ counts
    with arpa_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("ngram "):
                eq = s.find("=")
                if eq > 0:
                    ord_n = int(s[6:eq])
                    cnt = int(s[eq + 1 :])
                    if ord_n in declared_counts:
                        declared_counts[ord_n] = cnt
            elif s == "\\1-grams:":
                break

    print(f"[arpa] Declared counts: {declared_counts}", flush=True)

    # Read 1-grams first to construct vocab mapping (0=</s>, 1=<s>, 2=<unk>)
    raw_unigrams: dict[str, tuple[float, float]] = {}
    with arpa_path.open("r", encoding="utf-8", errors="replace") as fh:
        section = 0
        # Pre-allocate arrays for orders 2..5 once 1-grams finish
        vocab: list[str] = []
        tok2id: dict[str, int] = {}
        prob1: np.ndarray | None = None
        bow1: np.ndarray | None = None

        k2: np.ndarray | None = None
        p2: np.ndarray | None = None
        b2: np.ndarray | None = None
        n2 = 0

        k3: np.ndarray | None = None
        p3: np.ndarray | None = None
        b3: np.ndarray | None = None
        n3 = 0

        k4: np.ndarray | None = None
        p4: np.ndarray | None = None
        b4: np.ndarray | None = None
        n4 = 0

        h5: np.ndarray | None = None
        w5: np.ndarray | None = None
        p5: np.ndarray | None = None
        n5 = 0

        def finalize_vocab() -> None:
            nonlocal vocab, tok2id, prob1, bow1
            nonlocal k2, p2, b2, k3, p3, b3, k4, p4, b4, h5, w5, p5
            special = [EOS_TOKEN, BOS_TOKEN, UNK_TOKEN]
            regular: list[tuple[str, float, float]] = []
            for tok, (pr, bw) in raw_unigrams.items():
                if tok in (EOS_TOKEN, BOS_TOKEN, UNK_TOKEN):
                    continue
                if len(tok) != 1:
                    continue
                if allowed_chars is not None and tok not in allowed_chars:
                    continue
                regular.append((tok, pr, bw))
            regular.sort(key=lambda x: (-x[1], ord(x[0])))
            if len(regular) > max_vocab - 3:
                regular = regular[: max_vocab - 3]

            vocab = list(special) + [t for t, _, _ in regular]
            if backfill_ranked_chars and len(vocab) < min(min_vocab_backfill, max_vocab):
                seen_v = set(vocab)
                need = min(min_vocab_backfill, max_vocab) - len(vocab)
                added = 0
                for ch in backfill_ranked_chars:
                    if added >= need:
                        break
                    if ch in seen_v or len(ch) != 1:
                        continue
                    if allowed_chars is not None and ch not in allowed_chars:
                        continue
                    vocab.append(ch)
                    seen_v.add(ch)
                    added += 1
                if added > 0:
                    print(
                        f"[arpa] Backfilled {added:,} dictionary chars -> vocab={len(vocab):,}",
                        flush=True,
                    )

            tok2id = {t: i for i, t in enumerate(vocab)}
            V = len(vocab)
            prob1 = np.full(V, UNK_LOG10, dtype=np.float32)
            bow1 = np.zeros(V, dtype=np.float32)

            seen_probs = [pr for _, pr, _ in regular if math.isfinite(pr)]
            tail_floor = min(seen_probs) - 0.5 if seen_probs else -9.0
            tail_base = clamp(tail_floor, -9.8, -8.0)

            for i, tok in enumerate(vocab):
                if tok == UNK_TOKEN:
                    # Explicitly anchor <unk> at -10.2 log10 so rare/OOV chars never inflate
                    prob1[i] = UNK_LOG10
                    bow1[i] = 0.0
                    continue
                if tok in raw_unigrams:
                    pr, bw = raw_unigrams[tok]
                    if tok == BOS_TOKEN and pr < -20.0:
                        pr = UNK_LOG10
                    prob1[i] = float(clamp(pr, -11.0, -1e-4))
                    bow1[i] = float(clamp(bw, -5.0, 2.0))
                else:
                    # Backfilled unseen dictionary char: place cleanly below corpus tail and above <unk>
                    if zh_u_logp and tok in zh_u_logp:
                        z_log10 = zh_u_logp[tok] / LN10
                        pr = clamp(min(tail_base, z_log10 - 2.0), -9.9, -8.5)
                    else:
                        pr = clamp(tail_base - 0.3, -9.9, -8.8)
                    prob1[i] = float(pr)
                    bow1[i] = 0.0

            c2 = max(1, declared_counts[2])
            c3 = max(1, declared_counts[3])
            c4 = max(1, declared_counts[4])
            c5 = max(1, declared_counts[5])
            k2 = np.empty(c2, dtype=np.uint64)
            p2 = np.empty(c2, dtype=np.float32)
            b2 = np.empty(c2, dtype=np.float32)

            k3 = np.empty(c3, dtype=np.uint64)
            p3 = np.empty(c3, dtype=np.float32)
            b3 = np.empty(c3, dtype=np.float32)

            k4 = np.empty(c4, dtype=np.uint64)
            p4 = np.empty(c4, dtype=np.float32)
            b4 = np.empty(c4, dtype=np.float32)

            h5 = np.empty(c5, dtype=np.uint64)
            w5 = np.empty(c5, dtype=np.uint16)
            p5 = np.empty(c5, dtype=np.float32)
            print(
                f"[arpa] Vocab finalized: {V:,} tokens (corpus_seen={len(regular) + 3:,}, "
                f"p1_min={float(prob1.min()):.3f}, unk={float(prob1[UNK_ID]):.3f})",
                flush=True,
            )

        # Chunk buffers for fast C-level numpy fills
        CHUNK = 500_000
        ck: list[int] = []
        cw: list[int] = []
        cp: list[float] = []
        cb: list[float] = []

        def flush_chunk(sec: int) -> None:
            nonlocal n2, n3, n4, n5, k2, p2, b2, k3, p3, b3, k4, p4, b4, h5, w5, p5
            m = len(ck)
            if m == 0:
                return
            if sec == 2:
                assert k2 is not None and p2 is not None and b2 is not None
                if n2 + m > len(k2):
                    new_cap = max(n2 + m, int(len(k2) * 1.25) + 1024)
                    k2 = np.resize(k2, new_cap)
                    p2 = np.resize(p2, new_cap)
                    b2 = np.resize(b2, new_cap)
                k2[n2 : n2 + m] = ck
                p2[n2 : n2 + m] = cp
                b2[n2 : n2 + m] = cb
                n2 += m
            elif sec == 3:
                assert k3 is not None and p3 is not None and b3 is not None
                if n3 + m > len(k3):
                    new_cap = max(n3 + m, int(len(k3) * 1.25) + 1024)
                    k3 = np.resize(k3, new_cap)
                    p3 = np.resize(p3, new_cap)
                    b3 = np.resize(b3, new_cap)
                k3[n3 : n3 + m] = ck
                p3[n3 : n3 + m] = cp
                b3[n3 : n3 + m] = cb
                n3 += m
            elif sec == 4:
                assert k4 is not None and p4 is not None and b4 is not None
                if n4 + m > len(k4):
                    new_cap = max(n4 + m, int(len(k4) * 1.25) + 1024)
                    k4 = np.resize(k4, new_cap)
                    p4 = np.resize(p4, new_cap)
                    b4 = np.resize(b4, new_cap)
                k4[n4 : n4 + m] = ck
                p4[n4 : n4 + m] = cp
                b4[n4 : n4 + m] = cb
                n4 += m
            elif sec == 5:
                assert h5 is not None and w5 is not None and p5 is not None
                if n5 + m > len(h5):
                    new_cap = max(n5 + m, int(len(h5) * 1.25) + 1024)
                    h5 = np.resize(h5, new_cap)
                    w5 = np.resize(w5, new_cap)
                    p5 = np.resize(p5, new_cap)
                h5[n5 : n5 + m] = ck
                w5[n5 : n5 + m] = cw
                p5[n5 : n5 + m] = cp
                n5 += m
            ck.clear()
            cw.clear()
            cp.clear()
            cb.clear()

        get_id = tok2id.get
        parsed_lines = 0
        for raw in fh:
            parsed_lines += 1
            if parsed_lines % 10_000_000 == 0:
                print(
                    f"  [arpa] lines={parsed_lines:,} sec={section} "
                    f"N2={n2:,} N3={n3:,} N4={n4:,} N5={n5:,} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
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
                elif s == "\\3-grams:":
                    section = 3
                elif s == "\\4-grams:":
                    section = 4
                elif s == "\\5-grams:":
                    section = 5
                elif s == "\\end\\":
                    break
                continue

            if section == 0:
                continue

            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue

            if section == 1:
                pr = float(parts[0])
                tok = parts[1]
                bw = float(parts[2]) if len(parts) >= 3 else 0.0
                raw_unigrams[tok] = (pr, bw)
                continue

            toks = parts[1].split(" ")
            if len(toks) != section:
                continue

            if section == 2:
                a = get_id(toks[0])
                b = get_id(toks[1])
                if a is None or b is None:
                    continue
                ck.append((a << 16) | b)
                cp.append(float(parts[0]))
                cb.append(float(parts[2]) if len(parts) >= 3 else 0.0)
            elif section == 3:
                a = get_id(toks[0])
                b = get_id(toks[1])
                c = get_id(toks[2])
                if a is None or b is None or c is None:
                    continue
                ck.append((a << 32) | (b << 16) | c)
                cp.append(float(parts[0]))
                cb.append(float(parts[2]) if len(parts) >= 3 else 0.0)
            elif section == 4:
                a = get_id(toks[0])
                b = get_id(toks[1])
                c = get_id(toks[2])
                d = get_id(toks[3])
                if a is None or b is None or c is None or d is None:
                    continue
                ck.append((a << 48) | (b << 32) | (c << 16) | d)
                cp.append(float(parts[0]))
                cb.append(float(parts[2]) if len(parts) >= 3 else 0.0)
            elif section == 5:
                a = get_id(toks[0])
                b = get_id(toks[1])
                c = get_id(toks[2])
                d = get_id(toks[3])
                e = get_id(toks[4])
                if a is None or b is None or c is None or d is None or e is None:
                    continue
                ck.append((a << 48) | (b << 32) | (c << 16) | d)
                cw.append(e)
                cp.append(float(parts[0]))

            if len(ck) >= CHUNK:
                flush_chunk(section)

        if section == 1:
            finalize_vocab()
        elif section >= 2:
            flush_chunk(section)

    assert prob1 is not None and bow1 is not None
    assert k2 is not None and p2 is not None and b2 is not None
    assert k3 is not None and p3 is not None and b3 is not None
    assert k4 is not None and p4 is not None and b4 is not None
    assert h5 is not None and w5 is not None and p5 is not None

    k2, p2, b2 = k2[:n2], p2[:n2], b2[:n2]
    k3, p3, b3 = k3[:n3], p3[:n3], b3[:n3]
    k4, p4, b4 = k4[:n4], p4[:n4], b4[:n4]
    h5, w5, p5 = h5[:n5], w5[:n5], p5[:n5]

    # Ensure strictly sorted by packed key for O(log N) searchsorted & TCSKNM03 block emission
    def sort_order_234(k: np.ndarray, p: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(k) <= 1:
            return k, p, b
        if not bool(np.all(k[:-1] <= k[1:])):
            idx = np.argsort(k, kind="quicksort")
            k = k[idx]
            p = p[idx]
            b = b[idx]
            del idx
            return k, p, b
        return k, p, b

    k2, p2, b2 = sort_order_234(k2, p2, b2)
    k3, p3, b3 = sort_order_234(k3, p3, b3)
    k4, p4, b4 = sort_order_234(k4, p4, b4)

    if len(h5) > 1:
        # Lexicographic sort by (h5, w5)
        is_sorted = bool(
            np.all((h5[:-1] < h5[1:]) | ((h5[:-1] == h5[1:]) & (w5[:-1] <= w5[1:])))
        )
        if not is_sorted:
            idx = np.lexsort((w5, h5))
            h5 = h5[idx]
            w5 = w5[idx]
            p5 = p5[idx]
            del idx

    elapsed = time.perf_counter() - t0
    print(
        f"[arpa] Parsed & sorted in {elapsed:.1f}s: "
        f"N1={len(vocab):,} N2={len(k2):,} N3={len(k3):,} N4={len(k4):,} N5={len(h5):,}",
        flush=True,
    )
    return {
        "vocab": vocab,
        "tok2id": tok2id,
        "prob1": prob1,
        "bow1": bow1,
        "k2": k2,
        "p2": p2,
        "b2": b2,
        "k3": k3,
        "p3": p3,
        "b3": b3,
        "k4": k4,
        "p4": p4,
        "b4": b4,
        "h5": h5,
        "w5": w5,
        "p5": p5,
    }


def _lookup_sorted_u64(
    sorted_keys: np.ndarray,
    values: np.ndarray,
    query_keys: np.ndarray,
    default: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact lookup on a sorted uint64 array. Returns `(vals, found_mask)`."""
    n = len(query_keys)
    if len(sorted_keys) == 0 or n == 0:
        return np.full(n, default, dtype=np.float32), np.zeros(n, dtype=bool)
    idx = np.searchsorted(sorted_keys, query_keys)
    valid = idx < len(sorted_keys)
    safe_idx = np.where(valid, idx, 0)
    found = valid & (sorted_keys[safe_idx] == query_keys)
    out = np.where(found, values[safe_idx], default).astype(np.float32, copy=False)
    return out, found


def _lookup_block_bow(
    sorted_ctx: np.ndarray,
    ctx_bows: np.ndarray,
    query_ctx: np.ndarray,
) -> np.ndarray:
    """Vectorized lookup of context backoff weight (0.0 if context absent)."""
    vals, _ = _lookup_sorted_u64(sorted_ctx, ctx_bows, query_ctx, default=0.0)
    return vals


def eval_backoff_log10_vec(
    order: int,
    ctx_keys: np.ndarray,
    targets: np.ndarray,
    prob1: np.ndarray,
    tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Evaluate exact Kneser-Ney backoff `log10 P(target | ctx)` up to `order` (1..4).

    `tables[o]` for `o in 2..4` is `(sorted_k_o, p_o, sorted_ctx_o, ctx_bow_o)`
    where `ctx_bow_o` is the backoff weight of context `h` of length `o - 1`
    stored in the order-`o` block (matching `fivegram.rs::step_ln_prob`!).
    """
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
        q_full = (cur_ctx << np.uint64(16)) | cur_tgt
        vals, found = _lookup_sorted_u64(k_o, p_o, q_full, default=0.0)
        if np.any(found):
            hit_pos = rem[found]
            out[hit_pos] = acc_bow[hit_pos] + vals[found]
        miss = ~found
        if not np.any(miss):
            rem = rem[:0]
            break
        miss_ctx = cur_ctx[miss]
        miss_pos = rem[miss]
        # Add backoff weight of `miss_ctx` (length o - 1) stored in order-o blocks
        bow_vals = _lookup_block_bow(c_o, cb_o, miss_ctx)
        acc_bow[miss_pos] += bow_vals
        # Drop leftmost token of context for order o - 1
        shift_bits = (o - 2) * 16
        mask = np.uint64((1 << shift_bits) - 1) if shift_bits > 0 else np.uint64(0)
        cur_ctx = miss_ctx & mask
        cur_tgt = cur_tgt[miss]
        rem = miss_pos

    if len(rem) > 0:
        out[rem] = acc_bow[rem] + prob1[cur_tgt.astype(np.int64)]
    return out


def _align4(pos: int) -> int:
    return (pos + 3) & ~3


def _unique_sorted_u64(arr: np.ndarray) -> np.ndarray:
    """Fast unique extraction on an already-sorted uint64 array."""
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = arr[1:] != arr[:-1]
    return arr[is_new]


def compute_tgrlm04_trie_counts(
    vocab_count: int,
    k3: np.ndarray,
    k4: np.ndarray,
    h5: np.ndarray,
) -> tuple[int, int, int, int]:
    """Compute exact suffix-closed context node counts `(c0, c1, c2, c3)` for `TGRLM04`."""
    u_c5 = _unique_sorted_u64(h5)
    u_c4 = _unique_sorted_u64(k4 >> np.uint64(16))
    u_c3 = _unique_sorted_u64(k3 >> np.uint64(16))

    # Suffix closure: every (c4,c3,c2,c1) needs (c3,c2,c1); every (c3,c2,c1) needs (c2,c1)
    if len(u_c5) > 0:
        u4_nodes = np.union1d(u_c4, u_c5 & np.uint64(0xFFFFFFFFFFFF))
    else:
        u4_nodes = u_c4

    if len(u4_nodes) > 0:
        u3_nodes = np.union1d(u_c3, u4_nodes & np.uint64(0xFFFFFFFF))
    else:
        u3_nodes = u_c3

    return (int(vocab_count), int(len(u3_nodes)), int(len(u4_nodes)), int(len(u_c5)))


def compute_exact_tgrlm04_bytes(
    vocab_bytes: int,
    vocab_count: int,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    h5: np.ndarray,
) -> int:
    """Compute byte-exact `TGRLM04` file size for given surviving sorted arrays."""
    c_counts = compute_tgrlm04_trie_counts(vocab_count, k3, k4, h5)
    s_counts = (len(k2), len(k3), len(k4), len(h5))

    pos = TGRLM04_HEADER_SIZE + vocab_bytes
    for lvl in range(4):
        c = c_counts[lvl]
        s = s_counts[lvl]
        if lvl > 0:
            pos = _align4(pos) + c * 2  # ext_tok (<H)
        pos = _align4(pos) + c  # bow (u8)
        pos = _align4(pos) + (c + 1) * 4  # succ_starts (<I)
        if lvl < 3:
            pos = _align4(pos) + (c + 1) * 4  # child_starts (<I)
        pos = _align4(pos) + s * 3  # succ_data (<HB)
    return int(pos)


def compute_exact_bin_bytes(
    vocab_bytes: int,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    h5: np.ndarray,
) -> int:
    """Compute exact `TCSKNM03` v2 file size in bytes for given surviving arrays."""
    total = HEADER_SIZE + 4 * NUM_BUCKETS * BUCKET_META_BYTES + vocab_bytes

    def order_bytes(ctx_arr: np.ndarray, n_entries: int, ctx_len: int) -> int:
        if n_entries == 0:
            return 0
        # Count unique contexts (ctx_arr is already sorted!)
        n_blocks = int(1 + np.count_nonzero(ctx_arr[1:] != ctx_arr[:-1]))
        # Sparse index entries per bucket (exact calculation!)
        first_ids = (ctx_arr >> np.uint64((ctx_len - 1) * 16)) & np.uint64(0xFFFF)
        # Identify block starts
        is_start = np.empty(n_entries, dtype=bool)
        is_start[0] = True
        is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
        block_buckets = (first_ids[is_start] & np.uint64(255)).astype(np.int64)
        b_counts = np.bincount(block_buckets, minlength=NUM_BUCKETS)
        idx_entries = int(np.sum((b_counts + INDEX_STRIDE - 1) // INDEX_STRIDE))
        block_hdr = ctx_len * 2 + QBYTES_V2 + 2
        succ_bytes = 2 + QBYTES_V2
        return n_blocks * block_hdr + n_entries * succ_bytes + idx_entries * INDEX_ENTRY_BYTES

    total += order_bytes(k2 >> np.uint64(16), len(k2), 1)
    total += order_bytes(k3 >> np.uint64(16), len(k3), 2)
    total += order_bytes(k4 >> np.uint64(16), len(k4), 3)
    total += order_bytes(h5, len(h5), 4)
    return total


def _mark_prefix_closure(
    sorted_parent_k: np.ndarray,
    parent_keep: np.ndarray,
    child_ctx: np.ndarray,
) -> None:
    """Force every unique prefix context in `child_ctx` to be kept in `parent_keep`."""
    if len(child_ctx) == 0 or len(sorted_parent_k) == 0:
        return
    # Deduplicate sorted child_ctx first
    is_new = np.empty(len(child_ctx), dtype=bool)
    is_new[0] = True
    is_new[1:] = child_ctx[1:] != child_ctx[:-1]
    u_ctx = child_ctx[is_new]
    idx = np.searchsorted(sorted_parent_k, u_ctx)
    valid = idx < len(sorted_parent_k)
    safe = np.where(valid, idx, 0)
    hit = valid & (sorted_parent_k[safe] == u_ctx)
    parent_keep[safe[hit]] = True


def _compute_stolcke_bows_for_order(
    ctx_sorted: np.ndarray,
    probs_hi: np.ndarray,
    probs_lo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Stolcke backoff weights for each unique context `h` in `ctx_sorted`.

    For each context `h` with surviving continuations `S(h)`:
      M_num = 1 - sum_{w in S(h)} 10^{p_hi(w|h)}
      M_den = 1 - sum_{w in S(h)} 10^{p_lo(w|h')}
      bow(h) = clamp(min(0.0, log10(M_num / M_den)), -4.5, 0.0) if M_num > 1e-7 and M_den > 1e-7 else 0.0
    """
    n = len(ctx_sorted)
    if n == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32)

    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    is_start[1:] = ctx_sorted[1:] != ctx_sorted[:-1]
    starts = np.flatnonzero(is_start)
    u_ctx = ctx_sorted[starts]

    # Use float64 accumulation to avoid cancellation errors near 1.0
    mass_hi = np.power(10.0, probs_hi.astype(np.float64))
    mass_lo = np.power(10.0, probs_lo.astype(np.float64))
    sum_hi = np.add.reduceat(mass_hi, starts)
    sum_lo = np.add.reduceat(mass_lo, starts)

    m_num = 1.0 - sum_hi
    m_den = 1.0 - sum_lo
    valid = (m_num > 1e-7) & (m_den > 1e-7)
    bows = np.zeros(len(u_ctx), dtype=np.float64)
    if np.any(valid):
        ratio = np.log10(m_num[valid] / m_den[valid])
        bows[valid] = np.clip(np.minimum(0.0, ratio), -4.5, 0.0)
    return u_ctx, bows.astype(np.float32)


def _apply_ctx_amortization_bonus(ctx_arr: np.ndarray, u_arr: np.ndarray, bonus: float) -> np.ndarray:
    """In `TGRLM04`, additional continuations inside an already-selected context cost
    only 3 bytes (vs 14 bytes for lvl1/2 or 10 bytes for lvl3). Reward non-leading
    continuations in strong contexts up to `0.999 * max_in_context`.
    """
    if bonus <= 1.0 or len(u_arr) == 0:
        return u_arr
    is_st = np.empty(len(ctx_arr), dtype=bool)
    is_st[0] = True
    is_st[1:] = ctx_arr[1:] != ctx_arr[:-1]
    starts = np.flatnonzero(is_st)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(ctx_arr)
    blk_max = np.maximum.reduceat(u_arr, starts)
    expanded_max = np.repeat(blk_max, ends - starts)
    return np.where(u_arr < expanded_max, np.minimum(u_arr * bonus, expanded_max * 0.999), u_arr)


def prune_and_renormalize(
    model: dict[str, Any],
    tiger_meta: dict[str, Any],
    target_mb: float = 37.8,
    min_mb: float = 20.0,
    max_mb: float = 39.0,
    prob_alpha: float = 0.75,
    disc_beta: float = 1.10,
    order_costs: tuple[float, float, float, float] | None = None,
    fmt: str = "tgrlm04",
    collide_boost_high: float = 8.0,
    orphan_mult: float = 3.0,
    second_entry_bonus: float = 2.4,
) -> dict[str, Any]:
    """Apply Tiger 2-code-collision-weighted Stolcke entropy pruning with
    topological prefix closure and exact bottom-up Stolcke backoff renorm.
    """
    t0 = time.perf_counter()
    if fmt not in ("tgrlm04", "tcsknm03"):
        raise ValueError(f"Unsupported format: {fmt}")
    if order_costs is None:
        order_costs = (0.20, 0.70, 0.34, 0.15) if fmt == "tgrlm04" else (1.0, 1.30, 1.65, 2.00)

    vocab: list[str] = model["vocab"]
    tok2id: dict[str, int] = model["tok2id"]
    prob1: np.ndarray = model["prob1"]
    bow1: np.ndarray = model["bow1"]
    k2, p2, b2 = model["k2"], model["p2"], model["b2"]
    k3, p3, b3 = model["k3"], model["p3"], model["b3"]
    k4, p4, b4 = model["k4"], model["p4"], model["b4"]
    h5, w5, p5 = model["h5"], model["w5"], model["p5"]

    V = len(vocab)
    vocab_bytes = sum(2 + len(t.encode("utf-8")) + 2 * QBYTES_V2 for t in vocab)

    # Build per-target-id Tiger 2-code boost arrays:
    # - Order 2: base char_boost (collided top-6500 = 4.0-5.0, other collided = 3.0)
    # - Orders 3, 4, 5: collided top-6500 characters get `collide_boost_high` (8.0x)
    #   to dramatically boost 2-code homocode disambiguation recall!
    char_boost_map: dict[str, float] = tiger_meta.get("char_boost", {})
    collided_common: set[str] = tiger_meta.get("collided_common_chars", set())
    id_boost_o2 = np.ones(V, dtype=np.float32)
    id_boost_hi = np.ones(V, dtype=np.float32)
    for i, tok in enumerate(vocab):
        if tok in char_boost_map:
            bval = float(char_boost_map[tok])
            id_boost_o2[i] = bval
            id_boost_hi[i] = float(collide_boost_high) if tok in collided_common else bval
        elif tok in collided_common:
            id_boost_o2[i] = 5.0
            id_boost_hi[i] = float(collide_boost_high)
    # Preserve sentence-end </s> transitions cleanly
    id_boost_o2[EOS_ID] = 3.0
    id_boost_hi[EOS_ID] = 3.5

    # Pack `zh_lm.tsv` W + curated tech compound edges into a sorted uint64 set
    compound_edge_u64_list: list[int] = []
    for c1, c2 in tiger_meta.get("compound_edges", ()):
        i1 = tok2id.get(c1)
        i2 = tok2id.get(c2)
        if i1 is not None and i2 is not None:
            compound_edge_u64_list.append((i1 << 16) | i2)
    compound_edges_arr = (
        np.unique(np.array(compound_edge_u64_list, dtype=np.uint64))
        if compound_edge_u64_list
        else np.empty(0, dtype=np.uint64)
    )

    def edge_boost(prev_ids: np.ndarray, tgt_ids: np.ndarray, high_order: bool) -> np.ndarray:
        base = id_boost_hi[tgt_ids] if high_order else id_boost_o2[tgt_ids]
        if len(compound_edges_arr) == 0 or len(tgt_ids) == 0:
            return base
        pair_k = (prev_ids.astype(np.uint64) << np.uint64(16)) | tgt_ids.astype(np.uint64)
        idx = np.searchsorted(compound_edges_arr, pair_k)
        valid = idx < len(compound_edges_arr)
        safe = np.where(valid, idx, 0)
        is_comp = valid & (compound_edges_arr[safe] == pair_k)
        comp_floor = np.float32(max(8.0, float(collide_boost_high))) if high_order else np.float32(8.0)
        return np.where(is_comp, np.maximum(base, comp_floor), base)

    # Compute unpruned chain-rule joint log10 probabilities for context weighting:
    # Give BOS <s> the same mass as EOS </s> (~1 / avg_clause_len) rather than -10.2
    p1_mass = prob1.astype(np.float64).copy()
    p1_mass[BOS_ID] = max(float(prob1[EOS_ID]), -1.5)

    # Unpruned lookup tables for fast exact backoff discrepancy on orders 3..5
    # For unpruned ARPA, bow of context h of length o-1 is stored on order-(o-1) entry h!
    def build_unpruned_tables() -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        u1_ids = np.arange(V, dtype=np.uint64)
        return {
            2: (k2, p2, u1_ids, bow1),
            3: (k3, p3, k2, b2),
            4: (k4, p4, k3, b3),
        }

    unpruned_tables = build_unpruned_tables()
    UTIL_CHUNK = 8_000_000

    # Order 2 joint mass & utility
    c2_ctx = (k2 >> np.uint64(16)).astype(np.int64)
    c2_tgt = (k2 & np.uint64(0xFFFF)).astype(np.int64)
    joint2_f64 = p1_mass[c2_ctx] + p2.astype(np.float64)
    disc2 = np.abs(p2.astype(np.float64) - (bow1[c2_ctx].astype(np.float64) + prob1[c2_tgt].astype(np.float64)))
    boost2 = edge_boost(c2_ctx, c2_tgt, high_order=False).astype(np.float64)
    # Utility = P(h, w)^alpha * |log10 P_full - log10 P_bo|^beta * boost / order_cost
    util2 = (
        np.power(10.0, prob_alpha * joint2_f64) * np.power(disc2, disc_beta) * boost2 / order_costs[0]
    ).astype(np.float32)
    joint2_f32 = joint2_f64.astype(np.float32)
    del c2_ctx, c2_tgt, joint2_f64, disc2, boost2

    # Order 3 joint mass & utility (chunked to keep peak RAM low on 100M-300M ARPA models)
    util3 = np.empty(len(k3), dtype=np.float32)
    joint3_f32 = np.empty(len(k3), dtype=np.float32)
    for st in range(0, len(k3), UTIL_CHUNK):
        en = min(st + UTIL_CHUNK, len(k3))
        sl_k = k3[st:en]
        sl_p = p3[st:en].astype(np.float64)
        ctx = sl_k >> np.uint64(16)
        prev = (ctx & np.uint64(0xFFFF)).astype(np.int64)
        tgt = (sl_k & np.uint64(0xFFFF)).astype(np.int64)
        ctx_j, _ = _lookup_sorted_u64(k2, joint2_f32, ctx, default=-12.0)
        j_f64 = ctx_j.astype(np.float64) + sl_p
        joint3_f32[st:en] = j_f64.astype(np.float32)
        ctx_bow, _ = _lookup_sorted_u64(k2, b2, ctx, default=0.0)
        bo_p = eval_backoff_log10_vec(2, prev.astype(np.uint64), tgt.astype(np.uint64), prob1, unpruned_tables)
        disc = np.abs(sl_p - (ctx_bow.astype(np.float64) + bo_p.astype(np.float64)))
        boost = edge_boost(prev, tgt, high_order=True).astype(np.float64)
        util3[st:en] = (
            np.power(10.0, prob_alpha * j_f64) * np.power(disc, disc_beta) * boost / order_costs[1]
        ).astype(np.float32)
    del joint2_f32

    # Order 4 joint mass & utility (chunked)
    util4 = np.empty(len(k4), dtype=np.float32)
    joint4_f32 = np.empty(len(k4), dtype=np.float32)
    for st in range(0, len(k4), UTIL_CHUNK):
        en = min(st + UTIL_CHUNK, len(k4))
        sl_k = k4[st:en]
        sl_p = p4[st:en].astype(np.float64)
        ctx = sl_k >> np.uint64(16)
        prev = (ctx & np.uint64(0xFFFF)).astype(np.int64)
        tgt = (sl_k & np.uint64(0xFFFF)).astype(np.int64)
        ctx_j, _ = _lookup_sorted_u64(k3, joint3_f32, ctx, default=-14.0)
        j_f64 = ctx_j.astype(np.float64) + sl_p
        joint4_f32[st:en] = j_f64.astype(np.float32)
        ctx_bow, _ = _lookup_sorted_u64(k3, b3, ctx, default=0.0)
        bo_ctx = ctx & np.uint64(0xFFFFFFFF)
        bo_p = eval_backoff_log10_vec(3, bo_ctx, tgt.astype(np.uint64), prob1, unpruned_tables)
        disc = np.abs(sl_p - (ctx_bow.astype(np.float64) + bo_p.astype(np.float64)))
        boost = edge_boost(prev, tgt, high_order=True).astype(np.float64)
        util4[st:en] = (
            np.power(10.0, prob_alpha * j_f64) * np.power(disc, disc_beta) * boost / order_costs[2]
        ).astype(np.float32)
    del joint3_f32

    # Order 5 joint mass & utility (chunked)
    util5 = np.empty(len(h5), dtype=np.float32)
    for st in range(0, len(h5), UTIL_CHUNK):
        en = min(st + UTIL_CHUNK, len(h5))
        sl_h = h5[st:en]
        sl_w = w5[st:en]
        sl_p = p5[st:en].astype(np.float64)
        prev = (sl_h & np.uint64(0xFFFF)).astype(np.int64)
        tgt = sl_w.astype(np.int64)
        ctx_j, _ = _lookup_sorted_u64(k4, joint4_f32, sl_h, default=-16.0)
        j_f64 = ctx_j.astype(np.float64) + sl_p
        ctx_bow, _ = _lookup_sorted_u64(k4, b4, sl_h, default=0.0)
        bo_ctx = sl_h & np.uint64(0xFFFFFFFFFFFF)
        bo_p = eval_backoff_log10_vec(4, bo_ctx, tgt.astype(np.uint64), prob1, unpruned_tables)
        disc = np.abs(sl_p - (ctx_bow.astype(np.float64) + bo_p.astype(np.float64)))
        boost = edge_boost(prev, tgt, high_order=True).astype(np.float64)
        util5[st:en] = (
            np.power(10.0, prob_alpha * j_f64) * np.power(disc, disc_beta) * boost / order_costs[3]
        ).astype(np.float32)
    del joint4_f32

    if fmt == "tgrlm04" and second_entry_bonus > 1.0:
        util3 = _apply_ctx_amortization_bonus(k3 >> np.uint64(16), util3, second_entry_bonus)
        util4 = _apply_ctx_amortization_bonus(k4 >> np.uint64(16), util4, second_entry_bonus)
        util5 = _apply_ctx_amortization_bonus(h5, util5, second_entry_bonus)

    def estimate_bytes(ek2: np.ndarray, ek3: np.ndarray, ek4: np.ndarray, eh5: np.ndarray) -> int:
        if fmt == "tgrlm04":
            return compute_exact_tgrlm04_bytes(vocab_bytes, V, ek2, ek3, ek4, eh5)
        return compute_exact_bin_bytes(vocab_bytes, ek2, ek3, ek4, eh5)

    # Exact byte size of the unpruned model
    unpruned_bytes = estimate_bytes(k2, k3, k4, h5)
    target_bytes = int(target_mb * 1024 * 1024)
    print(
        f"[prune] Format={fmt} | Unpruned estimate: {unpruned_bytes / (1024 * 1024):.2f} MB "
        f"-> target: {target_mb:.2f} MB | costs={order_costs} | collide_hi={collide_boost_high}x "
        f"| bonus={second_entry_bonus} | orphan={orphan_mult}",
        flush=True,
    )

    def select_for_theta(theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        m2 = util2 >= theta
        m3 = util3 >= theta
        m4 = util4 >= theta
        m5 = util5 >= theta
        # For TGRLM04, filter marginal 4/5-grams whose suffix context is absent so we don't spend
        # 11 bytes on empty suffix-closure nodes unless the entry exceeds `orphan_mult * theta`.
        if fmt == "tgrlm04" and orphan_mult > 1.0:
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
        # Enforce strict topological prefix closure: 5 -> 4 -> 3 -> 2
        if np.any(m5):
            _mark_prefix_closure(k4, m4, h5[m5])
        if np.any(m4):
            _mark_prefix_closure(k3, m3, k4[m4] >> np.uint64(16))
        if np.any(m3):
            _mark_prefix_closure(k2, m2, k3[m3] >> np.uint64(16))
        est_bytes = estimate_bytes(k2[m2], k3[m3], k4[m4], h5[m5])
        return m2, m3, m4, m5, est_bytes

    if unpruned_bytes <= target_bytes:
        m2 = np.ones(len(k2), dtype=bool)
        m3 = np.ones(len(k3), dtype=bool)
        m4 = np.ones(len(k4), dtype=bool)
        m5 = np.ones(len(h5), dtype=bool)
        chosen_theta = 0.0
        est_bytes = unpruned_bytes
    else:
        # Log-space binary search on Stolcke threshold `theta`
        all_pos_max = max(
            float(util2.max()) if len(util2) else 1e-12,
            float(util3.max()) if len(util3) else 1e-12,
            float(util4.max()) if len(util4) else 1e-12,
            float(util5.max()) if len(util5) else 1e-12,
        )
        lo_log = math.log10(1e-13)
        hi_log = math.log10(max(all_pos_max, 1e-6))
        best_tuple = None
        best_err = float("inf")
        chosen_theta = 10.0 ** ((lo_log + hi_log) * 0.5)

        for step in range(18):
            mid_log = 0.5 * (lo_log + hi_log)
            theta = 10.0 ** mid_log
            m2, m3, m4, m5, b_est = select_for_theta(theta)
            err = abs(b_est - target_bytes)
            if err < best_err:
                best_err = err
                best_tuple = (m2, m3, m4, m5, b_est)
                chosen_theta = theta
            if b_est > target_bytes:
                lo_log = mid_log  # too big -> increase threshold
            else:
                hi_log = mid_log  # too small -> decrease threshold
            if err <= 128 * 1024:  # within 128 KB of target
                break

        assert best_tuple is not None
        m2, m3, m4, m5, est_bytes = best_tuple

    # Materialize surviving sorted n-gram arrays
    sk2, sp2 = k2[m2], p2[m2]
    sk3, sp3 = k3[m3], p3[m3]
    sk4, sp4 = k4[m4], p4[m4]
    sh5, sw5, sp5 = h5[m5], w5[m5], p5[m5]

    print(
        f"[prune] Selected theta={chosen_theta:.3e} | est_size={est_bytes / (1024 * 1024):.2f} MB | "
        f"N2={len(sk2):,} N3={len(sk3):,} N4={len(sk4):,} N5={len(sh5):,}",
        flush=True,
    )

    # Bottom-up exact Stolcke Backoff Renormalization (order 2 -> 3 -> 4 -> 5)
    t_renorm = time.perf_counter()
    # Order 2 context bows (context length 1 -> attached to order-2 blocks!)
    ctx2 = sk2 >> np.uint64(16)
    tgt2 = (sk2 & np.uint64(0xFFFF)).astype(np.int64)
    u_ctx2, bow_ctx2 = _compute_stolcke_bows_for_order(ctx2, sp2, prob1[tgt2])

    # Also update vocab unigram bow table for format consistency
    new_bow1 = np.zeros(V, dtype=np.float32)
    if len(u_ctx2) > 0:
        new_bow1[u_ctx2.astype(np.int64)] = bow_ctx2

    pruned_tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        2: (sk2, sp2, u_ctx2, bow_ctx2),
    }

    # Order 3 context bows (context length 2 -> attached to order-3 blocks!)
    ctx3 = sk3 >> np.uint64(16)
    tgt3 = (sk3 & np.uint64(0xFFFF)).astype(np.uint64)
    bo_p3 = eval_backoff_log10_vec(2, ctx3 & np.uint64(0xFFFF), tgt3, prob1, pruned_tables)
    u_ctx3, bow_ctx3 = _compute_stolcke_bows_for_order(ctx3, sp3, bo_p3)
    pruned_tables[3] = (sk3, sp3, u_ctx3, bow_ctx3)

    # Order 4 context bows (context length 3 -> attached to order-4 blocks!)
    ctx4 = sk4 >> np.uint64(16)
    tgt4 = (sk4 & np.uint64(0xFFFF)).astype(np.uint64)
    bo_p4 = eval_backoff_log10_vec(3, ctx4 & np.uint64(0xFFFFFFFF), tgt4, prob1, pruned_tables)
    u_ctx4, bow_ctx4 = _compute_stolcke_bows_for_order(ctx4, sp4, bo_p4)
    pruned_tables[4] = (sk4, sp4, u_ctx4, bow_ctx4)

    # Order 5 context bows (context length 4 -> attached to order-5 blocks!)
    bo_p5 = eval_backoff_log10_vec(4, sh5 & np.uint64(0xFFFFFFFFFFFF), sw5.astype(np.uint64), prob1, pruned_tables)
    u_ctx5, bow_ctx5 = _compute_stolcke_bows_for_order(sh5, sp5, bo_p5)

    print(
        f"[renorm] Exact Stolcke renorm complete in {time.perf_counter() - t_renorm:.1f}s "
        f"(total prune+renorm={time.perf_counter() - t0:.1f}s) | "
        f"blocks: B2={len(u_ctx2):,} B3={len(u_ctx3):,} B4={len(u_ctx4):,} B5={len(u_ctx5):,}",
        flush=True,
    )

    trie_ctx_counts = compute_tgrlm04_trie_counts(V, sk3, sk4, sh5)

    return {
        "vocab": vocab,
        "prob1": prob1,
        "bow1": new_bow1,
        "orders": {
            2: (sk2 >> np.uint64(16), (sk2 & np.uint64(0xFFFF)).astype(np.uint16), sp2, u_ctx2, bow_ctx2),
            3: (sk3 >> np.uint64(16), (sk3 & np.uint64(0xFFFF)).astype(np.uint16), sp3, u_ctx3, bow_ctx3),
            4: (sk4 >> np.uint64(16), (sk4 & np.uint64(0xFFFF)).astype(np.uint16), sp4, u_ctx4, bow_ctx4),
            5: (sh5, sw5.astype(np.uint16), sp5, u_ctx5, bow_ctx5),
        },
        "prune_meta": {
            "format": fmt,
            "theta": chosen_theta,
            "prob_alpha": prob_alpha,
            "disc_beta": disc_beta,
            "order_costs": list(order_costs),
            "collide_boost_high": collide_boost_high,
            "unpruned_bytes": int(unpruned_bytes),
            "estimated_bytes": int(est_bytes),
            "counts": {
                "1": len(vocab),
                "2": int(len(sk2)),
                "3": int(len(sk3)),
                "4": int(len(sk4)),
                "5": int(len(sh5)),
            },
            "blocks": {
                "2": int(len(u_ctx2)),
                "3": int(len(u_ctx3)),
                "4": int(len(u_ctx4)),
                "5": int(len(u_ctx5)),
            },
            "trie_ctx_counts": list(trie_ctx_counts),
        },
    }


# ---------------------------------------------------------------------------
# 5. TCSKNM03 v2 Writer (8-bit, qbytes=1)
# ---------------------------------------------------------------------------


def _fit_prob_quant(
    arr: np.ndarray,
    floor: float = -10.5,
    use_exact_min: bool = False,
    max_pmin: float | None = None,
) -> tuple[int, int, float, float]:
    """Fit 8-bit uniform quantization `(pmin_i32, pstep_u32, pmin, pstep)` for log10 probs."""
    if len(arr) == 0:
        lo_def = min(-6.0, max_pmin) if max_pmin is not None else -6.0
        pmin_i32 = int(round(lo_def * PMIN_SCALE))
        pstep_u32 = int(round(0.02 * STEP_DIV_V2))
        return pmin_i32, pstep_u32, pmin_i32 / PMIN_SCALE, pstep_u32 / STEP_DIV_V2
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return _fit_prob_quant(np.array([-6.0], dtype=np.float32), floor=floor, max_pmin=max_pmin)
    raw_lo = float(np.min(finite)) if use_exact_min else float(np.percentile(finite, 0.01))
    if max_pmin is not None:
        raw_lo = min(raw_lo, max_pmin)
    lo = max(floor, raw_lo)
    hi = min(-1e-5, float(np.max(finite)))
    if hi <= lo + 1e-4:
        hi = lo + 0.255
    pmin_i32 = int(round(lo * PMIN_SCALE))
    pmin = pmin_i32 / PMIN_SCALE
    pstep_f = max((hi - pmin) / 255.0, 1e-6)
    pstep_u32 = max(1, int(math.ceil(pstep_f * STEP_DIV_V2)))
    pstep = pstep_u32 / STEP_DIV_V2
    return pmin_i32, pstep_u32, pmin, pstep


def _fit_all_quants(pruned: dict[str, Any]) -> list[tuple[int, int, int, int, float, float, float, float]]:
    """Fit identical 8-bit quantization specs for orders 1..=5 across TCSKNM03 v2 & TGRLM04.

    Order 1 enforces `pmin <= -10.2` (`use_exact_min=True`) so `<unk>` (`-10.2`) and rare
    tail characters retain true `-9.5..-10.2` log10 unigrams without upward clamping.
    """
    vocab: list[str] = pruned["vocab"]
    prob1: np.ndarray = pruned["prob1"]
    orders = pruned["orders"]
    V = len(vocab)

    quant_specs: list[tuple[int, int, int, int, float, float, float, float]] = []
    p1_non_bos = prob1[np.arange(V) != BOS_ID]
    pmin1_i, pstep1_u, pmin1, pstep1 = _fit_prob_quant(
        p1_non_bos, floor=-10.8, use_exact_min=True, max_pmin=UNK_LOG10
    )
    bmin1_i, bstep1_u, bmin1, bstep1 = _fit_bow_quant(orders[2][4], floor=-4.5)
    quant_specs.append((pmin1_i, pstep1_u, bmin1_i, bstep1_u, pmin1, pstep1, bmin1, bstep1))

    for o in (2, 3, 4, 5):
        sp_o = orders[o][2]
        pmin_i, pstep_u, pmin, pstep = _fit_prob_quant(sp_o, floor=-9.5 if o == 2 else -8.0)
        if o < 5:
            next_bows = orders[o + 1][4]
            bmin_i, bstep_u, bmin, bstep = _fit_bow_quant(next_bows, floor=-4.5)
        else:
            bmin_i, bstep_u, bmin, bstep = 0, 0, 0.0, 0.0
        quant_specs.append((pmin_i, pstep_u, bmin_i, bstep_u, pmin, pstep, bmin, bstep))
    return quant_specs


def _fit_bow_quant(arr: np.ndarray, floor: float = -4.5) -> tuple[int, int, float, float]:
    """Fit 8-bit quantization for non-zero backoff weights (`q=0` reserved for `0.0`, `q=1..255`)."""
    if len(arr) == 0:
        return 0, 0, 0.0, 0.0
    nz = arr[np.isfinite(arr) & (np.abs(arr) >= 1e-6)]
    if len(nz) == 0:
        return 0, 0, 0.0, 0.0
    lo = max(floor, float(np.percentile(nz, 0.05)))
    hi = min(2.0, float(np.max(nz)))
    if hi <= lo + 1e-4:
        hi = lo + 0.254
    bmin_i32 = int(round(lo * PMIN_SCALE))
    bmin = bmin_i32 / PMIN_SCALE
    bstep_f = max((hi - bmin) / 254.0, 1e-6)
    bstep_u32 = max(1, int(math.ceil(bstep_f * STEP_DIV_V2)))
    bstep = bstep_u32 / STEP_DIV_V2
    return bmin_i32, bstep_u32, bmin, bstep


def _quantize_prob(arr: np.ndarray, pmin: float, pstep: float) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint8)
    q = np.rint((arr.astype(np.float64) - pmin) / pstep)
    return np.clip(q, 0, 255).astype(np.uint8)


def _quantize_bow(arr: np.ndarray, bmin: float, bstep: float) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint8)
    if bstep <= 0.0:
        return np.zeros(len(arr), dtype=np.uint8)
    is_zero = np.abs(arr) < 1e-6
    q = 1.0 + np.rint((arr.astype(np.float64) - bmin) / bstep)
    q = np.clip(q, 1, 255)
    return np.where(is_zero, 0, q).astype(np.uint8)


def write_tcsknm03_v2(pruned: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Compile pruned + Stolcke-renormalized 5-gram model to native `TCSKNM03` v2."""
    t0 = time.perf_counter()
    vocab: list[str] = pruned["vocab"]
    prob1: np.ndarray = pruned["prob1"]
    bow1: np.ndarray = pruned["bow1"]
    orders = pruned["orders"]

    V = len(vocab)
    assert V <= 65535, f"Vocab {V} exceeds u16 limit"
    assert vocab[EOS_ID] == EOS_TOKEN and vocab[BOS_ID] == BOS_TOKEN and vocab[UNK_ID] == UNK_TOKEN

    # Fit quantization parameters for orders 1..=5
    quant_specs = _fit_all_quants(pruned)

    # Quantize unigrams
    q_prob1 = _quantize_prob(prob1, quant_specs[0][4], quant_specs[0][5])
    q_prob1[BOS_ID] = 0
    q_bow1 = _quantize_bow(bow1, quant_specs[0][6], quant_specs[0][7])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dir_offsets = [0] * 4
    dir_blobs: list[bytearray] = [bytearray(NUM_BUCKETS * BUCKET_META_BYTES) for _ in range(4)]

    with out_path.open("wb") as fh:
        # Reserve header + 4 bucket directories up front (matches `sentence-fivegram-mobile.bin`)
        fh.write(b"\x00" * HEADER_SIZE)
        for o in range(4):
            dir_offsets[o] = fh.tell()
            fh.write(b"\x00" * (NUM_BUCKETS * BUCKET_META_BYTES))

        # Write vocab table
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

        # Write orders 2..=5 bucket by bucket: blocks immediately followed by sparse index!
        for ord_n in (2, 3, 4, 5):
            o_idx = ord_n - 2  # 0..3
            ctx_len = ord_n - 1  # 1..4
            ctx_arr, tgt_arr, prob_arr, u_ctx, bow_ctx = orders[ord_n]

            if len(ctx_arr) == 0:
                # Set all 256 buckets to safe empty metadata (`index_offset = HEADER_SIZE`)
                dblob = dir_blobs[o_idx]
                for b in range(NUM_BUCKETS):
                    struct.pack_into(
                        "<QQQIIQ",
                        dblob,
                        b * BUCKET_META_BYTES,
                        0,
                        0,
                        HEADER_SIZE,
                        0,
                        0,
                        0,
                    )
                continue

            q_probs = _quantize_prob(prob_arr, quant_specs[ord_n - 1][4], quant_specs[ord_n - 1][5])
            q_bows = _quantize_bow(bow_ctx, quant_specs[ord_n - 2][6], quant_specs[ord_n - 2][7])

            # Locate block boundaries in sorted `ctx_arr`
            is_start = np.empty(len(ctx_arr), dtype=bool)
            is_start[0] = True
            is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
            starts = np.flatnonzero(is_start)
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = len(ctx_arr)
            assert len(starts) == len(u_ctx), f"order {ord_n}: block mismatch {len(starts)} vs {len(u_ctx)}"

            # Unpack context IDs into (n_blocks, ctx_len) uint16 array
            ctx_u16 = np.empty((len(u_ctx), ctx_len), dtype=np.uint16)
            for j in range(ctx_len):
                shift = (ctx_len - 1 - j) * 16
                ctx_u16[:, j] = ((u_ctx >> np.uint64(shift)) & np.uint64(0xFFFF)).astype(np.uint16)

            # Group blocks by bucket = first_id % 256 (note: blocks within each bucket stay lexicographically sorted!)
            first_ids = ctx_u16[:, 0]
            buckets_of_blocks = (first_ids & np.uint16(255)).astype(np.int64)
            order_by_bucket = np.argsort(buckets_of_blocks, kind="stable")
            sorted_b = buckets_of_blocks[order_by_bucket]
            b_starts = np.searchsorted(sorted_b, np.arange(NUM_BUCKETS), side="left")
            b_ends = np.searchsorted(sorted_b, np.arange(NUM_BUCKETS), side="right")

            # Prepare structured successor array (target_u16, prob_q_u8) -> 3 bytes/entry!
            succ_dtype = np.dtype([("t", "<u2"), ("q", "u1")])
            succ_all = np.empty(len(tgt_arr), dtype=succ_dtype)
            succ_all["t"] = tgt_arr
            succ_all["q"] = q_probs
            succ_bytes_view = succ_all.view(np.uint8).reshape(-1, 3)

            dblob = dir_blobs[o_idx]
            ctx_fmt = "<" + "H" * ctx_len + "BH"
            idx_fmt = "<4HQ"

            for b in range(NUM_BUCKETS):
                bs = int(b_starts[b])
                be = int(b_ends[b])
                n_blk = be - bs
                if n_blk == 0:
                    struct.pack_into(
                        "<QQQIIQ",
                        dblob,
                        b * BUCKET_META_BYTES,
                        0,
                        0,
                        HEADER_SIZE,
                        0,
                        0,
                        0,
                    )
                    continue

                blk_indices = order_by_bucket[bs:be]
                bucket_blocks_start = fh.tell()
                out_chunks = bytearray()
                idx_chunks = bytearray()
                n_idx = 0
                total_entries_in_bucket = 0

                for local_i, bi in enumerate(blk_indices.tolist()):
                    blk_off = bucket_blocks_start + len(out_chunks)
                    s_i = int(starts[bi])
                    e_i = int(ends[bi])
                    cnt = e_i - s_i
                    total_entries_in_bucket += cnt
                    c_tuple = tuple(int(x) for x in ctx_u16[bi])
                    if local_i % INDEX_STRIDE == 0:
                        k4_pad = c_tuple + (0,) * (4 - ctx_len)
                        idx_chunks.extend(struct.pack(idx_fmt, k4_pad[0], k4_pad[1], k4_pad[2], k4_pad[3], blk_off))
                        n_idx += 1
                    out_chunks.extend(struct.pack(ctx_fmt, *c_tuple, int(q_bows[bi]), cnt))
                    out_chunks.extend(succ_bytes_view[s_i:e_i].tobytes())

                block_bytes = len(out_chunks)
                index_offset = bucket_blocks_start + block_bytes
                fh.write(out_chunks)
                fh.write(idx_chunks)

                struct.pack_into(
                    "<QQQIIQ",
                    dblob,
                    b * BUCKET_META_BYTES,
                    bucket_blocks_start,
                    block_bytes,
                    index_offset,
                    n_idx,
                    n_blk,
                    total_entries_in_bucket,
                )

        total_file_len = fh.tell()

        # Patch 256-byte header + 4 bucket directories at start of file
        hdr = bytearray(HEADER_SIZE)
        hdr[0:8] = MAGIC
        struct.pack_into("<I", hdr, 8, VERSION_V2)
        struct.pack_into("<I", hdr, 12, HEADER_SIZE)
        struct.pack_into("<Q", hdr, 16, total_file_len)
        struct.pack_into("<I", hdr, 24, MAX_ORDER)
        struct.pack_into("<I", hdr, 28, V)
        struct.pack_into("<I", hdr, 32, NUM_BUCKETS)
        struct.pack_into("<I", hdr, 36, INDEX_STRIDE)
        struct.pack_into("<Q", hdr, 40, vocab_offset)
        struct.pack_into("<Q", hdr, 48, vocab_bytes)
        struct.pack_into("<HHH", hdr, 56, UNK_ID, BOS_ID, EOS_ID)

        for o in range(4):
            struct.pack_into("<Q", hdr, 64 + o * 24, dir_offsets[o])

        for i in range(5):
            pmin_i, pstep_u, bmin_i, bstep_u = quant_specs[i][:4]
            struct.pack_into("<iIiI", hdr, 160 + i * 16, pmin_i, pstep_u, bmin_i, bstep_u)

        fh.seek(0)
        fh.write(hdr)
        for o in range(4):
            fh.seek(dir_offsets[o])
            fh.write(dir_blobs[o])

    elapsed = time.perf_counter() - t0
    print(
        f"[write] Compiled {out_path} ({total_file_len:,} bytes = {total_file_len / (1024 * 1024):.2f} MB) "
        f"in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "path": str(out_path),
        "total_bytes": int(total_file_len),
        "total_mb": round(total_file_len / (1024 * 1024), 3),
        "vocab_count": V,
        "vocab_bytes": vocab_bytes,
        "elapsed_sec": round(elapsed, 1),
        "quant": [
            {
                "order": i + 1,
                "pmin": round(quant_specs[i][4], 6),
                "pstep": round(quant_specs[i][5], 8),
                "bmin": round(quant_specs[i][6], 6),
                "bstep": round(quant_specs[i][7], 8),
            }
            for i in range(5)
        ],
    }


# ---------------------------------------------------------------------------
# 5b. TGRLM04 Reverse-History Context Trie Writer (8-bit, 384-byte Header)
# ---------------------------------------------------------------------------


def _rev_ctx_u64(ctx: np.ndarray, ctx_len: int) -> np.ndarray:
    """Reverse chronological u16 tokens packed in uint64:
    `(c_d, ..., c_2, c_1)` -> `(c_1, c_2, ..., c_d)`.
    """
    if len(ctx) == 0 or ctx_len == 1:
        return ctx.astype(np.uint64, copy=False)
    m16 = np.uint64(0xFFFF)
    if ctx_len == 2:
        c1 = ctx & m16
        c2 = (ctx >> np.uint64(16)) & m16
        return (c1 << np.uint64(16)) | c2
    if ctx_len == 3:
        c1 = ctx & m16
        c2 = (ctx >> np.uint64(16)) & m16
        c3 = (ctx >> np.uint64(32)) & m16
        return (c1 << np.uint64(32)) | (c2 << np.uint64(16)) | c3
    if ctx_len == 4:
        c1 = ctx & m16
        c2 = (ctx >> np.uint64(16)) & m16
        c3 = (ctx >> np.uint64(32)) & m16
        c4 = (ctx >> np.uint64(48)) & m16
        return (c1 << np.uint64(48)) | (c2 << np.uint64(32)) | (c3 << np.uint64(16)) | c4
    raise ValueError(f"Unsupported ctx_len: {ctx_len}")


def write_tgrlm04(pruned: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Compile pruned + Stolcke-renormalized 5-gram model to byte-exact `TGRLM04`
    Reverse-History Context Trie format.
    """
    t0 = time.perf_counter()
    vocab: list[str] = pruned["vocab"]
    prob1: np.ndarray = pruned["prob1"]
    orders = pruned["orders"]

    V = len(vocab)
    assert V <= 65535, f"Vocab {V} exceeds u16 limit"
    assert vocab[EOS_ID] == EOS_TOKEN and vocab[BOS_ID] == BOS_TOKEN and vocab[UNK_ID] == UNK_TOKEN

    quant_specs = _fit_all_quants(pruned)
    assert quant_specs[0][4] <= UNK_LOG10 + 1e-6, (
        f"Order-1 pmin {quant_specs[0][4]} must be <= {UNK_LOG10}"
    )

    q_prob1 = _quantize_prob(prob1, quant_specs[0][4], quant_specs[0][5])
    q_prob1[BOS_ID] = 0

    # Build reverse-packed context node sets per level with MANDATORY suffix closure:
    #   lvl=3 (d=4): all unique 5-gram contexts rev4(u_ctx5)
    #   lvl=2 (d=3): union(rev3(u_ctx4), lvl3_rkeys >> 16)
    #   lvl=1 (d=2): union(rev2(u_ctx3), lvl2_rkeys >> 16)
    #   lvl=0 (d=1): 0..V-1 (all vocab tokens in exact ID order!)
    u_rkey3 = np.sort(_rev_ctx_u64(orders[5][3], 4))
    u_rkey2_obs = np.sort(_rev_ctx_u64(orders[4][3], 3))
    u_rkey1_obs = np.sort(_rev_ctx_u64(orders[3][3], 2))

    rkey_lvl3 = u_rkey3
    if len(rkey_lvl3) > 0:
        rkey_lvl2 = np.union1d(u_rkey2_obs, rkey_lvl3 >> np.uint64(16))
    else:
        rkey_lvl2 = u_rkey2_obs

    if len(rkey_lvl2) > 0:
        rkey_lvl1 = np.union1d(u_rkey1_obs, rkey_lvl2 >> np.uint64(16))
    else:
        rkey_lvl1 = u_rkey1_obs

    rkey_lvl0 = np.arange(V, dtype=np.uint64)
    level_rkeys = [rkey_lvl0, rkey_lvl1, rkey_lvl2, rkey_lvl3]
    ctx_counts = [len(arr) for arr in level_rkeys]
    succ_counts = [len(orders[lvl + 2][0]) for lvl in range(4)]

    # Build child_starts[0..3] from sorted reverse keys (suffix closure guarantees exact parent hits!)
    child_starts_list: list[np.ndarray | None] = [None, None, None, None]
    for lvl in range(3):
        c_parent = ctx_counts[lvl]
        child_rk = level_rkeys[lvl + 1]
        if len(child_rk) == 0:
            child_starts_list[lvl] = np.zeros(c_parent + 1, dtype=np.uint32)
        else:
            parent_rk = child_rk >> np.uint64(16)
            if lvl == 0:
                p_idx = parent_rk.astype(np.int64)
                assert int(p_idx.max()) < V
            else:
                p_idx = np.searchsorted(level_rkeys[lvl], parent_rk)
                assert bool(np.all((p_idx < c_parent) & (level_rkeys[lvl][p_idx] == parent_rk))), (
                    f"Suffix closure violated at lvl {lvl + 1}"
                )
            # Parent indices are non-decreasing because child_rk is sorted ascending
            assert bool(np.all(p_idx[:-1] <= p_idx[1:])), f"Non-monotonic parent order at lvl {lvl + 1}"
            counts = np.bincount(p_idx, minlength=c_parent)
            cs = np.empty(c_parent + 1, dtype=np.uint32)
            cs[0] = 0
            np.cumsum(counts, dtype=np.uint32, out=cs[1:])
            assert int(cs[-1]) == len(child_rk)
            child_starts_list[lvl] = cs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    level_offsets: list[tuple[int, int, int, int, int]] = []
    succ_dtype = np.dtype([("t", "<u2"), ("q", "u1")])

    with out_path.open("wb") as fh:
        # Reserve 384-byte header
        fh.write(b"\x00" * TGRLM04_HEADER_SIZE)

        # Write vocab table immediately at offset 384
        vocab_offset = fh.tell()
        assert vocab_offset == TGRLM04_HEADER_SIZE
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
            ord_n = lvl + 2
            ctx_len = lvl + 1
            rk_nodes = level_rkeys[lvl]
            n_nodes = ctx_counts[lvl]
            ctx_arr, tgt_arr, prob_arr, u_ctx, bow_ctx = orders[ord_n]

            # 1. ext_tok (<H): 0 when lvl == 0, else (rk_nodes & 0xFFFF) as <u2
            if lvl == 0:
                ext_tok_off = 0
            else:
                ext_tok = (rk_nodes & np.uint64(0xFFFF)).astype("<u2")
                ext_tok_off = write_aligned(ext_tok.tobytes())

            # 2. bow (u8): 0 -> 0.0, 1..255 -> quant[lvl]
            bow_arr = np.zeros(n_nodes, dtype=np.uint8)
            if len(u_ctx) > 0:
                q_bows = _quantize_bow(bow_ctx, quant_specs[lvl][6], quant_specs[lvl][7])
                obs_rk = _rev_ctx_u64(u_ctx, ctx_len)
                if lvl == 0:
                    obs_idx = obs_rk.astype(np.int64)
                else:
                    obs_idx = np.searchsorted(rk_nodes, obs_rk)
                    assert bool(np.all((obs_idx < n_nodes) & (rk_nodes[obs_idx] == obs_rk)))
                bow_arr[obs_idx] = q_bows
            bow_off = write_aligned(bow_arr.tobytes())

            # 3. succ_starts (<I) and succ_data (<HB)
            n_succ = len(ctx_arr)
            if n_succ == 0:
                succ_starts = np.zeros(n_nodes + 1, dtype="<u4")
                succ_starts_off = write_aligned(succ_starts.tobytes())
                cs_arr = child_starts_list[lvl]
                if lvl < 3:
                    assert cs_arr is not None
                    child_starts_off = write_aligned(cs_arr.astype("<u4", copy=False).tobytes())
                else:
                    child_starts_off = 0
                succ_data_off = write_aligned(b"")
            else:
                q_probs = _quantize_prob(prob_arr, quant_specs[lvl + 1][4], quant_specs[lvl + 1][5])
                if lvl == 0:
                    node_of_entry = ctx_arr.astype(np.int64)
                    # ctx_arr is already sorted by (ctx, tgt)!
                    t_sorted = tgt_arr
                    q_sorted = q_probs
                else:
                    # Map each unique chronological block `u_ctx` -> trie node index, then expand via block lengths
                    is_start = np.empty(n_succ, dtype=bool)
                    is_start[0] = True
                    is_start[1:] = ctx_arr[1:] != ctx_arr[:-1]
                    starts = np.flatnonzero(is_start)
                    ends = np.empty_like(starts)
                    ends[:-1] = starts[1:]
                    ends[-1] = n_succ
                    blk_lens = ends - starts
                    obs_rk = _rev_ctx_u64(u_ctx, ctx_len)
                    blk_node_idx = np.searchsorted(rk_nodes, obs_rk)
                    assert len(blk_node_idx) == len(blk_lens)
                    node_of_entry = np.repeat(blk_node_idx, blk_lens)
                    # Sort entries by (node_idx, target_id)
                    perm = np.lexsort((tgt_arr, node_of_entry))
                    node_of_entry = node_of_entry[perm]
                    t_sorted = tgt_arr[perm]
                    q_sorted = q_probs[perm]

                # Verify strictly ascending target_id within every node
                if n_succ > 1:
                    same_node = node_of_entry[1:] == node_of_entry[:-1]
                    assert bool(np.all((~same_node) | (t_sorted[1:] > t_sorted[:-1]))), (
                        f"Duplicate or unsorted target_id in TGRLM04 lvl {lvl}"
                    )

                s_cnts = np.bincount(node_of_entry, minlength=n_nodes)
                succ_starts = np.empty(n_nodes + 1, dtype="<u4")
                succ_starts[0] = 0
                np.cumsum(s_cnts, dtype="<u4", out=succ_starts[1:])
                assert int(succ_starts[-1]) == n_succ
                succ_starts_off = write_aligned(succ_starts.tobytes())

                # 4. child_starts (<I): 0 when lvl == 3
                if lvl < 3:
                    cs_arr = child_starts_list[lvl]
                    assert cs_arr is not None
                    child_starts_off = write_aligned(cs_arr.astype("<u4", copy=False).tobytes())
                else:
                    child_starts_off = 0

                # 5. succ_data (<HB, 3 bytes/entry)
                succ_rec = np.empty(n_succ, dtype=succ_dtype)
                succ_rec["t"] = t_sorted
                succ_rec["q"] = q_sorted
                succ_data_off = write_aligned(succ_rec.tobytes())

            level_offsets.append(
                (ext_tok_off, bow_off, succ_starts_off, child_starts_off, succ_data_off)
            )

        total_file_len = fh.tell()

        # Patch 384-byte TGRLM04 header
        hdr = bytearray(TGRLM04_HEADER_SIZE)
        hdr[0:8] = TGRLM04_MAGIC
        struct.pack_into("<I", hdr, 8, TGRLM04_VERSION)
        struct.pack_into("<I", hdr, 12, TGRLM04_HEADER_SIZE)
        struct.pack_into("<Q", hdr, 16, total_file_len)
        struct.pack_into("<I", hdr, 24, MAX_ORDER)
        struct.pack_into("<I", hdr, 28, V)
        struct.pack_into("<HHHH", hdr, 32, UNK_ID, BOS_ID, EOS_ID, 0)
        struct.pack_into("<QQ", hdr, 40, vocab_offset, vocab_bytes)
        struct.pack_into("<4I", hdr, 56, *ctx_counts)
        struct.pack_into("<4I", hdr, 72, *succ_counts)
        for i in range(5):
            pmin_i, pstep_u, bmin_i, bstep_u = quant_specs[i][:4]
            struct.pack_into("<iIiI", hdr, 88 + i * 16, pmin_i, pstep_u, bmin_i, bstep_u)
        for lvl in range(4):
            base = TGRLM04_LEVEL_DESC_OFFSET + lvl * TGRLM04_LEVEL_DESC_BYTES
            struct.pack_into("<5Q", hdr, base, *level_offsets[lvl])

        fh.seek(0)
        fh.write(hdr)

    elapsed = time.perf_counter() - t0
    print(
        f"[write] Compiled TGRLM04 {out_path} ({total_file_len:,} bytes = {total_file_len / (1024 * 1024):.2f} MB) "
        f"in {elapsed:.1f}s | ctx={ctx_counts} succ={succ_counts}",
        flush=True,
    )
    return {
        "format": "tgrlm04",
        "path": str(out_path),
        "total_bytes": int(total_file_len),
        "total_mb": round(total_file_len / (1024 * 1024), 3),
        "vocab_count": V,
        "vocab_bytes": vocab_bytes,
        "ctx_counts": ctx_counts,
        "succ_counts": succ_counts,
        "elapsed_sec": round(elapsed, 1),
        "quant": [
            {
                "order": i + 1,
                "pmin": round(quant_specs[i][4], 6),
                "pstep": round(quant_specs[i][5], 8),
                "bmin": round(quant_specs[i][6], 6),
                "bstep": round(quant_specs[i][7], 8),
            }
            for i in range(5)
        ],
    }


# ---------------------------------------------------------------------------
# 6. Pure-Python `TCSKNM03` v2 & `TGRLM04` Readers (Exact Parity with `fivegram.rs`)
# ---------------------------------------------------------------------------


class TCSKNM03Reader:
    """Exact mirror of `crates/tiger-core/src/fivegram.rs` for validation & scoring."""

    def __init__(self, path: Path) -> None:
        self._fh = path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        d = self._mm
        if len(d) < HEADER_SIZE or d[0:8] != MAGIC:
            raise ValueError("Invalid TCSKNM03 magic header")
        version = struct.unpack_from("<I", d, 8)[0]
        if version not in (1, 2):
            raise ValueError(f"Unsupported TCSKNM03 version: {version}")
        hdr_size = struct.unpack_from("<I", d, 12)[0]
        declared_len = struct.unpack_from("<Q", d, 16)[0]
        max_order = struct.unpack_from("<I", d, 24)[0]
        num_buckets = struct.unpack_from("<I", d, 32)[0]
        if hdr_size != HEADER_SIZE or declared_len != len(d) or max_order != 5 or num_buckets != 256:
            raise ValueError("Invalid TCSKNM03 header layout")

        self.version = version
        self.qbytes = 1 if version == 2 else 2
        step_div = 1e9 if version == 2 else 1e12
        self.vocab_count = struct.unpack_from("<I", d, 28)[0]
        self.index_stride = struct.unpack_from("<I", d, 36)[0]
        vocab_offset = struct.unpack_from("<Q", d, 40)[0]
        vocab_bytes = struct.unpack_from("<Q", d, 48)[0]
        self.unknown_id, self.bos_id, self.eos_id = struct.unpack_from("<HHH", d, 56)
        if self.index_stride == 0 or vocab_offset + vocab_bytes > len(d):
            raise ValueError("Invalid TCSKNM03 vocab bounds")

        self.dirs: list[list[tuple[int, int, int]]] = []
        dir_bytes = 256 * BUCKET_META_BYTES
        for o in range(4):
            dir_off = struct.unpack_from("<Q", d, 64 + o * 24)[0]
            if dir_off + dir_bytes > len(d):
                raise ValueError("Invalid TCSKNM03 directory bounds")
            min_block_bytes = (o + 1) * 2 + self.qbytes + 2
            buckets = []
            for b in range(256):
                p = dir_off + b * BUCKET_META_BYTES
                idx_off = struct.unpack_from("<Q", d, p + 16)[0]
                idx_cnt = struct.unpack_from("<I", d, p + 24)[0]
                blk_cnt = struct.unpack_from("<I", d, p + 28)[0]
                if idx_off + idx_cnt * INDEX_ENTRY_BYTES > len(d):
                    raise ValueError("Invalid TCSKNM03 bucket index bounds")
                min_blk_total = blk_cnt * min_block_bytes
                if min_blk_total > len(d) or (idx_cnt > 0 and min_blk_total > idx_off):
                    raise ValueError("Invalid TCSKNM03 bucket block bounds")
                buckets.append((idx_off, idx_cnt, blk_cnt))
            self.dirs.append(buckets)

        self.quant: list[tuple[float, float, float, float]] = []
        for i in range(5):
            pmin_i, pstep_u, bmin_i, bstep_u = struct.unpack_from("<iIiI", d, 160 + i * 16)
            self.quant.append((pmin_i / 1e7, pstep_u / step_div, bmin_i / 1e7, bstep_u / step_div))

        # Parse vocab table
        vb = d[vocab_offset : vocab_offset + vocab_bytes]
        pos = 0
        self.cp2id: dict[int, int] = {}
        self.unigram_log10: list[float] = []
        for vid in range(self.vocab_count):
            tlen = struct.unpack_from("<H", vb, pos)[0]
            pos += 2
            tok_bytes = vb[pos : pos + tlen]
            pos += tlen
            qp = vb[pos] if self.qbytes == 1 else struct.unpack_from("<H", vb, pos)[0]
            pos += 2 * self.qbytes
            pmin0, pstep0, _, _ = self.quant[0]
            self.unigram_log10.append(pmin0 + qp * pstep0)
            try:
                s = tok_bytes.decode("utf-8")
                if len(s) == 1:
                    self.cp2id[ord(s)] = vid
            except UnicodeDecodeError:
                pass

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def id_of(self, cp: int) -> int:
        if cp == BOS_CP:
            return self.bos_id
        if cp == EOS_CP:
            return self.eos_id
        return self.cp2id.get(cp, self.unknown_id)

    def _lookup(self, order: int, ids: tuple[int, ...], target: int) -> tuple[float, float, bool] | None:
        o = order - 2
        idx_off, idx_cnt, blk_cnt = self.dirs[o][ids[0] % 256]
        if blk_cnt == 0 or idx_cnt == 0:
            return None
        d = self._mm
        ctx_len = order - 1
        lo, hi = 0, idx_cnt
        while lo < hi:
            mid = (lo + hi) // 2
            p = idx_off + mid * INDEX_ENTRY_BYTES
            k = struct.unpack_from(f"<{ctx_len}H", d, p)
            if k <= ids:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return None
        entry = lo - 1
        ip = idx_off + entry * INDEX_ENTRY_BYTES
        offset = struct.unpack_from("<Q", d, ip + 8)[0]
        finish = (
            struct.unpack_from("<Q", d, ip + INDEX_ENTRY_BYTES + 8)[0]
            if entry + 1 < idx_cnt
            else idx_off
        )
        if offset > finish or finish > len(d):
            return None

        qb = self.qbytes
        succ_bytes = 2 + qb
        block_hdr = ctx_len * 2 + qb + 2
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
                    v = struct.unpack_from("<H", d, succ + mid * succ_bytes)[0]
                    if v < target:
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
            elif k > ids:
                return None
            pos = succ_end
        return None

    def step_ln_prob(self, history: list[int], cp: int) -> float:
        target = self.id_of(cp)
        h = history[-4:]
        ids_full = [self.id_of(x) for x in h]
        n = len(ids_full)
        total_log10 = 0.0
        for ctx_len in range(n, 0, -1):
            sl = tuple(ids_full[n - ctx_len : n])
            res = self._lookup(ctx_len + 1, sl, target)
            if res is not None:
                p, bow, observed = res
                if observed:
                    return (total_log10 + p) * LN10
                total_log10 += bow
        uni = self.unigram_log10[target] if target < len(self.unigram_log10) else -8.0
        return (total_log10 + uni) * LN10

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


class TGRLM04Reader:
    """Byte-exact pure-Python reader for `TGRLM04` Reverse-History Context Trie."""

    def __init__(self, path: Path) -> None:
        self._fh = path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        d = self._mm
        if len(d) < TGRLM04_HEADER_SIZE or d[0:8] != TGRLM04_MAGIC:
            raise ValueError("Invalid TGRLM04 magic header")
        version = struct.unpack_from("<I", d, 8)[0]
        hdr_size = struct.unpack_from("<I", d, 12)[0]
        declared_len = struct.unpack_from("<Q", d, 16)[0]
        max_order = struct.unpack_from("<I", d, 24)[0]
        if version != TGRLM04_VERSION or hdr_size != TGRLM04_HEADER_SIZE or declared_len != len(d) or max_order != 5:
            raise ValueError("Invalid TGRLM04 header layout")

        self.version = version
        self.vocab_count = struct.unpack_from("<I", d, 28)[0]
        self.unknown_id, self.bos_id, self.eos_id, self.flags = struct.unpack_from("<HHHH", d, 32)
        vocab_offset, vocab_bytes = struct.unpack_from("<QQ", d, 40)
        if vocab_offset != TGRLM04_HEADER_SIZE or vocab_offset + vocab_bytes > len(d):
            raise ValueError("Invalid TGRLM04 vocab bounds")

        self.ctx_counts = list(struct.unpack_from("<4I", d, 56))
        self.succ_counts = list(struct.unpack_from("<4I", d, 72))
        if self.ctx_counts[0] != self.vocab_count:
            raise ValueError(f"TGRLM04 ctx_counts[0]={self.ctx_counts[0]} != vocab_count={self.vocab_count}")

        self.quant: list[tuple[float, float, float, float]] = []
        for i in range(5):
            pmin_i, pstep_u, bmin_i, bstep_u = struct.unpack_from("<iIiI", d, 88 + i * 16)
            self.quant.append((pmin_i / 1e7, pstep_u / 1e9, bmin_i / 1e7, bstep_u / 1e9))

        self.levels: list[tuple[int, int, int, int, int]] = []
        for lvl in range(4):
            base = TGRLM04_LEVEL_DESC_OFFSET + lvl * TGRLM04_LEVEL_DESC_BYTES
            ext_off, bow_off, succ_st_off, child_st_off, succ_data_off = struct.unpack_from("<5Q", d, base)
            c = self.ctx_counts[lvl]
            s = self.succ_counts[lvl]
            if lvl == 0 and ext_off != 0:
                raise ValueError("TGRLM04 lvl 0 ext_tok_offset must be 0")
            if lvl > 0 and (ext_off % 4 != 0 or ext_off + c * 2 > len(d)):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} ext_tok bounds")
            if bow_off % 4 != 0 or bow_off + c > len(d):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} bow bounds")
            if succ_st_off % 4 != 0 or succ_st_off + (c + 1) * 4 > len(d):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} succ_starts bounds")
            if struct.unpack_from("<I", d, succ_st_off)[0] != 0:
                raise ValueError(f"TGRLM04 lvl {lvl} succ_starts[0] != 0")
            if struct.unpack_from("<I", d, succ_st_off + c * 4)[0] != s:
                raise ValueError(f"TGRLM04 lvl {lvl} succ_starts[end] != succ_counts")
            if lvl == 3:
                if child_st_off != 0:
                    raise ValueError("TGRLM04 lvl 3 child_starts_offset must be 0")
            else:
                if child_st_off % 4 != 0 or child_st_off + (c + 1) * 4 > len(d):
                    raise ValueError(f"Invalid TGRLM04 lvl {lvl} child_starts bounds")
                if struct.unpack_from("<I", d, child_st_off)[0] != 0:
                    raise ValueError(f"TGRLM04 lvl {lvl} child_starts[0] != 0")
                if struct.unpack_from("<I", d, child_st_off + c * 4)[0] != self.ctx_counts[lvl + 1]:
                    raise ValueError(f"TGRLM04 lvl {lvl} child_starts[end] != ctx_counts[lvl+1]")
            if succ_data_off % 4 != 0 or succ_data_off + s * 3 > len(d):
                raise ValueError(f"Invalid TGRLM04 lvl {lvl} succ_data bounds")
            self.levels.append((ext_off, bow_off, succ_st_off, child_st_off, succ_data_off))

        # Parse vocab table
        vb = d[vocab_offset : vocab_offset + vocab_bytes]
        pos = 0
        self.cp2id: dict[int, int] = {}
        self.unigram_log10: list[float] = []
        pmin0, pstep0, _, _ = self.quant[0]
        for vid in range(self.vocab_count):
            tlen = struct.unpack_from("<H", vb, pos)[0]
            pos += 2
            tok_bytes = vb[pos : pos + tlen]
            pos += tlen
            qp = vb[pos]
            pos += 2  # prob_q + pad 0
            self.unigram_log10.append(pmin0 + qp * pstep0)
            try:
                s = tok_bytes.decode("utf-8")
                if len(s) == 1:
                    self.cp2id[ord(s)] = vid
            except UnicodeDecodeError:
                pass

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def id_of(self, cp: int) -> int:
        if cp == BOS_CP:
            return self.bos_id
        if cp == EOS_CP:
            return self.eos_id
        return self.cp2id.get(cp, self.unknown_id)

    def _find_child(self, parent_lvl: int, parent_node: int, ext_tok: int) -> int | None:
        d = self._mm
        child_st_off = self.levels[parent_lvl][3]
        lo, hi = struct.unpack_from("<II", d, child_st_off + parent_node * 4)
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
        succ_st_off = self.levels[lvl][2]
        succ_data_off = self.levels[lvl][4]
        lo, hi = struct.unpack_from("<II", d, succ_st_off + node * 4)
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
        h = history[-4:]
        ids_full = [self.id_of(x) for x in h]
        n = len(ids_full)

        nodes: list[int] = []
        if n >= 1:
            c1 = ids_full[n - 1]
            if c1 < self.ctx_counts[0]:
                nodes.append(c1)
                cur = c1
                for lvl in range(1, n):
                    ext = ids_full[n - 1 - lvl]
                    nxt = self._find_child(lvl - 1, cur, ext)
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


def open_lm_reader(bin_path: Path) -> TCSKNM03Reader | TGRLM04Reader:
    """Auto-detect `TGRLM04` vs `TCSKNM03` binary magic and open the matching reader."""
    with bin_path.open("rb") as fh:
        magic = fh.read(8)
    if magic == TGRLM04_MAGIC:
        return TGRLM04Reader(bin_path)
    if magic == MAGIC:
        return TCSKNM03Reader(bin_path)
    raise ValueError(f"Unknown LM binary magic: {magic!r}")


def evaluate_diagnostic_pairs(bin_path: Path, pairs: list[tuple[str, str]] = DIAGNOSTIC_PAIRS) -> dict[str, Any]:
    """Verify binary readability and evaluate all diagnostic pairs."""
    reader = open_lm_reader(bin_path)
    try:
        results = []
        passed = 0
        for good, bad in pairs:
            s_good = reader.score_sentence_ln(good, include_eos=True)
            s_bad = reader.score_sentence_ln(bad, include_eos=True)
            s_good_noeos = reader.score_sentence_ln(good, include_eos=False)
            s_bad_noeos = reader.score_sentence_ln(bad, include_eos=False)
            margin = s_good - s_bad
            ok = margin > 0.0
            if ok:
                passed += 1
            results.append(
                {
                    "good": good,
                    "bad": bad,
                    "ln_good": round(s_good, 4),
                    "ln_bad": round(s_bad, 4),
                    "margin_ln": round(margin, 4),
                    "margin_noeos_ln": round(s_good_noeos - s_bad_noeos, 4),
                    "passed": ok,
                }
            )
        return {
            "passed": passed,
            "total": len(pairs),
            "all_passed": passed == len(pairs),
            "pairs": results,
        }
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# 7. Fast Local Synthetic Self-Test (< 1s)
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    """Synthetic 5-gram ARPA -> prune -> Stolcke renorm -> TCSKNM03 v2 & TGRLM04 parity check (< 1s)."""
    t0 = time.perf_counter()
    synthetic_arpa = """\\data\\
ngram 1=9
ngram 2=8
ngram 3=6
ngram 4=4
ngram 5=2

\\1-grams:
-1.2000\t</s>
-99.0000\t<s>\t-0.3000
-4.5000\t<unk>
-1.5000\t缓\t-0.2500
-1.4000\t存\t-0.2200
-1.6000\t行\t-0.2000
-1.8000\t伪\t-0.1800
-1.7000\t共\t-0.1500
-1.9000\t享\t-0.1000

\\2-grams:
-0.6000\t<s> 缓\t-0.2000
-0.4500\t缓 存\t-0.1800
-0.7000\t存 行\t-0.1500
-0.8000\t行 伪\t-0.1200
-0.3500\t伪 共\t-0.1000
-0.2500\t共 享\t-0.0800
-0.5000\t享 </s>
-2.8000\t缓 行

\\3-grams:
-0.4000\t<s> 缓 存\t-0.1500
-0.5500\t缓 存 行\t-0.1200
-0.6500\t存 行 伪\t-0.1000
-0.3000\t行 伪 共\t-0.0800
-0.2000\t伪 共 享\t-0.0500
-0.4500\t共 享 </s>

\\4-grams:
-0.3500\t<s> 缓 存 行\t-0.1000
-0.4500\t缓 存 行 伪\t-0.0800
-0.2500\t存 行 伪 共\t-0.0600
-0.1800\t行 伪 共 享

\\5-grams:
-0.3000\t<s> 缓 存 行 伪
-0.1500\t缓 存 行 伪 共

\\end\\
"""
    with tempfile.TemporaryDirectory(prefix="tiger_fg_selftest_") as td:
        td_p = Path(td)
        arpa_p = td_p / "synth.arpa"
        bin_tc_p = td_p / "synth_tc.bin"
        bin_tr_p = td_p / "synth_tr.bin"
        arpa_p.write_text(synthetic_arpa, encoding="utf-8")

        model = parse_arpa_to_numpy(arpa_p, allowed_chars=None, max_vocab=1000)
        tiger_meta = {
            "char_boost": {"缓": 5.0, "存": 5.0, "伪": 5.0},
            "collided_common_chars": {"缓", "存", "伪"},
            "compound_edges": {("缓", "存"), ("存", "行"), ("伪", "共"), ("共", "享")},
        }
        pruned_tc = prune_and_renormalize(model, tiger_meta, target_mb=1.0, fmt="tcsknm03")
        wmeta_tc = write_tcsknm03_v2(pruned_tc, bin_tc_p)
        assert (
            pruned_tc["prune_meta"]["estimated_bytes"] == wmeta_tc["total_bytes"]
        ), f"TCSKNM03 byte estimate mismatch: {pruned_tc['prune_meta']['estimated_bytes']} vs {wmeta_tc['total_bytes']}"

        pruned_tr = prune_and_renormalize(model, tiger_meta, target_mb=1.0, fmt="tgrlm04")
        wmeta_tr = write_tgrlm04(pruned_tr, bin_tr_p)
        assert (
            pruned_tr["prune_meta"]["estimated_bytes"] == wmeta_tr["total_bytes"]
        ), f"TGRLM04 byte estimate mismatch: {pruned_tr['prune_meta']['estimated_bytes']} vs {wmeta_tr['total_bytes']}"

        r_tc = TCSKNM03Reader(bin_tc_p)
        r_tr = TGRLM04Reader(bin_tr_p)
        try:
            assert r_tc.vocab_count == 9 and r_tr.vocab_count == 9
            assert r_tr.bos_id == BOS_ID and r_tr.eos_id == EOS_ID and r_tr.unknown_id == UNK_ID
            assert r_tr.quant[0][0] <= UNK_LOG10 + 1e-6, f"quant[0] pmin too high: {r_tr.quant[0][0]}"
            assert abs(r_tr.unigram_log10[UNK_ID] - UNK_LOG10) < 0.05, (
                f"<unk> unigram clamped: {r_tr.unigram_log10[UNK_ID]}"
            )

            p_obs5 = r_tr.step_ln_prob([ord("缓"), ord("存"), ord("行"), ord("伪")], ord("共"))
            expected_obs5 = -0.15 * LN10
            assert abs(p_obs5 - expected_obs5) < 0.08, f"obs5 mismatch: {p_obs5} vs {expected_obs5}"

            p_good = r_tr.score_sentence_ln("缓存行伪共享")
            p_bad = r_tr.score_sentence_ln("享共伪行存缓")
            assert math.isfinite(p_good) and math.isfinite(p_bad)
            assert p_good > p_bad, f"Expected good > bad: {p_good} vs {p_bad}"

            p_oov = r_tr.step_ln_prob([BOS_CP], ord("饕"))
            assert math.isfinite(p_oov)
            assert abs(r_tc.score_sentence_ln("缓存行伪共享") - p_good) < 1e-12
        finally:
            r_tc.close()
            r_tr.close()

        # Richer synthetic 5-gram ARPA with explicit suffix-closure gaps + 500 random parity queries!
        rng = random.Random(20261205)
        chars_p = [chr(0x4E00 + i) for i in range(48)]
        lines1 = ["-1.2000\t</s>", "-99.0000\t<s>\t-0.1500", "-6.0000\t<unk>"]
        for i, ch in enumerate(chars_p):
            lines1.append(f"{-1.6 - i * 0.14:.4f}\t{ch}\t-0.1200")
        s2: set[tuple[str, str]] = set()
        s3: set[tuple[str, str, str]] = set()
        s4: set[tuple[str, str, str, str]] = set()
        s5: set[tuple[str, str, str, str, str]] = set()

        # Construct 60 random 5-gram chains; intentionally omit some 4-gram and 3-gram suffixes to force
        # suffix-closure dummy nodes at lvl=1 and lvl=2 in TGRLM04!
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
            s5.add(tuple(seq))  # type: ignore[arg-type]

        # Add extra random bigrams/trigrams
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

        parity_arpa = (
            "\\data\\\n"
            f"ngram 1={len(lines1)}\nngram 2={len(l2)}\nngram 3={len(l3)}\n"
            f"ngram 4={len(l4)}\nngram 5={len(l5)}\n\n"
            "\\1-grams:\n" + "\n".join(lines1) + "\n\n"
            "\\2-grams:\n" + "\n".join(l2) + "\n\n"
            "\\3-grams:\n" + "\n".join(l3) + "\n\n"
            "\\4-grams:\n" + "\n".join(l4) + "\n\n"
            "\\5-grams:\n" + "\n".join(l5) + "\n\n\\end\\\n"
        )
        par_arpa_p = td_p / "parity.arpa"
        par_tc_p = td_p / "parity_tc.bin"
        par_tr_p = td_p / "parity_tr.bin"
        par_arpa_p.write_text(parity_arpa, encoding="utf-8")

        m_par = parse_arpa_to_numpy(par_arpa_p, allowed_chars=None, max_vocab=1000)
        # Prune once so both formats encode the EXACT same surviving n-gram set & Stolcke bows
        p_par = prune_and_renormalize(m_par, {}, target_mb=1.0, fmt="tgrlm04")
        w_par_tc = write_tcsknm03_v2(p_par, par_tc_p)
        w_par_tr = write_tgrlm04(p_par, par_tr_p)
        assert p_par["prune_meta"]["estimated_bytes"] == w_par_tr["total_bytes"], (
            f"TGRLM04 parity byte estimate mismatch: {p_par['prune_meta']['estimated_bytes']} vs {w_par_tr['total_bytes']}"
        )
        # Verify suffix closure materialized extra dummy nodes at lvl=2 beyond observed 4-gram blocks!
        assert w_par_tr["ctx_counts"][2] > p_par["prune_meta"]["blocks"]["4"], (
            "Expected suffix closure to create intermediate lvl=2 nodes!"
        )

        rt_tc = TCSKNM03Reader(par_tc_p)
        rt_tr = TGRLM04Reader(par_tr_p)
        max_abs_diff = 0.0
        try:
            pool_cps = [BOS_CP, EOS_CP, ord("饕")] + [ord(c) for c in chars_p]
            # Mix observed 5-gram prefixes, partial matches, OOVs, and random 0..5-token histories
            s5_list = sorted(s5)
            for qi in range(500):
                if qi < len(s5_list):
                    a, b, c, d, e = s5_list[qi]
                    hist = [ord(a), ord(b), ord(c), ord(d)]
                    tgt = ord(e)
                elif qi < 2 * len(s5_list):
                    a, b, c, d, _ = s5_list[qi - len(s5_list)]
                    hist = [ord(a), ord(b), ord(c), ord(d)]
                    tgt = rng.choice(pool_cps)
                else:
                    hlen = rng.randint(0, 5)
                    hist = [rng.choice(pool_cps) for _ in range(hlen)]
                    tgt = rng.choice(pool_cps)
                v_tc = rt_tc.step_ln_prob(hist, tgt)
                v_tr = rt_tr.step_ln_prob(hist, tgt)
                diff = abs(v_tc - v_tr)
                if diff > max_abs_diff:
                    max_abs_diff = diff
                assert diff < 1e-6, f"Parity diff {diff} on query #{qi}: hist={hist} tgt={tgt} tc={v_tc} tr={v_tr}"
        finally:
            rt_tc.close()
            rt_tr.close()

        # Exercise sparse index (>64 blocks in one bucket) & empty orders 4/5 on BOTH formats
        lines1_sp = ["-1.2000\t</s>", "-99.0000\t<s>\t-0.1000", "-4.5000\t<unk>"]
        chars_big = [chr(0x4E00 + i) for i in range(140)]
        for i, ch in enumerate(chars_big):
            lines1_sp.append(f"{-2.0 - i * 0.01:.4f}\t{ch}\t-0.1000")
        lines2_sp = []
        lines3_sp = []
        for i, ch in enumerate(chars_big):
            lines2_sp.append(f"-0.5000\t<s> {ch}\t-0.1000")
            lines2_sp.append(f"-0.4000\t{ch} {chars_big[(i + 1) % len(chars_big)]}\t-0.1000")
            lines3_sp.append(f"-0.3000\t<s> {ch} {chars_big[(i + 1) % len(chars_big)]}")
        big_arpa = (
            "\\data\\\n"
            f"ngram 1={len(lines1_sp)}\n"
            f"ngram 2={len(lines2_sp)}\n"
            f"ngram 3={len(lines3_sp)}\n"
            "ngram 4=0\nngram 5=0\n\n"
            "\\1-grams:\n" + "\n".join(lines1_sp) + "\n\n"
            "\\2-grams:\n" + "\n".join(lines2_sp) + "\n\n"
            "\\3-grams:\n" + "\n".join(lines3_sp) + "\n\n"
            "\\4-grams:\n\n\\5-grams:\n\n\\end\\\n"
        )
        arpa2_p = td_p / "sparse.arpa"
        bin2_tc_p = td_p / "sparse_tc.bin"
        bin2_tr_p = td_p / "sparse_tr.bin"
        arpa2_p.write_text(big_arpa, encoding="utf-8")
        m2 = parse_arpa_to_numpy(arpa2_p, allowed_chars=None, max_vocab=1000)
        p2_tc = prune_and_renormalize(m2, {}, target_mb=1.0, fmt="tcsknm03")
        w2_tc = write_tcsknm03_v2(p2_tc, bin2_tc_p)
        assert p2_tc["prune_meta"]["estimated_bytes"] == w2_tc["total_bytes"]
        p2_tr = prune_and_renormalize(m2, {}, target_mb=1.0, fmt="tgrlm04")
        w2_tr = write_tgrlm04(p2_tr, bin2_tr_p)
        assert p2_tr["prune_meta"]["estimated_bytes"] == w2_tr["total_bytes"]

        r2_tc = TCSKNM03Reader(bin2_tc_p)
        r2_tr = TGRLM04Reader(bin2_tr_p)
        try:
            c_a, c_b = chars_big[130], chars_big[131]
            lp_tc = r2_tc.step_ln_prob([BOS_CP, ord(c_a)], ord(c_b))
            lp_tr = r2_tr.step_ln_prob([BOS_CP, ord(c_a)], ord(c_b))
            assert abs(lp_tc - (-0.30 * LN10)) < 0.08
            assert abs(lp_tc - lp_tr) < 1e-12
        finally:
            r2_tc.close()
            r2_tr.close()

    print(
        f"[self-test] PASS in {time.perf_counter() - t0:.2f}s | "
        f"tc_bytes={wmeta_tc['total_bytes']} tr_bytes={wmeta_tr['total_bytes']} | "
        f"500q_max_abs_diff={max_abs_diff:.2e} | good={p_good:.3f} > bad={p_bad:.3f} | obs5={p_obs5:.3f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 8. End-to-End CLI
# ---------------------------------------------------------------------------


def load_hf_token_silently(env_path: Path | None) -> str | None:
    """Silently parse `HF_TOKEN` from an env file (and delete the temp file if requested)."""
    tok = os.environ.get("HF_TOKEN")
    if env_path is not None and env_path.exists():
        for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" in s:
                k, v = s.split("=", 1)
                if k.strip() == "HF_TOKEN":
                    tok = v.strip().strip('"').strip("'")
                    os.environ["HF_TOKEN"] = tok
                    break
        try:
            env_path.unlink()
        except OSError:
            pass
    return tok


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build compact TGRLM04 (reverse-history trie) or TCSKNM03 v2 5-gram LM for tiger-mixed-ime."
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast (<1s) synthetic ARPA -> TCSKNM03 v2 & TGRLM04 round-trip + parity test",
    )
    ap.add_argument("--format", choices=["tgrlm04", "tcsknm03"], default="tgrlm04")
    ap.add_argument("--corpus-mix", choices=["v2", "v1"], default="v2")
    ap.add_argument("--tigress-dict", type=Path, default=Path("/content/tigress.dict.yaml"))
    ap.add_argument("--zh-lm", type=Path, default=Path("/content/zh_lm.tsv"))
    ap.add_argument("--blocklist", type=Path, default=Path("/content/eval_decontam_blocklist.json.gz"))
    ap.add_argument("--hf-env", type=Path, default=Path("/content/.hf.env"))
    ap.add_argument("--work-dir", type=Path, default=Path("/content/fivegram_work"))
    ap.add_argument("--out-bin", type=Path, default=Path("/content/tiger-fivegram-trie35m.bin"))
    ap.add_argument("--out-report", type=Path, default=Path("/content/track1_trie_report.json"))
    ap.add_argument("--target-chars", type=int, default=420_000_000)
    ap.add_argument("--target-mb", type=float, default=37.8)
    ap.add_argument("--lmplz-mem", type=str, default="50%")
    ap.add_argument("--lmplz-prune", type=int, nargs=5, default=[0, 0, 0, 1, 1])
    ap.add_argument("--prob-alpha", type=float, default=0.75)
    ap.add_argument("--disc-beta", type=float, default=1.10)
    ap.add_argument("--order-costs", type=float, nargs=4, default=None)
    ap.add_argument("--collide-boost-high", type=float, default=8.0)
    ap.add_argument("--orphan-mult", type=float, default=3.0)
    ap.add_argument("--second-entry-bonus", type=float, default=2.4)
    ap.add_argument("--min-vocab", type=int, default=16500)
    ap.add_argument("--max-vocab", type=int, default=18000)
    ap.add_argument("--skip-corpus", action="store_true", help="Reuse existing work-dir/corpus_chars.txt")
    ap.add_argument("--skip-lmplz", action="store_true", help="Reuse existing work-dir/model.arpa")
    ap.add_argument("--stop-after-corpus", action="store_true", help="Exit after streaming corpus_chars.txt")
    ap.add_argument("--stop-after-lmplz", action="store_true", help="Exit after building model.arpa")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_all = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    hf_token = load_hf_token_silently(args.hf_env)
    print(f"[init] HF token present: {bool(hf_token)} | format={args.format}", flush=True)

    tiger_meta = load_tiger_metadata(args.tigress_dict, args.zh_lm, max_vocab_chars=30000, top_common_n=6500)
    blocked_lines, blocked_5grams = load_decontam_blocklist(args.blocklist)
    print(
        f"[init] allowed_chars={len(tiger_meta['allowed_chars']):,} "
        f"collided_top6500={len(tiger_meta['collided_common_chars']):,} "
        f"compound_edges={len(tiger_meta['compound_edges']):,} "
        f"blocked_lines={len(blocked_lines):,} blocked_5grams={len(blocked_5grams):,}",
        flush=True,
    )

    corpus_path = args.work_dir / "corpus_chars.txt"
    arpa_path = args.work_dir / "model.arpa"
    order_costs = (
        tuple(args.order_costs)
        if args.order_costs is not None
        else ((0.20, 0.70, 0.34, 0.15) if args.format == "tgrlm04" else (1.0, 1.30, 1.65, 2.00))
    )
    report: dict[str, Any] = {
        "config": {
            "format": args.format,
            "corpus_mix": args.corpus_mix,
            "target_chars": args.target_chars,
            "target_mb": args.target_mb,
            "lmplz_mem": args.lmplz_mem,
            "lmplz_prune": args.lmplz_prune,
            "prob_alpha": args.prob_alpha,
            "disc_beta": args.disc_beta,
            "order_costs": list(order_costs),
            "collide_boost_high": args.collide_boost_high,
            "min_vocab": args.min_vocab,
            "max_vocab": args.max_vocab,
        }
    }

    if args.skip_corpus and corpus_path.exists():
        print(f"[corpus] Reusing existing {corpus_path}", flush=True)
        report["corpus"] = {"reused": True, "path": str(corpus_path), "bytes": corpus_path.stat().st_size}
    else:
        report["corpus"] = stream_modern_corpus(
            corpus_path,
            allowed_chars=tiger_meta["allowed_chars"],
            blocked_lines=blocked_lines,
            blocked_5grams=blocked_5grams,
            target_chars=args.target_chars,
            hf_token=hf_token,
            corpus_mix=args.corpus_mix,
        )

    if args.stop_after_corpus:
        print(f"[done] Stopping after corpus stage ({corpus_path})", flush=True)
        return

    if args.skip_lmplz and arpa_path.exists():
        print(f"[kenlm] Reusing existing {arpa_path}", flush=True)
        report["kenlm"] = {"reused": True, "arpa_bytes": arpa_path.stat().st_size}
    else:
        lmplz_bin = ensure_lmplz()
        report["kenlm"] = run_lmplz(
            lmplz_bin,
            corpus_path=corpus_path,
            arpa_path=arpa_path,
            memory=args.lmplz_mem,
            prune_spec=tuple(args.lmplz_prune),
            temp_dir=args.work_dir / "kenlm_tmp",
        )

    if args.stop_after_lmplz:
        print(f"[done] Stopping after lmplz stage ({arpa_path})", flush=True)
        return

    model = parse_arpa_to_numpy(
        arpa_path,
        allowed_chars=tiger_meta["allowed_chars"],
        max_vocab=args.max_vocab,
        backfill_ranked_chars=tiger_meta["common_ranked"],
        min_vocab_backfill=args.min_vocab,
        zh_u_logp=tiger_meta["zh_u_logp"],
    )
    report["raw_arpa_counts"] = {
        "1": len(model["vocab"]),
        "2": int(len(model["k2"])),
        "3": int(len(model["k3"])),
        "4": int(len(model["k4"])),
        "5": int(len(model["h5"])),
    }

    pruned = prune_and_renormalize(
        model,
        tiger_meta,
        target_mb=args.target_mb,
        prob_alpha=args.prob_alpha,
        disc_beta=args.disc_beta,
        order_costs=order_costs,
        fmt=args.format,
        collide_boost_high=args.collide_boost_high,
        orphan_mult=args.orphan_mult,
        second_entry_bonus=args.second_entry_bonus,
    )
    del model  # free unpruned arrays promptly

    if args.format == "tgrlm04":
        write_meta = write_tgrlm04(pruned, args.out_bin)
    else:
        write_meta = write_tcsknm03_v2(pruned, args.out_bin)
    diag = evaluate_diagnostic_pairs(args.out_bin)

    report["prune"] = pruned["prune_meta"]
    report["binary"] = write_meta
    report["diagnostic_pairs"] = diag
    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Report written to {args.out_report}", flush=True)
    print(f"[diag] Passed {diag['passed']}/{diag['total']} pairs:", flush=True)
    for row in diag["pairs"]:
        mark = "OK" if row["passed"] else "FAIL"
        print(
            f"  [{mark}] {row['good']} ({row['ln_good']:.2f}) vs {row['bad']} ({row['ln_bad']:.2f}) "
            f"| margin={row['margin_ln']:+.2f} (noeos={row['margin_noeos_ln']:+.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
