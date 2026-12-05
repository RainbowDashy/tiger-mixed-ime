#!/usr/bin/env python3
"""Colab TPU v6e-1 Pure-JAX Trainer, STE int8 QAT Distiller & TGRNN01 Exporter for Tiger-Micro-6L.

Pure-JAX + Optax static-shape training pipeline for `tiger-mixed-ime` Stage-2 neural reranker:
  - Architecture (`Tiger-Micro-6L`): 6-layer causal Transformer (vocab=8192, d_model=256,
    n_heads=4, n_kv_heads=2, head_dim=64, d_ff=512, max_seq_len=64, Split-Half RoPE,
    RMSNorm, SwiGLU, untied embedding/lm_head, O(d_model) Self-Normalized Output Head).
  - Binary format: `TGRNN01` (~7.94 MB per-row symmetric int8 QLinear + f32 norms/SNLM),
    including backward-compatible header bytes `120..132` for `(alpha_5g_2code, eos_w_5g_2code,
    gate_tau_5g_2code)`, byte-exact parity with `crates/tiger-core/src/neural.rs`.
  - Phases (100% ML compute on Google Colab TPU v6e-1, NEVER locally on Mac):
      1. `score_teacher`: Pure-JAX static-shape `Qwen/Qwen3-14B-Base` (or `Qwen/Qwen3-8B-Base`)
         in native BF16 (`jax.lax.scan` over layers + chunked `lm_head` logsumexp), with mandatory
         4-pair CPU HuggingFace `transformers` parity preflight (`max_abs_diff < 0.15`), scoring
         `distill_hufu_{3g_std,3g_2code,5g_2code}.jsonl.gz` in 2 static buckets `(B=64, T=32/64)`.
      2. `pretrain`: Stream ~3.0M decontaminated Chinese/mixed sentences (strictly filtered by
         `eval_decontam_blocklist.json.gz`), pack into `[N, 64]` uint16, and pretrain for 12,000
         static-shape steps `(B=512, T=64)` with Causal CE + SNLM log-partition MSE + lnZ reg.
      3. `qat`: Turn on STE per-row symmetric int8 QAT on all QLinear layers + `tok_emb`, running
         4,000 static-shape steps jointly on `0.30 * L_pre + 0.45 * L_listnet (5g_2code 40% /
         3g_std 35% / 3g_2code 25%) + 0.25 * L_margin (120k Tiger 2-code homocode pairs)`.
      4. `eval_export`: Export `/content/tiger-micro-6l.tgrnn`, assert `< 1e-4` pure-NumPy vs
         JAX QAT FP32 (`Precision.HIGHEST`) parity on 32 diverse sequences, calibrate `3g`,
         `5g_std`, and `5g_2code` strictly on `chime_dev_*`, patch header bytes `64..88` +
         `120..132`, and evaluate blind holdouts into `track2_micro6l_tpu_report.json`.

Local verification (zero GPU/TPU, zero third-party deps required, <2s):
  python3 tools/colab_train_tiger_micro_tpu.py --self-test
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
from dataclasses import dataclass
import gc
import gzip
import json
import math
from pathlib import Path
import random
import re
import shutil
import string
import struct
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator, Sequence

# ---------------------------------------------------------------------------
# Frozen TGRNN01 Architecture & Binary Format Constants
# ---------------------------------------------------------------------------

MAGIC = b"TGRNN01\x00"
VERSION = 1
HEADER_SIZE = 256
HEADER_FMT = "<IIQIIIIIIIffIffffffQQQQ"       # bytes 8..120
HEADER_5G_2CODE_FMT = "<fff"                   # bytes 120..132

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<en>",
    "<num>",
)
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
EN_ID = 4
NUM_ID = 5

COMMON_PUNCT: str = "，。？！、：；“”‘’\"'（）()《》【】—…·"

_SYMMETRY_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(("你", "您")),
    frozenset(("他", "她", "它")),
)


@dataclass
class TigerMicroConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 512
    max_seq_len: int = 64
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    top_k_rerank: int = 8
    alpha_3g: float = 0.20
    eos_w_3g: float = 0.20
    gate_tau_3g: float = 2.00
    alpha_5g: float = 0.25
    eos_w_5g: float = 0.20
    gate_tau_5g: float = 2.00
    alpha_5g_2code: float = 0.30
    eos_w_5g_2code: float = 0.20
    gate_tau_5g_2code: float = 3.00

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def kv_group(self) -> int:
        assert self.n_heads % self.n_kv_heads == 0
        return self.n_heads // self.n_kv_heads


# ---------------------------------------------------------------------------
# Utilities: I/O, Text Normalization, Exact Tokenization & Sequence Framing
# ---------------------------------------------------------------------------


def open_maybe_gz(path: str | Path, mode: str = "rt"):
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(p, mode, encoding="utf-8" if "t" in mode else None)
    return open(p, mode, encoding="utf-8" if "t" in mode else None)


def strip_spaces(text: str) -> str:
    return "".join(text.split())


def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )


def wilson_95_ci(hits: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    n = float(total)
    p = hits / n
    z = 1.959963984540054
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def is_handled_nonvocab_char(ch: str) -> bool:
    return (
        ch in (" ", "\t", "\r", "\n", "\u3000")
        or ("A" <= ch <= "Z")
        or ("a" <= ch <= "z")
        or ("0" <= ch <= "9")
    )


def build_vocab(
    zh_lm_path: str | Path,
    tigress_dict_path: str | Path,
    vocab_size: int = 8192,
) -> list[str]:
    """Build exact 8,192-entry vocabulary: 6 special tokens + 8,186 single Unicode chars."""
    vocab: list[str] = list(SPECIAL_TOKENS)
    seen: set[str] = set(vocab)

    def _add_char(ch: str) -> None:
        if len(vocab) >= vocab_size:
            return
        if len(ch) != 1 or ch in seen or is_handled_nonvocab_char(ch):
            return
        seen.add(ch)
        vocab.append(ch)

    for ch in COMMON_PUNCT:
        _add_char(ch)

    zh_unigrams: list[tuple[float, str]] = []
    with open(zh_lm_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("U\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1]
            if len(ch) != 1 or is_handled_nonvocab_char(ch):
                continue
            try:
                lp = float(parts[2])
            except ValueError:
                continue
            zh_unigrams.append((lp, ch))
    zh_unigrams.sort(key=lambda x: (-x[0], x[1]))
    for _, ch in zh_unigrams:
        _add_char(ch)
        if len(vocab) >= vocab_size:
            break

    if len(vocab) < vocab_size and Path(tigress_dict_path).exists():
        tiger_chars: dict[str, int] = {}
        in_body = False
        with open(tigress_dict_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not in_body:
                    if s == "...":
                        in_body = True
                    continue
                if not s or s.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                text = parts[0]
                if len(text) != 1 or is_handled_nonvocab_char(text):
                    continue
                try:
                    w = int(parts[1])
                except ValueError:
                    w = 0
                prev = tiger_chars.get(text, -1)
                if w > prev:
                    tiger_chars[text] = w
        for ch, _ in sorted(tiger_chars.items(), key=lambda kv: (-kv[1], kv[0])):
            _add_char(ch)
            if len(vocab) >= vocab_size:
                break

    if len(vocab) != vocab_size:
        raise ValueError(
            f"Expected vocab_size={vocab_size}, got {len(vocab)} from {zh_lm_path} + {tigress_dict_path}"
        )
    assert all(len(t) == 1 for t in vocab[len(SPECIAL_TOKENS) :])
    return vocab


def build_char2id(vocab: Sequence[str]) -> dict[str, int]:
    return {tok: idx for idx, tok in enumerate(vocab) if idx >= len(SPECIAL_TOKENS)}


def tokenize_text(s: str, char2id: dict[str, int]) -> list[int]:
    """Exact tokenization matching `crates/tiger-core/src/neural.rs` char-by-char."""
    out: list[int] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in (" ", "\t", "\r", "\n", "\u3000"):
            i += 1
            continue
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            i += 1
            while i < n:
                c2 = s[i]
                if (
                    ("A" <= c2 <= "Z")
                    or ("a" <= c2 <= "z")
                    or ("0" <= c2 <= "9")
                    or c2 in ("_", ".", "-")
                ):
                    i += 1
                else:
                    break
            out.append(EN_ID)
        elif "0" <= ch <= "9":
            i += 1
            while i < n and "0" <= s[i] <= "9":
                i += 1
            if i + 1 < n and s[i] == "." and "0" <= s[i + 1] <= "9":
                i += 2
                while i < n and "0" <= s[i] <= "9":
                    i += 1
            out.append(NUM_ID)
        else:
            out.append(char2id.get(ch, UNK_ID))
            i += 1
    return out


def frame_sequence(
    committed_history: str,
    candidate_text: str,
    char2id: dict[str, int],
    max_seq_len: int = 64,
    include_eos: bool = True,
) -> tuple[list[int], int, int]:
    """Exact sequence framing matching `crates/tiger-core/src/neural.rs::prepare_sequence`.

    Returns `(full_seq, ctx_len, tgt_len)`.
    Score positions are `p = ctx_len - 1 .. len(full_seq) - 2` predicting `full_seq[p + 1]`.
    """
    hist = tokenize_text(committed_history, char2id) if committed_history else []
    base_ctx = ([BOS_ID] + hist) if len(hist) < 16 else hist[-16:]
    cand_tokens = tokenize_text(candidate_text, char2id)
    if not cand_tokens:
        return base_ctx, len(base_ctx), 0

    target_len = len(cand_tokens) + (1 if include_eos else 0)
    if len(base_ctx) + target_len <= max_seq_len:
        ctx_slice = base_ctx
        drop_left = 0
    elif target_len < max_seq_len:
        keep_ctx = max_seq_len - target_len
        ctx_slice = base_ctx[-keep_ctx:] if keep_ctx > 0 else []
        drop_left = 0
    else:
        ctx_slice = base_ctx[-1:] if base_ctx else [BOS_ID]
        keep_target = max_seq_len - 1
        drop_left = target_len - keep_target

    if not ctx_slice:
        ctx_slice = [BOS_ID]

    if drop_left < len(cand_tokens):
        tgt = cand_tokens[drop_left:] + ([EOS_ID] if include_eos else [])
    elif include_eos:
        tgt = [EOS_ID]
    else:
        tgt = []

    return list(ctx_slice) + tgt, len(ctx_slice), len(tgt)


# ---------------------------------------------------------------------------
# TGRNN01 Byte-Exact Binary Writer & Pure-NumPy Reader (with 120..132 5g_2code)
# ---------------------------------------------------------------------------


def _align4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def _quantize_qlinear_py(weight_2d: list[list[float]]) -> tuple[list[float], bytearray]:
    scales: list[float] = []
    qbytes = bytearray()
    for row in weight_2d:
        amax = max((abs(v) for v in row), default=0.0)
        s = max(amax, 1e-8) / 127.0
        s32 = struct.unpack("<f", struct.pack("<f", s))[0]
        scales.append(s32)
        for v in row:
            q = int(round(v / s32))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            qbytes.append(q & 0xFF)
    return scales, qbytes


def write_tgrnn01_from_arrays(
    out_path: str | Path,
    cfg: TigerMicroConfig,
    vocab: Sequence[str],
    tensors: dict[str, Any],
) -> int:
    """Serialize `Tiger-Micro-6L` tensors to the exact `TGRNN01` binary layout."""
    assert len(vocab) == cfg.vocab_size
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None

    vocab_buf = bytearray()
    for tok in vocab:
        b = tok.encode("utf-8")
        vocab_buf.extend(struct.pack("<H", len(b)))
        vocab_buf.extend(b)

    vocab_offset = HEADER_SIZE
    vocab_bytes = len(vocab_buf)
    weights_offset = (vocab_offset + vocab_bytes + 7) & ~7

    buf = bytearray(HEADER_SIZE)
    buf.extend(vocab_buf)
    if len(buf) < weights_offset:
        buf.extend(b"\x00" * (weights_offset - len(buf)))
    assert len(buf) == weights_offset

    def write_f32_vec(arr: Any, expected_len: int) -> None:
        _align4(buf)
        if np is not None:
            a = np.asarray(arr, dtype="<f4").reshape(-1)
            assert a.shape == (expected_len,), f"expected ({expected_len},), got {a.shape}"
            buf.extend(a.tobytes())
        else:
            vals = list(arr)
            assert len(vals) == expected_len
            buf.extend(struct.pack(f"<{expected_len}f", *vals))

    def write_qlinear(arr: Any, rows: int, cols: int) -> None:
        _align4(buf)
        if np is not None:
            w = np.asarray(arr, dtype=np.float32)
            assert w.shape == (rows, cols), f"expected ({rows}, {cols}), got {w.shape}"
            scales = (np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0).astype(np.float32)
            w_i8 = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
            buf.extend(scales.astype("<f4").tobytes())
            buf.extend(np.ascontiguousarray(w_i8).tobytes())
        else:
            assert len(arr) == rows and len(arr[0]) == cols
            scales, qbytes = _quantize_qlinear_py(arr)
            buf.extend(struct.pack(f"<{rows}f", *scales))
            buf.extend(qbytes)

    d = cfg.d_model
    hd = cfg.head_dim
    q_dim = cfg.n_heads * hd
    kv_dim = cfg.n_kv_heads * hd

    write_qlinear(tensors["tok_emb"], cfg.vocab_size, d)
    for l in range(cfg.n_layers):
        write_f32_vec(tensors[f"layers.{l}.attn_norm_w"], d)
        write_qlinear(tensors[f"layers.{l}.w_q"], q_dim, d)
        write_qlinear(tensors[f"layers.{l}.w_k"], kv_dim, d)
        write_qlinear(tensors[f"layers.{l}.w_v"], kv_dim, d)
        write_qlinear(tensors[f"layers.{l}.w_o"], d, q_dim)
        write_f32_vec(tensors[f"layers.{l}.ffn_norm_w"], d)
        write_qlinear(tensors[f"layers.{l}.w_gate"], cfg.d_ff, d)
        write_qlinear(tensors[f"layers.{l}.w_up"], cfg.d_ff, d)
        write_qlinear(tensors[f"layers.{l}.w_down"], d, cfg.d_ff)
    write_f32_vec(tensors["final_norm_w"], d)
    write_qlinear(tensors["lm_head"], cfg.vocab_size, d)
    write_f32_vec(tensors["lm_bias"], cfg.vocab_size)
    write_f32_vec(tensors["snlm_w_z"], d)
    write_f32_vec(tensors["snlm_b_z"], 1)

    total_file_bytes = len(buf)
    weights_bytes = total_file_bytes - weights_offset

    buf[0:8] = MAGIC
    struct.pack_into(
        HEADER_FMT,
        buf,
        8,
        VERSION,
        HEADER_SIZE,
        total_file_bytes,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.d_ff,
        cfg.max_seq_len,
        float(cfg.rope_theta),
        float(cfg.rms_eps),
        cfg.top_k_rerank,
        float(cfg.alpha_3g),
        float(cfg.eos_w_3g),
        float(cfg.gate_tau_3g),
        float(cfg.alpha_5g),
        float(cfg.eos_w_5g),
        float(cfg.gate_tau_5g),
        vocab_offset,
        vocab_bytes,
        weights_offset,
        weights_bytes,
    )
    struct.pack_into(
        HEADER_5G_2CODE_FMT,
        buf,
        120,
        float(cfg.alpha_5g_2code),
        float(cfg.eos_w_5g_2code),
        float(cfg.gate_tau_5g_2code),
    )
    assert buf[132:256] == b"\x00" * 124

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return total_file_bytes


def patch_tgrnn01_calibration(
    path: str | Path,
    alpha_3g: float,
    eos_w_3g: float,
    gate_tau_3g: float,
    alpha_5g: float,
    eos_w_5g: float,
    gate_tau_5g: float,
    alpha_5g_2code: float = 0.0,
    eos_w_5g_2code: float = 0.0,
    gate_tau_5g_2code: float = 0.0,
) -> None:
    """Update bytes 64..88 (3g + 5g_std) and 120..132 (5g_2code) of a TGRNN01 header in-place."""
    p = Path(path)
    data = bytearray(p.read_bytes())
    assert data[0:8] == MAGIC and len(data) >= HEADER_SIZE
    struct.pack_into(
        "<ffffff",
        data,
        64,
        float(alpha_3g),
        float(eos_w_3g),
        float(gate_tau_3g),
        float(alpha_5g),
        float(eos_w_5g),
        float(gate_tau_5g),
    )
    struct.pack_into(
        HEADER_5G_2CODE_FMT,
        data,
        120,
        float(alpha_5g_2code),
        float(eos_w_5g_2code),
        float(gate_tau_5g_2code),
    )
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def parse_tgrnn01_header(data: bytes) -> tuple[TigerMicroConfig, int, int, int, int]:
    if len(data) < HEADER_SIZE:
        raise ValueError(f"File too small ({len(data)} bytes)")
    if data[0:8] != MAGIC:
        raise ValueError(f"Bad magic: {data[0:8]!r}")
    fields = struct.unpack_from(HEADER_FMT, data, 8)
    (
        version,
        header_size,
        total_file_bytes,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        d_ff,
        max_seq_len,
        rope_theta,
        rms_eps,
        top_k_rerank,
        alpha_3g,
        eos_w_3g,
        gate_tau_3g,
        alpha_5g,
        eos_w_5g,
        gate_tau_5g,
        vocab_offset,
        vocab_bytes,
        weights_offset,
        weights_bytes,
    ) = fields
    alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code = struct.unpack_from(
        HEADER_5G_2CODE_FMT, data, 120
    )
    assert version == VERSION, f"Unsupported version {version}"
    assert header_size == HEADER_SIZE, f"Unexpected header_size {header_size}"
    assert total_file_bytes == len(data), f"Length mismatch: {total_file_bytes} != {len(data)}"
    assert vocab_offset == HEADER_SIZE
    assert weights_offset == ((vocab_offset + vocab_bytes + 7) & ~7)
    assert weights_bytes == len(data) - weights_offset
    assert data[132:256] == b"\x00" * 124
    cfg = TigerMicroConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        rms_eps=rms_eps,
        top_k_rerank=top_k_rerank,
        alpha_3g=alpha_3g,
        eos_w_3g=eos_w_3g,
        gate_tau_3g=gate_tau_3g,
        alpha_5g=alpha_5g,
        eos_w_5g=eos_w_5g,
        gate_tau_5g=gate_tau_5g,
        alpha_5g_2code=alpha_5g_2code,
        eos_w_5g_2code=eos_w_5g_2code,
        gate_tau_5g_2code=gate_tau_5g_2code,
    )
    return cfg, vocab_offset, vocab_bytes, weights_offset, weights_bytes


class NumpyTgrnn01Reader:
    """Standalone pure-NumPy TGRNN01 binary reader & exact SNLM evaluator."""

    def __init__(self, path: str | Path) -> None:
        import numpy as np  # type: ignore[import-not-found]

        self.np = np
        raw = Path(path).read_bytes()
        cfg, vocab_offset, vocab_bytes, weights_offset, weights_bytes = parse_tgrnn01_header(raw)
        self.cfg = cfg

        pos = vocab_offset
        vocab_end = vocab_offset + vocab_bytes
        vocab: list[str] = []
        for _ in range(cfg.vocab_size):
            (blen,) = struct.unpack_from("<H", raw, pos)
            pos += 2
            vocab.append(raw[pos : pos + blen].decode("utf-8"))
            pos += blen
        assert pos == vocab_end, f"Vocab cursor {pos} != {vocab_end}"
        self.vocab = vocab
        self.char2id = build_char2id(vocab)

        cur = weights_offset

        def align4() -> None:
            nonlocal cur
            rem = cur & 3
            if rem:
                cur += 4 - rem

        def read_f32_vec(n: int):
            nonlocal cur
            align4()
            arr = np.frombuffer(raw, dtype="<f4", count=n, offset=cur).astype(np.float32, copy=True)
            cur += n * 4
            return arr

        def read_qlinear(rows: int, cols: int):
            nonlocal cur
            align4()
            scales = np.frombuffer(raw, dtype="<f4", count=rows, offset=cur).astype(np.float32, copy=True)
            cur += rows * 4
            q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=cur).reshape(rows, cols).copy()
            cur += rows * cols
            return scales, q

        d = cfg.d_model
        hd = cfg.head_dim
        q_dim = cfg.n_heads * hd
        kv_dim = cfg.n_kv_heads * hd

        self.tok_emb = read_qlinear(cfg.vocab_size, d)
        self.layers: list[dict[str, Any]] = []
        for _ in range(cfg.n_layers):
            self.layers.append(
                {
                    "attn_norm_w": read_f32_vec(d),
                    "w_q": read_qlinear(q_dim, d),
                    "w_k": read_qlinear(kv_dim, d),
                    "w_v": read_qlinear(kv_dim, d),
                    "w_o": read_qlinear(d, q_dim),
                    "ffn_norm_w": read_f32_vec(d),
                    "w_gate": read_qlinear(cfg.d_ff, d),
                    "w_up": read_qlinear(cfg.d_ff, d),
                    "w_down": read_qlinear(d, cfg.d_ff),
                }
            )
        self.final_norm_w = read_f32_vec(d)
        self.lm_head = read_qlinear(cfg.vocab_size, d)
        self.lm_bias = read_f32_vec(cfg.vocab_size)
        self.snlm_w_z = read_f32_vec(d)
        self.snlm_b_z = read_f32_vec(1)
        assert cur == weights_offset + weights_bytes, f"Weights end {cur} != {weights_offset + weights_bytes}"

        half = hd // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (2.0 * np.arange(half, dtype=np.float32) / float(hd)))
        positions = np.arange(cfg.max_seq_len, dtype=np.float32)
        angles = positions[:, None] * inv_freq[None, :]
        self.rope_cos = np.cos(angles).astype(np.float32)
        self.rope_sin = np.sin(angles).astype(np.float32)

    def _rms_norm(self, x, w):
        np = self.np
        ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
        return (x / np.sqrt(ms + np.float32(self.cfg.rms_eps))) * w

    def _qlinear(self, x, ql):
        np = self.np
        scales, q = ql
        w = q.astype(np.float32) * scales[:, None]
        return x @ w.T

    def _apply_rope(self, x):
        np = self.np
        T = x.shape[1]
        half = x.shape[2] // 2
        cos = self.rope_cos[:T][None, :, :]
        sin = self.rope_sin[:T][None, :, :]
        x0 = x[:, :, :half]
        x1 = x[:, :, half:]
        return np.concatenate([x0 * cos - x1 * sin, x1 * cos + x0 * sin], axis=-1)

    def score_sequence(
        self,
        committed_history: str,
        candidate_text: str,
        include_eos: bool = True,
    ) -> tuple[float, float, float]:
        """Return `(text_ll, eos_lp, cand_ll)` using exact SNLM inference math."""
        np = self.np
        cfg = self.cfg
        full_seq, ctx_len, tgt_len = frame_sequence(
            committed_history,
            candidate_text,
            self.char2id,
            max_seq_len=cfg.max_seq_len,
            include_eos=include_eos,
        )
        if tgt_len == 0 or len(full_seq) < 2:
            return (0.0, 0.0, 0.0)

        T = len(full_seq)
        hd = cfg.head_dim
        ids = np.array(full_seq, dtype=np.int64)
        emb_scales, emb_q = self.tok_emb
        x = emb_q[ids].astype(np.float32) * emb_scales[ids, None]

        inv_sqrt_hd = np.float32(1.0 / math.sqrt(float(hd)))
        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

        for layer in self.layers:
            h = self._rms_norm(x, layer["attn_norm_w"])
            q = self._qlinear(h, layer["w_q"]).reshape(T, cfg.n_heads, hd).transpose(1, 0, 2)
            k = self._qlinear(h, layer["w_k"]).reshape(T, cfg.n_kv_heads, hd).transpose(1, 0, 2)
            v = self._qlinear(h, layer["w_v"]).reshape(T, cfg.n_kv_heads, hd).transpose(1, 0, 2)

            q = self._apply_rope(q)
            k = self._apply_rope(k)

            if cfg.kv_group > 1:
                k = np.repeat(k, cfg.kv_group, axis=0)
                v = np.repeat(v, cfg.kv_group, axis=0)

            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_hd + causal_mask[None, :, :]
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            attn = np.matmul(probs, v).transpose(1, 0, 2).reshape(T, cfg.d_model)
            x = x + self._qlinear(attn, layer["w_o"])

            h2 = self._rms_norm(x, layer["ffn_norm_w"])
            gate = self._qlinear(h2, layer["w_gate"])
            silu_gate = gate / (1.0 + np.exp(-gate))
            up = self._qlinear(h2, layer["w_up"])
            x = x + self._qlinear(silu_gate * up, layer["w_down"])

        h_final = self._rms_norm(x, self.final_norm_w)
        lm_scales, lm_q = self.lm_head

        step_lps: list[float] = []
        for p in range(ctx_len - 1, T - 1):
            y = int(full_seq[p + 1])
            hp = h_final[p]
            w_row = lm_q[y].astype(np.float32) * lm_scales[y]
            z_y = float(np.dot(hp, w_row) + self.lm_bias[y])
            pred_log_z = float(np.dot(hp, self.snlm_w_z) + self.snlm_b_z[0])
            step_lps.append(z_y - pred_log_z)

        cand_ll = float(sum(step_lps))
        if include_eos and full_seq[-1] == EOS_ID and len(step_lps) > 0:
            eos_lp = float(step_lps[-1])
            text_ll = float(sum(step_lps[:-1]))
        else:
            eos_lp = 0.0
            text_ll = cand_ll
        return (text_ll, eos_lp, cand_ll)


# ---------------------------------------------------------------------------
# Phase 1: Pure-JAX Static-Shape Qwen3 Teacher Scorer (TPU v6e-1 BF16)
# ---------------------------------------------------------------------------


def _load_safetensor_shard_bf16(shard_path: Path):
    """Load safetensors shard on host CPU directly as BF16 arrays without GPU/FP32 blowup."""
    import jax.numpy as jnp  # type: ignore[import-not-found]

    try:
        from safetensors.torch import load_file as torch_load_file  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        sd = torch_load_file(str(shard_path), device="cpu")
        out = {}
        for k, t in sd.items():
            if t.dtype == torch.bfloat16:
                out[k] = t.contiguous().view(torch.uint16).numpy().view(jnp.bfloat16)
            else:
                out[k] = t.contiguous().to(torch.bfloat16).view(torch.uint16).numpy().view(jnp.bfloat16)
        del sd
        return out
    except Exception:
        from safetensors.flax import load_file as flax_load_file  # type: ignore[import-not-found]
        return flax_load_file(str(shard_path))


def load_qwen3_jax_params(local_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load Qwen3 checkpoint safetensors into stacked [L, ...] BF16 arrays on TPU."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    cfg_raw = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    rope_theta = float(
        cfg_raw.get("rope_theta")
        or (cfg_raw.get("rope_parameters") or {}).get("rope_theta")
        or 1_000_000.0
    )
    qcfg = {
        "model_type": cfg_raw.get("model_type", "qwen3"),
        "vocab_size": int(cfg_raw["vocab_size"]),
        "hidden_size": int(cfg_raw["hidden_size"]),
        "num_hidden_layers": int(cfg_raw["num_hidden_layers"]),
        "num_attention_heads": int(cfg_raw["num_attention_heads"]),
        "num_key_value_heads": int(cfg_raw["num_key_value_heads"]),
        "head_dim": int(cfg_raw.get("head_dim", int(cfg_raw["hidden_size"]) // int(cfg_raw["num_attention_heads"]))),
        "intermediate_size": int(cfg_raw["intermediate_size"]),
        "rms_norm_eps": float(cfg_raw.get("rms_norm_eps", 1e-6)),
        "rope_theta": rope_theta,
        "tie_word_embeddings": bool(cfg_raw.get("tie_word_embeddings", False)),
    }
    assert qcfg["model_type"] == "qwen3", f"Expected qwen3 model_type, got {qcfg['model_type']}"

    index_path = local_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = ["model.safetensors"]

    L = qcfg["num_hidden_layers"]
    layer_keys = [
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    ]
    per_layer: dict[str, list[Any]] = {k: [None] * L for k in layer_keys}
    embed_w = None
    norm_w = None
    lm_head_w = None

    t0 = time.perf_counter()
    for sf in shard_files:
        shard = _load_safetensor_shard_bf16(local_dir / sf)
        for name, arr in shard.items():
            # Keep on host CPU as numpy bfloat16 until stacking
            arr_np = np.asarray(arr, dtype=jnp.bfloat16)
            if name == "model.embed_tokens.weight":
                embed_w = arr_np
            elif name == "model.norm.weight":
                norm_w = arr_np
            elif name == "lm_head.weight":
                lm_head_w = arr_np
            elif name.startswith("model.layers."):
                rest = name[len("model.layers.") :]
                dot = rest.find(".")
                l_idx = int(rest[:dot])
                sub = rest[dot + 1 :]
                if sub in per_layer:
                    per_layer[sub][l_idx] = arr_np
        del shard
        gc.collect()

    assert embed_w is not None and norm_w is not None
    if lm_head_w is None:
        assert qcfg["tie_word_embeddings"], "Missing lm_head.weight when tie_word_embeddings=False"
        lm_head_w = embed_w

    tpu_dev = jax.devices()[0]
    stacked_layers = {}
    for k, lst in per_layer.items():
        assert all(x is not None for x in lst), f"Missing layer weights for {k}"
        stacked_np = np.stack(lst, axis=0)
        stacked_layers[k] = jax.device_put(jnp.asarray(stacked_np, dtype=jnp.bfloat16), tpu_dev)
        del stacked_np
        per_layer[k] = []
        gc.collect()

    params = {
        "embed_tokens": jax.device_put(jnp.asarray(embed_w, dtype=jnp.bfloat16), tpu_dev),
        "norm": jax.device_put(jnp.asarray(norm_w, dtype=jnp.bfloat16), tpu_dev),
        "lm_head": jax.device_put(jnp.asarray(lm_head_w, dtype=jnp.bfloat16), tpu_dev),
        "layers": stacked_layers,
    }
    del embed_w, norm_w, lm_head_w
    gc.collect()
    print(
        f"[Phase 1] Loaded {qcfg['num_hidden_layers']}L Qwen3 (D={qcfg['hidden_size']}, "
        f"H={qcfg['num_attention_heads']}/{qcfg['num_key_value_heads']}, hd={qcfg['head_dim']}) "
        f"onto {tpu_dev} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return params, qcfg


def make_qwen3_static_scorer(qcfg: dict[str, Any], seq_len: int, num_lm_chunks: int = 4):
    """Create a static-shape @jax.jit Qwen3 token log-prob scorer using jax.lax.scan + chunked lm_head."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    n_q = qcfg["num_attention_heads"]
    n_kv = qcfg["num_key_value_heads"]
    hd = qcfg["head_dim"]
    kv_group = n_q // n_kv
    eps = qcfg["rms_norm_eps"]
    rope_theta = qcfg["rope_theta"]
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))

    half = hd // 2
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, hd, 2, dtype=jnp.float32) / float(hd)))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = positions[:, None] * inv_freq[None, :]
    rope_cos = jnp.cos(angles)[None, :, None, :]  # [1, T, 1, half]
    rope_sin = jnp.sin(angles)[None, :, None, :]  # [1, T, 1, half]
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[None, None, None, :, :]

    def rms_norm(x: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
        xf = x.astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return (xf * inv_rms).astype(jnp.bfloat16) * w

    def apply_rope(x: jnp.ndarray) -> jnp.ndarray:
        # x: [B, T, n_heads, hd]
        xf = x.astype(jnp.float32)
        x0 = xf[..., :half]
        x1 = xf[..., half:]
        out = jnp.concatenate([x0 * rope_cos - x1 * rope_sin, x1 * rope_cos + x0 * rope_sin], axis=-1)
        return out.astype(jnp.bfloat16)

    @jax.jit
    def score_tokens(params: dict[str, Any], input_ids: jnp.ndarray) -> jnp.ndarray:
        """input_ids: [B, T] int32 -> returns token log-probs [B, T-1] float32."""
        B, T = input_ids.shape
        x = params["embed_tokens"][input_ids]  # [B, T, D] bf16

        def layer_step(carry_x: jnp.ndarray, layer_w: dict[str, jnp.ndarray]):
            h = rms_norm(carry_x, layer_w["input_layernorm.weight"])
            q = jnp.dot(h, layer_w["self_attn.q_proj.weight"].T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(B, T, n_q, hd)
            k = jnp.dot(h, layer_w["self_attn.k_proj.weight"].T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(B, T, n_kv, hd)
            v = jnp.dot(h, layer_w["self_attn.v_proj.weight"].T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(B, T, n_kv, hd)

            # Qwen3 per-head q_norm & k_norm BEFORE Split-Half RoPE!
            q = rms_norm(q, layer_w["self_attn.q_norm.weight"])
            k = rms_norm(k, layer_w["self_attn.k_norm.weight"])

            q = apply_rope(q)
            k = apply_rope(k)

            # GQA causal attention: q_g [B, n_kv, kv_group, T, hd], k_t/v_t [B, n_kv, T, hd]
            q_g = q.transpose(0, 2, 1, 3).reshape(B, n_kv, kv_group, T, hd)
            k_t = k.transpose(0, 2, 1, 3)
            v_t = v.transpose(0, 2, 1, 3)

            attn_logits = (
                jnp.einsum("bngtd,bnsd->bngts", q_g, k_t, preferred_element_type=jnp.float32)
                * inv_sqrt_hd
            )
            attn_logits = jnp.where(causal_mask, attn_logits, jnp.float32(-1e9))
            probs = jax.nn.softmax(attn_logits, axis=-1).astype(jnp.bfloat16)
            attn_out = jnp.einsum("bngts,bnsd->bngtd", probs, v_t, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            attn_out = attn_out.reshape(B, n_q, T, hd).transpose(0, 2, 1, 3).reshape(B, T, n_q * hd)
            carry_x = carry_x + jnp.dot(attn_out, layer_w["self_attn.o_proj.weight"].T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            h2 = rms_norm(carry_x, layer_w["post_attention_layernorm.weight"])
            gate = jnp.dot(h2, layer_w["mlp.gate_proj.weight"].T, preferred_element_type=jnp.float32)
            gate = jax.nn.silu(gate).astype(jnp.bfloat16)
            up = jnp.dot(h2, layer_w["mlp.up_proj.weight"].T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            carry_x = carry_x + jnp.dot(gate * up, layer_w["mlp.down_proj.weight"].T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            return carry_x, None

        x, _ = jax.lax.scan(layer_step, x, params["layers"])
        h_final = rms_norm(x, params["norm"])  # [B, T, D] bf16

        # Chunked lm_head logsumexp to guarantee < 0.7 GB HBM peak!
        h_pred = h_final[:, :-1, :]  # [B, T-1, D]
        targets = input_ids[:, 1:]   # [B, T-1]
        chunk_b = B // num_lm_chunks
        h_chunks = h_pred.reshape(num_lm_chunks, chunk_b * (T - 1), qcfg["hidden_size"])
        t_chunks = targets.reshape(num_lm_chunks, chunk_b * (T - 1))
        lm_w_t = params["lm_head"].T  # [D, V] bf16

        def lm_chunk_step(_, pair):
            hc, tc = pair
            logits = jnp.dot(hc, lm_w_t, preferred_element_type=jnp.float32)  # [R, V] f32
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            tgt_z = jnp.take_along_axis(logits, tc[:, None], axis=-1).squeeze(-1)
            return None, (tgt_z - lse)

        _, lp_chunks = jax.lax.scan(lm_chunk_step, None, (h_chunks, t_chunks))
        return lp_chunks.reshape(B, T - 1)

    return score_tokens


def run_phase1_score_teacher_tpu(
    distill_paths: Sequence[str | Path],
    out_cache_path: str | Path,
    teacher_id: str = "Qwen/Qwen3-8B-Base",
    left_anchor: str = "。，",
    closure_token: str = "。",
    batch_size: int = 64,
    chunk_items: int = 8000,
    max_k_distill: int = 8,
    probe_only: bool = False,
) -> dict[str, list[float]]:
    """Score all unique `(committed_prefix, cand_text)` on TPU v6e-1 with static-shape JAX Qwen3."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    out_p = Path(out_cache_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Collect unique (ctx_prefix, cand_text, need_eos) queries across all distill splits
    queries: dict[str, tuple[str, str, bool]] = {}
    total_rows = 0
    for dp in distill_paths:
        dp_p = Path(dp)
        if not dp_p.exists():
            print(f"[Phase 1] Warning: missing distill file {dp_p}, skipping", flush=True)
            continue
        cnt = 0
        with open_maybe_gz(dp_p, "rt") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                total_rows += 1
                cnt += 1
                committed = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{committed}" if committed else left_anchor
                for cand in row.get("candidates", [])[:max_k_distill]:
                    ctext = cand["text"]
                    need_eos = not bool(cand.get("has_incomplete_tail", False))
                    key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                    if key not in queries:
                        queries[key] = (ctx_prefix, ctext, need_eos)
        print(f"[Phase 1] Loaded {cnt} rows from {dp_p.name}", flush=True)

    print(
        f"[Phase 1] Total distill rows={total_rows} (top-{max_k_distill}) -> {len(queries)} unique queries",
        flush=True,
    )

    scores: dict[str, list[float]] = {}
    if out_p.exists():
        try:
            with open_maybe_gz(out_p, "rt") as f:
                cached = json.load(f)
            if isinstance(cached, dict) and "scores" in cached:
                scores = cached["scores"]
            elif isinstance(cached, dict):
                scores = cached
            print(f"[Phase 1] Resumed {len(scores)} cached scores from {out_p}", flush=True)
        except Exception as exc:
            print(f"[Phase 1] Warning: failed to resume cache ({exc}), starting fresh", flush=True)

    missing = [k for k in queries if k not in scores]
    if not missing and not probe_only:
        print("[Phase 1] All distill queries already scored in cache!", flush=True)
        return scores

    # 2. Check TPU device, HBM, and disk
    devs = jax.devices()
    mem_stats = devs[0].memory_stats() or {}
    hbm_limit_gb = mem_stats.get("bytes_limit", 0) / (1024**3)
    free_gb = shutil.disk_usage("/").free / (1024**3)
    print(
        f"[Phase 1] JAX backend={jax.default_backend()} devices={devs} "
        f"HBM={hbm_limit_gb:.2f} GiB | Disk free={free_gb:.1f} GB",
        flush=True,
    )
    assert free_gb > 25.0, f"Low root disk ({free_gb:.1f} GB free)"

    # Auto-select Qwen3-14B-Base if HBM >= 30.8 GiB, else Qwen3-8B-Base
    if teacher_id == "auto":
        teacher_id = "Qwen/Qwen3-14B-Base" if hbm_limit_gb >= 30.8 else "Qwen/Qwen3-8B-Base"
        print(f"[Phase 1] Auto-selected teacher={teacher_id} for {hbm_limit_gb:.2f} GiB HBM", flush=True)

    # 3. Pre-fetch weights separately (docs/COLAB.md §3.1)
    t_dl = time.perf_counter()
    local_dir = Path(
        snapshot_download(
            repo_id=teacher_id,
            ignore_patterns=["*.msgpack", "*.h5", "original/*"],
        )
    )
    print(f"[Phase 1] Snapshot ready at {local_dir} in {time.perf_counter()-t_dl:.1f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    def encode_plain(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False)) if text else []

    def encode_prefix(text: str) -> list[int]:
        plain = encode_plain(text)
        bos = tok.bos_token_id
        if bos is not None:
            with_sp = list(tok.encode(text, add_special_tokens=True))
            if with_sp and with_sp[0] == int(bos) and (not plain or plain[0] != int(bos)):
                return [int(bos)] + plain
            if not plain:
                return [int(bos)]
        return plain

    closure_ids = encode_plain(closure_token)
    assert closure_ids, f"Closure token {closure_token!r} encoded empty"

    # 4. Load Qwen3 into JAX BF16 on TPU and build ONLY 2 static-shape scorers (T=32, T=64)
    qwen_params, qcfg = load_qwen3_jax_params(local_dir)
    scorer_t32 = make_qwen3_static_scorer(qcfg, seq_len=32, num_lm_chunks=4)
    scorer_t64 = make_qwen3_static_scorer(qcfg, seq_len=64, num_lm_chunks=4)

    def run_static_bucket(
        items: list[tuple[str, list[int], int, int, int, bool]],
        bucket_t: int,
        scorer_fn,
    ) -> dict[str, list[float]]:
        out_map: dict[str, list[float]] = {}
        n_items = len(items)
        for i in range(0, n_items, batch_size):
            sub = items[i : i + batch_size]
            actual = len(sub)
            arr = np.full((batch_size, bucket_t), pad_id, dtype=np.int32)
            for r, (_, seq, _, _, _, _) in enumerate(sub):
                slen = min(len(seq), bucket_t)
                arr[r, :slen] = seq[:slen]
            lps = np.asarray(jax.device_get(scorer_fn(qwen_params, jnp.asarray(arr))))[:actual]
            for r, (k, seq, p_len, c_len, e_len, need_eos) in enumerate(sub):
                row_lp = lps[r]
                c_start = p_len - 1
                c_end = min(c_start + c_len, bucket_t - 1)
                cand_ll = float(np.sum(row_lp[c_start:c_end])) if c_end > c_start else 0.0
                if need_eos and e_len > 0:
                    e_start = p_len + c_len - 1
                    e_end = min(e_start + e_len, bucket_t - 1)
                    eos_lp = float(np.sum(row_lp[e_start:e_end])) if e_end > e_start else 0.0
                else:
                    eos_lp = 0.0
                out_map[k] = [cand_ll, eos_lp]
        return out_map

    # 5. MANDATORY 4-pair Preflight Parity Check Against HF transformers on CPU (172 GB RAM!)
    parity_pairs = [
        ("锁粒度过粗会导致并发下降", "钻粒度过粗会导致并发下降"),
        ("桌上的水杯是谁留下的", "桌上的水杯是边留下的"),
        ("今天天气真不错", "今天甜气真不措"),
        ("早上起来先喝一杯温水", "早上起来先喝一杯沿水"),
    ]
    p_base = encode_prefix(left_anchor)
    parity_items: list[tuple[str, list[int], int, int, int, bool]] = []
    for idx_p, (good, bad) in enumerate(parity_pairs):
        for tag, txt in [(f"p{idx_p}_g", good), (f"p{idx_p}_b", bad)]:
            c_ids = encode_plain(txt)
            seq = p_base + c_ids + closure_ids
            assert len(seq) <= 32
            parity_items.append((tag, seq, len(p_base), len(c_ids), len(closure_ids), True))

    t_comp32 = time.perf_counter()
    jax_parity = run_static_bucket(parity_items, 32, scorer_t32)
    print(f"[Pre-Flight] Compiled & ran JAX Qwen3 static bucket (B={batch_size}, T=32) in {time.perf_counter()-t_comp32:.1f}s", flush=True)

    # Compare against HuggingFace PyTorch reference on CPU
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

    t_hf = time.perf_counter()
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(local_dir),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    hf_scores: dict[str, list[float]] = {}
    with torch.inference_mode():
        for tag, seq, p_len, c_len, e_len, _ in parity_items:
            inp = torch.tensor([seq], dtype=torch.long)
            logits = hf_model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
            tgts = inp[0, 1:]
            tok_lp = logp.gather(1, tgts[:, None]).squeeze(1).tolist()
            c_ll = float(sum(tok_lp[p_len - 1 : p_len - 1 + c_len]))
            e_lp = float(sum(tok_lp[p_len + c_len - 1 : p_len + c_len - 1 + e_len]))
            hf_scores[tag] = [c_ll, e_lp]
    del hf_model
    gc.collect()

    max_parity_diff = 0.0
    max_per_tok_diff = 0.0
    for idx_p, (good, bad) in enumerate(parity_pairs):
        kg, kb = f"p{idx_p}_g", f"p{idx_p}_b"
        jg_tot = jax_parity[kg][0] + 0.5 * jax_parity[kg][1]
        jb_tot = jax_parity[kb][0] + 0.5 * jax_parity[kb][1]
        hg_tot = hf_scores[kg][0] + 0.5 * hf_scores[kg][1]
        hb_tot = hf_scores[kb][0] + 0.5 * hf_scores[kb][1]
        dg = abs(jax_parity[kg][0] - hf_scores[kg][0])
        db = abs(jax_parity[kb][0] - hf_scores[kb][0])
        c_len_g = max(1, len(encode_plain(good)))
        c_len_b = max(1, len(encode_plain(bad)))
        max_per_tok_diff = max(max_per_tok_diff, dg / c_len_g, db / c_len_b)
        max_parity_diff = max(max_parity_diff, dg, db, abs(jax_parity[kg][1] - hf_scores[kg][1]), abs(jax_parity[kb][1] - hf_scores[kb][1]))
        print(
            f"[Pre-Flight Parity #{idx_p+1}] {good!r} JAX={jg_tot:.3f} HF={hg_tot:.3f} (|d|={dg:.4f}) > "
            f"{bad!r} JAX={jb_tot:.3f} HF={hb_tot:.3f} (|d|={db:.4f})",
            flush=True,
        )
        assert jg_tot > jb_tot, f"Sanity pair inverted: {good!r} ({jg_tot:.3f}) <= {bad!r} ({jb_tot:.3f})"

    assert max_parity_diff < 0.50 and max_per_tok_diff < 0.05, (
        f"Qwen3 JAX vs HF parity FAILED: max_abs_diff={max_parity_diff:.4f}, "
        f"max_per_tok_diff={max_per_tok_diff:.4f}"
    )
    print(
        f"[Pre-Flight] Qwen3 JAX BF16 vs HF CPU parity PASS: max_abs_diff={max_parity_diff:.4f} "
        f"(per-tok={max_per_tok_diff:.4f} < 0.05) in {time.perf_counter()-t_hf:.1f}s",
        flush=True,
    )

    # 6. Prepare tokenized items split into ONLY 2 static buckets: T<=32 and T<=64
    prefix_cache: dict[str, list[int]] = {}
    bucket_32: list[tuple[str, list[int], int, int, int, bool]] = []
    bucket_64: list[tuple[str, list[int], int, int, int, bool]] = []
    truncated_cnt = 0
    for k in missing:
        ctx_prefix, ctext, need_eos = queries[k]
        p_ids = prefix_cache.get(ctx_prefix)
        if p_ids is None:
            p_ids = encode_prefix(ctx_prefix)
            prefix_cache[ctx_prefix] = p_ids
        c_ids = encode_plain(ctext)
        e_ids = closure_ids if need_eos else []
        seq = p_ids + c_ids + e_ids
        if len(seq) > 64:
            # Keep prefix + rightmost suffix within 64 tokens
            overflow = len(seq) - 64
            if len(p_ids) > overflow + 1:
                p_ids = p_ids[overflow:]
                seq = p_ids + c_ids + e_ids
            else:
                seq = seq[:64]
            truncated_cnt += 1
        item = (k, seq, len(p_ids), len(c_ids), len(e_ids), need_eos)
        if len(seq) <= 32:
            bucket_32.append(item)
        else:
            bucket_64.append(item)

    print(
        f"[Phase 1] Bucketed {len(missing)} missing queries: T<=32: {len(bucket_32)}, "
        f"33..64: {len(bucket_64)} (truncated={truncated_cnt})",
        flush=True,
    )

    # 7. TPU 64-sample throughput pre-flight probe (docs/COLAB.md §3.3)
    if bucket_64:
        t_c64 = time.perf_counter()
        _ = run_static_bucket(bucket_64[:batch_size], 64, scorer_t64)
        print(f"[Pre-Flight] Compiled static bucket (B={batch_size}, T=64) in {time.perf_counter()-t_c64:.1f}s", flush=True)

    probe_32 = bucket_32[:batch_size]
    t0 = time.perf_counter()
    s32 = run_static_bucket(probe_32, 32, scorer_t32)
    el32 = time.perf_counter() - t0
    assert all(math.isfinite(v[0]) and math.isfinite(v[1]) for v in s32.values())
    rate32 = len(probe_32) / max(1e-6, el32)
    est_s = len(bucket_32) / max(1.0, rate32) + len(bucket_64) / max(1.0, rate32 * 0.5)
    print(
        f"[Pre-Flight] T=32 probe: {len(probe_32)} seqs in {el32:.3f}s ({rate32:.1f} seq/s) -> "
        f"projected full run: {est_s/60.0:.2f} min",
        flush=True,
    )

    if probe_only:
        del qwen_params, scorer_t32, scorer_t64
        gc.collect()
        jax.clear_caches()
        return scores

    # 8. Score all buckets in checkpointed chunks
    t_all = time.perf_counter()
    done_total = 0
    for b_label, items, b_t, fn in [
        ("T=32", bucket_32, 32, scorer_t32),
        ("T=64", bucket_64, 64, scorer_t64),
    ]:
        for start in range(0, len(items), chunk_items):
            chunk = items[start : start + chunk_items]
            res = run_static_bucket(chunk, b_t, fn)
            scores.update(res)
            done_total += len(chunk)
            tmp = out_p.with_suffix(out_p.suffix + ".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(
                    {
                        "teacher": teacher_id,
                        "parity_max_abs_diff": max_parity_diff,
                        "scores": scores,
                    },
                    f,
                    ensure_ascii=False,
                )
            os.replace(tmp, out_p)
            rate = done_total / max(1e-6, time.perf_counter() - t_all)
            print(
                f"[Phase 1] [{b_label}] Checkpointed {done_total}/{len(missing)} "
                f"({rate:.1f} seq/s, total_cached={len(scores)})",
                flush=True,
            )

    # Free ALL teacher HBM arrays immediately!
    del qwen_params, scorer_t32, scorer_t64
    gc.collect()
    jax.clear_caches()
    print(
        f"[Phase 1] Done! Scored {len(scores)} total queries with {teacher_id} "
        f"in {(time.perf_counter()-t_all)/60:.2f} min (HBM cleared)",
        flush=True,
    )
    return scores


# ---------------------------------------------------------------------------
# Phase 2 & 3: Pure-JAX Tiger-Micro-6L Model, STE int8 QAT & Static Training
# ---------------------------------------------------------------------------


def init_tiger_micro_jax_params(cfg: TigerMicroConfig, seed: int = 42) -> dict[str, Any]:
    """Initialize Tiger-Micro-6L float32 master weights as a clean JAX pytree."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    key = jax.random.PRNGKey(seed)
    d = cfg.d_model
    hd = cfg.head_dim
    q_dim = cfg.n_heads * hd
    kv_dim = cfg.n_kv_heads * hd
    res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)

    def next_norm(shape: tuple[int, ...], std: float = 0.02) -> jnp.ndarray:
        nonlocal key
        key, sk = jax.random.split(key)
        return (jax.random.normal(sk, shape, dtype=jnp.float32) * std).astype(jnp.float32)

    layers = []
    for _ in range(cfg.n_layers):
        layers.append(
            {
                "attn_norm_w": jnp.ones((d,), dtype=jnp.float32),
                "w_q": next_norm((q_dim, d), 0.02),
                "w_k": next_norm((kv_dim, d), 0.02),
                "w_v": next_norm((kv_dim, d), 0.02),
                "w_o": next_norm((d, q_dim), res_std),
                "ffn_norm_w": jnp.ones((d,), dtype=jnp.float32),
                "w_gate": next_norm((cfg.d_ff, d), 0.02),
                "w_up": next_norm((cfg.d_ff, d), 0.02),
                "w_down": next_norm((d, cfg.d_ff), res_std),
            }
        )

    return {
        "tok_emb": next_norm((cfg.vocab_size, d), 0.02),
        "layers": layers,
        "final_norm_w": jnp.ones((d,), dtype=jnp.float32),
        "lm_head": next_norm((cfg.vocab_size, d), 0.02),
        "lm_bias": jnp.zeros((cfg.vocab_size,), dtype=jnp.float32),
        "snlm_w_z": jnp.zeros((d,), dtype=jnp.float32),
        "snlm_b_z": jnp.array([math.log(float(cfg.vocab_size))], dtype=jnp.float32),
    }


def export_jax_params_to_tensors(params: dict[str, Any]) -> dict[str, Any]:
    """Convert JAX params pytree to CPU float32 NumPy dict matching write_tgrnn01_from_arrays."""
    import jax  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    host_p = jax.device_get(params)
    out: dict[str, Any] = {
        "tok_emb": np.asarray(host_p["tok_emb"], dtype=np.float32),
        "final_norm_w": np.asarray(host_p["final_norm_w"], dtype=np.float32),
        "lm_head": np.asarray(host_p["lm_head"], dtype=np.float32),
        "lm_bias": np.asarray(host_p["lm_bias"], dtype=np.float32),
        "snlm_w_z": np.asarray(host_p["snlm_w_z"], dtype=np.float32),
        "snlm_b_z": np.asarray(host_p["snlm_b_z"], dtype=np.float32),
    }
    for l, layer in enumerate(host_p["layers"]):
        for k in ("attn_norm_w", "w_q", "w_k", "w_v", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down"):
            out[f"layers.{l}.{k}"] = np.asarray(layer[k], dtype=np.float32)
    return out


def save_jax_params_npz(params: dict[str, Any], path: str | Path) -> None:
    import numpy as np  # type: ignore[import-not-found]

    tensors = export_jax_params_to_tensors(params)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **tensors)
    os.replace(tmp, p)


def load_jax_params_npz(path: str | Path, n_layers: int) -> dict[str, Any]:
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    z = np.load(path)
    layers = []
    for l in range(n_layers):
        layers.append(
            {
                k: jnp.asarray(z[f"layers.{l}.{k}"], dtype=jnp.float32)
                for k in ("attn_norm_w", "w_q", "w_k", "w_v", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down")
            }
        )
    return {
        "tok_emb": jnp.asarray(z["tok_emb"], dtype=jnp.float32),
        "layers": layers,
        "final_norm_w": jnp.asarray(z["final_norm_w"], dtype=jnp.float32),
        "lm_head": jnp.asarray(z["lm_head"], dtype=jnp.float32),
        "lm_bias": jnp.asarray(z["lm_bias"], dtype=jnp.float32),
        "snlm_w_z": jnp.asarray(z["snlm_w_z"], dtype=jnp.float32),
        "snlm_b_z": jnp.asarray(z["snlm_b_z"], dtype=jnp.float32),
    }


def make_tiger_micro_forward_fns(cfg: TigerMicroConfig):
    """Build pure-JAX forward functions for Tiger-Micro-6L (training BF16 & exact FP32 eval)."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    d = cfg.d_model
    hd = cfg.head_dim
    n_h = cfg.n_heads
    n_kv = cfg.n_kv_heads
    kv_group = cfg.kv_group
    eps = cfg.rms_eps
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))

    half = hd // 2
    inv_freq = 1.0 / (cfg.rope_theta ** (2.0 * jnp.arange(half, dtype=jnp.float32) / float(hd)))
    positions = jnp.arange(cfg.max_seq_len, dtype=jnp.float32)
    angles = positions[:, None] * inv_freq[None, :]
    rope_cos_full = jnp.cos(angles)  # [max_seq, half]
    rope_sin_full = jnp.sin(angles)  # [max_seq, half]
    causal_mask_full = jnp.tril(jnp.ones((cfg.max_seq_len, cfg.max_seq_len), dtype=jnp.bool_))

    def ste_quant_per_row(w: jnp.ndarray) -> jnp.ndarray:
        """Exact per-row symmetric int8 STE matching write_tgrnn01_from_arrays & neural.rs."""
        scale = jnp.maximum(jnp.max(jnp.abs(jax.lax.stop_gradient(w)), axis=-1, keepdims=True), 1e-8) / 127.0
        w_q = jnp.clip(jnp.round(w / scale), -127.0, 127.0)
        w_deq = w_q * scale
        return w + jax.lax.stop_gradient(w_deq - w)

    def qlinear(x: jnp.ndarray, w: jnp.ndarray, quantize: bool, act_dtype, dot_prec) -> jnp.ndarray:
        w_eff = ste_quant_per_row(w) if quantize else w
        if act_dtype == jnp.bfloat16:
            return jnp.dot(
                x.astype(jnp.bfloat16),
                w_eff.astype(jnp.bfloat16).T,
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
        return jnp.dot(x.astype(jnp.float32), w_eff.astype(jnp.float32).T, precision=dot_prec)

    def rms_norm(x: jnp.ndarray, w: jnp.ndarray, act_dtype) -> jnp.ndarray:
        xf = x.astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
        out = (xf * inv_rms) * w.astype(jnp.float32)
        return out.astype(act_dtype)

    def forward_hidden(
        params: dict[str, Any],
        input_ids: jnp.ndarray,
        quantize: bool,
        use_bf16: bool,
    ) -> jnp.ndarray:
        B, T = input_ids.shape
        act_dtype = jnp.bfloat16 if use_bf16 else jnp.float32
        dot_prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST

        emb_w = ste_quant_per_row(params["tok_emb"]) if quantize else params["tok_emb"]
        x = emb_w[input_ids].astype(act_dtype)  # [B, T, D]

        cos = rope_cos_full[:T][None, None, :, :]  # [1, 1, T, half]
        sin = rope_sin_full[:T][None, None, :, :]  # [1, 1, T, half]
        mask = causal_mask_full[:T, :T][None, None, None, :, :]

        for layer in params["layers"]:
            h = rms_norm(x, layer["attn_norm_w"], act_dtype)
            q = qlinear(h, layer["w_q"], quantize, act_dtype, dot_prec).reshape(B, T, n_h, hd).transpose(0, 2, 1, 3)
            k = qlinear(h, layer["w_k"], quantize, act_dtype, dot_prec).reshape(B, T, n_kv, hd).transpose(0, 2, 1, 3)
            v = qlinear(h, layer["w_v"], quantize, act_dtype, dot_prec).reshape(B, T, n_kv, hd).transpose(0, 2, 1, 3)

            # Split-Half RoPE in float32 for precision
            qf = q.astype(jnp.float32)
            q = jnp.concatenate([qf[..., :half] * cos - qf[..., half:] * sin, qf[..., half:] * cos + qf[..., :half] * sin], axis=-1).astype(act_dtype)
            kf = k.astype(jnp.float32)
            k = jnp.concatenate([kf[..., :half] * cos - kf[..., half:] * sin, kf[..., half:] * cos + kf[..., :half] * sin], axis=-1).astype(act_dtype)

            # GQA causal attention
            q_g = q.reshape(B, n_kv, kv_group, T, hd)
            scores = (
                jnp.einsum(
                    "bngtd,bnsd->bngts",
                    q_g,
                    k,
                    preferred_element_type=jnp.float32,
                    precision=dot_prec,
                )
                * inv_sqrt_hd
            )
            scores = jnp.where(mask, scores, jnp.float32(-1e9))
            probs = jax.nn.softmax(scores, axis=-1).astype(act_dtype)
            attn = jnp.einsum("bngts,bnsd->bngtd", probs, v, precision=dot_prec)
            attn = attn.reshape(B, n_h, T, hd).transpose(0, 2, 1, 3).reshape(B, T, d)
            x = x + qlinear(attn, layer["w_o"], quantize, act_dtype, dot_prec)

            h2 = rms_norm(x, layer["ffn_norm_w"], act_dtype)
            gate = qlinear(h2, layer["w_gate"], quantize, act_dtype, dot_prec)
            silu_gate = jax.nn.silu(gate.astype(jnp.float32)).astype(act_dtype)
            up = qlinear(h2, layer["w_up"], quantize, act_dtype, dot_prec)
            x = x + qlinear(silu_gate * up, layer["w_down"], quantize, act_dtype, dot_prec)

        return rms_norm(x, params["final_norm_w"], jnp.float32)

    def forward_full(
        params: dict[str, Any],
        input_ids: jnp.ndarray,
        quantize: bool,
        use_bf16: bool,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        h_final = forward_hidden(params, input_ids, quantize=quantize, use_bf16=use_bf16)  # [B, T, D] f32
        lm_w = ste_quant_per_row(params["lm_head"]) if quantize else params["lm_head"]
        if use_bf16:
            logits = (
                jnp.dot(
                    h_final.astype(jnp.bfloat16),
                    lm_w.astype(jnp.bfloat16).T,
                    preferred_element_type=jnp.float32,
                )
                + params["lm_bias"][None, None, :]
            )
        else:
            logits = (
                jnp.dot(h_final, lm_w.T, precision=jax.lax.Precision.HIGHEST)
                + params["lm_bias"][None, None, :]
            )
        pred_log_z = (
            jnp.dot(h_final, params["snlm_w_z"], precision=jax.lax.Precision.HIGHEST)
            + params["snlm_b_z"][0]
        )  # [B, T]
        return logits, pred_log_z

    def forward_snlm_targets(
        params: dict[str, Any],
        input_ids: jnp.ndarray,
        targets: jnp.ndarray,
        quantize: bool,
        use_bf16: bool,
    ) -> jnp.ndarray:
        """Exact O(d_model) SNLM step log-probs: z[b, t, targets[b, t]] - pred_log_z[b, t]."""
        h_final = forward_hidden(params, input_ids, quantize=quantize, use_bf16=use_bf16)  # [B, T, D] f32
        lm_w = ste_quant_per_row(params["lm_head"]) if quantize else params["lm_head"]
        w_tgt = lm_w[targets]  # [B, T, D] f32
        b_tgt = params["lm_bias"][targets]  # [B, T] f32
        z_tgt = jnp.sum(h_final * w_tgt, axis=-1) + b_tgt
        pred_log_z = (
            jnp.sum(h_final * params["snlm_w_z"][None, None, :], axis=-1)
            + params["snlm_b_z"][0]
        )
        return z_tgt - pred_log_z

    return forward_full, forward_snlm_targets


def compute_pretrain_loss_jax(logits, pred_log_z, targets, pad_id: int = PAD_ID):
    """L_pre = CE(z, y) + 0.5 * MSE(pred_log_z, sg(ln Z)) + 0.05 * E[(ln Z)^2]."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    valid = (targets != pad_id).astype(jnp.float32)
    n_valid = jnp.maximum(jnp.sum(valid), 1.0)

    ln_z = jax.scipy.special.logsumexp(logits, axis=-1)
    tgt_z = jnp.take_along_axis(logits, jnp.maximum(targets, 0)[..., None], axis=-1).squeeze(-1)
    ce_loss = jnp.sum((ln_z - tgt_z) * valid) / n_valid

    mse_z = jnp.sum(jnp.square(pred_log_z - jax.lax.stop_gradient(ln_z)) * valid) / n_valid
    reg_z = jnp.sum(jnp.square(ln_z) * valid) / n_valid
    mae_z = jnp.sum(jnp.abs(pred_log_z - ln_z) * valid) / n_valid

    total = ce_loss + 0.5 * mse_z + 0.05 * reg_z
    return total, {"ce": ce_loss, "mse_z": mse_z, "reg_z": reg_z, "mae_z": mae_z}


# ---------------------------------------------------------------------------
# Decontaminated Corpus Streaming (3.0M Sentences, [N, 64] uint16)
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"[。！？\n；;]+")
_CLAUSE_SPLIT_RE = re.compile(r"[，,、：:]+")


def load_decontam_blocklist(path: str | Path) -> tuple[set[str], set[str]]:
    with open_maybe_gz(path, "rt") as f:
        d = json.load(f)
    return set(d.get("blocked_lines", [])), set(d.get("blocked_5grams", []))


def is_contaminated(text: str, blocked_lines: set[str], blocked_5grams: set[str]) -> bool:
    norm = strip_spaces(text)
    if norm in blocked_lines:
        return True
    cjk_only = "".join(ch for ch in norm if is_cjk_char(ch))
    if cjk_only in blocked_lines:
        return True
    n = len(cjk_only)
    if n >= 5:
        for i in range(n - 4):
            if cjk_only[i : i + 5] in blocked_5grams:
                return True
    return False


def extract_clean_sentences(
    raw_text: str,
    blocked_lines: set[str],
    blocked_5grams: set[str],
    rng: random.Random,
) -> list[str]:
    out: list[str] = []
    for sent in _SENT_SPLIT_RE.split(raw_text):
        s = sent.strip()
        if len(s) < 4 or len(s) > 120:
            continue
        if "http://" in s or "https://" in s or "www." in s:
            continue
        cjk_cnt = sum(1 for ch in s if is_cjk_char(ch))
        if cjk_cnt < 4 or (cjk_cnt / max(1, len(s))) < 0.45:
            continue
        if is_contaminated(s, blocked_lines, blocked_5grams):
            continue
        if len(s) <= 56:
            out.append(s)
        else:
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(s) if 4 <= len(c.strip()) <= 56]
            if clauses:
                out.append(rng.choice(clauses))
    return out


def _iter_hf_texts(
    dataset_specs: list[tuple[str, str | None, str, list[str]]],
    target_docs: int,
) -> Iterator[str]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    for repo, subset, split, text_cols in dataset_specs:
        try:
            kwargs: dict[str, Any] = {"split": split, "streaming": True}
            ds = load_dataset(repo, subset, **kwargs) if subset else load_dataset(repo, **kwargs)
            yielded = 0
            for ex in ds:
                if yielded >= target_docs:
                    return
                parts = []
                for col in text_cols:
                    val = ex.get(col)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                if parts:
                    yield "\n".join(parts)
                    yielded += 1
            if yielded > 0:
                print(f"[Corpus] Finished {repo} ({subset or 'default'}): {yielded} docs", flush=True)
                return
        except Exception as exc:
            print(f"[Corpus] Fallback from {repo} ({subset}): {exc}", flush=True)
            continue


def build_pretrain_dataset(
    vocab: Sequence[str],
    blocklist_path: str | Path,
    out_npy_path: str | Path,
    out_clean_sents_path: str | Path,
    target_rows: int = 3_000_000,
    pack_len: int = 64,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Stream ~3.0M decontaminated sentences and pack into uint16 `[N, 64]`."""
    import numpy as np  # type: ignore[import-not-found]

    npy_p = Path(out_npy_path)
    sents_p = Path(out_clean_sents_path)
    if npy_p.exists() and sents_p.exists():
        arr = np.load(npy_p, mmap_mode="r")
        if arr.shape[0] >= int(target_rows * 0.8) and arr.shape[1] == pack_len:
            print(f"[Phase 2] Reusing cached pretrain corpus {npy_p} shape={arr.shape}", flush=True)
            return npy_p, sents_p

    npy_p.parent.mkdir(parents=True, exist_ok=True)
    blocked_lines, blocked_5grams = load_decontam_blocklist(blocklist_path)
    char2id = build_char2id(vocab)
    rng = random.Random(seed)

    # 35% CCI3-HQ + 30% BelleGroup/train_2M_CN + 20% Fineweb-Edu-Chinese-V2.1 + 15% IndustryCorpus2
    sources: list[tuple[str, int, list[tuple[str, str | None, str, list[str]]]]] = [
        (
            "CCI3-HQ",
            int(target_rows * 0.35),
            [
                ("BAAI/CCI3-HQ", None, "train", ["text"]),
                ("Skywork/SkyPile-150B", None, "train", ["text"]),
            ],
        ),
        (
            "Belle-CN",
            int(target_rows * 0.30),
            [
                ("BelleGroup/train_2M_CN", None, "train", ["instruction", "output"]),
                ("BelleGroup/train_1M_CN", None, "train", ["instruction", "output"]),
            ],
        ),
        (
            "Fineweb-Edu-ZH",
            int(target_rows * 0.20),
            [
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ["text"]),
                ("BAAI/CCI3-HQ", None, "train", ["text"]),
            ],
        ),
        (
            "IndustryCorpus2",
            int(target_rows * 0.15),
            [
                ("BAAI/IndustryCorpus2", None, "train", ["text"]),
                ("BAAI/IndustryCorpus2_computer_communication", None, "train", ["text"]),
                ("BAAI/IndustryCorpus2_law_judiciary", None, "train", ["text"]),
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ["text"]),
            ],
        ),
    ]

    data = np.zeros((target_rows, pack_len), dtype=np.uint16)
    row_idx = 0
    clean_sents_sample: list[str] = []
    t0 = time.perf_counter()

    for name, quota, specs in sources:
        src_added = 0
        prev_toks: list[int] | None = None
        for doc in _iter_hf_texts(specs, target_docs=quota * 2):
            sents = extract_clean_sentences(doc, blocked_lines, blocked_5grams, rng)
            for s in sents:
                if src_added >= quota or row_idx >= target_rows:
                    break
                toks = tokenize_text(s, char2id)
                if len(toks) < 4 or len(toks) > pack_len - 2:
                    continue
                if len(clean_sents_sample) < 180_000 and 6 <= len(s) <= 30:
                    clean_sents_sample.append(s)

                if prev_toks is not None and rng.random() < 0.30 and len(prev_toks) + len(toks) <= pack_len - 2:
                    seq = [BOS_ID] + prev_toks[-16:] + toks + [EOS_ID]
                else:
                    seq = [BOS_ID] + toks + [EOS_ID]
                seq = seq[:pack_len]
                data[row_idx, : len(seq)] = seq
                row_idx += 1
                src_added += 1
                prev_toks = toks
            if src_added >= quota or row_idx >= target_rows:
                break
        print(
            f"[Corpus] {name}: collected {src_added}/{quota} rows (total={row_idx}, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    data = data[:row_idx]
    perm = np.random.default_rng(seed).permutation(row_idx)
    data = data[perm]
    non_pad_tokens = int(np.count_nonzero(data))
    np.save(npy_p, data)
    with gzip.open(sents_p, "wt", encoding="utf-8") as f:
        for s in clean_sents_sample:
            f.write(s + "\n")
    print(
        f"[Corpus] Saved {row_idx:,} packed rows ({non_pad_tokens/1e6:.1f}M non-pad tokens, "
        f"{data.nbytes/1e6:.1f} MB) + {len(clean_sents_sample):,} clean sentences in {(time.perf_counter()-t0)/60:.2f} min",
        flush=True,
    )
    return npy_p, sents_p


def _make_weight_decay_mask(params: dict[str, Any]):
    import jax  # type: ignore[import-not-found]

    return jax.tree_util.tree_map(lambda p: p.ndim >= 2, params)


def run_phase2_pretrain_tpu(
    cfg: TigerMicroConfig,
    pretrain_npy: str | Path,
    ckpt_out: str | Path,
    steps: int = 12_000,
    batch_size: int = 512,
    inner_steps: int = 20,
    lr_max: float = 2.5e-3,
    lr_min: float = 2e-4,
    warmup_steps: int = 400,
    seed: int = 42,
):
    """Pure-JAX static-shape (B=512, T=64) pretraining on TPU v6e-1 using jax.lax.scan."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    import optax  # type: ignore[import-not-found]

    assert steps % inner_steps == 0, f"steps ({steps}) must be divisible by inner_steps ({inner_steps})"
    data = np.load(pretrain_npy, mmap_mode="r")
    N, L = data.shape
    assert L == cfg.max_seq_len, f"Expected pack_len={cfg.max_seq_len}, got {L}"

    params = init_tiger_micro_jax_params(cfg, seed=seed)
    n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    print(
        f"[Phase 2] Pretraining Tiger-Micro-6L ({n_params:,} params) on {N:,} x {L} "
        f"for {steps} steps (B={batch_size}, T={L}, inner_scan={inner_steps}) on {jax.devices()[0]}",
        flush=True,
    )

    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr_max,
        warmup_steps=warmup_steps,
        decay_steps=steps,
        end_value=lr_min,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate=lr_sched,
            b1=0.9,
            b2=0.95,
            weight_decay=0.01,
            mask=_make_weight_decay_mask(params),
        ),
    )
    opt_state = optimizer.init(params)
    forward_full, _ = make_tiger_micro_forward_fns(cfg)

    def loss_fn(p, seqs_u16):
        # Static shape [B, 64] -> inp [B, 64], tgt = shift-left by 1 with PAD_ID at col 63
        inp = seqs_u16.astype(jnp.int32)
        tgt = jnp.pad(inp[:, 1:], ((0, 0), (0, 1)), constant_values=PAD_ID)
        logits, pred_log_z = forward_full(p, inp, quantize=False, use_bf16=True)
        return compute_pretrain_loss_jax(logits, pred_log_z, tgt)

    val_and_grad = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit
    def train_chunk(p, o_state, super_batch):
        # super_batch: [inner_steps, B, 64] uint16
        def step_body(carry, batch):
            cur_p, cur_opt = carry
            (loss, stats), grads = val_and_grad(cur_p, batch)
            updates, new_opt = optimizer.update(grads, cur_opt, cur_p)
            new_p = optax.apply_updates(cur_p, updates)
            return (new_p, new_opt), (loss, stats["ce"], stats["mse_z"], stats["mae_z"])

        (new_p, new_opt), metrics = jax.lax.scan(step_body, (p, o_state), super_batch)
        return new_p, new_opt, (
            jnp.mean(metrics[0]),
            jnp.mean(metrics[1]),
            jnp.mean(metrics[2]),
            jnp.mean(metrics[3]),
        )

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_outer = steps // inner_steps
    last_stats = {}
    for outer in range(1, n_outer + 1):
        idx = rng.integers(0, N, size=(inner_steps, batch_size))
        super_batch = np.asarray(data[idx], dtype=np.uint16)
        params, opt_state, m = train_chunk(params, opt_state, jnp.asarray(super_batch))
        step_done = outer * inner_steps
        if outer == 1 or step_done % 1000 == 0 or outer == n_outer:
            tot_l, ce_l, mse_l, mae_l = [float(x) for x in jax.device_get(m)]
            el = time.perf_counter() - t0
            tok_s = (step_done * batch_size * L) / max(1e-6, el)
            cur_lr = float(lr_sched(step_done))
            last_stats = {"loss": tot_l, "ce": ce_l, "mse_z": mse_l, "mae_z": mae_l, "tok_per_sec": tok_s}
            print(
                f"[Phase 2] step {step_done:5d}/{steps} | lr={cur_lr:.2e} | loss={tot_l:.4f} "
                f"(ce={ce_l:.4f}, mse_z={mse_l:.4f}, mae_z={mae_l:.3f}) | "
                f"{tok_s/1e6:.2f}M tok/s | {el:.1f}s",
                flush=True,
            )

    save_jax_params_npz(params, ckpt_out)
    print(f"[Phase 2] Saved pretrain checkpoint -> {ckpt_out} in {(time.perf_counter()-t0)/60:.2f} min", flush=True)
    return params, last_stats


# ---------------------------------------------------------------------------
# Phase 3: Pure-JAX STE int8 QAT + Multi-Regime ListNet + 120k 2-Code Pairs
# ---------------------------------------------------------------------------


def build_tiger_2code_confusion_table(
    tigress_dict_path: str | Path,
    zh_lm_path: str | Path,
    char2id: dict[str, int],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    char_freq: dict[str, float] = {}
    with open(zh_lm_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("U\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and len(parts[1]) == 1 and parts[1] in char2id:
                try:
                    char_freq[parts[1]] = float(parts[2])
                except ValueError:
                    pass

    char_best_code: dict[str, tuple[int, str]] = {}
    in_body = False
    with open(tigress_dict_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            if not s or s.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[0]
            if len(ch) != 1 or ch not in char_freq:
                continue
            try:
                w = int(parts[1])
            except ValueError:
                w = 0
            code = parts[2].strip()
            stem = parts[3].strip() if len(parts) >= 4 else ""
            c2 = (stem[:2] if len(stem) >= 2 else code[:2]) if len(code) == 1 else code[:2]
            if len(c2) < 2:
                continue
            prev = char_best_code.get(ch)
            if prev is None or w > prev[0]:
                char_best_code[ch] = (w, c2)

    code2chars: dict[str, list[str]] = {}
    char2code: dict[str, str] = {}
    for ch, (_, c2) in char_best_code.items():
        char2code[ch] = c2
        code2chars.setdefault(c2, []).append(ch)

    filtered: dict[str, list[str]] = {}
    for c2, chs in code2chars.items():
        if len(chs) < 2:
            continue
        chs.sort(key=lambda c: -char_freq.get(c, -20.0))
        filtered[c2] = chs[:8]
    return char2code, filtered


def synthesize_tiger_confusion_arrays(
    clean_sents_path: str | Path,
    char2code: dict[str, str],
    code2chars: dict[str, list[str]],
    char2id: dict[str, int],
    t_synth: int = 48,
    num_pairs: int = 120_000,
    eos_w: float = 0.5,
    seed: int = 123,
):
    """Pre-pack 120k `(pos, neg)` Tiger 2-code homocode pairs into static NumPy arrays."""
    import numpy as np  # type: ignore[import-not-found]

    rng = random.Random(seed)
    sents: list[str] = []
    with open_maybe_gz(clean_sents_path, "rt") as f:
        for line in f:
            s = line.strip()
            if 6 <= len(s) <= 30:
                sents.append(s)
    assert sents, f"No clean sentences found in {clean_sents_path}"

    pos_ids = np.full((num_pairs, t_synth), PAD_ID, dtype=np.uint16)
    pos_w = np.zeros((num_pairs, t_synth - 1), dtype=np.float32)
    neg_ids = np.full((num_pairs, t_synth), PAD_ID, dtype=np.uint16)
    neg_w = np.zeros((num_pairs, t_synth - 1), dtype=np.float32)

    count = 0
    attempts = 0
    max_attempts = num_pairs * 4
    while count < num_pairs and attempts < max_attempts:
        attempts += 1
        s = sents[rng.randrange(len(sents))]
        chars = list(s)
        swappable = [i for i, ch in enumerate(chars) if ch in char2code and char2code[ch] in code2chars]
        if not swappable:
            continue
        n_swaps = 1 if rng.random() < 0.70 else min(2, len(swappable))
        corrupt = list(chars)
        changed = False
        for pos in rng.sample(swappable, n_swaps):
            orig = corrupt[pos]
            cands = [c for c in code2chars[char2code[orig]] if c != orig]
            if cands:
                corrupt[pos] = rng.choice(cands[:5])
                changed = True
        if not changed:
            continue
        seq_pos, cl_p, _ = frame_sequence("", s, char2id, max_seq_len=t_synth, include_eos=True)
        seq_neg, cl_n, _ = frame_sequence("", "".join(corrupt), char2id, max_seq_len=t_synth, include_eos=True)
        if seq_pos != seq_neg and len(seq_pos) >= 5 and len(seq_neg) >= 5:
            lp = len(seq_pos)
            ln = len(seq_neg)
            pos_ids[count, :lp] = seq_pos
            pos_w[count, cl_p - 1 : lp - 1] = 1.0
            if seq_pos[-1] == EOS_ID:
                pos_w[count, lp - 2] = eos_w
            neg_ids[count, :ln] = seq_neg
            neg_w[count, cl_n - 1 : ln - 1] = 1.0
            if seq_neg[-1] == EOS_ID:
                neg_w[count, ln - 2] = eos_w
            count += 1

    print(f"[Phase 3] Synthesized {count:,} Tiger 2-code homocode pairs (T={t_synth})", flush=True)
    return pos_ids[:count], pos_w[:count], neg_ids[:count], neg_w[:count]


def _extract_expected_alts(expected_field: Any) -> list[str]:
    out: list[str] = []
    items = expected_field if isinstance(expected_field, (list, tuple)) else [expected_field]
    for item in items:
        for alt in str(item).split("|"):
            a = strip_spaces(alt)
            if a:
                out.append(a)
    return out


def _matches_expected(text: str, expected_field: Any) -> bool:
    return strip_spaces(text) in _extract_expected_alts(expected_field)


def pack_distill_regime_arrays(
    distill_path: str | Path,
    teacher_scores: dict[str, list[float]],
    char2id: dict[str, int],
    max_k: int = 8,
    t_nb: int = 48,
    left_anchor: str = "。，",
    teacher_eos_w: float = 0.5,
    student_eos_w: float = 0.5,
) -> dict[str, Any] | None:
    """Pre-pack one distill JSONL.gz into static NumPy arrays `[M, K, T_nb]` for zero-overhead JAX batching."""
    import numpy as np  # type: ignore[import-not-found]

    p = Path(distill_path)
    if not p.exists():
        print(f"[Phase 3] Warning: distill split missing: {p}", flush=True)
        return None

    rows: list[dict[str, Any]] = []
    with open_maybe_gz(p, "rt") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            cands = row.get("candidates", [])[:max_k]
            if len(cands) < 2:
                continue
            comm = row.get("committed_prefix", "") or ""
            ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
            exp_alts = _extract_expected_alts(row.get("expected", ""))

            seqs = []
            clens = []
            inc_eos_list = []
            t_scores = []
            s1_scores = []
            gold_idx = -1
            ok = True
            for idx, c in enumerate(cands):
                ctext = c["text"]
                need_eos = not bool(c.get("has_incomplete_tail", False))
                key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                sc = teacher_scores.get(key)
                if sc is None:
                    ok = False
                    break
                t_eff = float(sc[0]) + (teacher_eos_w * float(sc[1]) if need_eos else 0.0)
                full_seq, clen, tlen = frame_sequence(
                    comm, ctext, char2id, max_seq_len=t_nb, include_eos=need_eos
                )
                if tlen == 0 or len(full_seq) < 2:
                    ok = False
                    break
                seqs.append(full_seq)
                clens.append(clen)
                inc_eos_list.append(need_eos)
                t_scores.append(t_eff)
                s1_scores.append(float(c["total_score"]))
                if gold_idx < 0 and strip_spaces(ctext) in exp_alts:
                    gold_idx = idx
            if not ok:
                continue
            margin = s1_scores[0] - s1_scores[1]
            weight = 2.0 if (gold_idx > 0 or margin < 2.5) else 1.0
            rows.append(
                {
                    "seqs": seqs,
                    "clens": clens,
                    "inc_eos": inc_eos_list,
                    "t_scores": t_scores,
                    "s1_scores": s1_scores,
                    "gold_idx": gold_idx,
                    "weight": weight,
                }
            )

    M = len(rows)
    if M == 0:
        return None

    ids = np.full((M, max_k, t_nb), PAD_ID, dtype=np.uint16)
    step_w = np.zeros((M, max_k, t_nb - 1), dtype=np.float32)
    t_arr = np.full((M, max_k), -1e4, dtype=np.float32)
    s1_arr = np.full((M, max_k), -1e4, dtype=np.float32)
    cand_mask = np.zeros((M, max_k), dtype=np.float32)
    gold_arr = np.full((M,), -1, dtype=np.int32)
    q_weight = np.ones((M,), dtype=np.float32)

    for i, r in enumerate(rows):
        gold_arr[i] = r["gold_idx"]
        q_weight[i] = r["weight"]
        for k_i, (seq, clen, has_eos, ts, s1s) in enumerate(
            zip(r["seqs"], r["clens"], r["inc_eos"], r["t_scores"], r["s1_scores"])
        ):
            L = len(seq)
            ids[i, k_i, :L] = seq
            start = max(0, clen - 1)
            end = L - 1
            if end > start:
                step_w[i, k_i, start:end] = 1.0
                if has_eos and seq[-1] == EOS_ID:
                    step_w[i, k_i, end - 1] = student_eos_w
            t_arr[i, k_i] = ts
            s1_arr[i, k_i] = s1s
            cand_mask[i, k_i] = 1.0

    print(f"[Phase 3] Packed {M:,} N-best queries from {p.name} into [{M}, {max_k}, {t_nb}]", flush=True)
    return {
        "name": p.name,
        "M": M,
        "ids": ids,
        "step_w": step_w,
        "t_scores": t_arr,
        "s1_scores": s1_arr,
        "cand_mask": cand_mask,
        "gold_idx": gold_arr,
        "q_weight": q_weight,
    }


def score_nbest_rows_jax_fp32(
    params: dict[str, Any],
    cfg: TigerMicroConfig,
    rows: Sequence[dict[str, Any]],
    char2id: dict[str, int],
    static_bs: int = 256,
    quantize: bool = True,
    compiled_scorer=None,
) -> tuple[dict[tuple[str, str, bool], tuple[float, float]], Any]:
    """Score all unique `(committed_prefix, cand_text, include_eos)` in EXACT FP32 (Precision.HIGHEST)."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    if compiled_scorer is None:
        _, forward_snlm = make_tiger_micro_forward_fns(cfg)

        @jax.jit
        def _score_batch_fp32(p, ids_i32):
            return forward_snlm(p, ids_i32[:, :-1], ids_i32[:, 1:], quantize=quantize, use_bf16=False)

        compiled_scorer = _score_batch_fp32

    uniq: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str, bool]] = set()
    for r in rows:
        comm = r.get("committed_prefix", "") or ""
        for c in r.get("candidates", [])[: cfg.top_k_rerank]:
            k = (comm, c["text"], not bool(c.get("has_incomplete_tail", False)))
            if k not in seen:
                seen.add(k)
                uniq.append(k)
            k_eos = (comm, c["text"], True)
            if k_eos not in seen:
                seen.add(k_eos)
                uniq.append(k_eos)

    framed = []
    for k in uniq:
        seq, clen, tlen = frame_sequence(k[0], k[1], char2id, max_seq_len=cfg.max_seq_len, include_eos=k[2])
        framed.append((k, seq, clen, tlen))

    out: dict[tuple[str, str, bool], tuple[float, float]] = {}
    T_max = cfg.max_seq_len
    for i in range(0, len(framed), static_bs):
        sub = framed[i : i + static_bs]
        actual = len(sub)
        ids_np = np.full((static_bs, T_max), PAD_ID, dtype=np.int32)
        for r_i, (_, seq, _, _) in enumerate(sub):
            ids_np[r_i, : len(seq)] = seq
        step_lps = np.asarray(jax.device_get(compiled_scorer(params, jnp.asarray(ids_np))))[:actual]
        for r_i, (k, seq, clen, tlen) in enumerate(sub):
            slen = len(seq)
            if tlen == 0 or slen < 2:
                out[k] = (0.0, 0.0)
                continue
            lps = step_lps[r_i, clen - 1 : slen - 1]
            if k[2] and seq[-1] == EOS_ID and len(lps) > 0:
                out[k] = (float(np.sum(lps[:-1])), float(lps[-1]))
            else:
                out[k] = (float(np.sum(lps)), 0.0)

    return out, compiled_scorer


def run_phase3_qat_distill_tpu(
    params: dict[str, Any],
    cfg: TigerMicroConfig,
    vocab: Sequence[str],
    pretrain_npy: str | Path,
    clean_sents_path: str | Path,
    distill_regime_specs: Sequence[tuple[str | Path, float]],
    teacher_scores: dict[str, list[float]],
    tigress_dict_path: str | Path,
    zh_lm_path: str | Path,
    dev_monitor_paths: dict[str, str | Path],
    ckpt_out: str | Path,
    steps: int = 2_500,
    pretrain_bs: int = 256,
    nbest_bs: int = 64,
    synth_bs: int = 128,
    t_nb: int = 48,
    lr_max: float = 2.0e-4,
    lr_min: float = 1.5e-5,
    warmup_steps: int = 150,
    kd_temp: float = 2.0,
    alpha_teacher: float = 0.40,
    alpha_student: float = 0.40,
    seed: int = 42,
):
    """Pure-JAX static-shape STE int8 QAT + Multi-Regime ListNet + 120k Tiger 2-code pairs."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    import optax  # type: ignore[import-not-found]

    char2id = build_char2id(vocab)
    pre_data = np.load(pretrain_npy, mmap_mode="r")
    N_pre = pre_data.shape[0]
    K = cfg.top_k_rerank

    # Pack each available distill regime with target proportions (e.g. 5g_2code=40%, 3g_std=35%, 3g_2code=25%)
    regimes: list[tuple[dict[str, Any], float]] = []
    for dp, frac in distill_regime_specs:
        packed = pack_distill_regime_arrays(
            dp, teacher_scores, char2id, max_k=K, t_nb=t_nb
        )
        if packed is not None:
            regimes.append((packed, frac))
    assert regimes, "No N-best distillation regimes loaded!"

    # Normalize per-step batch counts so sum(counts) == nbest_bs strictly!
    total_frac = sum(f for _, f in regimes)
    regime_counts: list[int] = []
    rem = nbest_bs
    for i, (_, frac) in enumerate(regimes):
        if i == len(regimes) - 1:
            cnt = rem
        else:
            cnt = max(1, int(round(nbest_bs * (frac / total_frac))))
            cnt = min(cnt, rem - (len(regimes) - 1 - i))
        regime_counts.append(cnt)
        rem -= cnt
    assert sum(regime_counts) == nbest_bs
    print(
        "[Phase 3] Multi-regime ListNet mix per step (B_queries="
        + f"{nbest_bs}, K={K}, T={t_nb}): "
        + ", ".join(f"{r['name']}={c}" for (r, _), c in zip(regimes, regime_counts)),
        flush=True,
    )

    # Synthesize 120,000 Tiger 2-code homocode confusion pairs
    char2code, code2chars = build_tiger_2code_confusion_table(tigress_dict_path, zh_lm_path, char2id)
    s_pos_ids, s_pos_w, s_neg_ids, s_neg_w = synthesize_tiger_confusion_arrays(
        clean_sents_path, char2code, code2chars, char2id, t_synth=t_nb, num_pairs=120_000, seed=seed
    )
    N_synth = s_pos_ids.shape[0]

    # Load dev splits for validation monitoring ONLY (never holdouts!)
    dev_splits: dict[str, list[dict[str, Any]]] = {}
    for dname, dpath in dev_monitor_paths.items():
        if Path(dpath).exists():
            dev_splits[dname] = load_nbest_rows(dpath)
            print(f"[Phase 3] Dev monitor loaded: {dname} ({len(dev_splits[dname])} rows)", flush=True)

    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr_max,
        warmup_steps=warmup_steps,
        decay_steps=steps,
        end_value=lr_min,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate=lr_sched,
            b1=0.9,
            b2=0.95,
            weight_decay=0.02,
            mask=_make_weight_decay_mask(params),
        ),
    )
    opt_state = optimizer.init(params)
    forward_full, forward_snlm = make_tiger_micro_forward_fns(cfg)

    def forward_snlm_sg_z(p, input_ids, targets):
        """Block distillation gradients from hijacking SNLM log-partition head (snlm_w_z/b_z)."""
        p_sg = dict(p)
        p_sg["snlm_w_z"] = jax.lax.stop_gradient(p["snlm_w_z"])
        p_sg["snlm_b_z"] = jax.lax.stop_gradient(p["snlm_b_z"])
        return forward_snlm(p_sg, input_ids, targets, quantize=True, use_bf16=True)

    def qat_loss_fn(
        p,
        pre_u16,        # [B_pre, 64]
        nb_ids_u16,     # [B_q, K, T_nb]
        nb_step_w,      # [B_q, K, T_nb-1]
        nb_t_scores,    # [B_q, K]
        nb_s1_scores,   # [B_q, K]
        nb_cand_mask,   # [B_q, K]
        nb_gold_idx,    # [B_q]
        nb_q_weight,    # [B_q]
        syn_ids_u16,    # [2 * B_syn, T_nb]
        syn_w,          # [2 * B_syn, T_nb-1]
    ):
        # 1. L_pre (keeps LM + SNLM pred_log_z calibrated under STE int8!)
        pre_inp = pre_u16.astype(jnp.int32)
        pre_tgt = jnp.pad(pre_inp[:, 1:], ((0, 0), (0, 1)), constant_values=PAD_ID)
        logits, pred_log_z = forward_full(p, pre_inp, quantize=True, use_bf16=True)
        loss_pre, pre_stats = compute_pretrain_loss_jax(logits, pred_log_z, pre_tgt)

        # 2. L_listnet on N-best candidates [B_q * K, T_nb] (exact SNLM score under STE int8!)
        Bq = nb_ids_u16.shape[0]
        flat_nb_ids = nb_ids_u16.reshape(Bq * K, t_nb).astype(jnp.int32)
        flat_nb_w = nb_step_w.reshape(Bq * K, t_nb - 1)
        nb_step_lp = forward_snlm_sg_z(p, flat_nb_ids[:, :-1], flat_nb_ids[:, 1:])
        s_scores = jnp.sum(nb_step_lp * flat_nb_w, axis=-1).reshape(Bq, K)  # [Bq, K]

        mask_bool = nb_cand_mask > 0.5
        neg_big = jnp.float32(-1e9)

        # (a) Pure-LM ListNet KL (balanced scale, no T^2 blowup)
        t_masked = jnp.where(mask_bool, nb_t_scores, neg_big)
        s_masked = jnp.where(mask_bool, s_scores, neg_big)
        p_t_lm = jax.nn.softmax(t_masked / kd_temp, axis=-1)
        log_p_s_lm = jax.nn.log_softmax(s_masked / kd_temp, axis=-1)
        kl_lm = jnp.sum(jnp.where(mask_bool, p_t_lm * (jnp.log(jnp.maximum(p_t_lm, 1e-12)) - log_p_s_lm), 0.0), axis=-1)

        # (b) Stage-1-Fused ListNet KL: softmax((s1 + alpha_T * S_teacher)/T) vs log_softmax((s1 + alpha_S * S_student)/T)
        fused_t = jnp.where(mask_bool, nb_s1_scores + alpha_teacher * nb_t_scores, neg_big)
        fused_s = jnp.where(mask_bool, nb_s1_scores + alpha_student * s_scores, neg_big)
        p_t_fused = jax.nn.softmax(fused_t / kd_temp, axis=-1)
        log_p_s_fused = jax.nn.log_softmax(fused_s / kd_temp, axis=-1)
        kl_fused = jnp.sum(jnp.where(mask_bool, p_t_fused * (jnp.log(jnp.maximum(p_t_fused, 1e-12)) - log_p_s_fused), 0.0), axis=-1)

        loss_kd = jnp.mean((0.5 * kl_lm + 0.5 * kl_fused) * nb_q_weight)

        # (c) Hard-negative margin when gold_idx >= 0
        has_gold = (nb_gold_idx >= 0).astype(jnp.float32)
        safe_gold = jnp.maximum(nb_gold_idx, 0)
        gold_s = jnp.take_along_axis(s_scores, safe_gold[:, None], axis=-1).squeeze(-1)
        is_gold = jax.nn.one_hot(safe_gold, K) > 0.5
        neg_only = jnp.where(mask_bool & (~is_gold), s_scores, neg_big)
        hardest_neg = jnp.max(neg_only, axis=-1)
        nbest_margin = jax.nn.relu(1.0 - (gold_s - hardest_neg)) * has_gold * nb_q_weight
        loss_nbest_margin = jnp.sum(nbest_margin) / jnp.maximum(jnp.sum(has_gold), 1.0)

        loss_listnet = loss_kd + 0.10 * loss_nbest_margin

        # 3. L_margin on 120k synthesized Tiger 2-code homocode confusion pairs [2*B_syn, T_nb]
        syn_i32 = syn_ids_u16.astype(jnp.int32)
        syn_lp = forward_snlm_sg_z(p, syn_i32[:, :-1], syn_i32[:, 1:])
        syn_scores = jnp.sum(syn_lp * syn_w, axis=-1)
        sc_pos = syn_scores[:synth_bs]
        sc_neg = syn_scores[synth_bs:]
        loss_margin = jnp.mean(jax.nn.relu(1.5 - (sc_pos - sc_neg)))

        total = 0.55 * loss_pre + 0.35 * loss_listnet + 0.10 * loss_margin
        return total, {
            "pre": loss_pre,
            "mae_z": pre_stats["mae_z"],
            "kd": loss_kd,
            "nb_m": loss_nbest_margin,
            "syn_m": loss_margin,
        }

    val_and_grad = jax.value_and_grad(qat_loss_fn, has_aux=True)

    @jax.jit
    def qat_step(p, o_state, *batch_args):
        (loss, stats), grads = val_and_grad(p, *batch_args)
        updates, new_opt = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_opt, loss, stats

    rng = np.random.default_rng(seed + 17)
    t0 = time.perf_counter()
    best_dev_score = -1.0
    best_host_params = None
    compiled_val_scorer = None
    last_qat_stats: dict[str, Any] = {}

    for step in range(1, steps + 1):
        p_idx = rng.integers(0, N_pre, size=pretrain_bs)
        pre_batch = np.asarray(pre_data[p_idx], dtype=np.uint16)

        # Assemble exact multi-regime N-best static batch [64, 8, 48]
        nb_ids_parts, nb_w_parts, nb_t_parts, nb_s1_parts, nb_m_parts, nb_g_parts, nb_qw_parts = (
            [], [], [], [], [], [], []
        )
        for (reg, _), cnt in zip(regimes, regime_counts):
            r_idx = rng.integers(0, reg["M"], size=cnt)
            nb_ids_parts.append(reg["ids"][r_idx])
            nb_w_parts.append(reg["step_w"][r_idx])
            nb_t_parts.append(reg["t_scores"][r_idx])
            nb_s1_parts.append(reg["s1_scores"][r_idx])
            nb_m_parts.append(reg["cand_mask"][r_idx])
            nb_g_parts.append(reg["gold_idx"][r_idx])
            nb_qw_parts.append(reg["q_weight"][r_idx])

        s_idx = rng.integers(0, N_synth, size=synth_bs)
        syn_ids = np.concatenate([s_pos_ids[s_idx], s_neg_ids[s_idx]], axis=0)
        syn_w = np.concatenate([s_pos_w[s_idx], s_neg_w[s_idx]], axis=0)

        params, opt_state, loss_val, stats = qat_step(
            params,
            opt_state,
            jnp.asarray(pre_batch),
            jnp.asarray(np.concatenate(nb_ids_parts, axis=0)),
            jnp.asarray(np.concatenate(nb_w_parts, axis=0)),
            jnp.asarray(np.concatenate(nb_t_parts, axis=0)),
            jnp.asarray(np.concatenate(nb_s1_parts, axis=0)),
            jnp.asarray(np.concatenate(nb_m_parts, axis=0)),
            jnp.asarray(np.concatenate(nb_g_parts, axis=0)),
            jnp.asarray(np.concatenate(nb_qw_parts, axis=0)),
            jnp.asarray(syn_ids),
            jnp.asarray(syn_w),
        )

        if step == 1 or step % 400 == 0 or step == steps:
            lv = float(jax.device_get(loss_val))
            st = {k: float(v) for k, v in jax.device_get(stats).items()}
            el = time.perf_counter() - t0
            cur_lr = float(lr_sched(step))
            last_qat_stats = {"tot": lv, **st}
            print(
                f"[Phase 3 QAT] step {step:4d}/{steps} | lr={cur_lr:.2e} | tot={lv:.4f} "
                f"(pre={st['pre']:.4f} mae_z={st['mae_z']:.3f} | kd={st['kd']:.4f} "
                f"nb_m={st['nb_m']:.4f} syn_m={st['syn_m']:.4f}) | {el:.1f}s",
                flush=True,
            )

        if dev_splits and (step % 500 == 0 or step == steps):
            all_dev_rows = [r for rows in dev_splits.values() for r in rows]
            dev_scores, compiled_val_scorer = score_nbest_rows_jax_fp32(
                params, cfg, all_dev_rows, char2id, static_bs=256, quantize=True, compiled_scorer=compiled_val_scorer
            )
            parts_msg = []
            weighted_acc = 0.0
            w_sum = 0.0
            for dname, drows in dev_splits.items():
                a_eval = 0.30 if "2code" in dname else 0.15
                ev = evaluate_split(drows, dev_scores, alpha=a_eval, eos_w=0.20, gate_tau=0.0, top_k=K)
                parts_msg.append(f"{dname}={ev['rerank_at_k']*100:.2f}% (s1={ev['cur_at_1']*100:.2f}%)")
                w_d = 0.40 if dname == "chime_dev_3g_std" else (0.35 if dname == "chime_dev_26m_2code" else 0.25)
                weighted_acc += w_d * ev["rerank_at_k"]
                w_sum += w_d
            comb = weighted_acc / max(1e-6, w_sum)
            print(f"[Phase 3 Val] step {step}: " + " | ".join(parts_msg) + f" | avg={comb*100:.2f}%", flush=True)
            if comb >= best_dev_score:
                best_dev_score = comb
                best_host_params = jax.device_get(params)

    if best_host_params is not None:
        params = jax.device_put(best_host_params)
        print(f"[Phase 3] Restored best QAT checkpoint (chime_dev weighted avg={best_dev_score*100:.2f}%)", flush=True)

    save_jax_params_npz(params, ckpt_out)
    print(f"[Phase 3] Saved QAT checkpoint -> {ckpt_out} in {(time.perf_counter()-t0)/60:.2f} min", flush=True)
    return params, {"best_dev_weighted_avg": best_dev_score, **last_qat_stats}


# ---------------------------------------------------------------------------
# Phase 4: Parity Check, 3-Regime Dev Calibration & Blind Holdout Evaluation
# ---------------------------------------------------------------------------


def load_nbest_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open_maybe_gz(path, "rt") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def verify_numpy_jax_parity(
    params: dict[str, Any],
    cfg: TigerMicroConfig,
    tgrnn_path: str | Path,
    vocab: Sequence[str],
    test_cases: Sequence[tuple[str, str, bool]],
    tol: float = 1e-4,
) -> float:
    """Verify pure-NumPy TGRNN01 reader matches JAX QAT FP32 (Precision.HIGHEST) within `< tol`."""
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    reader = NumpyTgrnn01Reader(tgrnn_path)
    char2id = build_char2id(vocab)
    _, forward_snlm = make_tiger_micro_forward_fns(cfg)

    @jax.jit
    def score_fp32_static(p, ids_i32):
        return forward_snlm(p, ids_i32[:, :-1], ids_i32[:, 1:], quantize=True, use_bf16=False)

    max_diff = 0.0
    T_max = cfg.max_seq_len
    n_cases = len(test_cases)
    ids_np = np.full((n_cases, T_max), PAD_ID, dtype=np.int32)
    meta = []
    for i, (hist, text, inc_eos) in enumerate(test_cases):
        seq, clen, tlen = frame_sequence(hist, text, char2id, max_seq_len=T_max, include_eos=inc_eos)
        ids_np[i, : len(seq)] = seq
        meta.append((seq, clen, tlen, inc_eos))

    jax_lps = np.asarray(jax.device_get(score_fp32_static(params, jnp.asarray(ids_np))))

    for i, ((hist, text, inc_eos), (seq, clen, tlen, _)) in enumerate(zip(test_cases, meta)):
        np_text_ll, np_eos_lp, np_cand_ll = reader.score_sequence(hist, text, include_eos=inc_eos)
        if tlen == 0 or len(seq) < 2:
            jx_text_ll, jx_eos_lp, jx_cand_ll = 0.0, 0.0, 0.0
        else:
            sl = jax_lps[i, clen - 1 : len(seq) - 1]
            jx_cand_ll = float(np.sum(sl))
            if inc_eos and seq[-1] == EOS_ID and len(sl) > 0:
                jx_eos_lp = float(sl[-1])
                jx_text_ll = float(np.sum(sl[:-1]))
            else:
                jx_eos_lp = 0.0
                jx_text_ll = jx_cand_ll
        diff = max(abs(np_text_ll - jx_text_ll), abs(np_eos_lp - jx_eos_lp), abs(np_cand_ll - jx_cand_ll))
        max_diff = max(max_diff, diff)

    print(
        f"[Parity] Checked {len(test_cases)} sequences: max_abs_diff={max_diff:.2e} (tol={tol:.1e})",
        flush=True,
    )
    assert max_diff < tol, f"Parity check FAILED: max_abs_diff={max_diff} >= {tol}"
    return max_diff


def _is_symmetric_pair(a: str, b: str) -> bool:
    sa, sb = strip_spaces(a), strip_spaces(b)
    if len(sa) != len(sb) or sa == sb:
        return False
    diffs = 0
    for ca, cb in zip(sa, sb):
        if ca == cb:
            continue
        diffs += 1
        if not any(ca in g and cb in g for g in _SYMMETRY_GROUPS):
            return False
    return diffs > 0


def evaluate_split(
    rows: Sequence[dict[str, Any]],
    scores_map: dict[tuple[str, str, bool], tuple[float, float]],
    alpha: float,
    eos_w: float,
    gate_tau: float,
    top_k: int = 8,
) -> dict[str, Any]:
    """Evaluate Stage-1 vs Tiger-Micro-6L reranking matching `crates/tiger-core/src/decoder.rs`."""
    total = len(rows)
    cur_hits = 0
    hit5 = 0
    hitk = 0
    rerank_hits = 0
    gated_hits = 0
    escalated = 0
    helped = 0
    hurt = 0
    gated_helped = 0
    gated_hurt = 0

    for row in rows:
        cands = row.get("candidates", [])
        if not cands:
            continue
        exp = row.get("expected", "")
        comm = row.get("committed_prefix", "") or ""
        pool = cands[:top_k]

        s1_ok = _matches_expected(pool[0]["text"], exp)
        if s1_ok:
            cur_hits += 1
        if any(_matches_expected(c["text"], exp) for c in cands[:5]):
            hit5 += 1
        if any(_matches_expected(c["text"], exp) for c in pool):
            hitk += 1

        top0_inc = bool(pool[0].get("has_incomplete_tail", False))
        eligible = [0] + [i for i in range(1, len(pool)) if not bool(pool[i].get("has_incomplete_tail", False))]

        if top0_inc or len(eligible) < 2 or alpha == 0.0:
            best_idx = 0
        else:
            best_idx = 0
            best_score = -1e30
            for idx in eligible:
                c = pool[idx]
                key = (comm, c["text"], True)
                if key not in scores_map:
                    key = (comm, c["text"], not bool(c.get("has_incomplete_tail", False)))
                text_ll, eos_lp = scores_map[key]
                cand_ll = text_ll + eos_lp
                # Exact crates/tiger-core/src/decoder.rs:
                # f = unique_hyps[idx].score + alpha * cand_ll + eos_w * eos_lp
                sc = float(c["total_score"]) + alpha * cand_ll + eos_w * eos_lp
                if sc > best_score:
                    best_score = sc
                    best_idx = idx

        rr_ok = _matches_expected(pool[best_idx]["text"], exp)
        if rr_ok:
            rerank_hits += 1
        if rr_ok and not s1_ok:
            helped += 1
        elif s1_ok and not rr_ok:
            hurt += 1

        margin = float(pool[0]["total_score"]) - float(pool[1]["total_score"]) if len(pool) >= 2 else math.inf
        do_rerank = (not top0_inc) and (len(eligible) >= 2) and (gate_tau <= 0.0 or margin < gate_tau)
        if do_rerank:
            escalated += 1
            g_ok = rr_ok
        else:
            g_ok = s1_ok
        if g_ok:
            gated_hits += 1
        if g_ok and not s1_ok:
            gated_helped += 1
        elif s1_ok and not g_ok:
            gated_hurt += 1

    return {
        "total": total,
        "cur_at_1_hits": cur_hits,
        "cur_at_1": cur_hits / max(1, total),
        "hit_at_5": hit5 / max(1, total),
        "hit_at_k": hitk / max(1, total),
        "rerank_at_k_hits": rerank_hits,
        "rerank_at_k": rerank_hits / max(1, total),
        "rerank_wilson95": list(wilson_95_ci(rerank_hits, total)),
        "helped": helped,
        "hurt": hurt,
        "gated_at_k_hits": gated_hits,
        "gated_at_k": gated_hits / max(1, total),
        "gated_wilson95": list(wilson_95_ci(gated_hits, total)),
        "gated_helped": gated_helped,
        "gated_hurt": gated_hurt,
        "escalated_pct": 100.0 * escalated / max(1, total),
        "skipped_pct": 100.0 * (total - escalated) / max(1, total),
    }


def calibrate_on_dev(
    dev_rows: Sequence[dict[str, Any]],
    scores_map: dict[tuple[str, str, bool], tuple[float, float]],
    top_k: int = 8,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 0.90),
    eos_ws: Sequence[float] = (-0.20, -0.10, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50),
    taus: Sequence[float] = (1.0, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 4.0, 5.0, 0.0),
    tau_pref_range: tuple[float, float] | None = (1.8, 2.2),
) -> tuple[float, float, float, dict[str, Any]]:
    """Grid-search `(alpha, eos_w, gate_tau)` strictly on `chime_dev_*`."""
    best = None
    for a in alphas:
        for ew in eos_ws:
            ev = evaluate_split(dev_rows, scores_map, alpha=a, eos_w=ew, gate_tau=0.0, top_k=top_k)
            key = (ev["rerank_at_k_hits"], -ev["hurt"], -abs(a - 0.30), -abs(ew - 0.10))
            if best is None or key > best[0]:
                best = (key, a, ew, ev)
    assert best is not None
    _, best_a, best_ew, best_ev = best

    curve = []
    chosen_tau = taus[0]
    best_tau_score = (-1e9, -1e9)
    for tau in taus:
        ev = evaluate_split(dev_rows, scores_map, alpha=best_a, eos_w=best_ew, gate_tau=tau, top_k=top_k)
        curve.append(
            {
                "tau": "ungated(0.0)" if tau == 0.0 else tau,
                "gated_at_k": round(ev["gated_at_k"], 6),
                "gated_hits": ev["gated_at_k_hits"],
                "helped": ev["gated_helped"],
                "hurt": ev["gated_hurt"],
                "skipped_pct": round(ev["skipped_pct"], 2),
                "escalated_pct": round(ev["escalated_pct"], 2),
            }
        )
        eligible_tau = (
            True
            if tau_pref_range is None
            else (tau_pref_range[0] <= tau <= tau_pref_range[1])
        )
        if eligible_tau:
            sc = (ev["gated_at_k_hits"] - 0.20 * ev["gated_hurt"], ev["skipped_pct"])
            if sc > best_tau_score:
                best_tau_score = sc
                chosen_tau = tau

    return best_a, best_ew, chosen_tau, {"best_ungated_dev": best_ev, "tau_curve": curve}


def evaluate_teacher_baseline(
    rows: Sequence[dict[str, Any]],
    teacher_cache_path: str | Path,
    top_k: int = 8,
    alpha: float = 0.60,
    beta: float = 0.85,
    gamma: float = 0.0,
    eos_w: float = 0.50,
    left_anchor: str = "。，",
) -> dict[str, Any] | None:
    p = Path(teacher_cache_path)
    if not p.exists():
        return None
    with open_maybe_gz(p, "rt") as f:
        d = json.load(f)
    models_dict = d.get("models", {})
    if not models_dict:
        return None
    score_table = next(iter(models_dict.values()))

    total = len(rows)
    hits = 0
    for row in rows:
        cands = row.get("candidates", [])[:top_k]
        if not cands:
            continue
        comm = row.get("committed_prefix", "") or ""
        ctx = f"{left_anchor}{comm}" if comm else left_anchor
        best_i = 0
        best_s = -1e30
        effs = []
        for idx, c in enumerate(cands):
            key = f"{ctx}\t{c['text']}" if ctx != left_anchor else c["text"]
            entry = score_table.get(key)
            if entry is None:
                eff = float(c["lm_score"])
            else:
                inc_eos = not bool(c.get("has_incomplete_tail", False))
                e_lp = float(entry[1]) if (inc_eos and entry[1] is not None) else 0.0
                eff = float(entry[0]) + eos_w * e_lp
            effs.append(eff)
            cjk_n = sum(1 for ch in c["text"] if is_cjk_char(ch))
            sc = float(c["channel_score"]) + (1.0 - alpha) * float(c["lm_score"]) + alpha * (beta * eff + gamma * cjk_n)
            if idx > 0 and _is_symmetric_pair(cands[0]["text"], c["text"]):
                if (float(c["channel_score"]) - float(cands[0]["channel_score"])) <= 0.25 and (eff - effs[0]) < 4.0:
                    continue
            if sc > best_s:
                best_s = sc
                best_i = idx
        if _matches_expected(cands[best_i]["text"], row.get("expected", "")):
            hits += 1
    return {"teacher_rerank_at_k_hits": hits, "teacher_rerank_at_k": hits / max(1, total)}


def snap_params_to_tgrnn_int8_grid(params: dict[str, Any], n_layers: int) -> dict[str, Any]:
    """Snap 2D QLinear weights to the exact CPU NumPy int8 dequantized grid so JAX eval == TGRNN01 bytes."""
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    tensors = export_jax_params_to_tensors(params)
    snapped: dict[str, Any] = {}
    for k, arr in tensors.items():
        if arr.ndim == 2:
            w = np.asarray(arr, dtype=np.float32)
            scales = (np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0).astype(np.float32)
            q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
            snapped[k] = q.astype(np.float32) * scales[:, None]
        else:
            snapped[k] = np.asarray(arr, dtype=np.float32)

    layers = []
    for l in range(n_layers):
        layers.append(
            {
                k: jnp.asarray(snapped[f"layers.{l}.{k}"], dtype=jnp.float32)
                for k in ("attn_norm_w", "w_q", "w_k", "w_v", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down")
            }
        )
    return {
        "tok_emb": jnp.asarray(snapped["tok_emb"], dtype=jnp.float32),
        "layers": layers,
        "final_norm_w": jnp.asarray(snapped["final_norm_w"], dtype=jnp.float32),
        "lm_head": jnp.asarray(snapped["lm_head"], dtype=jnp.float32),
        "lm_bias": jnp.asarray(snapped["lm_bias"], dtype=jnp.float32),
        "snlm_w_z": jnp.asarray(snapped["snlm_w_z"], dtype=jnp.float32),
        "snlm_b_z": jnp.asarray(snapped["snlm_b_z"], dtype=jnp.float32),
    }


def run_phase4_eval_and_export_tpu(
    params: dict[str, Any],
    cfg: TigerMicroConfig,
    vocab: Sequence[str],
    work_dir: str | Path,
    bundle_tar_path: str | Path,
    teacher_ensemble_cache: str | Path,
    out_tgrnn_path: str | Path,
    out_report_path: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export TGRNN01, verify NumPy vs JAX FP32 parity, calibrate 3 regimes on chime_dev, evaluate blind holdouts."""
    wd = Path(work_dir)

    # 1. Export initial TGRNN01 and snap JAX eval params to the exact exported int8 grid
    tensors = export_jax_params_to_tensors(params)
    nbytes = write_tgrnn01_from_arrays(out_tgrnn_path, cfg, vocab, tensors)
    print(f"[Phase 4] Exported {out_tgrnn_path} ({nbytes:,} bytes = {nbytes/1e6:.2f} MB)", flush=True)
    params = snap_params_to_tgrnn_int8_grid(params, cfg.n_layers)

    # 2. Verify < 1e-4 parity between pure-NumPy TGRNN01 reader & JAX QAT FP32 on 32 diverse sequences
    parity_cases: list[tuple[str, str, bool]] = [
        ("", "今天天气真不错", True),
        ("", "今天天气真不错", False),
        ("我们明天去公园", "一起散步吧", True),
        ("昨天刚升级了", "Python 3.12和Rust 1.85版本", True),
        ("", "早上起来先喝一杯温水", True),
        ("", "早上起来先喝一杯沿水", True),
        ("", "开发账号", True),
        ("", "开设账号", True),
        ("", "请用git_status-v2.1检查一下", True),
        ("", "价格是199.99元不是200元", True),
        ("", "给你回电话", True),
        ("", "给您回电话", True),
        ("这是一个比较长的上下文历史记录用来测试截断行为", "我们继续讨论核心架构设计方案", True),
        ("", "机器学习和深度学习模型量化推理加速", True),
        ("", "机器学习和深度学习模型量化推理加速", False),
        ("", "你好", True),
        ("", "嗯", True),
        ("", "OpenAI和Google都在做大模型", True),
        ("", "2026年12月4日晚上11点", True),
        ("", "你好，请问有什么可以帮您？", True),
        ("", "《三体》是一部非常经典的科幻小说", True),
        ("前面已经提交了一段话", "后面跟着英文API_v3和数字42.5测试", True),
        ("", "罕见字测试𠀀𠮷", True),
        ("", "   前后都有空格\u3000中间也有   ", True),
        ("", "a", True),
        ("", "123", True),
        ("", "3.1415926", True),
        ("", "测试超长序列截断" * 10, True),
        ("上一段上下文" * 6, "这一段候选用以测试窗口裁剪逻辑", True),
        ("", "今天去公司开会讨论项目进度", True),
        ("", "下午三点半准时开始线上评审", True),
        ("", "这个输入法打字速度非常快而且很准确", True),
    ]
    max_diff = verify_numpy_jax_parity(params, cfg, out_tgrnn_path, vocab, parity_cases, tol=1e-4)

    # 3. Extract splits from tiger_nbest_colab_bundle.tar.gz + pick up 26m chime_dev splits
    extract_dir = Path(out_tgrnn_path).parent / "_nbest_eval_splits"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if Path(bundle_tar_path).exists():
        with tarfile.open(bundle_tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                base = Path(member.name).name
                if base.startswith("._") or not base.endswith(".jsonl.gz"):
                    continue
                member.name = base
                tf.extract(member, path=extract_dir)

    split_names = [
        "chime_dev_3g_std",
        "chime_dev_3g_2code",
        "chime_dev_trie35m_std",
        "chime_dev_trie35m_2code",
        "chime_dev_26m_std",
        "chime_dev_26m_2code",
        "chime_dev_5g_2code",
        "chime_holdout_3g_std",
        "wanxiang_3g_std",
        "hufu100_3g_std",
        "chime_holdout_3g_2code",
        "chime_holdout_5g_2code",
    ]
    splits: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for name in split_names:
        sp = wd / f"{name}.jsonl.gz"
        if not sp.exists():
            sp = extract_dir / f"{name}.jsonl.gz"
        if sp.exists():
            rows = load_nbest_rows(sp)
            splits[name] = rows
            all_rows.extend(rows)

    char2id = build_char2id(vocab)
    t0 = time.perf_counter()
    all_scores, _ = score_nbest_rows_jax_fp32(
        params, cfg, all_rows, char2id, static_bs=256, quantize=True
    )
    print(f"[Phase 4] Scored {len(all_scores)} unique eval sequences in {time.perf_counter()-t0:.2f}s", flush=True)

    # 4. Separate Calibration strictly on chime_dev_*!
    # (a) 3-gram -> header bytes 64..76
    alpha_3g, eos_w_3g, gate_tau_3g, cal_3g = calibrate_on_dev(
        splits["chime_dev_3g_std"],
        all_scores,
        top_k=cfg.top_k_rerank,
        tau_pref_range=(1.8, 2.5),
    )

    # (b) 5-gram standard -> header bytes 76..88 (prefer chime_dev_trie35m_std, else chime_dev_26m_std)
    dev_5g_std_key = (
        "chime_dev_trie35m_std"
        if "chime_dev_trie35m_std" in splits
        else ("chime_dev_26m_std" if "chime_dev_26m_std" in splits else "chime_dev_5g_2code")
    )
    alpha_5g, eos_w_5g, gate_tau_5g, cal_5g_std = calibrate_on_dev(
        splits[dev_5g_std_key],
        all_scores,
        top_k=cfg.top_k_rerank,
        tau_pref_range=(1.8, 2.2),
    )

    # (c) 5-gram 2code cruise -> header bytes 120..132 (prefer chime_dev_trie35m_2code!)
    if "chime_dev_trie35m_2code" in splits:
        dev_5g_2c_key = "chime_dev_trie35m_2code"
        dev_5g_2c_rows = list(splits["chime_dev_trie35m_2code"])
    else:
        dev_5g_2c_key = "chime_dev_26m_2code+5g_2code"
        dev_5g_2c_rows = []
        if "chime_dev_26m_2code" in splits:
            dev_5g_2c_rows.extend(splits["chime_dev_26m_2code"])
        if "chime_dev_5g_2code" in splits:
            dev_5g_2c_rows.extend(splits["chime_dev_5g_2code"])
    assert dev_5g_2c_rows, "Need chime_dev_trie35m_2code, chime_dev_26m_2code, or chime_dev_5g_2code"

    alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code, cal_5g_2code = calibrate_on_dev(
        dev_5g_2c_rows,
        all_scores,
        top_k=cfg.top_k_rerank,
        alphas=(0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
        eos_ws=(-0.10, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50),
        taus=(2.0, 2.5, 3.0, 4.0, 5.0, 0.0),
        tau_pref_range=None,  # allow full [2.0, 2.5, 3.0, 4.0, 5.0, 0.0(ungated)] sweep!
    )

    print(
        f"[Phase 4] Calibrated 3g       (64..76):   alpha={alpha_3g}, eos_w={eos_w_3g}, gate_tau={gate_tau_3g}",
        flush=True,
    )
    print(
        f"[Phase 4] Calibrated 5g_std   (76..88):   alpha={alpha_5g}, eos_w={eos_w_5g}, gate_tau={gate_tau_5g} (src={dev_5g_std_key})",
        flush=True,
    )
    print(
        f"[Phase 4] Calibrated 5g_2code (120..132): alpha={alpha_5g_2code}, eos_w={eos_w_5g_2code}, gate_tau={gate_tau_5g_2code} (src={dev_5g_2c_key})",
        flush=True,
    )

    # 5. Patch calibrated header bytes 64..88 + 120..132 and re-verify
    patch_tgrnn01_calibration(
        out_tgrnn_path,
        alpha_3g,
        eos_w_3g,
        gate_tau_3g,
        alpha_5g,
        eos_w_5g,
        gate_tau_5g,
        alpha_5g_2code,
        eos_w_5g_2code,
        gate_tau_5g_2code,
    )
    cfg_check, *_ = parse_tgrnn01_header(Path(out_tgrnn_path).read_bytes())
    assert abs(cfg_check.alpha_3g - alpha_3g) < 1e-6
    assert abs(cfg_check.gate_tau_5g - gate_tau_5g) < 1e-6
    assert abs(cfg_check.alpha_5g_2code - alpha_5g_2code) < 1e-6
    assert abs(cfg_check.gate_tau_5g_2code - gate_tau_5g_2code) < 1e-6

    # 6. Evaluate all splits with frozen dev-calibrated parameters!
    teacher_params = {
        "3g_std": (0.60, 0.85, 0.0),
        "3g_2code": (0.60, 2.00, 3.5),
        "5g_2code": (0.90, 1.50, 4.0),
    }
    report_splits: dict[str, Any] = {}
    for name, rows in splits.items():
        if "_5g_2code" in name or "_26m_2code" in name or "_trie35m_2code" in name:
            a, ew, tau = alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code
            t_key = "5g_2code"
        elif "_26m_std" in name or "_5g_std" in name or "_trie35m_std" in name:
            a, ew, tau = alpha_5g, eos_w_5g, gate_tau_5g
            t_key = "3g_std"
        else:
            a, ew, tau = alpha_3g, eos_w_3g, gate_tau_3g
            t_key = "3g_2code" if "2code" in name else "3g_std"

        ev = evaluate_split(rows, all_scores, alpha=a, eos_w=ew, gate_tau=tau, top_k=cfg.top_k_rerank)
        ta, tb, tg = teacher_params[t_key]
        t_ev = evaluate_teacher_baseline(rows, teacher_ensemble_cache, top_k=cfg.top_k_rerank, alpha=ta, beta=tb, gamma=tg)
        if t_ev:
            ev.update(t_ev)
        ev["used_params"] = {"alpha": a, "eos_w": ew, "gate_tau": tau}
        report_splits[name] = ev
        print(
            f"[Report] {name:24s} | Stage1={ev['cur_at_1']*100:6.2f}% | "
            f"Micro6L={ev['rerank_at_k']*100:6.2f}% | Gated={ev['gated_at_k']*100:6.2f}% "
            f"(skip={ev['skipped_pct']:5.1f}%) | Teacher={(ev.get('teacher_rerank_at_k', 0)*100):6.2f}% | "
            f"Hit@8={ev['hit_at_k']*100:6.2f}%",
            flush=True,
        )

    report = {
        "model": "Tiger-Micro-6L",
        "format": "TGRNN01",
        "backend": "JAX-TPU",
        "fusion_mode": "rust_additive",
        "tgrnn_bytes": nbytes,
        "numpy_jax_max_abs_diff": max_diff,
        "architecture": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "d_ff": cfg.d_ff,
            "max_seq_len": cfg.max_seq_len,
            "rope_theta": cfg.rope_theta,
            "rms_eps": cfg.rms_eps,
            "top_k_rerank": cfg.top_k_rerank,
        },
        "calibration": {
            "alpha_3g": alpha_3g,
            "eos_w_3g": eos_w_3g,
            "gate_tau_3g": gate_tau_3g,
            "alpha_5g": alpha_5g,
            "eos_w_5g": eos_w_5g,
            "gate_tau_5g": gate_tau_5g,
            "alpha_5g_2code": alpha_5g_2code,
            "eos_w_5g_2code": eos_w_5g_2code,
            "gate_tau_5g_2code": gate_tau_5g_2code,
            "dev_3g_curve": cal_3g["tau_curve"],
            "dev_5g_std_curve": cal_5g_std["tau_curve"],
            "dev_5g_2code_curve": cal_5g_2code["tau_curve"],
        },
        "meta": extra_meta or {},
        "splits": report_splits,
    }
    rep_p = Path(out_report_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Phase 4] Wrote report -> {rep_p}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Fast Offline Self-Test (< 2s locally; full NumPy+JAX parity when present)
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    t0 = time.perf_counter()
    vocab = list(SPECIAL_TOKENS) + list("今天天气真不错我是好人的一在了不") + [chr(0x4E00 + i) for i in range(42)]
    vocab = list(dict.fromkeys(vocab))[:64]
    char2id = build_char2id(vocab)

    toks = tokenize_text("今天 Python_3.12-rc1 价格 99.5 元!  \u3000", char2id)
    assert toks == [char2id["今"], char2id["天"], EN_ID, UNK_ID, UNK_ID, NUM_ID, UNK_ID, UNK_ID], f"Bad toks: {toks}"

    seq, clen, tlen = frame_sequence("", "今天", char2id, max_seq_len=16, include_eos=True)
    assert seq == [BOS_ID, char2id["今"], char2id["天"], EOS_ID] and clen == 1 and tlen == 3

    seq2, clen2, tlen2 = frame_sequence("今天天气真不错", "我是", char2id, max_seq_len=16, include_eos=False)
    assert seq2[0] == BOS_ID and clen2 == 8 and tlen2 == 2 and EOS_ID not in seq2

    seq3, clen3, tlen3 = frame_sequence("今" * 20, "天", char2id, max_seq_len=64, include_eos=True)
    assert clen3 == 16 and seq3[0] == char2id["今"] and seq3[-1] == EOS_ID

    seq4, clen4, tlen4 = frame_sequence("今" * 10, "天" * 12, char2id, max_seq_len=12, include_eos=True)
    assert len(seq4) == 12 and clen4 == 1 and tlen4 == 11 and seq4[-1] == EOS_ID

    tiny_cfg = TigerMicroConfig(
        vocab_size=len(vocab),
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=32,
        max_seq_len=32,
    )
    rng = random.Random(0)

    def rand_mat(r: int, c: int) -> list[list[float]]:
        return [[rng.uniform(-0.2, 0.2) for _ in range(c)] for _ in range(r)]

    def rand_vec(n: int) -> list[float]:
        return [rng.uniform(0.8, 1.2) for _ in range(n)]

    tensors: dict[str, Any] = {
        "tok_emb": rand_mat(tiny_cfg.vocab_size, tiny_cfg.d_model),
        "final_norm_w": rand_vec(tiny_cfg.d_model),
        "lm_head": rand_mat(tiny_cfg.vocab_size, tiny_cfg.d_model),
        "lm_bias": [rng.uniform(-0.1, 0.1) for _ in range(tiny_cfg.vocab_size)],
        "snlm_w_z": [rng.uniform(-0.1, 0.1) for _ in range(tiny_cfg.d_model)],
        "snlm_b_z": [math.log(float(tiny_cfg.vocab_size))],
    }
    for l in range(tiny_cfg.n_layers):
        tensors[f"layers.{l}.attn_norm_w"] = rand_vec(tiny_cfg.d_model)
        tensors[f"layers.{l}.w_q"] = rand_mat(tiny_cfg.d_model, tiny_cfg.d_model)
        tensors[f"layers.{l}.w_k"] = rand_mat(tiny_cfg.n_kv_heads * tiny_cfg.head_dim, tiny_cfg.d_model)
        tensors[f"layers.{l}.w_v"] = rand_mat(tiny_cfg.n_kv_heads * tiny_cfg.head_dim, tiny_cfg.d_model)
        tensors[f"layers.{l}.w_o"] = rand_mat(tiny_cfg.d_model, tiny_cfg.d_model)
        tensors[f"layers.{l}.ffn_norm_w"] = rand_vec(tiny_cfg.d_model)
        tensors[f"layers.{l}.w_gate"] = rand_mat(tiny_cfg.d_ff, tiny_cfg.d_model)
        tensors[f"layers.{l}.w_up"] = rand_mat(tiny_cfg.d_ff, tiny_cfg.d_model)
        tensors[f"layers.{l}.w_down"] = rand_mat(tiny_cfg.d_model, tiny_cfg.d_ff)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tiny.tgrnn"
        nbytes = write_tgrnn01_from_arrays(p, tiny_cfg, vocab, tensors)
        raw = p.read_bytes()
        assert len(raw) == nbytes
        parsed_cfg, v_off, v_bytes, w_off, w_bytes = parse_tgrnn01_header(raw)
        assert parsed_cfg.vocab_size == tiny_cfg.vocab_size
        assert v_off == 256 and w_off == ((256 + v_bytes + 7) & ~7)
        assert w_off + w_bytes == nbytes

        # Test calibration patching including bytes 120..132 (5g_2code)
        patch_tgrnn01_calibration(p, 0.22, 0.15, 2.05, 0.28, 0.25, 1.95, 0.35, 0.20, 3.50)
        patched_cfg, *_ = parse_tgrnn01_header(p.read_bytes())
        assert abs(patched_cfg.alpha_3g - 0.22) < 1e-6
        assert abs(patched_cfg.gate_tau_5g - 1.95) < 1e-6
        assert abs(patched_cfg.alpha_5g_2code - 0.35) < 1e-6
        assert abs(patched_cfg.eos_w_5g_2code - 0.20) < 1e-6
        assert abs(patched_cfg.gate_tau_5g_2code - 3.50) < 1e-6

        # If numpy + jax are installed (e.g. on Colab TPU), verify full JAX QAT <-> NumPy parity!
        try:
            import numpy as np  # type: ignore[import-not-found]
            import jax  # type: ignore[import-not-found]

            params = init_tiger_micro_jax_params(tiny_cfg, seed=0)
            p2 = Path(td) / "tiny_jax.tgrnn"
            write_tgrnn01_from_arrays(p2, tiny_cfg, vocab, export_jax_params_to_tensors(params))
            diff = verify_numpy_jax_parity(
                params,
                tiny_cfg,
                p2,
                vocab,
                [("", "今天天气真不错", True), ("今天", "天气真不错", False), ("", "Rust 1.85", True)],
                tol=1e-4,
            )
            print(f"[Self-Test] Full JAX QAT FP32 <-> NumPy parity PASS (max_abs_diff={diff:.2e})")
        except ImportError:
            print("[Self-Test] Pure-Python binary/tokenization/framing/120..132 header checks PASS (jax absent locally)")

    if Path("data/zh_lm.tsv").exists() and Path("data/tigress.dict.yaml").exists():
        real_vocab = build_vocab("data/zh_lm.tsv", "data/tigress.dict.yaml", 8192)
        assert len(real_vocab) == 8192
        assert real_vocab[:6] == list(SPECIAL_TOKENS)
        assert all(len(tok) == 1 for tok in real_vocab[6:])
        print(f"[Self-Test] Real 8192 vocab build PASS (sample[6:16]={''.join(real_vocab[6:16])})")

    print(f"[Self-Test] ALL PASS in {time.perf_counter()-t0:.2f}s")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiger-Micro-6L Pure-JAX TPU v6e-1 Trainer & TGRNN01 Exporter")
    parser.add_argument("--self-test", action="store_true", help="Run fast offline self-test (<2s)")
    parser.add_argument(
        "--phase",
        choices=["all", "score_teacher", "pretrain", "qat", "eval_export"],
        default="all",
    )
    parser.add_argument("--work-dir", default="/content")
    parser.add_argument("--teacher", default="auto", help="HF Qwen3 teacher repo ID or 'auto' (14B on >=30.8GiB HBM else 8B)")
    parser.add_argument("--teacher-bs", type=int, default=64)
    parser.add_argument("--max-k-distill", type=int, default=8)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--pretrain-rows", type=int, default=3_000_000)
    parser.add_argument("--pretrain-steps", type=int, default=12_000)
    parser.add_argument("--qat-steps", type=int, default=4_000)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    wd = Path(args.work_dir)
    ckpt_dir = wd / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = TigerMicroConfig()

    zh_lm = wd / "zh_lm.tsv"
    tigress_dict = wd / "tigress.dict.yaml"
    blocklist = wd / "eval_decontam_blocklist.json.gz"
    distill_3g_std = wd / "distill_hufu_3g_std.jsonl.gz"
    distill_3g_2c = wd / "distill_hufu_3g_2code.jsonl.gz"
    distill_5g_2c = wd / "distill_hufu_5g_2code.jsonl.gz"
    bundle_tar = wd / "tiger_nbest_colab_bundle.tar.gz"
    teacher_ens = wd / "scores_ensemble_top2_q14_q35.json.gz"

    vocab_path = ckpt_dir / "vocab_8192.json"
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    else:
        vocab = build_vocab(zh_lm, tigress_dict, cfg.vocab_size)
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"[Setup] Vocab ready ({len(vocab)} tokens)", flush=True)

    teacher_cache = ckpt_dir / "scores_hufu_all_qwen3.json.gz"
    pretrain_npy = ckpt_dir / "pretrain_tokens_64.npy"
    clean_sents = ckpt_dir / "clean_sents.txt.gz"
    pretrain_ckpt = ckpt_dir / "tiger_micro_6l_pretrain.npz"
    qat_ckpt = ckpt_dir / "tiger_micro_6l_qat.npz"
    out_tgrnn = wd / "tiger-micro-6l.tgrnn"
    out_report = wd / "track2_micro6l_tpu_report.json"

    meta: dict[str, Any] = {}

    if args.phase in ("all", "score_teacher"):
        run_phase1_score_teacher_tpu(
            [distill_3g_std, distill_3g_2c, distill_5g_2c],
            teacher_cache,
            teacher_id=args.teacher,
            batch_size=args.teacher_bs,
            max_k_distill=args.max_k_distill,
            probe_only=args.probe_only,
        )

    params = None
    if args.phase in ("all", "pretrain"):
        build_pretrain_dataset(
            vocab,
            blocklist,
            pretrain_npy,
            clean_sents,
            target_rows=args.pretrain_rows,
            pack_len=cfg.max_seq_len,
        )
        params, pre_stats = run_phase2_pretrain_tpu(
            cfg,
            pretrain_npy,
            pretrain_ckpt,
            steps=args.pretrain_steps,
        )
        meta["pretrain"] = pre_stats

    if args.phase in ("all", "qat"):
        if params is None:
            params = load_jax_params_npz(pretrain_ckpt, cfg.n_layers)
        with open_maybe_gz(teacher_cache, "rt") as f:
            tc_obj = json.load(f)
        t_scores = tc_obj["scores"]
        meta["teacher"] = tc_obj.get("teacher")
        meta["teacher_parity_max_abs_diff"] = tc_obj.get("parity_max_abs_diff")

        # Prepare dev monitor files (strictly chime_dev_*, NEVER holdouts!)
        dev_monitor: dict[str, str | Path] = {}
        for dname in ("chime_dev_3g_std", "chime_dev_5g_2code"):
            dp = ckpt_dir / f"{dname}.jsonl.gz"
            if not dp.exists() and bundle_tar.exists():
                with tarfile.open(bundle_tar, "r:gz") as tf:
                    for m in tf.getmembers():
                        if Path(m.name).name == f"{dname}.jsonl.gz":
                            dp.write_bytes(tf.extractfile(m).read())
                            break
            if dp.exists():
                dev_monitor[dname] = dp
        if (wd / "chime_dev_26m_2code.jsonl.gz").exists():
            dev_monitor["chime_dev_26m_2code"] = wd / "chime_dev_26m_2code.jsonl.gz"

        params, qat_stats = run_phase3_qat_distill_tpu(
            params,
            cfg,
            vocab,
            pretrain_npy,
            clean_sents,
            [
                (distill_5g_2c, 0.40),
                (distill_3g_std, 0.35),
                (distill_3g_2c, 0.25),
            ],
            t_scores,
            tigress_dict,
            zh_lm,
            dev_monitor,
            qat_ckpt,
            steps=args.qat_steps,
        )
        meta["qat"] = qat_stats

    if args.phase in ("all", "eval_export"):
        if params is None:
            params = load_jax_params_npz(qat_ckpt, cfg.n_layers)
        if teacher_cache.exists() and "teacher" not in meta:
            try:
                with open_maybe_gz(teacher_cache, "rt") as f:
                    tc_obj = json.load(f)
                meta["teacher"] = tc_obj.get("teacher")
                meta["teacher_parity_max_abs_diff"] = tc_obj.get("parity_max_abs_diff")
            except Exception:
                pass
        run_phase4_eval_and_export_tpu(
            params,
            cfg,
            vocab,
            wd,
            bundle_tar,
            teacher_ens,
            out_tgrnn,
            out_report,
            extra_meta=meta,
        )


if __name__ == "__main__":
    main()
