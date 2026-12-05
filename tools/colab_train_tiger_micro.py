#!/usr/bin/env python3
"""Colab GPU Trainer, STE int8 QAT Distiller & TGRNN01 Exporter for Tiger-Micro-4L.

Track 2 neural N-best reranker for `tiger-mixed-ime`:
  - Architecture: 4-layer causal Transformer (d=160, 4Q/2KV GQA, SwiGLU d_ff=384,
    Split-Half RoPE, RMSNorm, untied 8192 char vocab, Self-Normalized Output Head).
  - Binary format: `TGRNN01` (~3.8 MB per-row symmetric int8 QLinear + f32 norms/SNLM),
    byte-exact parity with `crates/tiger-core/src/neural.rs`.
  - Phases (run on Google Colab GPU, never locally):
      1. `score_teacher`: Score `distill_hufu_3g_{std,2code}` with `Qwen/Qwen3.5-9B-Base`
         following `docs/COLAB.md` (snapshot_download, BF16/FP16, row-chunked logsumexp,
         64-sample preflight probe, checkpointed chunks).
      2. `pretrain`: Stream decontaminated 2025-2026 HF Chinese/mixed corpus (strictly
         filtered by `eval_decontam_blocklist.json.gz`) and pretrain `Tiger-Micro-4L`
         with Causal CE + SNLM log-partition MSE + lnZ regularization.
      3. `qat`: Turn on Straight-Through Estimator (STE) per-row symmetric int8 QAT on
         all QLinear layers (`tok_emb`, Q/K/V/O, Gate/Up/Down, `lm_head`), jointly training
         with `0.35 * L_pre + 0.65 * (ListNet KD + N-best hard-negative margin +
         synthesized Tiger 2-code homocode contrastive margin)`.
      4. `eval_export`: Export `TGRNN01`, verify `< 1e-4` float parity between pure-NumPy
         `TGRNN01` reader and PyTorch QAT, calibrate `(alpha, eos_w, gate_tau)` strictly
         on `chime_dev_*`, patch header, and write `track2_micro4l_report.json` comparing
         Stage-1 vs Tiger-Micro-4L vs Teacher Ensemble Ceiling on blind holdouts.

Local verification (zero GPU / zero third-party deps required, <2s):
  python3 tools/colab_train_tiger_micro.py --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import gzip
import json
import math
import os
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
# Frozen TGRNN01 Architecture & Format Constants
# ---------------------------------------------------------------------------

MAGIC = b"TGRNN01\x00"
VERSION = 1
HEADER_SIZE = 256
HEADER_FMT = "<IIQIIIIIIIffIffffffQQQQ"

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

_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_SYMMETRY_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(("你", "您")),
    frozenset(("他", "她", "它")),
)


@dataclass
class TigerMicroConfig:
    vocab_size: int = 8192
    d_model: int = 160
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 384
    max_seq_len: int = 64
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    top_k_rerank: int = 8
    alpha_3g: float = 0.55
    eos_w_3g: float = 0.50
    gate_tau_3g: float = 2.00
    alpha_5g: float = 0.45
    eos_w_5g: float = 0.50
    gate_tau_5g: float = 2.00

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

    # 1. Guaranteed common punctuation
    for ch in COMMON_PUNCT:
        _add_char(ch)

    # 2. `U` rows from zh_lm.tsv sorted by descending ln_true_u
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

    # 3. High-weight single chars from tigress.dict.yaml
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
    """Exact sequence framing matching `neural.rs`.

    Returns `(full_seq, ctx_len, tgt_len)`.
    Score positions are `p = ctx_len - 1 .. len(full_seq) - 2` predicting `full_seq[p + 1]`.
    """
    hist = tokenize_text(committed_history, char2id) if committed_history else []
    ctx = ([BOS_ID] + hist) if len(hist) < 16 else hist[-16:]
    tgt = tokenize_text(candidate_text, char2id) + ([EOS_ID] if include_eos else [])
    while len(ctx) + len(tgt) > max_seq_len and len(ctx) > 1:
        ctx = ctx[1:]
    if len(ctx) == 0:
        ctx = [BOS_ID]
    if len(ctx) + len(tgt) > max_seq_len:
        tgt = tgt[: max_seq_len - len(ctx)]
    return ctx + tgt, len(ctx), len(tgt)


# ---------------------------------------------------------------------------
# TGRNN01 Byte-Exact Binary Writer & Pure-NumPy / Pure-Python Reader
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
        # Force IEEE-754 float32 scale to match numpy float32 exactly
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
    """Serialize `Tiger-Micro-4L` tensors to the exact `TGRNN01` binary layout."""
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
    assert buf[120:256] == b"\x00" * 136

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
) -> None:
    """Update only bytes 64..88 of an existing TGRNN01 header in-place."""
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
    assert version == VERSION, f"Unsupported version {version}"
    assert header_size == HEADER_SIZE, f"Unexpected header_size {header_size}"
    assert total_file_bytes == len(data), f"Length mismatch: {total_file_bytes} != {len(data)}"
    assert vocab_offset == HEADER_SIZE
    assert weights_offset == ((vocab_offset + vocab_bytes + 7) & ~7)
    assert weights_bytes == len(data) - weights_offset
    assert data[120:256] == b"\x00" * 136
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

        # Parse vocab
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

        # Parse weights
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

        # Precompute split-half RoPE tables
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
        # x: [n_h, T, head_dim]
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
        x = emb_q[ids].astype(np.float32) * emb_scales[ids, None]  # [T, d]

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

        h_final = self._rms_norm(x, self.final_norm_w)  # [T, d]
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
# PyTorch Tiger-Micro-4L Model (Lazy Torch Import so --self-test needs no torch)
# ---------------------------------------------------------------------------


def build_torch_model(cfg: TigerMicroConfig):
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    def ste_quant_per_row(w: torch.Tensor) -> torch.Tensor:
        w_f = w.float()
        scales = w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        w_q = torch.clamp(torch.round(w_f / scales), -127.0, 127.0) * scales
        return (w_f + (w_q - w_f).detach()).to(w.dtype)

    class QLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(out_features, in_features))
            nn.init.normal_(self.weight, mean=0.0, std=0.02)
            if bias:
                self.bias = nn.Parameter(torch.zeros(out_features))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
            w = ste_quant_per_row(self.weight) if qat else self.weight
            return F.linear(x, w, self.bias)

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(x.dtype) * self.weight

    class TransformerBlock(nn.Module):
        def __init__(self, c: TigerMicroConfig) -> None:
            super().__init__()
            self.c = c
            hd = c.head_dim
            self.attn_norm = RMSNorm(c.d_model, c.rms_eps)
            self.w_q = QLinear(c.d_model, c.n_heads * hd)
            self.w_k = QLinear(c.d_model, c.n_kv_heads * hd)
            self.w_v = QLinear(c.d_model, c.n_kv_heads * hd)
            self.w_o = QLinear(c.n_heads * hd, c.d_model)
            self.ffn_norm = RMSNorm(c.d_model, c.rms_eps)
            self.w_gate = QLinear(c.d_model, c.d_ff)
            self.w_up = QLinear(c.d_model, c.d_ff)
            self.w_down = QLinear(c.d_ff, c.d_model)
            # Residual scale init
            nn.init.normal_(self.w_o.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * c.n_layers))
            nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * c.n_layers))

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            causal_mask: torch.Tensor,
            qat: bool,
        ) -> torch.Tensor:
            B, T, D = x.shape
            c = self.c
            hd = c.head_dim
            half = hd // 2

            h = self.attn_norm(x)
            q = self.w_q(h, qat).view(B, T, c.n_heads, hd).transpose(1, 2)
            k = self.w_k(h, qat).view(B, T, c.n_kv_heads, hd).transpose(1, 2)
            v = self.w_v(h, qat).view(B, T, c.n_kv_heads, hd).transpose(1, 2)

            # Split-Half RoPE
            q0, q1 = q[..., :half], q[..., half:]
            q = torch.cat([q0 * cos - q1 * sin, q1 * cos + q0 * sin], dim=-1)
            k0, k1 = k[..., :half], k[..., half:]
            k = torch.cat([k0 * cos - k1 * sin, k1 * cos + k0 * sin], dim=-1)

            if c.kv_group > 1:
                k = k.repeat_interleave(c.kv_group, dim=1)
                v = v.repeat_interleave(c.kv_group, dim=1)

            # Explicit fp32-safe attention matching NumPy & Rust
            scale = 1.0 / math.sqrt(float(hd))
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn_scores = attn_scores + causal_mask[:T, :T]
            attn_probs = F.softmax(attn_scores.float(), dim=-1).to(q.dtype)
            attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.w_o(attn_out, qat)

            h2 = self.ffn_norm(x)
            x = x + self.w_down(F.silu(self.w_gate(h2, qat)) * self.w_up(h2, qat), qat)
            return x

    class TigerMicro4L(nn.Module):
        def __init__(self, c: TigerMicroConfig) -> None:
            super().__init__()
            self.cfg = c
            self.qat_enabled = False
            self.tok_emb = nn.Parameter(torch.empty(c.vocab_size, c.d_model))
            nn.init.normal_(self.tok_emb, mean=0.0, std=0.02)
            self.layers = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
            self.final_norm = RMSNorm(c.d_model, c.rms_eps)
            self.lm_head = QLinear(c.d_model, c.vocab_size, bias=True)
            self.snlm_w_z = nn.Parameter(torch.zeros(c.d_model))
            self.snlm_b_z = nn.Parameter(torch.tensor([math.log(float(c.vocab_size))], dtype=torch.float32))

            half = c.head_dim // 2
            inv_freq = 1.0 / (c.rope_theta ** (2.0 * torch.arange(half, dtype=torch.float32) / float(c.head_dim)))
            positions = torch.arange(c.max_seq_len, dtype=torch.float32)
            angles = positions[:, None] * inv_freq[None, :]
            self.register_buffer("rope_cos", torch.cos(angles)[None, None, :, :], persistent=False)
            self.register_buffer("rope_sin", torch.sin(angles)[None, None, :, :], persistent=False)
            mask = torch.triu(torch.full((c.max_seq_len, c.max_seq_len), float("-inf")), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

        def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
            T = input_ids.shape[1]
            emb_w = ste_quant_per_row(self.tok_emb) if self.qat_enabled else self.tok_emb
            x = F.embedding(input_ids, emb_w)
            cos = self.rope_cos[:, :, :T, :].to(x.dtype)
            sin = self.rope_sin[:, :, :T, :].to(x.dtype)
            mask = self.causal_mask[:T, :T].to(x.dtype)
            for layer in self.layers:
                x = layer(x, cos, sin, mask, self.qat_enabled)
            return self.final_norm(x)

        def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h_final = self.forward_hidden(input_ids)
            logits = self.lm_head(h_final, self.qat_enabled)
            pred_log_z = F.linear(h_final, self.snlm_w_z.unsqueeze(0), self.snlm_b_z)
            return logits, pred_log_z

        def forward_snlm_targets(
            self,
            input_ids: torch.Tensor,
            targets: torch.Tensor,
        ) -> torch.Tensor:
            """Fast O(d_model) SNLM step log-probs for target token IDs (exact inference path!).

            input_ids: [B, T], targets: [B, T] (shifted next tokens).
            Returns: [B, T] fp32 `z[b, t, targets[b, t]] - pred_log_z[b, t]`.
            """
            h_final = self.forward_hidden(input_ids)  # [B, T, d]
            lm_w = ste_quant_per_row(self.lm_head.weight) if self.qat_enabled else self.lm_head.weight
            # Gather only the target rows of lm_head: [B, T, d]
            w_tgt = F.embedding(targets, lm_w)
            b_tgt = F.embedding(targets, self.lm_head.bias.unsqueeze(-1)).squeeze(-1)
            z_tgt = (h_final.float() * w_tgt.float()).sum(dim=-1) + b_tgt.float()
            pred_log_z = F.linear(h_final.float(), self.snlm_w_z.float().unsqueeze(0), self.snlm_b_z.float()).squeeze(-1)
            return z_tgt - pred_log_z

        def export_tensors(self) -> dict[str, Any]:
            out: dict[str, Any] = {
                "tok_emb": self.tok_emb.detach().float().cpu().numpy(),
                "final_norm_w": self.final_norm.weight.detach().float().cpu().numpy(),
                "lm_head": self.lm_head.weight.detach().float().cpu().numpy(),
                "lm_bias": self.lm_head.bias.detach().float().cpu().numpy(),
                "snlm_w_z": self.snlm_w_z.detach().float().cpu().numpy(),
                "snlm_b_z": self.snlm_b_z.detach().float().cpu().numpy(),
            }
            for l, layer in enumerate(self.layers):
                out[f"layers.{l}.attn_norm_w"] = layer.attn_norm.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_q"] = layer.w_q.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_k"] = layer.w_k.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_v"] = layer.w_v.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_o"] = layer.w_o.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.ffn_norm_w"] = layer.ffn_norm.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_gate"] = layer.w_gate.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_up"] = layer.w_up.weight.detach().float().cpu().numpy()
                out[f"layers.{l}.w_down"] = layer.w_down.weight.detach().float().cpu().numpy()
            return out

    return TigerMicro4L(cfg)


def compute_pretrain_loss(
    logits,
    pred_log_z,
    targets,
    pad_id: int = PAD_ID,
) -> tuple[Any, dict[str, float]]:
    """L_pre = CE(z, y) + 0.5 * MSE(pred_log_z, sg(ln Z)) + 0.05 * E[(ln Z)^2]."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    # logits: [B, T, V], pred_log_z: [B, T, 1], targets: [B, T]
    B, T, V = logits.shape
    flat_logits = logits.reshape(B * T, V).float()
    flat_targets = targets.reshape(B * T)
    flat_pred_z = pred_log_z.reshape(B * T).float()
    valid = flat_targets != pad_id
    n_valid = valid.sum().clamp(min=1)

    # Exact CE + ln Z without extra full-vocab softmax allocation
    ln_z = torch.logsumexp(flat_logits, dim=-1)
    tgt_z = flat_logits.gather(1, flat_targets.clamp(min=0).unsqueeze(1)).squeeze(1)
    ce_per_tok = ln_z - tgt_z
    loss_ce = (ce_per_tok * valid).sum() / n_valid

    mse_per_tok = (flat_pred_z - ln_z.detach()).pow(2)
    loss_mse = (mse_per_tok * valid).sum() / n_valid

    reg_per_tok = ln_z.pow(2)
    loss_reg = (reg_per_tok * valid).sum() / n_valid

    total = loss_ce + 0.5 * loss_mse + 0.05 * loss_reg
    with torch.no_grad():
        mae_z = ((flat_pred_z - ln_z).abs() * valid).sum() / n_valid
    stats = {
        "ce": float(loss_ce.detach().item()),
        "mse_z": float(loss_mse.detach().item()),
        "reg_z": float(loss_reg.detach().item()),
        "mae_z": float(mae_z.item()),
    }
    return total, stats


# ---------------------------------------------------------------------------
# Phase 1: Teacher Scoring of `distill_hufu` with Qwen/Qwen3.5-9B-Base
# ---------------------------------------------------------------------------


def _clear_cuda_cache() -> None:
    import torch  # type: ignore[import-not-found]

    sys.last_traceback = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_phase1_score_teacher(
    distill_paths: Sequence[str | Path],
    out_cache_path: str | Path,
    teacher_id: str = "Qwen/Qwen3.5-9B-Base",
    left_anchor: str = "。，",
    closure_token: str = "。",
    batch_size: int = 64,
    chunk_items: int = 4000,
    max_k_distill: int = 8,
    probe_only: bool = False,
) -> dict[str, list[float]]:
    """Score all unique `(committed_prefix, cand_text)` across distill JSONLs with teacher LLM."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import torch  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    out_p = Path(out_cache_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Collect unique (ctx_prefix, cand_text, need_closure) queries (top-max_k_distill)
    queries: dict[str, tuple[str, str, bool]] = {}
    total_rows = 0
    for dp in distill_paths:
        with open_maybe_gz(dp, "rt") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                total_rows += 1
                committed = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{committed}" if committed else left_anchor
                for cand in row.get("candidates", [])[:max_k_distill]:
                    ctext = cand["text"]
                    need_eos = not bool(cand.get("has_incomplete_tail", False))
                    key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                    if key not in queries:
                        queries[key] = (ctx_prefix, ctext, need_eos)

    print(
        f"[Phase 1] Loaded {total_rows} distill rows (top-{max_k_distill}) -> {len(queries)} unique queries",
        flush=True,
    )

    # Resume from existing cache if present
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

    # 2. Pre-fetch weights separately (docs/COLAB.md §3.1)
    free_gb = shutil.disk_usage("/").free / (1024**3)
    print(f"[Phase 1] Root disk free: {free_gb:.1f} GB", flush=True)
    assert free_gb > 20.0, f"Low disk ({free_gb:.1f} GB free)"
    local_dir = snapshot_download(
        repo_id=teacher_id,
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
    print(f"[Phase 1] Snapshot ready at {local_dir}", flush=True)

    # 3. Hardware dtype & VRAM check (never emulate BF16 on T4; auto 4-bit NF4 when 9B+ on <20 GB VRAM)
    assert torch.cuda.is_available(), "Phase 1 requires Colab GPU"
    cap = torch.cuda.get_device_capability()
    free_vram, total_vram = torch.cuda.mem_get_info()
    use_bf16 = torch.cuda.is_bf16_supported() and cap[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_4bit = (total_vram < 21 * 1024**3) and ("4b" not in teacher_id.lower()) and ("3b" not in teacher_id.lower()) and ("2b" not in teacher_id.lower())
    print(
        f"[Phase 1] GPU={torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} "
        f"VRAM={total_vram/1e9:.1f}GB dtype={dtype} use_4bit={use_4bit}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    load_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        load_kwargs["dtype"] = dtype

    try:
        model = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs).eval()
    except Exception as exc:
        print(f"[Phase 1] AutoModelForCausalLM fallback ({exc}); trying torch_dtype / Qwen3_5ForCausalLM", flush=True)
        try:
            from transformers import Qwen3_5ForCausalLM  # type: ignore[import-not-found]
            model = Qwen3_5ForCausalLM.from_pretrained(local_dir, **load_kwargs).eval()
        except Exception:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs).eval()

    input_device = next(model.parameters()).device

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

    @torch.inference_mode()
    def score_batch(batch_items: list[tuple[str, list[int], int, int, int, bool]]) -> dict[str, list[float]]:
        out_map: dict[str, list[float]] = {}
        step = len(batch_items)
        idx = 0
        while idx < len(batch_items):
            sub = batch_items[idx : idx + step]
            bsz = len(sub)
            max_len = max(len(x[1]) for x in sub)
            if max_len <= 1:
                for k, _, _, _, _, need_eos in sub:
                    out_map[k] = [0.0, 0.0]
                idx += step
                continue
            try:
                input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=input_device)
                attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=input_device)
                for r, (_, seq, _, _, _, _) in enumerate(sub):
                    input_ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=input_device)
                    attn_mask[r, : len(seq)] = 1

                logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                B, T, V = logits.shape
                flat_logits = logits.view(B * T, V)
                targets = torch.nn.functional.pad(input_ids[:, 1:], (0, 1), value=0).reshape(B * T, 1)

                # Row-chunked logsumexp (docs/COLAB.md §2.2) to prevent [B, T, V] VRAM blowup
                token_logp = torch.empty(B * T, dtype=torch.float32, device=logits.device)
                row_chunk = 2048
                for r0 in range(0, B * T, row_chunk):
                    r1 = min(r0 + row_chunk, B * T)
                    sl = flat_logits[r0:r1]
                    token_logp[r0:r1] = (
                        sl.gather(1, targets[r0:r1]).squeeze(1).float()
                        - torch.logsumexp(sl.float(), dim=-1)
                    )
                lps = token_logp.view(B, T)[:, :-1].cpu().tolist()
                del logits, flat_logits, targets, token_logp, input_ids, attn_mask

                for r, (k, _, p_len, c_len, e_len, need_eos) in enumerate(sub):
                    row_lp = lps[r]
                    c_start = p_len - 1
                    c_end = c_start + c_len
                    cand_ll = float(sum(row_lp[c_start:c_end])) if c_len > 0 else 0.0
                    if need_eos and e_len > 0:
                        e_start = p_len + c_len - 1
                        eos_lp = float(sum(row_lp[e_start : e_start + e_len]))
                    else:
                        eos_lp = 0.0
                    out_map[k] = [cand_ll, eos_lp]
                idx += step
            except torch.cuda.OutOfMemoryError:
                sys.last_traceback = None
                torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)
                print(f"[Phase 1] OOM backoff -> subbatch={step}", flush=True)
        return out_map

    # 4. Mandatory 64-sample pre-flight probe (docs/COLAB.md §3.3)
    a = torch.randn((4096, 4096), device="cuda", dtype=dtype)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = a @ a
    torch.cuda.synchronize()
    tflops = (10 * 2 * (4096**3)) / (time.perf_counter() - t0) / 1e12
    del a
    free_vram, total_vram = torch.cuda.mem_get_info()
    print(
        f"[Pre-Flight] matmul={tflops:.1f} TFLOPS | VRAM free={free_vram/1e9:.1f}/{total_vram/1e9:.1f} GB",
        flush=True,
    )
    assert tflops > 8.0, f"Low matmul throughput ({tflops:.1f} TFLOPS)"

    # Prepare tokenized items sorted by sequence length
    prefix_cache: dict[str, list[int]] = {}
    prepared: list[tuple[str, list[int], int, int, int, bool]] = []
    for k in missing:
        ctx_prefix, ctext, need_eos = queries[k]
        p_ids = prefix_cache.get(ctx_prefix)
        if p_ids is None:
            p_ids = encode_prefix(ctx_prefix)
            prefix_cache[ctx_prefix] = p_ids
        c_ids = encode_plain(ctext)
        e_ids = closure_ids if need_eos else []
        seq = p_ids + c_ids + e_ids
        prepared.append((k, seq, len(p_ids), len(c_ids), len(e_ids), need_eos))
    prepared.sort(key=lambda item: len(item[1]))

    # Stratified 64-sample timing + sanity pair check
    stride = max(1, len(prepared) // 64)
    sample_64 = prepared[::stride][:64]
    _ = score_batch(sample_64[:4])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    s64 = score_batch(sample_64)
    torch.cuda.synchronize()
    el64 = time.perf_counter() - t0
    assert all(math.isfinite(v[0]) and math.isfinite(v[1]) for v in s64.values()), "Non-finite pre-flight score!"
    proj_min = (el64 / max(1, len(sample_64))) * len(prepared) / 60.0
    print(
        f"[Pre-Flight] 64 samples in {el64:.2f}s -> projected {len(prepared)} items: {proj_min:.2f} min",
        flush=True,
    )

    # Sanity pair separation
    p_base = encode_prefix(left_anchor)
    sanity_items = []
    for good, bad in [("今天天气真不错", "今天甜气真不措"), ("早上起来先喝一杯温水", "早上起来先喝一杯沿水")]:
        for tag, txt in [(f"g:{good}", good), (f"b:{bad}", bad)]:
            c_ids = encode_plain(txt)
            sanity_items.append((tag, p_base + c_ids + closure_ids, len(p_base), len(c_ids), len(closure_ids), True))
    s_san = score_batch(sanity_items)
    for good, bad in [("今天天气真不错", "今天甜气真不措"), ("早上起来先喝一杯温水", "早上起来先喝一杯沿水")]:
        sg = s_san[f"g:{good}"][0] + 0.5 * s_san[f"g:{good}"][1]
        sb = s_san[f"b:{bad}"][0] + 0.5 * s_san[f"b:{bad}"][1]
        print(f"[Pre-Flight] Sanity: {good!r} ({sg:.2f}) > {bad!r} ({sb:.2f})", flush=True)
        assert sg > sb, f"Sanity pair inverted: {sg} <= {sb}"

    if probe_only:
        del model, tok
        _clear_cuda_cache()
        print("[Phase 1] --probe-only complete.", flush=True)
        return scores

    # 5. Process in checkpointed chunks
    t_all = time.perf_counter()
    for start in range(0, len(prepared), chunk_items):
        chunk = prepared[start : start + chunk_items]
        for b0 in range(0, len(chunk), batch_size):
            b_res = score_batch(chunk[b0 : b0 + batch_size])
            scores.update(b_res)
        # Checkpoint to disk
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"teacher": teacher_id, "scores": scores}, f, ensure_ascii=False)
        os.replace(tmp, out_p)
        done = min(start + chunk_items, len(prepared))
        rate = done / max(1e-6, time.perf_counter() - t_all)
        print(f"[Phase 1] Checkpointed {done}/{len(prepared)} ({rate:.1f} seq/s)", flush=True)

    # Free VRAM immediately
    del model, tok
    _clear_cuda_cache()
    print(f"[Phase 1] Done! Total scored={len(scores)} in {(time.perf_counter()-t_all)/60:.2f} min", flush=True)
    return scores


# ---------------------------------------------------------------------------
# Phase 2: Decontaminated HF Corpus Streaming + Pretraining + SNLM
# ---------------------------------------------------------------------------


_SENT_SPLIT_RE = re.compile(r"[。！？\n；;]+")
_CLAUSE_SPLIT_RE = re.compile(r"[，,、：:]+")


def load_decontam_blocklist(path: str | Path) -> tuple[set[str], set[str]]:
    with open_maybe_gz(path, "rt") as f:
        d = json.load(f)
    blocked_lines = set(d.get("blocked_lines", []))
    blocked_5grams = set(d.get("blocked_5grams", []))
    return blocked_lines, blocked_5grams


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
        # Reject boilerplate / URLs / low CJK ratio
        if "http://" in s or "https://" in s or "www." in s:
            continue
        cjk_cnt = sum(1 for ch in s if is_cjk_char(ch))
        if cjk_cnt < 4 or (cjk_cnt / max(1, len(s))) < 0.45:
            continue
        if is_contaminated(s, blocked_lines, blocked_5grams):
            continue
        if len(s) <= 44:
            out.append(s)
        else:
            # Split long sentence into realistic IME clauses
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(s) if 4 <= len(c.strip()) <= 44]
            if clauses:
                out.append(rng.choice(clauses))
    return out


def _iter_hf_texts(dataset_specs: list[tuple[str, str | None, str, list[str]]], target_docs: int) -> Iterator[str]:
    """Stream text records from the first working HF dataset in `dataset_specs`."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    for repo, subset, split, text_cols in dataset_specs:
        try:
            kwargs: dict[str, Any] = {"split": split, "streaming": True}
            if subset:
                ds = load_dataset(repo, subset, **kwargs)
            else:
                ds = load_dataset(repo, **kwargs)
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
    target_rows: int = 1_600_000,
    pack_len: int = 48,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Stream & decontaminate 2025-2026 HF mix and pack into uint16 `[N, pack_len]`."""
    import numpy as np  # type: ignore[import-not-found]

    npy_p = Path(out_npy_path)
    sents_p = Path(out_clean_sents_path)
    if npy_p.exists() and sents_p.exists():
        arr = np.load(npy_p, mmap_mode="r")
        if arr.shape[0] >= int(target_rows * 0.8):
            print(f"[Phase 2] Reusing cached pretrain corpus {npy_p} shape={arr.shape}", flush=True)
            return npy_p, sents_p

    npy_p.parent.mkdir(parents=True, exist_ok=True)
    blocked_lines, blocked_5grams = load_decontam_blocklist(blocklist_path)
    char2id = build_char2id(vocab)
    rng = random.Random(seed)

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
            "Fineweb-Edu-ZH",
            int(target_rows * 0.25),
            [
                ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ["text"]),
                ("BAAI/CCI3-HQ", None, "train", ["text"]),
            ],
        ),
        (
            "Belle-CN",
            int(target_rows * 0.25),
            [
                ("BelleGroup/train_2M_CN", None, "train", ["instruction", "output"]),
                ("BelleGroup/train_1M_CN", None, "train", ["instruction", "output"]),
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

    # Pre-allocate uint16 array in RAM (~153 MB for 1.6M x 48)
    data = np.zeros((target_rows, pack_len), dtype=np.uint16)
    row_idx = 0
    clean_sents_sample: list[str] = []
    rejected_contam = 0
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
                # Keep ~100k clean sentences for Tiger 2-code synthetic contrastive mining
                if len(clean_sents_sample) < 120_000 and 6 <= len(s) <= 28:
                    clean_sents_sample.append(s)

                # 75% standalone [BOS] + s + [EOS], 25% [BOS] + prev_s[-12:] + s + [EOS] (cross-sentence history!)
                if prev_toks is not None and rng.random() < 0.25 and len(prev_toks) + len(toks) <= pack_len - 2:
                    seq = [BOS_ID] + prev_toks[-12:] + toks + [EOS_ID]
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
    # Shuffle rows deterministically
    perm = np.random.default_rng(seed).permutation(row_idx)
    data = data[perm]
    np.save(npy_p, data)
    with gzip.open(sents_p, "wt", encoding="utf-8") as f:
        for s in clean_sents_sample:
            f.write(s + "\n")
    print(
        f"[Corpus] Saved {row_idx} packed rows ({data.nbytes/1e6:.1f} MB) + "
        f"{len(clean_sents_sample)} clean sentences in {(time.perf_counter()-t0)/60:.2f} min",
        flush=True,
    )
    return npy_p, sents_p


def run_phase2_pretrain(
    cfg: TigerMicroConfig,
    pretrain_npy: str | Path,
    ckpt_out: str | Path,
    steps: int = 5000,
    batch_size: int = 512,
    lr_max: float = 3e-3,
    lr_min: float = 3e-4,
    warmup_steps: int = 200,
    seed: int = 42,
):
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    data = np.load(pretrain_npy, mmap_mode="r")
    N, L = data.shape
    print(f"[Phase 2] Pretraining Tiger-Micro-4L on {N} x {L} sequences for {steps} steps (amp={amp_dtype})", flush=True)

    model = build_torch_model(cfg).to(device)
    model.qat_enabled = False
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Phase 2] Parameters: {n_params:,}", flush=True)

    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.05}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr_max,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        # Cosine LR with warmup
        if step <= warmup_steps:
            lr = lr_max * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = rng.integers(0, N, size=batch_size)
        batch_np = np.array(data[idx], dtype=np.int64)
        batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, pred_log_z = model(inp)
            loss, stats = compute_pretrain_loss(logits, pred_log_z, tgt)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 500 == 0 or step == 1 or step == steps:
            el = time.perf_counter() - t0
            print(
                f"[Phase 2] step {step:5d}/{steps} | lr={lr:.2e} | loss={loss.item():.4f} "
                f"(ce={stats['ce']:.4f}, mse_z={stats['mse_z']:.4f}, mae_z={stats['mae_z']:.3f}) | {el:.1f}s",
                flush=True,
            )

    ckpt_p = Path(ckpt_out)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_p)
    print(f"[Phase 2] Saved pretrain checkpoint -> {ckpt_p} in {(time.perf_counter()-t0)/60:.2f} min", flush=True)
    return model


# ---------------------------------------------------------------------------
# Phase 3: STE int8 QAT + ListNet KD + Tiger 2-Code Confusion Contrastive
# ---------------------------------------------------------------------------


def build_tiger_2code_confusion_table(
    tigress_dict_path: str | Path,
    zh_lm_path: str | Path,
    char2id: dict[str, int],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Map single CJK chars to primary Tiger 2-code and list high-frequency homocode competitors."""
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

    # Keep top 8 highest-frequency chars per 2-code bucket
    filtered_code2chars: dict[str, list[str]] = {}
    for c2, chs in code2chars.items():
        if len(chs) < 2:
            continue
        chs.sort(key=lambda c: -char_freq.get(c, -20.0))
        filtered_code2chars[c2] = chs[:8]
    return char2code, filtered_code2chars


def synthesize_tiger_confusion_pairs(
    clean_sents_path: str | Path,
    char2code: dict[str, str],
    code2chars: dict[str, list[str]],
    char2id: dict[str, int],
    max_seq_len: int = 64,
    num_pairs: int = 80_000,
    seed: int = 123,
) -> list[tuple[list[int], list[int]]]:
    """Generate `(clean_seq, corrupt_seq)` pairs by swapping 1-2 chars with Tiger 2-code competitors."""
    rng = random.Random(seed)
    sents: list[str] = []
    with open_maybe_gz(clean_sents_path, "rt") as f:
        for line in f:
            s = line.strip()
            if 6 <= len(s) <= 28:
                sents.append(s)
    if not sents:
        return []

    pairs: list[tuple[list[int], list[int]]] = []
    attempts = 0
    max_attempts = num_pairs * 4
    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        s = sents[rng.randrange(len(sents))]
        chars = list(s)
        swappable = [i for i, ch in enumerate(chars) if ch in char2code and char2code[ch] in code2chars]
        if not swappable:
            continue
        n_swaps = 1 if rng.random() < 0.72 else min(2, len(swappable))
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
        seq_pos, _, _ = frame_sequence("", s, char2id, max_seq_len=max_seq_len, include_eos=True)
        seq_neg, _, _ = frame_sequence("", "".join(corrupt), char2id, max_seq_len=max_seq_len, include_eos=True)
        if seq_pos != seq_neg and len(seq_pos) >= 5 and len(seq_neg) >= 5:
            pairs.append((seq_pos, seq_neg))
    print(f"[Phase 3] Synthesized {len(pairs)} Tiger 2-code confusion pairs", flush=True)
    return pairs


def load_distill_nbest_lists(
    distill_paths: Sequence[str | Path],
    teacher_scores: dict[str, list[float]],
    char2id: dict[str, int],
    max_seq_len: int = 64,
    left_anchor: str = "。，",
    max_k: int = 8,
    teacher_eos_w: float = 0.5,
) -> list[dict[str, Any]]:
    """Build tokenized N-best distillation groups with teacher scores and hard-negative flags."""
    groups: list[dict[str, Any]] = []
    for dp in distill_paths:
        with open_maybe_gz(dp, "rt") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                cands = row.get("candidates", [])[:max_k]
                if len(cands) < 2:
                    continue
                committed = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{committed}" if committed else left_anchor
                exp_alts = _extract_expected_alts(row.get("expected", ""))

                seqs: list[list[int]] = []
                ctx_lens: list[int] = []
                include_eos_list: list[bool] = []
                t_scores: list[float] = []
                s1_totals: list[float] = []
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
                        committed, ctext, char2id, max_seq_len=max_seq_len, include_eos=need_eos
                    )
                    if tlen == 0:
                        ok = False
                        break
                    seqs.append(full_seq)
                    ctx_lens.append(clen)
                    include_eos_list.append(need_eos)
                    t_scores.append(t_eff)
                    s1_totals.append(float(c["total_score"]))
                    if gold_idx < 0 and strip_spaces(ctext) in exp_alts:
                        gold_idx = idx
                if not ok:
                    continue
                margin = s1_totals[0] - s1_totals[1]
                # Upweight ambiguous / Stage-1-wrong examples
                weight = 2.0 if (gold_idx > 0 or margin < 2.5) else 1.0
                groups.append(
                    {
                        "seqs": seqs,
                        "ctx_lens": ctx_lens,
                        "include_eos": include_eos_list,
                        "t_scores": t_scores,
                        "gold_idx": gold_idx,
                        "weight": weight,
                    }
                )
    print(f"[Phase 3] Loaded {len(groups)} N-best distillation lists", flush=True)
    return groups


def score_padded_snlm_batch(
    model,
    seqs: list[list[int]],
    ctx_lens: list[int],
    include_eos: list[bool],
    device,
    eos_w: float = 0.5,
):
    """Differentiable batched exact SNLM score for a list of sequences."""
    import torch  # type: ignore[import-not-found]

    bsz = len(seqs)
    max_l = max(len(s) for s in seqs)
    ids = torch.full((bsz, max_l), PAD_ID, dtype=torch.long, device=device)
    weights = torch.zeros((bsz, max_l - 1), dtype=torch.float32, device=device)
    for r, (seq, clen, has_eos) in enumerate(zip(seqs, ctx_lens, include_eos)):
        L = len(seq)
        ids[r, :L] = torch.tensor(seq, dtype=torch.long, device=device)
        start = max(0, clen - 1)
        end = L - 1
        if end > start:
            weights[r, start:end] = 1.0
            if has_eos and seq[-1] == EOS_ID:
                weights[r, end - 1] = eos_w

    step_lps = model.forward_snlm_targets(ids[:, :-1], ids[:, 1:])
    return (step_lps * weights).sum(dim=-1)


def run_phase3_qat_distill(
    model,
    cfg: TigerMicroConfig,
    vocab: Sequence[str],
    pretrain_npy: str | Path,
    clean_sents_path: str | Path,
    distill_paths: Sequence[str | Path],
    teacher_scores: dict[str, list[float]],
    tigress_dict_path: str | Path,
    zh_lm_path: str | Path,
    dev_bundle_3g_path: str | Path | None,
    ckpt_out: str | Path,
    steps: int = 3000,
    pretrain_bs: int = 384,
    nbest_bs: int = 32,
    synth_bs: int = 128,
    lr_max: float = 5e-4,
    lr_min: float = 2e-5,
    kd_temp: float = 1.5,
    seed: int = 42,
):
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    device = next(model.parameters()).device
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    char2id = build_char2id(vocab)

    # Turn ON STE int8 QAT across all QLinear layers + tok_emb!
    model.qat_enabled = True
    print("[Phase 3] STE per-row symmetric int8 QAT ENABLED on all QLinear layers & tok_emb", flush=True)

    pre_data = np.load(pretrain_npy, mmap_mode="r")
    N_pre = pre_data.shape[0]
    nbest_groups = load_distill_nbest_lists(
        distill_paths, teacher_scores, char2id, max_seq_len=cfg.max_seq_len, max_k=cfg.top_k_rerank
    )
    assert nbest_groups, "No N-best distillation groups loaded!"

    char2code, code2chars = build_tiger_2code_confusion_table(tigress_dict_path, zh_lm_path, char2id)
    synth_pairs = synthesize_tiger_confusion_pairs(
        clean_sents_path, char2code, code2chars, char2id, max_seq_len=cfg.max_seq_len, num_pairs=80_000, seed=seed
    )

    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.02}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr_max,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    rng = np.random.default_rng(seed + 7)
    py_rng = random.Random(seed + 7)
    best_dev_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    # Load dev rows once for validation monitoring (strictly chime_dev, NEVER holdouts)
    dev_rows = load_nbest_rows(dev_bundle_3g_path) if dev_bundle_3g_path and Path(dev_bundle_3g_path).exists() else []

    model.train()
    for step in range(1, steps + 1):
        warmup = 150
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # 1. Pretrain anchor batch
        p_idx = rng.integers(0, N_pre, size=pretrain_bs)
        p_batch = torch.from_numpy(np.array(pre_data[p_idx], dtype=np.int64)).to(device, non_blocking=True)

        # 2. N-best distillation batch
        chosen_groups = [nbest_groups[py_rng.randrange(len(nbest_groups))] for _ in range(nbest_bs)]
        flat_seqs: list[list[int]] = []
        flat_clens: list[int] = []
        flat_eos: list[bool] = []
        group_slices: list[tuple[int, int, dict[str, Any]]] = []
        for g in chosen_groups:
            s0 = len(flat_seqs)
            flat_seqs.extend(g["seqs"])
            flat_clens.extend(g["ctx_lens"])
            flat_eos.extend(g["include_eos"])
            group_slices.append((s0, len(flat_seqs), g))

        # 3. Synthesized Tiger 2-code contrastive batch
        s_pos_seqs: list[list[int]] = []
        s_neg_seqs: list[list[int]] = []
        if synth_pairs:
            for _ in range(synth_bs):
                sp, sn = synth_pairs[py_rng.randrange(len(synth_pairs))]
                s_pos_seqs.append(sp)
                s_neg_seqs.append(sn)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            # L_pre (keeps LM + SNLM pred_log_z calibrated under int8 STE)
            logits, pred_log_z = model(p_batch[:, :-1])
            loss_pre, pre_stats = compute_pretrain_loss(logits, pred_log_z, p_batch[:, 1:])

            # L_distill: exact SNLM scores on N-best candidates
            student_nbest_scores = score_padded_snlm_batch(
                model, flat_seqs, flat_clens, flat_eos, device=device, eos_w=0.5
            )
            kd_losses = []
            margin_losses = []
            scale_losses = []
            for s0, s1, g in group_slices:
                s_vec = student_nbest_scores[s0:s1]
                t_vec = torch.tensor(g["t_scores"], dtype=torch.float32, device=device)
                p_t = F.softmax(t_vec / kd_temp, dim=0)
                log_p_s = F.log_softmax(s_vec / kd_temp, dim=0)
                kl = F.kl_div(log_p_s, p_t, reduction="sum") * (kd_temp * kd_temp)
                kd_losses.append(kl * g["weight"])

                # Gentle scale alignment on relative diffs vs rank-0
                s_rel = s_vec - s_vec[0].detach()
                t_rel = t_vec - t_vec[0]
                scale_losses.append(F.smooth_l1_loss(s_rel, t_rel, beta=2.0))

                gi = g["gold_idx"]
                if gi >= 0 and s_vec.numel() >= 2:
                    neg_scores = torch.cat([s_vec[:gi], s_vec[gi + 1 :]])
                    hardest_neg = neg_scores.max()
                    margin_losses.append(F.relu(1.5 - (s_vec[gi] - hardest_neg)) * g["weight"])

            loss_kd = torch.stack(kd_losses).mean()
            loss_nbest_margin = torch.stack(margin_losses).mean() if margin_losses else torch.tensor(0.0, device=device)
            loss_scale = torch.stack(scale_losses).mean()

            # Synthesized Tiger 2-code homocode contrastive margin
            if s_pos_seqs:
                both_seqs = s_pos_seqs + s_neg_seqs
                both_clens = [1] * len(both_seqs)
                both_eos = [True] * len(both_seqs)
                both_scores = score_padded_snlm_batch(model, both_seqs, both_clens, both_eos, device=device, eos_w=0.5)
                sc_pos = both_scores[: len(s_pos_seqs)]
                sc_neg = both_scores[len(s_pos_seqs) :]
                loss_synth = F.relu(2.0 - (sc_pos - sc_neg)).mean()
            else:
                loss_synth = torch.tensor(0.0, device=device)

            loss_distill = loss_kd + 0.30 * loss_nbest_margin + 0.25 * loss_synth + 0.05 * loss_scale
            loss = 0.35 * loss_pre + 0.65 * loss_distill

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 300 == 0 or step == 1 or step == steps:
            el = time.perf_counter() - t0
            print(
                f"[Phase 3 QAT] step {step:4d}/{steps} | lr={lr:.2e} | tot={loss.item():.4f} "
                f"(pre={loss_pre.item():.4f} mae_z={pre_stats['mae_z']:.3f} | "
                f"kd={loss_kd.item():.4f} nbest_m={loss_nbest_margin.item():.4f} synth_m={loss_synth.item():.4f}) | {el:.1f}s",
                flush=True,
            )

        if dev_rows and (step % 600 == 0 or step == steps):
            model.eval()
            dev_scores = score_nbest_rows_torch(model, dev_rows, char2id, cfg.max_seq_len, cfg.top_k_rerank, batch_size=256)
            ev = evaluate_split(dev_rows, dev_scores, alpha=0.55, eos_w=0.5, gate_tau=math.inf, top_k=cfg.top_k_rerank)
            acc = ev["rerank_at_k"]
            print(
                f"[Phase 3 Val] step {step}: chime_dev_3g_std Cur@1={ev['cur_at_1']*100:.2f}% -> "
                f"Micro4L={acc*100:.2f}% (Hit@8={ev['hit_at_k']*100:.2f}%)",
                flush=True,
            )
            if acc >= best_dev_acc:
                best_dev_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"[Phase 3] Restored best QAT checkpoint (chime_dev_3g_std={best_dev_acc*100:.2f}%)", flush=True)

    ckpt_p = Path(ckpt_out)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_p)
    return model


# ---------------------------------------------------------------------------
# Phase 4: Parity Check, Dev Calibration, Holdout Eval & Report Generation
# ---------------------------------------------------------------------------


def load_nbest_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open_maybe_gz(path, "rt") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def score_nbest_rows_torch(
    model,
    rows: Sequence[dict[str, Any]],
    char2id: dict[str, int],
    max_seq_len: int = 64,
    top_k: int = 8,
    batch_size: int = 256,
) -> dict[tuple[str, str, bool], tuple[float, float]]:
    """Score all unique `(committed_prefix, cand_text, include_eos)` in FP32 with QAT weights."""
    import torch  # type: ignore[import-not-found]

    device = next(model.parameters()).device
    model.eval()
    prev_qat = model.qat_enabled
    model.qat_enabled = True

    uniq: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str, bool]] = set()
    for r in rows:
        comm = r.get("committed_prefix", "") or ""
        for c in r.get("candidates", [])[:top_k]:
            k = (comm, c["text"], not bool(c.get("has_incomplete_tail", False)))
            if k not in seen:
                seen.add(k)
                uniq.append(k)

    framed = []
    for k in uniq:
        seq, clen, tlen = frame_sequence(k[0], k[1], char2id, max_seq_len=max_seq_len, include_eos=k[2])
        framed.append((len(seq), k, seq, clen, tlen))
    framed.sort(key=lambda x: x[0])

    out: dict[tuple[str, str, bool], tuple[float, float]] = {}
    with torch.inference_mode():
        for i in range(0, len(framed), batch_size):
            batch = framed[i : i + batch_size]
            max_l = max(x[0] for x in batch)
            if max_l < 2:
                for _, k, _, _, _ in batch:
                    out[k] = (0.0, 0.0)
                continue
            bsz = len(batch)
            ids = torch.full((bsz, max_l), PAD_ID, dtype=torch.long, device=device)
            for r_i, (slen, _, seq, _, _) in enumerate(batch):
                ids[r_i, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
            # Run in FP32 so scores match exported TGRNN01 int8->fp32 dequant to <1e-5!
            step_lps = model.forward_snlm_targets(ids[:, :-1], ids[:, 1:]).cpu().tolist()
            for r_i, (slen, k, seq, clen, tlen) in enumerate(batch):
                if tlen == 0 or slen < 2:
                    out[k] = (0.0, 0.0)
                    continue
                lps = step_lps[r_i][clen - 1 : slen - 1]
                if k[2] and seq[-1] == EOS_ID and len(lps) > 0:
                    out[k] = (float(sum(lps[:-1])), float(lps[-1]))
                else:
                    out[k] = (float(sum(lps)), 0.0)

    model.qat_enabled = prev_qat
    return out


def verify_numpy_torch_parity(
    model,
    tgrnn_path: str | Path,
    vocab: Sequence[str],
    test_cases: Sequence[tuple[str, str, bool]],
    tol: float = 1e-4,
) -> float:
    """Verify pure-NumPy TGRNN01 reader matches PyTorch QAT FP32 within `< tol`."""
    import torch  # type: ignore[import-not-found]

    reader = NumpyTgrnn01Reader(tgrnn_path)
    char2id = build_char2id(vocab)
    device = next(model.parameters()).device
    model.eval()
    model.qat_enabled = True

    max_diff = 0.0
    with torch.inference_mode():
        for hist, text, inc_eos in test_cases:
            np_text_ll, np_eos_lp, np_cand_ll = reader.score_sequence(hist, text, include_eos=inc_eos)
            seq, clen, tlen = frame_sequence(hist, text, char2id, max_seq_len=reader.cfg.max_seq_len, include_eos=inc_eos)
            if tlen == 0 or len(seq) < 2:
                pt_text_ll, pt_eos_lp, pt_cand_ll = 0.0, 0.0, 0.0
            else:
                ids = torch.tensor([seq], dtype=torch.long, device=device)
                step_lps = model.forward_snlm_targets(ids[:, :-1], ids[:, 1:])[0].cpu().tolist()
                sl = step_lps[clen - 1 : len(seq) - 1]
                pt_cand_ll = float(sum(sl))
                if inc_eos and seq[-1] == EOS_ID and sl:
                    pt_eos_lp = float(sl[-1])
                    pt_text_ll = float(sum(sl[:-1]))
                else:
                    pt_eos_lp = 0.0
                    pt_text_ll = pt_cand_ll
            diff = max(abs(np_text_ll - pt_text_ll), abs(np_eos_lp - pt_eos_lp), abs(np_cand_ll - pt_cand_ll))
            max_diff = max(max_diff, diff)

    print(
        f"[Parity] Checked {len(test_cases)} sequences: max_abs_diff={max_diff:.2e} (tol={tol:.1e})",
        flush=True,
    )
    assert max_diff < tol, f"Parity check FAILED: max_abs_diff={max_diff} >= {tol}"
    return max_diff


def _extract_expected_alts(expected_field: Any) -> list[str]:
    out: list[str] = []
    if isinstance(expected_field, (list, tuple)):
        items = expected_field
    else:
        items = [expected_field]
    for item in items:
        for alt in str(item).split("|"):
            a = strip_spaces(alt)
            if a:
                out.append(a)
    return out


def _matches_expected(text: str, expected_field: Any) -> bool:
    t = strip_spaces(text)
    return t in _extract_expected_alts(expected_field)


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
    fusion_mode: str = "rust_additive",
    symmetry_guard: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage-1 vs Tiger-Micro-4L reranking matching `crates/tiger-core/src/decoder.rs`."""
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

        # Match decoder.rs: if top-0 has IncompleteTail or <2 eligible candidates, skip rerank
        top0_inc = bool(pool[0].get("has_incomplete_tail", False))
        eligible = [0] + [i for i in range(1, len(pool)) if not bool(pool[i].get("has_incomplete_tail", False))]

        if top0_inc or len(eligible) < 2 or alpha == 0.0:
            best_idx = 0
        else:
            best_idx = 0
            best_score = -1e30
            for idx in eligible:
                c = pool[idx]
                # decoder.rs always scores eligible candidates with include_eos=True
                key = (comm, c["text"], True)
                if key not in scores_map:
                    key = (comm, c["text"], not bool(c.get("has_incomplete_tail", False)))
                text_ll, eos_lp = scores_map[key]
                cand_ll = text_ll + eos_lp
                if fusion_mode == "rust_additive":
                    # Exact crates/tiger-core/src/decoder.rs line 3153:
                    # f = unique_hyps[idx].score + alpha * cand_ll + eos_w * eos_lp
                    sc = float(c["total_score"]) + alpha * cand_ll + eos_w * eos_lp
                elif fusion_mode == "convex":
                    nn_eff = text_ll + eos_w * eos_lp
                    sc = float(c["channel_score"]) + (1.0 - alpha) * float(c["lm_score"]) + alpha * nn_eff
                else:
                    sc = float(c["total_score"]) + alpha * (text_ll + eos_w * eos_lp)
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
        # decoder.rs line 3100: gate_tau > 0.0 && (s0 - s1) >= gate_tau -> skip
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
    fusion_mode: str = "rust_additive",
) -> tuple[float, float, float, dict[str, Any]]:
    """Grid-search `(alpha, eos_w)` strictly on dev, then pick `gate_tau` in [1.8, 2.5]."""
    if fusion_mode == "rust_additive":
        alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 0.90, 1.10, 1.40]
        eos_ws = [-0.20, -0.10, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    else:
        alphas = [0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90]
        eos_ws = [0.0, 0.25, 0.50, 0.75, 1.00]
    best = None
    for a in alphas:
        for ew in eos_ws:
            ev = evaluate_split(dev_rows, scores_map, alpha=a, eos_w=ew, gate_tau=0.0, top_k=top_k, fusion_mode=fusion_mode)
            # Maximize accuracy, break ties by fewer regressions (hurt), then moderate alpha
            key = (ev["rerank_at_k_hits"], -ev["hurt"], -abs(a - 0.35), -abs(ew))
            if best is None or key > best[0]:
                best = (key, a, ew, ev)
    assert best is not None
    _, best_a, best_ew, best_ev = best

    # Sweep margin gate tau focusing on [1.5, 3.0] with preference for ~75-85% skip rate
    taus = [1.0, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 4.0, 0.0]
    curve = []
    chosen_tau = 2.2
    best_tau_score = (-1e9, -1e9)
    for tau in taus:
        ev = evaluate_split(dev_rows, scores_map, alpha=best_a, eos_w=best_ew, gate_tau=tau, top_k=top_k, fusion_mode=fusion_mode)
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
        if 1.8 <= tau <= 2.5:
            # Prefer highest accuracy with low regressions and high skip rate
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
    """Evaluate cached Teacher Ensemble ceiling on a split for apples-to-apples comparison."""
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


def run_phase4_eval_and_export(
    model,
    cfg: TigerMicroConfig,
    vocab: Sequence[str],
    bundle_tar_path: str | Path,
    teacher_ensemble_cache: str | Path,
    out_tgrnn_path: str | Path,
    out_report_path: str | Path,
    fusion_mode: str = "rust_additive",
) -> dict[str, Any]:
    """Export TGRNN01, verify NumPy parity, calibrate on chime_dev, evaluate blind holdouts."""
    # 1. Export initial TGRNN01
    tensors = model.export_tensors()
    nbytes = write_tgrnn01_from_arrays(out_tgrnn_path, cfg, vocab, tensors)
    print(f"[Phase 4] Exported {out_tgrnn_path} ({nbytes:,} bytes = {nbytes/1e6:.2f} MB)", flush=True)

    # 2. Verify < 1e-4 parity between pure-NumPy TGRNN01 reader & PyTorch QAT FP32 on 32 diverse sequences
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
    max_diff = verify_numpy_torch_parity(model, out_tgrnn_path, vocab, parity_cases, tol=1e-4)

    # 3. Extract 8 splits from tiger_nbest_colab_bundle.tar.gz
    extract_dir = Path(out_tgrnn_path).parent / "_nbest_eval_splits"
    extract_dir.mkdir(parents=True, exist_ok=True)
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
        sp = extract_dir / f"{name}.jsonl.gz"
        if sp.exists():
            rows = load_nbest_rows(sp)
            splits[name] = rows
            all_rows.extend(rows)

    char2id = build_char2id(vocab)
    t0 = time.perf_counter()
    all_scores = score_nbest_rows_torch(model, all_rows, char2id, cfg.max_seq_len, cfg.top_k_rerank, batch_size=256)
    print(f"[Phase 4] Scored {len(all_scores)} unique eval sequences in {time.perf_counter()-t0:.2f}s", flush=True)

    # 4. Calibrate strictly on chime_dev_*
    alpha_3g, eos_w_3g, gate_tau_3g, cal_3g = calibrate_on_dev(
        splits["chime_dev_3g_std"], all_scores, top_k=cfg.top_k_rerank, fusion_mode=fusion_mode
    )
    alpha_5g, eos_w_5g, gate_tau_5g, cal_5g = calibrate_on_dev(
        splits["chime_dev_5g_2code"], all_scores, top_k=cfg.top_k_rerank, fusion_mode=fusion_mode
    )
    print(
        f"[Phase 4] Calibrated 3g: alpha={alpha_3g}, eos_w={eos_w_3g}, gate_tau={gate_tau_3g}",
        flush=True,
    )
    print(
        f"[Phase 4] Calibrated 5g: alpha={alpha_5g}, eos_w={eos_w_5g}, gate_tau={gate_tau_5g}",
        flush=True,
    )

    # 5. Patch calibrated header into TGRNN01 and re-verify header & parity
    patch_tgrnn01_calibration(
        out_tgrnn_path, alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g
    )
    cfg_check, *_ = parse_tgrnn01_header(Path(out_tgrnn_path).read_bytes())
    assert abs(cfg_check.alpha_3g - alpha_3g) < 1e-6
    assert abs(cfg_check.gate_tau_5g - gate_tau_5g) < 1e-6

    # 6. Evaluate all splits (frozen dev params on blind holdouts!)
    teacher_params = {
        "3g_std": (0.60, 0.85, 0.0),
        "3g_2code": (0.60, 2.00, 3.5),
        "5g_2code": (0.90, 1.50, 4.0),
    }
    report_splits: dict[str, Any] = {}
    for name, rows in splits.items():
        is_5g = "_5g_" in name
        a, ew, tau = (alpha_5g, eos_w_5g, gate_tau_5g) if is_5g else (alpha_3g, eos_w_3g, gate_tau_3g)
        ev = evaluate_split(rows, all_scores, alpha=a, eos_w=ew, gate_tau=tau, top_k=cfg.top_k_rerank, fusion_mode=fusion_mode)
        t_key = "5g_2code" if is_5g else ("3g_2code" if "2code" in name else "3g_std")
        ta, tb, tg = teacher_params[t_key]
        t_ev = evaluate_teacher_baseline(rows, teacher_ensemble_cache, top_k=cfg.top_k_rerank, alpha=ta, beta=tb, gamma=tg)
        if t_ev:
            ev.update(t_ev)
        report_splits[name] = ev
        print(
            f"[Report] {name:24s} | Stage1={ev['cur_at_1']*100:6.2f}% | "
            f"Micro4L={ev['rerank_at_k']*100:6.2f}% | Gated={ev['gated_at_k']*100:6.2f}% "
            f"(skip={ev['skipped_pct']:5.1f}%) | Teacher={(ev.get('teacher_rerank_at_k', 0)*100):6.2f}% | "
            f"Hit@8={ev['hit_at_k']*100:6.2f}%",
            flush=True,
        )

    report = {
        "model": "Tiger-Micro-4L",
        "format": "TGRNN01",
        "fusion_mode": fusion_mode,
        "tgrnn_bytes": nbytes,
        "numpy_torch_max_abs_diff": max_diff,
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
            "dev_3g_curve": cal_3g["tau_curve"],
            "dev_5g_curve": cal_5g["tau_curve"],
        },
        "splits": report_splits,
    }
    rep_p = Path(out_report_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Phase 4] Wrote report -> {rep_p}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Fast Offline Self-Test (< 2s locally; full NumPy+Torch parity when present)
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    t0 = time.perf_counter()
    # 1. Exact tokenization & framing tests
    vocab = list(SPECIAL_TOKENS) + list("今天天气真不错我是好人的一在了不") + [chr(0x4E00 + i) for i in range(42)]
    vocab = list(dict.fromkeys(vocab))[:64]
    char2id = build_char2id(vocab)

    toks = tokenize_text("今天 Python_3.12-rc1 价格 99.5 元!  \u3000", char2id)
    assert toks == [char2id["今"], char2id["天"], EN_ID, UNK_ID, UNK_ID, NUM_ID, UNK_ID, UNK_ID], f"Bad toks: {toks}"

    seq, clen, tlen = frame_sequence("", "今天", char2id, max_seq_len=16, include_eos=True)
    assert seq == [BOS_ID, char2id["今"], char2id["天"], EOS_ID] and clen == 1 and tlen == 3

    seq2, clen2, tlen2 = frame_sequence("今天天气真不错", "我是", char2id, max_seq_len=16, include_eos=False)
    assert seq2[0] == BOS_ID and clen2 == 8 and tlen2 == 2 and EOS_ID not in seq2

    # History >= 16 drops BOS and keeps last 16
    seq3, clen3, tlen3 = frame_sequence("今" * 20, "天", char2id, max_seq_len=64, include_eos=True)
    assert clen3 == 16 and seq3[0] == char2id["今"] and seq3[-1] == EOS_ID

    # Overflow trims ctx down to 1 before truncating tgt
    seq4, clen4, tlen4 = frame_sequence("今" * 10, "天" * 12, char2id, max_seq_len=12, include_eos=True)
    assert len(seq4) == 12 and clen4 == 1 and tlen4 == 11

    # 2. Tiny TGRNN01 binary write + header + alignment + patch test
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

        # Test calibration patching
        patch_tgrnn01_calibration(p, 0.62, 0.45, 2.15, 0.48, 0.55, 1.95)
        patched_cfg, *_ = parse_tgrnn01_header(p.read_bytes())
        assert abs(patched_cfg.alpha_3g - 0.62) < 1e-6
        assert abs(patched_cfg.gate_tau_5g - 1.95) < 1e-6

        # If numpy + torch are installed (e.g. on Colab), verify full PyTorch QAT <-> NumPy parity!
        try:
            import numpy as np  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]

            torch.manual_seed(0)
            model = build_torch_model(tiny_cfg)
            model.qat_enabled = True
            p2 = Path(td) / "tiny_torch.tgrnn"
            write_tgrnn01_from_arrays(p2, tiny_cfg, vocab, model.export_tensors())
            diff = verify_numpy_torch_parity(
                model,
                p2,
                vocab,
                [("", "今天天气真不错", True), ("今天", "天气真不错", False), ("", "Rust 1.85", True)],
                tol=1e-4,
            )
            print(f"[Self-Test] Full PyTorch QAT <-> NumPy parity PASS (max_abs_diff={diff:.2e})")
        except ImportError:
            print("[Self-Test] Pure-Python binary/tokenization/framing checks PASS (numpy/torch absent locally)")

    # 3. Verify real vocab builder if data/zh_lm.tsv exists locally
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
    parser = argparse.ArgumentParser(description="Tiger-Micro-4L Colab GPU Trainer & TGRNN01 Exporter")
    parser.add_argument("--self-test", action="store_true", help="Run fast offline self-test (<2s)")
    parser.add_argument(
        "--phase",
        choices=["all", "score_teacher", "pretrain", "qat", "eval_export"],
        default="all",
    )
    parser.add_argument("--work-dir", default="/content")
    parser.add_argument("--teacher", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--teacher-bs", type=int, default=64)
    parser.add_argument("--max-k-distill", type=int, default=8)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--pretrain-rows", type=int, default=1_600_000)
    parser.add_argument("--pretrain-steps", type=int, default=5000)
    parser.add_argument("--qat-steps", type=int, default=3000)
    parser.add_argument("--fusion-mode", choices=["rust_additive", "convex", "additive"], default="rust_additive")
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
    distill_std = wd / "distill_hufu_3g_std.jsonl.gz"
    distill_2c = wd / "distill_hufu_3g_2code.jsonl.gz"
    bundle_tar = wd / "tiger_nbest_colab_bundle.tar.gz"
    teacher_ens = wd / "scores_ensemble_top2_q14_q35.json.gz"

    vocab_path = ckpt_dir / "vocab_8192.json"
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    else:
        vocab = build_vocab(zh_lm, tigress_dict, cfg.vocab_size)
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"[Setup] Vocab ready ({len(vocab)} tokens)", flush=True)

    teacher_cache = ckpt_dir / "scores_hufu_qwen35.json.gz"
    pretrain_npy = ckpt_dir / "pretrain_tokens.npy"
    clean_sents = ckpt_dir / "clean_sents.txt.gz"
    pretrain_ckpt = ckpt_dir / "tiger_micro_4l_pretrain.pt"
    qat_ckpt = ckpt_dir / "tiger_micro_4l_qat.pt"
    out_tgrnn = wd / "tiger-micro-4l.tgrnn"
    out_report = wd / "track2_micro4l_report.json"

    if args.phase in ("all", "score_teacher"):
        run_phase1_score_teacher(
            [distill_std, distill_2c],
            teacher_cache,
            teacher_id=args.teacher,
            batch_size=args.teacher_bs,
            max_k_distill=args.max_k_distill,
            probe_only=args.probe_only,
        )

    model = None
    if args.phase in ("all", "pretrain"):
        build_pretrain_dataset(
            vocab,
            blocklist,
            pretrain_npy,
            clean_sents,
            target_rows=args.pretrain_rows,
        )
        model = run_phase2_pretrain(
            cfg,
            pretrain_npy,
            pretrain_ckpt,
            steps=args.pretrain_steps,
        )

    if args.phase in ("all", "qat"):
        import torch  # type: ignore[import-not-found]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            model = build_torch_model(cfg).to(device)
            sd = torch.load(pretrain_ckpt, map_location=device)["state_dict"]
            model.load_state_dict(sd)
        with open_maybe_gz(teacher_cache, "rt") as f:
            t_scores = json.load(f)["scores"]
        # Extract chime_dev_3g_std for validation monitoring only
        dev_3g = ckpt_dir / "chime_dev_3g_std.jsonl.gz"
        if not dev_3g.exists() and bundle_tar.exists():
            with tarfile.open(bundle_tar, "r:gz") as tf:
                for m in tf.getmembers():
                    if Path(m.name).name == "chime_dev_3g_std.jsonl.gz":
                        dev_3g.write_bytes(tf.extractfile(m).read())
                        break
        model = run_phase3_qat_distill(
            model,
            cfg,
            vocab,
            pretrain_npy,
            clean_sents,
            [distill_std, distill_2c],
            t_scores,
            tigress_dict,
            zh_lm,
            dev_3g,
            qat_ckpt,
            steps=args.qat_steps,
        )

    if args.phase in ("all", "eval_export"):
        import torch  # type: ignore[import-not-found]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            model = build_torch_model(cfg).to(device)
            sd = torch.load(qat_ckpt, map_location=device)["state_dict"]
            model.load_state_dict(sd)
        run_phase4_eval_and_export(
            model,
            cfg,
            vocab,
            bundle_tar,
            teacher_ens,
            out_tgrnn,
            out_report,
            fusion_mode=args.fusion_mode,
        )


if __name__ == "__main__":
    main()
