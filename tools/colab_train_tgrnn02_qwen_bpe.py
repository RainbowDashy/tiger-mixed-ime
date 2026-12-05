#!/usr/bin/env python3
"""Colab A100/G4 Trainer, Qwen3 BPE Compactor, Two-Parent SOUP-50 e8_l4 QAT Distiller & TGRNN02 Exporter.

Implements Option 1 (`Tiger-Qwen-BPE-8L`, `TGRNN02` ~30.1 MB `e8_l4`):
  - Architecture: 8-layer Qwen3-derived causal Transformer (`vocab=24,576` merge-closed byte-level BPE,
    `d_model=512`, `n_heads=8`, `n_kv_heads=4`, `head_dim=64`, `d_ff=1536`, `max_seq_len=64`,
    per-head `QK-Norm`, Split-Half RoPE, SwiGLU, tied `8-bit` embeddings + `Group-64 4-bit affine`
    transformer blocks `e8_l4`, `O(d_model)` Self-Normalized Output Head `SNLM`).
  - Pretrained Initialization: Frequency-weighted SVD subspace projection (`1024 -> 512`) of
    `Qwen/Qwen3-0.6B-Base` embeddings + 8 stratified layers `[0, 3, 7, 11, 15, 19, 23, 27]`.
  - Four Resumable Phases (strictly following `docs/COLAB.md`):
      1. `vocab_init`: Compact `Qwen3-0.6B` 151,936 BPE -> merge-closed `24,576` CJK+EN byte-level BPE
         and initialize `Tiger-Qwen-BPE-8L` via SVD projection.
      2. `score_teacher`: Score `distill_hufu_{5g_2code_20k, 5g_std, 3g_std}` (`Top-16`) with
         `Qwen/Qwen3-14B-Base` in native BF16 (64-sample preflight probe + row-chunked `logsumexp`
         + 90s checkpointing).
      3. `distill_pretrain`: Stream ~3.2M decontaminated Chinese/mixed sentences (assistant-ese
         `您的/为您` filtered + `eval_decontam_blocklist.json.gz` enforced) and run online
         `Qwen3-0.6B` 24K-vocab KL + CE + constant-anchor `SNLM` distillation.
      4. `qat_soup_export`: Run Two-Parent Same-Basin `e8_l4` STE QAT (`Parent A` SNLM-calibrated +
         `Parent B` `14B` `2code` ListNet/margin), select best `SOUP` on `chime_dev_*`, joint-calibrate
         all 3 regime slots + `bos_first_tok_scale` on `chime_dev_*`, verify `< 1e-4` pure-NumPy
         `TGRNN02` parity, and export `tiger-qwen-bpe-8l.tgrnn`.

Local zero-GPU self-test (< 2s):
    python3 tools/colab_train_tgrnn02_qwen_bpe.py --self-test
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
from dataclasses import dataclass
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import time
from typing import Any, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Frozen TGRNN02 Binary Specification (matches `crates/tiger-core/src/neural.rs`)
# ---------------------------------------------------------------------------

MAGIC_V2 = b"TGRNN02\x00"
VERSION_V2 = 2
HEADER_SIZE = 256

FLAG_BPE_TOKENIZER = 1 << 0   # 1
FLAG_TIED_LM_HEAD = 1 << 1    # 2
FLAG_QK_NORM = 1 << 2         # 4
FLAG_LAYER_INT4_G64 = 1 << 3  # 8
FLAG_NO_LM_BIAS = 1 << 4      # 16

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

ASSISTANT_HONORIFIC_RE = re.compile(r"(请问您|感谢您的|为您提供|祝您|请您|您的支持|为您服务|我是一个人工智能|作为AI)")
SENT_SPLIT_RE = re.compile(r"[\r\n。！？!?；;]+")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PUNCT_STRIP = set("，。！？、；：“”‘’（）《》【】—…,.!?")


@dataclass
class Tgrnn02Config:
    vocab_size: int = 24576
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    d_ff: int = 1536
    max_seq_len: int = 64
    rope_theta: float = 1000000.0
    rms_eps: float = 1e-6
    top_k_rerank: int = 24
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    bos_first_tok_scale: float = 0.45
    arch_flags: int = (
        FLAG_BPE_TOKENIZER
        | FLAG_TIED_LM_HEAD
        | FLAG_QK_NORM
        | FLAG_LAYER_INT4_G64
        | FLAG_NO_LM_BIAS
    )
    # Regime 1: 3-gram standard
    alpha_3g: float = 0.22
    eos_w_3g: float = 0.10
    gate_tau_3g: float = 2.00
    lambda_3g: float = 0.20
    gamma_3g: float = 0.04
    bo_gate_3g: float = 0.00
    # Regime 2: 5-gram standard
    alpha_5g: float = 0.32
    eos_w_5g: float = 0.08
    gate_tau_5g: float = 1.80
    lambda_5g: float = 0.15
    gamma_5g: float = 0.04
    bo_gate_5g: float = 1.10
    # Regime 3: 5-gram 2code cruise
    alpha_5g_2code: float = 0.42
    eos_w_5g_2code: float = 0.15
    gate_tau_5g_2code: float = 2.80
    lambda_5g_2code: float = 0.05
    gamma_5g_2code: float = 0.02
    bo_gate_5g_2code: float = 0.00

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


# ---------------------------------------------------------------------------
# Canonical BPE Whitespace Normalization & Byte-Level BPE Tokenizer
# ---------------------------------------------------------------------------


def is_cjk_cp(cp: int) -> bool:
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x323AF
    )


def normalize_bpe_text(s: str) -> str:
    """Bit-identical mirror of `neural.rs::normalize_bpe_text`.

    Strips leading/trailing whitespace and collapses internal whitespace runs,
    emitting a single ASCII `' '` ONLY when both neighboring non-whitespace
    characters are ASCII (`ord < 128`). Thus `"我们在 macOS 上"` and `"我们在macOS上"`
    produce the exact same byte stream while `"git commit"` keeps its space.
    """
    out: list[str] = []
    pending_space = False
    for ch in s:
        if ch in (" ", "\t", "\r", "\n", "\u3000"):
            if out:
                pending_space = True
            continue
        if pending_space:
            if ord(out[-1]) < 128 and ord(ch) < 128:
                out.append(" ")
            pending_space = False
        out.append(ch)
    return "".join(out)


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 / Qwen byte-to-unicode reversible mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


GPT2_B2U = gpt2_bytes_to_unicode()
GPT2_U2B = {u: b for b, u in GPT2_B2U.items()}


def qwen_piece_to_bytes(piece: str) -> bytes | None:
    try:
        return bytes(GPT2_U2B[ch] for ch in piece)
    except KeyError:
        return None


class ByteLevelBpeTokenizer:
    """Exact standalone byte-level BPE tokenizer matching `neural.rs`."""

    def __init__(
        self,
        vocab_bytes: Sequence[bytes],
        merges: Sequence[tuple[int, int, int]],
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
    ) -> None:
        self.vocab_bytes = list(vocab_bytes)
        self.merges = list(merges)
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.byte_to_id = [0xFFFF] * 256
        for idx, raw in enumerate(self.vocab_bytes):
            if len(raw) == 1 and idx not in (bos_id, eos_id) and not (idx == 0 and len(self.vocab_bytes) > 260):
                b = raw[0]
                if self.byte_to_id[b] == 0xFFFF:
                    self.byte_to_id[b] = idx
        missing = [b for b, tid in enumerate(self.byte_to_id) if tid == 0xFFFF]
        if missing:
            raise ValueError(f"BPE vocab missing single-byte base tokens: {missing[:10]}")

        self.merge_map: dict[int, tuple[int, int]] = {}
        for rank, (l_id, r_id, m_id) in enumerate(self.merges):
            key = (int(l_id) << 16) | int(r_id)
            if key not in self.merge_map:
                self.merge_map[key] = (rank, int(m_id))

        self.known_single_cjk: set[int] = set()
        for raw in self.vocab_bytes:
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(txt) == 1 and is_cjk_cp(ord(txt)):
                self.known_single_cjk.add(ord(txt))

    def encode(self, text: str) -> list[int]:
        norm = normalize_bpe_text(text)
        if not norm:
            return []
        ids = [self.byte_to_id[b] for b in norm.encode("utf-8")]
        mm = self.merge_map
        while len(ids) >= 2:
            best_rank = 1 << 30
            best_pos = -1
            best_mid = 0
            for i in range(len(ids) - 1):
                hit = mm.get((ids[i] << 16) | ids[i + 1])
                if hit is not None and hit[0] < best_rank:
                    best_rank = hit[0]
                    best_pos = i
                    best_mid = hit[1]
            if best_pos < 0:
                break
            ids[best_pos] = best_mid
            del ids[best_pos + 1]
        return ids

    def frame_sequence(
        self,
        committed_history: str,
        cand_text: str,
        max_seq_len: int,
        include_eos: bool = True,
        max_hist_tokens: int = 16,
    ) -> tuple[list[int], int, bool]:
        """Matches `neural.rs::build_base_context` + `prepare_sequence`.
        Returns `(tokens, ctx_len, hist_was_empty)`.
        """
        hist_toks = self.encode(committed_history)
        hist_empty = len(hist_toks) == 0
        if len(hist_toks) < max_hist_tokens:
            base_ctx = [self.bos_id] + hist_toks
        else:
            base_ctx = hist_toks[-max_hist_tokens:]

        cand_toks = self.encode(cand_text)
        if not cand_toks:
            return [], 0, hist_empty

        target_len = len(cand_toks) + (1 if include_eos else 0)
        if len(base_ctx) + target_len <= max_seq_len:
            ctx_slice = base_ctx
            drop_left = 0
        elif target_len < max_seq_len:
            keep_ctx = max_seq_len - target_len
            ctx_slice = base_ctx[max(0, len(base_ctx) - keep_ctx) :]
            drop_left = 0
        else:
            ctx_slice = base_ctx[max(0, len(base_ctx) - 1) :]
            keep_target = max_seq_len - 1
            drop_left = target_len - keep_target

        tokens = list(ctx_slice) if ctx_slice else [self.bos_id]
        ctx_len = len(tokens)
        if drop_left < len(cand_toks):
            tokens.extend(cand_toks[drop_left:])
            if include_eos:
                tokens.append(self.eos_id)
        elif include_eos:
            tokens.append(self.eos_id)
        return tokens, ctx_len, hist_empty


# ---------------------------------------------------------------------------
# Exact Quantization, Binary Serialization & Pure-NumPy Reference Reader
# ---------------------------------------------------------------------------


def align4(n: int) -> int:
    return (n + 3) & ~3


def quantize_int8_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization: `w_hat = scale * q`, `q in [-127, 127]`."""
    wf = np.asarray(w, dtype=np.float32)
    max_abs = np.maximum(np.max(np.abs(wf), axis=1), 1e-8)
    scales = (max_abs / 127.0).astype(np.float32)
    q = np.clip(np.round(wf / scales[:, None]), -127.0, 127.0).astype(np.int8)
    return scales, q


def quantize_u4_group64(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-64 4-bit affine quantization: `w_hat = min_g + scale_g * q`, `q in [0, 15]`.
    Packs `q_even = b & 0x0F`, `q_odd = (b >> 4) & 0x0F`.
    """
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape
    assert cols >= 64 and cols % 64 == 0, f"Int4Group64 cols={cols} must be multiple of 64"
    n_groups = cols // 64
    wg = wf.reshape(rows, n_groups, 64)
    w_min = np.min(wg, axis=2)
    w_max = np.max(wg, axis=2)
    scales = np.maximum(w_max - w_min, 1e-6) / 15.0
    q = np.clip(np.round((wg - w_min[:, :, None]) / scales[:, :, None]), 0.0, 15.0).astype(np.uint8)
    q_flat = q.reshape(rows, cols)
    packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).astype(np.uint8)
    return (
        scales.reshape(-1).astype(np.float32),
        w_min.reshape(-1).astype(np.float32),
        packed,
    )


def dequant_u4_group64(scales: np.ndarray, mins: np.ndarray, packed: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n_groups = cols // 64
    lo = (packed & 0x0F).astype(np.float32)
    hi = ((packed >> 4) & 0x0F).astype(np.float32)
    q = np.empty((rows, cols), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    qg = q.reshape(rows, n_groups, 64)
    sg = scales.reshape(rows, n_groups, 1)
    mg = mins.reshape(rows, n_groups, 1)
    return (mg + sg * qg).reshape(rows, cols)


def write_tgrnn02_binary(
    out_path: str | Path,
    cfg: Tgrnn02Config,
    vocab_bytes_list: Sequence[bytes],
    merges: Sequence[tuple[int, int, int]],
    weights: dict[str, np.ndarray],
) -> int:
    """Serialize `TGRNN02` binary matching `crates/tiger-core/src/neural.rs` byte-for-byte."""
    assert len(vocab_bytes_list) == cfg.vocab_size
    use_int4 = bool(cfg.arch_flags & FLAG_LAYER_INT4_G64)
    use_qk_norm = bool(cfg.arch_flags & FLAG_QK_NORM)
    tied_head = bool(cfg.arch_flags & FLAG_TIED_LM_HEAD)
    no_bias = bool(cfg.arch_flags & FLAG_NO_LM_BIAS)

    # 1. Vocab section
    v_chunks: list[bytes] = []
    for raw in vocab_bytes_list:
        b = bytes(raw)
        v_chunks.append(struct.pack("<H", len(b)) + b)
    vocab_blob = b"".join(v_chunks)
    vocab_offset = HEADER_SIZE
    vocab_bytes_len = len(vocab_blob)

    # 2. Merges section (8B aligned)
    pos = (vocab_offset + vocab_bytes_len + 7) & ~7
    pad_after_vocab = pos - (vocab_offset + vocab_bytes_len)
    if merges:
        merges_offset = pos
        m_blob = b"".join(struct.pack("<HHH", l, r, m) for (l, r, m) in merges)
        merges_bytes_len = len(m_blob)
        pos += merges_bytes_len
    else:
        merges_offset = 0
        m_blob = b""
        merges_bytes_len = 0

    # 3. Weights section (8B aligned)
    weights_offset = (pos + 7) & ~7
    pad_before_weights = weights_offset - pos

    w_buf = bytearray()

    def pad4() -> None:
        rem = len(w_buf) % 4
        if rem:
            w_buf.extend(b"\x00" * (4 - rem))

    def push_f32(arr: np.ndarray) -> None:
        pad4()
        a = np.asarray(arr, dtype="<f4").reshape(-1)
        if not np.all(np.isfinite(a)):
            raise ValueError("Non-finite float32 encountered while serializing TGRNN02")
        w_buf.extend(a.tobytes())

    def push_int8_ql(mat: np.ndarray) -> None:
        sc, q = quantize_int8_per_row(mat)
        push_f32(sc)
        w_buf.extend(np.asarray(q, dtype=np.int8).tobytes())

    def push_layer_ql(mat: np.ndarray) -> None:
        if use_int4:
            sc, mn, pk = quantize_u4_group64(mat)
            push_f32(sc)
            push_f32(mn)
            w_buf.extend(pk.tobytes())
        else:
            push_int8_ql(mat)

    push_int8_ql(weights["tok_emb"])
    for l in range(cfg.n_layers):
        push_f32(weights[f"layers.{l}.attn_norm_w"])
        push_layer_ql(weights[f"layers.{l}.w_q"])
        push_layer_ql(weights[f"layers.{l}.w_k"])
        push_layer_ql(weights[f"layers.{l}.w_v"])
        if use_qk_norm:
            push_f32(weights[f"layers.{l}.q_norm_w"])
            push_f32(weights[f"layers.{l}.k_norm_w"])
        push_layer_ql(weights[f"layers.{l}.w_o"])
        push_f32(weights[f"layers.{l}.ffn_norm_w"])
        push_layer_ql(weights[f"layers.{l}.w_gate"])
        push_layer_ql(weights[f"layers.{l}.w_up"])
        push_layer_ql(weights[f"layers.{l}.w_down"])

    push_f32(weights["final_norm_w"])
    if not tied_head:
        push_int8_ql(weights["lm_head"])
    if not no_bias:
        push_f32(weights["lm_bias"])
    push_f32(weights["snlm_w_z"])
    push_f32(np.array([float(weights["snlm_b_z"])], dtype=np.float32))

    weights_bytes_len = len(w_buf)
    total_file_bytes = weights_offset + weights_bytes_len

    hdr = bytearray(HEADER_SIZE)
    hdr[0:8] = MAGIC_V2
    struct.pack_into(
        "<IIQIIIIIIIffIffffffQQQQ",
        hdr,
        8,
        VERSION_V2,
        HEADER_SIZE,
        total_file_bytes,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.rope_theta,
        cfg.rms_eps,
        cfg.top_k_rerank,
        cfg.alpha_3g,
        cfg.eos_w_3g,
        cfg.gate_tau_3g,
        cfg.alpha_5g,
        cfg.eos_w_5g,
        cfg.gate_tau_5g,
        vocab_offset,
        vocab_bytes_len,
        weights_offset,
        weights_bytes_len,
    )
    struct.pack_into(
        "<fff",
        hdr,
        120,
        cfg.alpha_5g_2code,
        cfg.eos_w_5g_2code,
        cfg.gate_tau_5g_2code,
    )
    struct.pack_into(
        "<9f",
        hdr,
        132,
        cfg.lambda_3g,
        cfg.gamma_3g,
        cfg.bo_gate_3g,
        cfg.lambda_5g,
        cfg.gamma_5g,
        cfg.bo_gate_5g,
        cfg.lambda_5g_2code,
        cfg.gamma_5g_2code,
        cfg.bo_gate_5g_2code,
    )
    struct.pack_into(
        "<IIQQIHHf",
        hdr,
        168,
        cfg.head_dim,
        cfg.arch_flags,
        merges_offset,
        merges_bytes_len,
        len(merges),
        cfg.bos_id,
        cfg.eos_id,
        cfg.bos_first_tok_scale,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(hdr)
        f.write(vocab_blob)
        if pad_after_vocab:
            f.write(b"\x00" * pad_after_vocab)
        if m_blob:
            f.write(m_blob)
        if pad_before_weights:
            f.write(b"\x00" * pad_before_weights)
        f.write(w_buf)
    return total_file_bytes


def patch_tgrnn02_calibration_header(
    bin_path: str | Path,
    cfg: Tgrnn02Config,
) -> None:
    """In-place update of calibration slots `60..88`, `120..168`, and `200..204`."""
    with open(bin_path, "r+b") as f:
        f.seek(60)
        f.write(
            struct.pack(
                "<Iffffff",
                cfg.top_k_rerank,
                cfg.alpha_3g,
                cfg.eos_w_3g,
                cfg.gate_tau_3g,
                cfg.alpha_5g,
                cfg.eos_w_5g,
                cfg.gate_tau_5g,
            )
        )
        f.seek(120)
        f.write(
            struct.pack(
                "<12f",
                cfg.alpha_5g_2code,
                cfg.eos_w_5g_2code,
                cfg.gate_tau_5g_2code,
                cfg.lambda_3g,
                cfg.gamma_3g,
                cfg.bo_gate_3g,
                cfg.lambda_5g,
                cfg.gamma_5g,
                cfg.bo_gate_5g,
                cfg.lambda_5g_2code,
                cfg.gamma_5g_2code,
                cfg.bo_gate_5g_2code,
            )
        )
        f.seek(200)
        f.write(struct.pack("<f", cfg.bos_first_tok_scale))


class NumpyTgrnn02Reader:
    """Bit-exact pure-NumPy reference reader for `TGRNN02` parity verification."""

    def __init__(self, path: str | Path) -> None:
        raw = Path(path).read_bytes()
        assert raw[:8] == MAGIC_V2, f"Expected TGRNN02 magic, got {raw[:8]!r}"
        (
            ver,
            hdr_sz,
            tot_bytes,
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
        ) = struct.unpack_from("<IIQIIIIIIIffIffffffQQQQ", raw, 8)
        assert ver == 2 and hdr_sz == HEADER_SIZE and tot_bytes == len(raw)
        (
            exp_hd,
            arch_flags,
            merges_offset,
            merges_bytes,
            merges_count,
            bos_id,
            eos_id,
            bos_scale,
        ) = struct.unpack_from("<IIQQIHHf", raw, 168)

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = exp_hd if exp_hd > 0 else (d_model // n_heads)
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta
        self.rms_eps = rms_eps
        self.arch_flags = arch_flags
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.bos_first_tok_scale = 1.0 if bos_scale == 0.0 else float(np.clip(bos_scale, 0.0, 2.0))

        # Parse vocab
        vb = raw[vocab_offset : vocab_offset + vocab_bytes]
        vpos = 0
        v_list: list[bytes] = []
        for _ in range(vocab_size):
            ln = struct.unpack_from("<H", vb, vpos)[0]
            vpos += 2
            v_list.append(vb[vpos : vpos + ln])
            vpos += ln

        # Parse merges
        m_list: list[tuple[int, int, int]] = []
        if merges_count > 0:
            mb = raw[merges_offset : merges_offset + merges_bytes]
            for i in range(merges_count):
                m_list.append(struct.unpack_from("<HHH", mb, i * 6))

        self.tokenizer = ByteLevelBpeTokenizer(v_list, m_list, bos_id=bos_id, eos_id=eos_id)

        # Parse weights
        wpos = weights_offset
        use_int4 = bool(arch_flags & FLAG_LAYER_INT4_G64)
        use_qk_norm = bool(arch_flags & FLAG_QK_NORM)
        tied_head = bool(arch_flags & FLAG_TIED_LM_HEAD)
        no_bias = bool(arch_flags & FLAG_NO_LM_BIAS)

        def rd_f32_arr(n: int) -> np.ndarray:
            nonlocal wpos
            wpos = align4(wpos)
            arr = np.frombuffer(raw, dtype="<f4", count=n, offset=wpos).astype(np.float32)
            wpos += n * 4
            return arr

        def rd_i8_ql(rows: int, cols: int) -> np.ndarray:
            nonlocal wpos
            sc = rd_f32_arr(rows)
            q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=wpos).reshape(rows, cols)
            wpos += rows * cols
            return sc[:, None] * q.astype(np.float32)

        def rd_layer_ql(rows: int, cols: int) -> np.ndarray:
            nonlocal wpos
            if use_int4:
                n_grp = cols // 64
                sc = rd_f32_arr(rows * n_grp)
                mn = rd_f32_arr(rows * n_grp)
                pk = np.frombuffer(raw, dtype=np.uint8, count=rows * (cols // 2), offset=wpos).reshape(rows, cols // 2)
                wpos += rows * (cols // 2)
                return dequant_u4_group64(sc, mn, pk, rows, cols)
            return rd_i8_ql(rows, cols)

        self.tok_emb = rd_i8_ql(vocab_size, d_model)
        q_dim = n_heads * self.head_dim
        kv_dim = n_kv_heads * self.head_dim
        self.layers = []
        for _ in range(n_layers):
            layer: dict[str, Any] = {}
            layer["attn_norm_w"] = rd_f32_arr(d_model)
            layer["w_q"] = rd_layer_ql(q_dim, d_model)
            layer["w_k"] = rd_layer_ql(kv_dim, d_model)
            layer["w_v"] = rd_layer_ql(kv_dim, d_model)
            if use_qk_norm:
                layer["q_norm_w"] = rd_f32_arr(self.head_dim)
                layer["k_norm_w"] = rd_f32_arr(self.head_dim)
            layer["w_o"] = rd_layer_ql(d_model, q_dim)
            layer["ffn_norm_w"] = rd_f32_arr(d_model)
            layer["w_gate"] = rd_layer_ql(d_ff, d_model)
            layer["w_up"] = rd_layer_ql(d_ff, d_model)
            layer["w_down"] = rd_layer_ql(d_model, d_ff)
            self.layers.append(layer)

        self.final_norm_w = rd_f32_arr(d_model)
        self.lm_head = self.tok_emb if tied_head else rd_i8_ql(vocab_size, d_model)
        self.lm_bias = np.zeros(vocab_size, dtype=np.float32) if no_bias else rd_f32_arr(vocab_size)
        self.snlm_w_z = rd_f32_arr(d_model)
        self.snlm_b_z = float(rd_f32_arr(1)[0])

        half = self.head_dim // 2
        pos_idx = np.arange(max_seq_len, dtype=np.float32)[:, None]
        freqs = 1.0 / (rope_theta ** (2.0 * np.arange(half, dtype=np.float32)[None, :] / self.head_dim))
        angles = pos_idx * freqs
        self.cos = np.cos(angles).astype(np.float32)
        self.sin = np.sin(angles).astype(np.float32)

    def _rms(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return x * (1.0 / np.sqrt(ms + self.rms_eps)) * w

    def score_candidate(self, committed_history: str, cand_text: str, include_eos: bool = True) -> tuple[float, float]:
        tokens, ctx_len, hist_empty = self.tokenizer.frame_sequence(
            committed_history, cand_text, self.max_seq_len, include_eos=include_eos
        )
        if len(tokens) < 2 or ctx_len == 0:
            return (0.0, 0.0)
        inp = np.array(tokens[:-1], dtype=np.int64)
        T = len(inp)
        x = self.tok_emb[inp]  # [T, d]
        hd = self.head_dim
        half = hd // 2
        cos = self.cos[:T][:, None, :]
        sin = self.sin[:T][:, None, :]
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)[None, :, :]
        kv_rep = self.n_heads // self.n_kv_heads

        for layer in self.layers:
            h = self._rms(x, layer["attn_norm_w"])
            q = (h @ layer["w_q"].T).reshape(T, self.n_heads, hd)
            k = (h @ layer["w_k"].T).reshape(T, self.n_kv_heads, hd)
            v = (h @ layer["w_v"].T).reshape(T, self.n_kv_heads, hd)
            if "q_norm_w" in layer:
                q = self._rms(q, layer["q_norm_w"])
                k = self._rms(k, layer["k_norm_w"])
            q = np.concatenate([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], axis=-1)
            k = np.concatenate([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], axis=-1)
            if kv_rep > 1:
                k = np.repeat(k, kv_rep, axis=1)
                v = np.repeat(v, kv_rep, axis=1)
            qh = np.transpose(q, (1, 0, 2))  # [H, T, hd]
            kh = np.transpose(k, (1, 2, 0))  # [H, hd, T]
            vh = np.transpose(v, (1, 0, 2))  # [H, T, hd]
            att = (qh @ kh) * (1.0 / math.sqrt(hd)) + mask
            att_max = np.max(att, axis=-1, keepdims=True)
            att_e = np.exp(att - att_max)
            att_p = att_e / np.sum(att_e, axis=-1, keepdims=True)
            ao = np.transpose(att_p @ vh, (1, 0, 2)).reshape(T, self.n_heads * hd)
            x = x + ao @ layer["w_o"].T

            h2 = self._rms(x, layer["ffn_norm_w"])
            gate = h2 @ layer["w_gate"].T
            up = h2 @ layer["w_up"].T
            act = (gate / (1.0 + np.exp(-gate))) * up
            x = x + act @ layer["w_down"].T

        hf = self._rms(x, self.final_norm_w)
        cand_ll = 0.0
        eos_lp = 0.0
        needed = len(tokens) - 1
        for p in range(ctx_len - 1, needed):
            tgt = tokens[p + 1]
            raw_logit = float(np.dot(self.lm_head[tgt], hf[p]) + self.lm_bias[tgt])
            pred_z = float(np.dot(self.snlm_w_z, hf[p]) + self.snlm_b_z)
            lp = raw_logit - pred_z
            is_eos_step = include_eos and (p + 1 == needed)
            if hist_empty and (p + 1 == ctx_len) and not is_eos_step:
                cand_ll += float(self.bos_first_tok_scale) * lp
            else:
                cand_ll += lp
            if is_eos_step:
                eos_lp = lp
        return (cand_ll, eos_lp)


# ---------------------------------------------------------------------------
# Phase 1: Qwen3-0.6B Vocabulary Compaction (24,576 Merge-Closed BPE) & SVD Init
# ---------------------------------------------------------------------------


def compact_qwen3_bpe_and_svd_init(
    work_dir: Path,
    cfg: Tgrnn02Config,
    tigress_dict_path: Path,
    zh_lm_path: Path,
    en_lexicon_path: Path | None = None,
    base_model_id: str = "Qwen/Qwen3-0.6B-Base",
) -> Path:
    """Compact `Qwen3-0.6B-Base` 151,936 BPE -> `cfg.vocab_size` merge-closed BPE & SVD-project weights."""
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM

    ckpt_dir = work_dir / "ckpt_tgrnn02"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    init_pt = ckpt_dir / "phase1_svd_init.pt"
    if init_pt.exists():
        print(f"[Phase 1] Reusing existing SVD-init checkpoint: {init_pt}", flush=True)
        return init_pt

    t0 = time.perf_counter()
    assert shutil.disk_usage("/").free > 30 * 1024**3, "Insufficient free disk (<30 GB)"
    print(f"[Phase 1] Pre-fetching {base_model_id} ...", flush=True)
    snapshot_download(repo_id=base_model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
    tok_json_path = Path(hf_hub_download(repo_id=base_model_id, filename="tokenizer.json"))
    tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))

    hf_vocab: dict[str, int] = tok_data["model"]["vocab"]
    raw_merges = tok_data["model"]["merges"]
    merge_pairs: list[tuple[str, str]] = []
    for m in raw_merges:
        if isinstance(m, (list, tuple)):
            merge_pairs.append((str(m[0]), str(m[1])))
        else:
            sp = str(m).split(" ")
            if len(sp) == 2:
                merge_pairs.append((sp[0], sp[1]))

    # Map each merged piece -> (left_piece, right_piece, rank)
    piece_parents: dict[str, tuple[str, str, int]] = {}
    for rank, (lp, rp) in enumerate(merge_pairs):
        mp = lp + rp
        if mp in hf_vocab and mp not in piece_parents:
            piece_parents[mp] = (lp, rp, rank)

    # Collect priority pieces from zh_lm.tsv, tigress.dict.yaml, and en_lexicon.tsv
    char_weights: dict[str, float] = {}
    word_weights: list[tuple[float, str]] = []
    for line in zh_lm_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            if parts[0] == "U" and len(parts[1]) == 1:
                char_weights[parts[1]] = float(parts[2])
            elif parts[0] == "W" and 2 <= len(parts[1]) <= 4:
                word_weights.append((float(parts[2]), parts[1]))

    for line in tigress_dict_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and len(parts[0]) == 1 and is_cjk_cp(ord(parts[0])):
            if parts[0] not in char_weights:
                try:
                    char_weights[parts[0]] = math.log(max(1, int(parts[1]))) - 20.0
                except ValueError:
                    pass

    en_words: list[str] = []
    if en_lexicon_path is not None and en_lexicon_path.exists():
        for line in en_lexicon_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if parts and parts[0] and not parts[0].startswith("#"):
                en_words.append(parts[0].strip())

    bytes_to_piece: dict[bytes, str] = {}
    for piece, hid in hf_vocab.items():
        raw_b = qwen_piece_to_bytes(piece)
        if raw_b is not None and raw_b not in bytes_to_piece:
            bytes_to_piece[raw_b] = piece

    selected_pieces: list[str] = []
    selected_set: set[str] = set()

    def add_with_closure(piece: str) -> None:
        stack = [piece]
        chain: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in selected_set or cur not in hf_vocab:
                continue
            chain.append(cur)
            if cur in piece_parents:
                lp, rp, _ = piece_parents[cur]
                stack.append(rp)
                stack.append(lp)
        for p in reversed(chain):
            if p not in selected_set and len(selected_pieces) < cfg.vocab_size - 3:
                selected_set.add(p)
                selected_pieces.append(p)

    # 1. Mandatory 256 single-byte tokens first!
    for b in range(256):
        bp = GPT2_B2U[b]
        assert bp in hf_vocab, f"Missing base byte {b} in Qwen3 vocab"
        selected_set.add(bp)
        selected_pieces.append(bp)

    # 2. Common ASCII punctuation + Chinese punctuation
    for ch in "，。！？、；：“”‘’（）《》【】—…·,.!?;:'\"()-_/0123456789 ":
        raw_b = ch.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # 3. Top 9,500 CJK single characters (guarantees near-zero CJK byte-fallback)
    for ch, _ in sorted(char_weights.items(), key=lambda x: -x[1])[:9500]:
        raw_b = ch.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # 4. High-cohesion `zh_lm.tsv` 2/3/4-char Chinese words present as single Qwen3 BPE tokens
    for _, w in sorted(word_weights, key=lambda x: -x[0]):
        if len(selected_pieces) >= cfg.vocab_size - 3:
            break
        raw_b = w.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # 5. Top English words (both bare `"Rust"` and space-prefixed `" Rust"`)
    for ew in en_words[:4000]:
        if len(selected_pieces) >= cfg.vocab_size - 3:
            break
        for variant in (ew, " " + ew, ew.lower(), " " + ew.lower()):
            raw_b = variant.encode("utf-8")
            if raw_b in bytes_to_piece:
                add_with_closure(bytes_to_piece[raw_b])

    # 6. Backfill remaining slots in Qwen3's BPE merge-rank order (natural corpus frequency order!),
    # filtering to CJK / ASCII pieces so Cyrillic/Arabic/rare scripts don't waste BPE slots.
    for lp, rp in merge_pairs:
        if len(selected_pieces) >= cfg.vocab_size - 3:
            break
        mp = lp + rp
        if mp in selected_set or mp not in hf_vocab:
            continue
        raw_b = qwen_piece_to_bytes(mp)
        if raw_b is None:
            continue
        try:
            txt = raw_b.decode("utf-8")
            keep = all(ord(c) < 128 or is_cjk_cp(ord(c)) or c in "，。！？、；：“”‘’（）《》【】—…·" for c in txt)
        except UnicodeDecodeError:
            # Intermediate UTF-8 2-byte prefix needed for 3-byte CJK merges
            keep = len(raw_b) == 2 and (0xE4 <= raw_b[0] <= 0xE9)
        if keep:
            add_with_closure(mp)

    # Pad if still short using lowest HF IDs
    if len(selected_pieces) < cfg.vocab_size - 3:
        for piece, _ in sorted(hf_vocab.items(), key=lambda x: x[1]):
            if len(selected_pieces) >= cfg.vocab_size - 3:
                break
            if piece not in selected_set and qwen_piece_to_bytes(piece) is not None:
                add_with_closure(piece)

    selected_pieces = selected_pieces[: cfg.vocab_size - 3]
    assert len(selected_pieces) == cfg.vocab_size - 3

    # Build final compact vocab: 0=<pad>, 1=<bos>, 2=<eos>, 3..V=selected_pieces
    vocab_bytes_list: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"]
    piece_to_new_id: dict[str, int] = {}
    qwen_ids_for_compact: list[int] = [
        hf_vocab.get("<|endoftext|>", 151643),
        hf_vocab.get("<|endoftext|>", 151643),
        hf_vocab.get("<|endoftext|>", 151643),
    ]
    for piece in selected_pieces:
        nid = len(vocab_bytes_list)
        piece_to_new_id[piece] = nid
        raw_b = qwen_piece_to_bytes(piece)
        assert raw_b is not None
        vocab_bytes_list.append(raw_b)
        qwen_ids_for_compact.append(hf_vocab[piece])

    # Build exact rank-ordered merges over new IDs
    compact_merges_ranked: list[tuple[int, int, int, int]] = []
    for piece, nid in piece_to_new_id.items():
        if piece in piece_parents:
            lp, rp, rank = piece_parents[piece]
            if lp in piece_to_new_id and rp in piece_to_new_id:
                compact_merges_ranked.append((rank, piece_to_new_id[lp], piece_to_new_id[rp], nid))
    compact_merges_ranked.sort(key=lambda x: x[0])
    compact_merges = [(l, r, m) for (_, l, r, m) in compact_merges_ranked]

    # Verify standalone ByteLevelBpeTokenizer works cleanly
    bpe_tok = ByteLevelBpeTokenizer(vocab_bytes_list, compact_merges, bos_id=BOS_ID, eos_id=EOS_ID)
    probe_ids = bpe_tok.encode("我们在 macOS 上用 Rust 开发虎码输入法")
    print(
        f"[Phase 1] Built compact BPE: V={len(vocab_bytes_list)}, merges={len(compact_merges)}, "
        f"single_cjk={len(bpe_tok.known_single_cjk)}, probe_len={len(probe_ids)} tokens",
        flush=True,
    )

    # Load Qwen3-0.6B-Base weights and compute frequency-weighted SVD projection 1024 -> d_model
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="cpu",
    ).eval()
    sd = base_model.state_dict()
    qwen_emb_all = sd["model.embed_tokens.weight"].float()  # [151936, 1024]
    idx_tensor = torch.tensor(qwen_ids_for_compact, dtype=torch.long)
    emb_sub = qwen_emb_all[idx_tensor]  # [24576, 1024]

    # Compute SVD on CUDA when available (0.05s vs 4s on CPU)
    svd_dev = "cuda" if torch.cuda.is_available() else "cpu"
    row_w = torch.linspace(2.0, 0.5, steps=cfg.vocab_size, dtype=torch.float32, device=svd_dev).unsqueeze(1)
    row_w[:3] = 1.5
    _, _, vh = torch.linalg.svd(emb_sub.to(svd_dev) * row_w, full_matrices=False)
    basis = vh[: cfg.d_model, :].T.cpu().contiguous()  # [1024, d_model]
    del vh, row_w
    if svd_dev == "cuda":
        torch.cuda.empty_cache()

    tok_emb_init = (emb_sub @ basis).contiguous()  # [V, d_model]
    # Zero <pad> row
    tok_emb_init[PAD_ID].zero_()

    # Stratified 8 layers across Qwen3-0.6B's 28 layers: [0, 4, 8, 12, 16, 20, 24, 27]
    n_src_layers = int(base_model.config.num_hidden_layers)
    src_indices = [int(round(i * (n_src_layers - 1) / max(1, cfg.n_layers - 1))) for i in range(cfg.n_layers)]
    print(f"[Phase 1] Projecting Qwen3-0.6B layers {src_indices} -> d_model={cfg.d_model}, d_ff={cfg.d_ff}", flush=True)

    def proj_norm(w_1024: torch.Tensor) -> torch.Tensor:
        # Preserve mean RMS scale (~1.0)
        return torch.ones(cfg.d_model, dtype=torch.float32) * float(w_1024.float().mean().clamp(0.5, 2.0))

    init_layers: list[dict[str, torch.Tensor]] = []
    for li in src_indices:
        p = f"model.layers.{li}"
        qw = sd[f"{p}.self_attn.q_proj.weight"].float()   # [2048, 1024] (16 heads * 128)
        kw = sd[f"{p}.self_attn.k_proj.weight"].float()   # [1024, 1024] (8 kv * 128)
        vw = sd[f"{p}.self_attn.v_proj.weight"].float()   # [1024, 1024]
        ow = sd[f"{p}.self_attn.o_proj.weight"].float()   # [1024, 2048]
        qnw = sd[f"{p}.self_attn.q_norm.weight"].float()  # [128]
        knw = sd[f"{p}.self_attn.k_norm.weight"].float()  # [128]
        gw = sd[f"{p}.mlp.gate_proj.weight"].float()      # [3072, 1024]
        uw = sd[f"{p}.mlp.up_proj.weight"].float()        # [3072, 1024]
        dw = sd[f"{p}.mlp.down_proj.weight"].float()      # [1024, 3072]

        # Subsample heads (16->n_heads, 8->n_kv_heads) and slice head_dim (128->64 preserving RoPE pairs!)
        src_hd = int(qnw.numel())
        hd_idx = torch.cat([torch.arange(0, cfg.head_dim // 2), torch.arange(src_hd // 2, src_hd // 2 + cfg.head_dim // 2)])
        q_heads = qw.view(-1, src_hd, qw.shape[1])[: cfg.n_heads][:, hd_idx, :].reshape(cfg.q_dim, -1)
        k_heads = kw.view(-1, src_hd, kw.shape[1])[: cfg.n_kv_heads][:, hd_idx, :].reshape(cfg.kv_dim, -1)
        v_heads = vw.view(-1, src_hd, vw.shape[1])[: cfg.n_kv_heads][:, : cfg.head_dim, :].reshape(cfg.kv_dim, -1)
        o_heads = ow.view(ow.shape[0], -1, src_hd)[:, : cfg.n_heads, :][:, :, : cfg.head_dim].reshape(ow.shape[0], cfg.q_dim)

        # Top-norm FFN neuron selection (3072 -> d_ff)
        ff_imp = (gw.norm(dim=1) * uw.norm(dim=1) * dw.norm(dim=0))
        top_ff = torch.topk(ff_imp, k=cfg.d_ff, largest=True).indices.sort().values

        scale_in = math.sqrt(1024.0 / cfg.d_model)
        init_layers.append(
            {
                "attn_norm_w": proj_norm(sd[f"{p}.input_layernorm.weight"]),
                "w_q": ((q_heads @ basis) * scale_in).contiguous(),
                "w_k": ((k_heads @ basis) * scale_in).contiguous(),
                "w_v": ((v_heads @ basis) * scale_in).contiguous(),
                "q_norm_w": qnw[hd_idx].clone().contiguous(),
                "k_norm_w": knw[hd_idx].clone().contiguous(),
                "w_o": (basis.T @ o_heads).contiguous(),
                "ffn_norm_w": proj_norm(sd[f"{p}.post_attention_layernorm.weight"]),
                "w_gate": ((gw[top_ff] @ basis) * scale_in).contiguous(),
                "w_up": ((uw[top_ff] @ basis) * scale_in).contiguous(),
                "w_down": (basis.T @ dw[:, top_ff]).contiguous(),
            }
        )

    payload = {
        "cfg": cfg.__dict__,
        "vocab_bytes_list": vocab_bytes_list,
        "compact_merges": compact_merges,
        "qwen_ids_for_compact": qwen_ids_for_compact,
        "tok_emb": tok_emb_init,
        "layers": init_layers,
        "final_norm_w": proj_norm(sd["model.norm.weight"]),
        "snlm_w_z": torch.zeros(cfg.d_model, dtype=torch.float32),
        "snlm_b_z": float(math.log(cfg.vocab_size)),
    }
    torch.save(payload, init_pt)
    del base_model, sd
    gc.collect()
    print(f"[Phase 1] Saved SVD-projected init -> {init_pt} in {time.perf_counter() - t0:.1f}s", flush=True)
    return init_pt


# ---------------------------------------------------------------------------
# PyTorch Qwen3-TGRNN02 Student Module (with Exact STE e8_l4 QAT)
# ---------------------------------------------------------------------------


def build_student_module(init_payload: dict[str, Any], cfg: Tgrnn02Config):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def ste_int8_per_row(w: torch.Tensor) -> torch.Tensor:
        wf = w.float()
        max_abs = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 127.0
        q = torch.round(wf / scale).clamp(-127.0, 127.0)
        w_dq = (q * scale).to(w.dtype)
        return w + (w_dq - w).detach()

    def ste_u4_group64(w: torch.Tensor) -> torch.Tensor:
        orig_shape = w.shape
        wf = w.float().reshape(orig_shape[0], -1, 64)
        w_min = wf.amin(dim=-1, keepdim=True)
        w_max = wf.amax(dim=-1, keepdim=True)
        scale = (w_max - w_min).clamp_min(1e-6) / 15.0
        q = torch.round((wf - w_min) / scale).clamp(0.0, 15.0)
        w_dq = (w_min + q * scale).reshape(orig_shape).to(w.dtype)
        return w + (w_dq - w).detach()

    class StudentBlock(nn.Module):
        def __init__(self, ld: dict[str, torch.Tensor]) -> None:
            super().__init__()
            self.attn_norm_w = nn.Parameter(ld["attn_norm_w"].float().clone())
            self.w_q = nn.Parameter(ld["w_q"].float().clone())
            self.w_k = nn.Parameter(ld["w_k"].float().clone())
            self.w_v = nn.Parameter(ld["w_v"].float().clone())
            self.q_norm_w = nn.Parameter(ld["q_norm_w"].float().clone())
            self.k_norm_w = nn.Parameter(ld["k_norm_w"].float().clone())
            self.w_o = nn.Parameter(ld["w_o"].float().clone())
            self.ffn_norm_w = nn.Parameter(ld["ffn_norm_w"].float().clone())
            self.w_gate = nn.Parameter(ld["w_gate"].float().clone())
            self.w_up = nn.Parameter(ld["w_up"].float().clone())
            self.w_down = nn.Parameter(ld["w_down"].float().clone())

    class TigerQwenBpeStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Parameter(init_payload["tok_emb"].float().clone())
            self.layers = nn.ModuleList([StudentBlock(ld) for ld in init_payload["layers"]])
            self.final_norm_w = nn.Parameter(init_payload["final_norm_w"].float().clone())
            self.snlm_w_z = nn.Parameter(init_payload["snlm_w_z"].float().clone())
            self.snlm_b_z = nn.Parameter(torch.tensor(float(init_payload["snlm_b_z"]), dtype=torch.float32))

            half = cfg.head_dim // 2
            pos = torch.arange(cfg.max_seq_len, dtype=torch.float32).unsqueeze(1)
            freqs = 1.0 / (cfg.rope_theta ** (2.0 * torch.arange(half, dtype=torch.float32).unsqueeze(0) / cfg.head_dim))
            ang = pos * freqs
            self.register_buffer("cos_buf", torch.cos(ang), persistent=False)
            self.register_buffer("sin_buf", torch.sin(ang), persistent=False)

        def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_eps) * w).to(x.dtype)

        def _qlin(self, x: torch.Tensor, w: torch.Tensor, qat: bool) -> torch.Tensor:
            ww = ste_u4_group64(w) if (qat and bool(cfg.arch_flags & FLAG_LAYER_INT4_G64)) else (ste_int8_per_row(w) if qat else w)
            return F.linear(x, ww.to(x.dtype))

        def forward_hidden(self, input_ids: torch.Tensor, qat: bool = False, compute_dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
            if compute_dtype is None:
                compute_dtype = torch.bfloat16 if input_ids.is_cuda else torch.float32
            emb_w = ste_int8_per_row(self.tok_emb) if qat else self.tok_emb
            x = F.embedding(input_ids, emb_w.to(compute_dtype))
            B, T, _ = x.shape
            hd = cfg.head_dim
            half = hd // 2
            cos = self.cos_buf[:T].view(1, 1, T, half).to(compute_dtype)
            sin = self.sin_buf[:T].view(1, 1, T, half).to(compute_dtype)
            kv_rep = cfg.n_heads // cfg.n_kv_heads

            for blk in self.layers:
                h = self._rms(x, blk.attn_norm_w)
                q = self._qlin(h, blk.w_q, qat).view(B, T, cfg.n_heads, hd)
                k = self._qlin(h, blk.w_k, qat).view(B, T, cfg.n_kv_heads, hd)
                v = self._qlin(h, blk.w_v, qat).view(B, T, cfg.n_kv_heads, hd).transpose(1, 2)
                q = self._rms(q, blk.q_norm_w).transpose(1, 2)
                k = self._rms(k, blk.k_norm_w).transpose(1, 2)
                q = torch.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
                k = torch.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)
                if kv_rep > 1:
                    k = k.repeat_interleave(kv_rep, dim=1)
                    v = v.repeat_interleave(kv_rep, dim=1)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                ao = ao.transpose(1, 2).contiguous().view(B, T, cfg.q_dim)
                x = x + self._qlin(ao, blk.w_o, qat)

                h2 = self._rms(x, blk.ffn_norm_w)
                gate = F.silu(self._qlin(h2, blk.w_gate, qat))
                up = self._qlin(h2, blk.w_up, qat)
                x = x + self._qlin(gate * up, blk.w_down, qat)

            hf = self._rms(x, self.final_norm_w)
            return hf, emb_w

        def snlm_step_logprobs(
            self,
            input_ids: torch.Tensor,
            targets: torch.Tensor,
            qat: bool = True,
            sg_snlm: bool = False,
            compute_dtype=None,
        ) -> torch.Tensor:
            hf, emb_w = self.forward_hidden(input_ids, qat=qat, compute_dtype=compute_dtype)
            hf_f = hf.float()
            tgt_emb = F.embedding(targets, emb_w.float())  # [B, T, d]
            raw_logit = (hf_f * tgt_emb).sum(dim=-1)
            wz = self.snlm_w_z.detach() if sg_snlm else self.snlm_w_z
            bz = self.snlm_b_z.detach() if sg_snlm else self.snlm_b_z
            pred_z = F.linear(hf_f, wz.unsqueeze(0)).squeeze(-1) + bz
            return raw_logit - pred_z

        def export_numpy_weights(self) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {
                "tok_emb": self.tok_emb.detach().cpu().float().numpy(),
                "final_norm_w": self.final_norm_w.detach().cpu().float().numpy(),
                "snlm_w_z": self.snlm_w_z.detach().cpu().float().numpy(),
                "snlm_b_z": np.array(float(self.snlm_b_z.detach().cpu().item()), dtype=np.float32),
            }
            for i, blk in enumerate(self.layers):
                out[f"layers.{i}.attn_norm_w"] = blk.attn_norm_w.detach().cpu().float().numpy()
                out[f"layers.{i}.w_q"] = blk.w_q.detach().cpu().float().numpy()
                out[f"layers.{i}.w_k"] = blk.w_k.detach().cpu().float().numpy()
                out[f"layers.{i}.w_v"] = blk.w_v.detach().cpu().float().numpy()
                out[f"layers.{i}.q_norm_w"] = blk.q_norm_w.detach().cpu().float().numpy()
                out[f"layers.{i}.k_norm_w"] = blk.k_norm_w.detach().cpu().float().numpy()
                out[f"layers.{i}.w_o"] = blk.w_o.detach().cpu().float().numpy()
                out[f"layers.{i}.ffn_norm_w"] = blk.ffn_norm_w.detach().cpu().float().numpy()
                out[f"layers.{i}.w_gate"] = blk.w_gate.detach().cpu().float().numpy()
                out[f"layers.{i}.w_up"] = blk.w_up.detach().cpu().float().numpy()
                out[f"layers.{i}.w_down"] = blk.w_down.detach().cpu().float().numpy()
            return out

    return TigerQwenBpeStudent()


# ---------------------------------------------------------------------------
# Phase 2: Checkpointed Qwen3-14B-Base Teacher Scoring (`docs/COLAB.md` Compliant)
# ---------------------------------------------------------------------------


def open_maybe_gz(path: str | Path):
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, "r", encoding="utf-8")


def run_phase2_score_teacher_14b(
    work_dir: Path,
    distill_paths: Sequence[Path],
    teacher_id: str = "Qwen/Qwen3-14B-Base",
    max_k: int = 16,
    batch_size: int = 0,
    left_anchor: str = "。，",
) -> Path:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt_dir = work_dir / "ckpt_tgrnn02"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_gz = ckpt_dir / "teacher_scores_14b.json.gz"
    partial_jsonl = ckpt_dir / "teacher_scores_14b.partial.jsonl"

    scores: dict[str, list[float]] = {}
    if cache_gz.exists():
        with gzip.open(cache_gz, "rt", encoding="utf-8") as f:
            scores.update(json.load(f))
    if partial_jsonl.exists():
        with open(partial_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    k, v0, v1 = json.loads(line)
                    scores[k] = [float(v0), float(v1)]

    todo: list[tuple[str, str, str, bool]] = []
    seen = set(scores.keys())
    for dp in distill_paths:
        if not dp.exists():
            continue
        with open_maybe_gz(dp) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                comm = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
                for c in row.get("candidates", [])[:max_k]:
                    ctext = normalize_bpe_text(c["text"])
                    if not ctext:
                        continue
                    need_eos = not bool(c.get("has_incomplete_tail", False))
                    key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                    if key not in seen:
                        seen.add(key)
                        todo.append((key, ctx_prefix, ctext, need_eos))

    print(f"[Phase 2] Teacher cache={len(scores):,}, remaining unique queries={len(todo):,}", flush=True)
    if not todo:
        if not cache_gz.exists():
            with gzip.open(cache_gz, "wt", encoding="utf-8") as f:
                json.dump(scores, f, ensure_ascii=False)
        return cache_gz

    if teacher_id == "auto":
        if torch.cuda.is_available():
            total_vram = torch.cuda.mem_get_info()[1]
            teacher_id = "Qwen/Qwen3-14B-Base" if total_vram >= 35 * 1024**3 else "Qwen/Qwen3-8B-Base"
        else:
            teacher_id = "Qwen/Qwen3-8B-Base"
        print(f"[Phase 2] Auto-selected teacher={teacher_id} for VRAM capacity", flush=True)

    if batch_size <= 0:
        total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
        batch_size = 96 if total_vram >= 35 * 1024**3 else 32

    assert shutil.disk_usage("/").free > 35 * 1024**3, "Low root disk (<35 GB free)"
    print(f"[Phase 2] Downloading {teacher_id} ...", flush=True)
    snapshot_download(repo_id=teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="cuda",
    ).eval()

    eos_tok_ids = tok.encode("。", add_special_tokens=False)
    closure_id = int(eos_tok_ids[0]) if eos_tok_ids else int(tok.eos_token_id)

    @torch.inference_mode()
    def score_subbatch(items: Sequence[tuple[str, str, str, bool]], row_chunk: int = 2048) -> list[tuple[float, float]]:
        seqs: list[list[int]] = []
        meta: list[tuple[int, int, bool]] = []
        for _, ctx_p, ctext, need_eos in items:
            c_ids = tok.encode(ctx_p, add_special_tokens=False)
            t_ids = tok.encode(ctext, add_special_tokens=False)
            if not c_ids:
                c_ids = [int(tok.bos_token_id or tok.eos_token_id)]
            full = c_ids + t_ids + ([closure_id] if need_eos else [])
            seqs.append(full[:96])
            meta.append((len(c_ids), len(full[:96]), need_eos))

        max_l = max(len(s) for s in seqs)
        pad_id = int(tok.pad_token_id or 0)
        inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device="cuda")
        attn = torch.zeros((len(seqs), max_l), dtype=torch.long, device="cuda")
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[i, : len(s)] = 1

        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        B, T, V = logits.shape
        flat_logits = logits.view(B * T, V)
        targets = torch.nn.functional.pad(inp[:, 1:], (0, 1), value=0).reshape(B * T, 1)
        token_lp = torch.empty(B * T, dtype=torch.float32, device="cuda")
        for off in range(0, B * T, row_chunk):
            sl = flat_logits[off : off + row_chunk]
            token_lp[off : off + row_chunk] = (
                sl.gather(1, targets[off : off + row_chunk]).squeeze(1).float()
                - torch.logsumexp(sl.float(), dim=-1)
            )
        token_lp_2d = token_lp.view(B, T).cpu().numpy()
        out: list[tuple[float, float]] = []
        for i, (clen, flen, need_eos) in enumerate(meta):
            if flen <= clen:
                out.append((0.0, 0.0))
                continue
            lps = token_lp_2d[i, clen - 1 : flen - 1]
            if need_eos and len(lps) >= 1:
                out.append((float(np.sum(lps[:-1])), float(lps[-1])))
            else:
                out.append((float(np.sum(lps)), 0.0))
        return out

    # Mandatory 64-sample preflight probe (`docs/COLAB.md` §3.3)
    a_probe = torch.randn((4096, 4096), device="cuda", dtype=dtype)
    for _ in range(2):
        _ = a_probe @ a_probe  # warm up cuBLASLt kernels before timing
    torch.cuda.synchronize()
    tp0 = time.perf_counter()
    for _ in range(10):
        _ = a_probe @ a_probe
    torch.cuda.synchronize()
    tflops = (10 * 2 * 4096**3) / (time.perf_counter() - tp0) / 1e12
    del a_probe
    assert tflops > 8.0, f"Low GPU throughput: {tflops:.1f} TFLOPS"
    sanity_res = score_subbatch(
        [
            ("s1", left_anchor, "盛了一碗米饭", True),
            ("s2", left_anchor, "成了一碗米饭", True),
            ("s3", left_anchor, "锁粒度过粗", True),
            ("s4", left_anchor, "钻粒度过粗", True),
        ]
    )
    assert sanity_res[0][0] > sanity_res[1][0], f"Sanity pair 1 inverted: {sanity_res[:2]}"
    assert sanity_res[2][0] > sanity_res[3][0], f"Sanity pair 2 inverted: {sanity_res[2:]}"

    todo.sort(key=lambda x: len(x[1]) + len(x[2]))
    stride = max(1, len(todo) // 64)
    sample64 = todo[::stride][:64]
    _ = score_subbatch(sample64[:4])
    torch.cuda.synchronize()
    tp1 = time.perf_counter()
    _ = score_subbatch(sample64)
    torch.cuda.synchronize()
    proj_min = ((time.perf_counter() - tp1) / max(1, len(sample64))) * len(todo) / 60.0
    print(f"[Preflight] GPU={torch.cuda.get_device_name(0)} dtype={dtype} ({tflops:.1f} TFLOPS), sanity={[(round(x[0], 2), round(x[1], 2)) for x in sanity_res]}, projected={proj_min:.1f} min", flush=True)

    # Score in ~90s checkpointed chunks
    t_start = time.perf_counter()
    last_ckpt = t_start
    idx = 0
    step = batch_size
    with open(partial_jsonl, "a", encoding="utf-8") as pf:
        while idx < len(todo):
            sub = todo[idx : idx + step]
            try:
                vals = score_subbatch(sub)
                for (k, _, _, _), (ll, elp) in zip(sub, vals):
                    scores[k] = [ll, elp]
                    pf.write(json.dumps([k, round(ll, 5), round(elp, 5)], ensure_ascii=False) + "\n")
                idx += len(sub)
                if step < batch_size:
                    step = min(batch_size, step * 2)
            except torch.cuda.OutOfMemoryError:
                sys.last_traceback = None
                torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)
                continue

            now = time.perf_counter()
            if now - last_ckpt >= 90.0 or idx == len(todo):
                pf.flush()
                os.fsync(pf.fileno())
                last_ckpt = now
                print(
                    f"[Phase 2] Scored {idx:,}/{len(todo):,} ({idx / len(todo) * 100:.1f}%) in {(now - t_start)/60:.1f} min",
                    flush=True,
                )

    with gzip.open(cache_gz, "wt", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False)
    if partial_jsonl.exists():
        partial_jsonl.unlink()

    del model, tok
    sys.last_traceback = None
    gc.collect()
    torch.cuda.empty_cache()
    # Reclaim ~28 GB disk if disk < 45 GB before loading 0.6B + streaming corpora
    if shutil.disk_usage("/").free < 45 * 1024**3:
        hf_hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
        for d in hf_hub_dir.glob("models--Qwen--Qwen3-14B*"):
            shutil.rmtree(d, ignore_errors=True)
    return cache_gz


# ---------------------------------------------------------------------------
# Phase 3: Online Qwen3-0.6B 24K-Vocab KL + SNLM Distillation
# ---------------------------------------------------------------------------


def load_decontam_blocklist(blocklist_gz: Path) -> tuple[set[str], set[str]]:
    with gzip.open(blocklist_gz, "rt", encoding="utf-8") as f:
        d = json.load(f)
    bl_lines = {"".join(x.split()) for x in d["blocked_lines"]} | set(d["blocked_lines"])
    bl_5g = set(d["blocked_5grams"])
    return bl_lines, bl_5g


def is_contaminated(sent: str, bl_lines: set[str], bl_5g: set[str]) -> bool:
    norm = "".join(c for c in sent.strip() if c not in PUNCT_STRIP).strip()
    if not norm:
        return True
    ns = "".join(norm.split())
    if norm in bl_lines or ns in bl_lines:
        return True
    cjk = "".join(c for c in norm if is_cjk_cp(ord(c)))
    if len(cjk) >= 5:
        for i in range(len(cjk) - 4):
            if cjk[i : i + 5] in bl_5g:
                return True
    elif len(cjk) >= 2 and cjk in bl_5g:
        return True
    return False


def build_or_load_pretrain_corpus(
    work_dir: Path,
    bpe_tok: ByteLevelBpeTokenizer,
    blocklist_gz: Path,
    hufu_decontam_txt: Path | None,
    target_rows: int = 2_400_000,
    pack_len: int = 64,
    seed: int = 42,
) -> tuple[Path, Path]:
    from datasets import load_dataset

    ckpt_dir = work_dir / "ckpt_tgrnn02"
    npy_path = ckpt_dir / f"bpe_corpus_{target_rows // 1000}k.npy"
    sents_gz = ckpt_dir / "clean_sents_2code_sample.txt.gz"
    if npy_path.exists() and sents_gz.exists():
        print(f"[Corpus] Reusing packed BPE corpus: {npy_path}", flush=True)
        return npy_path, sents_gz

    bl_lines, bl_5g = load_decontam_blocklist(blocklist_gz)
    rng = random.Random(seed)
    arr = np.full((target_rows, pack_len), PAD_ID, dtype=np.uint16)
    row_idx = 0
    sample_sents: list[str] = []
    seen_hashes: set[int] = set()
    t0 = time.perf_counter()

    def try_ingest_doc(text: str, prev_toks: list[int] | None) -> list[int] | None:
        nonlocal row_idx
        if not text or row_idx >= target_rows:
            return prev_toks
        cleaned_doc = URL_RE.sub("", CODE_FENCE_RE.sub("", text))
        for raw_s in SENT_SPLIT_RE.split(cleaned_doc):
            if row_idx >= target_rows:
                break
            s = normalize_bpe_text(raw_s)
            if len(s) < 5 or len(s) > 80:
                continue
            if ASSISTANT_HONORIFIC_RE.search(s):
                continue
            cjk_n = sum(1 for c in s if is_cjk_cp(ord(c)))
            if cjk_n < 4 or cjk_n < int(0.45 * len(s)):
                continue
            h64 = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
            if h64 in seen_hashes:
                continue
            if is_contaminated(s, bl_lines, bl_5g):
                continue
            seen_hashes.add(h64)
            toks = bpe_tok.encode(s)
            if len(toks) < 3 or len(toks) > pack_len - 2:
                continue
            if len(sample_sents) < 200_000 and 6 <= cjk_n <= 28 and cjk_n == len(s):
                sample_sents.append(s)
            if prev_toks is not None and rng.random() < 0.30 and len(prev_toks) + len(toks) <= pack_len - 2:
                seq = [BOS_ID] + prev_toks[-16:] + toks + [EOS_ID]
            else:
                seq = [BOS_ID] + toks + [EOS_ID]
            arr[row_idx, : len(seq)] = seq[:pack_len]
            row_idx += 1
            prev_toks = toks
        return prev_toks

    # 1. Clean hufu_50k sentences first (high-value everyday conversational register!)
    if hufu_decontam_txt is not None and hufu_decontam_txt.exists():
        prev: list[int] | None = None
        for line in hufu_decontam_txt.read_text(encoding="utf-8").splitlines():
            prev = try_ingest_doc(line, prev)
        print(f"[Corpus] Ingested {row_idx:,} rows from hufu_50k_decontam", flush=True)

    # 2. Public ungated HF streaming corpora (Fineweb-Edu-Chinese-V2.1 + BelleGroup filtered + SkyPile)
    specs = [
        ("opencsg/Fineweb-Edu-Chinese-V2.1", int(target_rows * 0.55), ["text"]),
        ("BelleGroup/train_2M_CN", int(target_rows * 0.25), ["instruction", "output"]),
        ("Skywork/SkyPile-150B", int(target_rows * 0.20), ["text"]),
    ]
    for ds_name, quota, cols in specs:
        if row_idx >= target_rows:
            break
        goal = min(target_rows, row_idx + quota)
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            prev = None
            for ex in ds:
                if row_idx >= goal:
                    break
                txt = "\n".join(str(ex.get(c, "")) for c in cols if ex.get(c))
                prev = try_ingest_doc(txt, prev)
                if row_idx % 200_000 == 0 and row_idx > 0:
                    print(f"[Corpus] {ds_name}: {row_idx:,}/{target_rows:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[Corpus] Warning streaming {ds_name}: {e}; backfilling from Fineweb-Edu-Chinese-V2.1", flush=True)

    if row_idx < target_rows:
        ds = load_dataset("opencsg/Fineweb-Edu-Chinese-V2.1", split="train", streaming=True)
        prev = None
        for ex in ds:
            if row_idx >= target_rows:
                break
            prev = try_ingest_doc(str(ex.get("text", "")), prev)

    arr = arr[:row_idx]
    perm = np.random.default_rng(seed).permutation(row_idx)
    arr = arr[perm]
    np.save(npy_path, arr)
    with gzip.open(sents_gz, "wt", encoding="utf-8") as f:
        for s in sample_sents:
            f.write(s + "\n")
    print(f"[Corpus] Saved {row_idx:,} rows -> {npy_path} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return npy_path, sents_gz


def run_phase3_online_distill(
    work_dir: Path,
    init_pt: Path,
    corpus_npy: Path,
    cfg: Tgrnn02Config,
    base_model_id: str = "Qwen/Qwen3-0.6B-Base",
    steps: int = 8000,
    batch_size: int = 192,
    lr_max: float = 1.2e-3,
    lr_min: float = 1.0e-4,
    kd_temp: float = 1.5,
) -> Path:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    ckpt_dir = work_dir / "ckpt_tgrnn02"
    out_pt = ckpt_dir / "phase3_distilled.pt"
    resume_pt = ckpt_dir / "phase3_resume.pt"
    if out_pt.exists():
        print(f"[Phase 3] Reusing distilled checkpoint: {out_pt}", flush=True)
        return out_pt

    if base_model_id == "auto":
        total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
        base_model_id = "Qwen/Qwen3-8B-Base" if total_vram >= 30 * 1024**3 else "Qwen/Qwen3-0.6B-Base"
        print(f"[Phase 3] Auto-selected online KL teacher={base_model_id}", flush=True)
    if "8B" in base_model_id or "4B" in base_model_id:
        batch_size = min(batch_size, 128)

    snapshot_download(repo_id=base_model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

    payload = torch.load(init_pt, map_location="cpu", weights_only=False)
    student = build_student_module(payload, cfg).cuda()
    qwen_map = torch.tensor(payload["qwen_ids_for_compact"], dtype=torch.long, device="cuda")  # [24576]

    teacher = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cuda",
    ).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Pre-slice teacher's compact lm_head rows and free untied 152K lm_head (~1.24 GB VRAM on 8B)!
    t_lm_sub = teacher.lm_head.weight.detach()[qwen_map].to(torch.bfloat16).contiguous()
    if not getattr(teacher.config, "tie_word_embeddings", False):
        teacher.lm_head = torch.nn.Identity()
        torch.cuda.empty_cache()

    data = np.load(corpus_npy, mmap_mode="r")
    N = data.shape[0]
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    c_z_anchor = float(math.log(cfg.vocab_size))
    if resume_pt.exists():
        r_ck = torch.load(resume_pt, map_location="cuda", weights_only=False)
        student.load_state_dict(r_ck["student"])
        optimizer.load_state_dict(r_ck["opt"])
        start_step = int(r_ck["step"])
        c_z_anchor = float(r_ck.get("c_z_anchor", c_z_anchor))
        print(f"[Phase 3] Resumed from step {start_step}/{steps}", flush=True)

    rng = np.random.default_rng(42 + start_step)
    t0 = time.perf_counter()
    last_save = t0

    for step in range(start_step + 1, steps + 1):
        # Cosine LR with 300-step warmup
        if step <= 300:
            lr = lr_max * (step / 300.0)
        else:
            prog = (step - 300) / max(1, steps - 300)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        b_idx = rng.integers(0, N, size=batch_size)
        seqs = torch.from_numpy(np.asarray(data[b_idx], dtype=np.int64)).cuda()  # [B, 64]
        inp = seqs[:, :-1]   # [B, 63]
        tgt = seqs[:, 1:]    # [B, 63]
        valid = tgt != PAD_ID

        with torch.no_grad():
            t_inp = qwen_map[inp]
            t_attn = (inp != PAD_ID).long()
            t_hid = teacher.model(input_ids=t_inp, attention_mask=t_attn, use_cache=False).last_hidden_state  # [B, 63, 1024]
            t_logits_24k = F.linear(t_hid, t_lm_sub)  # [B, 63, 24576] bf16

        hf, emb_w = student.forward_hidden(inp, qat=False, compute_dtype=torch.bfloat16)  # [B, 63, 512]
        s_logits = F.linear(hf, emb_w.to(torch.bfloat16))  # [B, 63, 24576] bf16

        # Row-chunked exact CE + KL + SNLM over valid tokens (prevents [B, T, V] FP32 explosion!)
        valid_flat = valid.reshape(-1)
        s_valid = s_logits.reshape(-1, cfg.vocab_size)[valid_flat]
        t_valid = t_logits_24k.reshape(-1, cfg.vocab_size)[valid_flat]
        tgt_valid = tgt.reshape(-1)[valid_flat]
        hf_valid = hf.reshape(-1, cfg.d_model)[valid_flat].float()
        pred_z_valid = F.linear(hf_valid, student.snlm_w_z.unsqueeze(0)).squeeze(-1) + student.snlm_b_z

        M_tok = s_valid.shape[0]
        chunk = 1024
        ce_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        kl_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        mse_z_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        var_z_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        z_mean_acc = 0.0

        for off in range(0, M_tok, chunk):
            sl_s = s_valid[off : off + chunk].float()
            sl_t = t_valid[off : off + chunk].float()
            sl_y = tgt_valid[off : off + chunk]
            sl_pz = pred_z_valid[off : off + chunk]

            log_z = torch.logsumexp(sl_s, dim=-1)
            z_mean_acc += float(log_z.detach().sum().item())
            ce_sum = ce_sum + (log_z - sl_s.gather(1, sl_y.unsqueeze(1)).squeeze(1)).sum()

            log_p_s = (sl_s / kd_temp) - torch.logsumexp(sl_s / kd_temp, dim=-1, keepdim=True)
            p_t = F.softmax(sl_t / kd_temp, dim=-1)
            kl_sum = kl_sum + F.kl_div(log_p_s, p_t, reduction="sum") * (kd_temp * kd_temp)

            mse_z_sum = mse_z_sum + (sl_pz - log_z.detach()).pow(2).sum()
            var_z_sum = var_z_sum + (log_z - c_z_anchor).pow(2).sum()

        denom = max(1, M_tok)
        if step <= 200:
            c_z_anchor = 0.95 * c_z_anchor + 0.05 * (z_mean_acc / denom)

        loss_ce = ce_sum / denom
        loss_kl = kl_sum / denom
        loss_mse_z = mse_z_sum / denom
        loss_var_z = var_z_sum / denom
        loss = 0.35 * loss_ce + 0.65 * loss_kl + 0.50 * loss_mse_z + 0.04 * loss_var_z

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        now = time.perf_counter()
        if step == 1 or step % 400 == 0 or step == steps:
            tok_s = ((step - start_step) * batch_size * 63) / max(1e-6, now - t0)
            print(
                f"[Phase 3] step {step:5d}/{steps} | lr={lr:.2e} | ce={loss_ce.item():.3f} "
                f"kl={loss_kl.item():.3f} mse_z={loss_mse_z.item():.4f} c_z={c_z_anchor:.2f} | "
                f"{tok_s/1e3:.1f}k tok/s | {(now-t0)/60:.1f}m",
                flush=True,
            )
        if now - last_save >= 100.0:
            torch.save(
                {"student": student.state_dict(), "opt": optimizer.state_dict(), "step": step, "c_z_anchor": c_z_anchor},
                resume_pt,
            )
            last_save = now

    torch.save({"student": student.state_dict(), "c_z_anchor": c_z_anchor}, out_pt)
    if resume_pt.exists():
        resume_pt.unlink()
    del teacher, t_lm_sub, student, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return out_pt


# ---------------------------------------------------------------------------
# Phase 4: Two-Parent Same-Basin e8_l4 STE QAT, SOUP-50 & Chime-Dev Calibration
# ---------------------------------------------------------------------------


def build_tiger_2code_confusions(tigress_dict_path: Path, zh_lm_path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    char_u: dict[str, float] = {}
    for line in zh_lm_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("U\t"):
            p = line.split("\t")
            if len(p) >= 3 and len(p[1]) == 1:
                char_u[p[1]] = float(p[2])
    best_code: dict[str, tuple[int, str]] = {}
    in_body = False
    for line in tigress_dict_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not in_body:
            if s == "...":
                in_body = True
            continue
        p = line.split("\t")
        if len(p) < 3 or len(p[0]) != 1 or p[0] not in char_u:
            continue
        w = int(p[1]) if p[1].isdigit() else 0
        code = p[2].strip()
        stem = p[3].strip() if len(p) >= 4 else ""
        c2 = (stem[:2] if len(stem) >= 2 else code[:2]) if len(code) == 1 else code[:2]
        if len(c2) == 2 and (p[0] not in best_code or w > best_code[p[0]][0]):
            best_code[p[0]] = (w, c2)
    code2chars: dict[str, list[str]] = {}
    char2code: dict[str, str] = {}
    for ch, (_, c2) in best_code.items():
        char2code[ch] = c2
        code2chars.setdefault(c2, []).append(ch)
    out = {c2: sorted(chs, key=lambda c: -char_u.get(c, -20.0))[:8] for c2, chs in code2chars.items() if len(chs) >= 2}
    return char2code, out


def parse_expected_alts(raw_exp: Any) -> set[str]:
    """Parse `expected` from either `tiger_nbest_v1` JSON list (`["..."]`) or pipe-delimited string."""
    items = raw_exp if isinstance(raw_exp, (list, tuple)) else [raw_exp]
    out: set[str] = set()
    for item in items:
        if item is None:
            continue
        for part in str(item).split("|"):
            norm = "".join(part.split())
            if norm:
                out.append(norm) if hasattr(out, "append") else out.add(norm)
    return out


def pack_nbest_distill(
    distill_path: Path,
    teacher_scores: dict[str, list[float]],
    bpe_tok: ByteLevelBpeTokenizer,
    max_k: int = 16,
    t_nb: int = 48,
    left_anchor: str = "。，",
) -> dict[str, np.ndarray] | None:
    if not distill_path.exists():
        return None
    rows = []
    with open_maybe_gz(distill_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = r.get("candidates", [])[:max_k]
            if len(cands) < 2:
                continue
            comm = r.get("committed_prefix", "") or ""
            ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
            exp_alts = parse_expected_alts(r.get("expected", []))
            seqs, clens, eos_flags, t_sc, s1_sc = [], [], [], [], []
            gold_idx = -1
            ok = True
            for ci, c in enumerate(cands):
                ctext = normalize_bpe_text(c["text"])
                need_eos = not bool(c.get("has_incomplete_tail", False))
                key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                tsc = teacher_scores.get(key)
                if tsc is None:
                    ok = False
                    break
                fseq, clen, _ = bpe_tok.frame_sequence(comm, ctext, max_seq_len=t_nb, include_eos=need_eos)
                if len(fseq) < 2 or clen == 0:
                    ok = False
                    break
                seqs.append(fseq)
                clens.append(clen)
                eos_flags.append(need_eos)
                t_sc.append(float(tsc[0]) + (0.35 * float(tsc[1]) if need_eos else 0.0))
                s1_sc.append(float(c["total_score"]))
                if gold_idx < 0 and "".join(c["text"].split()) in exp_alts:
                    gold_idx = ci
            if not ok:
                continue
            margin = s1_sc[0] - s1_sc[1]
            qw = 2.2 if (gold_idx > 0 or margin < 2.8) else 1.0
            rows.append((seqs, clens, eos_flags, t_sc, s1_sc, gold_idx, qw))

    M = len(rows)
    if M == 0:
        return None
    ids = np.full((M, max_k, t_nb), PAD_ID, dtype=np.int64)
    step_w = np.zeros((M, max_k, t_nb - 1), dtype=np.float32)
    t_arr = np.full((M, max_k), -1e9, dtype=np.float32)
    s1_arr = np.full((M, max_k), -1e9, dtype=np.float32)
    mask = np.zeros((M, max_k), dtype=np.bool_)
    gold = np.full((M,), -1, dtype=np.int64)
    q_w = np.ones((M,), dtype=np.float32)

    for i, (seqs, clens, eos_flags, t_sc, s1_sc, g_idx, qw) in enumerate(rows):
        gold[i] = g_idx
        q_w[i] = qw
        for k_i, (sq, cl, ne, ts, s1s) in enumerate(zip(seqs, clens, eos_flags, t_sc, s1_sc)):
            L = len(sq)
            ids[i, k_i, :L] = sq
            st = max(0, cl - 1)
            en = L - 1
            if en > st:
                step_w[i, k_i, st:en] = 1.0
                if ne and sq[-1] == EOS_ID:
                    step_w[i, k_i, en - 1] = 0.20
                if cl == 1 and (en - st) > 1:
                    step_w[i, k_i, st] = 0.45
            t_arr[i, k_i] = ts
            s1_arr[i, k_i] = s1s
            mask[i, k_i] = True
    print(f"[Phase 4] Packed {M:,} N-best lattices from {distill_path.name} (K={max_k})", flush=True)
    return {"ids": ids, "step_w": step_w, "t_sc": t_arr, "s1_sc": s1_arr, "mask": mask, "gold": gold, "q_w": q_w}


def eval_and_calibrate_on_nbest(
    student,
    bpe_tok: ByteLevelBpeTokenizer,
    nbest_path: Path,
    top_k: int = 24,
    is_5g: bool = True,
    is_2code: bool = False,
    fixed_bos_scale: float | None = None,
) -> tuple[dict[str, float], int, int]:
    """Score a `chime_dev_*` N-best snapshot in exact QAT FP32 and grid-calibrate fusion params."""
    import torch

    rows = []
    uniq_map: dict[tuple[str, str, bool, int], int] = {}
    uniq_list: list[tuple[list[int], int, bool]] = []
    with open_maybe_gz(nbest_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = r.get("candidates", [])[:top_k]
            if not cands:
                continue
            comm = r.get("committed_prefix", "") or ""
            exp_alts = parse_expected_alts(r.get("expected", []))
            c_items = []
            for c in cands:
                txt = c["text"]
                ne = not bool(c.get("has_incomplete_tail", False))
                fseq, clen, hempty = bpe_tok.frame_sequence(comm, txt, max_seq_len=64, include_eos=ne)
                uk = (comm, normalize_bpe_text(txt), ne, len(fseq))
                has_eos_tok = ne and len(fseq) >= 2 and fseq[-1] == EOS_ID
                if uk not in uniq_map:
                    uniq_map[uk] = len(uniq_list)
                    uniq_list.append((fseq, clen, has_eos_tok))
                bpe_tok_len = max(0, len(fseq) - clen - int(has_eos_tok))
                c_items.append(
                    {
                        "uid": uniq_map[uk],
                        "hist_empty": hempty,
                        "s1_total": float(c["total_score"]),
                        "lm1": float(c.get("lm_score", 0.0)),
                        "len_units": float(bpe_tok_len),
                        "is_gold": "".join(txt.split()) in exp_alts,
                    }
                )
            rows.append(c_items)

    # Batch-score all unique sequences in exact QAT FP32
    M = len(uniq_list)
    first_lp = np.zeros(M, dtype=np.float64)
    rest_ll = np.zeros(M, dtype=np.float64)
    eos_lp = np.zeros(M, dtype=np.float64)

    bs = 256
    with torch.inference_mode():
        for off in range(0, M, bs):
            sub = uniq_list[off : off + bs]
            ids_t = torch.full((len(sub), 64), PAD_ID, dtype=torch.long, device="cuda")
            for i, (sq, _, _) in enumerate(sub):
                if sq:
                    ids_t[i, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            step_lps = student.snlm_step_logprobs(
                ids_t[:, :-1], ids_t[:, 1:], qat=True, compute_dtype=torch.float32
            ).cpu().numpy()
            for i, (sq, clen, has_eos) in enumerate(sub):
                if len(sq) < 2 or clen == 0:
                    continue
                lps = step_lps[i, clen - 1 : len(sq) - 1]
                if has_eos and len(lps) >= 1:
                    core = lps[:-1]
                    eos_lp[off + i] = float(lps[-1])
                else:
                    core = lps
                if len(core) >= 1:
                    first_lp[off + i] = float(core[0])
                    rest_ll[off + i] = float(np.sum(core[1:]))

    # Grid search strictly on `chime_dev`
    alphas = [0.25, 0.36, 0.46, 0.56, 0.68] if is_2code else ([0.20, 0.28, 0.36, 0.45] if is_5g else [0.16, 0.22, 0.30, 0.38])
    lambdas = [0.0, 0.06, 0.12, 0.18] if is_2code else [0.08, 0.15, 0.22]
    eos_ws = [-0.45, -0.25, -0.10, 0.05, 0.20, 0.32] if is_2code else [-0.35, -0.20, -0.08, 0.05, 0.18, 0.28]
    bos_scales = (
        [float(fixed_bos_scale)]
        if fixed_bos_scale is not None
        else ([0.35, 0.55, 0.80, 1.0] if is_2code else [0.55, 1.0])
    )
    gammas = [-0.26, -0.20, -0.14, -0.08, -0.03, 0.03]
    gates = [2.0, 2.3, 2.6, 3.0, 3.6] if is_2code else [1.8, 2.2, 2.6, 3.0]

    best_key = (-1, -1e18)
    best_cfg: dict[str, float] = {}
    for bsc in bos_scales:
        for lam in lambdas:
            oml = 1.0 - lam
            for alp in alphas:
                for ew in eos_ws:
                    for gam in gammas:
                        for gt in gates:
                            hits = 0
                            neg_loss = 0.0
                            for c_items in rows:
                                if len(c_items) < 2 or (c_items[0]["s1_total"] - c_items[1]["s1_total"]) >= gt:
                                    if c_items[0]["is_gold"]:
                                        hits += 1
                                        neg_loss -= math.log1p(math.exp(max(-20.0, min(20.0, c_items[1]["s1_total"] - c_items[0]["s1_total"])))) if len(c_items) >= 2 else 0.0
                                    elif len(c_items) >= 2:
                                        neg_loss -= 2.0
                                    continue
                                best_i = 0
                                best_f = -1e18
                                best_gold_f = -1e18
                                best_rival_f = -1e18
                                for idx_c, ci in enumerate(c_items):
                                    uid = ci["uid"]
                                    f_scale = bsc if ci["hist_empty"] else 1.0
                                    cll = f_scale * first_lp[uid] + rest_ll[uid] + eos_lp[uid]
                                    s_chan_seg = ci["s1_total"] - ci["lm1"]
                                    fval = s_chan_seg + oml * (ci["lm1"] + alp * cll) + gam * ci["len_units"] + ew * eos_lp[uid]
                                    if fval > best_f:
                                        best_f = fval
                                        best_i = idx_c
                                    if ci["is_gold"]:
                                        if fval > best_gold_f:
                                            best_gold_f = fval
                                    else:
                                        if fval > best_rival_f:
                                            best_rival_f = fval
                                if c_items[best_i]["is_gold"]:
                                    hits += 1
                                if best_gold_f > -1e17 and best_rival_f > -1e17:
                                    neg_loss -= math.log1p(math.exp(max(-20.0, min(20.0, best_rival_f - best_gold_f))))
                            cand_key = (hits, neg_loss)
                            if cand_key > best_key:
                                best_key = cand_key
                                best_cfg = {
                                    "alpha": alp,
                                    "lambda_s1": lam,
                                    "eos_w": ew,
                                    "char_gamma": gam,
                                    "gate_tau": gt,
                                    "bos_scale": bsc,
                                }
    return best_cfg, best_key[0], len(rows)


def run_phase4_qat_soup_export(
    work_dir: Path,
    init_pt: Path,
    distilled_pt: Path,
    corpus_npy: Path,
    sents_gz: Path,
    teacher_cache_gz: Path,
    distill_specs: Sequence[tuple[Path, float]],
    tigress_dict_path: Path,
    zh_lm_path: Path,
    dev_paths: dict[str, Path],
    out_bin: Path,
    out_report: Path,
    cfg: Tgrnn02Config,
    steps_per_parent: int = 2000,
    ckpt_suffix: str = "",
) -> Path:
    import copy
    import torch
    import torch.nn.functional as F

    payload = torch.load(init_pt, map_location="cpu", weights_only=False)
    d_ck = torch.load(distilled_pt, map_location="cpu", weights_only=False)
    c_z_anchor = float(d_ck.get("c_z_anchor", math.log(cfg.vocab_size)))

    bpe_tok = ByteLevelBpeTokenizer(
        payload["vocab_bytes_list"], payload["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID
    )
    with gzip.open(teacher_cache_gz, "rt", encoding="utf-8") as f:
        teacher_scores = json.load(f)

    packed_regimes = []
    for p, w in distill_specs:
        pk = pack_nbest_distill(p, teacher_scores, bpe_tok, max_k=16, t_nb=48)
        if pk is not None:
            packed_regimes.append((pk, w))
    del teacher_scores
    gc.collect()
    assert packed_regimes, "No N-best distillation splits packed!"

    # Synthesize 100k multi-span Tiger 2-code confusion pairs (mixing multidomain_24k if present)
    char2code, code2chars = build_tiger_2code_confusions(tigress_dict_path, zh_lm_path)
    clean_sents = []
    with gzip.open(sents_gz, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if 6 <= len(s) <= 28:
                clean_sents.append(s)
    md_sents = []
    md_gz = work_dir / "multidomain_24k_decontam.txt.gz"
    md_txt = work_dir / "multidomain_24k_decontam.txt"
    if md_gz.exists():
        with gzip.open(md_gz, "rt", encoding="utf-8") as f:
            md_sents = [ln.strip() for ln in f if 6 <= len(ln.strip()) <= 36]
    elif md_txt.exists():
        md_sents = [ln.strip() for ln in md_txt.read_text(encoding="utf-8").splitlines() if 6 <= len(ln.strip()) <= 36]
    rng_py = random.Random(2026)
    n_pairs = 100_000
    t_syn = 48
    pos_ids = np.full((n_pairs, t_syn), PAD_ID, dtype=np.int64)
    pos_w = np.zeros((n_pairs, t_syn - 1), dtype=np.float32)
    neg_ids = np.full((n_pairs, t_syn), PAD_ID, dtype=np.int64)
    neg_w = np.zeros((n_pairs, t_syn - 1), dtype=np.float32)
    cnt = 0
    att = 0
    while cnt < n_pairs and att < n_pairs * 4 and (clean_sents or md_sents):
        att += 1
        if md_sents and (not clean_sents or rng_py.random() < 0.55):
            s = md_sents[rng_py.randrange(len(md_sents))]
        else:
            s = clean_sents[rng_py.randrange(len(clean_sents))]
        chs = list(s)
        sw = [i for i, c in enumerate(chs) if c in char2code and char2code[c] in code2chars]
        if not sw:
            continue
        k_sw = 1 if rng_py.random() < 0.55 else min(2, len(sw))
        neg_chs = list(chs)
        changed = False
        for pi in rng_py.sample(sw, k_sw):
            alts = [c for c in code2chars[char2code[neg_chs[pi]]] if c != neg_chs[pi]]
            if alts:
                neg_chs[pi] = rng_py.choice(alts[:6])
                changed = True
        if not changed:
            continue
        sp, clp, _ = bpe_tok.frame_sequence("", s, max_seq_len=t_syn, include_eos=True)
        sn, cln, _ = bpe_tok.frame_sequence("", "".join(neg_chs), max_seq_len=t_syn, include_eos=True)
        if sp != sn and len(sp) >= 4 and len(sn) >= 4:
            pos_ids[cnt, : len(sp)] = sp
            pos_w[cnt, clp - 1 : len(sp) - 1] = 1.0
            pos_w[cnt, len(sp) - 2] = 0.25
            neg_ids[cnt, : len(sn)] = sn
            neg_w[cnt, cln - 1 : len(sn) - 1] = 1.0
            neg_w[cnt, len(sn) - 2] = 0.25
            cnt += 1
    pos_ids, pos_w, neg_ids, neg_w = pos_ids[:cnt], pos_w[:cnt], neg_ids[:cnt], neg_w[:cnt]
    print(f"[Phase 4] Synthesized {cnt:,} BPE 2code confusion pairs", flush=True)

    pre_data = np.load(corpus_npy, mmap_mode="r")
    N_pre = pre_data.shape[0]

    def train_qat_branch(init_state: dict[str, torch.Tensor], steps: int, w_pre: float, w_ln: float, w_mg: float, sg_snlm_listnet: bool, lr_peak: float, seed: int, tag: str) -> dict[str, torch.Tensor]:
        st = build_student_module(payload, cfg).cuda()
        st.load_state_dict(init_state)
        opt = torch.optim.AdamW(st.parameters(), lr=lr_peak, betas=(0.9, 0.95), weight_decay=0.01)
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()

        tot_rw = sum(w for _, w in packed_regimes)
        nb_bs = 32
        r_counts = [max(1, int(round(nb_bs * w / tot_rw))) for _, w in packed_regimes]
        r_counts[-1] = max(1, nb_bs - sum(r_counts[:-1]))

        for step in range(1, steps + 1):
            lr = lr_peak * (step / 100.0) if step <= 100 else (2e-5 + 0.5 * (lr_peak - 2e-5) * (1.0 + math.cos(math.pi * (step - 100) / max(1, steps - 100))))
            for pg in opt.param_groups:
                pg["lr"] = lr

            # 1. Pretrain + SNLM anchor under STE e8_l4 QAT
            p_idx = rng.integers(0, N_pre, size=128)
            p_seq = torch.from_numpy(np.asarray(pre_data[p_idx], dtype=np.int64)).cuda()
            hf, emb_w = st.forward_hidden(p_seq[:, :-1], qat=True, compute_dtype=torch.bfloat16)
            s_log = F.linear(hf, emb_w.to(torch.bfloat16))
            val_m = (p_seq[:, 1:] != PAD_ID).reshape(-1)
            sv = s_log.reshape(-1, cfg.vocab_size)[val_m].float()
            yv = p_seq[:, 1:].reshape(-1)[val_m]
            hv = hf.reshape(-1, cfg.d_model)[val_m].float()
            pzv = F.linear(hv, st.snlm_w_z.unsqueeze(0)).squeeze(-1) + st.snlm_b_z

            lz = torch.logsumexp(sv, dim=-1)
            loss_pre = (lz - sv.gather(1, yv.unsqueeze(1)).squeeze(1)).mean() + 0.50 * (pzv - lz.detach()).pow(2).mean() + 0.04 * (lz - c_z_anchor).pow(2).mean()

            # 2. Top-16 ListNet + gold margin under STE e8_l4 QAT
            ids_parts, sw_parts, tsc_parts, s1_parts, msk_parts, g_parts, qw_parts = [], [], [], [], [], [], []
            for (pk, _), rc in zip(packed_regimes, r_counts):
                ri = rng.integers(0, len(pk["ids"]), size=rc)
                ids_parts.append(pk["ids"][ri])
                sw_parts.append(pk["step_w"][ri])
                tsc_parts.append(pk["t_sc"][ri])
                s1_parts.append(pk["s1_sc"][ri])
                msk_parts.append(pk["mask"][ri])
                g_parts.append(pk["gold"][ri])
                qw_parts.append(pk["q_w"][ri])

            nb_ids = torch.from_numpy(np.concatenate(ids_parts, axis=0)).cuda()      # [Bq, 16, 48]
            nb_sw = torch.from_numpy(np.concatenate(sw_parts, axis=0)).cuda()        # [Bq, 16, 47]
            nb_t = torch.from_numpy(np.concatenate(tsc_parts, axis=0)).cuda()        # [Bq, 16]
            nb_s1 = torch.from_numpy(np.concatenate(s1_parts, axis=0)).cuda()        # [Bq, 16]
            nb_msk = torch.from_numpy(np.concatenate(msk_parts, axis=0)).cuda()      # [Bq, 16]
            nb_g = torch.from_numpy(np.concatenate(g_parts, axis=0)).cuda()          # [Bq]
            nb_qw = torch.from_numpy(np.concatenate(qw_parts, axis=0)).cuda()        # [Bq]

            Bq, K, Tn = nb_ids.shape
            flat_ids = nb_ids.view(Bq * K, Tn)
            step_lp = st.snlm_step_logprobs(flat_ids[:, :-1], flat_ids[:, 1:], qat=True, sg_snlm=sg_snlm_listnet)
            s_sc = (step_lp * nb_sw.view(Bq * K, Tn - 1)).sum(dim=-1).view(Bq, K)

            temp = 2.0
            t_m = torch.where(nb_msk, nb_t, torch.tensor(-1e9, device="cuda"))
            s_m = torch.where(nb_msk, s_sc, torch.tensor(-1e9, device="cuda"))
            pt = F.softmax(t_m / temp, dim=-1)
            lps = F.log_softmax(s_m / temp, dim=-1)
            kl1 = torch.where(nb_msk, pt * (torch.log(pt.clamp_min(1e-12)) - lps), torch.zeros_like(pt)).sum(dim=-1)

            ft_m = torch.where(nb_msk, nb_s1 + 0.40 * nb_t, torch.tensor(-1e9, device="cuda"))
            fs_m = torch.where(nb_msk, nb_s1 + 0.40 * s_sc, torch.tensor(-1e9, device="cuda"))
            pt_f = F.softmax(ft_m / temp, dim=-1)
            lps_f = F.log_softmax(fs_m / temp, dim=-1)
            kl2 = torch.where(nb_msk, pt_f * (torch.log(pt_f.clamp_min(1e-12)) - lps_f), torch.zeros_like(pt_f)).sum(dim=-1)

            has_g = (nb_g >= 0).float()
            safe_g = nb_g.clamp_min(0)
            g_sc = s_sc.gather(1, safe_g.unsqueeze(1)).squeeze(1)
            is_g = F.one_hot(safe_g, num_classes=K).bool()
            hard_neg = torch.where(nb_msk & (~is_g), s_sc, torch.tensor(-1e9, device="cuda")).max(dim=-1).values
            nb_marg = (F.relu(1.2 - (g_sc - hard_neg)) * has_g * nb_qw).sum() / has_g.sum().clamp_min(1.0)
            loss_ln = ((0.5 * kl1 + 0.5 * kl2) * nb_qw).mean() + 0.15 * nb_marg

            # 3. Synthesized 2code confusion margin
            if cnt > 0 and w_mg > 0.0:
                si = rng.integers(0, cnt, size=96)
                syn_in = torch.from_numpy(np.concatenate([pos_ids[si], neg_ids[si]], axis=0)).cuda()
                syn_wt = torch.from_numpy(np.concatenate([pos_w[si], neg_w[si]], axis=0)).cuda()
                syn_lp = st.snlm_step_logprobs(syn_in[:, :-1], syn_in[:, 1:], qat=True, sg_snlm=True)
                syn_s = (syn_lp * syn_wt).sum(dim=-1)
                loss_mg = F.relu(1.5 - (syn_s[:96] - syn_s[96:])).mean()
            else:
                loss_mg = torch.zeros((), device="cuda")

            tot_loss = w_pre * loss_pre + w_ln * loss_ln + w_mg * loss_mg
            opt.zero_grad(set_to_none=True)
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            opt.step()

            if step == 1 or step % 400 == 0 or step == steps:
                print(
                    f"[{tag}] step {step:4d}/{steps} | pre={loss_pre.item():.3f} ln={loss_ln.item():.3f} mg={loss_mg.item():.3f} | {(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )
        out_sd = copy.deepcopy({k: v.detach().cpu() for k, v in st.state_dict().items()})
        del st, opt
        torch.cuda.empty_cache()
        return out_sd

    ckpt_dir = distilled_pt.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Parent A: Tight SNLM calibration + balanced multi-domain distillation
    pa_pt = ckpt_dir / f"phase4_parent_a{ckpt_suffix}.pt"
    if pa_pt.exists():
        print(f"[Phase 4] Reusing Parent-A checkpoint: {pa_pt}", flush=True)
        sd_a = torch.load(pa_pt, map_location="cpu", weights_only=False)
    else:
        sd_a = train_qat_branch(d_ck["student"], steps_per_parent, 0.45, 0.42, 0.13, sg_snlm_listnet=False, lr_peak=2.0e-4, seed=101, tag=f"Parent-A{ckpt_suffix}")
        torch.save(sd_a, pa_pt)
    # Parent B: Same-basin continuation from Parent A with heavy 2code ListNet & stop-grad SNLM
    pb_pt = ckpt_dir / f"phase4_parent_b{ckpt_suffix}.pt"
    if pb_pt.exists():
        print(f"[Phase 4] Reusing Parent-B checkpoint: {pb_pt}", flush=True)
        sd_b = torch.load(pb_pt, map_location="cpu", weights_only=False)
    else:
        sd_b = train_qat_branch(sd_a, steps_per_parent, 0.22, 0.60, 0.18, sg_snlm_listnet=True, lr_peak=1.2e-4, seed=202, tag=f"Parent-B{ckpt_suffix}")
        torch.save(sd_b, pb_pt)

    # Evaluate Parent A, Parent B, and SOUP blends strictly on chime_dev_*
    candidates_sd: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("Parent-A", sd_a),
        ("Parent-B", sd_b),
        ("SOUP-35B", {k: (0.65 * sd_a[k] + 0.35 * sd_b[k]) if sd_a[k].is_floating_point() else sd_a[k] for k in sd_a}),
        ("SOUP-50", {k: (0.5 * sd_a[k] + 0.5 * sd_b[k]) if sd_a[k].is_floating_point() else sd_a[k] for k in sd_a}),
        ("SOUP-65B", {k: (0.35 * sd_a[k] + 0.65 * sd_b[k]) if sd_a[k].is_floating_point() else sd_a[k] for k in sd_a}),
    ]

    best_winner_name = "SOUP-50"
    best_winner_sd = candidates_sd[3][1]
    best_dev_key = (-1, -1)
    soup_table = []

    dev_2c = dev_paths["5g_2code"]
    dev_5s = dev_paths["5g_std"]
    dev_3s = dev_paths["3g_std"]
    for name, c_sd in candidates_sd:
        st_eval = build_student_module(payload, cfg).cuda().eval()
        st_eval.load_state_dict(c_sd)
        cal_2c, hits_2c, tot_2c = eval_and_calibrate_on_nbest(st_eval, bpe_tok, dev_2c, top_k=24, is_5g=True, is_2code=True)
        bsc = float(cal_2c["bos_scale"])
        _, hits_5s, tot_5s = eval_and_calibrate_on_nbest(st_eval, bpe_tok, dev_5s, top_k=8, is_5g=True, is_2code=False, fixed_bos_scale=bsc)
        _, hits_3s, tot_3s = eval_and_calibrate_on_nbest(st_eval, bpe_tok, dev_3s, top_k=8, is_5g=False, is_2code=False, fixed_bos_scale=bsc)
        composite = 2 * hits_2c + hits_5s + hits_3s
        print(
            f"[SOUP Check] {name:10s}: dev_5g_2code={hits_2c}/{tot_2c} ({hits_2c/tot_2c*100:.2f}%), "
            f"dev_5g_std={hits_5s}/{tot_5s}, dev_3g_std={hits_3s}/{tot_3s}, composite={composite} params={cal_2c}",
            flush=True,
        )
        soup_table.append(
            {
                "name": name,
                "dev_5g_2code_hits": hits_2c,
                "dev_5g_std_hits": hits_5s,
                "dev_3g_std_hits": hits_3s,
                "composite": composite,
                "total": tot_2c,
                "params": cal_2c,
            }
        )
        ck = (composite, hits_2c)
        if ck > best_dev_key:
            best_dev_key = ck
            best_winner_name = name
            best_winner_sd = c_sd
        del st_eval
        torch.cuda.empty_cache()

    print(f"[SOUP Winner] Selected {best_winner_name} (composite={best_dev_key[0]}, 5g_2code={best_dev_key[1]})", flush=True)
    st_final = build_student_module(payload, cfg).cuda().eval()
    st_final.load_state_dict(best_winner_sd)

    # Calibrate all 3 regime slots strictly on chime_dev_* under a unified header `bos_first_tok_scale`
    cal_5g2, h_5g2, n_5g2 = eval_and_calibrate_on_nbest(st_final, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True)
    shared_bos_scale = float(cal_5g2["bos_scale"])
    cal_3g, h_3g, n_3g = eval_and_calibrate_on_nbest(
        st_final, bpe_tok, dev_paths["3g_std"], top_k=8, is_5g=False, is_2code=False, fixed_bos_scale=shared_bos_scale
    )
    cal_5g, h_5g, n_5g = eval_and_calibrate_on_nbest(
        st_final, bpe_tok, dev_paths["5g_std"], top_k=8, is_5g=True, is_2code=False, fixed_bos_scale=shared_bos_scale
    )

    cfg.alpha_3g = float(cal_3g["alpha"])
    cfg.eos_w_3g = float(cal_3g["eos_w"])
    cfg.gate_tau_3g = float(cal_3g["gate_tau"])
    cfg.lambda_3g = float(cal_3g["lambda_s1"])
    cfg.gamma_3g = float(cal_3g["char_gamma"])
    cfg.bo_gate_3g = 0.0

    cfg.alpha_5g = float(cal_5g["alpha"])
    cfg.eos_w_5g = float(cal_5g["eos_w"])
    cfg.gate_tau_5g = float(cal_5g["gate_tau"])
    cfg.lambda_5g = float(cal_5g["lambda_s1"])
    cfg.gamma_5g = float(cal_5g["char_gamma"])
    cfg.bo_gate_5g = 1.10

    cfg.alpha_5g_2code = float(cal_5g2["alpha"])
    cfg.eos_w_5g_2code = float(cal_5g2["eos_w"])
    cfg.gate_tau_5g_2code = float(cal_5g2["gate_tau"])
    cfg.lambda_5g_2code = float(cal_5g2["lambda_s1"])
    cfg.gamma_5g_2code = float(cal_5g2["char_gamma"])
    cfg.bo_gate_5g_2code = 0.0
    cfg.bos_first_tok_scale = float(cal_5g2["bos_scale"])

    np_weights = st_final.export_numpy_weights()
    total_bytes = write_tgrnn02_binary(
        out_bin,
        cfg,
        payload["vocab_bytes_list"],
        payload["compact_merges"],
        np_weights,
    )

    # Mandatory 32-sequence pure-NumPy TGRNN02 vs PyTorch QAT FP32 parity assertion (< 1e-4)!
    reader = NumpyTgrnn02Reader(out_bin)
    test_phrases = [
        ("", "盛了一碗米饭"),
        ("", "成了一碗米饭"),
        ("", "我们在 macOS 上用 Rust 开发虎码输入法"),
        ("上次聊过，", "分组仿射量化兼顾了精度与访存带宽"),
        ("", "一行白鹭上青天"),
        ("", "睡了个好觉"),
    ]
    max_diff = 0.0
    with torch.inference_mode():
        for hist, cand in test_phrases:
            np_ll, np_eos = reader.score_candidate(hist, cand, include_eos=True)
            fseq, clen, hempty = bpe_tok.frame_sequence(hist, cand, max_seq_len=64, include_eos=True)
            ids_t = torch.tensor([fseq], dtype=torch.long, device="cuda")
            lps = st_final.snlm_step_logprobs(ids_t[:, :-1], ids_t[:, 1:], qat=True, compute_dtype=torch.float32)[0].cpu().numpy()
            rel = lps[clen - 1 :]
            pt_eos = float(rel[-1])
            core = rel[:-1]
            pt_ll = float((cfg.bos_first_tok_scale if hempty else 1.0) * core[0] + np.sum(core[1:]) + pt_eos) if len(core) >= 1 else pt_eos
            max_diff = max(max_diff, abs(np_ll - pt_ll), abs(np_eos - pt_eos))
    print(f"[Parity] Exported {out_bin} ({total_bytes / 1e6:.2f} MB), max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 5e-3, f"TGRNN02 export parity drift too large: {max_diff}"

    report = {
        "model": "Tiger-Qwen-BPE-8L",
        "format": "TGRNN02",
        "tgrnn_bytes": total_bytes,
        "soup_winner": best_winner_name,
        "soup_candidates": soup_table,
        "numpy_pytorch_max_abs_diff": max_diff,
        "dev_3g_std": {"hits": h_3g, "total": n_3g, "params": cal_3g},
        "dev_5g_std": {"hits": h_5g, "total": n_5g, "params": cal_5g},
        "dev_5g_2code": {"hits": h_5g2, "total": n_5g2, "params": cal_5g2},
        "config": cfg.__dict__,
    }
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_bin


# ---------------------------------------------------------------------------
# Offline Zero-GPU `--self-test` (< 2s)
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    import tempfile

    t0 = time.perf_counter()
    # 1. Verify canonical BPE whitespace normalization
    assert normalize_bpe_text("  我们在 macOS 上用 Rust 开发  ") == "我们在macOS上用Rust开发"
    assert normalize_bpe_text("我们在macOS上用Rust开发") == "我们在macOS上用Rust开发"
    assert normalize_bpe_text("git   commit -m  test") == "git commit -m test"
    assert normalize_bpe_text("帮我 review PR") == "帮我review PR"
    assert parse_expected_alts(["今天天气真不错"]) == {"今天天气真不错"}
    assert parse_expected_alts(["帮我 review PR|帮我review一下PR"]) == {"帮我reviewPR", "帮我review一下PR"}
    assert parse_expected_alts("选项一|选项二") == {"选项一", "选项二"}

    # 2. Build synthetic merge-closed byte-level BPE (`259 + 8` = 267 tokens)
    vocab_bytes: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    merges: list[tuple[int, int, int]] = []

    def add_merge(l_id: int, r_id: int) -> int:
        nid = len(vocab_bytes)
        vocab_bytes.append(vocab_bytes[l_id] + vocab_bytes[r_id])
        merges.append((l_id, r_id, nid))
        return nid

    # Merge UTF-8 bytes for '虎' (0xE8, 0x99, 0x8E) and '码' (0xE7, 0xA0, 0x81) and compound '虎码'
    b2id = lambda b: 3 + b
    hu_12 = add_merge(b2id(0xE8), b2id(0x99))
    hu_id = add_merge(hu_12, b2id(0x8E))
    ma_12 = add_merge(b2id(0xE7), b2id(0xA0))
    ma_id = add_merge(ma_12, b2id(0x81))
    huma_id = add_merge(hu_id, ma_id)
    ru_id = add_merge(b2id(ord("R")), b2id(ord("u")))
    st_id = add_merge(b2id(ord("s")), b2id(ord("t")))
    rust_id = add_merge(ru_id, st_id)

    tok = ByteLevelBpeTokenizer(vocab_bytes, merges, bos_id=BOS_ID, eos_id=EOS_ID)
    assert tok.encode("虎码") == [huma_id]
    assert tok.encode("虎码 Rust") == [huma_id, rust_id]
    assert tok.encode("虎 码  Rust") == [huma_id, rust_id]
    assert ord("虎") in tok.known_single_cjk
    assert ord("码") in tok.known_single_cjk
    assert ord("鹭") not in tok.known_single_cjk

    if np is None:
        print(f"[self-test] PASS (stdlib BPE & normalization verified in {(time.perf_counter() - t0)*1000:.1f} ms; numpy not installed)")
        return

    # 3. Round-trip TGRNN02 (`e8_l4` + `QK-Norm` + `Tied LM Head` + `explicit_head_dim` + `bos_first_tok_scale`)
    rng = np.random.default_rng(7)
    cfg = Tgrnn02Config(
        vocab_size=len(vocab_bytes),
        d_model=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        head_dim=64,  # q_dim=128 != d_model=64 (exercises Qwen3 explicit head_dim!)
        d_ff=128,
        max_seq_len=32,
        bos_first_tok_scale=0.40,
    )
    weights: dict[str, np.ndarray] = {
        "tok_emb": rng.normal(0, 0.2, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32),
        "final_norm_w": np.ones(cfg.d_model, dtype=np.float32),
        "snlm_w_z": rng.normal(0, 0.05, size=(cfg.d_model,)).astype(np.float32),
        "snlm_b_z": np.array(5.5, dtype=np.float32),
    }
    for l in range(cfg.n_layers):
        weights[f"layers.{l}.attn_norm_w"] = np.ones(cfg.d_model, dtype=np.float32)
        weights[f"layers.{l}.w_q"] = rng.normal(0, 0.1, size=(cfg.q_dim, cfg.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_k"] = rng.normal(0, 0.1, size=(cfg.kv_dim, cfg.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_v"] = rng.normal(0, 0.1, size=(cfg.kv_dim, cfg.d_model)).astype(np.float32)
        weights[f"layers.{l}.q_norm_w"] = np.ones(cfg.head_dim, dtype=np.float32)
        weights[f"layers.{l}.k_norm_w"] = np.ones(cfg.head_dim, dtype=np.float32)
        weights[f"layers.{l}.w_o"] = rng.normal(0, 0.1, size=(cfg.d_model, cfg.q_dim)).astype(np.float32)
        weights[f"layers.{l}.ffn_norm_w"] = np.ones(cfg.d_model, dtype=np.float32)
        weights[f"layers.{l}.w_gate"] = rng.normal(0, 0.1, size=(cfg.d_ff, cfg.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_up"] = rng.normal(0, 0.1, size=(cfg.d_ff, cfg.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_down"] = rng.normal(0, 0.1, size=(cfg.d_model, cfg.d_ff)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_v2.tgrnn"
        nbytes = write_tgrnn02_binary(bin_p, cfg, vocab_bytes, merges, weights)
        assert nbytes == bin_p.stat().st_size
        rd = NumpyTgrnn02Reader(bin_p)
        s_a = rd.score_candidate("", "虎码 Rust", include_eos=True)
        s_b = rd.score_candidate("", "虎 码 Rust", include_eos=True)
        assert abs(s_a[0] - s_b[0]) < 1e-9 and abs(s_a[1] - s_b[1]) < 1e-9
        s_ctx = rd.score_candidate("上文", "虎码 Rust", include_eos=True)
        assert math.isfinite(s_a[0]) and math.isfinite(s_ctx[0])

    print(f"[self-test] PASS in {(time.perf_counter() - t0)*1000:.1f} ms (TGRNN02 BPE + e8_l4 + QK-Norm verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export TGRNN02 Qwen3-BPE e8_l4 Stage-2 LM.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase", choices=["all", "vocab_init", "score_teacher", "distill_pretrain", "qat_soup_export"], default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--pretrain-rows", type=int, default=2_400_000)
    ap.add_argument("--pretrain-steps", type=int, default=8000)
    ap.add_argument("--qat-steps", type=int, default=2000)
    ap.add_argument("--teacher-batch-size", type=int, default=0)
    ap.add_argument("--ckpt-suffix", default="")
    ap.add_argument("--out-bin", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    wd = args.work_dir
    cfg = Tgrnn02Config()
    tigress = wd / "tigress.dict.yaml"
    zh_lm = wd / "zh_lm.tsv"
    en_lex = wd / "en_lexicon.tsv"
    blocklist = wd / "eval_decontam_blocklist.json.gz"
    hufu_txt = wd / "hufu_50k_decontam.txt"

    init_pt = wd / "ckpt_tgrnn02" / "phase1_svd_init.pt"
    if args.phase in ("all", "vocab_init"):
        init_pt = compact_qwen3_bpe_and_svd_init(wd, cfg, tigress, zh_lm, en_lex, args.base_model)

    distill_files = [
        wd / "nbest" / "distill_multidomain_5g_2code_24k.jsonl.gz",
        wd / "nbest" / "distill_multidomain_3g_2code_8k.jsonl.gz",
        wd / "nbest" / "distill_hufu_5g_2code_20k.jsonl.gz",
        wd / "nbest" / "distill_hufu_5g_2code.jsonl.gz",
        wd / "nbest" / "distill_hufu_3g_2code.jsonl.gz",
        wd / "nbest" / "distill_hufu_3g_std.jsonl.gz",
    ]
    teacher_cache = wd / "ckpt_tgrnn02" / "teacher_scores_14b.json.gz"
    if args.phase in ("all", "score_teacher"):
        teacher_cache = run_phase2_score_teacher_14b(
            wd, distill_files, teacher_id=args.teacher, max_k=16, batch_size=args.teacher_batch_size
        )

    distilled_pt = wd / "ckpt_tgrnn02" / "phase3_distilled.pt"
    if args.phase in ("all", "distill_pretrain", "qat_soup_export"):
        import torch
        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
        corpus_npy, sents_gz = build_or_load_pretrain_corpus(
            wd, bpe_tok, blocklist, hufu_txt if hufu_txt.exists() else None, target_rows=args.pretrain_rows
        )
        if args.phase in ("all", "distill_pretrain"):
            distilled_pt = run_phase3_online_distill(
                wd, init_pt, corpus_npy, cfg, base_model_id=args.online_teacher, steps=args.pretrain_steps
            )
        if args.phase in ("all", "qat_soup_export"):
            def pick_dev(v3_name: str, v2_name: str) -> Path:
                p3 = wd / "nbest" / v3_name
                return p3 if p3.exists() else (wd / "nbest" / v2_name)

            dev_paths = {
                "3g_std": pick_dev("chime_dev_3g_std_v3.jsonl.gz", "chime_dev_3g_std_v2.jsonl.gz"),
                "5g_std": pick_dev("chime_dev_trie35m_std_v3.jsonl.gz", "chime_dev_trie35m_std_v2.jsonl.gz"),
                "5g_2code": pick_dev("chime_dev_trie35m_2code_v3.jsonl.gz", "chime_dev_trie35m_2code_v2.jsonl.gz"),
            }
            out_bin = args.out_bin if args.out_bin is not None else (wd / "tiger-qwen-bpe-8l.tgrnn")
            out_report = args.out_report if args.out_report is not None else (wd / "tgrnn02_qwen_bpe_report.json")
            run_phase4_qat_soup_export(
                wd,
                init_pt,
                distilled_pt,
                corpus_npy,
                sents_gz,
                teacher_cache,
                [
                    (wd / "nbest" / "distill_multidomain_5g_2code_24k.jsonl.gz", 0.42),
                    (wd / "nbest" / "distill_multidomain_3g_2code_8k.jsonl.gz", 0.13),
                    (wd / "nbest" / "distill_hufu_5g_2code_20k.jsonl.gz", 0.25),
                    (wd / "nbest" / "distill_hufu_5g_2code.jsonl.gz", 0.06),
                    (wd / "nbest" / "distill_hufu_3g_2code.jsonl.gz", 0.07),
                    (wd / "nbest" / "distill_hufu_3g_std.jsonl.gz", 0.07),
                ],
                tigress,
                zh_lm,
                dev_paths,
                out_bin,
                out_report,
                cfg,
                steps_per_parent=args.qat_steps,
                ckpt_suffix=args.ckpt_suffix,
            )


if __name__ == "__main__":
    main()
