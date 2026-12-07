#!/usr/bin/env python3
"""Shared `TGRNN02` BPE tokenizer, quantization, binary I/O, student module, and training routines."""

from __future__ import annotations

import contextlib, copy, gc, gzip, hashlib, json, math, random, shutil, struct, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import (  # noqa: E402
    ASSISTANT_HONORIFIC_RE, CODE_FENCE_RE, SENT_SPLIT_RE, URL_RE, build_tiger_2code_confusions,
    char_edit_distance, is_cjk_cp, is_contaminated, is_unlocked_jx_ni_nin_flip,
    load_decontam_blocklist, load_zh_lm_uxw, open_maybe_gz, parse_expected_alts,
    parse_rime_dict_rows, score_queries_to_resumable_cache, strip_spaces,
    synthesize_2code_confusion_pairs,
)

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

MAGIC_V2, VERSION_V2, HEADER_SIZE = b"TGRNN02\x00", 2, 256
FLAG_BPE_TOKENIZER, FLAG_TIED_LM_HEAD, FLAG_QK_NORM = 1 << 0, 1 << 1, 1 << 2
FLAG_LAYER_INT4_G64, FLAG_NO_LM_BIAS, FLAG_EXACT_LOG_Z = 1 << 3, 1 << 4, 1 << 5
ARCH_FLAGS_SNLM = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS
ARCH_FLAGS_EXACT_Z = ARCH_FLAGS_SNLM | FLAG_EXACT_LOG_Z
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
MAX_HIST_TOKENS = 24
_CJK_PUNCT = "，。！？、；：“”‘’（）《》【】—…·"
_LAYER_PARAM_NAMES = ("attn_norm_w", "w_q", "w_k", "w_v", "q_norm_w", "k_norm_w", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down")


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
    arch_flags: int = ARCH_FLAGS_SNLM
    alpha_3g: float = 0.22
    eos_w_3g: float = 0.10
    gate_tau_3g: float = 2.00
    lambda_3g: float = 0.20
    gamma_3g: float = 0.04
    bo_gate_3g: float = 0.00
    alpha_5g: float = 0.32
    eos_w_5g: float = 0.08
    gate_tau_5g: float = 1.80
    lambda_5g: float = 0.15
    gamma_5g: float = 0.04
    bo_gate_5g: float = 1.10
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


def get_compute_dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if (torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16


def is_t4_or_low_vram() -> bool:
    import torch

    return bool(torch.cuda.is_available() and torch.cuda.mem_get_info()[1] < 20 * 1024**3)


def resolve_chime_dev_paths(nb_dir: Path, prefer_prefix: str = "") -> dict[str, Path]:
    def pick(stem: str) -> Path:
        cands = ([f"{prefer_prefix}{stem}.jsonl.gz"] if prefer_prefix else []) + [
            f"{stem}.jsonl.gz", f"qwen06b_{stem}.jsonl.gz", f"{stem}_v3.jsonl.gz", f"{stem}_v2.jsonl.gz",
        ]
        return next((nb_dir / n for n in cands if (nb_dir / n).exists()), nb_dir / f"{stem}.jsonl.gz")

    return {"3g_std": pick("chime_dev_3g_std"), "5g_std": pick("chime_dev_trie35m_std"), "5g_2code": pick("chime_dev_trie35m_2code")}


def apply_calibrated_tgrnn02_params(
    cfg: Tgrnn02Config, cal_3g: dict[str, float], cal_5g: dict[str, float], cal_5g2: dict[str, float], bo_5g2: float = 0.0,
) -> None:
    cfg.alpha_3g, cfg.eos_w_3g, cfg.gate_tau_3g, cfg.lambda_3g, cfg.gamma_3g, cfg.bo_gate_3g = (
        float(cal_3g["alpha"]), float(cal_3g["eos_w"]), float(cal_3g["gate_tau"]), float(cal_3g["lambda_s1"]), float(cal_3g["char_gamma"]), 0.0,
    )
    cfg.alpha_5g, cfg.eos_w_5g, cfg.gate_tau_5g, cfg.lambda_5g, cfg.gamma_5g, cfg.bo_gate_5g = (
        float(cal_5g["alpha"]), float(cal_5g["eos_w"]), float(cal_5g["gate_tau"]), float(cal_5g["lambda_s1"]), float(cal_5g["char_gamma"]), 1.10,
    )
    cfg.alpha_5g_2code, cfg.eos_w_5g_2code, cfg.gate_tau_5g_2code, cfg.lambda_5g_2code, cfg.gamma_5g_2code, cfg.bo_gate_5g_2code = (
        float(cal_5g2["alpha"]), float(cal_5g2["eos_w"]), float(cal_5g2["gate_tau"]), float(cal_5g2["lambda_s1"]), float(cal_5g2["char_gamma"]), bo_5g2,
    )
    cfg.bos_first_tok_scale = float(cal_5g2["bos_scale"])


def normalize_bpe_text(s: str) -> str:
    """Match `neural.rs::normalize_bpe_text`: collapse spaces except single `' '` between ASCII chars."""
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
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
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
    """Standalone byte-level BPE tokenizer matching `crates/tiger-core/src/neural.rs`."""

    def __init__(self, vocab_bytes: Sequence[bytes], merges: Sequence[tuple[int, int, int]], bos_id: int = BOS_ID, eos_id: int = EOS_ID) -> None:
        self.vocab_bytes, self.merges, self.bos_id, self.eos_id = list(vocab_bytes), list(merges), bos_id, eos_id
        self.byte_to_id = [0xFFFF] * 256
        for idx, raw in enumerate(self.vocab_bytes):
            if len(raw) == 1 and idx not in (bos_id, eos_id) and not (idx == 0 and len(self.vocab_bytes) > 260):
                if self.byte_to_id[raw[0]] == 0xFFFF:
                    self.byte_to_id[raw[0]] = idx
        if missing := [b for b, tid in enumerate(self.byte_to_id) if tid == 0xFFFF]:
            raise ValueError(f"BPE vocab missing single-byte base tokens: {missing[:10]}")

        self.merge_map: dict[int, tuple[int, int]] = {}
        for rank, (l_id, r_id, m_id) in enumerate(self.merges):
            self.merge_map.setdefault((int(l_id) << 16) | int(r_id), (rank, int(m_id)))

        self.known_single_cjk: set[int] = set()
        for raw in self.vocab_bytes:
            try:
                txt = raw.decode("utf-8")
                if len(txt) == 1 and is_cjk_cp(ord(txt)):
                    self.known_single_cjk.add(ord(txt))
            except UnicodeDecodeError:
                continue

    def encode(self, text: str) -> list[int]:
        norm = normalize_bpe_text(text)
        if not norm:
            return []
        ids, mm = [self.byte_to_id[b] for b in norm.encode("utf-8")], self.merge_map
        while len(ids) >= 2:
            best_rank, best_pos, best_mid = 1 << 30, -1, 0
            for i in range(len(ids) - 1):
                hit = mm.get((ids[i] << 16) | ids[i + 1])
                if hit is not None and hit[0] < best_rank:
                    best_rank, best_pos, best_mid = hit[0], i, hit[1]
            if best_pos < 0:
                break
            ids[best_pos] = best_mid
            del ids[best_pos + 1]
        return ids

    def frame_sequence(self, committed_history: str, cand_text: str, max_seq_len: int, include_eos: bool = True, max_hist_tokens: int = MAX_HIST_TOKENS) -> tuple[list[int], int, bool]:
        hist_toks = self.encode(committed_history)
        hist_empty = len(hist_toks) == 0
        base_ctx = ([self.bos_id] + hist_toks) if len(hist_toks) < max_hist_tokens else hist_toks[-max_hist_tokens:]
        cand_toks = self.encode(cand_text)
        if not cand_toks:
            return [], 0, hist_empty

        target_len = len(cand_toks) + (1 if include_eos else 0)
        if len(base_ctx) + target_len <= max_seq_len:
            ctx_slice, drop_left = base_ctx, 0
        elif target_len < max_seq_len:
            ctx_slice, drop_left = base_ctx[max(0, len(base_ctx) - (max_seq_len - target_len)) :], 0
        else:
            ctx_slice, drop_left = base_ctx[max(0, len(base_ctx) - 1) :], target_len - (max_seq_len - 1)

        tokens = list(ctx_slice) if ctx_slice else [self.bos_id]
        ctx_len = len(tokens)
        if drop_left < len(cand_toks):
            tokens.extend(cand_toks[drop_left:])
        if include_eos:
            tokens.append(self.eos_id)
        return tokens, ctx_len, hist_empty


def build_fast_rust_bpe_encoder(vocab_bytes_list: Sequence[bytes], compact_merges: Sequence[tuple[int, int, int]]):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab_dict: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    id_to_piece: dict[int, str] = {}
    for nid in range(3, len(vocab_bytes_list)):
        piece = "".join(GPT2_B2U[b] for b in vocab_bytes_list[nid])
        id_to_piece[nid] = piece
        vocab_dict[piece] = nid
    tok = Tokenizer(models.BPE(vocab=vocab_dict, merges=[(id_to_piece[l], id_to_piece[r]) for (l, r, _) in compact_merges]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    return tok


def align4(n: int) -> int:
    return (n + 3) & ~3


def quantize_int8_per_row(w: Any) -> tuple[Any, Any]:
    wf = np.asarray(w, dtype=np.float32)
    scales = (np.maximum(np.max(np.abs(wf), axis=1), 1e-8) / 127.0).astype(np.float32)
    return scales, np.clip(np.round(wf / scales[:, None]), -127.0, 127.0).astype(np.int8)


def quantize_u4_group64(w: Any) -> tuple[Any, Any, Any]:
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape
    assert cols >= 64 and cols % 64 == 0, f"Int4Group64 cols={cols} must be multiple of 64"
    wg = wf.reshape(rows, cols // 64, 64)
    w_min, w_max = np.min(wg, axis=2), np.max(wg, axis=2)
    scales = np.maximum(w_max - w_min, 1e-6) / 15.0
    q = np.clip(np.round((wg - w_min[:, :, None]) / scales[:, :, None]), 0.0, 15.0).astype(np.uint8).reshape(rows, cols)
    return scales.reshape(-1).astype(np.float32), w_min.reshape(-1).astype(np.float32), (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def dequant_u4_group64(scales: Any, mins: Any, packed: Any, rows: int, cols: int) -> Any:
    n_groups = cols // 64
    q = np.empty((rows, cols), dtype=np.float32)
    q[:, 0::2], q[:, 1::2] = (packed & 0x0F).astype(np.float32), ((packed >> 4) & 0x0F).astype(np.float32)
    return (mins.reshape(rows, n_groups, 1) + scales.reshape(rows, n_groups, 1) * q.reshape(rows, n_groups, 64)).reshape(rows, cols)


def write_tgrnn02_binary(
    out_path: str | Path, cfg: Tgrnn02Config, vocab_bytes_list: Sequence[bytes],
    merges: Sequence[tuple[int, int, int]], weights: dict[str, Any],
) -> int:
    assert len(vocab_bytes_list) == cfg.vocab_size
    use_int4 = bool(cfg.arch_flags & FLAG_LAYER_INT4_G64)
    use_qk_norm = bool(cfg.arch_flags & FLAG_QK_NORM)
    tied_head = bool(cfg.arch_flags & FLAG_TIED_LM_HEAD)
    no_bias = bool(cfg.arch_flags & FLAG_NO_LM_BIAS)

    vocab_blob = b"".join(struct.pack("<H", len(b)) + bytes(b) for b in vocab_bytes_list)
    vocab_offset, vocab_bytes_len = HEADER_SIZE, len(vocab_blob)
    pos = (vocab_offset + vocab_bytes_len + 7) & ~7
    pad_after_vocab = pos - (vocab_offset + vocab_bytes_len)

    m_blob = b"".join(struct.pack("<HHH", l, r, m) for (l, r, m) in merges) if merges else b""
    merges_offset, merges_bytes_len = (pos if merges else 0), len(m_blob)
    pos += merges_bytes_len
    weights_offset = (pos + 7) & ~7
    pad_before_weights = weights_offset - pos
    w_buf = bytearray()

    def push_f32(arr: Any) -> None:
        if rem := len(w_buf) % 4:
            w_buf.extend(b"\x00" * (4 - rem))
        a = np.asarray(arr, dtype="<f4").reshape(-1)
        if not np.all(np.isfinite(a)):
            raise ValueError("Non-finite float32 encountered while serializing TGRNN02")
        w_buf.extend(a.tobytes())

    def push_int8_ql(mat: Any) -> None:
        sc, q = quantize_int8_per_row(mat)
        push_f32(sc)
        w_buf.extend(np.asarray(q, dtype=np.int8).tobytes())

    def push_layer_ql(mat: Any) -> None:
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
        for k in ("w_q", "w_k", "w_v"):
            push_layer_ql(weights[f"layers.{l}.{k}"])
        if use_qk_norm:
            push_f32(weights[f"layers.{l}.q_norm_w"])
            push_f32(weights[f"layers.{l}.k_norm_w"])
        push_layer_ql(weights[f"layers.{l}.w_o"])
        push_f32(weights[f"layers.{l}.ffn_norm_w"])
        for k in ("w_gate", "w_up", "w_down"):
            push_layer_ql(weights[f"layers.{l}.{k}"])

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
        "<IIQIIIIIIIffIffffffQQQQ", hdr, 8, VERSION_V2, HEADER_SIZE, total_file_bytes,
        cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.max_seq_len,
        cfg.rope_theta, cfg.rms_eps, cfg.top_k_rerank,
        cfg.alpha_3g, cfg.eos_w_3g, cfg.gate_tau_3g, cfg.alpha_5g, cfg.eos_w_5g, cfg.gate_tau_5g,
        vocab_offset, vocab_bytes_len, weights_offset, weights_bytes_len,
    )
    struct.pack_into(
        "<12f", hdr, 120,
        cfg.alpha_5g_2code, cfg.eos_w_5g_2code, cfg.gate_tau_5g_2code,
        cfg.lambda_3g, cfg.gamma_3g, cfg.bo_gate_3g, cfg.lambda_5g, cfg.gamma_5g, cfg.bo_gate_5g,
        cfg.lambda_5g_2code, cfg.gamma_5g_2code, cfg.bo_gate_5g_2code,
    )
    struct.pack_into("<IIQQIHHf", hdr, 168, cfg.head_dim, cfg.arch_flags, merges_offset, merges_bytes_len, len(merges), cfg.bos_id, cfg.eos_id, cfg.bos_first_tok_scale)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(hdr + vocab_blob + (b"\x00" * pad_after_vocab) + m_blob + (b"\x00" * pad_before_weights) + w_buf)
    return total_file_bytes


def patch_tgrnn02_calibration_header(bin_path: str | Path, cfg: Tgrnn02Config) -> None:
    with open(bin_path, "r+b") as f:
        f.seek(60)
        f.write(struct.pack("<Iffffff", cfg.top_k_rerank, cfg.alpha_3g, cfg.eos_w_3g, cfg.gate_tau_3g, cfg.alpha_5g, cfg.eos_w_5g, cfg.gate_tau_5g))
        f.seek(120)
        f.write(struct.pack("<12f", cfg.alpha_5g_2code, cfg.eos_w_5g_2code, cfg.gate_tau_5g_2code, cfg.lambda_3g, cfg.gamma_3g, cfg.bo_gate_3g, cfg.lambda_5g, cfg.gamma_5g, cfg.bo_gate_5g, cfg.lambda_5g_2code, cfg.gamma_5g_2code, cfg.bo_gate_5g_2code))
        f.seek(200)
        f.write(struct.pack("<f", cfg.bos_first_tok_scale))


def make_synthetic_tgrnn02_weights(cfg: Tgrnn02Config, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    weights: dict[str, Any] = {
        "tok_emb": rng.normal(0, 0.2, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32),
        "final_norm_w": np.ones(cfg.d_model, dtype=np.float32),
        "snlm_w_z": rng.normal(0, 0.05, size=(cfg.d_model,)).astype(np.float32),
        "snlm_b_z": np.array(5.5, dtype=np.float32),
    }
    for l in range(cfg.n_layers):
        weights.update({
            f"layers.{l}.attn_norm_w": np.ones(cfg.d_model, dtype=np.float32),
            f"layers.{l}.w_q": rng.normal(0, 0.1, size=(cfg.q_dim, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_k": rng.normal(0, 0.1, size=(cfg.kv_dim, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_v": rng.normal(0, 0.1, size=(cfg.kv_dim, cfg.d_model)).astype(np.float32),
            f"layers.{l}.q_norm_w": np.ones(cfg.head_dim, dtype=np.float32),
            f"layers.{l}.k_norm_w": np.ones(cfg.head_dim, dtype=np.float32),
            f"layers.{l}.w_o": rng.normal(0, 0.1, size=(cfg.d_model, cfg.q_dim)).astype(np.float32),
            f"layers.{l}.ffn_norm_w": np.ones(cfg.d_model, dtype=np.float32),
            f"layers.{l}.w_gate": rng.normal(0, 0.1, size=(cfg.d_ff, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_up": rng.normal(0, 0.1, size=(cfg.d_ff, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_down": rng.normal(0, 0.1, size=(cfg.d_model, cfg.d_ff)).astype(np.float32),
        })
    return weights


class NumpyTgrnn02Reader:
    """Bit-exact pure-NumPy reference reader for `TGRNN02` (both SNLM and Exact-Z)."""

    def __init__(self, path: str | Path) -> None:
        raw = Path(path).read_bytes()
        assert raw[:8] == MAGIC_V2, f"Expected TGRNN02 magic, got {raw[:8]!r}"
        (
            ver, hdr_sz, tot_bytes, vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len,
            rope_theta, rms_eps, _top_k, _a3, _e3, _g3, _a5, _e5, _g5,
            vocab_offset, vocab_bytes, weights_offset, _weights_bytes,
        ) = struct.unpack_from("<IIQIIIIIIIffIffffffQQQQ", raw, 8)
        assert ver == 2 and hdr_sz == HEADER_SIZE and tot_bytes == len(raw)
        exp_hd, arch_flags, merges_offset, merges_bytes, merges_count, bos_id, eos_id, bos_scale = struct.unpack_from("<IIQQIHHf", raw, 168)

        self.vocab_size, self.d_model, self.n_layers = vocab_size, d_model, n_layers
        self.n_heads, self.n_kv_heads, self.d_ff = n_heads, n_kv_heads, d_ff
        self.head_dim = exp_hd if exp_hd > 0 else (d_model // n_heads)
        self.max_seq_len, self.rope_theta, self.rms_eps = max_seq_len, rope_theta, rms_eps
        self.arch_flags, self.bos_id, self.eos_id = arch_flags, bos_id, eos_id
        self.bos_first_tok_scale = 1.0 if bos_scale == 0.0 else float(np.clip(bos_scale, 0.0, 2.0))

        vb, vpos, v_list = raw[vocab_offset : vocab_offset + vocab_bytes], 0, []
        for _ in range(vocab_size):
            ln = struct.unpack_from("<H", vb, vpos)[0]
            v_list.append(vb[vpos + 2 : vpos + 2 + ln])
            vpos += 2 + ln

        m_list = [struct.unpack_from("<HHH", raw[merges_offset : merges_offset + merges_bytes], i * 6) for i in range(merges_count)] if merges_count > 0 else []
        self.tokenizer = ByteLevelBpeTokenizer(v_list, m_list, bos_id=bos_id, eos_id=eos_id)

        wpos = weights_offset
        use_int4, use_qk_norm = bool(arch_flags & FLAG_LAYER_INT4_G64), bool(arch_flags & FLAG_QK_NORM)
        tied_head, no_bias = bool(arch_flags & FLAG_TIED_LM_HEAD), bool(arch_flags & FLAG_NO_LM_BIAS)

        def rd_f32_arr(n: int) -> Any:
            nonlocal wpos
            wpos = align4(wpos)
            arr = np.frombuffer(raw, dtype="<f4", count=n, offset=wpos).astype(np.float32)
            wpos += n * 4
            return arr

        def rd_i8_ql(rows: int, cols: int) -> Any:
            nonlocal wpos
            sc = rd_f32_arr(rows)
            q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=wpos).reshape(rows, cols)
            wpos += rows * cols
            return sc[:, None] * q.astype(np.float32)

        def rd_layer_ql(rows: int, cols: int) -> Any:
            nonlocal wpos
            if use_int4:
                n_grp = cols // 64
                sc, mn = rd_f32_arr(rows * n_grp), rd_f32_arr(rows * n_grp)
                pk = np.frombuffer(raw, dtype=np.uint8, count=rows * (cols // 2), offset=wpos).reshape(rows, cols // 2)
                wpos += rows * (cols // 2)
                return dequant_u4_group64(sc, mn, pk, rows, cols)
            return rd_i8_ql(rows, cols)

        self.tok_emb = rd_i8_ql(vocab_size, d_model)
        q_dim, kv_dim = n_heads * self.head_dim, n_kv_heads * self.head_dim
        self.layers = []
        for _ in range(n_layers):
            layer: dict[str, Any] = {"attn_norm_w": rd_f32_arr(d_model), "w_q": rd_layer_ql(q_dim, d_model), "w_k": rd_layer_ql(kv_dim, d_model), "w_v": rd_layer_ql(kv_dim, d_model)}
            if use_qk_norm:
                layer["q_norm_w"], layer["k_norm_w"] = rd_f32_arr(self.head_dim), rd_f32_arr(self.head_dim)
            layer.update({"w_o": rd_layer_ql(d_model, q_dim), "ffn_norm_w": rd_f32_arr(d_model), "w_gate": rd_layer_ql(d_ff, d_model), "w_up": rd_layer_ql(d_ff, d_model), "w_down": rd_layer_ql(d_model, d_ff)})
            self.layers.append(layer)

        self.final_norm_w = rd_f32_arr(d_model)
        self.lm_head = self.tok_emb if tied_head else rd_i8_ql(vocab_size, d_model)
        self.lm_bias = np.zeros(vocab_size, dtype=np.float32) if no_bias else rd_f32_arr(vocab_size)
        self.snlm_w_z, self.snlm_b_z = rd_f32_arr(d_model), float(rd_f32_arr(1)[0])

        angles = np.arange(max_seq_len, dtype=np.float32)[:, None] / (rope_theta ** (2.0 * np.arange(self.head_dim // 2, dtype=np.float32)[None, :] / self.head_dim))
        self.cos, self.sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

    @property
    def use_exact_log_z(self) -> bool:
        return bool(self.arch_flags & FLAG_EXACT_LOG_Z)

    def _rms(self, x: Any, w: Any) -> Any:
        return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.rms_eps)) * w

    def score_candidate(self, committed_history: str, cand_text: str, include_eos: bool = True, force_exact_z: bool | None = None) -> tuple[float, float]:
        exact_z = self.use_exact_log_z if force_exact_z is None else force_exact_z
        tokens, ctx_len, hist_empty = self.tokenizer.frame_sequence(committed_history, cand_text, self.max_seq_len, include_eos=include_eos)
        if len(tokens) < 2 or ctx_len == 0:
            return (0.0, 0.0)
        inp = np.array(tokens[:-1], dtype=np.int64)
        t_len, hd, half, kv_rep = len(inp), self.head_dim, self.head_dim // 2, self.n_heads // self.n_kv_heads
        x, cos, sin = self.tok_emb[inp], self.cos[:t_len][:, None, :], self.sin[:t_len][:, None, :]
        mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)[None, :, :]

        for layer in self.layers:
            h = self._rms(x, layer["attn_norm_w"])
            q, k, v = (h @ layer["w_q"].T).reshape(t_len, self.n_heads, hd), (h @ layer["w_k"].T).reshape(t_len, self.n_kv_heads, hd), (h @ layer["w_v"].T).reshape(t_len, self.n_kv_heads, hd)
            if "q_norm_w" in layer:
                q, k = self._rms(q, layer["q_norm_w"]), self._rms(k, layer["k_norm_w"])
            q = np.concatenate([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], axis=-1)
            k = np.concatenate([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], axis=-1)
            if kv_rep > 1:
                k, v = np.repeat(k, kv_rep, axis=1), np.repeat(v, kv_rep, axis=1)
            att = (np.transpose(q, (1, 0, 2)) @ np.transpose(k, (1, 2, 0))) * (1.0 / math.sqrt(hd)) + mask
            att_e = np.exp(att - np.max(att, axis=-1, keepdims=True))
            ao = np.transpose((att_e / np.sum(att_e, axis=-1, keepdims=True)) @ np.transpose(v, (1, 0, 2)), (1, 0, 2)).reshape(t_len, self.n_heads * hd)
            x = x + ao @ layer["w_o"].T
            h2 = self._rms(x, layer["ffn_norm_w"])
            gate = h2 @ layer["w_gate"].T
            x = x + ((gate / (1.0 + np.exp(np.clip(-gate, -88.0, 88.0)))) * (h2 @ layer["w_up"].T)) @ layer["w_down"].T

        hf = self._rms(x, self.final_norm_w)
        cand_ll, eos_lp, needed = 0.0, 0.0, len(tokens) - 1
        for p in range(ctx_len - 1, needed):
            tgt = tokens[p + 1]
            if exact_z:
                logits = (self.lm_head @ hf[p]).astype(np.float64) + self.lm_bias.astype(np.float64)
                m = float(np.max(logits))
                lp = float(logits[tgt]) - (m + math.log(float(np.sum(np.exp(logits - m)))))
            else:
                lp = float(np.dot(self.lm_head[tgt], hf[p]) + self.lm_bias[tgt]) - float(np.dot(self.snlm_w_z, hf[p]) + self.snlm_b_z)
            is_eos_step = include_eos and (p + 1 == needed)
            cand_ll += (float(self.bos_first_tok_scale) * lp) if (hist_empty and p + 1 == ctx_len and not is_eos_step) else lp
            if is_eos_step:
                eos_lp = lp
        return (cand_ll, eos_lp)


NumpyTgrnn02ExactZReader = NumpyTgrnn02Reader


def build_student_module(init_payload: dict[str, Any], cfg: Tgrnn02Config, grad_checkpoint: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def ste_int8_per_row(w: torch.Tensor) -> torch.Tensor:
        wf = w.float()
        scale = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        return w + ((torch.round(wf / scale).clamp(-127.0, 127.0) * scale).to(w.dtype) - w).detach()

    ste_i8_per_channel = ste_int8_per_row

    def ste_u4_group64(w: torch.Tensor) -> torch.Tensor:
        orig_shape = w.shape
        wf = w.float().reshape(orig_shape[0], -1, 64)
        w_min, w_max = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
        scale = (w_max - w_min).clamp_min(1e-6) / 15.0
        w_dq = (w_min + torch.round((wf - w_min) / scale).clamp(0.0, 15.0) * scale).reshape(orig_shape).to(w.dtype)
        return w + (w_dq - w).detach()

    class StudentBlock(nn.Module):
        def __init__(self, ld: dict[str, torch.Tensor]) -> None:
            super().__init__()
            for name in _LAYER_PARAM_NAMES:
                setattr(self, name, nn.Parameter(ld[name].float().clone()))

    class TigerQwenBpeStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg, self.grad_checkpoint = cfg, grad_checkpoint
            self.tok_emb = nn.Parameter(init_payload["tok_emb"].float().clone())
            self.layers = nn.ModuleList([StudentBlock(ld) for ld in init_payload["layers"]])
            self.final_norm_w = nn.Parameter(init_payload["final_norm_w"].float().clone())
            self.snlm_w_z = nn.Parameter(init_payload["snlm_w_z"].float().clone())
            self.snlm_b_z = nn.Parameter(torch.tensor(float(init_payload["snlm_b_z"]), dtype=torch.float32))
            ang = torch.arange(cfg.max_seq_len, dtype=torch.float32).unsqueeze(1) / (cfg.rope_theta ** (2.0 * torch.arange(cfg.head_dim // 2, dtype=torch.float32).unsqueeze(0) / cfg.head_dim))
            self.register_buffer("cos_buf", torch.cos(ang), persistent=False)
            self.register_buffer("sin_buf", torch.sin(ang), persistent=False)

        def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_eps) * w).to(x.dtype)

        def _qlin(self, x: torch.Tensor, w: torch.Tensor, qat: bool) -> torch.Tensor:
            ww = (ste_u4_group64(w) if bool(cfg.arch_flags & FLAG_LAYER_INT4_G64) else ste_int8_per_row(w)) if qat else w
            return F.linear(x, ww.to(x.dtype))

        def _run_block(self, blk: StudentBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat: bool) -> torch.Tensor:
            b_sz, t_len, _ = x.shape
            hd, half, kv_rep = cfg.head_dim, cfg.head_dim // 2, cfg.n_heads // cfg.n_kv_heads
            h = self._rms(x, blk.attn_norm_w)
            q = self._rms(self._qlin(h, blk.w_q, qat).view(b_sz, t_len, cfg.n_heads, hd), blk.q_norm_w).transpose(1, 2)
            k = self._rms(self._qlin(h, blk.w_k, qat).view(b_sz, t_len, cfg.n_kv_heads, hd), blk.k_norm_w).transpose(1, 2)
            v = self._qlin(h, blk.w_v, qat).view(b_sz, t_len, cfg.n_kv_heads, hd).transpose(1, 2)
            q = torch.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
            k = torch.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)
            if kv_rep > 1:
                k, v = k.repeat_interleave(kv_rep, dim=1), v.repeat_interleave(kv_rep, dim=1)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(b_sz, t_len, cfg.q_dim)
            x = x + self._qlin(ao, blk.w_o, qat)
            h2 = self._rms(x, blk.ffn_norm_w)
            return x + self._qlin((F.silu(self._qlin(h2, blk.w_gate, qat).float()) * self._qlin(h2, blk.w_up, qat).float()).to(x.dtype), blk.w_down, qat)

        def forward_hidden(self, input_ids: torch.Tensor, qat: bool = False, compute_dtype=None, return_layer_cos: bool = False):
            if compute_dtype is None:
                compute_dtype = get_compute_dtype() if input_ids.is_cuda else torch.float32
            emb_w = ste_int8_per_row(self.tok_emb) if qat else self.tok_emb
            x = F.embedding(input_ids, emb_w.to(compute_dtype))
            t_len, half = x.shape[1], cfg.head_dim // 2
            cos, sin = self.cos_buf[:t_len].view(1, 1, t_len, half).to(compute_dtype), self.sin_buf[:t_len].view(1, 1, t_len, half).to(compute_dtype)
            layer_bi = []
            for blk in self.layers:
                x_in = x if return_layer_cos else None
                x = checkpoint(lambda inp_x, _b=blk: self._run_block(_b, inp_x, cos, sin, qat), x, use_reentrant=False) if (self.grad_checkpoint and self.training and torch.is_grad_enabled()) else self._run_block(blk, x, cos, sin, qat)
                if return_layer_cos and x_in is not None:
                    layer_bi.append(1.0 - F.cosine_similarity(x_in.float(), x.float(), dim=-1))
            hf = self._rms(x, self.final_norm_w)
            return (hf, emb_w, layer_bi) if return_layer_cos else (hf, emb_w)

        def snlm_step_logprobs(self, input_ids: torch.Tensor, targets: torch.Tensor, qat: bool = True, sg_snlm: bool = False, compute_dtype=None) -> torch.Tensor:
            hf, emb_w = self.forward_hidden(input_ids, qat=qat, compute_dtype=compute_dtype)
            hf_f = hf.float()
            wz, bz = (self.snlm_w_z.detach(), self.snlm_b_z.detach()) if sg_snlm else (self.snlm_w_z, self.snlm_b_z)
            return (hf_f * F.embedding(targets, emb_w.float())).sum(dim=-1) - (F.linear(hf_f, wz.unsqueeze(0)).squeeze(-1) + bz)

        def exact_z_active_logprobs(self, input_ids: torch.Tensor, targets: torch.Tensor, active_mask: torch.Tensor, qat: bool = True, compute_dtype=None, row_chunk: int = 512) -> torch.Tensor:
            hf, emb_w = self.forward_hidden(input_ids, qat=qat, compute_dtype=compute_dtype)
            b_sz, t_len = targets.shape
            active_idx = active_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
            out_flat = torch.zeros(b_sz * t_len, dtype=torch.float32, device=input_ids.device)
            if active_idx.numel() == 0:
                return out_flat.view(b_sz, t_len)
            hf_act, tgt_act = hf.reshape(b_sz * t_len, cfg.d_model).index_select(0, active_idx), targets.reshape(b_sz * t_len).index_select(0, active_idx)
            emb_c = emb_w.to(hf_act.dtype)
            lp_chunks = []
            for off in range(0, hf_act.shape[0], row_chunk):
                logits = F.linear(hf_act[off : off + row_chunk], emb_c).float()
                lp_chunks.append(logits.gather(1, tgt_act[off : off + row_chunk].unsqueeze(1)).squeeze(1) - torch.logsumexp(logits, dim=-1))
            return out_flat.scatter(0, active_idx, torch.cat(lp_chunks, dim=0)).view(b_sz, t_len)

        @contextlib.contextmanager
        def eval_quantized_snapshot(self):
            q_names = ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")
            layer_ste = ste_u4_group64 if bool(cfg.arch_flags & FLAG_LAYER_INT4_G64) else ste_i8_per_channel
            saved: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                saved["tok_emb"] = self.tok_emb.data.clone()
                self.tok_emb.data.copy_(ste_i8_per_channel(self.tok_emb.data))
                for i, blk in enumerate(self.layers):
                    for name in q_names:
                        p = getattr(blk, name)
                        saved[f"{i}.{name}"] = p.data.clone()
                        p.data.copy_(layer_ste(p.data))
            try:
                yield
            finally:
                with torch.no_grad():
                    self.tok_emb.data.copy_(saved["tok_emb"])
                    for i, blk in enumerate(self.layers):
                        for name in q_names:
                            getattr(blk, name).data.copy_(saved[f"{i}.{name}"])

        def export_numpy_weights(self) -> dict[str, Any]:
            np_f = lambda t: t.detach().cpu().float().numpy()
            out: dict[str, Any] = {"tok_emb": np_f(self.tok_emb), "final_norm_w": np_f(self.final_norm_w), "snlm_w_z": np_f(self.snlm_w_z), "snlm_b_z": np.array(float(self.snlm_b_z.detach().cpu().item()), dtype=np.float32)}
            for i, blk in enumerate(self.layers):
                out.update({f"layers.{i}.{name}": np_f(getattr(blk, name)) for name in _LAYER_PARAM_NAMES})
            return out

    return TigerQwenBpeStudent()


def compact_qwen3_bpe_and_init(
    init_pt: Path, cfg: Tgrnn02Config, tigress_dict_path: Path, zh_lm_path: Path,
    en_lexicon_path: Path | None = None, base_model_id: str = "Qwen/Qwen3-0.6B-Base",
    top_cjk_chars: int = 9500, top_en_words: int = 4000, cjk_merges_first: bool = False,
    use_period_bos_eos: bool = False, svd_project: bool = True, gqa_group_align: bool = False,
) -> Path:
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM

    init_pt.parent.mkdir(parents=True, exist_ok=True)
    if init_pt.exists():
        print(f"[Phase 1] Reusing existing init checkpoint: {init_pt}", flush=True)
        return init_pt

    t0 = time.perf_counter()
    assert shutil.disk_usage("/").free > 25 * 1024**3, "Insufficient free disk (<25 GB)"
    snapshot_download(repo_id=base_model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
    tok_data = json.loads(Path(hf_hub_download(repo_id=base_model_id, filename="tokenizer.json")).read_text(encoding="utf-8"))

    hf_vocab: dict[str, int] = tok_data["model"]["vocab"]
    merge_pairs = [(str(m[0]), str(m[1])) if isinstance(m, (list, tuple)) else (sp[0], sp[1]) for m in tok_data["model"]["merges"] if isinstance(m, (list, tuple)) or len(sp := str(m).split(" ")) == 2]
    piece_parents: dict[str, tuple[str, str, int]] = {}
    for rank, (lp, rp) in enumerate(merge_pairs):
        if (mp := lp + rp) in hf_vocab:
            piece_parents.setdefault(mp, (lp, rp, rank))

    char_weights, _, w_map = load_zh_lm_uxw(zh_lm_path)
    word_weights = [(w, word) for word, w in w_map.items() if 2 <= len(word) <= 4]
    for row in parse_rime_dict_rows(tigress_dict_path):
        if len(row) >= 2 and len(row[0]) == 1 and is_cjk_cp(ord(row[0])) and row[0] not in char_weights and row[1].isdigit():
            char_weights[row[0]] = math.log(max(1, int(row[1]))) - 20.0

    en_words = [parts[0].strip() for line in en_lexicon_path.read_text(encoding="utf-8").splitlines() if (parts := line.split("\t")) and parts[0] and not parts[0].startswith("#")] if (en_lexicon_path and en_lexicon_path.exists()) else []
    bytes_to_piece: dict[bytes, str] = {}
    for piece in hf_vocab:
        if (raw_b := qwen_piece_to_bytes(piece)) is not None:
            bytes_to_piece.setdefault(raw_b, piece)

    selected_pieces: list[str] = []
    selected_set: set[str] = set()
    cap_total = cfg.vocab_size - 3

    def add_with_closure(piece: str) -> None:
        stack, chain = [piece], []
        while stack:
            cur = stack.pop()
            if cur in selected_set or cur not in hf_vocab:
                continue
            chain.append(cur)
            if cur in piece_parents:
                lp, rp, _ = piece_parents[cur]
                stack.extend([rp, lp])
        for p in reversed(chain):
            if p not in selected_set and len(selected_pieces) < cap_total:
                selected_set.add(p)
                selected_pieces.append(p)

    def scan_merges(cap: int, allow_ascii: bool) -> None:
        for lp, rp in merge_pairs:
            if len(selected_pieces) >= cap:
                break
            mp = lp + rp
            if mp in selected_set or mp not in hf_vocab or (rb := qwen_piece_to_bytes(mp)) is None:
                continue
            try:
                txt = rb.decode("utf-8")
                keep = (all(ord(c) < 128 or is_cjk_cp(ord(c)) or c in _CJK_PUNCT for c in txt) if allow_ascii else (any(is_cjk_cp(ord(c)) for c in txt) and all(is_cjk_cp(ord(c)) or c in _CJK_PUNCT for c in txt)))
            except UnicodeDecodeError:
                keep = allow_ascii and len(rb) == 2 and (0xE4 <= rb[0] <= 0xE9)
            if keep:
                add_with_closure(mp)

    for b in range(256):
        bp = GPT2_B2U[b]
        assert bp in hf_vocab, f"Missing base byte {b} in Qwen3 vocab"
        selected_set.add(bp)
        selected_pieces.append(bp)

    for ch in (_CJK_PUNCT + ",.!?;:'\"()-_/0123456789 "):
        if (rb := ch.encode("utf-8")) in bytes_to_piece:
            add_with_closure(bytes_to_piece[rb])
    for ch, _ in sorted(char_weights.items(), key=lambda x: -x[1])[:top_cjk_chars]:
        if (rb := ch.encode("utf-8")) in bytes_to_piece:
            add_with_closure(bytes_to_piece[rb])
    if cjk_merges_first:
        scan_merges(cap_total - 6500, allow_ascii=False)

    w_cap, en_cap = ((cap_total - 5500, cap_total - 1500) if cjk_merges_first else (cap_total, cap_total))
    for _, w in sorted(word_weights, key=lambda x: -x[0]):
        if len(selected_pieces) >= w_cap:
            break
        if (rb := w.encode("utf-8")) in bytes_to_piece:
            add_with_closure(bytes_to_piece[rb])
    for ew in en_words[:top_en_words]:
        if len(selected_pieces) >= en_cap:
            break
        for variant in (ew, " " + ew, ew.lower(), " " + ew.lower()):
            if len(selected_pieces) < en_cap and (rb := variant.encode("utf-8")) in bytes_to_piece:
                add_with_closure(bytes_to_piece[rb])

    scan_merges(cap_total, allow_ascii=True)
    if len(selected_pieces) < cap_total:
        for piece, _ in sorted(hf_vocab.items(), key=lambda x: x[1]):
            if len(selected_pieces) >= cap_total:
                break
            if piece not in selected_set and qwen_piece_to_bytes(piece) is not None:
                add_with_closure(piece)
    selected_pieces = selected_pieces[:cap_total]
    assert len(selected_pieces) == cap_total

    eot_id = int(hf_vocab.get("<|endoftext|>", 151643))
    period_hf_id = int(hf_vocab[bytes_to_piece["。".encode("utf-8")]]) if "。".encode("utf-8") in bytes_to_piece else eot_id
    bos_hf_id = period_hf_id if use_period_bos_eos else eot_id

    vocab_bytes_list: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"]
    piece_to_new_id: dict[str, int] = {}
    qwen_ids_for_compact: list[int] = [eot_id, bos_hf_id, bos_hf_id]
    for piece in selected_pieces:
        nid = len(vocab_bytes_list)
        piece_to_new_id[piece] = nid
        raw_b = qwen_piece_to_bytes(piece)
        assert raw_b is not None
        vocab_bytes_list.append(raw_b)
        qwen_ids_for_compact.append(int(hf_vocab[piece]))

    compact_merges = [
        (l, r, m) for _, l, r, m in sorted(
            (piece_parents[p][2], piece_to_new_id[piece_parents[p][0]], piece_to_new_id[piece_parents[p][1]], nid)
            for p, nid in piece_to_new_id.items() if p in piece_parents and piece_parents[p][0] in piece_to_new_id and piece_parents[p][1] in piece_to_new_id
        )
    ]
    bpe_tok = ByteLevelBpeTokenizer(vocab_bytes_list, compact_merges, bos_id=BOS_ID, eos_id=EOS_ID)
    print(f"[Phase 1] Compact BPE ready: V={len(vocab_bytes_list)}, merges={len(compact_merges)}, single_cjk={len(bpe_tok.known_single_cjk)}", flush=True)

    dtype = torch.bfloat16 if (not svd_project or (torch.cuda.is_available() and torch.cuda.is_bf16_supported())) else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, low_cpu_mem_usage=True, device_map="cpu").eval()
    sd, idx_tensor = base_model.state_dict(), torch.tensor(qwen_ids_for_compact, dtype=torch.long)

    if not svd_project:
        tok_emb_init = sd["model.embed_tokens.weight"].to(torch.bfloat16)[idx_tensor].clone().contiguous()
        tok_emb_init[PAD_ID].zero_()
        init_layers = [
            {
                "attn_norm_w": sd[f"model.layers.{li}.input_layernorm.weight"].float().clone().contiguous(),
                "w_q": sd[f"model.layers.{li}.self_attn.q_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_k": sd[f"model.layers.{li}.self_attn.k_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_v": sd[f"model.layers.{li}.self_attn.v_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "q_norm_w": sd[f"model.layers.{li}.self_attn.q_norm.weight"].float().clone().contiguous(),
                "k_norm_w": sd[f"model.layers.{li}.self_attn.k_norm.weight"].float().clone().contiguous(),
                "w_o": sd[f"model.layers.{li}.self_attn.o_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "ffn_norm_w": sd[f"model.layers.{li}.post_attention_layernorm.weight"].float().clone().contiguous(),
                "w_gate": sd[f"model.layers.{li}.mlp.gate_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_up": sd[f"model.layers.{li}.mlp.up_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_down": sd[f"model.layers.{li}.mlp.down_proj.weight"].to(torch.bfloat16).clone().contiguous(),
            }
            for li in range(cfg.n_layers)
        ]
        final_norm_w = sd["model.norm.weight"].float().clone().contiguous()
    else:
        emb_sub = sd["model.embed_tokens.weight"].float()[idx_tensor]
        src_d, svd_dev = int(emb_sub.shape[1]), ("cuda" if torch.cuda.is_available() else "cpu")
        row_w = torch.linspace(2.0, 0.5, steps=cfg.vocab_size, dtype=torch.float32, device=svd_dev).unsqueeze(1)
        row_w[:3] = 1.5
        _, _, vh = torch.linalg.svd(emb_sub.to(svd_dev) * row_w, full_matrices=False)
        basis = vh[: cfg.d_model, :].T.cpu().contiguous()
        del vh, row_w
        if svd_dev == "cuda":
            torch.cuda.empty_cache()

        tok_emb_init = (emb_sub @ basis).contiguous()
        tok_emb_init[PAD_ID].zero_()
        n_src_layers = int(base_model.config.num_hidden_layers)
        src_indices = [int(round(i * (n_src_layers - 1) / max(1, cfg.n_layers - 1))) for i in range(cfg.n_layers)]
        scale_in = math.sqrt(float(src_d) / float(cfg.d_model))
        proj_norm = lambda w_src: torch.ones(cfg.d_model, dtype=torch.float32) * float(w_src.float().mean().clamp(0.5, 2.0))

        init_layers = []
        for li in src_indices:
            p = f"model.layers.{li}"
            qw, kw, vw, ow = (sd[f"{p}.self_attn.{n}_proj.weight"].float() for n in ("q", "k", "v", "o"))
            qnw, knw = sd[f"{p}.self_attn.q_norm.weight"].float(), sd[f"{p}.self_attn.k_norm.weight"].float()
            gw, uw, dw = (sd[f"{p}.mlp.{n}_proj.weight"].float() for n in ("gate", "up", "down"))
            src_hd = int(qnw.numel())
            hd_idx = torch.cat([torch.arange(0, cfg.head_dim // 2), torch.arange(src_hd // 2, src_hd // 2 + cfg.head_dim // 2)])
            if gqa_group_align:
                src_n_heads, src_n_kv = qw.shape[0] // src_hd, kw.shape[0] // src_hd
                src_kv_rep, dst_kv_rep = src_n_heads // src_n_kv, cfg.n_heads // cfg.n_kv_heads
                kv_sel = [int(i * src_n_kv // cfg.n_kv_heads) for i in range(cfg.n_kv_heads)]
                q_sel = [kvi * src_kv_rep + min(r, src_kv_rep - 1) for kvi in kv_sel for r in range(dst_kv_rep)]
            else:
                kv_sel, q_sel = list(range(cfg.n_kv_heads)), list(range(cfg.n_heads))
            q_heads = qw.view(-1, src_hd, src_d)[q_sel][:, hd_idx, :].reshape(cfg.q_dim, src_d)
            k_heads = kw.view(-1, src_hd, src_d)[kv_sel][:, hd_idx, :].reshape(cfg.kv_dim, src_d)
            v_heads = vw.view(-1, src_hd, src_d)[kv_sel][:, : cfg.head_dim, :].reshape(cfg.kv_dim, src_d)
            o_heads = ow.view(src_d, -1, src_hd)[:, q_sel, :][:, :, : cfg.head_dim].reshape(src_d, cfg.q_dim)
            top_ff = torch.topk(gw.norm(dim=1) * uw.norm(dim=1) * dw.norm(dim=0), k=cfg.d_ff, largest=True).indices.sort().values
            init_layers.append({
                "attn_norm_w": proj_norm(sd[f"{p}.input_layernorm.weight"]),
                "w_q": ((q_heads @ basis) * scale_in).contiguous(), "w_k": ((k_heads @ basis) * scale_in).contiguous(), "w_v": ((v_heads @ basis) * scale_in).contiguous(),
                "q_norm_w": qnw[hd_idx].clone().contiguous(), "k_norm_w": knw[hd_idx].clone().contiguous(), "w_o": (basis.T @ o_heads).contiguous(),
                "ffn_norm_w": proj_norm(sd[f"{p}.post_attention_layernorm.weight"]),
                "w_gate": ((gw[top_ff] @ basis) * scale_in).contiguous(), "w_up": ((uw[top_ff] @ basis) * scale_in).contiguous(), "w_down": (basis.T @ dw[:, top_ff]).contiguous(),
            })
        final_norm_w = proj_norm(sd["model.norm.weight"])

    del base_model, sd
    gc.collect()
    torch.save({
        "cfg": cfg.__dict__, "vocab_bytes_list": vocab_bytes_list, "compact_merges": compact_merges,
        "qwen_ids_for_compact": qwen_ids_for_compact, "period_hf_id": period_hf_id, "tok_emb": tok_emb_init,
        "layers": init_layers, "final_norm_w": final_norm_w,
        "snlm_w_z": torch.zeros(cfg.d_model, dtype=torch.float32), "snlm_b_z": float(math.log(cfg.vocab_size)),
    }, init_pt)
    print(f"[Phase 1] Saved init checkpoint -> {init_pt} in {time.perf_counter() - t0:.1f}s", flush=True)
    return init_pt


def stage2_max_cand_gap(is_5g: bool, is_2code: bool, alpha: float, lambda_s1: float) -> float:
    """Match `crates/tiger-core/src/decoder.rs::maybe_rerank_with_neural_with_opts`."""
    if is_2code:
        return 10.5
    if is_5g:
        return min(max(18.0 * alpha * (1.0 - lambda_s1), 3.6), 5.5)
    return 5.5


def filter_eligible_candidates(row: dict[str, Any], max_k: int = 24, max_gap: float = 10.5, min_keep: int = 8) -> list[dict[str, Any]]:
    cands = row.get("candidates", [])[:max_k]
    if len(cands) < 2:
        return []
    top0, exp_alts = float(cands[0]["total_score"]), parse_expected_alts(row.get("expected", []))
    return [c for ci, c in enumerate(cands) if ci < min_keep or strip_spaces(c["text"]) in exp_alts or (top0 - float(c["total_score"])) <= max_gap]


def collect_tgrnn02_distill_queries(
    distill_paths: Sequence[Path], max_k: int = 16, left_anchor: str = "。，",
    filter_ambiguous: bool = False, max_rows_per_file: Sequence[int] | None = None,
) -> dict[str, tuple[str, str, bool]]:
    queries: dict[str, tuple[str, str, bool]] = {}
    for dp_idx, dp in enumerate(distill_paths):
        if not dp.exists():
            continue
        row_cap = max_rows_per_file[dp_idx] if max_rows_per_file is not None else 10**9
        kept = 0
        with open_maybe_gz(dp) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cands = filter_eligible_candidates(row, max_k=max_k) if filter_ambiguous else row.get("candidates", [])[:max_k]
                if len(cands) < 2 or (filter_ambiguous and (float(cands[0]["total_score"]) - float(cands[1]["total_score"])) >= 6.5):
                    continue
                kept += 1
                if kept > row_cap:
                    break
                comm = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
                for c in cands:
                    if ctext := normalize_bpe_text(c["text"]):
                        need_eos = not bool(c.get("has_incomplete_tail", False))
                        queries.setdefault(f"{ctx_prefix}\t{ctext}\t{int(need_eos)}", (ctx_prefix, ctext, need_eos))
    return queries


def score_nbest_with_teacher(
    cache_gz: Path, distill_paths: Sequence[Path], teacher_id: str = "auto", max_k: int = 16,
    batch_size: int = 0, left_anchor: str = "。，", filter_ambiguous: bool = False,
    max_rows_per_file: Sequence[int] | None = None,
) -> Path:
    import torch

    queries = collect_tgrnn02_distill_queries(distill_paths, max_k=max_k, left_anchor=left_anchor, filter_ambiguous=filter_ambiguous, max_rows_per_file=max_rows_per_file)
    total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
    if teacher_id == "auto":
        teacher_id = "Qwen/Qwen3-14B-Base" if total_vram >= 35 * 1024**3 else ("Qwen/Qwen3-8B-Base" if total_vram >= 20 * 1024**3 else "Qwen/Qwen3-4B-Base")
    if batch_size <= 0:
        batch_size = 96 if total_vram >= 35 * 1024**3 else 32
    score_queries_to_resumable_cache(queries, cache_gz, teacher_id=teacher_id, batch_size=batch_size, left_anchor=left_anchor, closure_token="。", load_in_4bit=False, cleanup_hf_glob="models--Qwen--Qwen3-14B*")
    return cache_gz


def build_or_load_bpe_corpus(
    ckpt_dir: Path, vocab_bytes_list: Sequence[bytes], compact_merges: Sequence[tuple[int, int, int]],
    blocklist_gz: Path, hufu_decontam_txt: Path | None, target_rows: int = 2_400_000,
    pack_len: int = 64, seed: int = 42, corpus_prefix: str = "bpe_corpus",
    repack_from_ckpt: Path | None = None, save_sents_sample: bool = True,
) -> tuple[Path, Path]:
    from datasets import load_dataset
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npy_path, sents_gz = ckpt_dir / f"{corpus_prefix}_{target_rows // 1000}k.npy", ckpt_dir / "clean_sents_2code_sample.txt.gz"
    if npy_path.exists() and (not save_sents_sample or sents_gz.exists()):
        print(f"[Corpus] Reusing packed BPE corpus: {npy_path}", flush=True)
        return npy_path, sents_gz

    if repack_from_ckpt is not None:
        npy_8l, init_8l, sents_8l = repack_from_ckpt / f"bpe_corpus_{target_rows // 1000}k.npy", repack_from_ckpt / "phase1_svd_init.pt", repack_from_ckpt / "clean_sents_2code_sample.txt.gz"
        if npy_8l.exists() and init_8l.exists() and sents_8l.exists():
            t0 = time.perf_counter()
            vb8: list[bytes] = torch.load(init_8l, map_location="cpu", weights_only=False)["vocab_bytes_list"]
            src_arr = np.load(npy_8l, mmap_mode="r")
            dst_arr = np.full((src_arr.shape[0], pack_len), PAD_ID, dtype=np.uint16)
            rust_tok, out_idx = build_fast_rust_bpe_encoder(vocab_bytes_list, compact_merges), 0
            for off in range(0, src_arr.shape[0], 16384):
                texts = [b"".join(vb8[int(tid)] for tid in row if int(tid) >= 3).decode("utf-8", errors="ignore") for row in np.asarray(src_arr[off : off + 16384])]
                for enc in rust_tok.encode_batch(texts):
                    if 2 <= len(enc.ids) <= pack_len - 2:
                        seq = [BOS_ID] + enc.ids + [EOS_ID]
                        dst_arr[out_idx, : len(seq)] = seq
                        out_idx += 1
            np.save(npy_path, dst_arr[:out_idx])
            if save_sents_sample:
                shutil.copyfile(sents_8l, sents_gz)
            print(f"[Corpus] Repacked {out_idx:,} rows -> {npy_path} in {time.perf_counter() - t0:.1f}s", flush=True)
            return npy_path, sents_gz

    t0 = time.perf_counter()
    bl_lines, bl_5g = load_decontam_blocklist(blocklist_gz)
    try:
        rust_tok = build_fast_rust_bpe_encoder(vocab_bytes_list, compact_merges)
    except ImportError:
        rust_tok = None
    py_tok = ByteLevelBpeTokenizer(vocab_bytes_list, compact_merges) if rust_tok is None else None

    rng = random.Random(seed)
    arr = np.full((target_rows, pack_len), PAD_ID, dtype=np.uint16)
    row_idx, sample_sents, seen_hashes, buf_texts = 0, [], set(), []

    def flush_buf() -> None:
        nonlocal row_idx, buf_texts
        if not buf_texts or row_idx >= target_rows:
            buf_texts = []
            return
        tok_lists = [e.ids for e in rust_tok.encode_batch(buf_texts)] if rust_tok is not None else [py_tok.encode(t) for t in buf_texts]  # type: ignore[union-attr]
        prev_toks: list[int] | None = None
        for toks in tok_lists:
            if row_idx >= target_rows:
                break
            if 3 <= len(toks) <= pack_len - 2:
                seq = ([BOS_ID] + prev_toks[-16:] + toks + [EOS_ID]) if (prev_toks and rng.random() < 0.28 and len(prev_toks) + len(toks) <= pack_len - 2) else ([BOS_ID] + toks + [EOS_ID])
                arr[row_idx, : len(seq)] = seq[:pack_len]
                row_idx += 1
                prev_toks = toks
        buf_texts = []

    def ingest_doc(text: str, goal: int) -> None:
        if not text or row_idx >= goal:
            return
        for raw_s in SENT_SPLIT_RE.split(URL_RE.sub("", CODE_FENCE_RE.sub("", text))):
            if row_idx + len(buf_texts) >= goal + 4096:
                flush_buf()
                if row_idx >= goal:
                    return
            s = normalize_bpe_text(raw_s)
            if len(s) < 5 or len(s) > 80 or ASSISTANT_HONORIFIC_RE.search(s):
                continue
            cjk_n = sum(1 for c in s if is_cjk_cp(ord(c)))
            if cjk_n < 4 or cjk_n < int(0.45 * len(s)):
                continue
            h64 = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
            if h64 in seen_hashes or is_contaminated(s, bl_lines, bl_5g):
                continue
            seen_hashes.add(h64)
            if save_sents_sample and len(sample_sents) < 200_000 and 6 <= cjk_n <= 28 and cjk_n == len(s):
                sample_sents.append(s)
            buf_texts.append(s)
            if len(buf_texts) >= 8192:
                flush_buf()
                if row_idx >= goal:
                    return

    if hufu_decontam_txt is not None and hufu_decontam_txt.exists():
        for line in hufu_decontam_txt.read_text(encoding="utf-8").splitlines():
            ingest_doc(line, target_rows)
        flush_buf()

    specs = [
        ("opencsg/Fineweb-Edu-Chinese-V2.1", int(target_rows * 0.50), ["text"]),
        ("BelleGroup/train_2M_CN", int(target_rows * 0.28), ["instruction", "output"]),
        ("Skywork/SkyPile-150B", int(target_rows * 0.22), ["text"]),
        ("opencsg/Fineweb-Edu-Chinese-V2.1", target_rows, ["text"]),
    ]
    for ds_name, quota, cols in specs:
        if row_idx >= target_rows:
            break
        goal = min(target_rows, row_idx + quota)
        try:
            for ex in load_dataset(ds_name, split="train", streaming=True):
                if row_idx >= goal:
                    break
                ingest_doc("\n".join(str(ex.get(c, "")) for c in cols if ex.get(c)), goal)
            flush_buf()
            print(f"[Corpus] {ds_name}: {row_idx:,}/{target_rows:,} ({time.perf_counter() - t0:.1f}s)", flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"[Corpus] Warning streaming {ds_name}: {exc}", flush=True)

    arr = arr[:row_idx][np.random.default_rng(seed).permutation(row_idx)]
    np.save(npy_path, arr)
    if save_sents_sample:
        with gzip.open(sents_gz, "wt", encoding="utf-8") as f:
            f.write("".join(s + "\n" for s in sample_sents))
    return npy_path, sents_gz


def run_online_kl_distill(
    out_pt: Path, resume_pt: Path, student_payload: dict[str, Any], qwen_ids_for_compact: Sequence[int],
    corpus_npy: Path, cfg: Tgrnn02Config, online_teacher_id: str = "auto", steps: int = 6000,
    batch_size: int = 128, lr_max: float = 1.0e-3, lr_min: float = 1.0e-4, kd_temp: float = 1.5,
    emb_lr_mult: float = 1.0, grad_clip: float = 1.0, save_bf16: bool = False, tag: str = "Phase 3",
) -> Path:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    if out_pt.exists():
        print(f"[{tag}] Reusing distilled checkpoint: {out_pt}", flush=True)
        return out_pt

    cdtype, low_vram = get_compute_dtype(), is_t4_or_low_vram()
    if online_teacher_id == "auto":
        total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
        online_teacher_id = "Qwen/Qwen3-8B-Base" if total_vram >= 30 * 1024**3 else ("Qwen/Qwen3-4B-Base" if total_vram >= 20 * 1024**3 else "Qwen/Qwen3-0.6B-Base")
    grad_accum = (1 if "0.6B" in online_teacher_id else 2) if low_vram else 1
    if low_vram:
        batch_size = min(batch_size, 48 if "0.6B" in online_teacher_id else 24)
    elif "8B" in online_teacher_id or "4B" in online_teacher_id:
        batch_size = min(batch_size, 128)

    snapshot_download(repo_id=online_teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
    student = build_student_module(student_payload, cfg, grad_checkpoint=(low_vram and cfg.d_model >= 1024)).cuda()
    qwen_map = torch.tensor(qwen_ids_for_compact, dtype=torch.long, device="cuda")

    teacher = AutoModelForCausalLM.from_pretrained(online_teacher_id, dtype=cdtype, low_cpu_mem_usage=True, device_map="cuda").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_lm_sub = teacher.lm_head.weight.detach()[qwen_map].to(cdtype).contiguous()
    if not getattr(teacher.config, "tie_word_embeddings", False):
        teacher.lm_head = torch.nn.Identity()
        torch.cuda.empty_cache()

    data = np.load(corpus_npy, mmap_mode="r")
    n_rows = data.shape[0]
    param_groups = (
        [{"params": [p for n, p in student.named_parameters() if n != "tok_emb"], "lr": lr_max, "lr_mult": 1.0}, {"params": [student.tok_emb], "lr": lr_max * emb_lr_mult, "lr_mult": emb_lr_mult}]
        if emb_lr_mult != 1.0 else student.parameters()
    )
    optimizer = torch.optim.AdamW(param_groups, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=(cdtype == torch.float16))

    start_step, default_z_anchor = 0, float(math.log(cfg.vocab_size))
    c_z_anchor = default_z_anchor
    if resume_pt.exists():
        r_ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        student.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in r_ck["student"].items()})
        if "opt" in r_ck and not save_bf16:
            optimizer.load_state_dict(r_ck["opt"])
        loaded_anchor = float(r_ck.get("c_z_anchor", default_z_anchor))
        start_step, c_z_anchor = int(r_ck["step"]), (loaded_anchor if math.isfinite(loaded_anchor) else default_z_anchor)
        del r_ck
        gc.collect()

    use_snlm_anchor = not bool(cfg.arch_flags & FLAG_EXACT_LOG_Z)
    rng, warmup_steps = np.random.default_rng(42 + start_step), min(300, max(50, steps // 20))
    t0 = last_save = time.perf_counter()

    for step in range(start_step + 1, steps + 1):
        lr = lr_max * (step / warmup_steps) if step <= warmup_steps else (lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, steps - warmup_steps))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        optimizer.zero_grad(set_to_none=True)
        ce_disp = kl_disp = zm_disp = 0.0
        for _ in range(grad_accum):
            seqs = torch.from_numpy(np.asarray(data[rng.integers(0, n_rows, size=batch_size)], dtype=np.int64)).cuda()
            inp, tgt = seqs[:, :-1], seqs[:, 1:]
            valid_flat = (tgt != PAD_ID).reshape(-1)
            with torch.no_grad():
                t_hid = teacher.model(input_ids=qwen_map[inp], attention_mask=(inp != PAD_ID).long(), use_cache=False).last_hidden_state
            hf, emb_w = student.forward_hidden(inp, qat=False, compute_dtype=cdtype)

            hf_v, th_v, tgt_v = hf.reshape(-1, cfg.d_model)[valid_flat].float(), t_hid.reshape(-1, t_hid.shape[-1])[valid_flat], tgt.reshape(-1)[valid_flat]
            pz_v = F.linear(hf_v, student.snlm_w_z.unsqueeze(0)).squeeze(-1) + student.snlm_b_z
            m_tok, chunk, emb_f = hf_v.shape[0], (512 if low_vram else 1024), emb_w.float()
            ce_s = kl_s = mz_s = vz_s = torch.zeros((), device="cuda", dtype=torch.float32)
            z_mean_acc = 0.0
            for off in range(0, m_tok, chunk):
                sl_s = F.linear(hf_v[off : off + chunk], emb_f)
                with torch.no_grad():
                    sl_t = F.linear(th_v[off : off + chunk], t_lm_sub).float()
                sl_y, sl_pz = tgt_v[off : off + chunk], pz_v[off : off + chunk]
                log_z = torch.logsumexp(sl_s, dim=-1)
                z_mean_acc += float(log_z.detach().sum().item())
                ce_s = ce_s + (log_z - sl_s.gather(1, sl_y.unsqueeze(1)).squeeze(1)).sum()
                log_p_s = (sl_s / kd_temp) - torch.logsumexp(sl_s / kd_temp, dim=-1, keepdim=True)
                log_p_t = (sl_t / kd_temp) - torch.logsumexp(sl_t / kd_temp, dim=-1, keepdim=True)
                kl_s = kl_s + (log_p_t.exp() * (log_p_t - log_p_s)).sum() * (kd_temp * kd_temp)
                mz_s = mz_s + (sl_pz - log_z.detach()).pow(2).sum()
                if use_snlm_anchor:
                    vz_s = vz_s + (log_z - c_z_anchor).pow(2).sum()

            denom = float(max(1, m_tok))
            z_mean_val = z_mean_acc / denom
            if use_snlm_anchor and step <= warmup_steps and math.isfinite(z_mean_val):
                c_z_anchor = 0.98 * c_z_anchor + 0.02 * z_mean_val
            step_loss = 0.30 * (ce_s / denom) + 0.70 * (kl_s / denom) + 0.45 * (mz_s / denom)
            if use_snlm_anchor:
                step_loss = step_loss + 0.04 * (vz_s / denom)
            scaler.scale(step_loss / grad_accum).backward()
            ce_disp += float(ce_s.detach() / denom) / grad_accum
            kl_disp += float(kl_s.detach() / denom) / grad_accum
            zm_disp += float(mz_s.detach() / denom) / grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        now = time.perf_counter()
        if step == 1 or step % 200 == 0 or step == steps:
            print(f"[{tag}] step {step:5d}/{steps} | ce={ce_disp:.3f} kl={kl_disp:.3f} z_mse={zm_disp:.4f} lr={lr:.2e} | {(now - t0) / 60:.1f}m", flush=True)
        if now - last_save >= 120.0:
            sd_save = {k: (v.detach().cpu().to(torch.bfloat16) if (save_bf16 and v.is_floating_point() and v.ndim >= 2) else v.detach().cpu()) for k, v in student.state_dict().items()}
            torch.save({"student": sd_save, "step": step, "c_z_anchor": c_z_anchor, **({} if save_bf16 else {"opt": optimizer.state_dict()})}, resume_pt)
            last_save = now

    sd_out = {k: (v.detach().cpu().to(torch.bfloat16) if (save_bf16 and v.is_floating_point() and v.ndim >= 2) else v.detach().cpu()) for k, v in student.state_dict().items()}
    torch.save({"student": sd_out, "c_z_anchor": c_z_anchor}, out_pt)
    resume_pt.unlink(missing_ok=True)
    del teacher, t_lm_sub, student, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return out_pt


def eval_and_calibrate_tgrnn02(
    student, bpe_tok: ByteLevelBpeTokenizer, nbest_path: Path, top_k: int = 24,
    is_5g: bool = True, is_2code: bool = False, fixed_bos_scale: float | None = None,
    use_exact_z: bool = False, qat: bool = True, bo_gate: float | None = None,
) -> tuple[dict[str, float], int, int, int, int]:
    import torch

    max_gate_needed = (7.0 if is_2code else 4.5) if use_exact_z else (3.8 if is_2code else 3.2)
    pre_max_cand_gap = 10.5 if is_2code else 5.5
    rows, uniq_map, uniq_list = [], {}, []
    with open_maybe_gz(nbest_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = r.get("candidates", [])[:top_k]
            if not cands:
                continue
            comm, exp_alts, top0_s1 = (r.get("committed_prefix", "") or ""), parse_expected_alts(r.get("expected", [])), float(cands[0]["total_score"])
            need_score_row = len(cands) >= 2 and not bool(cands[0].get("has_incomplete_tail", False)) and (top0_s1 - float(cands[1]["total_score"])) < max_gate_needed
            c_items = []
            for ci_idx, c in enumerate(cands):
                txt, ne, s1_val = c["text"], not bool(c.get("has_incomplete_tail", False)), float(c["total_score"])
                if need_score_row and (ci_idx == 0 or (ne and (top0_s1 - s1_val) <= pre_max_cand_gap)):
                    fseq, clen, hempty = bpe_tok.frame_sequence(comm, txt, max_seq_len=64, include_eos=ne)
                    uk, has_eos = (comm, normalize_bpe_text(txt), ne, len(fseq)), (ne and len(fseq) >= 2 and fseq[-1] == EOS_ID)
                    if uk not in uniq_map:
                        uniq_map[uk] = len(uniq_list)
                        uniq_list.append((fseq, clen, has_eos))
                    uid, bpe_len = uniq_map[uk], max(0, len(fseq) - clen - int(has_eos))
                else:
                    uid, hempty, bpe_len = -1, not bool(comm), 0
                c_items.append({
                    "uid": uid, "hist_empty": hempty, "s1_total": s1_val, "lm1": float(c.get("lm_score", 0.0)),
                    "len_units": float(bpe_len), "is_gold": strip_spaces(txt) in exp_alts,
                    "has_incomplete_tail": bool(c.get("has_incomplete_tail", False)),
                    "jx_locked": ci_idx >= 1 and is_unlocked_jx_ni_nin_flip(cands[0], c),
                })
            rows.append(c_items)

    m_uniq = len(uniq_list)
    first_lp, rest_ll, eos_lp = np.zeros(m_uniq, dtype=np.float64), np.zeros(m_uniq, dtype=np.float64), np.zeros(m_uniq, dtype=np.float64)
    order = sorted(range(m_uniq), key=lambda idx: len(uniq_list[idx][0]))
    bs, cdtype = ((64 if is_t4_or_low_vram() else 128) if use_exact_z else 256), (get_compute_dtype() if use_exact_z else torch.float32)

    with (student.eval_quantized_snapshot() if qat else contextlib.nullcontext()), torch.inference_mode():
        for off in range(0, m_uniq, bs):
            sub_idx = order[off : off + bs]
            max_l = max(2, max((len(uniq_list[i][0]) for i in sub_idx), default=2))
            ids_t = torch.full((len(sub_idx), max_l), PAD_ID, dtype=torch.long, device="cuda")
            amask = torch.zeros((len(sub_idx), max_l - 1), dtype=torch.bool, device="cuda")
            for bi, u_i in enumerate(sub_idx):
                sq, clen, _ = uniq_list[u_i]
                if len(sq) >= 2 and clen > 0:
                    ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                    amask[bi, clen - 1 : len(sq) - 1] = True
            step_lps = (
                student.exact_z_active_logprobs(ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=cdtype, row_chunk=512)
                if use_exact_z else student.snlm_step_logprobs(ids_t[:, :-1], ids_t[:, 1:], qat=False, compute_dtype=torch.float32)
            ).cpu().numpy()
            for bi, u_i in enumerate(sub_idx):
                sq, clen, has_eos = uniq_list[u_i]
                if len(sq) >= 2 and clen > 0:
                    lps = step_lps[bi, clen - 1 : len(sq) - 1]
                    core = lps[:-1] if (has_eos and len(lps) >= 1) else lps
                    if has_eos and len(lps) >= 1:
                        eos_lp[u_i] = float(lps[-1])
                    if len(core) >= 1:
                        first_lp[u_i], rest_ll[u_i] = float(core[0]), float(np.sum(core[1:]))

    n_rows, max_c = len(rows), max((len(r) for r in rows), default=1)
    s1_tot = np.full((n_rows, max_c), -1e9, dtype=np.float64)
    lm1_arr, len_arr = np.zeros((n_rows, max_c), dtype=np.float64), np.zeros((n_rows, max_c), dtype=np.float64)
    f_lp_arr, r_ll_arr, e_lp_arr = np.zeros((n_rows, max_c), dtype=np.float64), np.zeros((n_rows, max_c), dtype=np.float64), np.zeros((n_rows, max_c), dtype=np.float64)
    hempty_arr, gold_arr, valid_arr, tail_arr, jx_arr = (np.zeros((n_rows, max_c), dtype=np.bool_) for _ in range(5))

    for ri, c_items in enumerate(rows):
        for ci_idx, ci in enumerate(c_items):
            uid = ci["uid"]
            s1_tot[ri, ci_idx], lm1_arr[ri, ci_idx], len_arr[ri, ci_idx] = ci["s1_total"], ci["lm1"], ci["len_units"]
            if uid >= 0:
                f_lp_arr[ri, ci_idx], r_ll_arr[ri, ci_idx], e_lp_arr[ri, ci_idx] = first_lp[uid], rest_ll[uid], eos_lp[uid]
            hempty_arr[ri, ci_idx], gold_arr[ri, ci_idx], valid_arr[ri, ci_idx], tail_arr[ri, ci_idx], jx_arr[ri, ci_idx] = ci["hist_empty"], ci["is_gold"], True, ci["has_incomplete_tail"], ci["jx_locked"]

    s1_chan_seg = s1_tot - lm1_arr
    s1_drop = s1_tot[:, :1] - s1_tot
    base_elig = valid_arr & (~tail_arr) & (~jx_arr)
    s1_gap = np.where(valid_arr[:, 1], s1_tot[:, 0] - s1_tot[:, 1], 1e9) if max_c >= 2 else np.full(n_rows, 1e9)
    can_rerank, s1_gold = (valid_arr.sum(axis=1) >= 2) & (~tail_arr[:, 0]), gold_arr[:, 0]
    has_c1 = valid_arr[:, 1] if max_c >= 2 else False
    s1_margin_loss = np.where(s1_gold, np.where(has_c1, np.log1p(np.exp(np.clip(-s1_gap, -20.0, 20.0))), 0.0), np.where(has_c1, 2.0, 0.0))

    if use_exact_z:
        alphas = [0.36, 0.48, 0.60, 0.72, 0.84, 0.96] if is_2code else ([0.22, 0.32, 0.44, 0.56, 0.68] if is_5g else [0.20, 0.30, 0.42, 0.54, 0.66])
        lambdas, gammas = [0.10, 0.18, 0.25, 0.32, 0.40], [-0.15, -0.06, 0.0, 0.06, 0.12]
        eos_ws = [-0.50, -0.30, -0.15, 0.0, 0.15, 0.30] if is_2code else [-0.35, -0.15, 0.0, 0.15, 0.30]
        bos_scales = [float(fixed_bos_scale)] if fixed_bos_scale is not None else ([0.75, 0.85, 0.95, 1.0] if is_2code else [0.85, 1.0])
        gates = [2.4, 3.2, 4.2, 5.5, 7.0] if is_2code else [1.8, 2.4, 3.2, 4.5]
    else:
        alphas = [0.25, 0.36, 0.46, 0.56, 0.68] if is_2code else ([0.20, 0.28, 0.36, 0.45] if is_5g else [0.16, 0.22, 0.30, 0.38])
        lambdas, gammas = ([0.0, 0.06, 0.12, 0.18] if is_2code else [0.08, 0.15, 0.22]), [-0.26, -0.20, -0.14, -0.08, -0.03, 0.03]
        eos_ws = [-0.45, -0.25, -0.10, 0.05, 0.20, 0.32] if is_2code else [-0.35, -0.20, -0.08, 0.05, 0.18, 0.28]
        bos_scales = [float(fixed_bos_scale)] if fixed_bos_scale is not None else ([0.35, 0.55, 0.80, 1.0] if is_2code else [0.55, 1.0])
        gates = [2.0, 2.3, 2.6, 3.0, 3.6] if is_2code else [1.8, 2.2, 2.6, 3.0]

    best_key, best_cfg, best_rescues, best_regs = (-1, -1e18), {}, 0, 0
    row_idx_arr, gate_masks = np.arange(n_rows), [(gt, can_rerank & (s1_gap < gt)) for gt in gates]
    resolved_bo = float(bo_gate if bo_gate is not None else (1.40 if (use_exact_z and is_2code) else (1.10 if is_5g else 0.0)))

    for bsc in bos_scales:
        cll = np.where(hempty_arr, bsc, 1.0) * f_lp_arr + r_ll_arr + e_lp_arr
        for lam in lambdas:
            oml = 1.0 - lam
            base_lm = s1_chan_seg + oml * lm1_arr
            for alp in alphas:
                cand_gap = stage2_max_cand_gap(is_5g, is_2code, alp, lam)
                elig = base_elig & (s1_drop <= cand_gap)
                elig[:, 0] = valid_arr[:, 0]
                has_rival = elig.sum(axis=1) >= 2
                oml_alp_cll = base_lm + (oml * alp) * cll
                for ew in eos_ws:
                    with_eos = oml_alp_cll + ew * e_lp_arr
                    for gam in gammas:
                        f_mat = np.where(elig, with_eos + gam * len_arr, -1e18)
                        rr_gold = gold_arr[row_idx_arr, np.argmax(f_mat, axis=1)]
                        gold_f, rival_f = np.max(np.where(elig & gold_arr, f_mat, -1e18), axis=1), np.max(np.where(elig & (~gold_arr), f_mat, -1e18), axis=1)
                        rr_loss = np.where((gold_f > -1e17) & (rival_f > -1e17), np.log1p(np.exp(np.clip(rival_f - gold_f, -20.0, 20.0))), 0.0)
                        for gt, base_active in gate_masks:
                            active = base_active & has_rival
                            hits = int(np.sum(np.where(active, rr_gold, s1_gold)))
                            rescues, regs = int(np.sum(active & rr_gold & (~s1_gold))), int(np.sum(active & (~rr_gold) & s1_gold))
                            cand_key = (hits, (-regs * 0.25 if use_exact_z else 0.0) - float(np.sum(np.where(active, rr_loss, s1_margin_loss))))
                            if cand_key > best_key:
                                best_key, best_rescues, best_regs = cand_key, rescues, regs
                                best_cfg = {"alpha": alp, "lambda_s1": lam, "eos_w": ew, "char_gamma": gam, "gate_tau": gt, "bos_scale": bsc, "bo_gate": resolved_bo}
    return best_cfg, best_key[0], n_rows, best_rescues, best_regs


def pack_nbest_lattices(
    distill_path: Path, teacher_scores: dict[str, list[float]], bpe_tok: ByteLevelBpeTokenizer,
    max_k: int = 16, t_nb: int = 48, left_anchor: str = "。，", filter_ambiguous: bool = False,
    include_cer: bool = False, eos_weight: float = 0.35, alpha_fuse: float = 0.40,
) -> dict[str, Any] | None:
    if not distill_path.exists():
        return None
    rows = []
    with open_maybe_gz(distill_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = filter_eligible_candidates(r, max_k=max_k) if filter_ambiguous else r.get("candidates", [])[:max_k]
            if len(cands) < 2:
                continue
            comm = r.get("committed_prefix", "") or ""
            ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
            exp_alts = parse_expected_alts(r.get("expected", []))
            ref_list = sorted(exp_alts) if include_cer else []
            seqs, clens, eos_flags, t_sc, s1_sc, cers, gold_idx, ok = [], [], [], [], [], [], -1, True
            for ci, c in enumerate(cands):
                ctext, need_eos = normalize_bpe_text(c["text"]), not bool(c.get("has_incomplete_tail", False))
                tsc = teacher_scores.get(f"{ctx_prefix}\t{ctext}\t{int(need_eos)}")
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
                t_sc.append(float(tsc[0]) + (eos_weight * float(tsc[1]) if need_eos else 0.0))
                s1_sc.append(float(c["total_score"]))
                clean_c = strip_spaces(c["text"])
                if gold_idx < 0 and clean_c in exp_alts:
                    gold_idx = ci
                if include_cer:
                    cers.append(float(min((char_edit_distance(clean_c, ref) / max(1, len(ref)) for ref in ref_list), default=0.0)))
            if ok:
                rows.append((seqs, clens, eos_flags, t_sc, s1_sc, cers, gold_idx, 2.0 if (gold_idx > 0 or (s1_sc[0] - s1_sc[1]) < 3.0) else 1.0))

    m_rows = len(rows)
    if m_rows == 0:
        return None
    ids = np.full((m_rows, max_k, t_nb), PAD_ID, dtype=np.uint16 if include_cer else np.int64)
    step_w = np.zeros((m_rows, max_k, t_nb - 1), dtype=np.float16 if include_cer else np.float32)
    t_arr, s1_arr = np.full((m_rows, max_k), -1e9, dtype=np.float32), np.full((m_rows, max_k), -1e9, dtype=np.float32)
    cer_arr, mask = np.zeros((m_rows, max_k), dtype=np.float16), np.zeros((m_rows, max_k), dtype=np.bool_)
    gold, q_w = np.full((m_rows,), -1, dtype=np.int64), np.ones((m_rows,), dtype=np.float32)

    for i, (seqs, clens, eos_flags, t_sc, s1_sc, cers, g_idx, qw) in enumerate(rows):
        gold[i], q_w[i] = g_idx, qw
        for k_i, (sq, cl, ne, ts, s1s) in enumerate(zip(seqs, clens, eos_flags, t_sc, s1_sc)):
            ids[i, k_i, : len(sq)] = sq
            st, en = max(0, cl - 1), len(sq) - 1
            if en > st:
                step_w[i, k_i, st:en] = 1.0
                if ne and sq[-1] == EOS_ID:
                    step_w[i, k_i, en - 1] = 0.25 if include_cer else 0.20
                if not include_cer and cl == 1 and (en - st) > 1:
                    step_w[i, k_i, st] = 0.45
            t_arr[i, k_i], s1_arr[i, k_i], mask[i, k_i] = ts, s1s, True
            if include_cer:
                cer_arr[i, k_i] = cers[k_i]
    print(f"[Pack] Packed {m_rows:,} lattices from {distill_path.name} (K={max_k})", flush=True)
    return {"ids": ids, "step_w": step_w, "t_sc": t_arr, "s1_sc": s1_arr, "cer": cer_arr, "mask": mask, "gold": gold, "q_w": q_w, "alpha_fuse": alpha_fuse}


def run_snlm_qat_soup_export(
    work_dir: Path, init_pt: Path, distilled_pt: Path, corpus_npy: Path, sents_gz: Path,
    teacher_cache_gz: Path, distill_specs: Sequence[tuple[Path, float]], tigress_dict_path: Path,
    zh_lm_path: Path, dev_paths: dict[str, Path], out_bin: Path, out_report: Path,
    cfg: Tgrnn02Config, steps_per_parent: int = 2000, ckpt_suffix: str = "", model_name: str = "Tiger-Qwen-BPE-8L",
) -> Path:
    import torch
    import torch.nn.functional as F

    payload = torch.load(init_pt, map_location="cpu", weights_only=False)
    d_ck = torch.load(distilled_pt, map_location="cpu", weights_only=False)
    c_z_anchor = float(d_ck.get("c_z_anchor", math.log(cfg.vocab_size)))
    bpe_tok = ByteLevelBpeTokenizer(payload["vocab_bytes_list"], payload["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)

    with gzip.open(teacher_cache_gz, "rt", encoding="utf-8") as f:
        teacher_scores = json.load(f)
    packed_regimes = [(pk, w) for p, w in distill_specs if (pk := pack_nbest_lattices(p, teacher_scores, bpe_tok, max_k=16, t_nb=48)) is not None]
    del teacher_scores
    gc.collect()
    assert packed_regimes, "No N-best distillation splits packed!"

    char2code, code2chars = build_tiger_2code_confusions(tigress_dict_path, zh_lm_path)
    with gzip.open(sents_gz, "rt", encoding="utf-8") as f:
        clean_sents = [ln.strip() for ln in f if 6 <= len(ln.strip()) <= 28]
    md_sents: list[str] = []
    for md_cand in (work_dir / "multidomain_24k_decontam.txt.gz", work_dir / "multidomain_24k_decontam.txt"):
        if md_cand.exists():
            with open_maybe_gz(md_cand) as f:
                md_sents = [ln.strip() for ln in f if 6 <= len(ln.strip()) <= 36]
            break

    n_pairs, t_syn = 100_000, 48
    raw_pairs = synthesize_2code_confusion_pairs(
        clean_sents, char2code, code2chars, target_pairs=int(n_pairs * 1.15),
        seed=2026, multi_sub_prob=0.45, extra_sentences=md_sents, extra_prob=0.55,
    )
    pos_ids, neg_ids = np.full((n_pairs, t_syn), PAD_ID, dtype=np.int64), np.full((n_pairs, t_syn), PAD_ID, dtype=np.int64)
    pos_w, neg_w = np.zeros((n_pairs, t_syn - 1), dtype=np.float32), np.zeros((n_pairs, t_syn - 1), dtype=np.float32)
    cnt = 0
    for s_pos, s_neg in raw_pairs:
        sp, clp, _ = bpe_tok.frame_sequence("", s_pos, max_seq_len=t_syn, include_eos=True)
        sn, cln, _ = bpe_tok.frame_sequence("", s_neg, max_seq_len=t_syn, include_eos=True)
        if sp != sn and len(sp) >= 4 and len(sn) >= 4:
            pos_ids[cnt, : len(sp)], neg_ids[cnt, : len(sn)] = sp, sn
            pos_w[cnt, clp - 1 : len(sp) - 1], pos_w[cnt, len(sp) - 2] = 1.0, 0.25
            neg_w[cnt, cln - 1 : len(sn) - 1], neg_w[cnt, len(sn) - 2] = 1.0, 0.25
            cnt += 1
            if cnt >= n_pairs:
                break
    pos_ids, pos_w, neg_ids, neg_w = pos_ids[:cnt], pos_w[:cnt], neg_ids[:cnt], neg_w[:cnt]

    pre_data, cdtype = np.load(corpus_npy, mmap_mode="r"), get_compute_dtype()
    n_pre = pre_data.shape[0]

    def train_branch(init_sd: dict[str, torch.Tensor], steps: int, w_pre: float, w_ln: float, w_mg: float, sg_snlm: bool, lr_peak: float, seed: int, tag: str) -> dict[str, torch.Tensor]:
        st = build_student_module(payload, cfg).cuda()
        st.load_state_dict(init_sd)
        opt = torch.optim.AdamW(st.parameters(), lr=lr_peak, betas=(0.9, 0.95), weight_decay=0.01)
        rng, tot_rw, t0 = np.random.default_rng(seed), sum(w for _, w in packed_regimes), time.perf_counter()
        r_counts = [max(1, int(round(32 * w / tot_rw))) for _, w in packed_regimes]
        r_counts[-1] = max(1, 32 - sum(r_counts[:-1]))

        for step in range(1, steps + 1):
            lr = lr_peak * (step / 100.0) if step <= 100 else (2e-5 + 0.5 * (lr_peak - 2e-5) * (1.0 + math.cos(math.pi * (step - 100) / max(1, steps - 100))))
            for pg in opt.param_groups:
                pg["lr"] = lr

            p_seq = torch.from_numpy(np.asarray(pre_data[rng.integers(0, n_pre, size=128)], dtype=np.int64)).cuda()
            hf, emb_w = st.forward_hidden(p_seq[:, :-1], qat=True, compute_dtype=cdtype)
            val_m = (p_seq[:, 1:] != PAD_ID).reshape(-1)
            sv, yv = F.linear(hf, emb_w.to(cdtype)).reshape(-1, cfg.vocab_size)[val_m].float(), p_seq[:, 1:].reshape(-1)[val_m]
            pzv = F.linear(hf.reshape(-1, cfg.d_model)[val_m].float(), st.snlm_w_z.unsqueeze(0)).squeeze(-1) + st.snlm_b_z
            lz = torch.logsumexp(sv, dim=-1)
            loss_pre = (lz - sv.gather(1, yv.unsqueeze(1)).squeeze(1)).mean() + 0.50 * (pzv - lz.detach()).pow(2).mean() + 0.04 * (lz - c_z_anchor).pow(2).mean()

            batches = [(pk, rng.integers(0, len(pk["ids"]), size=rc)) for (pk, _), rc in zip(packed_regimes, r_counts)]
            nb_ids, nb_sw, nb_t, nb_s1, nb_msk, nb_g, nb_qw = (
                torch.from_numpy(np.concatenate([pk[k][ri] for pk, ri in batches], axis=0)).cuda()
                for k in ("ids", "step_w", "t_sc", "s1_sc", "mask", "gold", "q_w")
            )
            bq, k_dim, tn = nb_ids.shape
            flat_ids = nb_ids.view(bq * k_dim, tn)
            s_sc = (st.snlm_step_logprobs(flat_ids[:, :-1], flat_ids[:, 1:], qat=True, sg_snlm=sg_snlm) * nb_sw.view(bq * k_dim, tn - 1)).sum(dim=-1).view(bq, k_dim)

            neg_inf = torch.tensor(-1e9, device="cuda")
            pt, lps = F.softmax(torch.where(nb_msk, nb_t, neg_inf) / 2.0, dim=-1), F.log_softmax(torch.where(nb_msk, s_sc, neg_inf) / 2.0, dim=-1)
            kl1 = torch.where(nb_msk, pt * (torch.log(pt.clamp_min(1e-12)) - lps), torch.zeros_like(pt)).sum(dim=-1)
            pt_f, lps_f = F.softmax(torch.where(nb_msk, nb_s1 + 0.40 * nb_t, neg_inf) / 2.0, dim=-1), F.log_softmax(torch.where(nb_msk, nb_s1 + 0.40 * s_sc, neg_inf) / 2.0, dim=-1)
            kl2 = torch.where(nb_msk, pt_f * (torch.log(pt_f.clamp_min(1e-12)) - lps_f), torch.zeros_like(pt_f)).sum(dim=-1)

            has_g, safe_g = (nb_g >= 0).float(), nb_g.clamp_min(0)
            hard_neg = torch.where(nb_msk & (~F.one_hot(safe_g, num_classes=k_dim).bool()), s_sc, neg_inf).max(dim=-1).values
            nb_marg = (F.relu(1.2 - (s_sc.gather(1, safe_g.unsqueeze(1)).squeeze(1) - hard_neg)) * has_g * nb_qw).sum() / has_g.sum().clamp_min(1.0)
            loss_ln = ((0.5 * kl1 + 0.5 * kl2) * nb_qw).mean() + 0.15 * nb_marg

            if cnt > 0 and w_mg > 0.0:
                si = rng.integers(0, cnt, size=96)
                syn_in, syn_wt = torch.from_numpy(np.concatenate([pos_ids[si], neg_ids[si]], axis=0)).cuda(), torch.from_numpy(np.concatenate([pos_w[si], neg_w[si]], axis=0)).cuda()
                syn_s = (st.snlm_step_logprobs(syn_in[:, :-1], syn_in[:, 1:], qat=True, sg_snlm=True) * syn_wt).sum(dim=-1)
                loss_mg = F.relu(1.5 - (syn_s[:96] - syn_s[96:])).mean()
            else:
                loss_mg = torch.zeros((), device="cuda")

            opt.zero_grad(set_to_none=True)
            (w_pre * loss_pre + w_ln * loss_ln + w_mg * loss_mg).backward()
            torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            opt.step()
            if step == 1 or step % 400 == 0 or step == steps:
                print(f"[{tag}] step {step:4d}/{steps} | pre={loss_pre.item():.3f} ln={loss_ln.item():.3f} mg={loss_mg.item():.3f} | {(time.perf_counter() - t0) / 60:.1f}m", flush=True)

        out_sd = copy.deepcopy({k: v.detach().cpu() for k, v in st.state_dict().items()})
        del st, opt
        torch.cuda.empty_cache()
        return out_sd

    ckpt_dir = distilled_pt.parent
    pa_pt, pb_pt = ckpt_dir / f"phase4_parent_a{ckpt_suffix}.pt", ckpt_dir / f"phase4_parent_b{ckpt_suffix}.pt"
    sd_a = torch.load(pa_pt, map_location="cpu", weights_only=False) if pa_pt.exists() else train_branch(d_ck["student"], steps_per_parent, 0.45, 0.42, 0.13, False, 2.0e-4, 101, f"Parent-A{ckpt_suffix}")
    if not pa_pt.exists():
        torch.save(sd_a, pa_pt)
    sd_b = torch.load(pb_pt, map_location="cpu", weights_only=False) if pb_pt.exists() else train_branch(sd_a, steps_per_parent, 0.22, 0.60, 0.18, True, 1.2e-4, 202, f"Parent-B{ckpt_suffix}")
    if not pb_pt.exists():
        torch.save(sd_b, pb_pt)

    blend = lambda wa: {k: (wa * sd_a[k] + (1.0 - wa) * sd_b[k]) if sd_a[k].is_floating_point() else sd_a[k] for k in sd_a}
    candidates_sd = [("Parent-A", sd_a), ("Parent-B", sd_b), ("SOUP-35B", blend(0.65)), ("SOUP-50", blend(0.50)), ("SOUP-65B", blend(0.35))]

    best_winner_name, best_winner_sd, best_dev_key, soup_table = "SOUP-50", candidates_sd[3][1], (-1, -1), []
    for name, c_sd in candidates_sd:
        st_eval = build_student_module(payload, cfg).cuda().eval()
        st_eval.load_state_dict(c_sd)
        cal_2c, hits_2c, tot_2c, _, _ = eval_and_calibrate_tgrnn02(st_eval, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True)
        _, hits_5s, *_ = eval_and_calibrate_tgrnn02(st_eval, bpe_tok, dev_paths["5g_std"], top_k=8, is_5g=True, is_2code=False, fixed_bos_scale=float(cal_2c["bos_scale"]))
        _, hits_3s, *_ = eval_and_calibrate_tgrnn02(st_eval, bpe_tok, dev_paths["3g_std"], top_k=8, is_5g=False, is_2code=False, fixed_bos_scale=float(cal_2c["bos_scale"]))
        comp = 2 * hits_2c + hits_5s + hits_3s
        soup_table.append({"name": name, "dev_5g_2code_hits": hits_2c, "dev_5g_std_hits": hits_5s, "dev_3g_std_hits": hits_3s, "composite": comp, "total": tot_2c, "params": cal_2c})
        if (comp, hits_2c) > best_dev_key:
            best_dev_key, best_winner_name, best_winner_sd = (comp, hits_2c), name, c_sd
        del st_eval
        torch.cuda.empty_cache()

    st_final = build_student_module(payload, cfg).cuda().eval()
    st_final.load_state_dict(best_winner_sd)
    cal_5g2, h_5g2, n_5g2, _, _ = eval_and_calibrate_tgrnn02(st_final, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True)
    cal_3g, h_3g, n_3g, _, _ = eval_and_calibrate_tgrnn02(st_final, bpe_tok, dev_paths["3g_std"], top_k=8, is_5g=False, is_2code=False, fixed_bos_scale=float(cal_5g2["bos_scale"]))
    cal_5g, h_5g, n_5g, _, _ = eval_and_calibrate_tgrnn02(st_final, bpe_tok, dev_paths["5g_std"], top_k=8, is_5g=True, is_2code=False, fixed_bos_scale=float(cal_5g2["bos_scale"]))
    apply_calibrated_tgrnn02_params(cfg, cal_3g, cal_5g, cal_5g2, bo_5g2=0.0)

    total_bytes = write_tgrnn02_binary(out_bin, cfg, payload["vocab_bytes_list"], payload["compact_merges"], st_final.export_numpy_weights())
    reader, max_diff = NumpyTgrnn02Reader(out_bin), 0.0
    with torch.inference_mode():
        for hist, cand in [("", "盛了一碗米饭"), ("", "成了一碗米饭"), ("", "我们在 macOS 上用 Rust 开发虎码输入法"), ("上次聊过，", "分组仿射量化兼顾了精度与访存带宽")]:
            np_ll, np_eos = reader.score_candidate(hist, cand, include_eos=True)
            fseq, clen, hempty = bpe_tok.frame_sequence(hist, cand, max_seq_len=64, include_eos=True)
            ids_t = torch.tensor([fseq], dtype=torch.long, device="cuda")
            rel = st_final.snlm_step_logprobs(ids_t[:, :-1], ids_t[:, 1:], qat=True, compute_dtype=torch.float32)[0, clen - 1 :].cpu().numpy()
            pt_eos, core = float(rel[-1]), rel[:-1]
            pt_ll = float((cfg.bos_first_tok_scale if hempty else 1.0) * core[0] + np.sum(core[1:]) + pt_eos) if len(core) >= 1 else pt_eos
            max_diff = max(max_diff, abs(np_ll - pt_ll), abs(np_eos - pt_eos))
    assert max_diff < 5e-3, f"TGRNN02 export parity drift too large: {max_diff}"

    out_report.write_text(json.dumps({
        "model": model_name, "format": "TGRNN02", "tgrnn_bytes": total_bytes, "soup_winner": best_winner_name,
        "soup_candidates": soup_table, "numpy_pytorch_max_abs_diff": max_diff,
        "dev_3g_std": {"hits": h_3g, "total": n_3g, "params": cal_3g},
        "dev_5g_std": {"hits": h_5g, "total": n_5g, "params": cal_5g},
        "dev_5g_2code": {"hits": h_5g2, "total": n_5g2, "params": cal_5g2},
        "config": cfg.__dict__,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_bin
