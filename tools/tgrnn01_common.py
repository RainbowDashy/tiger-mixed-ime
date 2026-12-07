#!/usr/bin/env python3
"""Shared `TGRNN01` character-vocab architecture, binary codec, dataset builders, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import gzip, json, math, os, random, struct, sys, tarfile, tempfile, time
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import (  # noqa: E402
    CLAUSE_SPLIT_RE, SENT_SPLIT_RE, build_tiger_2code_confusions, count_cjk_chars, is_cjk_char,
    is_contaminated, is_context_free_symmetric_pair, iter_hf_texts, load_decontam_blocklist,
    open_maybe_gz, parse_expected_alts, parse_rime_dict_rows, strip_spaces,
    synthesize_2code_confusion_pairs, wilson_95_ci,
)

MAGIC = b"TGRNN01\x00"
VERSION = 1
HEADER_SIZE = 256
HEADER_FMT = "<IIQIIIIIIIffIffffffQQQQ"
HEADER_5G_2CODE_FMT = "<fff"

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>")
PAD_ID, UNK_ID, BOS_ID, EOS_ID, EN_ID, NUM_ID = 0, 1, 2, 3, 4, 5
MAX_HIST_TOKENS = 24
COMMON_PUNCT = "，。？！、：；“”‘’\"'（）()《》【】—…·"

PARITY_32_CASES: tuple[tuple[str, str, bool], ...] = (
    ("", "今天天气真不错", True), ("", "今天天气真不错", False),
    ("我们明天去公园", "一起散步吧", True), ("昨天刚升级了", "Python 3.12和Rust 1.85版本", True),
    ("", "早上起来先喝一杯温水", True), ("", "早上起来先喝一杯沿水", True),
    ("", "开发账号", True), ("", "开设账号", True),
    ("", "请用git_status-v2.1检查一下", True), ("", "价格是199.99元不是200元", True),
    ("", "给你回电话", True), ("", "给您回电话", True),
    ("这是一个比较长的上下文历史记录用来测试截断行为", "我们继续讨论核心架构设计方案", True),
    ("", "机器学习和深度学习模型量化推理加速", True), ("", "机器学习和深度学习模型量化推理加速", False),
    ("", "你好", True), ("", "嗯", True), ("", "OpenAI和Google都在做大模型", True),
    ("", "2026年12月4日晚上11点", True), ("", "你好，请问有什么可以帮您？", True),
    ("", "《三体》是一部非常经典的科幻小说", True),
    ("前面已经提交了一段话", "后面跟着英文API_v3和数字42.5测试", True),
    ("", "罕见字测试𠀀𠮷", True), ("", "   前后都有空格\u3000中间也有   ", True),
    ("", "a", True), ("", "123", True), ("", "3.1415926", True),
    ("", "测试超长序列截断" * 10, True), ("上一段上下文" * 6, "这一段候选用以测试窗口裁剪逻辑", True),
    ("", "今天去公司开会讨论项目进度", True), ("", "下午三点半准时开始线上评审", True),
    ("", "这个输入法打字速度非常快而且很准确", True),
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
    alpha_5g_2code: float = 0.0
    eos_w_5g_2code: float = 0.0
    gate_tau_5g_2code: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def kv_group(self) -> int:
        assert self.n_heads % self.n_kv_heads == 0
        return self.n_heads // self.n_kv_heads


def make_micro_6l_config() -> TigerMicroConfig:
    return TigerMicroConfig(
        d_model=256, n_layers=6, d_ff=512, alpha_3g=0.20, eos_w_3g=0.20, gate_tau_3g=2.00,
        alpha_5g=0.25, eos_w_5g=0.20, gate_tau_5g=2.00, alpha_5g_2code=0.30, eos_w_5g_2code=0.20, gate_tau_5g_2code=3.00,
    )


def is_handled_nonvocab_char(ch: str) -> bool:
    return ch in (" ", "\t", "\r", "\n", "\u3000") or ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9")


def build_vocab(zh_lm_path: str | Path, tigress_dict_path: str | Path, vocab_size: int = 8192) -> list[str]:
    vocab: list[str] = list(SPECIAL_TOKENS)
    seen: set[str] = set(vocab)

    def add_char(ch: str) -> None:
        if len(vocab) < vocab_size and len(ch) == 1 and ch not in seen and not is_handled_nonvocab_char(ch):
            seen.add(ch)
            vocab.append(ch)

    for ch in COMMON_PUNCT:
        add_char(ch)

    zh_unigrams: list[tuple[float, str]] = []
    with open(zh_lm_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("U\t"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and len(parts[1]) == 1 and not is_handled_nonvocab_char(parts[1]):
                    try:
                        zh_unigrams.append((float(parts[2]), parts[1]))
                    except ValueError:
                        continue
    for _, ch in sorted(zh_unigrams, key=lambda x: (-x[0], x[1])):
        add_char(ch)
        if len(vocab) >= vocab_size:
            break

    if len(vocab) < vocab_size and Path(tigress_dict_path).exists():
        tiger_chars: dict[str, int] = {}
        for parts in parse_rime_dict_rows(tigress_dict_path):
            if len(parts) >= 2 and len(parts[0]) == 1 and not is_handled_nonvocab_char(parts[0]):
                w = int(parts[1]) if parts[1].lstrip("-").isdigit() else 0
                if w > tiger_chars.get(parts[0], -1):
                    tiger_chars[parts[0]] = w
        for ch, _ in sorted(tiger_chars.items(), key=lambda kv: (-kv[1], kv[0])):
            add_char(ch)
            if len(vocab) >= vocab_size:
                break

    if len(vocab) != vocab_size:
        raise ValueError(f"Expected vocab_size={vocab_size}, got {len(vocab)} from {zh_lm_path} + {tigress_dict_path}")
    assert all(len(t) == 1 for t in vocab[len(SPECIAL_TOKENS) :])
    return vocab


def build_char2id(vocab: Sequence[str]) -> dict[str, int]:
    return {tok: idx for idx, tok in enumerate(vocab) if idx >= len(SPECIAL_TOKENS)}


def tokenize_text(s: str, char2id: dict[str, int]) -> list[int]:
    out: list[int] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in (" ", "\t", "\r", "\n", "\u3000"):
            i += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            i += 1
            while i < n and (("A" <= s[i] <= "Z") or ("a" <= s[i] <= "z") or ("0" <= s[i] <= "9") or s[i] in ("_", ".", "-")):
                i += 1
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
    committed_history: str, candidate_text: str, char2id: dict[str, int],
    max_seq_len: int = 64, include_eos: bool = True, max_hist_tokens: int = MAX_HIST_TOKENS,
) -> tuple[list[int], int, int]:
    """Mirror `crates/tiger-core/src/neural.rs::prepare_sequence`."""
    hist = tokenize_text(committed_history, char2id) if committed_history else []
    base_ctx = ([BOS_ID] + hist) if len(hist) < max_hist_tokens else hist[-max_hist_tokens:]
    cand_tokens = tokenize_text(candidate_text, char2id)
    if not cand_tokens:
        return base_ctx, len(base_ctx), 0
    target_len = len(cand_tokens) + (1 if include_eos else 0)
    if len(base_ctx) + target_len <= max_seq_len:
        ctx_slice, drop_left = base_ctx, 0
    elif target_len < max_seq_len:
        keep_ctx = max_seq_len - target_len
        ctx_slice, drop_left = (base_ctx[-keep_ctx:] if keep_ctx > 0 else []), 0
    else:
        ctx_slice = base_ctx[-1:] if base_ctx else [BOS_ID]
        drop_left = target_len - (max_seq_len - 1)
    if not ctx_slice:
        ctx_slice = [BOS_ID]
    tgt = (cand_tokens[drop_left:] + ([EOS_ID] if include_eos else [])) if drop_left < len(cand_tokens) else ([EOS_ID] if include_eos else [])
    return list(ctx_slice) + tgt, len(ctx_slice), len(tgt)


def collect_framed_eval_candidates(
    rows: Sequence[dict[str, Any]], char2id: dict[str, int], max_seq_len: int, top_k: int,
) -> list[tuple[tuple[str, str, bool], list[int], int, int]]:
    seen: set[tuple[str, str, bool]] = set()
    framed: list[tuple[tuple[str, str, bool], list[int], int, int]] = []
    for r in rows:
        comm = r.get("committed_prefix", "") or ""
        for c in r.get("candidates", [])[:top_k]:
            for inc in (not bool(c.get("has_incomplete_tail", False)), True):
                k = (comm, c["text"], inc)
                if k not in seen:
                    seen.add(k)
                    framed.append((k, *frame_sequence(k[0], k[1], char2id, max_seq_len=max_seq_len, include_eos=k[2])))
    return framed


def _align4(buf: bytearray) -> None:
    if rem := (len(buf) & 3):
        buf.extend(b"\x00" * (4 - rem))


def _quantize_qlinear_py(weight_2d: list[list[float]]) -> tuple[list[float], bytearray]:
    scales: list[float] = []
    qbytes = bytearray()
    for row in weight_2d:
        s32 = struct.unpack("<f", struct.pack("<f", max(max((abs(v) for v in row), default=0.0), 1e-8) / 127.0))[0]
        scales.append(s32)
        qbytes.extend(max(-127, min(127, int(round(v / s32)))) & 0xFF for v in row)
    return scales, qbytes


def write_tgrnn01_from_arrays(out_path: str | Path, cfg: TigerMicroConfig, vocab: Sequence[str], tensors: dict[str, Any]) -> int:
    assert len(vocab) == cfg.vocab_size
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None

    vocab_buf = bytearray()
    for tok in vocab:
        b = tok.encode("utf-8")
        vocab_buf.extend(struct.pack("<H", len(b)) + b)

    vocab_offset, vocab_bytes = HEADER_SIZE, len(vocab_buf)
    weights_offset = (vocab_offset + vocab_bytes + 7) & ~7
    buf = bytearray(HEADER_SIZE) + vocab_buf
    if len(buf) < weights_offset:
        buf.extend(b"\x00" * (weights_offset - len(buf)))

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
            buf.extend(scales.astype("<f4").tobytes() + np.ascontiguousarray(w_i8).tobytes())
        else:
            assert len(arr) == rows and len(arr[0]) == cols
            scales, qbytes = _quantize_qlinear_py(arr)
            buf.extend(struct.pack(f"<{rows}f", *scales) + qbytes)

    d, hd = cfg.d_model, cfg.head_dim
    q_dim, kv_dim = cfg.n_heads * hd, cfg.n_kv_heads * hd
    write_qlinear(tensors["tok_emb"], cfg.vocab_size, d)
    for l in range(cfg.n_layers):
        write_f32_vec(tensors[f"layers.{l}.attn_norm_w"], d)
        for name, r_d, c_d in (("w_q", q_dim, d), ("w_k", kv_dim, d), ("w_v", kv_dim, d), ("w_o", d, q_dim)):
            write_qlinear(tensors[f"layers.{l}.{name}"], r_d, c_d)
        write_f32_vec(tensors[f"layers.{l}.ffn_norm_w"], d)
        for name, r_d, c_d in (("w_gate", cfg.d_ff, d), ("w_up", cfg.d_ff, d), ("w_down", d, cfg.d_ff)):
            write_qlinear(tensors[f"layers.{l}.{name}"], r_d, c_d)
    write_f32_vec(tensors["final_norm_w"], d)
    write_qlinear(tensors["lm_head"], cfg.vocab_size, d)
    write_f32_vec(tensors["lm_bias"], cfg.vocab_size)
    write_f32_vec(tensors["snlm_w_z"], d)
    write_f32_vec(tensors["snlm_b_z"], 1)

    total_file_bytes = len(buf)
    buf[0:8] = MAGIC
    struct.pack_into(
        HEADER_FMT, buf, 8, VERSION, HEADER_SIZE, total_file_bytes,
        cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.max_seq_len,
        float(cfg.rope_theta), float(cfg.rms_eps), cfg.top_k_rerank,
        float(cfg.alpha_3g), float(cfg.eos_w_3g), float(cfg.gate_tau_3g),
        float(cfg.alpha_5g), float(cfg.eos_w_5g), float(cfg.gate_tau_5g),
        vocab_offset, vocab_bytes, weights_offset, total_file_bytes - weights_offset,
    )
    struct.pack_into(HEADER_5G_2CODE_FMT, buf, 120, float(cfg.alpha_5g_2code), float(cfg.eos_w_5g_2code), float(cfg.gate_tau_5g_2code))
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
    path: str | Path, alpha_3g: float, eos_w_3g: float, gate_tau_3g: float,
    alpha_5g: float, eos_w_5g: float, gate_tau_5g: float,
    alpha_5g_2code: float = 0.0, eos_w_5g_2code: float = 0.0, gate_tau_5g_2code: float = 0.0,
) -> None:
    p = Path(path)
    data = bytearray(p.read_bytes())
    assert data[0:8] == MAGIC and len(data) >= HEADER_SIZE
    struct.pack_into("<ffffff", data, 64, float(alpha_3g), float(eos_w_3g), float(gate_tau_3g), float(alpha_5g), float(eos_w_5g), float(gate_tau_5g))
    struct.pack_into(HEADER_5G_2CODE_FMT, data, 120, float(alpha_5g_2code), float(eos_w_5g_2code), float(gate_tau_5g_2code))
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def parse_tgrnn01_header(data: bytes) -> tuple[TigerMicroConfig, int, int, int, int]:
    if len(data) < HEADER_SIZE or data[0:8] != MAGIC:
        raise ValueError(f"Invalid TGRNN01 header (len={len(data)}, magic={data[0:8]!r})")
    (
        version, header_size, total_file_bytes, vocab_size, d_model, n_layers, n_heads, n_kv_heads,
        d_ff, max_seq_len, rope_theta, rms_eps, top_k_rerank,
        alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g,
        vocab_offset, vocab_bytes, weights_offset, weights_bytes,
    ) = struct.unpack_from(HEADER_FMT, data, 8)
    alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code = struct.unpack_from(HEADER_5G_2CODE_FMT, data, 120)
    assert version == VERSION and header_size == HEADER_SIZE and total_file_bytes == len(data) and vocab_offset == HEADER_SIZE
    assert weights_offset == ((vocab_offset + vocab_bytes + 7) & ~7) and weights_bytes == len(data) - weights_offset
    assert data[132:256] == b"\x00" * 124
    return (
        TigerMicroConfig(
            vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
            d_ff=d_ff, max_seq_len=max_seq_len, rope_theta=rope_theta, rms_eps=rms_eps, top_k_rerank=top_k_rerank,
            alpha_3g=alpha_3g, eos_w_3g=eos_w_3g, gate_tau_3g=gate_tau_3g,
            alpha_5g=alpha_5g, eos_w_5g=eos_w_5g, gate_tau_5g=gate_tau_5g,
            alpha_5g_2code=alpha_5g_2code, eos_w_5g_2code=eos_w_5g_2code, gate_tau_5g_2code=gate_tau_5g_2code,
        ),
        vocab_offset, vocab_bytes, weights_offset, weights_bytes,
    )


class NumpyTgrnn01Reader:
    """Standalone pure-NumPy `TGRNN01` binary reader and exact SNLM evaluator."""

    def __init__(self, path: str | Path) -> None:
        import numpy as np  # type: ignore[import-not-found]

        self.np = np
        raw = Path(path).read_bytes()
        cfg, vocab_offset, vocab_bytes, weights_offset, weights_bytes = parse_tgrnn01_header(raw)
        self.cfg = cfg

        pos, vocab_end = vocab_offset, vocab_offset + vocab_bytes
        vocab: list[str] = []
        for _ in range(cfg.vocab_size):
            (blen,) = struct.unpack_from("<H", raw, pos)
            vocab.append(raw[pos + 2 : pos + 2 + blen].decode("utf-8"))
            pos += 2 + blen
        assert pos == vocab_end
        self.vocab = vocab
        self.char2id = build_char2id(vocab)

        cur = weights_offset

        def read_f32_vec(n: int):
            nonlocal cur
            if cur & 3:
                cur += 4 - (cur & 3)
            arr = np.frombuffer(raw, dtype="<f4", count=n, offset=cur).astype(np.float32, copy=True)
            cur += n * 4
            return arr

        def read_qlinear(rows: int, cols: int):
            nonlocal cur
            scales = read_f32_vec(rows)
            q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=cur).reshape(rows, cols).copy()
            cur += rows * cols
            return scales, q

        d, hd = cfg.d_model, cfg.head_dim
        q_dim, kv_dim = cfg.n_heads * hd, cfg.n_kv_heads * hd
        self.tok_emb = read_qlinear(cfg.vocab_size, d)
        self.layers = [
            {
                "attn_norm_w": read_f32_vec(d), "w_q": read_qlinear(q_dim, d), "w_k": read_qlinear(kv_dim, d),
                "w_v": read_qlinear(kv_dim, d), "w_o": read_qlinear(d, q_dim), "ffn_norm_w": read_f32_vec(d),
                "w_gate": read_qlinear(cfg.d_ff, d), "w_up": read_qlinear(cfg.d_ff, d), "w_down": read_qlinear(d, cfg.d_ff),
            }
            for _ in range(cfg.n_layers)
        ]
        self.final_norm_w = read_f32_vec(d)
        self.lm_head = read_qlinear(cfg.vocab_size, d)
        self.lm_bias, self.snlm_w_z, self.snlm_b_z = read_f32_vec(cfg.vocab_size), read_f32_vec(d), read_f32_vec(1)
        assert cur == weights_offset + weights_bytes

        inv_freq = 1.0 / (cfg.rope_theta ** (2.0 * np.arange(hd // 2, dtype=np.float32) / float(hd)))
        angles = np.arange(cfg.max_seq_len, dtype=np.float32)[:, None] * inv_freq[None, :]
        self.rope_cos, self.rope_sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

    def _rms_norm(self, x, w):
        return (x / self.np.sqrt(self.np.mean(x * x, axis=-1, keepdims=True, dtype=self.np.float32) + self.np.float32(self.cfg.rms_eps))) * w

    def _qlinear(self, x, ql):
        scales, q = ql
        return x @ (q.astype(self.np.float32) * scales[:, None]).T

    def _apply_rope(self, x):
        t_len, half = x.shape[1], x.shape[2] // 2
        cos, sin = self.rope_cos[:t_len][None, :, :], self.rope_sin[:t_len][None, :, :]
        return self.np.concatenate([x[:, :, :half] * cos - x[:, :, half:] * sin, x[:, :, half:] * cos + x[:, :, :half] * sin], axis=-1)

    def score_sequence(self, committed_history: str, candidate_text: str, include_eos: bool = True) -> tuple[float, float, float]:
        np, cfg = self.np, self.cfg
        full_seq, ctx_len, tgt_len = frame_sequence(committed_history, candidate_text, self.char2id, cfg.max_seq_len, include_eos)
        if tgt_len == 0 or len(full_seq) < 2:
            return (0.0, 0.0, 0.0)
        t_len, hd = len(full_seq), cfg.head_dim
        ids = np.array(full_seq, dtype=np.int64)
        emb_scales, emb_q = self.tok_emb
        x = emb_q[ids].astype(np.float32) * emb_scales[ids, None]
        inv_sqrt_hd = np.float32(1.0 / math.sqrt(float(hd)))
        causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)[None, :, :]

        for layer in self.layers:
            h = self._rms_norm(x, layer["attn_norm_w"])
            q = self._apply_rope(self._qlinear(h, layer["w_q"]).reshape(t_len, cfg.n_heads, hd).transpose(1, 0, 2))
            k = self._apply_rope(self._qlinear(h, layer["w_k"]).reshape(t_len, cfg.n_kv_heads, hd).transpose(1, 0, 2))
            v = self._qlinear(h, layer["w_v"]).reshape(t_len, cfg.n_kv_heads, hd).transpose(1, 0, 2)
            if cfg.kv_group > 1:
                k, v = np.repeat(k, cfg.kv_group, axis=0), np.repeat(v, cfg.kv_group, axis=0)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_hd + causal_mask
            exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            attn = np.matmul(exp_s / np.sum(exp_s, axis=-1, keepdims=True), v).transpose(1, 0, 2).reshape(t_len, cfg.d_model)
            x = x + self._qlinear(attn, layer["w_o"])
            h2 = self._rms_norm(x, layer["ffn_norm_w"])
            gate = self._qlinear(h2, layer["w_gate"])
            x = x + self._qlinear((gate / (1.0 + np.exp(-gate))) * self._qlinear(h2, layer["w_up"]), layer["w_down"])

        h_final = self._rms_norm(x, self.final_norm_w)
        lm_scales, lm_q = self.lm_head
        step_lps = [
            float(np.dot(h_final[p], lm_q[int(full_seq[p + 1])].astype(np.float32) * lm_scales[int(full_seq[p + 1])]) + self.lm_bias[int(full_seq[p + 1])])
            - float(np.dot(h_final[p], self.snlm_w_z) + self.snlm_b_z[0])
            for p in range(ctx_len - 1, t_len - 1)
        ]
        cand_ll = float(sum(step_lps))
        if include_eos and full_seq[-1] == EOS_ID and step_lps:
            return (float(sum(step_lps[:-1])), float(step_lps[-1]), cand_ll)
        return (cand_ll, 0.0, cand_ll)


def extract_clean_sentences(
    raw_text: str, blocked_lines: set[str], blocked_5grams: set[str], rng: random.Random, max_clause_len: int = 48,
) -> list[str]:
    out: list[str] = []
    for sent in SENT_SPLIT_RE.split(raw_text):
        s = sent.strip()
        if len(s) < 4 or len(s) > 120 or "http://" in s or "https://" in s or "www." in s:
            continue
        cjk_cnt = count_cjk_chars(s)
        if cjk_cnt < 4 or (cjk_cnt / max(1, len(s))) < 0.45 or is_contaminated(s, blocked_lines, blocked_5grams):
            continue
        if len(s) <= max_clause_len:
            out.append(s)
        elif clauses := [c.strip() for c in CLAUSE_SPLIT_RE.split(s) if 4 <= len(c.strip()) <= max_clause_len]:
            out.append(rng.choice(clauses))
    return out


def build_pretrain_dataset(
    vocab: Sequence[str], blocklist_path: str | Path, out_npy_path: str | Path, out_clean_sents_path: str | Path,
    target_rows: int = 1_600_000, pack_len: int = 48, seed: int = 42,
    cross_sent_prob: float = 0.25, cross_sent_hist: int = 12, max_clean_sample: int = 120_000,
) -> tuple[Path, Path]:
    import numpy as np  # type: ignore[import-not-found]

    npy_p, sents_p = Path(out_npy_path), Path(out_clean_sents_path)
    if npy_p.exists() and sents_p.exists():
        arr = np.load(npy_p, mmap_mode="r")
        if arr.shape[0] >= int(target_rows * 0.8) and arr.shape[1] == pack_len:
            print(f"[Phase 2] Reusing cached pretrain corpus {npy_p} shape={arr.shape}", flush=True)
            return npy_p, sents_p

    npy_p.parent.mkdir(parents=True, exist_ok=True)
    blocked_lines, blocked_5grams = load_decontam_blocklist(blocklist_path)
    char2id, rng, max_clause = build_char2id(vocab), random.Random(seed), min(56, pack_len - 4)
    sources = [
        ("CCI3-HQ", int(target_rows * 0.35), [("BAAI/CCI3-HQ", None, "train", ("text",)), ("Skywork/SkyPile-150B", None, "train", ("text",))]),
        ("Belle-CN", int(target_rows * 0.28), [("BelleGroup/train_2M_CN", None, "train", ("instruction", "output")), ("BelleGroup/train_1M_CN", None, "train", ("instruction", "output"))]),
        ("Fineweb-Edu-ZH", int(target_rows * 0.22), [("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",)), ("BAAI/CCI3-HQ", None, "train", ("text",))]),
        ("IndustryCorpus2", int(target_rows * 0.15), [("BAAI/IndustryCorpus2", None, "train", ("text",)), ("BAAI/IndustryCorpus2_computer_communication", None, "train", ("text",)), ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", ("text",))]),
    ]

    data = np.zeros((target_rows, pack_len), dtype=np.uint16)
    row_idx, clean_sents_sample, t0 = 0, [], time.perf_counter()
    for name, quota, specs in sources:
        src_added, prev_toks = 0, None
        for repo, subset, split, cols in specs:
            if src_added >= quota or row_idx >= target_rows:
                break
            try:
                for doc_idx, doc in enumerate(iter_hf_texts(repo, subset, split, cols, hf_token=os.environ.get("HF_TOKEN"))):
                    if doc_idx >= quota * 2 or src_added >= quota or row_idx >= target_rows:
                        break
                    for s in extract_clean_sentences(doc, blocked_lines, blocked_5grams, rng, max_clause_len=max_clause):
                        if src_added >= quota or row_idx >= target_rows:
                            break
                        toks = tokenize_text(s, char2id)
                        if len(toks) < 4 or len(toks) > pack_len - 2:
                            continue
                        if len(clean_sents_sample) < max_clean_sample and 6 <= len(s) <= 30:
                            clean_sents_sample.append(s)
                        seq = ([BOS_ID] + prev_toks[-cross_sent_hist:] + toks + [EOS_ID]) if (prev_toks and rng.random() < cross_sent_prob and len(prev_toks) + len(toks) <= pack_len - 2) else ([BOS_ID] + toks + [EOS_ID])
                        seq = seq[:pack_len]
                        data[row_idx, : len(seq)] = seq
                        row_idx += 1
                        src_added += 1
                        prev_toks = toks
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"[Corpus] Fallback from {repo} ({subset}): {exc}", flush=True)
        print(f"[Corpus] {name}: collected {src_added}/{quota} rows (total={row_idx}, {time.perf_counter()-t0:.1f}s)", flush=True)

    data = data[:row_idx][np.random.default_rng(seed).permutation(row_idx)]
    np.save(npy_p, data)
    with gzip.open(sents_p, "wt", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in clean_sents_sample))
    print(f"[Corpus] Saved {row_idx:,} rows ({data.nbytes/1e6:.1f} MB) + {len(clean_sents_sample):,} clean sentences", flush=True)
    return npy_p, sents_p


def build_tiger_2code_confusion_table(
    tigress_dict_path: str | Path, zh_lm_path: str | Path, char2id: dict[str, int],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    c2_map, buckets = build_tiger_2code_confusions(tigress_dict_path, zh_lm_path, min_u=-20.0, max_peers=8)
    filtered = {c2: [c for c in chs if c in char2id] for c2, chs in buckets.items()}
    return {ch: c2 for ch, c2 in c2_map.items() if ch in char2id}, {c2: chs for c2, chs in filtered.items() if len(chs) >= 2}


def collect_distill_queries(
    distill_paths: Sequence[str | Path], left_anchor: str = "。，", max_k_distill: int = 8,
) -> tuple[dict[str, tuple[str, str, bool]], int]:
    queries: dict[str, tuple[str, str, bool]] = {}
    total_rows = 0
    for dp in distill_paths:
        dp_p = Path(dp)
        if not dp_p.exists():
            print(f"[Phase 1] Warning: missing distill file {dp_p}, skipping", flush=True)
            continue
        with open_maybe_gz(dp_p, "rt") as f:
            for line in f:
                if not (s := line.strip()):
                    continue
                row = json.loads(s)
                total_rows += 1
                comm = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
                for cand in row.get("candidates", [])[:max_k_distill]:
                    ctext, need_eos = cand["text"], not bool(cand.get("has_incomplete_tail", False))
                    queries.setdefault(f"{ctx_prefix}\t{ctext}\t{int(need_eos)}", (ctx_prefix, ctext, need_eos))
    return queries, total_rows


def synthesize_tiger_confusion_pairs(
    clean_sents_path: str | Path, char2code: dict[str, str], code2chars: dict[str, list[str]],
    char2id: dict[str, int], max_seq_len: int = 64, num_pairs: int = 80_000, seed: int = 123,
) -> list[tuple[list[int], list[int]]]:
    with open_maybe_gz(clean_sents_path, "rt") as f:
        sents = [s for line in f if 6 <= len(s := line.strip()) <= 30]
    raw_pairs = synthesize_2code_confusion_pairs(sents, char2code, code2chars, target_pairs=int(num_pairs * 1.15), seed=seed, multi_sub_prob=0.28)
    pairs: list[tuple[list[int], list[int]]] = []
    for sp_txt, sn_txt in raw_pairs:
        seq_pos, _, _ = frame_sequence("", sp_txt, char2id, max_seq_len=max_seq_len, include_eos=True)
        seq_neg, _, _ = frame_sequence("", sn_txt, char2id, max_seq_len=max_seq_len, include_eos=True)
        if seq_pos != seq_neg and len(seq_pos) >= 5 and len(seq_neg) >= 5:
            pairs.append((seq_pos, seq_neg))
            if len(pairs) >= num_pairs:
                break
    print(f"[Phase 3] Synthesized {len(pairs):,} Tiger 2-code confusion pairs", flush=True)
    return pairs


def synthesize_tiger_confusion_arrays(
    clean_sents_path: str | Path, char2code: dict[str, str], code2chars: dict[str, list[str]],
    char2id: dict[str, int], t_synth: int = 48, num_pairs: int = 120_000, eos_w: float = 0.5, seed: int = 123,
):
    import numpy as np  # type: ignore[import-not-found]

    pairs = synthesize_tiger_confusion_pairs(clean_sents_path, char2code, code2chars, char2id, max_seq_len=t_synth, num_pairs=num_pairs, seed=seed)
    assert pairs, f"No confusion pairs synthesized from {clean_sents_path}"
    n = len(pairs)
    pos_ids, neg_ids = np.full((n, t_synth), PAD_ID, dtype=np.uint16), np.full((n, t_synth), PAD_ID, dtype=np.uint16)
    pos_w, neg_w = np.zeros((n, t_synth - 1), dtype=np.float32), np.zeros((n, t_synth - 1), dtype=np.float32)
    for i, (sp, sn) in enumerate(pairs):
        lp, ln = len(sp), len(sn)
        pos_ids[i, :lp], neg_ids[i, :ln] = sp, sn
        pos_w[i, : lp - 1], neg_w[i, : ln - 1] = 1.0, 1.0
        if sp[-1] == EOS_ID:
            pos_w[i, lp - 2] = eos_w
        if sn[-1] == EOS_ID:
            neg_w[i, ln - 2] = eos_w
    return pos_ids, pos_w, neg_ids, neg_w


def load_distill_nbest_lists(
    distill_paths: Sequence[str | Path], teacher_scores: dict[str, list[float]], char2id: dict[str, int],
    max_seq_len: int = 64, left_anchor: str = "。，", max_k: int = 8, teacher_eos_w: float = 0.5,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for dp in distill_paths:
        if not Path(dp).exists():
            continue
        with open_maybe_gz(dp, "rt") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cands = row.get("candidates", [])[:max_k]
                if len(cands) < 2:
                    continue
                comm = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
                exp_alts = parse_expected_alts(row.get("expected", ""))
                seqs, ctx_lens, inc_eos, t_scores, s1_totals = [], [], [], [], []
                gold_idx, ok = -1, True
                for idx, c in enumerate(cands):
                    ctext, need_eos = c["text"], not bool(c.get("has_incomplete_tail", False))
                    sc = teacher_scores.get(f"{ctx_prefix}\t{ctext}\t{int(need_eos)}")
                    if sc is None:
                        ok = False
                        break
                    full_seq, clen, tlen = frame_sequence(comm, ctext, char2id, max_seq_len=max_seq_len, include_eos=need_eos)
                    if tlen == 0 or len(full_seq) < 2:
                        ok = False
                        break
                    seqs.append(full_seq)
                    ctx_lens.append(clen)
                    inc_eos.append(need_eos)
                    t_scores.append(float(sc[0]) + (teacher_eos_w * float(sc[1]) if need_eos else 0.0))
                    s1_totals.append(float(c["total_score"]))
                    if gold_idx < 0 and strip_spaces(ctext) in exp_alts:
                        gold_idx = idx
                if ok:
                    weight = 2.0 if (gold_idx > 0 or (s1_totals[0] - s1_totals[1]) < 2.5) else 1.0
                    groups.append({"seqs": seqs, "ctx_lens": ctx_lens, "include_eos": inc_eos, "t_scores": t_scores, "s1_scores": s1_totals, "gold_idx": gold_idx, "weight": weight})
    return groups


def pack_distill_regime_arrays(
    distill_path: str | Path, teacher_scores: dict[str, list[float]], char2id: dict[str, int],
    max_k: int = 8, t_nb: int = 48, left_anchor: str = "。，", teacher_eos_w: float = 0.5, student_eos_w: float = 0.5,
) -> dict[str, Any] | None:
    import numpy as np  # type: ignore[import-not-found]

    p = Path(distill_path)
    if not p.exists():
        print(f"[Phase 3] Warning: distill split missing: {p}", flush=True)
        return None
    rows = load_distill_nbest_lists([p], teacher_scores, char2id, max_seq_len=t_nb, left_anchor=left_anchor, max_k=max_k, teacher_eos_w=teacher_eos_w)
    m = len(rows)
    if m == 0:
        return None
    ids = np.full((m, max_k, t_nb), PAD_ID, dtype=np.uint16)
    step_w = np.zeros((m, max_k, t_nb - 1), dtype=np.float32)
    t_arr, s1_arr = np.full((m, max_k), -1e4, dtype=np.float32), np.full((m, max_k), -1e4, dtype=np.float32)
    cand_mask, gold_arr, q_weight = np.zeros((m, max_k), dtype=np.float32), np.full((m,), -1, dtype=np.int32), np.ones((m,), dtype=np.float32)
    for i, r in enumerate(rows):
        gold_arr[i], q_weight[i] = r["gold_idx"], r["weight"]
        for k_i, (seq, clen, has_eos, ts, s1s) in enumerate(zip(r["seqs"], r["ctx_lens"], r["include_eos"], r["t_scores"], r["s1_scores"])):
            ids[i, k_i, : len(seq)] = seq
            start, end = max(0, clen - 1), len(seq) - 1
            if end > start:
                step_w[i, k_i, start:end] = 1.0
                if has_eos and seq[-1] == EOS_ID:
                    step_w[i, k_i, end - 1] = student_eos_w
            t_arr[i, k_i], s1_arr[i, k_i], cand_mask[i, k_i] = ts, s1s, 1.0
    print(f"[Phase 3] Packed {m:,} N-best queries from {p.name} into [{m}, {max_k}, {t_nb}]", flush=True)
    return {"name": p.name, "M": m, "ids": ids, "step_w": step_w, "t_scores": t_arr, "s1_scores": s1_arr, "cand_mask": cand_mask, "gold_idx": gold_arr, "q_weight": q_weight}


def load_nbest_rows(path: str | Path) -> list[dict[str, Any]]:
    with open_maybe_gz(path, "rt") as f:
        return [json.loads(s) for line in f if (s := line.strip())]


def extract_eval_splits(
    bundle_tar_path: str | Path, extract_dir: Path, split_names: Sequence[str], search_dir: Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if Path(bundle_tar_path).exists():
        with tarfile.open(bundle_tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                base = Path(member.name).name
                if not base.startswith("._") and base.endswith(".jsonl.gz"):
                    member.name = base
                    tf.extract(member, path=extract_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for name in split_names:
        sp = (search_dir / f"{name}.jsonl.gz") if (search_dir and (search_dir / f"{name}.jsonl.gz").exists()) else (extract_dir / f"{name}.jsonl.gz")
        if sp.exists():
            splits[name] = load_nbest_rows(sp)
            all_rows.extend(splits[name])
    return splits, all_rows


def evaluate_split(
    rows: Sequence[dict[str, Any]], scores_map: dict[tuple[str, str, bool], tuple[float, float]],
    alpha: float, eos_w: float, gate_tau: float, top_k: int = 8, fusion_mode: str = "rust_additive",
) -> dict[str, Any]:
    total = len(rows)
    cur_hits = hit5 = hitk = rerank_hits = gated_hits = escalated = helped = hurt = gated_helped = gated_hurt = 0
    for row in rows:
        cands = row.get("candidates", [])
        if not cands:
            continue
        exp_alts, comm, pool = parse_expected_alts(row.get("expected", "")), (row.get("committed_prefix", "") or ""), cands[:top_k]
        s1_ok = strip_spaces(pool[0]["text"]) in exp_alts
        cur_hits += int(s1_ok)
        hit5 += int(any(strip_spaces(c["text"]) in exp_alts for c in cands[:5]))
        hitk += int(any(strip_spaces(c["text"]) in exp_alts for c in pool))

        top0_inc = bool(pool[0].get("has_incomplete_tail", False))
        eligible = [0] + [i for i in range(1, len(pool)) if not bool(pool[i].get("has_incomplete_tail", False))]
        if top0_inc or len(eligible) < 2 or alpha == 0.0:
            best_idx = 0
        else:
            best_idx, best_score = 0, -1e30
            for idx in eligible:
                c = pool[idx]
                key = (comm, c["text"], True) if (comm, c["text"], True) in scores_map else (comm, c["text"], not bool(c.get("has_incomplete_tail", False)))
                text_ll, eos_lp = scores_map[key]
                if fusion_mode == "rust_additive":
                    sc = float(c["total_score"]) + alpha * (text_ll + eos_lp) + eos_w * eos_lp
                elif fusion_mode == "convex":
                    sc = float(c["channel_score"]) + (1.0 - alpha) * float(c["lm_score"]) + alpha * (text_ll + eos_w * eos_lp)
                else:
                    sc = float(c["total_score"]) + alpha * (text_ll + eos_w * eos_lp)
                if sc > best_score:
                    best_score, best_idx = sc, idx

        rr_ok = strip_spaces(pool[best_idx]["text"]) in exp_alts
        rerank_hits += int(rr_ok)
        helped += int(rr_ok and not s1_ok)
        hurt += int(s1_ok and not rr_ok)

        margin = float(pool[0]["total_score"]) - float(pool[1]["total_score"]) if len(pool) >= 2 else math.inf
        do_rerank = (not top0_inc) and (len(eligible) >= 2) and (gate_tau <= 0.0 or margin < gate_tau)
        escalated += int(do_rerank)
        g_ok = rr_ok if do_rerank else s1_ok
        gated_hits += int(g_ok)
        gated_helped += int(g_ok and not s1_ok)
        gated_hurt += int(s1_ok and not g_ok)

    denom = max(1, total)
    return {
        "total": total, "cur_at_1_hits": cur_hits, "cur_at_1": cur_hits / denom, "hit_at_5": hit5 / denom, "hit_at_k": hitk / denom,
        "rerank_at_k_hits": rerank_hits, "rerank_at_k": rerank_hits / denom, "rerank_wilson95": list(wilson_95_ci(rerank_hits, total)),
        "helped": helped, "hurt": hurt, "gated_at_k_hits": gated_hits, "gated_at_k": gated_hits / denom,
        "gated_wilson95": list(wilson_95_ci(gated_hits, total)), "gated_helped": gated_helped, "gated_hurt": gated_hurt,
        "escalated_pct": 100.0 * escalated / denom, "skipped_pct": 100.0 * (total - escalated) / denom,
    }


def calibrate_on_dev(
    dev_rows: Sequence[dict[str, Any]], scores_map: dict[tuple[str, str, bool], tuple[float, float]],
    top_k: int = 8, fusion_mode: str = "rust_additive", alphas: Sequence[float] | None = None,
    eos_ws: Sequence[float] | None = None, taus: Sequence[float] = (1.0, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 4.0, 5.0, 0.0),
    tau_pref_range: tuple[float, float] | None = (1.8, 2.5),
) -> tuple[float, float, float, dict[str, Any]]:
    if alphas is None:
        alphas = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 0.90, 1.10, 1.40) if fusion_mode == "rust_additive" else (0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90)
    if eos_ws is None:
        eos_ws = (-0.20, -0.10, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50) if fusion_mode == "rust_additive" else (0.0, 0.25, 0.50, 0.75, 1.00)

    best = None
    for a in alphas:
        for ew in eos_ws:
            ev = evaluate_split(dev_rows, scores_map, alpha=a, eos_w=ew, gate_tau=0.0, top_k=top_k, fusion_mode=fusion_mode)
            key = (ev["rerank_at_k_hits"], -ev["hurt"], -abs(a - 0.30), -abs(ew - 0.10))
            if best is None or key > best[0]:
                best = (key, a, ew, ev)
    assert best is not None
    _, best_a, best_ew, best_ev = best

    curve, chosen_tau, best_tau_score = [], taus[0], (-1e9, -1e9)
    for tau in taus:
        ev = evaluate_split(dev_rows, scores_map, alpha=best_a, eos_w=best_ew, gate_tau=tau, top_k=top_k, fusion_mode=fusion_mode)
        curve.append({
            "tau": "ungated(0.0)" if tau == 0.0 else tau, "gated_at_k": round(ev["gated_at_k"], 6), "gated_hits": ev["gated_at_k_hits"],
            "helped": ev["gated_helped"], "hurt": ev["gated_hurt"], "skipped_pct": round(ev["skipped_pct"], 2), "escalated_pct": round(ev["escalated_pct"], 2),
        })
        if tau_pref_range is None or (tau_pref_range[0] <= tau <= tau_pref_range[1]):
            sc = (ev["gated_at_k_hits"] - 0.20 * ev["gated_hurt"], ev["skipped_pct"])
            if sc > best_tau_score:
                best_tau_score, chosen_tau = sc, tau
    return best_a, best_ew, chosen_tau, {"best_ungated_dev": best_ev, "tau_curve": curve}


def evaluate_teacher_baseline(
    rows: Sequence[dict[str, Any]], teacher_cache_path: str | Path, top_k: int = 8,
    alpha: float = 0.60, beta: float = 0.85, gamma: float = 0.0, eos_w: float = 0.50, left_anchor: str = "。，",
) -> dict[str, Any] | None:
    p = Path(teacher_cache_path)
    if not p.exists():
        return None
    with open_maybe_gz(p, "rt") as f:
        models_dict = json.load(f).get("models", {})
    if not models_dict:
        return None
    score_table = next(iter(models_dict.values()))
    total, hits = len(rows), 0
    for row in rows:
        cands = row.get("candidates", [])[:top_k]
        if not cands:
            continue
        comm = row.get("committed_prefix", "") or ""
        ctx = f"{left_anchor}{comm}" if comm else left_anchor
        best_i, best_s, effs, t0_cmp = 0, -1e30, [], strip_spaces(cands[0]["text"])
        for idx, c in enumerate(cands):
            entry = score_table.get(f"{ctx}\t{c['text']}" if ctx != left_anchor else c["text"])
            inc_eos = not bool(c.get("has_incomplete_tail", False))
            eff = float(c["lm_score"]) if entry is None else (float(entry[0]) + eos_w * (float(entry[1]) if (inc_eos and entry[1] is not None) else 0.0))
            effs.append(eff)
            sc = float(c["channel_score"]) + (1.0 - alpha) * float(c["lm_score"]) + alpha * (beta * eff + gamma * count_cjk_chars(c["text"]))
            if idx > 0 and is_context_free_symmetric_pair(t0_cmp, strip_spaces(c["text"])):
                if (float(c["channel_score"]) - float(cands[0]["channel_score"])) <= 0.25 and (eff - effs[0]) < 4.0:
                    continue
            if sc > best_s:
                best_s, best_i = sc, idx
        hits += int(strip_spaces(cands[best_i]["text"]) in parse_expected_alts(row.get("expected", "")))
    return {"teacher_rerank_at_k_hits": hits, "teacher_rerank_at_k": hits / max(1, total)}


def make_synthetic_tgrnn01_fixture(seed: int = 0) -> tuple[list[str], TigerMicroConfig, dict[str, Any]]:
    vocab = list(dict.fromkeys(list(SPECIAL_TOKENS) + list("今天天气真不错我是好人的一在了不") + [chr(0x4E00 + i) for i in range(42)]))[:64]
    cfg = TigerMicroConfig(vocab_size=len(vocab), d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32, max_seq_len=32)
    rng = random.Random(seed)
    rmat = lambda r, c: [[rng.uniform(-0.2, 0.2) for _ in range(c)] for _ in range(r)]
    rvec = lambda n: [rng.uniform(0.8, 1.2) for _ in range(n)]
    tensors: dict[str, Any] = {
        "tok_emb": rmat(cfg.vocab_size, cfg.d_model), "final_norm_w": rvec(cfg.d_model),
        "lm_head": rmat(cfg.vocab_size, cfg.d_model), "lm_bias": [rng.uniform(-0.1, 0.1) for _ in range(cfg.vocab_size)],
        "snlm_w_z": [rng.uniform(-0.1, 0.1) for _ in range(cfg.d_model)], "snlm_b_z": [math.log(float(cfg.vocab_size))],
    }
    kv_d = cfg.n_kv_heads * cfg.head_dim
    for l in range(cfg.n_layers):
        tensors.update({
            f"layers.{l}.attn_norm_w": rvec(cfg.d_model), f"layers.{l}.w_q": rmat(cfg.d_model, cfg.d_model),
            f"layers.{l}.w_k": rmat(kv_d, cfg.d_model), f"layers.{l}.w_v": rmat(kv_d, cfg.d_model),
            f"layers.{l}.w_o": rmat(cfg.d_model, cfg.d_model), f"layers.{l}.ffn_norm_w": rvec(cfg.d_model),
            f"layers.{l}.w_gate": rmat(cfg.d_ff, cfg.d_model), f"layers.{l}.w_up": rmat(cfg.d_ff, cfg.d_model),
            f"layers.{l}.w_down": rmat(cfg.d_model, cfg.d_ff),
        })
    return vocab, cfg, tensors


def run_tgrnn01_base_self_test() -> tuple[list[str], TigerMicroConfig]:
    vocab, tiny_cfg, tensors = make_synthetic_tgrnn01_fixture(0)
    char2id = build_char2id(vocab)
    assert tokenize_text("今天 Python_3.12-rc1 价格 99.5 元!  \u3000", char2id) == [char2id["今"], char2id["天"], EN_ID, UNK_ID, UNK_ID, NUM_ID, UNK_ID, UNK_ID]
    seq, clen, tlen = frame_sequence("", "今天", char2id, max_seq_len=16, include_eos=True)
    assert seq == [BOS_ID, char2id["今"], char2id["天"], EOS_ID] and clen == 1 and tlen == 3
    seq2, clen2, tlen2 = frame_sequence("今天天气真不错", "我是", char2id, max_seq_len=16, include_eos=False)
    assert seq2[0] == BOS_ID and clen2 == 8 and tlen2 == 2 and EOS_ID not in seq2
    seq2b, clen2b, _ = frame_sequence("今" * 20, "天", char2id, max_seq_len=64, include_eos=True)
    assert clen2b == 21 and seq2b[0] == BOS_ID and seq2b[-1] == EOS_ID
    seq3, clen3, _ = frame_sequence("今" * 30, "天", char2id, max_seq_len=64, include_eos=True)
    assert clen3 == 24 and seq3[0] == char2id["今"] and seq3[-1] == EOS_ID
    seq4, clen4, tlen4 = frame_sequence("今" * 10, "天" * 12, char2id, max_seq_len=12, include_eos=True)
    assert len(seq4) == 12 and clen4 == 1 and tlen4 == 11 and seq4[-1] == EOS_ID

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tiny.tgrnn"
        nbytes = write_tgrnn01_from_arrays(p, tiny_cfg, vocab, tensors)
        parsed_cfg, v_off, v_bytes, w_off, w_bytes = parse_tgrnn01_header(p.read_bytes())
        assert parsed_cfg.vocab_size == tiny_cfg.vocab_size and v_off == 256 and w_off == ((256 + v_bytes + 7) & ~7) and w_off + w_bytes == nbytes
        patch_tgrnn01_calibration(p, 0.22, 0.15, 2.05, 0.28, 0.25, 1.95, 0.35, 0.20, 3.50)
        patched_cfg, *_ = parse_tgrnn01_header(p.read_bytes())
        assert abs(patched_cfg.alpha_3g - 0.22) < 1e-6 and abs(patched_cfg.gate_tau_5g - 1.95) < 1e-6
        assert abs(patched_cfg.alpha_5g_2code - 0.35) < 1e-6 and abs(patched_cfg.gate_tau_5g_2code - 3.50) < 1e-6

    if Path("data/zh_lm.tsv").exists() and Path("data/tigress.dict.yaml").exists():
        real_vocab = build_vocab("data/zh_lm.tsv", "data/tigress.dict.yaml", 8192)
        assert len(real_vocab) == 8192 and real_vocab[:6] == list(SPECIAL_TOKENS) and all(len(tok) == 1 for tok in real_vocab[6:])
    return vocab, tiny_cfg


__all__ = [
    "BOS_ID", "COMMON_PUNCT", "EN_ID", "EOS_ID", "HEADER_5G_2CODE_FMT", "HEADER_FMT", "HEADER_SIZE",
    "MAGIC", "MAX_HIST_TOKENS", "NUM_ID", "NumpyTgrnn01Reader", "PAD_ID", "PARITY_32_CASES", "SPECIAL_TOKENS",
    "TigerMicroConfig", "UNK_ID", "VERSION", "build_char2id", "build_pretrain_dataset",
    "build_tiger_2code_confusion_table", "build_vocab", "calibrate_on_dev", "collect_distill_queries",
    "collect_framed_eval_candidates", "evaluate_split", "evaluate_teacher_baseline", "extract_clean_sentences",
    "extract_eval_splits", "frame_sequence", "is_cjk_char", "is_handled_nonvocab_char",
    "load_distill_nbest_lists", "load_nbest_rows", "make_micro_6l_config", "make_synthetic_tgrnn01_fixture",
    "open_maybe_gz", "pack_distill_regime_arrays", "parse_tgrnn01_header", "patch_tgrnn01_calibration",
    "run_tgrnn01_base_self_test", "strip_spaces", "synthesize_tiger_confusion_arrays",
    "synthesize_tiger_confusion_pairs", "tokenize_text", "wilson_95_ci", "write_tgrnn01_from_arrays",
]
