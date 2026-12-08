#!/usr/bin/env python3
"""Shared `TGRNN02` / `TGRNN03` BPE tokenizer, quantization, binary I/O, student module, and training routines."""

from __future__ import annotations

import contextlib, copy, gc, gzip, hashlib, json, math, os, random, shutil, struct, sys, time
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
MAGIC_V3, VERSION_V3, TILE_4X128_BYTES = b"TGRNN03\x00", 3, 272
FLAG_BPE_TOKENIZER, FLAG_TIED_LM_HEAD, FLAG_QK_NORM = 1 << 0, 1 << 1, 1 << 2
FLAG_LAYER_INT4_G64, FLAG_NO_LM_BIAS, FLAG_EXACT_LOG_Z, FLAG_EMB_INT4_G64 = 1 << 3, 1 << 4, 1 << 5, 1 << 6
FLAG_TILE_4X128_S4_F16, FLAG_WHT128_WDOWN = 1 << 7, 1 << 8
ARCH_FLAGS_SNLM = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS
ARCH_FLAGS_EXACT_Z = ARCH_FLAGS_SNLM | FLAG_EXACT_LOG_Z
ARCH_FLAGS_E4_SNLM = ARCH_FLAGS_SNLM | FLAG_EMB_INT4_G64
ARCH_FLAGS_E4_EXACT_Z = ARCH_FLAGS_EXACT_Z | FLAG_EMB_INT4_G64
ARCH_FLAGS_TGRNN03 = (
    FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS
    | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN
)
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
    alpha_3g_2code: float = 0.0
    eos_w_3g_2code: float = 0.0
    gate_tau_3g_2code: float = 0.0
    lambda_3g_2code: float = 0.0
    gamma_3g_2code: float = 0.0
    bo_gate_3g_2code: float = 0.0
    bos_char_scale_3g: float | None = None
    bos_char_scale_5g: float = 1.0

    def __post_init__(self) -> None:
        if self.bos_char_scale_3g is not None:
            self.bos_first_tok_scale = float(self.bos_char_scale_3g)

    @property
    def is_tgrnn03(self) -> bool:
        return bool(self.arch_flags & FLAG_TILE_4X128_S4_F16)

    @property
    def effective_bos_char_scale_3g(self) -> float:
        return float(self.bos_char_scale_3g if self.bos_char_scale_3g is not None else self.bos_first_tok_scale)

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


@dataclass
class Tgrnn03Config(Tgrnn02Config):
    bos_first_tok_scale: float = 1.0
    arch_flags: int = ARCH_FLAGS_TGRNN03
    gamma_3g: float = 0.0
    gamma_3g_2code: float = 0.0
    gamma_5g: float = 0.0
    gamma_5g_2code: float = 0.0
    bo_gate_3g: float = 0.0
    bo_gate_3g_2code: float = 0.0
    bo_gate_5g: float = 1.10
    bo_gate_5g_2code: float = 1.40
    bos_char_scale_3g: float | None = 1.0
    bos_char_scale_5g: float = 1.0


def get_compute_dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if (torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16


def is_t4_or_low_vram() -> bool:
    import torch

    return bool(torch.cuda.is_available() and torch.cuda.mem_get_info()[1] < 20 * 1024**3)


def _host_ram_bytes() -> int:
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
        except (ValueError, OSError):
            pass
    return 32 * 1024**3


def select_online_teacher_id(online_teacher_id: str, total_vram_bytes: int, host_ram_bytes: int) -> str:
    """Resolve `auto` teacher while respecting both GPU VRAM and `12.7 GB` Standard Colab host RAM."""
    if online_teacher_id != "auto":
        return online_teacher_id
    if total_vram_bytes >= 30 * 1024**3 or (total_vram_bytes >= 20 * 1024**3 and host_ram_bytes >= 28 * 1024**3):
        return "Qwen/Qwen3-8B-Base"
    if total_vram_bytes >= 20 * 1024**3:
        return "Qwen/Qwen3-4B-Base"
    return "Qwen/Qwen3-0.6B-Base"


def _clear_cuda_and_ipython_refs() -> None:
    """Release IPython output-history and exception-traceback references before freeing CUDA VRAM."""
    sys.last_traceback = None
    try:
        ip = globals().get("get_ipython", lambda: None)()
        if ip is None:
            import builtins

            get_ip = getattr(builtins, "get_ipython", None)
            ip = get_ip() if callable(get_ip) else None
        if ip is not None and isinstance(getattr(ip, "user_ns", None), dict):
            oh = ip.user_ns.get("_oh")
            if isinstance(oh, dict):
                oh.clear()
            for k in ("_", "__", "___"):
                if k in ip.user_ns:
                    ip.user_ns[k] = None
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _atomic_torch_save(obj: Any, path: str | Path) -> None:
    """Crash-safe checkpoint save via `.tmp` + `os.fsync` + `os.replace`."""
    import torch

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def resolve_chime_dev_paths(nb_dir: Path, prefer_prefix: str = "") -> dict[str, Path]:
    def pick(stems: Sequence[str]) -> Path:
        cands: list[str] = []
        for stem in stems:
            if prefer_prefix:
                cands.append(f"{prefer_prefix}{stem}.jsonl.gz")
            cands.extend([
                f"{stem}.jsonl.gz", f"qwen06b_{stem}.jsonl.gz", f"{stem}_v3.jsonl.gz", f"{stem}_v2.jsonl.gz",
            ])
        return next((nb_dir / n for n in cands if (nb_dir / n).exists()), nb_dir / f"{stems[0]}.jsonl.gz")

    return {
        "3g_std": pick(["chime_dev_3g_std"]),
        "3g_2code": pick(["chime_dev_3g_2code"]),
        "5g_std": pick([
            "chime_dev_tgrlm06_std",
            "chime_dev_5g_std",
            "chime_dev_trie98m_std",
            "chime_dev_trie135m_std",
            "chime_dev_trie35m_std",
        ]),
        "5g_2code": pick([
            "chime_dev_tgrlm06_2code",
            "chime_dev_5g_2code",
            "chime_dev_trie98m_2code",
            "chime_dev_trie135m_2code",
            "chime_dev_trie35m_2code",
        ]),
    }


def resolve_k24_distill_specs(nb_dir: Path) -> list[tuple[Path, float, float]]:
    q06b_specs = [
        (nb_dir / "qwen06b_distill_hufu_5g_2code_25k.jsonl.gz", 0.35, 0.45),
        (nb_dir / "qwen06b_distill_multidomain_5g_2code_25k.jsonl.gz", 0.35, 0.45),
        (nb_dir / "qwen06b_distill_hufu_5g_std_6k.jsonl.gz", 0.10, 0.30),
        (nb_dir / "qwen06b_distill_hufu_3g_2code_8k.jsonl.gz", 0.12, 0.45),
        (nb_dir / "qwen06b_distill_hufu_3g_std_5k.jsonl.gz", 0.08, 0.30),
    ]
    if any(p.exists() for p, _, _ in q06b_specs):
        return q06b_specs
    return [
        (nb_dir / "distill_multidomain_5g_2code_24k.jsonl.gz", 0.42, 0.45),
        (nb_dir / "distill_multidomain_3g_2code_8k.jsonl.gz", 0.13, 0.45),
        (nb_dir / "distill_hufu_5g_2code_20k.jsonl.gz", 0.25, 0.45),
        (nb_dir / "distill_hufu_5g_2code.jsonl.gz", 0.06, 0.45),
        (nb_dir / "distill_hufu_3g_2code.jsonl.gz", 0.07, 0.45),
        (nb_dir / "distill_hufu_3g_std.jsonl.gz", 0.07, 0.30),
    ]


def find_existing_bpe_corpus(ckpt_dirs: Sequence[Path], corpus_prefix: str = "corpus_16k") -> Path | None:
    for d in ckpt_dirs:
        if not d.exists():
            continue
        matches = sorted(d.glob(f"{corpus_prefix}_*k.npy"), key=lambda p: p.stat().st_size, reverse=True)
        if matches:
            return matches[0]
    return None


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


def apply_calibrated_tgrnn03_params(
    cfg: Tgrnn02Config,
    cal_3g_std: dict[str, float],
    cal_3g_2code: dict[str, float],
    cal_5g_std: dict[str, float],
    cal_5g_2code: dict[str, float],
    bo_3g: float = 0.0,
    bo_3g2: float = 0.0,
    bo_5g: float = 1.10,
    bo_5g2: float = 1.40,
) -> None:
    """Populate all 4 `TGRNN03` fusion regimes with `char_gamma = 0.0` and split `3g`/`5g` BOS scales."""
    cfg.alpha_3g, cfg.eos_w_3g, cfg.gate_tau_3g, cfg.lambda_3g, cfg.gamma_3g, cfg.bo_gate_3g = (
        float(cal_3g_std["alpha"]), float(cal_3g_std["eos_w"]), float(cal_3g_std["gate_tau"]),
        float(cal_3g_std["lambda_s1"]), 0.0, float(cal_3g_std.get("bo_gate", bo_3g)),
    )
    cfg.alpha_3g_2code, cfg.eos_w_3g_2code, cfg.gate_tau_3g_2code, cfg.lambda_3g_2code, cfg.gamma_3g_2code, cfg.bo_gate_3g_2code = (
        float(cal_3g_2code["alpha"]), float(cal_3g_2code["eos_w"]), float(cal_3g_2code["gate_tau"]),
        float(cal_3g_2code["lambda_s1"]), 0.0, float(cal_3g_2code.get("bo_gate", bo_3g2)),
    )
    cfg.alpha_5g, cfg.eos_w_5g, cfg.gate_tau_5g, cfg.lambda_5g, cfg.gamma_5g, cfg.bo_gate_5g = (
        float(cal_5g_std["alpha"]), float(cal_5g_std["eos_w"]), float(cal_5g_std["gate_tau"]),
        float(cal_5g_std["lambda_s1"]), 0.0, float(cal_5g_std.get("bo_gate", bo_5g)),
    )
    cfg.alpha_5g_2code, cfg.eos_w_5g_2code, cfg.gate_tau_5g_2code, cfg.lambda_5g_2code, cfg.gamma_5g_2code, cfg.bo_gate_5g_2code = (
        float(cal_5g_2code["alpha"]), float(cal_5g_2code["eos_w"]), float(cal_5g_2code["gate_tau"]),
        float(cal_5g_2code["lambda_s1"]), 0.0, float(cal_5g_2code.get("bo_gate", bo_5g2)),
    )
    bos_3g = float(cal_3g_2code.get("bos_scale", cal_3g_std.get("bos_scale", 1.0)))
    cfg.bos_first_tok_scale = bos_3g
    cfg.bos_char_scale_3g = bos_3g
    cfg.bos_char_scale_5g = float(cal_5g_2code.get("bos_scale", 1.0))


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

    def contains_unk_cjk(self, text: str) -> bool:
        """Match `neural.rs::contains_unk_cjk`: True iff any CJK char in `text` lacks a single-char vocab token."""
        return any(is_cjk_cp(ord(ch)) and ord(ch) not in self.known_single_cjk for ch in text)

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


def align16(n: int) -> int:
    return (n + 15) & ~15


def count_cjk_chars_in_token(raw_bytes: bytes) -> int:
    """Match `neural.rs::count_cjk_chars_in_token`: count CJK codepoints in UTF-8 token, clamped to `[1, 255]`."""
    try:
        s = raw_bytes.decode("utf-8")
        cjk = sum(1 for ch in s if is_cjk_cp(ord(ch)))
    except UnicodeDecodeError:
        cjk = 0
    return max(1, min(255, cjk))


def _rust_round_f32(x: Any) -> Any:
    """Match Rust `f32::round()` (ties away from zero)."""
    return np.trunc(x + np.copysign(np.float32(0.5), x))


def _fast_exp_neg_f32(x: Any) -> Any:
    """Match `neural.rs::fast_exp_neg_f32` polynomial exp for `x <= 0`."""
    xc = np.maximum(np.asarray(x, dtype=np.float32), np.float32(-86.0))
    inv_ln2 = np.float32(1.4426950408889634)
    ln2_hi = np.float32(0.69314575)
    ln2_lo = np.float32(1.4286068e-6)
    k = (xc * inv_ln2 - np.float32(0.5)).astype(np.int32)
    kf = k.astype(np.float32)
    r = (xc - kf * ln2_hi) - kf * ln2_lo
    p = np.float32(1.3888889e-3) * r + np.float32(8.333334e-3)
    p = p * r + np.float32(4.1666668e-2)
    p = p * r + np.float32(1.6666667e-1)
    p = p * r + np.float32(0.5)
    p = p * r + np.float32(1.0)
    p = p * r + np.float32(1.0)
    pow2 = ((k + 127).astype(np.uint32) << np.uint32(23)).view(np.float32)
    return (p * pow2).astype(np.float32)


def fwht128_numpy(x: Any) -> Any:
    """Normalized orthogonal block-128 Sylvester Walsh-Hadamard transform (`H_128 / sqrt(128)`)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    cols = orig_shape[-1]
    assert cols >= 128 and cols % 128 == 0, f"fwht128 requires last dim >= 128 and % 128 == 0, got {cols}"
    y = arr.reshape(*orig_shape[:-1], cols // 128, 128).copy()
    for h in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(*orig_shape[:-1], cols // 128, 128 // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack((a + b, a - b), axis=-2).reshape(*orig_shape[:-1], cols // 128, 128)
    inv_sqrt_128 = np.float32(math.sqrt(0.5) * 0.125)
    return (y * inv_sqrt_128).reshape(orig_shape).astype(np.float32)


def quantize_tile4x128_s4_f16(w: Any) -> bytes:
    """Quantize a 2D float32 matrix `(rows, cols)` (`cols % 128 == 0`) into `TGRNN03` `272 B` `Tile4x128` bytes."""
    wf = np.asarray(w, dtype=np.float32)
    assert wf.ndim == 2, f"Tile4x128 expects 2D matrix, got shape {wf.shape}"
    rows, cols = wf.shape
    assert cols >= 128 and cols % 128 == 0, f"Tile4x128 requires cols >= 128 and cols % 128 == 0, got {cols}"
    if not np.all(np.isfinite(wf)):
        raise ValueError("Non-finite float32 encountered while quantizing Tile4x128")

    groups = cols // 128
    padded_rows = (rows + 3) & ~3
    row_blocks = padded_rows // 4
    if padded_rows > rows:
        pad = np.zeros((padded_rows - rows, cols), dtype=np.float32)
        wf = np.concatenate([wf, pad], axis=0)

    wg = wf.reshape(row_blocks, 4, groups, 128).transpose(0, 2, 1, 3)  # (row_blocks, groups, 4, 128)
    min_v = np.min(wg, axis=-1)
    max_v = np.max(wg, axis=-1)
    scale = np.where(max_v > min_v, (max_v - min_v) / np.float32(15.0), np.float32(0.0)).astype(np.float32)
    scale_f16 = np.clip(scale, np.float32(-65504.0), np.float32(65504.0)).astype("<f2")
    s_f = scale_f16.astype(np.float32)
    zb = min_v + np.float32(8.0) * s_f
    zb_f16 = np.clip(zb, np.float32(-65504.0), np.float32(65504.0)).astype("<f2")
    zb_f = zb_f16.astype(np.float32)

    safe_s = np.where(s_f > 0.0, s_f, np.float32(1.0))
    inv = np.where(s_f > 0.0, np.float32(1.0) / safe_s, np.float32(0.0)).astype(np.float32)
    q_raw = (wg - zb_f[..., None]) * inv[..., None]
    q = np.clip(_rust_round_f32(q_raw), -8.0, 7.0).astype(np.int8)

    if padded_rows > rows:
        pad_count = padded_rows - rows
        scale_f16[-1, :, 4 - pad_count :] = np.float16(0.0)
        zb_f16[-1, :, 4 - pad_count :] = np.float16(0.0)
        q[-1, :, 4 - pad_count :, :] = 0

    q_u8 = q.view(np.uint8) & np.uint8(0x0F)
    packed = ((q_u8[..., 64:128] << np.uint8(4)) | q_u8[..., 0:64]).astype(np.uint8)

    scales_b = np.ascontiguousarray(scale_f16, dtype="<f2").view(np.uint8).reshape(row_blocks, groups, 8)
    zbs_b = np.ascontiguousarray(zb_f16, dtype="<f2").view(np.uint8).reshape(row_blocks, groups, 8)
    nibs_b = np.ascontiguousarray(packed, dtype=np.uint8).reshape(row_blocks, groups, 256)
    return np.ascontiguousarray(np.concatenate([scales_b, zbs_b, nibs_b], axis=-1)).tobytes()


def unpack_tile4x128_s4_f16(tile_bytes: bytes | memoryview, rows: int, cols: int) -> dict[str, Any]:
    """Unpack `TGRNN03` `Tile4x128` bytes into `(scales, zbs, s4_i8, f32)` arrays."""
    assert cols >= 128 and cols % 128 == 0
    groups = cols // 128
    padded_rows = (rows + 3) & ~3
    row_blocks = padded_rows // 4
    expected = row_blocks * groups * TILE_4X128_BYTES
    assert len(tile_bytes) == expected, f"Tile4x128 byte length mismatch: {len(tile_bytes)} != {expected}"

    tiles = np.frombuffer(tile_bytes, dtype=np.uint8).reshape(row_blocks, groups, TILE_4X128_BYTES)
    scales_f16 = tiles[:, :, 0:8].copy().view("<f2")
    zbs_f16 = tiles[:, :, 8:16].copy().view("<f2")
    if not (np.all(np.isfinite(scales_f16)) and np.all(np.isfinite(zbs_f16))):
        raise ValueError("TGRNN03 non-finite f16 scale/zero_bias in Tile4x128")

    scales = scales_f16.astype(np.float32).transpose(0, 2, 1).reshape(padded_rows, groups)[:rows].copy()
    zbs = zbs_f16.astype(np.float32).transpose(0, 2, 1).reshape(padded_rows, groups)[:rows].copy()
    nib = tiles[:, :, 16:272].reshape(row_blocks, groups, 4, 64)
    lo = (nib << np.uint8(4)).view(np.int8) >> np.int8(4)
    hi = nib.view(np.int8) >> np.int8(4)
    w_s4 = np.concatenate([lo, hi], axis=-1).transpose(0, 2, 1, 3).reshape(padded_rows, groups, 128)[:rows].copy()
    w_f32 = (scales[:, :, None] * w_s4.astype(np.float32) + zbs[:, :, None]).reshape(rows, cols).astype(np.float32)
    return {"scales": scales, "zbs": zbs, "s4": w_s4, "f32": w_f32, "rows": rows, "cols": cols, "groups": groups}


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


def estimate_tgrnn02_bytes(cfg: Tgrnn02Config, vocab_bytes_len: int | None = None, merges_count: int | None = None) -> int:
    """Compute exact (when vocab/merges sizes provided) or projected `TGRNN02` binary size in bytes."""
    use_layer_int4 = bool(cfg.arch_flags & FLAG_LAYER_INT4_G64)
    use_emb_int4 = bool(cfg.arch_flags & FLAG_EMB_INT4_G64)
    use_qk_norm = bool(cfg.arch_flags & FLAG_QK_NORM)
    tied_head = bool(cfg.arch_flags & FLAG_TIED_LM_HEAD)
    no_bias = bool(cfg.arch_flags & FLAG_NO_LM_BIAS)

    v_len = (cfg.vocab_size * 7) if vocab_bytes_len is None else int(vocab_bytes_len)
    m_cnt = max(0, cfg.vocab_size - 259) if merges_count is None else int(merges_count)
    pos = (HEADER_SIZE + v_len + 7) & ~7
    weights_offset = (pos + m_cnt * 6 + 7) & ~7
    w_len = 0

    def add_f32(n: int) -> None:
        nonlocal w_len
        w_len = align4(w_len) + n * 4

    def add_ql(rows: int, cols: int, int4: bool) -> None:
        nonlocal w_len
        if int4:
            n_grp = cols // 64
            add_f32(rows * n_grp)
            add_f32(rows * n_grp)
            w_len += rows * (cols // 2)
        else:
            add_f32(rows)
            w_len += rows * cols

    add_ql(cfg.vocab_size, cfg.d_model, use_emb_int4)
    for _ in range(cfg.n_layers):
        add_f32(cfg.d_model)
        add_ql(cfg.q_dim, cfg.d_model, use_layer_int4)
        add_ql(cfg.kv_dim, cfg.d_model, use_layer_int4)
        add_ql(cfg.kv_dim, cfg.d_model, use_layer_int4)
        if use_qk_norm:
            add_f32(cfg.head_dim)
            add_f32(cfg.head_dim)
        add_ql(cfg.d_model, cfg.q_dim, use_layer_int4)
        add_f32(cfg.d_model)
        add_ql(cfg.d_ff, cfg.d_model, use_layer_int4)
        add_ql(cfg.d_ff, cfg.d_model, use_layer_int4)
        add_ql(cfg.d_model, cfg.d_ff, use_layer_int4)
    add_f32(cfg.d_model)
    if not tied_head:
        add_ql(cfg.vocab_size, cfg.d_model, use_emb_int4)
    if not no_bias:
        add_f32(cfg.vocab_size)
    add_f32(cfg.d_model)
    add_f32(1)
    return weights_offset + w_len


def estimate_tgrnn03_bytes(cfg: Tgrnn02Config, vocab_bytes_len: int | None = None, merges_count: int | None = None) -> int:
    """Compute exact (when vocab/merges sizes provided) or projected `TGRNN03` binary size in bytes."""
    assert cfg.d_model % 128 == 0 and cfg.d_ff % 128 == 0 and cfg.q_dim % 128 == 0 and cfg.kv_dim > 0, (
        f"TGRNN03 invalid dims: d_model={cfg.d_model}, d_ff={cfg.d_ff}, q_dim={cfg.q_dim}, kv_dim={cfg.kv_dim}"
    )
    use_qk_norm = bool(cfg.arch_flags & FLAG_QK_NORM)
    tied_head = bool(cfg.arch_flags & FLAG_TIED_LM_HEAD)

    v_len = (cfg.vocab_size * 7) if vocab_bytes_len is None else int(vocab_bytes_len)
    m_cnt = max(0, cfg.vocab_size - 259) if merges_count is None else int(merges_count)
    pos = align4(HEADER_SIZE + v_len) if m_cnt > 0 else (HEADER_SIZE + v_len)
    weights_offset = align16(pos + m_cnt * 6)
    w_len = 0

    def add_f32(n: int) -> None:
        nonlocal w_len
        w_len = align4(w_len) + n * 4

    def add_tile(rows: int, cols: int) -> None:
        nonlocal w_len
        w_len = align16(w_len)
        row_blocks = ((rows + 3) & ~3) // 4
        w_len += row_blocks * (cols // 128) * TILE_4X128_BYTES

    add_tile(cfg.vocab_size, cfg.d_model)
    for _ in range(cfg.n_layers):
        add_f32(cfg.d_model)
        add_f32(cfg.d_model)
        if use_qk_norm:
            add_f32(cfg.head_dim)
            add_f32(cfg.head_dim)
        w_len = align16(w_len)
        add_tile(cfg.q_dim, cfg.d_model)
        add_tile(cfg.kv_dim, cfg.d_model)
        add_tile(cfg.kv_dim, cfg.d_model)
        add_tile(cfg.d_model, cfg.q_dim)
        add_tile(cfg.d_ff, cfg.d_model)
        add_tile(cfg.d_ff, cfg.d_model)
        add_tile(cfg.d_model, cfg.d_ff)
    add_f32(cfg.d_model)
    if not tied_head:
        add_tile(cfg.vocab_size, cfg.d_model)
    return weights_offset + w_len


def write_tgrnn03_binary(
    out_path: str | Path,
    cfg: Tgrnn02Config,
    vocab_bytes_list: Sequence[bytes],
    merges: Sequence[tuple[int, int, int]],
    weights: dict[str, Any],
    w_down_already_wht: bool = False,
) -> int:
    """Serialize a `TGRNN03` binary matching `crates/tiger-core/src/neural.rs` bit-for-bit."""
    assert len(vocab_bytes_list) == cfg.vocab_size
    required = FLAG_BPE_TOKENIZER | FLAG_TILE_4X128_S4_F16 | FLAG_EXACT_LOG_Z | FLAG_NO_LM_BIAS
    forbidden = FLAG_LAYER_INT4_G64 | FLAG_EMB_INT4_G64
    assert (cfg.arch_flags & required) == required and (cfg.arch_flags & forbidden) == 0, (
        f"Invalid TGRNN03 arch_flags: {cfg.arch_flags:#x}"
    )
    assert cfg.d_model % 128 == 0 and cfg.d_ff % 128 == 0 and cfg.q_dim % 128 == 0 and cfg.kv_dim > 0, (
        f"TGRNN03 invalid dims: d_model={cfg.d_model}, d_ff={cfg.d_ff}, q_dim={cfg.q_dim}, kv_dim={cfg.kv_dim}"
    )

    use_qk_norm = bool(cfg.arch_flags & FLAG_QK_NORM)
    tied_head = bool(cfg.arch_flags & FLAG_TIED_LM_HEAD)
    use_wht = bool(cfg.arch_flags & FLAG_WHT128_WDOWN)

    vocab_blob = b"".join(struct.pack("<H", len(b)) + bytes(b) for b in vocab_bytes_list)
    vocab_offset, vocab_bytes_len = HEADER_SIZE, len(vocab_blob)
    if merges:
        merges_offset = align4(vocab_offset + vocab_bytes_len)
        pad_after_vocab = merges_offset - (vocab_offset + vocab_bytes_len)
        m_blob = b"".join(struct.pack("<HHH", l, r, m) for (l, r, m) in merges)
        merges_bytes_len = len(m_blob)
        pos = merges_offset + merges_bytes_len
    else:
        merges_offset, merges_bytes_len, pad_after_vocab, m_blob = 0, 0, 0, b""
        pos = vocab_offset + vocab_bytes_len

    weights_offset = align16(pos)
    pad_before_weights = weights_offset - pos
    w_buf = bytearray()

    def push_f32(arr: Any) -> None:
        if rem := len(w_buf) % 4:
            w_buf.extend(b"\x00" * (4 - rem))
        a = np.asarray(arr, dtype="<f4").reshape(-1)
        if not np.all(np.isfinite(a)):
            raise ValueError("Non-finite float32 encountered while serializing TGRNN03")
        w_buf.extend(a.tobytes())

    def push_align16() -> None:
        if rem := len(w_buf) % 16:
            w_buf.extend(b"\x00" * (16 - rem))

    def push_tile(mat: Any) -> None:
        push_align16()
        w_buf.extend(quantize_tile4x128_s4_f16(mat))

    push_tile(weights["tok_emb"])
    for l in range(cfg.n_layers):
        push_f32(weights[f"layers.{l}.attn_norm_w"])
        push_f32(weights[f"layers.{l}.ffn_norm_w"])
        if use_qk_norm:
            push_f32(weights[f"layers.{l}.q_norm_w"])
            push_f32(weights[f"layers.{l}.k_norm_w"])
        push_align16()
        for k in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up"):
            push_tile(weights[f"layers.{l}.{k}"])
        w_down = weights[f"layers.{l}.w_down"]
        if use_wht and not w_down_already_wht:
            w_down = fwht128_numpy(w_down)
        push_tile(w_down)

    push_f32(weights["final_norm_w"])
    if not tied_head:
        push_tile(weights["lm_head"])

    weights_bytes_len = len(w_buf)
    total_file_bytes = weights_offset + weights_bytes_len
    bos_3g = cfg.effective_bos_char_scale_3g
    bos_5g = float(cfg.bos_char_scale_5g)

    hdr = bytearray(HEADER_SIZE)
    hdr[0:8] = MAGIC_V3
    struct.pack_into(
        "<IIQIIIIIIIffIffffffQQQQ", hdr, 8, VERSION_V3, HEADER_SIZE, total_file_bytes,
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
    struct.pack_into(
        "<IIQQIHHf", hdr, 168,
        cfg.head_dim, cfg.arch_flags, merges_offset, merges_bytes_len, len(merges), cfg.bos_id, cfg.eos_id, bos_3g,
    )
    struct.pack_into(
        "<7f", hdr, 204,
        cfg.alpha_3g_2code, cfg.eos_w_3g_2code, cfg.gate_tau_3g_2code,
        cfg.lambda_3g_2code, cfg.gamma_3g_2code, cfg.bo_gate_3g_2code, bos_5g,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    with tmp_p.open("wb") as f:
        f.write(hdr + vocab_blob + (b"\x00" * pad_after_vocab) + m_blob + (b"\x00" * pad_before_weights) + w_buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, out_p)
    return total_file_bytes


def patch_tgrnn03_calibration_header(bin_path: str | Path, cfg: Tgrnn02Config) -> None:
    """Atomic patch of all 4 fusion regimes + `bos_char_scale_{3g,5g}` in a `TGRNN03` binary header."""
    dst = Path(bin_path)
    buf = bytearray(dst.read_bytes())
    assert bytes(buf[:8]) == MAGIC_V3, f"Expected TGRNN03 magic in {dst}"
    struct.pack_into("<Iffffff", buf, 60, cfg.top_k_rerank, cfg.alpha_3g, cfg.eos_w_3g, cfg.gate_tau_3g, cfg.alpha_5g, cfg.eos_w_5g, cfg.gate_tau_5g)
    struct.pack_into(
        "<12f", buf, 120, cfg.alpha_5g_2code, cfg.eos_w_5g_2code, cfg.gate_tau_5g_2code,
        cfg.lambda_3g, cfg.gamma_3g, cfg.bo_gate_3g, cfg.lambda_5g, cfg.gamma_5g, cfg.bo_gate_5g,
        cfg.lambda_5g_2code, cfg.gamma_5g_2code, cfg.bo_gate_5g_2code,
    )
    struct.pack_into(
        "<8f", buf, 200, cfg.effective_bos_char_scale_3g,
        cfg.alpha_3g_2code, cfg.eos_w_3g_2code, cfg.gate_tau_3g_2code,
        cfg.lambda_3g_2code, cfg.gamma_3g_2code, cfg.bo_gate_3g_2code, float(cfg.bos_char_scale_5g),
    )
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def make_synthetic_tgrnn03_weights(cfg: Tgrnn02Config, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    weights: dict[str, Any] = {
        "tok_emb": rng.normal(0, 0.15, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32),
        "final_norm_w": np.ones(cfg.d_model, dtype=np.float32),
    }
    for l in range(cfg.n_layers):
        weights.update({
            f"layers.{l}.attn_norm_w": np.ones(cfg.d_model, dtype=np.float32),
            f"layers.{l}.ffn_norm_w": np.ones(cfg.d_model, dtype=np.float32),
            f"layers.{l}.q_norm_w": np.ones(cfg.head_dim, dtype=np.float32),
            f"layers.{l}.k_norm_w": np.ones(cfg.head_dim, dtype=np.float32),
            f"layers.{l}.w_q": rng.normal(0, 0.02, size=(cfg.q_dim, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_k": rng.normal(0, 0.02, size=(cfg.kv_dim, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_v": rng.normal(0, 0.02, size=(cfg.kv_dim, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_o": rng.normal(0, 0.02, size=(cfg.d_model, cfg.q_dim)).astype(np.float32),
            f"layers.{l}.w_gate": rng.normal(0, 0.02, size=(cfg.d_ff, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_up": rng.normal(0, 0.02, size=(cfg.d_ff, cfg.d_model)).astype(np.float32),
            f"layers.{l}.w_down": rng.normal(0, 0.02, size=(cfg.d_model, cfg.d_ff)).astype(np.float32),
        })
    if not bool(cfg.arch_flags & FLAG_TIED_LM_HEAD):
        weights["lm_head"] = rng.normal(0, 0.15, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32)
    return weights


def write_tgrnn02_binary(
    out_path: str | Path, cfg: Tgrnn02Config, vocab_bytes_list: Sequence[bytes],
    merges: Sequence[tuple[int, int, int]], weights: dict[str, Any],
) -> int:
    assert len(vocab_bytes_list) == cfg.vocab_size
    use_int4 = bool(cfg.arch_flags & FLAG_LAYER_INT4_G64)
    use_emb_int4 = bool(cfg.arch_flags & FLAG_EMB_INT4_G64)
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

    def push_int4_ql(mat: Any) -> None:
        sc, mn, pk = quantize_u4_group64(mat)
        push_f32(sc)
        push_f32(mn)
        w_buf.extend(pk.tobytes())

    def push_emb_ql(mat: Any) -> None:
        if use_emb_int4:
            push_int4_ql(mat)
        else:
            push_int8_ql(mat)

    def push_layer_ql(mat: Any) -> None:
        if use_int4:
            push_int4_ql(mat)
        else:
            push_int8_ql(mat)

    push_emb_ql(weights["tok_emb"])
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
        push_emb_ql(weights["lm_head"])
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
    if not bool(cfg.arch_flags & FLAG_TIED_LM_HEAD):
        weights["lm_head"] = rng.normal(0, 0.2, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32)
    if not bool(cfg.arch_flags & FLAG_NO_LM_BIAS):
        weights["lm_bias"] = rng.normal(0, 0.05, size=(cfg.vocab_size,)).astype(np.float32)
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
        self.use_emb_int4 = bool(arch_flags & FLAG_EMB_INT4_G64)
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

        def rd_i4_ql(rows: int, cols: int) -> Any:
            nonlocal wpos
            n_grp = cols // 64
            sc, mn = rd_f32_arr(rows * n_grp), rd_f32_arr(rows * n_grp)
            pk = np.frombuffer(raw, dtype=np.uint8, count=rows * (cols // 2), offset=wpos).reshape(rows, cols // 2)
            wpos += rows * (cols // 2)
            return dequant_u4_group64(sc, mn, pk, rows, cols)

        def rd_emb_ql(rows: int, cols: int) -> Any:
            return rd_i4_ql(rows, cols) if self.use_emb_int4 else rd_i8_ql(rows, cols)

        def rd_layer_ql(rows: int, cols: int) -> Any:
            return rd_i4_ql(rows, cols) if use_int4 else rd_i8_ql(rows, cols)

        self.tok_emb = rd_emb_ql(vocab_size, d_model)
        q_dim, kv_dim = n_heads * self.head_dim, n_kv_heads * self.head_dim
        self.layers = []
        for _ in range(n_layers):
            layer: dict[str, Any] = {"attn_norm_w": rd_f32_arr(d_model), "w_q": rd_layer_ql(q_dim, d_model), "w_k": rd_layer_ql(kv_dim, d_model), "w_v": rd_layer_ql(kv_dim, d_model)}
            if use_qk_norm:
                layer["q_norm_w"], layer["k_norm_w"] = rd_f32_arr(self.head_dim), rd_f32_arr(self.head_dim)
            layer.update({"w_o": rd_layer_ql(d_model, q_dim), "ffn_norm_w": rd_f32_arr(d_model), "w_gate": rd_layer_ql(d_ff, d_model), "w_up": rd_layer_ql(d_ff, d_model), "w_down": rd_layer_ql(d_model, d_ff)})
            self.layers.append(layer)

        self.final_norm_w = rd_f32_arr(d_model)
        self.lm_head = self.tok_emb if tied_head else rd_emb_ql(vocab_size, d_model)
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


class NumpyTgrnn03ExactZReader:
    """Bit-exact pure-NumPy reference reader for `TGRNN03` (`Tile4x128` + `WHT-128` + 4-regime + `Exact-Z`)."""

    def __init__(self, path: str | Path) -> None:
        raw = Path(path).read_bytes()
        assert raw[:8] == MAGIC_V3, f"Expected TGRNN03 magic, got {raw[:8]!r}"
        (
            ver, hdr_sz, tot_bytes, vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len,
            rope_theta, rms_eps, top_k, a3, e3, g3, a5, e5, g5,
            vocab_offset, vocab_bytes, weights_offset, _weights_bytes,
        ) = struct.unpack_from("<IIQIIIIIIIffIffffffQQQQ", raw, 8)
        assert ver == VERSION_V3 and hdr_sz == HEADER_SIZE and tot_bytes == len(raw)
        a52, e52, g52, l3, m3, b3, l5, m5, b5, l52, m52, b52 = struct.unpack_from("<12f", raw, 120)
        exp_hd, arch_flags, merges_offset, merges_bytes, merges_count, bos_id, eos_id, raw_bs3 = struct.unpack_from("<IIQQIHHf", raw, 168)
        a32, e32, g32, l32, m32, b32, raw_bs5 = struct.unpack_from("<7f", raw, 204)

        self.format_tag = "TGRNN03"
        self.vocab_size, self.d_model, self.n_layers = vocab_size, d_model, n_layers
        self.n_heads, self.n_kv_heads, self.d_ff = n_heads, n_kv_heads, d_ff
        self.head_dim = exp_hd if exp_hd > 0 else (d_model // n_heads)
        self.max_seq_len, self.rope_theta, self.rms_eps, self.top_k_rerank = max_seq_len, rope_theta, rms_eps, top_k
        self.arch_flags, self.bos_id, self.eos_id = arch_flags, bos_id, eos_id
        self.bos_char_scale_3g = 1.0 if raw_bs3 == 0.0 else float(np.clip(raw_bs3, 0.0, 2.0))
        self.bos_first_tok_scale = self.bos_char_scale_3g
        self.bos_char_scale_5g = 1.0 if raw_bs5 == 0.0 else float(np.clip(raw_bs5, 0.0, 2.0))

        r_3g_std = {"alpha": a3, "eos_w": e3, "gate_tau": g3, "lambda_s1": l3, "char_gamma": m3, "bo_gate": b3}
        r_3g_2c = r_3g_std.copy() if all(v == 0.0 for v in (a32, e32, g32, l32, m32, b32)) else {
            "alpha": a32, "eos_w": e32, "gate_tau": g32, "lambda_s1": l32, "char_gamma": m32, "bo_gate": b32,
        }
        r_5g_std = {"alpha": a5, "eos_w": e5, "gate_tau": g5, "lambda_s1": l5, "char_gamma": m5, "bo_gate": b5}
        r_5g_2c = r_5g_std.copy() if all(v == 0.0 for v in (a52, e52, g52, l52, m52, b52)) else {
            "alpha": a52, "eos_w": e52, "gate_tau": g52, "lambda_s1": l52, "char_gamma": m52, "bo_gate": b52,
        }
        self.regimes = {"3g_std": r_3g_std, "3g_2code": r_3g_2c, "5g_std": r_5g_std, "5g_2code": r_5g_2c}

        vb, vpos, v_list = raw[vocab_offset : vocab_offset + vocab_bytes], 0, []
        self.tok_char_counts: list[int] = []
        for _ in range(vocab_size):
            ln = struct.unpack_from("<H", vb, vpos)[0]
            tok_b = vb[vpos + 2 : vpos + 2 + ln]
            v_list.append(tok_b)
            self.tok_char_counts.append(count_cjk_chars_in_token(tok_b))
            vpos += 2 + ln

        m_list = [struct.unpack_from("<HHH", raw[merges_offset : merges_offset + merges_bytes], i * 6) for i in range(merges_count)] if merges_count > 0 else []
        self.tokenizer = ByteLevelBpeTokenizer(v_list, m_list, bos_id=bos_id, eos_id=eos_id)

        assert weights_offset % 16 == 0, f"TGRNN03 weights_offset={weights_offset} not 16B-aligned"
        wpos = weights_offset
        use_qk_norm = bool(arch_flags & FLAG_QK_NORM)
        tied_head = bool(arch_flags & FLAG_TIED_LM_HEAD)
        self.has_wht128_wdown = bool(arch_flags & FLAG_WHT128_WDOWN)

        def rd_f32_arr(n: int) -> Any:
            nonlocal wpos
            wpos = align4(wpos)
            arr = np.frombuffer(raw, dtype="<f4", count=n, offset=wpos).astype(np.float32).copy()
            wpos += n * 4
            return arr

        def rd_tile_ql(rows: int, cols: int) -> dict[str, Any]:
            nonlocal wpos
            assert wpos % 16 == 0, f"TGRNN03 Tile4x128 offset {wpos} not 16B-aligned"
            n_bytes = (((rows + 3) & ~3) // 4) * (cols // 128) * TILE_4X128_BYTES
            res = unpack_tile4x128_s4_f16(raw[wpos : wpos + n_bytes], rows, cols)
            wpos += n_bytes
            return res

        self.tok_emb_tile = rd_tile_ql(vocab_size, d_model)
        self.tok_emb = self.tok_emb_tile["f32"]
        q_dim, kv_dim = n_heads * self.head_dim, n_kv_heads * self.head_dim
        self.layer_tiles: list[dict[str, Any]] = []
        self.layers: list[dict[str, Any]] = []
        for _ in range(n_layers):
            lt: dict[str, Any] = {"attn_norm_w": rd_f32_arr(d_model), "ffn_norm_w": rd_f32_arr(d_model)}
            if use_qk_norm:
                lt["q_norm_w"], lt["k_norm_w"] = rd_f32_arr(self.head_dim), rd_f32_arr(self.head_dim)
            wpos = align16(wpos)
            for name, r, c in (
                ("w_q", q_dim, d_model), ("w_k", kv_dim, d_model), ("w_v", kv_dim, d_model),
                ("w_o", d_model, q_dim), ("w_gate", d_ff, d_model), ("w_up", d_ff, d_model), ("w_down", d_model, d_ff),
            ):
                lt[name] = rd_tile_ql(r, c)
            self.layer_tiles.append(lt)
            self.layers.append({k: (v["f32"] if isinstance(v, dict) else v) for k, v in lt.items()})

        self.final_norm_w = rd_f32_arr(d_model)
        if tied_head:
            self.lm_head_tile = self.tok_emb_tile
        else:
            wpos = align16(wpos)
            self.lm_head_tile = rd_tile_ql(vocab_size, d_model)
        self.lm_head = self.lm_head_tile["f32"]
        self.snlm_w_z = np.zeros(d_model, dtype=np.float32)
        self.snlm_b_z = 0.0

        angles = np.arange(max_seq_len, dtype=np.float32)[:, None] / (
            rope_theta ** (2.0 * np.arange(self.head_dim // 2, dtype=np.float32)[None, :] / self.head_dim)
        )
        self.cos, self.sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

    @property
    def use_exact_log_z(self) -> bool:
        return True

    def bos_char_scale(self, has_fivegram: bool) -> float:
        return self.bos_char_scale_5g if has_fivegram else self.bos_char_scale_3g

    def active_fusion_params(self, has_fivegram: bool, is_2code: bool) -> dict[str, float]:
        key = ("5g_2code" if is_2code else "5g_std") if has_fivegram else ("3g_2code" if is_2code else "3g_std")
        return self.regimes[key]

    def export_logical_layers(self) -> list[dict[str, Any]]:
        """Return float32 layer dicts with `w_down` un-rotated if `FLAG_WHT128_WDOWN` is set."""
        out = []
        for ld in self.layers:
            d = {k: v.copy() for k, v in ld.items()}
            if self.has_wht128_wdown:
                d["w_down"] = fwht128_numpy(d["w_down"])
            out.append(d)
        return out

    def _rms(self, x: Any, w: Any) -> Any:
        xf = x.astype(np.float32)
        return (xf * (np.float32(1.0) / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(self.rms_eps))) * w).astype(np.float32)

    @staticmethod
    def _tile_matmul(x: Any, tile: dict[str, Any], quant_mode: str = "i8") -> Any:
        if quant_mode not in ("i8", "i16", "f32"):
            raise ValueError(f"Unsupported TGRNN03 quant_mode: {quant_mode!r}")
        xf = np.asarray(x, dtype=np.float32)
        if quant_mode == "f32":
            return (xf @ tile["f32"].T).astype(np.float32)
        qmax = np.float32(127.0 if quant_mode == "i8" else 16383.0)
        t_len, groups, rows = xf.shape[0], tile["groups"], tile["rows"]
        xg = xf.reshape(t_len, groups, 128)
        max_abs = np.max(np.abs(xg), axis=-1)
        x_sum = np.sum(xg, axis=-1)
        x_scale = max_abs / qmax
        safe_xs = np.where(x_scale > 0.0, x_scale, np.float32(1.0))
        inv = np.where(x_scale > 0.0, np.float32(1.0) / safe_xs, np.float32(0.0)).astype(np.float32)
        x_q = np.clip(_rust_round_f32(xg * inv[..., None]), -qmax, qmax).astype(np.int32)
        w_s4 = tile["s4"].astype(np.int32)
        w_scales, w_zbs = tile["scales"], tile["zbs"]
        out = np.zeros((t_len, rows), dtype=np.float32)
        for g in range(groups):
            dots = (x_q[:, g, :] @ w_s4[:, g, :].T).astype(np.float32)
            out += dots * (x_scale[:, g : g + 1] * w_scales[:, g][None, :]) + x_sum[:, g : g + 1] * w_zbs[:, g][None, :]
        return out

    def exact_z_step_log_probs(self, h_final: Any, quant_mode: str = "i8") -> Any:
        """Compute locally normalized Exact-Z log-probs `log P(v | h)` using identical `quant_mode` for numerator & `log_z`."""
        hf_2d = np.asarray(h_final, dtype=np.float32)
        squeeze = hf_2d.ndim == 1
        if squeeze:
            hf_2d = hf_2d[None, :]
        logits = self._tile_matmul(hf_2d, self.lm_head_tile, quant_mode).astype(np.float64)
        max_l = np.max(logits, axis=-1, keepdims=True)
        log_z = max_l + np.log(np.sum(np.exp(logits - max_l), axis=-1, keepdims=True))
        lps = logits - log_z
        return lps[0] if squeeze else lps

    def forward_hidden(self, tokens: Sequence[int], quant_mode: str = "i8") -> Any:
        inp = np.array(tokens, dtype=np.int64)
        t_len, hd, half, kv_rep = len(inp), self.head_dim, self.head_dim // 2, self.n_heads // self.n_kv_heads
        x = self.tok_emb[inp].copy()
        cos, sin = self.cos[:t_len][:, None, :], self.sin[:t_len][:, None, :]
        mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)[None, :, :]
        round_kv_f16 = quant_mode != "f32"

        for lt in self.layer_tiles:
            h = self._rms(x, lt["attn_norm_w"])
            q = self._tile_matmul(h, lt["w_q"], quant_mode).reshape(t_len, self.n_heads, hd)
            k = self._tile_matmul(h, lt["w_k"], quant_mode).reshape(t_len, self.n_kv_heads, hd)
            v = self._tile_matmul(h, lt["w_v"], quant_mode).reshape(t_len, self.n_kv_heads, hd)
            if "q_norm_w" in lt:
                q, k = self._rms(q, lt["q_norm_w"]), self._rms(k, lt["k_norm_w"])
            q = np.concatenate([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], axis=-1)
            k = np.concatenate([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], axis=-1)
            if round_kv_f16:
                k = k.astype(np.float16).astype(np.float32)
                v = v.astype(np.float16).astype(np.float32)
            if kv_rep > 1:
                k, v = np.repeat(k, kv_rep, axis=1), np.repeat(v, kv_rep, axis=1)
            att = (np.transpose(q, (1, 0, 2)) @ np.transpose(k, (1, 2, 0))) * np.float32(1.0 / math.sqrt(hd)) + mask
            att_shift = att - np.max(att, axis=-1, keepdims=True)
            att_e = _fast_exp_neg_f32(att_shift) if quant_mode != "f32" else np.exp(att_shift)
            ao = np.transpose((att_e / np.sum(att_e, axis=-1, keepdims=True)) @ np.transpose(v, (1, 0, 2)), (1, 0, 2)).reshape(t_len, self.n_heads * hd)
            x = x + self._tile_matmul(ao, lt["w_o"], quant_mode)
            h2 = self._rms(x, lt["ffn_norm_w"])
            gate = self._tile_matmul(h2, lt["w_gate"], quant_mode)
            up = self._tile_matmul(h2, lt["w_up"], quant_mode)
            if quant_mode != "f32":
                e_g = _fast_exp_neg_f32(-np.abs(gate))
                inv_g = np.float32(1.0) / (np.float32(1.0) + e_g)
                sig = np.where(gate >= 0.0, inv_g, e_g * inv_g)
                ffn_h = (gate * sig * up).astype(np.float32)
            else:
                ffn_h = ((gate / (np.float32(1.0) + np.exp(np.clip(-gate, -88.0, 88.0)))) * up).astype(np.float32)
            if self.has_wht128_wdown:
                ffn_h = fwht128_numpy(ffn_h)
            x = x + self._tile_matmul(ffn_h, lt["w_down"], quant_mode)
        return self._rms(x, self.final_norm_w)

    def score_candidate(
        self, committed_history: str, cand_text: str, include_eos: bool = True,
        has_fivegram: bool = False, quant_mode: str = "i8",
    ) -> tuple[float, float]:
        tokens, ctx_len, hist_empty = self.tokenizer.frame_sequence(committed_history, cand_text, self.max_seq_len, include_eos=include_eos)
        if len(tokens) < 2 or ctx_len == 0:
            return (0.0, 0.0)
        hf = self.forward_hidden(tokens[:-1], quant_mode=quant_mode)
        needed = len(tokens) - 1
        active_bos = self.bos_char_scale(has_fivegram)
        scale_bos_first = hist_empty and abs(active_bos - 1.0) > 1e-6

        scored_hf = hf[ctx_len - 1 : needed]
        step_log_probs = self.exact_z_step_log_probs(scored_hf, quant_mode=quant_mode)

        cand_ll, eos_lp = 0.0, 0.0
        for idx, p in enumerate(range(ctx_len - 1, needed)):
            tgt = tokens[p + 1]
            # Exact-Z numerator and denominator share the identical per-128-group quantized `h_final` + f16 (scale, zb*x_sum).
            lp = float(step_log_probs[idx, tgt])
            is_eos_step = include_eos and (p + 1 == needed)
            if scale_bos_first and p == ctx_len - 1 and not is_eos_step:
                first_chars = float(max(1, self.tok_char_counts[tgt]))
                eff_scale = 1.0 - (1.0 - active_bos) / first_chars
                cand_ll += eff_scale * lp
            else:
                cand_ll += lp
            if is_eos_step:
                eos_lp = lp
        return (cand_ll, eos_lp)


def open_numpy_tgrnn_reader(path: str | Path) -> NumpyTgrnn02Reader | NumpyTgrnn03ExactZReader:
    with Path(path).open("rb") as f:
        magic = f.read(8)
    if magic == MAGIC_V3:
        return NumpyTgrnn03ExactZReader(path)
    return NumpyTgrnn02Reader(path)


def fwht128_torch(x):
    """Differentiable normalized block-128 Sylvester Walsh-Hadamard transform (`H_128 / sqrt(128)`)."""
    import torch

    orig_shape = x.shape
    cols = orig_shape[-1]
    assert cols >= 128 and cols % 128 == 0, f"fwht128_torch requires last dim >= 128 and % 128 == 0, got {cols}"
    y = x.float().reshape(*orig_shape[:-1], cols // 128, 128)
    for h in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(*orig_shape[:-1], cols // 128, 128 // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*orig_shape[:-1], cols // 128, 128)
    return (y * (128.0 ** -0.5)).reshape(orig_shape).to(x.dtype)


def ste_act_i8_group128(x):
    """Per-128-group symmetric int8 STE activation quantization matching `TGRNN03` Tile4x128 runtime."""
    import torch

    orig_shape = x.shape
    xf = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // 128, 128)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    x_dq = (torch.round(xf / scale).clamp(-127.0, 127.0) * scale).reshape(orig_shape).to(x.dtype)
    return x + (x_dq - x).detach()


def build_student_module(init_payload: dict[str, Any], cfg: Tgrnn02Config, grad_checkpoint: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    is_tile4x128 = bool(cfg.arch_flags & FLAG_TILE_4X128_S4_F16)
    has_wht128 = bool(cfg.arch_flags & FLAG_WHT128_WDOWN)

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

    def ste_s4_group128_f16(w: torch.Tensor) -> torch.Tensor:
        orig_shape = w.shape
        wf = w.float().reshape(orig_shape[0], -1, 128)
        w_min, w_max = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
        scale = torch.where(w_max > w_min, (w_max - w_min) / 15.0, torch.zeros_like(w_min))
        scale_f16 = scale.clamp(-65504.0, 65504.0).to(torch.float16).float()
        zb_f16 = (w_min + 8.0 * scale_f16).clamp(-65504.0, 65504.0).to(torch.float16).float()
        safe_s = torch.where(scale_f16 > 0.0, scale_f16, torch.ones_like(scale_f16))
        inv = torch.where(scale_f16 > 0.0, 1.0 / safe_s, torch.zeros_like(scale_f16))
        q = torch.round((wf - zb_f16) * inv).clamp(-8.0, 7.0)
        w_dq = (zb_f16 + q * scale_f16).reshape(orig_shape).to(w.dtype)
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
            snlm_w_init = init_payload.get("snlm_w_z")
            self.snlm_w_z = nn.Parameter(
                snlm_w_init.float().clone() if snlm_w_init is not None else torch.zeros(cfg.d_model, dtype=torch.float32)
            )
            self.snlm_b_z = nn.Parameter(torch.tensor(float(init_payload.get("snlm_b_z", math.log(cfg.vocab_size))), dtype=torch.float32))
            ang = torch.arange(cfg.max_seq_len, dtype=torch.float32).unsqueeze(1) / (cfg.rope_theta ** (2.0 * torch.arange(cfg.head_dim // 2, dtype=torch.float32).unsqueeze(0) / cfg.head_dim))
            self.register_buffer("cos_buf", torch.cos(ang), persistent=False)
            self.register_buffer("sin_buf", torch.sin(ang), persistent=False)

        def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_eps) * w).to(x.dtype)

        def _qlin(self, x: torch.Tensor, w: torch.Tensor, qat: bool, apply_wht128: bool = False) -> torch.Tensor:
            if is_tile4x128:
                if not qat:
                    return F.linear(x, w.to(x.dtype))
                if apply_wht128 and has_wht128:
                    x_q = ste_act_i8_group128(fwht128_torch(x))
                    w_q = ste_s4_group128_f16(fwht128_torch(w))
                    return F.linear(x_q, w_q.to(x.dtype))
                return F.linear(ste_act_i8_group128(x), ste_s4_group128_f16(w).to(x.dtype))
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
            ffn_h = (F.silu(self._qlin(h2, blk.w_gate, qat).float()) * self._qlin(h2, blk.w_up, qat).float()).to(x.dtype)
            return x + self._qlin(ffn_h, blk.w_down, qat, apply_wht128=True)

        def forward_hidden(self, input_ids: torch.Tensor, qat: bool = False, compute_dtype=None, return_layer_cos: bool = False):
            if compute_dtype is None:
                compute_dtype = get_compute_dtype() if input_ids.is_cuda else torch.float32
            if qat:
                emb_w = (
                    ste_s4_group128_f16(self.tok_emb)
                    if is_tile4x128
                    else (ste_u4_group64(self.tok_emb) if bool(cfg.arch_flags & FLAG_EMB_INT4_G64) else ste_int8_per_row(self.tok_emb))
                )
            else:
                emb_w = self.tok_emb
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
            if qat and is_tile4x128:
                hf_act = ste_act_i8_group128(hf_act)
            emb_c = emb_w.to(hf_act.dtype)
            lp_chunks = []
            for off in range(0, hf_act.shape[0], row_chunk):
                logits = F.linear(hf_act[off : off + row_chunk], emb_c).float()
                lp_chunks.append(logits.gather(1, tgt_act[off : off + row_chunk].unsqueeze(1)).squeeze(1) - torch.logsumexp(logits, dim=-1))
            return out_flat.scatter(0, active_idx, torch.cat(lp_chunks, dim=0)).view(b_sz, t_len)

        @contextlib.contextmanager
        def eval_quantized_snapshot(self):
            q_names = ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")
            if is_tile4x128:
                emb_ste = ste_s4_group128_f16
                layer_ste = ste_s4_group128_f16
            else:
                emb_ste = ste_u4_group64 if bool(cfg.arch_flags & FLAG_EMB_INT4_G64) else ste_i8_per_channel
                layer_ste = ste_u4_group64 if bool(cfg.arch_flags & FLAG_LAYER_INT4_G64) else ste_i8_per_channel
            saved: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                saved["tok_emb"] = self.tok_emb.data.clone()
                self.tok_emb.data.copy_(emb_ste(self.tok_emb.data))
                for i, blk in enumerate(self.layers):
                    for name in q_names:
                        p = getattr(blk, name)
                        saved[f"{i}.{name}"] = p.data.clone()
                        if is_tile4x128 and has_wht128 and name == "w_down":
                            p.data.copy_(fwht128_torch(ste_s4_group128_f16(fwht128_torch(p.data))))
                        else:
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


_BI_FALLBACK_SENTS: tuple[str, ...] = (
    "盛了一碗米饭", "锁粒度过粗", "搬了一把椅子过来", "寄了一个快递包裹",
    "一行白鹭上青天", "我们在macOS上用Rust开发虎码输入法", "分组仿射量化兼顾了精度与访存带宽",
    "今天天气真不错我们一起去公园散步吧",
)


def _collect_bi_probe_sentences(blocklist_gz: Path, hufu_decontam_txt: Path | None, n_sents: int = 512) -> list[str]:
    bl_lines, bl_5g = load_decontam_blocklist(blocklist_gz)
    probe_sents: list[str] = []
    if hufu_decontam_txt is not None and hufu_decontam_txt.exists():
        for line in hufu_decontam_txt.read_text(encoding="utf-8").splitlines():
            if 8 <= len(s := normalize_bpe_text(line)) <= 32 and not is_contaminated(s, bl_lines, bl_5g):
                probe_sents.append(s)
                if len(probe_sents) >= n_sents:
                    break
    if len(probe_sents) < 64:
        probe_sents.extend(list(_BI_FALLBACK_SENTS) * max(1, (64 - len(probe_sents) + len(_BI_FALLBACK_SENTS) - 1) // len(_BI_FALLBACK_SENTS)))
    return probe_sents[:n_sents]


def select_bi_layers(bi_scores: Sequence[float], target_layers: int, pin_first: int = 1, pin_last: int = 1) -> list[int]:
    n_src = len(bi_scores)
    assert 1 <= target_layers <= n_src, f"target_layers={target_layers} out of bounds for n_src={n_src}"
    if target_layers == n_src:
        return list(range(n_src))
    pf = min(pin_first, target_layers)
    pl = min(pin_last, target_layers - pf)
    pinned_front = list(range(pf))
    pinned_back = list(range(n_src - pl, n_src)) if pl > 0 else []
    need_mid = target_layers - len(pinned_front) - len(pinned_back)
    mid_pool = range(pf, n_src - pl)
    mid_sel = sorted(mid_pool, key=lambda li: -float(bi_scores[li]))[:need_mid]
    return sorted(pinned_front + mid_sel + pinned_back)


def score_hf_model_block_influence(
    base_model_id: str, blocklist_gz: Path, hufu_decontam_txt: Path | None,
    n_sents: int = 512, cache_json: Path | None = None,
) -> list[float]:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if cache_json is not None and cache_json.exists():
        cached = json.loads(cache_json.read_text(encoding="utf-8"))
        if cached.get("base_model_id") == base_model_id and isinstance(cached.get("bi_scores"), list):
            print(f"[BI] Reusing cached {len(cached['bi_scores'])}-layer BI scores from {cache_json}", flush=True)
            return [float(x) for x in cached["bi_scores"]]

    t0 = time.perf_counter()
    snapshot_download(repo_id=base_model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
    device, cdtype = ("cuda" if torch.cuda.is_available() else "cpu"), get_compute_dtype()
    tok = AutoTokenizer.from_pretrained(base_model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=cdtype, low_cpu_mem_usage=True, device_map=device).eval()
    n_layers = int(model.config.num_hidden_layers)
    probe_sents = _collect_bi_probe_sentences(blocklist_gz, hufu_decontam_txt, n_sents=n_sents)

    bi_sum = torch.zeros(n_layers, dtype=torch.float64, device=device)
    bi_cnt = 0.0
    with torch.inference_mode():
        for off in range(0, len(probe_sents), 32):
            enc = tok(probe_sents[off : off + 32], return_tensors="pt", padding=True, truncation=True, max_length=48).to(device)
            out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            vm = enc["attention_mask"].float()
            for li in range(n_layers):
                bi_sum[li] += float(((1.0 - F.cosine_similarity(hs[li].float(), hs[li + 1].float(), dim=-1)) * vm).sum().item())
            bi_cnt += float(vm.sum().item())

    bi_scores = (bi_sum / max(1.0, bi_cnt)).cpu().tolist()
    if cache_json is not None:
        cache_json.parent.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(json.dumps({"base_model_id": base_model_id, "n_sents": len(probe_sents), "bi_scores": bi_scores}, indent=2), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[BI] Scored {n_layers} layers of {base_model_id} on {len(probe_sents)} sents in {time.perf_counter() - t0:.1f}s", flush=True)
    return bi_scores


def score_student_block_influence(
    student, bpe_tok: ByteLevelBpeTokenizer, blocklist_gz: Path, hufu_decontam_txt: Path | None, n_sents: int = 512,
) -> list[float]:
    import torch

    device = next(student.parameters()).device
    cdtype = get_compute_dtype() if device.type == "cuda" else torch.float32
    n_layers = len(student.layers)
    probe_sents = _collect_bi_probe_sentences(blocklist_gz, hufu_decontam_txt, n_sents=n_sents)
    bi_sum, bi_cnt = torch.zeros(n_layers, dtype=torch.float64, device=device), 0.0
    student.eval()
    with torch.inference_mode():
        for off in range(0, len(probe_sents), 32):
            seqs = [bpe_tok.frame_sequence("", s, max_seq_len=48, include_eos=True)[0] for s in probe_sents[off : off + 32]]
            seqs = [sq for sq in seqs if len(sq) >= 2]
            if not seqs:
                continue
            ids = torch.full((len(seqs), max(len(x) for x in seqs)), PAD_ID, dtype=torch.long, device=device)
            for i, sq in enumerate(seqs):
                ids[i, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            vm = (ids[:, 1:] != PAD_ID).float()
            _, _, layer_bi = student.forward_hidden(ids[:, :-1], qat=False, compute_dtype=cdtype, return_layer_cos=True)
            for li in range(n_layers):
                bi_sum[li] += float((layer_bi[li] * vm).sum().item())
            bi_cnt += float(vm.sum().item())
    return (bi_sum / max(1.0, bi_cnt)).cpu().tolist()


def _project_gqa_layer_svd(
    qw, kw, vw, ow, qnw, knw, basis, cfg: Tgrnn02Config, gqa_group_align: bool = True,
) -> dict[str, Any]:
    """Structured per-KV-group / per-head SVD projection preserving RoPE pairs & QK-Norm alignment."""
    import torch

    src_d, dst_d = int(basis.shape[0]), int(basis.shape[1])
    scale_in = math.sqrt(float(src_d) / float(dst_d))
    src_hd, dst_hd = int(qnw.numel()), int(cfg.head_dim)
    src_n_heads, src_n_kv = int(qw.shape[0]) // src_hd, int(kw.shape[0]) // src_hd
    src_kv_rep, dst_kv_rep = max(1, src_n_heads // max(1, src_n_kv)), max(1, cfg.n_heads // max(1, cfg.n_kv_heads))

    q_h = qw.view(src_n_heads, src_hd, src_d)
    k_h = kw.view(src_n_kv, src_hd, src_d)
    v_h = vw.view(src_n_kv, src_hd, src_d)
    o_h = ow.view(src_d, src_n_heads, src_hd)

    q_imp = [float(q_h[q].norm().item() * o_h[:, q, :].norm().item()) for q in range(src_n_heads)]
    kv_imp = [
        float(k_h[g].norm().item() * v_h[g].norm().item()) * sum(q_imp[g * src_kv_rep : (g + 1) * src_kv_rep])
        for g in range(src_n_kv)
    ]

    merge_k = max(1, (dst_kv_rep + src_kv_rep - 1) // src_kv_rep) if gqa_group_align else 1
    if gqa_group_align and src_n_kv >= cfg.n_kv_heads * merge_k:
        keep_kv = sorted(sorted(range(src_n_kv), key=lambda g: -kv_imp[g])[: cfg.n_kv_heads * merge_k])
        kv_clusters = [keep_kv[i * merge_k : (i + 1) * merge_k] for i in range(cfg.n_kv_heads)]
        q_clusters: list[list[tuple[int, int]]] = []
        for cluster in kv_clusters:
            cand_qs = [(g * src_kv_rep + r, loc) for loc, g in enumerate(cluster) for r in range(src_kv_rep)]
            picked = sorted(sorted(cand_qs, key=lambda x: -q_imp[x[0]])[:dst_kv_rep], key=lambda x: x[0])
            q_clusters.append(picked)
    else:
        kv_clusters = [[min(g, src_n_kv - 1)] for g in range(cfg.n_kv_heads)]
        q_clusters = [[(min(g * dst_kv_rep + r, src_n_heads - 1), 0) for r in range(dst_kv_rep)] for g in range(cfg.n_kv_heads)]

    q_b = (q_h @ basis) * scale_in
    k_b = (k_h @ basis) * scale_in
    sel_q_all = sorted({q for cl in q_clusters for q, _ in cl})
    sel_kv_all = sorted({g for cl in kv_clusters for g in cl})

    if src_hd == dst_hd:
        q_proj, k_proj = q_b, k_b
        qnw_new, knw_new = qnw.clone(), knw.clone()
    elif src_hd > dst_hd and (src_hd // 2) % (dst_hd // 2) == 0:
        src_half, dst_half = src_hd // 2, dst_hd // 2
        stride = src_half // dst_half
        q_proj = torch.empty((src_n_heads, dst_hd, dst_d), dtype=torch.float32)
        k_proj = torch.empty((src_n_kv, dst_hd, dst_d), dtype=torch.float32)
        qnw_new = torch.empty(dst_hd, dtype=torch.float32)
        knw_new = torch.empty(dst_hd, dtype=torch.float32)
        for j in range(dst_half):
            rs, re_ = j * stride, (j + 1) * stride
            q_re = q_b[sel_q_all, rs:re_, :] * qnw[rs:re_].view(1, stride, 1)
            q_im = q_b[sel_q_all, src_half + rs : src_half + re_, :] * qnw[src_half + rs : src_half + re_].view(1, stride, 1)
            k_re = k_b[sel_kv_all, rs:re_, :] * knw[rs:re_].view(1, stride, 1)
            k_im = k_b[sel_kv_all, src_half + rs : src_half + re_, :] * knw[src_half + rs : src_half + re_].view(1, stride, 1)
            band = torch.cat([
                q_re.permute(1, 0, 2).reshape(stride, -1), q_im.permute(1, 0, 2).reshape(stride, -1),
                k_re.permute(1, 0, 2).reshape(stride, -1), k_im.permute(1, 0, 2).reshape(stride, -1),
            ], dim=1)
            u_b, _, _ = torch.linalg.svd(band, full_matrices=False)
            u = u_b[:, 0]
            if u[int(u.abs().argmax().item())] < 0:
                u = -u
            u2 = u * u
            q_proj[:, j, :] = torch.einsum("s,hsd->hd", u, q_b[:, rs:re_, :])
            q_proj[:, dst_half + j, :] = torch.einsum("s,hsd->hd", u, q_b[:, src_half + rs : src_half + re_, :])
            k_proj[:, j, :] = torch.einsum("s,hsd->hd", u, k_b[:, rs:re_, :])
            k_proj[:, dst_half + j, :] = torch.einsum("s,hsd->hd", u, k_b[:, src_half + rs : src_half + re_, :])
            qnw_new[j] = (u2 * qnw[rs:re_]).sum()
            qnw_new[dst_half + j] = (u2 * qnw[src_half + rs : src_half + re_]).sum()
            knw_new[j] = (u2 * knw[rs:re_]).sum()
            knw_new[dst_half + j] = (u2 * knw[src_half + rs : src_half + re_]).sum()
    else:
        src_half, dst_half = src_hd // 2, dst_hd // 2
        idx_half = [int(round(j * (src_half - 1) / max(1, dst_half - 1))) for j in range(dst_half)]
        hd_idx = torch.tensor(idx_half + [src_half + j for j in idx_half], dtype=torch.long)
        q_proj, k_proj = q_b[:, hd_idx, :], k_b[:, hd_idx, :]
        qnw_new, knw_new = qnw[hd_idx].clone(), knw[hd_idx].clone()

    w_q_out = torch.empty((cfg.n_heads, dst_hd, dst_d), dtype=torch.float32)
    w_k_out = torch.empty((cfg.n_kv_heads, dst_hd, dst_d), dtype=torch.float32)
    w_v_out = torch.empty((cfg.n_kv_heads, dst_hd, dst_d), dtype=torch.float32)
    w_o_out = torch.empty((dst_d, cfg.n_heads, dst_hd), dtype=torch.float32)

    for g_dst, (kv_cl, q_cl) in enumerate(zip(kv_clusters, q_clusters)):
        m = len(kv_cl)
        v_grp = ((v_h[kv_cl] @ basis) * scale_in).reshape(m * src_hd, dst_d)
        o_embs = []
        for q_src, loc in q_cl:
            o_emb = torch.zeros((dst_d, m * src_hd), dtype=torch.float32)
            o_emb[:, loc * src_hd : (loc + 1) * src_hd] = basis.T @ o_h[:, q_src, :]
            o_embs.append(o_emb)
        m_vo = torch.cat([v_grp] + [oe.T for oe in o_embs], dim=1)
        u_vo, _, _ = torch.linalg.svd(m_vo, full_matrices=False)
        u_vo = u_vo[:, :dst_hd]
        w_v_out[g_dst] = u_vo.T @ v_grp
        for r_i, ((q_src, _), o_emb) in enumerate(zip(q_cl, o_embs)):
            q_dst = g_dst * dst_kv_rep + r_i
            w_q_out[q_dst] = q_proj[q_src]
            w_o_out[:, q_dst, :] = o_emb @ u_vo
        if m == 1:
            w_k_out[g_dst] = k_proj[kv_cl[0]]
        else:
            kw_wts = torch.tensor([
                sum(q_imp[q_src] for q_src, loc in q_cl if loc == loc_i) + 1e-4 * kv_imp[g_src]
                for loc_i, g_src in enumerate(kv_cl)
            ], dtype=torch.float32)
            kw_wts = kw_wts / kw_wts.norm().clamp_min(1e-8)
            w_k_out[g_dst] = torch.einsum("m,mhd->hd", kw_wts, k_proj[kv_cl])

    return {
        "w_q": w_q_out.reshape(cfg.q_dim, dst_d).contiguous(),
        "w_k": w_k_out.reshape(cfg.kv_dim, dst_d).contiguous(),
        "w_v": w_v_out.reshape(cfg.kv_dim, dst_d).contiguous(),
        "q_norm_w": qnw_new.contiguous(),
        "k_norm_w": knw_new.contiguous(),
        "w_o": w_o_out.reshape(dst_d, cfg.q_dim).contiguous(),
    }


def compact_qwen3_bpe_and_init(
    init_pt: Path, cfg: Tgrnn02Config, tigress_dict_path: Path, zh_lm_path: Path,
    en_lexicon_path: Path | None = None, base_model_id: str = "Qwen/Qwen3-0.6B-Base",
    top_cjk_chars: int = 9500, top_en_words: int = 4000, cjk_merges_first: bool = False,
    use_period_bos_eos: bool = False, svd_project: bool = True, gqa_group_align: bool = False,
    selected_layers: Sequence[int] | None = None, reuse_vocab_from: Path | None = None,
    fresh_init: bool = False, init_seed: int = 2026,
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
    if not fresh_init:
        snapshot_download(repo_id=base_model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

    reused_vocab = False
    if reuse_vocab_from is not None and reuse_vocab_from.exists():
        prev = torch.load(reuse_vocab_from, map_location="cpu", weights_only=False)
        if len(prev.get("vocab_bytes_list", [])) == cfg.vocab_size and len(prev.get("qwen_ids_for_compact", [])) == cfg.vocab_size:
            vocab_bytes_list = list(prev["vocab_bytes_list"])
            compact_merges = list(prev["compact_merges"])
            qwen_ids_for_compact = [int(x) for x in prev["qwen_ids_for_compact"]]
            period_hf_id = int(prev.get("period_hf_id", qwen_ids_for_compact[BOS_ID]))
            reused_vocab = True
            print(f"[Phase 1] Reused V={len(vocab_bytes_list)} compact BPE vocab from {reuse_vocab_from}", flush=True)
        del prev

    if not reused_vocab:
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
            cjk_m_cap = (cap_total - 6500) if cap_total >= 24000 else int(cap_total * 0.72)
            w_cap = (cap_total - 5500) if cap_total >= 24000 else int(cap_total * 0.80)
            en_cap = (cap_total - 1500) if cap_total >= 24000 else int(cap_total * 0.94)
            scan_merges(cjk_m_cap, allow_ascii=False)
        else:
            w_cap, en_cap = cap_total, cap_total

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

        vocab_bytes_list = [b"<pad>", b"<bos>", b"<eos>"]
        piece_to_new_id: dict[str, int] = {}
        qwen_ids_for_compact = [eot_id, bos_hf_id, bos_hf_id]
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

    if fresh_init:
        gen = torch.Generator().manual_seed(init_seed)
        std = 0.02
        res_std = std / math.sqrt(2.0 * cfg.n_layers)
        tok_emb_init = torch.empty((cfg.vocab_size, cfg.d_model), dtype=torch.float32).normal_(0.0, std, generator=gen)
        tok_emb_init[PAD_ID].zero_()
        init_layers = []
        for _ in range(cfg.n_layers):
            init_layers.append({
                "attn_norm_w": torch.ones(cfg.d_model, dtype=torch.float32),
                "w_q": torch.empty((cfg.q_dim, cfg.d_model), dtype=torch.float32).normal_(0.0, std, generator=gen),
                "w_k": torch.empty((cfg.kv_dim, cfg.d_model), dtype=torch.float32).normal_(0.0, std, generator=gen),
                "w_v": torch.empty((cfg.kv_dim, cfg.d_model), dtype=torch.float32).normal_(0.0, std, generator=gen),
                "q_norm_w": torch.ones(cfg.head_dim, dtype=torch.float32),
                "k_norm_w": torch.ones(cfg.head_dim, dtype=torch.float32),
                "w_o": torch.empty((cfg.d_model, cfg.q_dim), dtype=torch.float32).normal_(0.0, res_std, generator=gen),
                "ffn_norm_w": torch.ones(cfg.d_model, dtype=torch.float32),
                "w_gate": torch.empty((cfg.d_ff, cfg.d_model), dtype=torch.float32).normal_(0.0, std, generator=gen),
                "w_up": torch.empty((cfg.d_ff, cfg.d_model), dtype=torch.float32).normal_(0.0, std, generator=gen),
                "w_down": torch.empty((cfg.d_model, cfg.d_ff), dtype=torch.float32).normal_(0.0, res_std, generator=gen),
            })
        final_norm_w = torch.ones(cfg.d_model, dtype=torch.float32)
        src_indices = list(range(cfg.n_layers))
    else:
        dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8)
            else torch.float16
        )
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, low_cpu_mem_usage=True, device_map="cpu").eval()
        sd, idx_tensor = base_model.state_dict(), torch.tensor(qwen_ids_for_compact, dtype=torch.long)
        n_src_layers = int(base_model.config.num_hidden_layers)

        if selected_layers is not None:
            src_indices = [int(li) for li in selected_layers]
            assert len(src_indices) == cfg.n_layers and all(0 <= li < n_src_layers for li in src_indices), (
                f"Invalid selected_layers={src_indices} for cfg.n_layers={cfg.n_layers}, n_src_layers={n_src_layers}"
            )
        elif not svd_project:
            src_indices = list(range(cfg.n_layers))
        else:
            src_indices = [int(round(i * (n_src_layers - 1) / max(1, cfg.n_layers - 1))) for i in range(cfg.n_layers)]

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
                for li in src_indices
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
            scale_in = math.sqrt(float(src_d) / float(cfg.d_model))
            proj_norm = lambda w_src: torch.ones(cfg.d_model, dtype=torch.float32) * float(w_src.float().mean().clamp(0.5, 2.0))

            init_layers = []
            for li in src_indices:
                p = f"model.layers.{li}"
                qw, kw, vw, ow = (sd[f"{p}.self_attn.{n}_proj.weight"].float() for n in ("q", "k", "v", "o"))
                qnw, knw = sd[f"{p}.self_attn.q_norm.weight"].float(), sd[f"{p}.self_attn.k_norm.weight"].float()
                gw, uw, dw = (sd[f"{p}.mlp.{n}_proj.weight"].float() for n in ("gate", "up", "down"))
                attn_proj = _project_gqa_layer_svd(qw, kw, vw, ow, qnw, knw, basis, cfg, gqa_group_align=gqa_group_align)
                top_ff = torch.topk(gw.norm(dim=1) * uw.norm(dim=1) * dw.norm(dim=0), k=cfg.d_ff, largest=True).indices.sort().values
                init_layers.append({
                    "attn_norm_w": proj_norm(sd[f"{p}.input_layernorm.weight"]),
                    **attn_proj,
                    "ffn_norm_w": proj_norm(sd[f"{p}.post_attention_layernorm.weight"]),
                    "w_gate": ((gw[top_ff] @ basis) * scale_in).contiguous(), "w_up": ((uw[top_ff] @ basis) * scale_in).contiguous(), "w_down": (basis.T @ dw[:, top_ff]).contiguous(),
                })
            final_norm_w = proj_norm(sd["model.norm.weight"])

        del base_model, sd
        gc.collect()
    _atomic_torch_save({
        "cfg": cfg.__dict__, "vocab_bytes_list": vocab_bytes_list, "compact_merges": compact_merges,
        "qwen_ids_for_compact": qwen_ids_for_compact, "period_hf_id": period_hf_id, "selected_layers": src_indices,
        "tok_emb": tok_emb_init, "layers": init_layers, "final_norm_w": final_norm_w,
        "snlm_w_z": torch.zeros(cfg.d_model, dtype=torch.float32), "snlm_b_z": float(math.log(cfg.vocab_size)),
    }, init_pt)
    print(f"[Phase 1] Saved init checkpoint ({len(src_indices)}L layers={src_indices}) -> {init_pt} in {time.perf_counter() - t0:.1f}s", flush=True)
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
    cleanup_glob = f"models--{teacher_id.replace('/', '--')}*"
    score_queries_to_resumable_cache(queries, cache_gz, teacher_id=teacher_id, batch_size=batch_size, left_anchor=left_anchor, closure_token="。", load_in_4bit=False, cleanup_hf_glob=cleanup_glob)
    return cache_gz


def _load_vocab_bytes_from_file(vocab_source: Path | Sequence[bytes]) -> list[bytes]:
    if not isinstance(vocab_source, (str, Path)):
        return [bytes(b) for b in vocab_source]
    p = Path(vocab_source)
    if p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "vocab_bytes_list" in obj:
            return [bytes(x) if isinstance(x, (bytes, bytearray, list)) else str(x).encode("latin1") for x in obj["vocab_bytes_list"]]
    import torch

    payload = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        if "vocab_bytes_list" in payload:
            return [bytes(b) for b in payload["vocab_bytes_list"]]
        if "vocab_bytes" in payload:
            return [bytes(b) for b in payload["vocab_bytes"]]
    if isinstance(payload, (list, tuple)):
        return [bytes(b) for b in payload]
    raise ValueError(f"Could not extract vocab_bytes_list from {p}")


def retokenize_bpe_corpus_offline(
    src_npy: Path,
    src_vocab_source: Path | Sequence[bytes],
    dst_vocab_bytes: Sequence[bytes],
    dst_merges: Sequence[tuple[int, int, int]],
    out_npy: Path,
    pack_len: int = 64,
    max_rows: int = 0,
    batch_rows: int = 16384,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
    pad_id: int = PAD_ID,
) -> Path:
    """Fast zero-streaming offline re-tokenization from an existing packed `.npy` BPE corpus into a new BPE vocab."""
    t0 = time.perf_counter()
    src_vb = _load_vocab_bytes_from_file(src_vocab_source)
    src_arr = np.load(src_npy, mmap_mode="r")
    n_total = src_arr.shape[0] if max_rows <= 0 else min(src_arr.shape[0], max_rows)
    dst_arr = np.full((n_total, pack_len), pad_id, dtype=np.uint16)

    try:
        rust_tok = build_fast_rust_bpe_encoder(dst_vocab_bytes, dst_merges)
    except ImportError:
        rust_tok = None
    py_tok = ByteLevelBpeTokenizer(dst_vocab_bytes, dst_merges, bos_id=bos_id, eos_id=eos_id) if rust_tok is None else None

    out_idx = 0
    for off in range(0, n_total, batch_rows):
        chunk = np.asarray(src_arr[off : min(n_total, off + batch_rows)])
        texts = [
            b"".join(src_vb[int(tid)] for tid in row if int(tid) >= 3 and int(tid) < len(src_vb)).decode("utf-8", errors="ignore")
            for row in chunk
        ]
        if rust_tok is not None:
            encoded_lists = [enc.ids for enc in rust_tok.encode_batch(texts)]
        else:
            encoded_lists = [py_tok.encode(t) for t in texts]  # type: ignore[union-attr]
        for ids in encoded_lists:
            if 2 <= len(ids) <= pack_len - 2:
                seq = [bos_id] + ids + [eos_id]
                dst_arr[out_idx, : len(seq)] = seq
                out_idx += 1

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = out_npy.with_name(out_npy.stem + ".tmp.npy")
    np.save(tmp_npy, dst_arr[:out_idx])
    tmp_npy.replace(out_npy)
    print(f"[Corpus] Offline retokenized {out_idx:,}/{n_total:,} rows ({src_npy.name} -> {out_npy.name}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_npy


def _discover_offline_corpus_source(search_dirs: Sequence[Path]) -> tuple[Path, Path] | None:
    vocab_names = ("vocab_16k_cjk_qwen3.pt", "phase1_v3_16k_10l_init.pt", "phase1_svd_init.pt")
    for d in search_dirs:
        if not d.exists():
            continue
        npys = sorted(d.glob("corpus_16k_*k.npy"), key=lambda p: p.stat().st_size, reverse=True)
        if not npys:
            npys = sorted(d.glob("bpe_corpus_*k.npy"), key=lambda p: p.stat().st_size, reverse=True)
        if not npys:
            continue
        for vname in vocab_names:
            vp = d / vname
            if vp.exists():
                return npys[0], vp
    return None


def build_or_load_bpe_corpus(
    ckpt_dir: Path, vocab_bytes_list: Sequence[bytes], compact_merges: Sequence[tuple[int, int, int]],
    blocklist_gz: Path, hufu_decontam_txt: Path | None, target_rows: int = 2_400_000,
    pack_len: int = 64, seed: int = 42, corpus_prefix: str = "bpe_corpus",
    repack_from_ckpt: Path | None = None, save_sents_sample: bool = True,
    extra_search_dirs: Sequence[Path] | None = None,
) -> tuple[Path, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npy_path, sents_gz = ckpt_dir / f"{corpus_prefix}_{target_rows // 1000}k.npy", ckpt_dir / "clean_sents_2code_sample.txt.gz"
    if npy_path.exists() and (not save_sents_sample or sents_gz.exists()):
        print(f"[Corpus] Reusing packed BPE corpus: {npy_path}", flush=True)
        return npy_path, sents_gz

    if repack_from_ckpt is not None:
        npy_8l, init_8l, sents_8l = repack_from_ckpt / f"bpe_corpus_{target_rows // 1000}k.npy", repack_from_ckpt / "phase1_svd_init.pt", repack_from_ckpt / "clean_sents_2code_sample.txt.gz"
        if npy_8l.exists() and init_8l.exists() and (not save_sents_sample or sents_8l.exists()):
            retokenize_bpe_corpus_offline(npy_8l, init_8l, vocab_bytes_list, compact_merges, npy_path, pack_len=pack_len, max_rows=target_rows)
            if save_sents_sample and sents_8l.exists():
                shutil.copyfile(sents_8l, sents_gz)
            return npy_path, sents_gz

    if not save_sents_sample:
        search_dirs: list[Path] = [ckpt_dir, ckpt_dir.parent / "ckpt_tgrnn02", ckpt_dir.parent / "ckpt_qwen06b"]
        if extra_search_dirs:
            search_dirs.extend(extra_search_dirs)
        found = _discover_offline_corpus_source(search_dirs)
        if found is not None:
            src_npy, src_vocab_pt = found
            retokenize_bpe_corpus_offline(
                src_npy, src_vocab_pt, vocab_bytes_list, compact_merges, npy_path,
                pack_len=pack_len, max_rows=target_rows,
            )
            return npy_path, sents_gz

    from datasets import load_dataset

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
    save_every_sec: float = 105.0,
) -> Path:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    if out_pt.exists():
        print(f"[{tag}] Reusing distilled checkpoint: {out_pt}", flush=True)
        return out_pt

    cdtype, low_vram = get_compute_dtype(), is_t4_or_low_vram()
    total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
    host_ram_bytes = _host_ram_bytes()
    online_teacher_id = select_online_teacher_id(online_teacher_id, total_vram, host_ram_bytes)

    is_l4_8b = ("8B" in online_teacher_id) and (20 * 1024**3 <= total_vram < 32 * 1024**3)
    is_l4_4b = ("4B" in online_teacher_id) and (20 * 1024**3 <= total_vram < 32 * 1024**3)
    if is_l4_8b:
        if cfg.d_model >= 1024:
            micro_bs = min(batch_size, 16)
            use_grad_ckpt = True
        elif cfg.d_model >= 768:
            micro_bs = min(batch_size, 24)
            use_grad_ckpt = True
        else:
            micro_bs = min(batch_size, 32)
            use_grad_ckpt = False
        grad_accum = max(1, (batch_size + micro_bs - 1) // micro_bs)
        batch_size = micro_bs
    elif is_l4_4b:
        micro_bs = min(batch_size, 32 if cfg.d_model >= 1024 else 64)
        use_grad_ckpt = cfg.d_model >= 1024
        grad_accum = max(1, (batch_size + micro_bs - 1) // micro_bs)
        batch_size = micro_bs
    elif low_vram:
        grad_accum = 1 if "0.6B" in online_teacher_id else 2
        batch_size = min(batch_size, 48 if "0.6B" in online_teacher_id else 24)
        use_grad_ckpt = cfg.d_model >= 1024
    else:
        grad_accum = 1
        if "8B" in online_teacher_id or "4B" in online_teacher_id:
            batch_size = min(batch_size, 128)
        use_grad_ckpt = False

    print(
        f"[{tag}] teacher={online_teacher_id} dtype={cdtype} vram={total_vram / 1024**3:.1f}GiB "
        f"host_ram={host_ram_bytes / 1024**3:.1f}GiB micro_bs={batch_size} grad_accum={grad_accum} grad_ckpt={use_grad_ckpt}",
        flush=True,
    )
    free_disk = shutil.disk_usage("/").free
    assert free_disk > 20 * 1024**3, f"[{tag}] Low root disk ({free_disk / 1024**3:.1f} GiB free < 20 GiB) before downloading {online_teacher_id}"
    snapshot_download(repo_id=online_teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
    student = build_student_module(student_payload, cfg, grad_checkpoint=use_grad_ckpt).cuda()
    qwen_map_cpu = torch.tensor(qwen_ids_for_compact, dtype=torch.long)
    qwen_map = qwen_map_cpu.cuda()

    if host_ram_bytes >= 28 * 1024**3:
        # High-RAM host: stage on CPU first, slice compact lm_head (~0.2 GiB) and drop full 151K lm_head before moving backbone to CUDA.
        teacher = AutoModelForCausalLM.from_pretrained(online_teacher_id, dtype=cdtype, low_cpu_mem_usage=True, device_map="cpu").eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_lm_sub = teacher.lm_head.weight.detach()[qwen_map_cpu].to(cdtype).contiguous().cuda()
        if not getattr(teacher.config, "tie_word_embeddings", False):
            teacher.lm_head = torch.nn.Identity()
            gc.collect()
        teacher.model.to("cuda")
    else:
        # Standard 12.7 GB host RAM: stream shards directly onto CUDA to avoid Linux host-RAM OOM-killer.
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
            m_tok, chunk, emb_f = hf_v.shape[0], (512 if (low_vram or is_l4_8b) else 1024), emb_w.float()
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
            step_loss = 0.30 * (ce_s / denom) + 0.70 * (kl_s / denom) + (0.45 * (mz_s / denom) if use_snlm_anchor else 0.0)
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
        if now - last_save >= save_every_sec:
            sd_save = {k: (v.detach().cpu().to(torch.bfloat16) if (save_bf16 and v.is_floating_point() and v.ndim >= 2) else v.detach().cpu()) for k, v in student.state_dict().items()}
            _atomic_torch_save({"student": sd_save, "step": step, "c_z_anchor": c_z_anchor, **({} if save_bf16 else {"opt": optimizer.state_dict()})}, resume_pt)
            last_save = now

    sd_out = {k: (v.detach().cpu().to(torch.bfloat16) if (save_bf16 and v.is_floating_point() and v.ndim >= 2) else v.detach().cpu()) for k, v in student.state_dict().items()}
    _atomic_torch_save({"student": sd_out, "c_z_anchor": c_z_anchor}, out_pt)
    resume_pt.unlink(missing_ok=True)
    del teacher, t_lm_sub, student, optimizer
    _clear_cuda_and_ipython_refs()
    if shutil.disk_usage("/").free < 40 * 1024**3:
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        teacher_cache_dir = hf_hub / f"models--{online_teacher_id.replace('/', '--')}"
        if teacher_cache_dir.exists():
            shutil.rmtree(teacher_cache_dir, ignore_errors=True)
    return out_pt


def neural_rerank_k_cap(top_k: int, is_5g: bool, is_2code: bool) -> int:
    """Match `crates/tiger-core/src/decoder.rs::neural_rerank_k_cap`."""
    if is_2code:
        return int(top_k)
    if is_5g:
        return min(int(top_k), 5)
    return min(int(top_k), 8)


def _extract_row_dynamic_gates(
    row: dict[str, Any],
    cands: Sequence[dict[str, Any]],
    bpe_tok: ByteLevelBpeTokenizer,
    is_5g: bool,
    is_2code: bool,
) -> tuple[float, bool, list[bool]]:
    """Mirror `decoder.rs` Stage-2 dynamic gates (`bo_gate`, `<4`-key cap, `unk_cjk`, `top0_isolated_2char_w`)."""
    comm = row.get("committed_prefix", "") or ""
    bo_mult = 0.0
    if is_5g and len(cands) >= 2:
        if row.get("bo_boost_mult") is not None:
            raw_bo = float(row["bo_boost_mult"])
            bo_mult = 1.0 if raw_bo >= 0.75 else (0.5 if raw_bo >= 0.25 else 0.0)
        elif isinstance(cands[0].get("spans"), list) and isinstance(cands[1].get("spans"), list):
            sp0_list, sp1_list = cands[0]["spans"], cands[1]["spans"]
            severe_bo = mild_bo = False
            for sp in sp0_list:
                h_depth = int(sp.get("hist_depth", 0))
                r_start = int(sp.get("raw_start", 0))
                is_bos_initial = (r_start == 0 and h_depth == 1)
                if h_depth < 2 and not is_bos_initial:
                    continue
                shared = any(
                    o.get("raw_start") == sp.get("raw_start")
                    and o.get("raw_end") == sp.get("raw_end")
                    and o.get("surface") == sp.get("surface")
                    for o in sp1_list
                )
                if not shared and float(sp.get("matched_word_w", 0.0)) < 1.2:
                    m_ord = int(sp.get("matched_order", 0))
                    if is_bos_initial or m_ord <= 2:
                        severe_bo = True
                        break
                    if h_depth >= 3 and m_ord == 3:
                        mild_bo = True
            bo_mult = 1.0 if severe_bo else (0.5 if mild_bo else 0.0)
        elif row.get("severe_bo"):
            bo_mult = 1.0
        elif row.get("mild_bo"):
            bo_mult = 0.5
        else:
            ord_val = row.get("top0_min_fg_order", cands[0].get("min_fg_order"))
            if ord_val is not None:
                o_int = int(ord_val)
                bo_mult = 1.0 if o_int <= 2 else (0.5 if o_int == 3 else 0.0)

    raw_inp = row.get("raw_input") if row.get("raw_input") is not None else row.get("keystrokes", "")
    raw_len = len(str(raw_inp).strip())
    if isinstance(cands[0].get("spans"), list):
        sp0 = cands[0]["spans"]
        is_single_short = len(sp0) == 1 and int(sp0[0].get("raw_end", 99)) < 4
    elif isinstance(cands[0].get("span_kinds"), list):
        is_single_short = len(cands[0]["span_kinds"]) == 1 and (0 < raw_len < 4)
    else:
        is_single_short = 0 < raw_len < 4
    short_key_cap = (not is_2code) and is_5g and (not comm) and is_single_short

    w0_iso2: float | None = None
    if is_5g and not comm:
        if row.get("top0_isolated_2char_w") is not None:
            w0_cand = float(row["top0_isolated_2char_w"])
            if w0_cand >= 0.72:
                w0_iso2 = w0_cand
        elif isinstance(cands[0].get("spans"), list):
            sp0 = cands[0]["spans"]
            if len(sp0) == 2 and int(sp0[1].get("raw_end", 0)) == 4 and all(s.get("locked_rank") is None for s in sp0):
                w0_cand = float(sp0[1].get("matched_word_w", 0.0))
                if w0_cand >= 0.72:
                    w0_iso2 = w0_cand

    top0_text = str(cands[0].get("text", ""))
    top0_unk_chars = {ch for ch in top0_text if is_cjk_cp(ord(ch)) and ord(ch) not in bpe_tok.known_single_cjk}
    extra_blocked = [False] * len(cands)
    for ci_idx in range(1, len(cands)):
        c = cands[ci_idx]
        txt = str(c.get("text", ""))
        cand_unk_chars = {ch for ch in txt if is_cjk_cp(ord(ch)) and ord(ch) not in bpe_tok.known_single_cjk}
        unk_b = (not cand_unk_chars.issubset(top0_unk_chars)) or (not top0_unk_chars.issubset(cand_unk_chars))
        iso2_b = False
        if w0_iso2 is not None:
            wi = c.get("last_matched_word_w", c.get("matched_word_w"))
            if wi is None and isinstance(c.get("spans"), list) and c["spans"]:
                wi = c["spans"][-1].get("matched_word_w", 0.0)
            iso2_b = float(wi if wi is not None else 0.0) <= (w0_iso2 + 0.10)
        extra_blocked[ci_idx] = unk_b or iso2_b

    return bo_mult, short_key_cap, extra_blocked


def _score_nbest_rows_to_arrays(
    student,
    bpe_tok: ByteLevelBpeTokenizer,
    raw_rows: Sequence[tuple[int, dict[str, Any]]],
    top_k: int,
    max_gate_needed: float,
    pre_max_cand_gap: float,
    is_5g: bool,
    is_2code: bool,
    use_exact_z: bool,
    qat: bool,
    use_qat_snapshot: bool = False,
    resolved_bo: float = 0.0,
    prefer_pure_lm1: bool = False,
) -> dict[str, Any]:
    """Shared length-sorted, OOM-safe batched N-best scorer for both `TGRNN02` and `TGRNN03` calibration."""
    import torch

    tok_cjk_counts = [count_cjk_chars_in_token(b) for b in bpe_tok.vocab_bytes]
    eff_bo_gate = (1.25 if (is_2code and resolved_bo == 0.0) else resolved_bo) if is_5g else 0.0
    rows, domain_ids, bo_mults, short_caps, uniq_map, uniq_list = [], [], [], [], {}, []
    for dom_id, r in raw_rows:
        cands = r.get("candidates", [])[:top_k]
        if not cands:
            continue
        comm = r.get("committed_prefix", "") or ""
        exp_alts = parse_expected_alts(r.get("expected", []))
        top0_s1 = float(cands[0]["total_score"])
        bo_mult, short_cap, extra_blk = _extract_row_dynamic_gates(r, cands, bpe_tok, is_5g=is_5g, is_2code=is_2code)
        row_gate_ceil = max_gate_needed + eff_bo_gate * bo_mult
        if short_cap:
            row_gate_ceil = min(row_gate_ceil, 1.2)
        need_score_row = (
            len(cands) >= 2
            and not bool(cands[0].get("has_incomplete_tail", False))
            and (top0_s1 - float(cands[1]["total_score"])) < row_gate_ceil
        )
        c_items = []
        for ci_idx, c in enumerate(cands):
            txt, ne, s1_val = c["text"], not bool(c.get("has_incomplete_tail", False)), float(c["total_score"])
            if need_score_row and (ci_idx == 0 or (ne and not extra_blk[ci_idx] and (top0_s1 - s1_val) <= pre_max_cand_gap)):
                fseq, clen, hempty = bpe_tok.frame_sequence(comm, txt, max_seq_len=64, include_eos=ne)
                uk = (comm, normalize_bpe_text(txt), ne, len(fseq))
                has_eos = ne and len(fseq) >= 2 and fseq[-1] == bpe_tok.eos_id
                if uk not in uniq_map:
                    uniq_map[uk] = len(uniq_list)
                    uniq_list.append((fseq, clen, has_eos))
                uid = uniq_map[uk]
                bpe_len = max(0, len(fseq) - clen - int(has_eos))
                first_cjk = tok_cjk_counts[fseq[clen]] if (clen < len(fseq)) else 1
            else:
                uid, hempty, bpe_len, first_cjk = -1, not bool(comm), 0, 1
            lm1_val = float(c.get("pure_lm1_score", c.get("lm_score", 0.0))) if prefer_pure_lm1 else float(c.get("lm_score", 0.0))
            c_items.append({
                "uid": uid, "hist_empty": hempty, "s1_total": s1_val, "lm1": lm1_val,
                "len_units": float(bpe_len), "first_cjk": float(first_cjk),
                "is_gold": strip_spaces(txt) in exp_alts,
                "has_incomplete_tail": bool(c.get("has_incomplete_tail", False)),
                "jx_locked": ci_idx >= 1 and is_unlocked_jx_ni_nin_flip(cands[0], c),
                "extra_blocked": extra_blk[ci_idx],
            })
        rows.append(c_items)
        domain_ids.append(dom_id)
        bo_mults.append(bo_mult)
        short_caps.append(short_cap)

    m_uniq = len(uniq_list)
    first_lp = np.zeros(m_uniq, dtype=np.float64)
    rest_ll = np.zeros(m_uniq, dtype=np.float64)
    eos_lp = np.zeros(m_uniq, dtype=np.float64)
    order = sorted(range(m_uniq), key=lambda idx: len(uniq_list[idx][0]))
    device = next(student.parameters()).device
    if device.type == "cuda":
        bs = ((64 if is_t4_or_low_vram() else 128) if use_exact_z else 256)
        cdtype = get_compute_dtype() if use_exact_z else torch.float32
    else:
        bs, cdtype = 32, torch.float32

    ctx_mgr = student.eval_quantized_snapshot() if (qat and use_qat_snapshot) else contextlib.nullcontext()
    forward_qat = qat and (not use_qat_snapshot)
    with ctx_mgr, torch.inference_mode():
        pos = 0
        step = bs
        while pos < m_uniq:
            sub_idx = order[pos : pos + step]
            try:
                max_l = max(2, max((len(uniq_list[i][0]) for i in sub_idx), default=2))
                ids_t = torch.full((len(sub_idx), max_l), PAD_ID, dtype=torch.long, device=device)
                amask = torch.zeros((len(sub_idx), max_l - 1), dtype=torch.bool, device=device)
                for bi, u_i in enumerate(sub_idx):
                    sq, clen, _ = uniq_list[u_i]
                    if len(sq) >= 2 and clen > 0:
                        ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                        amask[bi, clen - 1 : len(sq) - 1] = True
                step_lps = (
                    student.exact_z_active_logprobs(ids_t[:, :-1], ids_t[:, 1:], amask, qat=forward_qat, compute_dtype=cdtype, row_chunk=512)
                    if use_exact_z else student.snlm_step_logprobs(ids_t[:, :-1], ids_t[:, 1:], qat=forward_qat, compute_dtype=torch.float32)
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
                pos += len(sub_idx)
            except torch.cuda.OutOfMemoryError:
                sys.last_traceback = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)

    n_rows, max_c = len(rows), max((len(r) for r in rows), default=1)
    s1_tot = np.full((n_rows, max_c), -1e9, dtype=np.float64)
    lm1_arr = np.zeros((n_rows, max_c), dtype=np.float64)
    len_arr = np.zeros((n_rows, max_c), dtype=np.float64)
    f_lp_arr = np.zeros((n_rows, max_c), dtype=np.float64)
    r_ll_arr = np.zeros((n_rows, max_c), dtype=np.float64)
    e_lp_arr = np.zeros((n_rows, max_c), dtype=np.float64)
    fcjk_arr = np.ones((n_rows, max_c), dtype=np.float64)
    hempty_arr, gold_arr, valid_arr, tail_arr, jx_arr, extra_blk_arr = (
        np.zeros((n_rows, max_c), dtype=np.bool_) for _ in range(6)
    )

    for ri, c_items in enumerate(rows):
        for ci_idx, ci in enumerate(c_items):
            uid = ci["uid"]
            s1_tot[ri, ci_idx], lm1_arr[ri, ci_idx] = ci["s1_total"], ci["lm1"]
            len_arr[ri, ci_idx], fcjk_arr[ri, ci_idx] = ci["len_units"], ci["first_cjk"]
            if uid >= 0:
                f_lp_arr[ri, ci_idx], r_ll_arr[ri, ci_idx], e_lp_arr[ri, ci_idx] = first_lp[uid], rest_ll[uid], eos_lp[uid]
            hempty_arr[ri, ci_idx], gold_arr[ri, ci_idx], valid_arr[ri, ci_idx] = ci["hist_empty"], ci["is_gold"], True
            tail_arr[ri, ci_idx], jx_arr[ri, ci_idx], extra_blk_arr[ri, ci_idx] = (
                ci["has_incomplete_tail"], ci["jx_locked"], ci["extra_blocked"],
            )

    return {
        "s1_tot": s1_tot, "lm1_arr": lm1_arr, "len_arr": len_arr,
        "f_lp_arr": f_lp_arr, "r_ll_arr": r_ll_arr, "e_lp_arr": e_lp_arr,
        "fcjk_arr": fcjk_arr, "hempty_arr": hempty_arr, "gold_arr": gold_arr,
        "valid_arr": valid_arr, "tail_arr": tail_arr, "jx_arr": jx_arr,
        "extra_blocked": extra_blk_arr,
        "bo_mult": np.array(bo_mults, dtype=np.float64),
        "short_key_cap": np.array(short_caps, dtype=np.bool_),
        "domain_ids": np.array(domain_ids, dtype=np.int32),
    }


def eval_and_calibrate_tgrnn02(
    student, bpe_tok: ByteLevelBpeTokenizer, nbest_path: Path, top_k: int = 24,
    is_5g: bool = True, is_2code: bool = False, fixed_bos_scale: float | None = None,
    use_exact_z: bool = False, qat: bool = True, bo_gate: float | None = None,
) -> tuple[dict[str, float], int, int, int, int]:
    max_gate_needed = (7.0 if is_2code else 4.5) if use_exact_z else (3.8 if is_2code else 3.2)
    pre_max_cand_gap = 10.5 if is_2code else 5.5
    raw_rows: list[tuple[int, dict[str, Any]]] = []
    with open_maybe_gz(nbest_path) as f:
        for line in f:
            if line.strip():
                raw_rows.append((0, json.loads(line)))
    resolved_bo = float(bo_gate if bo_gate is not None else (1.40 if (use_exact_z and is_2code) else (1.10 if is_5g else 0.0)))
    arrs = _score_nbest_rows_to_arrays(
        student, bpe_tok, raw_rows, top_k=top_k, max_gate_needed=max_gate_needed, pre_max_cand_gap=pre_max_cand_gap,
        is_5g=is_5g, is_2code=is_2code, use_exact_z=use_exact_z, qat=qat, use_qat_snapshot=True,
        resolved_bo=resolved_bo, prefer_pure_lm1=False,
    )
    s1_tot, lm1_arr, len_arr = arrs["s1_tot"], arrs["lm1_arr"], arrs["len_arr"]
    f_lp_arr, r_ll_arr, e_lp_arr = arrs["f_lp_arr"], arrs["r_ll_arr"], arrs["e_lp_arr"]
    hempty_arr, gold_arr, valid_arr, tail_arr, jx_arr = (
        arrs["hempty_arr"], arrs["gold_arr"], arrs["valid_arr"], arrs["tail_arr"], arrs["jx_arr"],
    )
    n_rows, max_c = s1_tot.shape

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


def lattice_row_split_key(row: dict[str, Any]) -> str:
    """Canonical sentence key for leak-free train/val splitting across regimes."""
    exp = row.get("expected", [])
    alts = sorted(parse_expected_alts(exp)) if exp else []
    if alts:
        return "|".join(alts)
    cands = row.get("candidates", [])
    top0 = strip_spaces(cands[0]["text"]) if cands else ""
    comm = strip_spaces(row.get("committed_prefix", "") or "")
    return f"{comm}\t{top0}"


def is_val_lattice_row(row: dict[str, Any], val_mod: int = 20, salt: str = "tgrnn03_val_v1") -> bool:
    """Deterministic `1 / val_mod` (5% default) holdout predicate keyed on canonical sentence identity."""
    if val_mod <= 1:
        return False
    key = f"{salt}:{lattice_row_split_key(row)}".encode("utf-8")
    h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return (h % val_mod) == 0


def collect_heldout_val_lattice_rows(
    distill_paths: Sequence[Path],
    val_mod: int = 20,
    max_rows: int = 2000,
    salt: str = "tgrnn03_val_v1",
) -> list[dict[str, Any]]:
    """Deterministically extract held-out validation rows from decontaminated distill lattices (never blind holdouts)."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dp in distill_paths:
        if not dp.exists():
            continue
        with open_maybe_gz(dp) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not is_val_lattice_row(row, val_mod=val_mod, salt=salt):
                    continue
                sk = f"{dp.name}:{lattice_row_split_key(row)}"
                if sk in seen:
                    continue
                seen.add(sk)
                out.append(row)
                if len(out) >= max_rows:
                    return out
    return out


def calibrate_tgrnn03_5fold_cv_from_arrays(
    s1_tot: Any,
    lm1_arr: Any,
    f_lp_arr: Any,
    r_ll_arr: Any,
    e_lp_arr: Any,
    first_cjk_chars_arr: Any,
    hempty_arr: Any,
    gold_arr: Any,
    valid_arr: Any,
    tail_arr: Any,
    jx_arr: Any,
    domain_ids: Any | None = None,
    is_5g: bool = True,
    is_2code: bool = False,
    fixed_bos_scale: float | None = None,
    bo_gate: float | None = None,
    n_folds: int = 5,
    seed: int = 2026,
    bo_mult: Any | None = None,
    short_key_cap: Any | None = None,
    extra_blocked: Any | None = None,
    top_k_rerank: int | None = None,
) -> dict[str, Any]:
    """Stratified 5-fold CV calibrator for `TGRNN03` (`beta_seg=1.0`, `char_gamma=0.0`, exact `decoder.rs` gating & OOF export)."""
    n_rows, raw_max_c = s1_tot.shape
    assert n_rows >= 1
    k_cap = neural_rerank_k_cap(raw_max_c if top_k_rerank is None else min(raw_max_c, int(top_k_rerank)), is_5g=is_5g, is_2code=is_2code)
    k_cap = max(1, min(raw_max_c, k_cap))

    s1_tot = np.asarray(s1_tot[:, :k_cap], dtype=np.float64)
    lm1_arr = np.asarray(lm1_arr[:, :k_cap], dtype=np.float64)
    f_lp_arr = np.asarray(f_lp_arr[:, :k_cap], dtype=np.float64)
    r_ll_arr = np.asarray(r_ll_arr[:, :k_cap], dtype=np.float64)
    e_lp_arr = np.asarray(e_lp_arr[:, :k_cap], dtype=np.float64)
    first_cjk_chars_arr = np.asarray(first_cjk_chars_arr[:, :k_cap], dtype=np.float64)
    hempty_arr = np.asarray(hempty_arr[:, :k_cap], dtype=np.bool_)
    gold_arr = np.asarray(gold_arr[:, :k_cap], dtype=np.bool_)
    valid_arr = np.asarray(valid_arr[:, :k_cap], dtype=np.bool_)
    tail_arr = np.asarray(tail_arr[:, :k_cap], dtype=np.bool_)
    jx_arr = np.asarray(jx_arr[:, :k_cap], dtype=np.bool_)
    extra_blk = (
        np.zeros((n_rows, k_cap), dtype=np.bool_)
        if extra_blocked is None
        else np.asarray(extra_blocked[:, :k_cap], dtype=np.bool_)
    )
    bo_mult_arr = np.zeros(n_rows, dtype=np.float64) if bo_mult is None else np.maximum(0.0, np.asarray(bo_mult, dtype=np.float64))
    short_cap_arr = np.zeros(n_rows, dtype=np.bool_) if short_key_cap is None else np.asarray(short_key_cap, dtype=np.bool_)
    dom = np.zeros(n_rows, dtype=np.int32) if domain_ids is None else np.asarray(domain_ids, dtype=np.int32)

    s1_chan_seg = s1_tot - lm1_arr
    s1_drop = s1_tot[:, :1] - s1_tot
    base_elig = valid_arr & (~tail_arr) & (~jx_arr) & (~extra_blk)
    s1_gap = np.where(valid_arr[:, 1], s1_tot[:, 0] - s1_tot[:, 1], 1e9) if k_cap >= 2 else np.full(n_rows, 1e9)
    can_rerank = (valid_arr.sum(axis=1) >= 2) & (~tail_arr[:, 0])
    s1_gold = gold_arr[:, 0]
    has_c1 = valid_arr[:, 1] if k_cap >= 2 else np.zeros(n_rows, dtype=np.bool_)
    s1_margin_loss = np.where(
        s1_gold,
        np.where(has_c1, np.log1p(np.exp(np.clip(-s1_gap, -20.0, 20.0))), 0.0),
        np.where(has_c1, 2.0, 0.0),
    )

    k_folds = max(2, min(n_folds, n_rows))
    rng = np.random.default_rng(seed)
    fold_ids = np.zeros(n_rows, dtype=np.int32)
    strata: dict[tuple[int, int], list[int]] = {}
    for i in range(n_rows):
        strata.setdefault((int(dom[i]), int(s1_gold[i])), []).append(i)
    for key in sorted(strata):
        idxs = np.array(strata[key], dtype=np.int64)
        rng.shuffle(idxs)
        for pos, ri in enumerate(idxs):
            fold_ids[ri] = pos % k_folds

    fold_masks_f = np.zeros((k_folds, n_rows), dtype=np.float64)
    for fi in range(k_folds):
        fold_masks_f[fi, fold_ids == fi] = 1.0
    fold_masks_t = fold_masks_f.T  # (N, F)
    fold_sizes = np.maximum(1.0, fold_masks_f.sum(axis=1))
    tr_sizes = np.maximum(1.0, float(n_rows) - fold_sizes)

    alphas = [0.15, 0.20, 0.25, 0.30, 0.36, 0.42, 0.50, 0.58, 0.66, 0.75, 0.84, 0.96]
    lambdas = [0.0, 0.08, 0.15, 0.22, 0.30, 0.40]
    eos_ws = [-0.40, -0.25, -0.15, -0.05, 0.0, 0.10, 0.20, 0.30]
    gates = [2.4, 3.2, 4.2, 5.5, 7.0] if is_2code else [1.8, 2.4, 3.2, 4.5]
    if fixed_bos_scale is not None:
        bos_scales = [float(fixed_bos_scale)]
    elif is_5g:
        bos_scales = [1.0]
    else:
        bos_scales = [0.75, 0.85, 1.0]

    resolved_bo = float(bo_gate if bo_gate is not None else (1.40 if (is_5g and is_2code) else (1.10 if is_5g else 0.0)))
    eff_bo_gate = (1.25 if (is_2code and resolved_bo == 0.0) else resolved_bo) if is_5g else 0.0
    row_bo_boost = eff_bo_gate * bo_mult_arr
    eff_gate_list = []
    for gt in gates:
        eg = gt + row_bo_boost
        if np.any(short_cap_arr):
            eg = np.where(short_cap_arr, np.minimum(eg, 1.2), eg)
        eff_gate_list.append(can_rerank & (s1_gap < eg))
    gate_masks_arr = np.stack(eff_gate_list, axis=0)  # (G, N)

    row_idx_arr = np.arange(n_rows)
    safe_chars = np.maximum(1.0, first_cjk_chars_arr)
    alpha_prior = 0.45 if is_2code else 0.30
    lambda_prior = 0.15

    fold_best_key: list[tuple[int, int, float, float, float]] = [(-1, -10**9, -1e18, -1e18, -1e18)] * k_folds
    fold_best: list[dict[str, Any]] = [{} for _ in range(k_folds)]

    for bsc in bos_scales:
        eff_bsc = np.where(hempty_arr, 1.0 - (1.0 - bsc) / safe_chars, 1.0)
        cll = eff_bsc * f_lp_arr + r_ll_arr + e_lp_arr
        for lam in lambdas:
            oml = 1.0 - lam
            base_lm = s1_chan_seg + oml * lm1_arr
            lam_pen = ((lam - lambda_prior) / 0.25) ** 2
            for alp in alphas:
                cand_gap = stage2_max_cand_gap(is_5g, is_2code, alp, lam)
                elig = base_elig & (s1_drop <= cand_gap)
                elig[:, 0] = valid_arr[:, 0]
                has_rival = elig.sum(axis=1) >= 2
                active_g = gate_masks_arr & has_rival[None, :]  # (G, N)
                oml_alp_cll = base_lm + (oml * alp) * cll
                alp_pen = ((alp - alpha_prior) / 0.50) ** 2
                for ew in eos_ws:
                    reg_prior = alp_pen + lam_pen + 0.25 * (ew ** 2)
                    reg_prior_r = round(reg_prior, 6)
                    f_mat = np.where(elig, oml_alp_cll + ew * e_lp_arr, -1e18)
                    rr_gold = gold_arr[row_idx_arr, np.argmax(f_mat, axis=1)]
                    gold_f = np.max(np.where(elig & gold_arr, f_mat, -1e18), axis=1)
                    rival_f = np.max(np.where(elig & (~gold_arr), f_mat, -1e18), axis=1)
                    rr_loss = np.where(
                        (gold_f > -1e17) & (rival_f > -1e17),
                        np.log1p(np.exp(np.clip(rival_f - gold_f, -20.0, 20.0))),
                        0.0,
                    )

                    row_hit_g = np.where(active_g, rr_gold[None, :], s1_gold[None, :]).astype(np.float64)
                    row_res_g = (active_g & rr_gold[None, :] & (~s1_gold[None, :])).astype(np.float64)
                    row_reg_g = (active_g & (~rr_gold[None, :]) & s1_gold[None, :]).astype(np.float64)
                    row_loss_g = np.where(active_g, rr_loss[None, :], s1_margin_loss[None, :])

                    hits_gf = row_hit_g @ fold_masks_t  # (G, F)
                    res_gf = row_res_g @ fold_masks_t
                    reg_gf = row_reg_g @ fold_masks_t
                    loss_gf = row_loss_g @ fold_masks_t

                    tot_hits_g = hits_gf.sum(axis=1)
                    tot_res_g = res_gf.sum(axis=1)
                    tot_reg_g = reg_gf.sum(axis=1)
                    tot_loss_g = loss_gf.sum(axis=1)

                    # Vectorized leave-one-fold-out training-fold std across the remaining (k_folds - 1) folds.
                    sum_h2_g = (hits_gf ** 2).sum(axis=1, keepdims=True)
                    tr_h_gf = tot_hits_g[:, None] - hits_gf
                    tr_mean_gf = tr_h_gf / float(k_folds - 1)
                    tr_std_gf = np.sqrt(np.maximum(0.0, (sum_h2_g - hits_gf ** 2) / float(k_folds - 1) - tr_mean_gf ** 2))
                    val_std_g = np.std(hits_gf, axis=1)

                    for gi, gt in enumerate(gates):
                        for fi in range(k_folds):
                            tr_h = int(round(tr_h_gf[gi, fi]))
                            tr_reg = int(round(tot_reg_g[gi] - reg_gf[gi, fi]))
                            tr_mean_loss = float(tot_loss_g[gi] - loss_gf[gi, fi]) / float(tr_sizes[fi])
                            tr_key = (tr_h, -tr_reg, -round(float(tr_std_gf[gi, fi]), 6), -reg_prior_r, -tr_mean_loss)
                            if tr_key > fold_best_key[fi]:
                                fold_best_key[fi] = tr_key
                                fold_best[fi] = {
                                    "oof_hits": int(round(hits_gf[gi, fi])),
                                    "oof_rescues": int(round(res_gf[gi, fi])),
                                    "oof_regs": int(round(reg_gf[gi, fi])),
                                    "val_hits_sum": int(round(tot_hits_g[gi])),
                                    "val_rescues_sum": int(round(tot_res_g[gi])),
                                    "val_regs_sum": int(round(tot_reg_g[gi])),
                                    "fold_std": float(val_std_g[gi]),
                                    "reg_prior": float(reg_prior),
                                    "mean_margin_loss": float(tot_loss_g[gi]) / float(n_rows),
                                    "params": {
                                        "alpha": alp, "lambda_s1": lam, "eos_w": ew, "char_gamma": 0.0,
                                        "gate_tau": gt, "bos_scale": bsc, "bo_gate": resolved_bo,
                                    },
                                }

    # Export strictly from CV fold-winning candidates (never an in-sample argmax that did not win OOF validation),
    # maximizing exact 5-fold validation hits sum_{f=0}^{k-1} hits(val_fold_f, theta) with strict tie-breaking.
    uniq_cv_cands: dict[tuple[float, ...], dict[str, Any]] = {}
    fold_win_counts: dict[tuple[float, ...], int] = {}
    for fb in fold_best:
        p = fb["params"]
        pkey = (p["alpha"], p["lambda_s1"], p["eos_w"], p["gate_tau"], p["bos_scale"], p["bo_gate"])
        fold_win_counts[pkey] = fold_win_counts.get(pkey, 0) + 1
        uniq_cv_cands.setdefault(pkey, fb)

    best_pkey, best_entry = max(
        uniq_cv_cands.items(),
        key=lambda kv: (
            kv[1]["val_hits_sum"],
            -kv[1]["val_regs_sum"],
            -round(kv[1]["fold_std"], 6),
            -round(kv[1]["reg_prior"], 6),
            -kv[1]["mean_margin_loss"],
        ),
    )

    oof_hits = sum(x["oof_hits"] for x in fold_best)
    oof_rescues = sum(x["oof_rescues"] for x in fold_best)
    oof_regs = sum(x["oof_regs"] for x in fold_best)
    return {
        "params": best_entry["params"],
        "cv_oof_hits": oof_hits,
        "cv_oof_rescues": oof_rescues,
        "cv_oof_regs": oof_regs,
        "selected_cv_hits": best_entry["val_hits_sum"],
        "selected_cv_rescues": best_entry["val_rescues_sum"],
        "selected_cv_regs": best_entry["val_regs_sum"],
        "selected_cv_fold_std": round(best_entry["fold_std"], 6),
        "selected_fold_wins": fold_win_counts[best_pkey],
        "full_hits": best_entry["val_hits_sum"],
        "full_rescues": best_entry["val_rescues_sum"],
        "full_regs": best_entry["val_regs_sum"],
        "total": n_rows,
        "n_folds": k_folds,
        "top_k_cap": k_cap,
        "fold_params": [x["params"] for x in fold_best],
    }


def eval_and_calibrate_tgrnn03_cv(
    student,
    bpe_tok: ByteLevelBpeTokenizer,
    nbest_paths: Sequence[Path],
    extra_val_rows: Sequence[dict[str, Any]] | None = None,
    top_k: int = 24,
    is_5g: bool = True,
    is_2code: bool = False,
    fixed_bos_scale: float | None = None,
    qat: bool = True,
    bo_gate: float | None = None,
    n_folds: int = 5,
    seed: int = 2026,
) -> dict[str, Any]:
    """Score `chime_dev` + held-out multi-domain validation lattices and run 5-fold CV calibration for `TGRNN03`."""
    eff_top_k = neural_rerank_k_cap(top_k, is_5g=is_5g, is_2code=is_2code)
    max_gate_needed = 7.0 if is_2code else 4.5
    pre_max_cand_gap = 10.5 if is_2code else 5.5
    resolved_bo = float(bo_gate if bo_gate is not None else (1.40 if (is_5g and is_2code) else (1.10 if is_5g else 0.0)))

    raw_rows: list[tuple[int, dict[str, Any]]] = []
    for p in nbest_paths:
        if not p.exists():
            continue
        with open_maybe_gz(p) as f:
            for line in f:
                if line.strip():
                    raw_rows.append((0, json.loads(line)))
    if extra_val_rows:
        for r in extra_val_rows:
            raw_rows.append((1, r))
    assert raw_rows, f"No calibration rows found in {nbest_paths}"

    arrs = _score_nbest_rows_to_arrays(
        student, bpe_tok, raw_rows, top_k=eff_top_k, max_gate_needed=max_gate_needed, pre_max_cand_gap=pre_max_cand_gap,
        is_5g=is_5g, is_2code=is_2code, use_exact_z=True, qat=qat, use_qat_snapshot=False,
        resolved_bo=resolved_bo, prefer_pure_lm1=True,
    )
    return calibrate_tgrnn03_5fold_cv_from_arrays(
        arrs["s1_tot"], arrs["lm1_arr"], arrs["f_lp_arr"], arrs["r_ll_arr"], arrs["e_lp_arr"], arrs["fcjk_arr"],
        arrs["hempty_arr"], arrs["gold_arr"], arrs["valid_arr"], arrs["tail_arr"], arrs["jx_arr"],
        domain_ids=arrs["domain_ids"],
        is_5g=is_5g, is_2code=is_2code, fixed_bos_scale=fixed_bos_scale,
        bo_gate=resolved_bo, n_folds=n_folds, seed=seed,
        bo_mult=arrs["bo_mult"], short_key_cap=arrs["short_key_cap"], extra_blocked=arrs["extra_blocked"],
        top_k_rerank=eff_top_k,
    )


def pack_nbest_lattices(
    distill_path: Path, teacher_scores: dict[str, list[float]], bpe_tok: ByteLevelBpeTokenizer,
    max_k: int = 16, t_nb: int = 48, left_anchor: str = "。，", filter_ambiguous: bool = False,
    include_cer: bool = False, eos_weight: float = 0.35, alpha_fuse: float = 0.40,
    exclude_val_split: bool = False, val_mod: int = 20, val_salt: str = "tgrnn03_val_v1",
) -> dict[str, Any] | None:
    if not distill_path.exists():
        return None
    rows = []
    skipped_val = 0
    with open_maybe_gz(distill_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if exclude_val_split and is_val_lattice_row(r, val_mod=val_mod, salt=val_salt):
                skipped_val += 1
                continue
            cands = filter_eligible_candidates(r, max_k=max_k) if filter_ambiguous else r.get("candidates", [])[:max_k]
            if len(cands) < 2:
                continue
            comm = r.get("committed_prefix", "") or ""
            ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
            exp_alts = parse_expected_alts(r.get("expected", []))
            ref_list = sorted(exp_alts) if include_cer else []
            seqs, clens, eos_flags, t_sc, s1_sc, lm1_sc, cers, gold_idx, ok = [], [], [], [], [], [], [], -1, True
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
                lm1_sc.append(float(c.get("pure_lm1_score", c.get("lm_score", 0.0))))
                clean_c = strip_spaces(c["text"])
                if gold_idx < 0 and clean_c in exp_alts:
                    gold_idx = ci
                if include_cer:
                    cers.append(float(min((char_edit_distance(clean_c, ref) / max(1, len(ref)) for ref in ref_list), default=0.0)))
            if ok:
                rows.append((seqs, clens, eos_flags, t_sc, s1_sc, lm1_sc, cers, gold_idx, 2.0 if (gold_idx > 0 or (s1_sc[0] - s1_sc[1]) < 3.0) else 1.0))

    m_rows = len(rows)
    if m_rows == 0:
        return None
    ids = np.full((m_rows, max_k, t_nb), PAD_ID, dtype=np.uint16 if include_cer else np.int64)
    step_w = np.zeros((m_rows, max_k, t_nb - 1), dtype=np.float16 if include_cer else np.float32)
    t_arr = np.full((m_rows, max_k), -1e9, dtype=np.float32)
    s1_arr = np.full((m_rows, max_k), -1e9, dtype=np.float32)
    lm1_arr = np.zeros((m_rows, max_k), dtype=np.float32)
    cer_arr, mask = np.zeros((m_rows, max_k), dtype=np.float16), np.zeros((m_rows, max_k), dtype=np.bool_)
    gold, q_w = np.full((m_rows,), -1, dtype=np.int64), np.ones((m_rows,), dtype=np.float32)

    for i, (seqs, clens, eos_flags, t_sc, s1_sc, lm1_sc, cers, g_idx, qw) in enumerate(rows):
        gold[i], q_w[i] = g_idx, qw
        for k_i, (sq, cl, ne, ts, s1s, lm1s) in enumerate(zip(seqs, clens, eos_flags, t_sc, s1_sc, lm1_sc)):
            ids[i, k_i, : len(sq)] = sq
            st, en = max(0, cl - 1), len(sq) - 1
            if en > st:
                step_w[i, k_i, st:en] = 1.0
                if ne and sq[-1] == EOS_ID:
                    step_w[i, k_i, en - 1] = 0.25 if include_cer else 0.20
                if not include_cer and cl == 1 and (en - st) > 1:
                    step_w[i, k_i, st] = 0.45
            t_arr[i, k_i], s1_arr[i, k_i], lm1_arr[i, k_i], mask[i, k_i] = ts, s1s, lm1s, True
            if include_cer:
                cer_arr[i, k_i] = cers[k_i]
    val_note = f", excluded_val={skipped_val:,}" if exclude_val_split else ""
    print(f"[Pack] Packed {m_rows:,} lattices from {distill_path.name} (K={max_k}{val_note})", flush=True)
    return {"ids": ids, "step_w": step_w, "t_sc": t_arr, "s1_sc": s1_arr, "lm1_sc": lm1_arr, "cer": cer_arr, "mask": mask, "gold": gold, "q_w": q_w, "alpha_fuse": alpha_fuse}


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


def blend_tgrnn_specialist_teacher_scores(
    specialist_bin: Path,
    distill_paths: Sequence[Path],
    teacher_cache_gz: Path,
    w_specialist: float = 0.35,
    max_k: int = 24,
    left_anchor: str = "。",
    max_rows_per_file: Sequence[int] | None = None,
    out_cache_gz: Path | None = None,
) -> Path:
    """Blend an existing `TGRNN02` specialist (e.g. `tiger-qwen3-0.6b-28l.tgrnn`) with LLM teacher scores."""
    import torch

    if w_specialist <= 0.0 or not specialist_bin.exists():
        return teacher_cache_gz

    pct = int(round(w_specialist * 100))
    if out_cache_gz is not None:
        blended_gz = out_cache_gz
    elif teacher_cache_gz.name.endswith(".json.gz"):
        blended_gz = teacher_cache_gz.with_name(teacher_cache_gz.name[:-8] + f"_blend{pct}.json.gz")
    else:
        blended_gz = teacher_cache_gz.with_name(teacher_cache_gz.name + f"_blend{pct}.json.gz")
    if blended_gz.exists():
        print(f"[Teacher Blend] Reusing cached specialist blend: {blended_gz}", flush=True)
        return blended_gz

    t0 = time.perf_counter()
    base_scores: dict[str, list[float]] = {}
    if teacher_cache_gz.exists():
        with gzip.open(teacher_cache_gz, "rt", encoding="utf-8") as f:
            base_scores = json.load(f)

    queries = collect_tgrnn02_distill_queries(
        distill_paths, max_k=max_k, left_anchor=left_anchor, filter_ambiguous=True, max_rows_per_file=max_rows_per_file,
    )
    reader = open_numpy_tgrnn_reader(specialist_bin)
    spec_tok = reader.tokenizer
    spec_layers = reader.export_logical_layers() if isinstance(reader, NumpyTgrnn03ExactZReader) else reader.layers
    spec_cfg = Tgrnn02Config(
        vocab_size=reader.vocab_size, d_model=reader.d_model, n_layers=reader.n_layers,
        n_heads=reader.n_heads, n_kv_heads=reader.n_kv_heads, head_dim=reader.head_dim,
        d_ff=reader.d_ff, max_seq_len=reader.max_seq_len, rope_theta=reader.rope_theta,
        rms_eps=reader.rms_eps, bos_id=reader.bos_id, eos_id=reader.eos_id,
        bos_first_tok_scale=reader.bos_first_tok_scale, arch_flags=reader.arch_flags,
    )
    pl_spec = {
        "tok_emb": torch.from_numpy(reader.tok_emb.copy()),
        "layers": [{k: torch.from_numpy(v.copy()) for k, v in l.items()} for l in spec_layers],
        "final_norm_w": torch.from_numpy(reader.final_norm_w.copy()),
        "snlm_w_z": torch.from_numpy(reader.snlm_w_z.copy()),
        "snlm_b_z": float(reader.snlm_b_z),
    }
    del reader
    gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdtype = get_compute_dtype() if device.type == "cuda" else torch.float32
    st = build_student_module(pl_spec, spec_cfg).to(device).eval()
    del pl_spec
    gc.collect()

    max_len = min(48, spec_cfg.max_seq_len)
    todo = []
    for k, (ctx, ctext, ne) in queries.items():
        comm = ctx[len(left_anchor) :] if ctx.startswith(left_anchor) else ctx
        sq, clen, _ = spec_tok.frame_sequence(comm, ctext, max_seq_len=max_len, include_eos=ne)
        has_eos = bool(ne and len(sq) >= 2 and sq[-1] == spec_cfg.eos_id)
        todo.append((k, sq, clen, has_eos))
    todo.sort(key=lambda x: len(x[1]))

    bs = (96 if is_t4_or_low_vram() else 192) if device.type == "cuda" else 32
    spec_scores: dict[str, tuple[float, float]] = {}
    with torch.inference_mode():
        idx = 0
        step = bs
        while idx < len(todo):
            sub = todo[idx : idx + step]
            try:
                max_l = max(2, max((len(x[1]) for x in sub), default=2))
                ids_t = torch.full((len(sub), max_l), PAD_ID, dtype=torch.long, device=device)
                amask = torch.zeros((len(sub), max_l - 1), dtype=torch.bool, device=device)
                for bi, (_, sq, clen, _) in enumerate(sub):
                    if len(sq) >= 2 and clen > 0:
                        ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                        amask[bi, clen - 1 : len(sq) - 1] = True
                step_lps = st.exact_z_active_logprobs(
                    ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=cdtype, row_chunk=1024,
                ).cpu().numpy()
                for bi, (key, sq, clen, has_eos) in enumerate(sub):
                    lps = step_lps[bi, clen - 1 : len(sq) - 1] if (len(sq) >= 2 and clen > 0) else []
                    s_core = float(np.sum(lps[:-1])) if (has_eos and len(lps) >= 1) else (float(np.sum(lps)) if len(lps) else 0.0)
                    s_eos = float(lps[-1]) if (has_eos and len(lps) >= 1) else 0.0
                    if math.isfinite(s_core) and math.isfinite(s_eos):
                        spec_scores[key] = (s_core, s_eos)
                idx += len(sub)
            except torch.cuda.OutOfMemoryError:
                sys.last_traceback = None
                torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)

    merged: dict[str, list[float]] = {}
    blended_cnt = 0
    for key, bval in base_scores.items():
        sv = spec_scores.get(key)
        if sv is not None and math.isfinite(bval[0]) and math.isfinite(bval[1]):
            merged[key] = [
                round((1.0 - w_specialist) * float(bval[0]) + w_specialist * sv[0], 5),
                round((1.0 - w_specialist) * float(bval[1]) + w_specialist * sv[1], 5),
            ]
            blended_cnt += 1
        else:
            merged[key] = bval
    for key, sv in spec_scores.items():
        if key not in merged:
            merged[key] = [round(sv[0], 5), round(sv[1], 5)]

    tmp_gz = blended_gz.with_suffix(blended_gz.suffix + ".tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    tmp_gz.replace(blended_gz)

    del st
    _clear_cuda_and_ipython_refs()
    print(f"[Teacher Blend] Blended {blended_cnt:,}/{len(spec_scores):,} specialist scores (w={w_specialist:.2f}) -> {blended_gz} in {time.perf_counter() - t0:.1f}s", flush=True)
    return blended_gz


def run_exact_z_lattice_qat_and_export(
    tag: str,
    cfg: Tgrnn02Config,
    init_state_dict: dict[str, Any],
    base_payload: dict[str, Any],
    packed_regimes: list[tuple[dict[str, Any], float]],
    corpus_npy: Path,
    dev_paths: dict[str, Path],
    ckpt_dir: Path,
    out_bin: Path,
    steps: int = 1800,
    lr_peak: float = 2.5e-5,
    lr_min: float = 3.0e-6,
    micro_nb_bs: int = 4,
    grad_accum: int = 4,
    grad_checkpoint: bool = True,
    seed: int = 2026,
    bo_gate_5g: float | None = None,
    bo_gate_5g_2code: float | None = None,
    extra_val_rows_by_regime: dict[str, Sequence[dict[str, Any]]] | None = None,
    save_every_sec: float = 105.0,
) -> dict[str, Any]:
    """Shared `Exact-Z` + Fused-KL + MBR CER + 3.0x Anti-Flip Hinge QAT + Soup Calibration + Export (`TGRNN02` & `TGRNN03`)."""
    import torch
    import torch.nn.functional as F

    cfg = copy.deepcopy(cfg)
    cfg.arch_flags |= FLAG_EXACT_LOG_Z
    is_v3 = cfg.is_tgrnn03
    resolved_bo_5g = float(cfg.bo_gate_5g if bo_gate_5g is None else bo_gate_5g)
    resolved_bo_5g2 = float(cfg.bo_gate_5g_2code if bo_gate_5g_2code is None else bo_gate_5g_2code)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    bpe_tok = ByteLevelBpeTokenizer(base_payload["vocab_bytes_list"], base_payload["compact_merges"], bos_id=cfg.bos_id, eos_id=cfg.eos_id)
    snlm_w_z = init_state_dict.get("snlm_w_z", torch.zeros(cfg.d_model, dtype=torch.float32))
    snlm_b_raw = init_state_dict.get("snlm_b_z", float(math.log(cfg.vocab_size)))
    pl_model = {
        "tok_emb": init_state_dict["tok_emb"], "final_norm_w": init_state_dict["final_norm_w"], "snlm_w_z": snlm_w_z,
        "layers": [{k: init_state_dict[f"layers.{i}.{k}"] for k in _LAYER_PARAM_NAMES} for i in range(cfg.n_layers)],
        "snlm_b_z": float(snlm_b_raw.item()) if hasattr(snlm_b_raw, "item") else float(snlm_b_raw),
    }
    bf16_cpu = lambda sd: {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu()) for k, v in sd.items()}

    step0_pt, mid_pt, final_pt, resume_pt, winner_pt = (ckpt_dir / f"{tag}_{s}.pt" for s in ("step0", "qat_mid", "qat_final", "qat_resume", "winner"))
    if not step0_pt.exists():
        st_ptq = build_student_module(pl_model, cfg).cuda().eval()
        _atomic_torch_save(bf16_cpu(st_ptq.state_dict()), step0_pt)
        del st_ptq
        _clear_cuda_and_ipython_refs()

    cdtype = get_compute_dtype()
    if is_t4_or_low_vram():
        micro_nb_bs = min(micro_nb_bs, 2)
    scaler = torch.amp.GradScaler("cuda", enabled=(cdtype == torch.float16))

    if not final_pt.exists():
        st = build_student_module(pl_model, cfg, grad_checkpoint=grad_checkpoint).cuda()
        st.train()
        opt = torch.optim.AdamW(st.parameters(), lr=lr_peak, betas=(0.9, 0.95), weight_decay=0.01)
        start_step = 0
        if resume_pt.exists():
            r_ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
            st.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in r_ck["student"].items()})
            start_step = int(r_ck["step"])
            del r_ck
            gc.collect()

        pre_data = np.load(corpus_npy, mmap_mode="r")
        n_pre, rng, warmup = pre_data.shape[0], np.random.default_rng(seed + start_step), min(120, max(20, steps // 15))
        regime_probs = np.array([w for _, w in packed_regimes], dtype=np.float64)
        regime_probs /= regime_probs.sum()
        t0 = last_save = time.perf_counter()

        for step in range(start_step + 1, steps + 1):
            lr = lr_peak * (step / float(warmup)) if step <= warmup else (lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            acc_ln = acc_mbr = acc_hinge = 0.0
            for _ in range(grad_accum):
                pk = packed_regimes[int(rng.choice(len(packed_regimes), p=regime_probs))][0]
                alpha_f, ri = float(pk["alpha_fuse"]), rng.integers(0, len(pk["ids"]), size=micro_nb_bs)
                nb_ids, nb_sw = torch.from_numpy(pk["ids"][ri].astype(np.int64)).cuda(), torch.from_numpy(pk["step_w"][ri].astype(np.float32)).cuda()
                nb_t, nb_s1, nb_cer = torch.from_numpy(pk["t_sc"][ri]).cuda(), torch.from_numpy(pk["s1_sc"][ri]).cuda(), torch.from_numpy(pk["cer"][ri].astype(np.float32)).cuda()
                nb_msk, nb_g, nb_qw = torch.from_numpy(pk["mask"][ri]).cuda(), torch.from_numpy(pk["gold"][ri].astype(np.int64)).cuda(), torch.from_numpy(pk["q_w"][ri]).cuda()

                bq, k_dim, _ = nb_ids.shape
                eff_t = max(3, int((nb_ids != PAD_ID).any(dim=0).any(dim=0).nonzero(as_tuple=False)[-1].item()) + 1)
                flat_ids, flat_sw = nb_ids[:, :, :eff_t].contiguous().view(bq * k_dim, eff_t), nb_sw[:, :, : eff_t - 1].contiguous().view(bq * k_dim, eff_t - 1)
                s_sc = (st.exact_z_active_logprobs(flat_ids[:, :-1], flat_ids[:, 1:], flat_sw > 0.0, qat=True, compute_dtype=cdtype, row_chunk=512) * flat_sw).sum(dim=-1).view(bq, k_dim)

                neg_inf = torch.tensor(-1e9, device="cuda", dtype=torch.float32)
                t_m, s_m = torch.where(nb_msk, nb_t, neg_inf), torch.where(nb_msk, s_sc, neg_inf)
                pt_p, lps_p = F.softmax(t_m / 1.8, dim=-1), F.log_softmax(s_m / 1.8, dim=-1)
                kl_p = torch.where(nb_msk, pt_p * (torch.log(pt_p.clamp_min(1e-12)) - lps_p), torch.zeros_like(pt_p)).sum(dim=-1)

                # Align TGRNN03 QAT fusion loss with beta_seg=1.0, char_gamma=0.0:
                # F = S_chan_seg + (1 - lambda) * (S_lm1 + alpha * cand_ll)
                if is_v3 and "lm1_sc" in pk:
                    nb_lm1 = torch.from_numpy(pk["lm1_sc"][ri]).cuda()
                    s_chan_seg = nb_s1 - nb_lm1
                    oml = 0.82
                    ft_raw = s_chan_seg + oml * (nb_lm1 + alpha_f * nb_t)
                    fs_raw = s_chan_seg + oml * (nb_lm1 + alpha_f * s_sc)
                else:
                    ft_raw = nb_s1 + alpha_f * nb_t
                    fs_raw = nb_s1 + alpha_f * s_sc

                ft_m, fs_m = torch.where(nb_msk, ft_raw, neg_inf), torch.where(nb_msk, fs_raw, neg_inf)
                pt_f, lps_f = F.softmax(ft_m / 1.8, dim=-1), F.log_softmax(fs_m / 1.8, dim=-1)
                kl_f = torch.where(nb_msk, pt_f * (torch.log(pt_f.clamp_min(1e-12)) - lps_f), torch.zeros_like(pt_f)).sum(dim=-1)
                loss_ln = ((0.75 * kl_f + 0.25 * kl_p) * nb_qw).mean()

                p_mbr = F.softmax(fs_m, dim=-1)
                loss_mbr = (torch.where(nb_msk, p_mbr * nb_cer, torch.zeros_like(p_mbr)).sum(dim=-1) * nb_qw).mean()

                has_g, safe_g = (nb_g >= 0).float(), nb_g.clamp_min(0)
                g_fused = fs_m.gather(1, safe_g.unsqueeze(1)).squeeze(1)
                rival_fused = torch.where(nb_msk & (~F.one_hot(safe_g, num_classes=k_dim).bool()), fs_m, neg_inf).max(dim=-1).values
                is_s1_top = torch.zeros((bq, k_dim), dtype=torch.bool, device="cuda")
                is_s1_top[:, 0] = True
                t_margin_s1 = nb_t[:, 0] - torch.where(nb_msk & (~is_s1_top), nb_t, neg_inf).max(dim=-1).values
                anti_flip_w = torch.where((nb_g == 0) & (t_margin_s1 < 1.5), 3.0, torch.where(nb_g == 0, 1.5, 1.0))
                loss_hinge = (F.relu(0.8 - (g_fused - rival_fused)) * anti_flip_w * has_g * nb_qw).sum() / has_g.sum().clamp_min(1.0)

                scaler.scale((0.50 * loss_ln + 2.0 * loss_mbr + 0.15 * loss_hinge) / float(grad_accum)).backward()
                acc_ln += float(loss_ln.item()) / grad_accum
                acc_mbr += float(loss_mbr.item()) / grad_accum
                acc_hinge += float(loss_hinge.item()) / grad_accum

            p_seq = torch.from_numpy(np.asarray(pre_data[rng.integers(0, n_pre, size=8 if is_t4_or_low_vram() else 16)], dtype=np.int64)).cuda()
            hf_p, emb_p = st.forward_hidden(p_seq[:, :-1], qat=True, compute_dtype=cdtype)
            val_p = (p_seq[:, 1:] != PAD_ID).reshape(-1)
            hv_p, yv_p = hf_p.reshape(-1, cfg.d_model)[val_p], p_seq[:, 1:].reshape(-1)[val_p]
            if is_v3:
                hv_p = ste_act_i8_group128(hv_p)
            pzv = F.linear(hv_p.float(), st.snlm_w_z.unsqueeze(0)).squeeze(-1) + st.snlm_b_z
            ce_acc = mz_acc = torch.zeros((), device="cuda", dtype=torch.float32)
            for off_p in range(0, hv_p.shape[0], 512):
                sl_l = F.linear(hv_p[off_p : off_p + 512], emb_p.to(hv_p.dtype)).float()
                lz = torch.logsumexp(sl_l, dim=-1)
                ce_acc = ce_acc + (lz - sl_l.gather(1, yv_p[off_p : off_p + 512].unsqueeze(1)).squeeze(1)).sum()
                if not is_v3:
                    mz_acc = mz_acc + (pzv[off_p : off_p + 512] - lz.detach()).pow(2).sum()
            denom_p = float(max(1, hv_p.shape[0]))
            loss_pre = (ce_acc / denom_p) + (0.0 if is_v3 else 0.35 * (mz_acc / denom_p))
            scaler.scale(0.10 * loss_pre).backward()

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            now = time.perf_counter()
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"[{tag} QAT] step {step:4d}/{steps} | ln={acc_ln:.3f} mbr={acc_mbr:.4f} hinge={acc_hinge:.3f} pre={float(loss_pre.item()):.3f} lr={lr:.2e} | {(now - t0) / 60:.1f}m", flush=True)
            if step == steps // 2:
                _atomic_torch_save(bf16_cpu(st.state_dict()), mid_pt)
            if now - last_save >= save_every_sec:
                _atomic_torch_save({"student": bf16_cpu(st.state_dict()), "step": step}, resume_pt)
                last_save = now

        _atomic_torch_save(bf16_cpu(st.state_dict()), final_pt)
        resume_pt.unlink(missing_ok=True)
        del st, opt
        _clear_cuda_and_ipython_refs()

    load_sd_f32 = lambda p: {k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(p, map_location="cpu", weights_only=False).items()}

    def build_soup_sd(spec: list[tuple[Path, float]]) -> dict[str, torch.Tensor]:
        acc = load_sd_f32(spec[0][0])
        if len(spec) == 1:
            return acc
        for k in acc:
            if acc[k].is_floating_point():
                acc[k].mul_(spec[0][1])
        for p_n, w_n in spec[1:]:
            for k, v_n in load_sd_f32(p_n).items():
                if acc[k].is_floating_point():
                    acc[k].add_(v_n, alpha=w_n)
        return acc

    cand_specs: list[tuple[str, list[tuple[Path, float]]]] = [
        ("Step0-PTQ", [(step0_pt, 1.0)]), ("QAT-Final", [(final_pt, 1.0)]),
        ("SOUP-50", [(step0_pt, 0.5), (final_pt, 0.5)]), ("SOUP-70QAT", [(step0_pt, 0.3), (final_pt, 0.7)]),
    ]
    if mid_pt.exists():
        cand_specs.extend([("QAT-Mid", [(mid_pt, 1.0)]), ("SOUP-MidFinal", [(mid_pt, 0.5), (final_pt, 0.5)])])

    if is_v3:
        extra_val = extra_val_rows_by_regime or {}
        best_name, best_spec, best_tuple, soup_table = "Step0-PTQ", cand_specs[0][1], (-1, -1, -1), []
        k_5g_2c = neural_rerank_k_cap(cfg.top_k_rerank, is_5g=True, is_2code=True)
        k_5g_std = neural_rerank_k_cap(cfg.top_k_rerank, is_5g=True, is_2code=False)
        k_3g_2c = neural_rerank_k_cap(cfg.top_k_rerank, is_5g=False, is_2code=True)
        k_3g_std = neural_rerank_k_cap(cfg.top_k_rerank, is_5g=False, is_2code=False)
        for cname, spec in cand_specs:
            st_ev = build_student_module(pl_model, cfg).cuda().eval()
            st_ev.load_state_dict(build_soup_sd(spec))
            r_5g2 = eval_and_calibrate_tgrnn03_cv(
                st_ev, bpe_tok, [dev_paths["5g_2code"]], extra_val_rows=extra_val.get("5g_2code"),
                top_k=k_5g_2c, is_5g=True, is_2code=True, fixed_bos_scale=1.0, qat=True, bo_gate=resolved_bo_5g2,
            )
            r_5gs = eval_and_calibrate_tgrnn03_cv(
                st_ev, bpe_tok, [dev_paths["5g_std"]], extra_val_rows=extra_val.get("5g_std"),
                top_k=k_5g_std, is_5g=True, is_2code=False, fixed_bos_scale=1.0, qat=True, bo_gate=resolved_bo_5g,
            )
            p_3g2 = [dev_paths["3g_2code"]] if ("3g_2code" in dev_paths and dev_paths["3g_2code"].exists()) else []
            if p_3g2 or extra_val.get("3g_2code"):
                r_3g2 = eval_and_calibrate_tgrnn03_cv(
                    st_ev, bpe_tok, p_3g2, extra_val_rows=extra_val.get("3g_2code"),
                    top_k=k_3g_2c, is_5g=False, is_2code=True, fixed_bos_scale=None, qat=True, bo_gate=0.0,
                )
            else:
                r_3g2 = copy.deepcopy(r_5g2)
                r_3g2["params"]["bos_scale"] = 0.85
                r_3g2["params"]["bo_gate"] = 0.0
            r_3gs = eval_and_calibrate_tgrnn03_cv(
                st_ev, bpe_tok, [dev_paths["3g_std"]], extra_val_rows=extra_val.get("3g_std"),
                top_k=k_3g_std, is_5g=False, is_2code=False, fixed_bos_scale=r_3g2["params"]["bos_scale"], qat=True, bo_gate=0.0,
            )
            oof_sum = r_5g2["cv_oof_hits"] + r_5gs["cv_oof_hits"] + r_3g2["cv_oof_hits"] + r_3gs["cv_oof_hits"]
            sc_t = (oof_sum, r_5g2["cv_oof_hits"], -(r_5g2["cv_oof_regs"] + r_5gs["cv_oof_regs"]))
            soup_table.append({
                "name": cname, "dev_5g_2code": r_5g2, "dev_5g_std": r_5gs, "dev_3g_2code": r_3g2, "dev_3g_std": r_3gs,
            })
            if sc_t > best_tuple:
                best_tuple, best_name, best_spec = sc_t, cname, spec
            del st_ev
            _clear_cuda_and_ipython_refs()

        win_entry = next(x for x in soup_table if x["name"] == best_name)
        apply_calibrated_tgrnn03_params(
            cfg,
            win_entry["dev_3g_std"]["params"],
            win_entry["dev_3g_2code"]["params"],
            win_entry["dev_5g_std"]["params"],
            win_entry["dev_5g_2code"]["params"],
            bo_5g=resolved_bo_5g,
            bo_5g2=resolved_bo_5g2,
        )

        st_final = build_student_module(pl_model, cfg).cuda().eval()
        st_final.load_state_dict(build_soup_sd(best_spec))
        _atomic_torch_save(bf16_cpu(st_final.state_dict()), winner_pt)
        total_bytes = write_tgrnn03_binary(
            out_bin, cfg, base_payload["vocab_bytes_list"], base_payload["compact_merges"], st_final.export_numpy_weights(),
        )

        reader = NumpyTgrnn03ExactZReader(out_bin)
        assert reader.head_dim == cfg.head_dim and reader.arch_flags == cfg.arch_flags
        pl_dq = {
            "tok_emb": torch.from_numpy(reader.tok_emb.copy()),
            "layers": [{k: torch.from_numpy(v.copy()) for k, v in l.items()} for l in reader.export_logical_layers()],
            "final_norm_w": torch.from_numpy(reader.final_norm_w.copy()),
            "snlm_w_z": torch.zeros(cfg.d_model, dtype=torch.float32),
            "snlm_b_z": 0.0,
        }
        st_dq, max_diff_f32, max_diff_i8 = build_student_module(pl_dq, cfg).cuda().eval(), 0.0, 0.0
        tok_cjk = [count_cjk_chars_in_token(b) for b in base_payload["vocab_bytes_list"]]
        with torch.inference_mode():
            for hist, cand in [("", "盛了一碗米饭"), ("", "成了一碗米饭"), ("", "我们在 macOS 上用 Rust 开发虎码输入法"), ("上次聊过，", "锁粒度过粗")]:
                np_ll_f32, np_eos_f32 = reader.score_candidate(hist, cand, include_eos=True, has_fivegram=True, quant_mode="f32")
                np_ll_i8, np_eos_i8 = reader.score_candidate(hist, cand, include_eos=True, has_fivegram=True, quant_mode="i8")
                fseq, clen, hempty = bpe_tok.frame_sequence(hist, cand, max_seq_len=cfg.max_seq_len, include_eos=True)
                ids_t, amask = torch.tensor([fseq], dtype=torch.long, device="cuda"), torch.zeros((1, len(fseq) - 1), dtype=torch.bool, device="cuda")
                amask[0, clen - 1 :] = True
                rel = st_dq.exact_z_active_logprobs(ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=torch.float32)[0, clen - 1 :].cpu().numpy()
                pt_eos, core = float(rel[-1]), rel[:-1]
                bos_5g = float(cfg.bos_char_scale_5g)
                eff_s = (1.0 - (1.0 - bos_5g) / max(1, tok_cjk[fseq[clen]])) if (hempty and len(core) >= 1) else 1.0
                pt_ll = float(eff_s * core[0] + np.sum(core[1:]) + pt_eos) if len(core) >= 1 else pt_eos
                max_diff_f32 = max(max_diff_f32, abs(np_ll_f32 - pt_ll), abs(np_eos_f32 - pt_eos))
                max_diff_i8 = max(max_diff_i8, abs(np_ll_i8 - np_ll_f32), abs(np_eos_i8 - np_eos_f32))
        assert max_diff_f32 < 2e-3, f"TGRNN03 f32 Exact-Z parity drift too large: {max_diff_f32}"
        del st_dq, st_final, reader
        _clear_cuda_and_ipython_refs()

        return {
            "model": tag, "format": "TGRNN03", "arch_flags": cfg.arch_flags, "explicit_head_dim": cfg.head_dim,
            "tgrnn_bytes": total_bytes, "winner": best_name, "winner_ckpt": str(winner_pt), "soup_candidates": soup_table,
            "numpy_pytorch_exact_z_f32_max_abs_diff": max_diff_f32,
            "numpy_i8_vs_f32_max_abs_diff": max_diff_i8,
            "dev_3g_std": win_entry["dev_3g_std"], "dev_3g_2code": win_entry["dev_3g_2code"],
            "dev_5g_std": win_entry["dev_5g_std"], "dev_5g_2code": win_entry["dev_5g_2code"],
            "config": cfg.__dict__,
        }

    best_name, best_spec, best_tuple, soup_table = "Step0-PTQ", cand_specs[0][1], (-1, -1, -1), []
    for cname, spec in cand_specs:
        st_ev = build_student_module(pl_model, cfg).cuda().eval()
        st_ev.load_state_dict(build_soup_sd(spec))
        c_2c, h_2c, n_2c, r_2c, reg_2c = eval_and_calibrate_tgrnn02(st_ev, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True, use_exact_z=True, qat=True, bo_gate=resolved_bo_5g2)
        c_5g, h_5g, n_5g, r_5g, reg_5g = eval_and_calibrate_tgrnn02(st_ev, bpe_tok, dev_paths["5g_std"], top_k=24, is_5g=True, is_2code=False, fixed_bos_scale=c_2c["bos_scale"], use_exact_z=True, qat=True, bo_gate=resolved_bo_5g)
        c_3g, h_3g, n_3g, r_3g, reg_3g = eval_and_calibrate_tgrnn02(st_ev, bpe_tok, dev_paths["3g_std"], top_k=24, is_5g=False, is_2code=False, fixed_bos_scale=c_2c["bos_scale"], use_exact_z=True, qat=True, bo_gate=0.0)
        sc_t = (h_2c + h_5g + h_3g, h_2c, -reg_2c - reg_5g)
        soup_table.append({
            "name": cname,
            "dev_5g_2code": {"hits": h_2c, "total": n_2c, "rescues": r_2c, "regs": reg_2c, "params": c_2c},
            "dev_5g_std": {"hits": h_5g, "total": n_5g, "rescues": r_5g, "regs": reg_5g, "params": c_5g},
            "dev_3g_std": {"hits": h_3g, "total": n_3g, "rescues": r_3g, "regs": reg_3g, "params": c_3g},
        })
        if sc_t > best_tuple:
            best_tuple, best_name, best_spec = sc_t, cname, spec
        del st_ev
        gc.collect()
        torch.cuda.empty_cache()

    win_entry = next(x for x in soup_table if x["name"] == best_name)
    apply_calibrated_tgrnn02_params(cfg, win_entry["dev_3g_std"]["params"], win_entry["dev_5g_std"]["params"], win_entry["dev_5g_2code"]["params"], bo_5g2=resolved_bo_5g2)
    cfg.bo_gate_5g = resolved_bo_5g

    st_final = build_student_module(pl_model, cfg).cuda().eval()
    st_final.load_state_dict(build_soup_sd(best_spec))
    torch.save(bf16_cpu(st_final.state_dict()), winner_pt)
    total_bytes = write_tgrnn02_binary(out_bin, cfg, base_payload["vocab_bytes_list"], base_payload["compact_merges"], st_final.export_numpy_weights())

    reader = NumpyTgrnn02ExactZReader(out_bin)
    assert reader.use_exact_log_z and reader.head_dim == cfg.head_dim and reader.arch_flags == cfg.arch_flags
    pl_dq = {"tok_emb": torch.from_numpy(reader.tok_emb.copy()), "layers": [{k: torch.from_numpy(v.copy()) for k, v in l.items()} for l in reader.layers], "final_norm_w": torch.from_numpy(reader.final_norm_w.copy()), "snlm_w_z": torch.from_numpy(reader.snlm_w_z.copy()), "snlm_b_z": float(reader.snlm_b_z)}
    st_dq, max_diff = build_student_module(pl_dq, cfg).cuda().eval(), 0.0
    with torch.inference_mode():
        for hist, cand in [("", "盛了一碗米饭"), ("", "成了一碗米饭"), ("", "我们在 macOS 上用 Rust 开发虎码输入法"), ("上次聊过，", "锁粒度过粗")]:
            np_ll, np_eos = reader.score_candidate(hist, cand, include_eos=True)
            fseq, clen, hempty = bpe_tok.frame_sequence(hist, cand, max_seq_len=cfg.max_seq_len, include_eos=True)
            ids_t, amask = torch.tensor([fseq], dtype=torch.long, device="cuda"), torch.zeros((1, len(fseq) - 1), dtype=torch.bool, device="cuda")
            amask[0, clen - 1 :] = True
            rel = st_dq.exact_z_active_logprobs(ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=torch.float32)[0, clen - 1 :].cpu().numpy()
            pt_eos, core = float(rel[-1]), rel[:-1]
            pt_ll = float((cfg.bos_first_tok_scale if hempty else 1.0) * core[0] + np.sum(core[1:]) + pt_eos) if len(core) >= 1 else pt_eos
            max_diff = max(max_diff, abs(np_ll - pt_ll), abs(np_eos - pt_eos))
    assert max_diff < 1e-3, f"Exact-Z parity drift too large: {max_diff}"
    del st_dq, st_final, reader
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": tag, "format": "TGRNN02", "arch_flags": cfg.arch_flags, "explicit_head_dim": cfg.head_dim,
        "tgrnn_bytes": total_bytes, "winner": best_name, "winner_ckpt": str(winner_pt), "soup_candidates": soup_table,
        "numpy_pytorch_exact_z_max_abs_diff": max_diff, "dev_3g_std": win_entry["dev_3g_std"],
        "dev_5g_std": win_entry["dev_5g_std"], "dev_5g_2code": win_entry["dev_5g_2code"], "config": cfg.__dict__,
    }
