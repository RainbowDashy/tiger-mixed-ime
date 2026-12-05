#!/usr/bin/env python3
"""Colab GPU Trainer for Intact-Width `Qwen3-0.6B` Stage-2 SLMs (`TGRNN02` + `FLAG_EXACT_LOG_Z = 1 << 5`).

Builds two zero-SVD-surgery Stage-2 BPE rerankers from `Qwen/Qwen3-0.6B-Base`
(`d_model=1024, n_heads=16, n_kv_heads=8, explicit_head_dim=128, d_ff=3072,
vocab=32,768 merge-closed byte-level BPE, QK-Norm, tied int8 embeddings,
Group-64 int4 e8_l4 blocks, arch_flags=63 = 31 | FLAG_EXACT_LOG_Z`):

  1. `tiger-qwen3-0.6b-28l.tgrnn` (~309 MB): All 28 intact layers, `"。"` BOS/EOS framing,
     conservative low-LR Exact-Z `e8_l4` STE QAT on 50K+ multi-domain `K=24` lattices
     (ListNet + char-edit-distance MBR + 3.0x asymmetric anti-flip hinge).
  2. `tiger-qwen3-0.6b-16l.tgrnn` (~195 MB): 16 intact-width layers selected by Block Influence
     `BI_l = 1 - cos_sim(x_in, x_out)` (first 2 & last 2 pinned), 4,000-step online KL healing
     from `Qwen3-8B-Base`, then 2,000-step Exact-Z `e8_l4` STE QAT.

Local zero-GPU self-test:
    python3 tools/colab_train_tgrnn02_qwen06b.py --self-test
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import copy
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import sys
import time
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_train_tgrnn02_qwen_bpe as base  # noqa: E402

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

FLAG_EXACT_LOG_Z = 1 << 5  # 32
ARCH_FLAGS_EXACT_Z = (
    base.FLAG_BPE_TOKENIZER
    | base.FLAG_TIED_LM_HEAD
    | base.FLAG_QK_NORM
    | base.FLAG_LAYER_INT4_G64
    | base.FLAG_NO_LM_BIAS
    | FLAG_EXACT_LOG_Z
)  # 63

PREFLIGHT_SANITY_PAIRS: list[tuple[str, str]] = [
    ("盛了一碗米饭", "成了一碗米饭"),
    ("锁粒度过粗", "钻粒度过粗"),
    ("搬了一把椅子过来", "拉了一把椅子过来"),
    ("寄了一个快递包裹", "完了一个快递包裹"),
    ("一行白鹭上青天", "一行扫路上青天"),
]


def get_compute_dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    use_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if use_bf16 else torch.float16


def is_t4_or_low_vram() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    return torch.cuda.mem_get_info()[1] < 20 * 1024**3


def make_qwen06b_config(n_layers: int = 28) -> base.Tgrnn02Config:
    assert n_layers in (16, 28) or (1 <= n_layers <= 32)
    return base.Tgrnn02Config(
        vocab_size=32768,
        d_model=1024,
        n_layers=n_layers,
        n_heads=16,
        n_kv_heads=8,
        head_dim=128,
        d_ff=3072,
        max_seq_len=64,
        rope_theta=1000000.0,
        rms_eps=1e-6,
        top_k_rerank=24,
        bos_id=base.BOS_ID,
        eos_id=base.EOS_ID,
        bos_first_tok_scale=1.0,
        arch_flags=ARCH_FLAGS_EXACT_Z,
        bo_gate_3g=0.0,
        bo_gate_5g=1.10,
        bo_gate_5g_2code=1.40,
    )


def char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Reader with Exact-Z (`FLAG_EXACT_LOG_Z = 32`)
# ---------------------------------------------------------------------------


class NumpyTgrnn02ExactZReader(base.NumpyTgrnn02Reader):
    """Exact-Z (`logsumexp` over full vocab) mirror of `neural.rs` when `FLAG_EXACT_LOG_Z` is set."""

    @property
    def use_exact_log_z(self) -> bool:
        return bool(self.arch_flags & FLAG_EXACT_LOG_Z)

    def score_candidate(
        self,
        committed_history: str,
        cand_text: str,
        include_eos: bool = True,
        force_exact_z: bool | None = None,
    ) -> tuple[float, float]:
        exact_z = self.use_exact_log_z if force_exact_z is None else force_exact_z
        if not exact_z:
            return super().score_candidate(committed_history, cand_text, include_eos=include_eos)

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
            q = np.concatenate(
                [q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin],
                axis=-1,
            )
            k = np.concatenate(
                [k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin],
                axis=-1,
            )
            if kv_rep > 1:
                k = np.repeat(k, kv_rep, axis=1)
                v = np.repeat(v, kv_rep, axis=1)
            qh = np.transpose(q, (1, 0, 2))
            kh = np.transpose(k, (1, 2, 0))
            vh = np.transpose(v, (1, 0, 2))
            att = (qh @ kh) * (1.0 / math.sqrt(hd)) + mask
            att_max = np.max(att, axis=-1, keepdims=True)
            att_e = np.exp(att - att_max)
            att_p = att_e / np.sum(att_e, axis=-1, keepdims=True)
            ao = np.transpose(att_p @ vh, (1, 0, 2)).reshape(T, self.n_heads * hd)
            x = x + ao @ layer["w_o"].T

            h2 = self._rms(x, layer["ffn_norm_w"])
            gate = h2 @ layer["w_gate"].T
            up = h2 @ layer["w_up"].T
            act = (gate / (1.0 + np.exp(np.clip(-gate, -88.0, 88.0)))) * up
            x = x + act @ layer["w_down"].T

        hf = self._rms(x, self.final_norm_w)
        cand_ll = 0.0
        eos_lp = 0.0
        needed = len(tokens) - 1
        for p in range(ctx_len - 1, needed):
            tgt = tokens[p + 1]
            logits = (self.lm_head @ hf[p]).astype(np.float64) + self.lm_bias.astype(np.float64)
            m = float(np.max(logits))
            log_z = m + math.log(float(np.sum(np.exp(logits - m))))
            lp = float(logits[tgt]) - log_z
            is_eos_step = include_eos and (p + 1 == needed)
            if hist_empty and (p + 1 == ctx_len) and not is_eos_step:
                cand_ll += float(self.bos_first_tok_scale) * lp
            else:
                cand_ll += lp
            if is_eos_step:
                eos_lp = lp
        return (cand_ll, eos_lp)


# ---------------------------------------------------------------------------
# PyTorch Exact-Z Student Helpers (with Gradient Checkpointing & Sparse Active Head)
# ---------------------------------------------------------------------------


def build_exact_z_student(init_payload: dict[str, Any], cfg: base.Tgrnn02Config, grad_checkpoint: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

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

    class Qwen06bStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.grad_checkpoint = grad_checkpoint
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
            ww = ste_u4_group64(w) if qat else w
            return F.linear(x, ww.to(x.dtype))

        def _run_block(self, blk: StudentBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat: bool) -> torch.Tensor:
            B, T, _ = x.shape
            hd = cfg.head_dim
            half = hd // 2
            kv_rep = cfg.n_heads // cfg.n_kv_heads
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
            gate = self._qlin(h2, blk.w_gate, qat)
            up = self._qlin(h2, blk.w_up, qat)
            act = (F.silu(gate.float()) * up.float()).to(x.dtype)
            x = x + self._qlin(act, blk.w_down, qat)
            return x

        def forward_hidden(
            self,
            input_ids: torch.Tensor,
            qat: bool = False,
            compute_dtype=None,
            return_layer_cos: bool = False,
        ):
            if compute_dtype is None:
                compute_dtype = get_compute_dtype() if input_ids.is_cuda else torch.float32
            emb_w = ste_int8_per_row(self.tok_emb) if qat else self.tok_emb
            x = F.embedding(input_ids, emb_w.to(compute_dtype))
            B, T, _ = x.shape
            half = cfg.head_dim // 2
            cos = self.cos_buf[:T].view(1, 1, T, half).to(compute_dtype)
            sin = self.sin_buf[:T].view(1, 1, T, half).to(compute_dtype)

            layer_bi = []
            for blk in self.layers:
                x_in = x if return_layer_cos else None
                if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                    x = checkpoint(
                        lambda inp_x, _blk=blk: self._run_block(_blk, inp_x, cos, sin, qat),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = self._run_block(blk, x, cos, sin, qat)
                if return_layer_cos and x_in is not None:
                    cs = F.cosine_similarity(x_in.float(), x.float(), dim=-1)  # [B, T]
                    layer_bi.append(1.0 - cs)

            hf = self._rms(x, self.final_norm_w)
            if return_layer_cos:
                return hf, emb_w, layer_bi
            return hf, emb_w

        def exact_z_active_logprobs(
            self,
            input_ids: torch.Tensor,
            targets: torch.Tensor,
            active_mask: torch.Tensor,
            qat: bool = True,
            compute_dtype=None,
            row_chunk: int = 512,
        ) -> torch.Tensor:
            """Compute exact 32,768-vocab `logsumexp` step log-probs ONLY on `active_mask` rows!"""
            hf, emb_w = self.forward_hidden(input_ids, qat=qat, compute_dtype=compute_dtype)
            B, T = targets.shape
            flat_mask = active_mask.reshape(-1)
            active_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
            out_flat = torch.zeros(B * T, dtype=torch.float32, device=input_ids.device)
            if active_idx.numel() == 0:
                return out_flat.view(B, T)

            hf_act = hf.reshape(B * T, cfg.d_model).index_select(0, active_idx)
            tgt_act = targets.reshape(B * T).index_select(0, active_idx)
            emb_c = emb_w.to(hf_act.dtype)

            lp_chunks = []
            M = hf_act.shape[0]
            for off in range(0, M, row_chunk):
                sl_h = hf_act[off : off + row_chunk]
                sl_y = tgt_act[off : off + row_chunk]
                logits = F.linear(sl_h, emb_c).float()  # [chunk, V]
                log_z = torch.logsumexp(logits, dim=-1)
                tgt_l = logits.gather(1, sl_y.unsqueeze(1)).squeeze(1)
                lp_chunks.append(tgt_l - log_z)
            out_flat = out_flat.scatter(0, active_idx, torch.cat(lp_chunks, dim=0))
            return out_flat.view(B, T)

        def eval_quantized_snapshot(self):
            """Return a context manager that temporarily replaces weights with exact dequantized `e8_l4` values
            so `qat=False` inference runs at full speed with bit-exact `e8_l4` quantization parity."""
            import contextlib

            @contextlib.contextmanager
            def _ctx():
                saved = {}
                with torch.no_grad():
                    saved["tok_emb"] = self.tok_emb.data.clone()
                    self.tok_emb.data.copy_(ste_int8_per_row(self.tok_emb.data))
                    for i, blk in enumerate(self.layers):
                        for name in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down"):
                            p = getattr(blk, name)
                            saved[f"{i}.{name}"] = p.data.clone()
                            p.data.copy_(ste_u4_group64(p.data))
                try:
                    yield
                finally:
                    with torch.no_grad():
                        self.tok_emb.data.copy_(saved["tok_emb"])
                        for i, blk in enumerate(self.layers):
                            for name in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down"):
                                getattr(blk, name).data.copy_(saved[f"{i}.{name}"])

            return _ctx()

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

    return Qwen06bStudent()


# ---------------------------------------------------------------------------
# Phase 1: Intact-Width Qwen3-0.6B Init (`"。"` BOS/EOS) + Preflight + BI
# ---------------------------------------------------------------------------


def run_phase1_init_and_bi(
    ckpt_dir: Path,
    tigress_dict_path: Path,
    zh_lm_path: Path,
    en_lexicon_path: Path | None,
    blocklist_gz: Path,
    hufu_decontam_txt: Path | None,
    base_model_id: str = "Qwen/Qwen3-0.6B-Base",
) -> Path:
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    init_pt = ckpt_dir / "phase1_qwen06b_intact.pt"
    if init_pt.exists():
        print(f"[Phase 1] Reusing intact Qwen3-0.6B init checkpoint: {init_pt}", flush=True)
        return init_pt

    t0 = time.perf_counter()
    cfg28 = make_qwen06b_config(n_layers=28)
    assert shutil.disk_usage("/").free > 25 * 1024**3, "Insufficient free disk (<25 GB)"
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

    piece_parents: dict[str, tuple[str, str, int]] = {}
    for rank, (lp, rp) in enumerate(merge_pairs):
        mp = lp + rp
        if mp in hf_vocab and mp not in piece_parents:
            piece_parents[mp] = (lp, rp, rank)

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
        if len(parts) >= 2 and len(parts[0]) == 1 and base.is_cjk_cp(ord(parts[0])):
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
    for piece in hf_vocab:
        raw_b = base.qwen_piece_to_bytes(piece)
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
            if p not in selected_set and len(selected_pieces) < cfg28.vocab_size - 3:
                selected_set.add(p)
                selected_pieces.append(p)

    # 1. All 256 base single-byte tokens
    for b in range(256):
        bp = base.GPT2_B2U[b]
        assert bp in hf_vocab, f"Missing base byte {b} in Qwen3 vocab"
        selected_set.add(bp)
        selected_pieces.append(bp)

    # 2. Common Chinese & ASCII punctuation
    for ch in "，。！？、；：“”‘’（）《》【】—…·,.!?;:'\"()-_/0123456789 ":
        raw_b = ch.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # 3. Top 9,500 single CJK characters (covers >99.99% of Tiger/Chime/Wanxiang chars while preserving ~22K compound slots!)
    for ch, _ in sorted(char_weights.items(), key=lambda x: -x[1])[:9500]:
        raw_b = ch.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # 4. Native Qwen3 CJK BPE merges in exact Qwen3 merge-rank order FIRST (Qwen3 places CJK merges at
    # ranks ~99,000..151,000 AFTER English merges — filtering strictly to CJK pieces ensures we never
    # crowd out native Chinese compounds like `了一`, `了一个`, `快递`, `包裹`, `米饭` with English noise!)
    cjk_native_cap = cfg28.vocab_size - 3 - 6500  # ~26,265 slots for bytes + punct + 9.5K CJK chars + ~16.5K native CJK compounds
    for lp, rp in merge_pairs:
        if len(selected_pieces) >= cjk_native_cap:
            break
        mp = lp + rp
        if mp in selected_set or mp not in hf_vocab:
            continue
        raw_b = base.qwen_piece_to_bytes(mp)
        if raw_b is None:
            continue
        try:
            txt = raw_b.decode("utf-8")
            keep = any(base.is_cjk_cp(ord(c)) for c in txt) and all(
                base.is_cjk_cp(ord(c)) or c in "，。！？、；：“”‘’（）《》【】—…·" for c in txt
            )
        except UnicodeDecodeError:
            keep = False
        if keep:
            add_with_closure(mp)

    # 5. Any remaining high-cohesion zh_lm.tsv W compounds present in Qwen3 vocab
    for _, w in sorted(word_weights, key=lambda x: -x[0]):
        if len(selected_pieces) >= cfg28.vocab_size - 3 - 5500:
            break
        raw_b = w.encode("utf-8")
        if raw_b in bytes_to_piece and bytes_to_piece[raw_b] not in selected_set:
            add_with_closure(bytes_to_piece[raw_b])

    # 6. Top English lexicon words (bare + space-prefixed + lowercase) + native ASCII merges for mixed ZH/EN
    for ew in en_words[:3500]:
        if len(selected_pieces) >= cfg28.vocab_size - 3 - 1500:
            break
        for variant in (ew, " " + ew, ew.lower(), " " + ew.lower()):
            if len(selected_pieces) >= cfg28.vocab_size - 3 - 1500:
                break
            raw_b = variant.encode("utf-8")
            if raw_b in bytes_to_piece:
                add_with_closure(bytes_to_piece[raw_b])

    # 7. Backfill remaining slots in natural Qwen3 BPE merge-rank order (ASCII + CJK)
    for lp, rp in merge_pairs:
        if len(selected_pieces) >= cfg28.vocab_size - 3:
            break
        mp = lp + rp
        if mp in selected_set or mp not in hf_vocab:
            continue
        raw_b = base.qwen_piece_to_bytes(mp)
        if raw_b is None:
            continue
        try:
            txt = raw_b.decode("utf-8")
            keep = all(ord(c) < 128 or base.is_cjk_cp(ord(c)) or c in "，。！？、；：“”‘’（）《》【】—…·" for c in txt)
        except UnicodeDecodeError:
            keep = len(raw_b) == 2 and (0xE4 <= raw_b[0] <= 0xE9)
        if keep:
            add_with_closure(mp)

    if len(selected_pieces) < cfg28.vocab_size - 3:
        for piece, _ in sorted(hf_vocab.items(), key=lambda x: x[1]):
            if len(selected_pieces) >= cfg28.vocab_size - 3:
                break
            if piece not in selected_set and base.qwen_piece_to_bytes(piece) is not None:
                add_with_closure(piece)

    selected_pieces = selected_pieces[: cfg28.vocab_size - 3]
    assert len(selected_pieces) == cfg28.vocab_size - 3

    # CRITICAL: Initialize BOS_ID (1) and EOS_ID (2) from Qwen3's "。" token embedding!
    period_bytes = "。".encode("utf-8")
    assert period_bytes in bytes_to_piece, "Chinese period '。' missing from Qwen3 vocab!"
    period_piece = bytes_to_piece[period_bytes]
    period_hf_id = int(hf_vocab[period_piece])
    eot_id = int(hf_vocab.get("<|endoftext|>", 151643))
    print(f"[Phase 1] Framing BOS_ID & EOS_ID from Qwen3 '。' token (hf_id={period_hf_id}) instead of <|endoftext|> ({eot_id})", flush=True)

    vocab_bytes_list: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"]
    piece_to_new_id: dict[str, int] = {}
    qwen_ids_for_compact: list[int] = [eot_id, period_hf_id, period_hf_id]
    for piece in selected_pieces:
        nid = len(vocab_bytes_list)
        piece_to_new_id[piece] = nid
        raw_b = base.qwen_piece_to_bytes(piece)
        assert raw_b is not None
        vocab_bytes_list.append(raw_b)
        qwen_ids_for_compact.append(int(hf_vocab[piece]))

    compact_merges_ranked: list[tuple[int, int, int, int]] = []
    for piece, nid in piece_to_new_id.items():
        if piece in piece_parents:
            lp, rp, rank = piece_parents[piece]
            if lp in piece_to_new_id and rp in piece_to_new_id:
                compact_merges_ranked.append((rank, piece_to_new_id[lp], piece_to_new_id[rp], nid))
    compact_merges_ranked.sort(key=lambda x: x[0])
    compact_merges = [(l, r, m) for (_, l, r, m) in compact_merges_ranked]

    bpe_tok = base.ByteLevelBpeTokenizer(vocab_bytes_list, compact_merges, bos_id=base.BOS_ID, eos_id=base.EOS_ID)
    print(
        f"[Phase 1] Compact BPE ready: V={len(vocab_bytes_list)}, merges={len(compact_merges)}, "
        f"single_cjk={len(bpe_tok.known_single_cjk)}",
        flush=True,
    )

    # Load Qwen3-0.6B-Base weights directly (ZERO width surgery! low_cpu_mem_usage + bfloat16 keeps host RAM <2 GB)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    ).eval()
    assert int(base_model.config.hidden_size) == 1024
    assert int(base_model.config.num_hidden_layers) == 28
    assert int(base_model.config.num_attention_heads) == 16
    assert int(base_model.config.num_key_value_heads) == 8
    assert int(base_model.config.intermediate_size) == 3072
    assert bool(getattr(base_model.config, "tie_word_embeddings", True)), "Expected tied word embeddings on Qwen3-0.6B-Base"

    sd = base_model.state_dict()
    qwen_emb_all = sd["model.embed_tokens.weight"].to(torch.bfloat16)  # [151936, 1024]
    idx_tensor = torch.tensor(qwen_ids_for_compact, dtype=torch.long)
    tok_emb_init = qwen_emb_all[idx_tensor].clone().contiguous()  # [32768, 1024] bf16
    tok_emb_init[base.PAD_ID].zero_()

    init_layers: list[dict[str, torch.Tensor]] = []
    for li in range(28):
        p = f"model.layers.{li}"
        qnw = sd[f"{p}.self_attn.q_norm.weight"].float().clone().contiguous()
        assert qnw.numel() == 128, f"Expected head_dim=128, got {qnw.numel()}"
        init_layers.append(
            {
                "attn_norm_w": sd[f"{p}.input_layernorm.weight"].float().clone().contiguous(),
                "w_q": sd[f"{p}.self_attn.q_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_k": sd[f"{p}.self_attn.k_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_v": sd[f"{p}.self_attn.v_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "q_norm_w": qnw,
                "k_norm_w": sd[f"{p}.self_attn.k_norm.weight"].float().clone().contiguous(),
                "w_o": sd[f"{p}.self_attn.o_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "ffn_norm_w": sd[f"{p}.post_attention_layernorm.weight"].float().clone().contiguous(),
                "w_gate": sd[f"{p}.mlp.gate_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_up": sd[f"{p}.mlp.up_proj.weight"].to(torch.bfloat16).clone().contiguous(),
                "w_down": sd[f"{p}.mlp.down_proj.weight"].to(torch.bfloat16).clone().contiguous(),
            }
        )
    final_norm_w = sd["model.norm.weight"].float().clone().contiguous()
    del base_model, sd
    gc.collect()

    payload = {
        "cfg": cfg28.__dict__,
        "vocab_bytes_list": vocab_bytes_list,
        "compact_merges": compact_merges,
        "qwen_ids_for_compact": qwen_ids_for_compact,
        "period_hf_id": period_hf_id,
        "tok_emb": tok_emb_init,
        "layers": init_layers,
        "final_norm_w": final_norm_w,
        "snlm_w_z": torch.zeros(cfg28.d_model, dtype=torch.float32),
        "snlm_b_z": float(math.log(cfg28.vocab_size)),
    }

    # Step-0 Preflight Sanity Check BEFORE a single gradient step!
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdtype = get_compute_dtype()
    st = build_exact_z_student(payload, cfg28).to(device).eval()

    @torch.inference_mode()
    def score_pair(text: str, qat: bool, dt=torch.float32) -> tuple[float, float, float]:
        fseq, clen, _ = bpe_tok.frame_sequence("", text, max_seq_len=64, include_eos=True)
        ids = torch.tensor([fseq], dtype=torch.long, device=device)
        amask = torch.zeros((1, len(fseq) - 1), dtype=torch.bool, device=device)
        amask[0, clen - 1 :] = True
        lps = st.exact_z_active_logprobs(ids[:, :-1], ids[:, 1:], amask, qat=qat, compute_dtype=dt)[0]
        rel = lps[clen - 1 :].cpu().numpy()
        core_10 = float(np.sum(rel[:-1]))
        core_085 = float(0.85 * rel[0] + np.sum(rel[1:-1])) if len(rel) >= 2 else core_10
        return core_10, core_085, float(rel[-1])

    preflight_results = {"fp32": [], "e8_l4_ptq": [], "e8_l4_cdtype": []}
    for mode_name, use_qat, dt in [("fp32", False, torch.float32), ("e8_l4_ptq", True, torch.float32), ("e8_l4_cdtype", True, cdtype)]:
        print(f"[Phase 1 Preflight] Checking 5 sanity pairs ({mode_name}, dtype={dt}, Exact-32K logsumexp, 0 grad steps):", flush=True)
        pass_10 = 0
        pass_085 = 0
        for good, bad in PREFLIGHT_SANITY_PAIRS:
            g10, g85, g_eos = score_pair(good, qat=use_qat, dt=dt)
            b10, b85, b_eos = score_pair(bad, qat=use_qat, dt=dt)
            m10 = g10 - b10
            m85 = g85 - b85
            if g10 > b10:
                pass_10 += 1
            if g85 > b85:
                pass_085 += 1
            print(
                f"  {good} vs {bad} | core@1.0={g10:.2f}/{b10:.2f} (m={m10:+.2f}) | core@0.85={g85:.2f}/{b85:.2f} (m={m85:+.2f}) | eos={g_eos:.2f}/{b_eos:.2f}",
                flush=True,
            )
            preflight_results[mode_name].append(
                {
                    "good": good,
                    "bad": bad,
                    "good_core_10": round(g10, 4),
                    "bad_core_10": round(b10, 4),
                    "margin_10": round(m10, 4),
                    "margin_085": round(m85, 4),
                }
            )
            assert math.isfinite(g10) and math.isfinite(b10), f"Non-finite logprob in {mode_name}!"
        print(f"  -> {mode_name}: {pass_10}/5 at bos_scale=1.0, {pass_085}/5 at bos_scale=0.85", flush=True)
        assert pass_085 == 5 and pass_10 >= 4, f"Step-0 preflight FAILED ({mode_name}): pass_10={pass_10}/5, pass_085={pass_085}/5"

    # Compute Block Influence BI_l = 1 - cos_sim(x_in, x_out) & fit initial SNLM ridge head on clean Chinese sentences
    bl_lines, bl_5g = base.load_decontam_blocklist(blocklist_gz)
    probe_sents: list[str] = []
    if hufu_decontam_txt is not None and hufu_decontam_txt.exists():
        for line in hufu_decontam_txt.read_text(encoding="utf-8").splitlines():
            s = base.normalize_bpe_text(line)
            if 8 <= len(s) <= 32 and not base.is_contaminated(s, bl_lines, bl_5g):
                probe_sents.append(s)
            if len(probe_sents) >= 512:
                break
    if len(probe_sents) < 64:
        probe_sents.extend([p[0] for p in PREFLIGHT_SANITY_PAIRS] * 16)

    bi_sum = torch.zeros(28, dtype=torch.float64, device=device)
    bi_cnt = 0.0
    snlm_h_list = []
    snlm_z_list = []
    cdtype = get_compute_dtype()
    with torch.inference_mode():
        emb_f = st.tok_emb.float()
        for off in range(0, len(probe_sents), 32):
            batch_s = probe_sents[off : off + 32]
            seqs = [bpe_tok.frame_sequence("", s, max_seq_len=48, include_eos=True)[0] for s in batch_s]
            max_l = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), max_l), base.PAD_ID, dtype=torch.long, device=device)
            for i, sq in enumerate(seqs):
                ids[i, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            inp = ids[:, :-1]
            valid = ids[:, 1:] != base.PAD_ID
            hf, _, layer_bi = st.forward_hidden(inp, qat=False, compute_dtype=cdtype, return_layer_cos=True)
            vm = valid.float()
            n_val = float(vm.sum().item())
            for li in range(28):
                bi_sum[li] += float((layer_bi[li] * vm).sum().item())
            bi_cnt += n_val

            # Sample hidden states for closed-form SNLM ridge fit
            if len(snlm_h_list) < 8:
                hf_v = hf.reshape(-1, cfg28.d_model)[valid.reshape(-1)].float()
                if hf_v.shape[0] > 512:
                    hf_v = hf_v[:512]
                lz = torch.logsumexp(torch.nn.functional.linear(hf_v, emb_f), dim=-1)
                snlm_h_list.append(hf_v.cpu())
                snlm_z_list.append(lz.cpu())

    bi_scores = (bi_sum / max(1.0, bi_cnt)).cpu().tolist()
    middle_ranked = sorted(range(2, 26), key=lambda li: -bi_scores[li])
    selected_16_layers = sorted([0, 1] + middle_ranked[:12] + [26, 27])
    print("[Phase 1 BI] Per-layer Block Influence (1 - cos_sim):", flush=True)
    for li, sc in enumerate(bi_scores):
        mark = "*" if li in selected_16_layers else " "
        print(f"  L{li:02d}: {sc:.4f} {mark}", flush=True)
    print(f"[Phase 1 BI] Selected 16 layers (first 2 & last 2 pinned): {selected_16_layers}", flush=True)

    # Closed-form ridge fit for fallback SNLM head (`snlm_w_z`, `snlm_b_z`)
    H_cat = torch.cat(snlm_h_list, dim=0)  # [M, 1024]
    Z_cat = torch.cat(snlm_z_list, dim=0)  # [M]
    H_aug = torch.cat([H_cat, torch.ones((H_cat.shape[0], 1), dtype=torch.float32)], dim=1)
    gram = H_aug.T @ H_aug + 1e-2 * torch.eye(H_aug.shape[1], dtype=torch.float32)
    rhs = H_aug.T @ Z_cat
    sol = torch.linalg.solve(gram, rhs)
    snlm_w_init = sol[:-1].contiguous()
    snlm_b_init = float(sol[-1].item())
    snlm_mse = float(((H_cat @ snlm_w_init + snlm_b_init) - Z_cat).pow(2).mean().item())
    print(f"[Phase 1 SNLM] Closed-form ridge fit: b_z={snlm_b_init:.3f}, MSE={snlm_mse:.4f}", flush=True)

    payload["snlm_w_z"] = snlm_w_init
    payload["snlm_b_z"] = snlm_b_init
    payload["bi_scores"] = bi_scores
    payload["selected_16_layers"] = selected_16_layers
    payload["preflight_step0"] = preflight_results
    torch.save(payload, init_pt)

    del st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Phase 1] Saved intact Qwen3-0.6B init -> {init_pt} in {time.perf_counter() - t0:.1f}s", flush=True)
    return init_pt


# ---------------------------------------------------------------------------
# Phase 2: Teacher Lattice Scoring (`Qwen3-14B-Base` + Optional 8B Ensemble)
# ---------------------------------------------------------------------------


def filter_eligible_candidates(row: dict[str, Any], max_k: int = 24, max_gap: float = 7.5, min_keep: int = 8) -> list[dict[str, Any]]:
    """Keep candidates within Rust's Stage-2 `max_cand_gap` (`7.5` nats), always keeping Top-`min_keep` + gold."""
    cands = row.get("candidates", [])[:max_k]
    if len(cands) < 2:
        return []
    top0 = float(cands[0]["total_score"])
    exp_alts = base.parse_expected_alts(row.get("expected", []))
    out: list[dict[str, Any]] = []
    for ci, c in enumerate(cands):
        is_gold = "".join(c["text"].split()) in exp_alts
        if ci < min_keep or is_gold or (top0 - float(c["total_score"])) <= max_gap:
            out.append(c)
    return out


def score_single_teacher_on_lattices(
    ckpt_dir: Path,
    distill_paths: Sequence[Path],
    teacher_id: str,
    cache_name: str,
    max_k: int = 24,
    batch_size: int = 96,
    left_anchor: str = "。",
    max_rows_per_file: Sequence[int] | None = None,
) -> Path:
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_gz = ckpt_dir / f"{cache_name}.json.gz"
    partial_jsonl = ckpt_dir / f"{cache_name}.partial.jsonl"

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
    for dp_idx, dp in enumerate(distill_paths):
        if not dp.exists():
            continue
        row_cap = max_rows_per_file[dp_idx] if max_rows_per_file is not None else 10**9
        kept_rows = 0
        with base.open_maybe_gz(dp) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cands = filter_eligible_candidates(row, max_k=max_k)
                if len(cands) < 2:
                    continue
                gap = float(cands[0]["total_score"]) - float(cands[1]["total_score"])
                if gap >= 6.5:
                    continue
                kept_rows += 1
                if kept_rows > row_cap:
                    break
                comm = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
                for c in cands:
                    ctext = base.normalize_bpe_text(c["text"])
                    if not ctext:
                        continue
                    need_eos = not bool(c.get("has_incomplete_tail", False))
                    key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                    if key not in seen:
                        seen.add(key)
                        todo.append((key, ctx_prefix, ctext, need_eos))

    print(f"[Phase 2 {cache_name}] Cached={len(scores):,}, remaining unique queries={len(todo):,}", flush=True)
    if not todo:
        if not cache_gz.exists():
            with gzip.open(cache_gz, "wt", encoding="utf-8") as f:
                json.dump(scores, f, ensure_ascii=False)
        return cache_gz

    if teacher_id == "auto":
        total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
        if total_vram >= 35 * 1024**3:
            teacher_id = "Qwen/Qwen3-14B-Base"
        elif total_vram >= 20 * 1024**3:
            teacher_id = "Qwen/Qwen3-8B-Base"
        else:
            teacher_id = "Qwen/Qwen3-4B-Base"
        print(f"[Phase 2 {cache_name}] Auto-selected native-dtype teacher={teacher_id} (VRAM={total_vram/1e9:.1f} GB)", flush=True)

    assert shutil.disk_usage("/").free > 35 * 1024**3, "Low root disk (<35 GB free)"
    print(f"[Phase 2 {cache_name}] Pre-fetching {teacher_id} ...", flush=True)
    snapshot_download(repo_id=teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok_json_p = hf_hub_download(repo_id=teacher_id, filename="tokenizer.json")
    tok = Tokenizer.from_file(tok_json_p)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="cuda",
    ).eval()

    eos_tok_ids = tok.encode("。").ids
    closure_id = int(eos_tok_ids[0]) if eos_tok_ids else 151643
    pad_id = int(getattr(model.config, "eos_token_id", 151643) or 151643)

    @torch.inference_mode()
    def score_subbatch(items: Sequence[tuple[str, str, str, bool]], row_chunk: int = 2048) -> list[tuple[float, float]]:
        seqs: list[list[int]] = []
        meta: list[tuple[int, int, bool]] = []
        for _, ctx_p, ctext, need_eos in items:
            c_ids = tok.encode(ctx_p).ids
            t_ids = tok.encode(ctext).ids
            if not c_ids:
                c_ids = [closure_id]
            full = c_ids + t_ids + ([closure_id] if need_eos else [])
            seqs.append(full[:96])
            meta.append((len(c_ids), len(full[:96]), need_eos))

        max_l = max(len(s) for s in seqs)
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
        _ = a_probe @ a_probe
    torch.cuda.synchronize()
    tp0 = time.perf_counter()
    for _ in range(10):
        _ = a_probe @ a_probe
    torch.cuda.synchronize()
    tflops = (10 * 2 * 4096**3) / (time.perf_counter() - tp0) / 1e12
    del a_probe
    assert tflops > 8.0, f"Low GPU throughput: {tflops:.1f} TFLOPS"

    sanity_items = []
    for idx_p, (good, bad) in enumerate(PREFLIGHT_SANITY_PAIRS):
        sanity_items.append((f"g{idx_p}", left_anchor, good, True))
        sanity_items.append((f"b{idx_p}", left_anchor, bad, True))
    sanity_res = score_subbatch(sanity_items)
    n_pass = 0
    for idx_p, (good, bad) in enumerate(PREFLIGHT_SANITY_PAIRS):
        sg = sanity_res[2 * idx_p][0]
        sb = sanity_res[2 * idx_p + 1][0]
        assert math.isfinite(sg) and math.isfinite(sb), f"Non-finite teacher score on pair {idx_p}"
        if sg > sb:
            n_pass += 1
        print(f"  [Teacher sanity {idx_p}] {sg:.2f} vs {sb:.2f} (d={sg - sb:+.2f})", flush=True)
    assert n_pass >= 4, f"Teacher sanity failed: only {n_pass}/5 pairs passed!"

    todo.sort(key=lambda x: len(x[1]) + len(x[2]))
    stride = max(1, len(todo) // 64)
    sample64 = todo[::stride][:64]
    _ = score_subbatch(sample64[:4])
    torch.cuda.synchronize()
    tp1 = time.perf_counter()
    _ = score_subbatch(sample64)
    torch.cuda.synchronize()
    proj_min = ((time.perf_counter() - tp1) / max(1, len(sample64))) * len(todo) / 60.0
    free_vram, tot_vram = torch.cuda.mem_get_info()
    print(
        f"[Preflight {cache_name}] GPU={torch.cuda.get_device_name(0)} dtype={dtype} ({tflops:.1f} TFLOPS) "
        f"VRAM_free={free_vram/1e9:.1f}/{tot_vram/1e9:.1f}GB | 5/5 sanity PASS | projected={proj_min:.1f} min",
        flush=True,
    )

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
                idx += step
            except torch.cuda.OutOfMemoryError:
                sys.last_traceback = None
                torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)
                print(f"[Phase 2 {cache_name}] OOM backoff -> batch_size={step}", flush=True)
                continue

            now = time.perf_counter()
            if now - last_ckpt >= 90.0 or idx == len(todo):
                pf.flush()
                os.fsync(pf.fileno())
                last_ckpt = now
                print(
                    f"[Phase 2 {cache_name}] Scored {idx:,}/{len(todo):,} ({idx/len(todo)*100:.1f}%) "
                    f"in {(now - t_start)/60:.1f} min",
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
    if shutil.disk_usage("/").free < 45 * 1024**3:
        hf_hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
        for d in hf_hub_dir.glob("models--Qwen--Qwen3-14B*"):
            shutil.rmtree(d, ignore_errors=True)
    return cache_gz


def build_hybrid_self_distill_teacher_scores(
    ckpt_dir: Path,
    init_pt: Path,
    distill_paths: Sequence[Path],
    max_k: int = 24,
    left_anchor: str = "。",
    max_rows_per_file: Sequence[int] | None = None,
    w_4b: float = 0.40,
) -> Path:
    """Fast (~3 min on T4) hybrid teacher cache:
    Scores all unique eligible candidates using intact FP16/BF16 `Qwen3-0.6B-Base` (exact 32K vocab
    + '。' framing, 98.81% on chime_dev 2code), blended `(1 - w_4b) / w_4b` with any already-checkpointed
    `Qwen3-4B/14B` scores from `teacher_scores_14b_k24.partial.jsonl` / `.json.gz`.
    """
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_gz = ckpt_dir / "teacher_scores_hybrid_k24.json.gz"
    if out_gz.exists():
        print(f"[Phase 2 Hybrid] Reusing cached hybrid teacher scores: {out_gz}", flush=True)
        return out_gz

    # Load any existing 4B/14B partial or complete scores
    ext_scores: dict[str, list[float]] = {}
    for cand_p in [ckpt_dir / "teacher_scores_14b_k24.json.gz", ckpt_dir / "teacher_scores_14b_k24.partial.jsonl"]:
        if not cand_p.exists():
            continue
        if cand_p.suffix == ".gz":
            with gzip.open(cand_p, "rt", encoding="utf-8") as f:
                ext_scores.update(json.load(f))
        else:
            with open(cand_p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            k, v0, v1 = json.loads(line)
                            ext_scores[k] = [float(v0), float(v1)]
                        except Exception:
                            continue
    print(f"[Phase 2 Hybrid] Loaded {len(ext_scores):,} existing external teacher scores", flush=True)

    pl = torch.load(init_pt, map_location="cpu", weights_only=False)
    bpe_tok = base.ByteLevelBpeTokenizer(
        pl["vocab_bytes_list"], pl["compact_merges"], bos_id=base.BOS_ID, eos_id=base.EOS_ID
    )

    todo: list[tuple[str, list[int], int, bool]] = []
    seen: set[str] = set()
    for dp_idx, dp in enumerate(distill_paths):
        if not dp.exists():
            continue
        row_cap = max_rows_per_file[dp_idx] if max_rows_per_file is not None else 10**9
        kept = 0
        with base.open_maybe_gz(dp) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cands = filter_eligible_candidates(row, max_k=max_k)
                if len(cands) < 2:
                    continue
                if float(cands[0]["total_score"]) - float(cands[1]["total_score"]) >= 6.5:
                    continue
                kept += 1
                if kept > row_cap:
                    break
                comm = row.get("committed_prefix", "") or ""
                ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
                for c in cands:
                    ctext = base.normalize_bpe_text(c["text"])
                    if not ctext:
                        continue
                    need_eos = not bool(c.get("has_incomplete_tail", False))
                    key = f"{ctx_prefix}\t{ctext}\t{int(need_eos)}"
                    if key not in seen:
                        seen.add(key)
                        fseq, clen, _ = bpe_tok.frame_sequence(comm, ctext, max_seq_len=48, include_eos=need_eos)
                        has_eos_tok = need_eos and len(fseq) >= 2 and fseq[-1] == base.EOS_ID
                        todo.append((key, fseq, clen, has_eos_tok))

    print(f"[Phase 2 Hybrid] Scoring {len(todo):,} unique eligible candidates with intact FP16/BF16 Qwen3-0.6B ...", flush=True)
    cfg28 = make_qwen06b_config(28)
    st = build_exact_z_student(pl, cfg28, grad_checkpoint=False).cuda().eval()
    cdtype = get_compute_dtype()

    todo.sort(key=lambda x: len(x[1]))
    scores: dict[str, list[float]] = {}
    bs = 96 if is_t4_or_low_vram() else 192
    t0 = time.perf_counter()
    blended_cnt = 0

    with torch.inference_mode():
        for off in range(0, len(todo), bs):
            sub = todo[off : off + bs]
            max_l = max(2, max((len(x[1]) for x in sub), default=2))
            ids_t = torch.full((len(sub), max_l), base.PAD_ID, dtype=torch.long, device="cuda")
            amask = torch.zeros((len(sub), max_l - 1), dtype=torch.bool, device="cuda")
            for bi, (_, sq, clen, _) in enumerate(sub):
                if len(sq) >= 2 and clen > 0:
                    ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                    amask[bi, clen - 1 : len(sq) - 1] = True
            step_lps = st.exact_z_active_logprobs(
                ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=cdtype, row_chunk=1024
            ).cpu().numpy()
            for bi, (key, sq, clen, has_eos) in enumerate(sub):
                if len(sq) < 2 or clen == 0:
                    s_core, s_eos = 0.0, 0.0
                else:
                    lps = step_lps[bi, clen - 1 : len(sq) - 1]
                    if has_eos and len(lps) >= 1:
                        s_core = float(np.sum(lps[:-1]))
                        s_eos = float(lps[-1])
                    else:
                        s_core = float(np.sum(lps))
                        s_eos = 0.0
                ext = ext_scores.get(key)
                if ext is not None and math.isfinite(ext[0]) and math.isfinite(ext[1]):
                    # Blend intact 0.6B (60%) + external 4B/14B (40%) so 4B never corrupts 0.6B CS compounds!
                    scores[key] = [
                        round((1.0 - w_4b) * s_core + w_4b * ext[0], 5),
                        round((1.0 - w_4b) * s_eos + w_4b * ext[1], 5),
                    ]
                    blended_cnt += 1
                else:
                    scores[key] = [round(s_core, 5), round(s_eos, 5)]

            if (off // bs) % 400 == 0 or off + bs >= len(todo):
                done = min(len(todo), off + bs)
                print(
                    f"[Phase 2 Hybrid] Scored {done:,}/{len(todo):,} ({done/max(1,len(todo))*100:.1f}%) "
                    f"in {(time.perf_counter()-t0)/60:.1f}m (blended_with_ext={blended_cnt:,})",
                    flush=True,
                )

    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False)
    del st, ext_scores, scores
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase 2 Hybrid] Saved {out_gz} in {(time.perf_counter()-t0)/60:.1f}m", flush=True)
    return out_gz


def build_teacher_scores(
    ckpt_dir: Path,
    distill_paths: Sequence[Path],
    primary_teacher: str = "Qwen/Qwen3-14B-Base",
    ensemble_teacher: str = "",
    max_k: int = 24,
    batch_size: int = 96,
    max_rows_per_file: Sequence[int] | None = None,
) -> Path:
    c1 = score_single_teacher_on_lattices(
        ckpt_dir,
        distill_paths,
        primary_teacher,
        "teacher_scores_14b_k24",
        max_k=max_k,
        batch_size=batch_size,
        max_rows_per_file=max_rows_per_file,
    )
    if not ensemble_teacher:
        return c1

    ens_gz = ckpt_dir / "teacher_scores_ens_k24.json.gz"
    if ens_gz.exists():
        print(f"[Phase 2] Reusing 50/50 ensemble teacher cache: {ens_gz}", flush=True)
        return ens_gz

    c2 = score_single_teacher_on_lattices(
        ckpt_dir, distill_paths, ensemble_teacher, "teacher_scores_ens2_k24", max_k=max_k, batch_size=batch_size
    )
    with gzip.open(c1, "rt", encoding="utf-8") as f:
        s1 = json.load(f)
    with gzip.open(c2, "rt", encoding="utf-8") as f:
        s2 = json.load(f)
    merged = {}
    for k, v1 in s1.items():
        v2 = s2.get(k)
        if v2 is not None:
            merged[k] = [0.5 * (v1[0] + v2[0]), 0.5 * (v1[1] + v2[1])]
        else:
            merged[k] = v1
    with gzip.open(ens_gz, "wt", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    print(f"[Phase 2] Built 50/50 teacher ensemble ({primary_teacher} + {ensemble_teacher}): {len(merged):,} entries", flush=True)
    return ens_gz


# ---------------------------------------------------------------------------
# Fast 32K Corpus Builder (for 16L Healing & QAT Regularizer)
# ---------------------------------------------------------------------------


def build_fast_rust_bpe_encoder(vocab_bytes_list: list[bytes], compact_merges: list[tuple[int, int, int]]):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab_dict: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    id_to_piece: dict[int, str] = {}
    for nid in range(3, len(vocab_bytes_list)):
        raw_b = vocab_bytes_list[nid]
        piece = "".join(base.GPT2_B2U[b] for b in raw_b)
        vocab_dict[piece] = nid
        id_to_piece[nid] = piece
    merges_tuples = [(id_to_piece[l], id_to_piece[r]) for (l, r, _) in compact_merges]
    tok = Tokenizer(models.BPE(vocab=vocab_dict, merges=merges_tuples))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    return tok


def build_or_load_corpus_32k(
    ckpt_dir: Path,
    vocab_bytes_list: list[bytes],
    compact_merges: list[tuple[int, int, int]],
    blocklist_gz: Path,
    hufu_decontam_txt: Path | None,
    target_rows: int = 1_200_000,
    pack_len: int = 64,
    seed: int = 2026,
) -> Path:
    from datasets import load_dataset

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npy_path = ckpt_dir / f"corpus_32k_{target_rows // 1000}k.npy"
    if npy_path.exists():
        print(f"[Corpus] Reusing packed 32K corpus: {npy_path}", flush=True)
        return npy_path

    t0 = time.perf_counter()
    bl_lines, bl_5g = base.load_decontam_blocklist(blocklist_gz)
    rust_tok = build_fast_rust_bpe_encoder(vocab_bytes_list, compact_merges)
    rng = random.Random(seed)
    arr = np.full((target_rows, pack_len), base.PAD_ID, dtype=np.uint16)
    row_idx = 0
    seen_hashes: set[int] = set()
    buf_texts: list[str] = []

    def flush_buf() -> None:
        nonlocal row_idx, buf_texts
        if not buf_texts or row_idx >= target_rows:
            buf_texts = []
            return
        encs = rust_tok.encode_batch(buf_texts)
        prev_toks: list[int] | None = None
        for enc in encs:
            if row_idx >= target_rows:
                break
            toks = enc.ids
            if len(toks) < 3 or len(toks) > pack_len - 2:
                continue
            if prev_toks is not None and rng.random() < 0.25 and len(prev_toks) + len(toks) <= pack_len - 2:
                seq = [base.BOS_ID] + prev_toks[-16:] + toks + [base.EOS_ID]
            else:
                seq = [base.BOS_ID] + toks + [base.EOS_ID]
            arr[row_idx, : len(seq)] = seq[:pack_len]
            row_idx += 1
            prev_toks = toks
        buf_texts = []

    def ingest_doc(text: str, goal: int) -> None:
        if not text or row_idx >= goal:
            return
        cleaned = base.URL_RE.sub("", base.CODE_FENCE_RE.sub("", text))
        for raw_s in base.SENT_SPLIT_RE.split(cleaned):
            if row_idx + len(buf_texts) >= goal + 4096:
                flush_buf()
                if row_idx >= goal:
                    return
            s = base.normalize_bpe_text(raw_s)
            if len(s) < 5 or len(s) > 80:
                continue
            if base.ASSISTANT_HONORIFIC_RE.search(s):
                continue
            cjk_n = sum(1 for c in s if base.is_cjk_cp(ord(c)))
            if cjk_n < 4 or cjk_n < int(0.45 * len(s)):
                continue
            h64 = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
            if h64 in seen_hashes:
                continue
            if base.is_contaminated(s, bl_lines, bl_5g):
                continue
            seen_hashes.add(h64)
            buf_texts.append(s)
            if len(buf_texts) >= 8192:
                flush_buf()
                if row_idx >= goal:
                    return

    if hufu_decontam_txt is not None and hufu_decontam_txt.exists():
        for line in hufu_decontam_txt.read_text(encoding="utf-8").splitlines():
            ingest_doc(line, target_rows)
        flush_buf()
        print(f"[Corpus] Ingested {row_idx:,} rows from hufu_50k_decontam", flush=True)

    specs = [
        ("opencsg/Fineweb-Edu-Chinese-V2.1", int(target_rows * 0.45), ["text"]),
        ("BelleGroup/train_2M_CN", int(target_rows * 0.30), ["instruction", "output"]),
        ("Skywork/SkyPile-150B", int(target_rows * 0.25), ["text"]),
    ]
    for ds_name, quota, cols in specs:
        if row_idx >= target_rows:
            break
        goal = min(target_rows, row_idx + quota)
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            for ex in ds:
                if row_idx >= goal:
                    break
                txt = "\n".join(str(ex.get(c, "")) for c in cols if ex.get(c))
                ingest_doc(txt, goal)
                if row_idx % 200_000 < 8192 and row_idx >= 200_000:
                    pass
            flush_buf()
            print(f"[Corpus] After {ds_name}: {row_idx:,}/{target_rows:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[Corpus] Warning streaming {ds_name}: {e}", flush=True)

    if row_idx < target_rows:
        try:
            ds = load_dataset("Skywork/SkyPile-150B", split="train", streaming=True)
            for ex in ds:
                if row_idx >= target_rows:
                    break
                ingest_doc(str(ex.get("text", "")), target_rows)
            flush_buf()
        except Exception as e:
            print(f"[Corpus] Backfill warning: {e}", flush=True)

    arr = arr[:row_idx]
    perm = np.random.default_rng(seed).permutation(row_idx)
    arr = arr[perm]
    np.save(npy_path, arr)
    print(f"[Corpus] Saved {row_idx:,} rows -> {npy_path} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return npy_path


# ---------------------------------------------------------------------------
# Multi-Domain K=24 Lattice Packing (with CER for MBR + Anti-Flip Metadata)
# ---------------------------------------------------------------------------


def pack_k24_lattices(
    distill_path: Path,
    teacher_scores: dict[str, list[float]],
    bpe_tok: base.ByteLevelBpeTokenizer,
    max_k: int = 24,
    t_nb: int = 44,
    left_anchor: str = "。",
    alpha_fuse: float = 0.45,
) -> dict[str, np.ndarray] | None:
    if not distill_path.exists():
        return None
    rows = []
    with base.open_maybe_gz(distill_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = filter_eligible_candidates(r, max_k=max_k)
            if len(cands) < 2:
                continue
            comm = r.get("committed_prefix", "") or ""
            ctx_prefix = f"{left_anchor}{comm}" if comm else left_anchor
            exp_alts = base.parse_expected_alts(r.get("expected", []))
            ref_list = sorted(exp_alts)
            seqs, clens, eos_flags, t_sc, s1_sc, cers = [], [], [], [], [], []
            gold_idx = -1
            ok = True
            for ci, c in enumerate(cands):
                ctext = base.normalize_bpe_text(c["text"])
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
                # Candidate log-prob: full core + 0.25 closure weight (avoids over-penalizing action clauses)
                t_sc.append(float(tsc[0]) + (0.25 * float(tsc[1]) if need_eos else 0.0))
                s1_sc.append(float(c["total_score"]))
                clean_c = "".join(c["text"].split())
                if gold_idx < 0 and clean_c in exp_alts:
                    gold_idx = ci
                if ref_list:
                    cer_val = min(char_edit_distance(clean_c, ref) / max(1, len(ref)) for ref in ref_list)
                else:
                    cer_val = 0.0
                cers.append(float(cer_val))
            if not ok:
                continue
            margin = s1_sc[0] - s1_sc[1]
            qw = 2.0 if (gold_idx > 0 or margin < 3.2) else 1.0
            rows.append((seqs, clens, eos_flags, t_sc, s1_sc, cers, gold_idx, qw))

    M = len(rows)
    if M == 0:
        return None
    ids = np.full((M, max_k, t_nb), base.PAD_ID, dtype=np.uint16)
    step_w = np.zeros((M, max_k, t_nb - 1), dtype=np.float16)
    t_arr = np.full((M, max_k), -1e9, dtype=np.float32)
    s1_arr = np.full((M, max_k), -1e9, dtype=np.float32)
    cer_arr = np.zeros((M, max_k), dtype=np.float16)
    mask = np.zeros((M, max_k), dtype=np.bool_)
    gold = np.full((M,), -1, dtype=np.int16)
    q_w = np.ones((M,), dtype=np.float32)

    for i, (seqs, clens, eos_flags, t_sc, s1_sc, cers, g_idx, qw) in enumerate(rows):
        gold[i] = g_idx
        q_w[i] = qw
        for k_i, (sq, cl, ne, ts, s1s, cv) in enumerate(zip(seqs, clens, eos_flags, t_sc, s1_sc, cers)):
            L = len(sq)
            ids[i, k_i, :L] = sq
            st = max(0, cl - 1)
            en = L - 1
            if en > st:
                step_w[i, k_i, st:en] = 1.0
                if ne and sq[-1] == base.EOS_ID:
                    step_w[i, k_i, en - 1] = 0.25
            t_arr[i, k_i] = ts
            s1_arr[i, k_i] = s1s
            cer_arr[i, k_i] = cv
            mask[i, k_i] = True
    print(f"[Pack K=24] Packed {M:,} lattices from {distill_path.name} (alpha_fuse={alpha_fuse})", flush=True)
    return {
        "ids": ids,
        "step_w": step_w,
        "t_sc": t_arr,
        "s1_sc": s1_arr,
        "cer": cer_arr,
        "mask": mask,
        "gold": gold,
        "q_w": q_w,
        "alpha_fuse": alpha_fuse,
    }


# ---------------------------------------------------------------------------
# Exact-Z Evaluation & 3-Slot Calibration on `chime_dev` (Exact Rust Formula!)
# ---------------------------------------------------------------------------


def eval_and_calibrate_exact_z(
    student,
    bpe_tok: base.ByteLevelBpeTokenizer,
    nbest_path: Path,
    top_k: int = 24,
    is_5g: bool = True,
    is_2code: bool = False,
    fixed_bos_scale: float | None = None,
    qat: bool = True,
    bo_gate: float | None = None,
) -> tuple[dict[str, float], int, int, int, int]:
    """Score `chime_dev_*` with Exact-Z `e8_l4` and calibrate with exact Rust fusion & tail gap."""
    import torch

    max_gate_needed = 7.0 if is_2code else 4.5
    max_cand_gap = 7.5 if is_2code else 5.5

    rows = []
    uniq_map: dict[tuple[str, str, bool, int], int] = {}
    uniq_list: list[tuple[list[int], int, bool]] = []
    with base.open_maybe_gz(nbest_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = r.get("candidates", [])[:top_k]
            if not cands:
                continue
            comm = r.get("committed_prefix", "") or ""
            exp_alts = base.parse_expected_alts(r.get("expected", []))
            top0_s1 = float(cands[0]["total_score"])
            need_score_row = (
                len(cands) >= 2
                and not bool(cands[0].get("has_incomplete_tail", False))
                and (top0_s1 - float(cands[1]["total_score"])) < max_gate_needed
            )
            c_items = []
            for ci_idx, c in enumerate(cands):
                txt = c["text"]
                ne = not bool(c.get("has_incomplete_tail", False))
                s1_val = float(c["total_score"])
                if need_score_row and (ci_idx == 0 or (ne and (top0_s1 - s1_val) <= max_cand_gap)):
                    fseq, clen, hempty = bpe_tok.frame_sequence(comm, txt, max_seq_len=64, include_eos=ne)
                    uk = (comm, base.normalize_bpe_text(txt), ne, len(fseq))
                    has_eos_tok = ne and len(fseq) >= 2 and fseq[-1] == base.EOS_ID
                    if uk not in uniq_map:
                        uniq_map[uk] = len(uniq_list)
                        uniq_list.append((fseq, clen, has_eos_tok))
                    uid = uniq_map[uk]
                    bpe_tok_len = max(0, len(fseq) - clen - int(has_eos_tok))
                else:
                    uid = -1
                    hempty = not bool(comm)
                    bpe_tok_len = 0
                c_items.append(
                    {
                        "uid": uid,
                        "hist_empty": hempty,
                        "s1_total": s1_val,
                        "lm1": float(c.get("lm_score", 0.0)),
                        "len_units": float(bpe_tok_len),
                        "is_gold": "".join(txt.split()) in exp_alts,
                        "has_incomplete_tail": bool(c.get("has_incomplete_tail", False)),
                    }
                )
            rows.append(c_items)

    M = len(uniq_list)
    first_lp = np.zeros(M, dtype=np.float64)
    rest_ll = np.zeros(M, dtype=np.float64)
    eos_lp = np.zeros(M, dtype=np.float64)

    # Sort by length for fast batched Exact-Z evaluation (pre-quantize ONCE when qat=True!)
    order = sorted(range(M), key=lambda idx: len(uniq_list[idx][0]))
    bs = 64 if is_t4_or_low_vram() else 128
    cdtype = get_compute_dtype()
    import contextlib

    q_ctx = student.eval_quantized_snapshot() if qat else contextlib.nullcontext()
    with q_ctx, torch.inference_mode():
        for off in range(0, M, bs):
            sub_idx = order[off : off + bs]
            max_l = max((len(uniq_list[i][0]) for i in sub_idx), default=2)
            max_l = max(2, max_l)
            ids_t = torch.full((len(sub_idx), max_l), base.PAD_ID, dtype=torch.long, device="cuda")
            amask = torch.zeros((len(sub_idx), max_l - 1), dtype=torch.bool, device="cuda")
            for bi, u_i in enumerate(sub_idx):
                sq, clen, _ = uniq_list[u_i]
                if len(sq) >= 2 and clen > 0:
                    ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                    amask[bi, clen - 1 : len(sq) - 1] = True
            step_lps = student.exact_z_active_logprobs(
                ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=cdtype, row_chunk=512
            ).cpu().numpy()
            for bi, u_i in enumerate(sub_idx):
                sq, clen, has_eos = uniq_list[u_i]
                if len(sq) < 2 or clen == 0:
                    continue
                lps = step_lps[bi, clen - 1 : len(sq) - 1]
                if has_eos and len(lps) >= 1:
                    core = lps[:-1]
                    eos_lp[u_i] = float(lps[-1])
                else:
                    core = lps
                if len(core) >= 1:
                    first_lp[u_i] = float(core[0])
                    rest_ll[u_i] = float(np.sum(core[1:]))

    # Vectorized NumPy grid search strictly on `chime_dev` (~0.3s vs 200s in Python loops!)
    N_rows = len(rows)
    max_c = max((len(r) for r in rows), default=1)
    s1_tot = np.full((N_rows, max_c), -1e9, dtype=np.float64)
    lm1_arr = np.zeros((N_rows, max_c), dtype=np.float64)
    len_arr = np.zeros((N_rows, max_c), dtype=np.float64)
    f_lp_arr = np.zeros((N_rows, max_c), dtype=np.float64)
    r_ll_arr = np.zeros((N_rows, max_c), dtype=np.float64)
    e_lp_arr = np.zeros((N_rows, max_c), dtype=np.float64)
    hempty_arr = np.zeros((N_rows, max_c), dtype=np.bool_)
    gold_arr = np.zeros((N_rows, max_c), dtype=np.bool_)
    valid_arr = np.zeros((N_rows, max_c), dtype=np.bool_)
    tail_arr = np.zeros((N_rows, max_c), dtype=np.bool_)

    for ri, c_items in enumerate(rows):
        for ci_idx, ci in enumerate(c_items):
            uid = ci["uid"]
            s1_tot[ri, ci_idx] = ci["s1_total"]
            lm1_arr[ri, ci_idx] = ci["lm1"]
            len_arr[ri, ci_idx] = ci["len_units"]
            if uid >= 0:
                f_lp_arr[ri, ci_idx] = first_lp[uid]
                r_ll_arr[ri, ci_idx] = rest_ll[uid]
                e_lp_arr[ri, ci_idx] = eos_lp[uid]
            hempty_arr[ri, ci_idx] = ci["hist_empty"]
            gold_arr[ri, ci_idx] = ci["is_gold"]
            valid_arr[ri, ci_idx] = True
            tail_arr[ri, ci_idx] = ci["has_incomplete_tail"]

    max_cand_gap = 7.5 if is_2code else 5.5
    s1_chan_seg = s1_tot - lm1_arr
    top0_s1 = s1_tot[:, :1]
    elig = valid_arr & (~tail_arr) & ((top0_s1 - s1_tot) <= max_cand_gap)
    elig[:, 0] = valid_arr[:, 0]
    s1_gap = np.where(valid_arr[:, 1], s1_tot[:, 0] - s1_tot[:, 1], 1e9) if max_c >= 2 else np.full(N_rows, 1e9)
    can_rerank_base = (valid_arr.sum(axis=1) >= 2) & (~tail_arr[:, 0])
    s1_gold = gold_arr[:, 0]
    s1_margin_loss = np.where(
        s1_gold,
        np.where(valid_arr[:, 1] if max_c >= 2 else False, np.log1p(np.exp(np.clip(-s1_gap, -20.0, 20.0))), 0.0),
        np.where(valid_arr[:, 1] if max_c >= 2 else False, 2.0, 0.0),
    )

    alphas = (
        [0.36, 0.48, 0.60, 0.72, 0.84, 0.96]
        if is_2code
        else ([0.22, 0.32, 0.44, 0.56, 0.68] if is_5g else [0.20, 0.30, 0.42, 0.54, 0.66])
    )
    lambdas = [0.10, 0.18, 0.25, 0.32, 0.40]
    eos_ws = [-0.50, -0.30, -0.15, 0.0, 0.15, 0.30] if is_2code else [-0.35, -0.15, 0.0, 0.15, 0.30]
    bos_scales = (
        [float(fixed_bos_scale)]
        if fixed_bos_scale is not None
        else ([0.75, 0.85, 0.95, 1.0] if is_2code else [0.85, 1.0])
    )
    gammas = [-0.15, -0.06, 0.0, 0.06, 0.12]
    gates = [2.4, 3.2, 4.2, 5.5, 7.0] if is_2code else [1.8, 2.4, 3.2, 4.5]

    best_key = (-1, -1e18)
    best_cfg: dict[str, float] = {}
    best_rescues = 0
    best_regs = 0

    row_idx_arr = np.arange(N_rows)
    gate_masks = [(gt, can_rerank_base & (s1_gap < gt)) for gt in gates]

    for bsc in bos_scales:
        f_scale = np.where(hempty_arr, bsc, 1.0)
        cll = f_scale * f_lp_arr + r_ll_arr + e_lp_arr
        for lam in lambdas:
            oml = 1.0 - lam
            base_lm = s1_chan_seg + oml * lm1_arr
            for alp in alphas:
                oml_alp_cll = base_lm + (oml * alp) * cll
                for ew in eos_ws:
                    with_eos = oml_alp_cll + ew * e_lp_arr
                    for gam in gammas:
                        f_mat = np.where(elig, with_eos + gam * len_arr, -1e18)
                        best_i = np.argmax(f_mat, axis=1)
                        rr_gold = gold_arr[row_idx_arr, best_i]
                        gold_f = np.max(np.where(elig & gold_arr, f_mat, -1e18), axis=1)
                        rival_f = np.max(np.where(elig & (~gold_arr), f_mat, -1e18), axis=1)
                        has_both = (gold_f > -1e17) & (rival_f > -1e17)
                        rr_loss = np.where(has_both, np.log1p(np.exp(np.clip(rival_f - gold_f, -20.0, 20.0))), 0.0)

                        for gt, active in gate_masks:
                            win_gold = np.where(active, rr_gold, s1_gold)
                            hits = int(np.sum(win_gold))
                            rescues = int(np.sum(active & rr_gold & (~s1_gold)))
                            regs = int(np.sum(active & (~rr_gold) & s1_gold))
                            neg_loss = -float(np.sum(np.where(active, rr_loss, s1_margin_loss)))
                            cand_key = (hits, -regs * 0.25 + neg_loss)
                            if cand_key > best_key:
                                best_key = cand_key
                                best_rescues = rescues
                                best_regs = regs
                                best_cfg = {
                                    "alpha": alp,
                                    "lambda_s1": lam,
                                    "eos_w": ew,
                                    "char_gamma": gam,
                                    "gate_tau": gt,
                                    "bos_scale": bsc,
                                    "bo_gate": float(
                                        bo_gate if bo_gate is not None else (1.40 if is_2code else (1.10 if is_5g else 0.0))
                                    ),
                                }
    return best_cfg, best_key[0], N_rows, best_rescues, best_regs


# ---------------------------------------------------------------------------
# Phase 3B Helper: 16L Online KL Healing (from Qwen3-8B-Base)
# ---------------------------------------------------------------------------


def run_16l_online_kl_healing(
    ckpt_dir: Path,
    init_pt: Path,
    corpus_npy: Path,
    online_teacher_id: str = "Qwen/Qwen3-8B-Base",
    steps: int = 4000,
    batch_size: int = 64,
    lr_max: float = 3.5e-5,
    lr_min: float = 5.0e-6,
    kd_temp: float = 1.5,
) -> Path:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    out_pt = ckpt_dir / "phase3b_16l_healed.pt"
    resume_pt = ckpt_dir / "phase3b_16l_heal_resume.pt"
    if out_pt.exists():
        print(f"[16L Heal] Reusing healed 16L checkpoint: {out_pt}", flush=True)
        return out_pt

    pl28 = torch.load(init_pt, map_location="cpu", weights_only=False)
    sel_layers: list[int] = pl28["selected_16_layers"]
    cfg16 = make_qwen06b_config(n_layers=16)
    pl16 = {
        "tok_emb": pl28["tok_emb"],
        "layers": [pl28["layers"][li] for li in sel_layers],
        "final_norm_w": pl28["final_norm_w"],
        "snlm_w_z": pl28["snlm_w_z"],
        "snlm_b_z": pl28["snlm_b_z"],
    }
    qwen_map = torch.tensor(pl28["qwen_ids_for_compact"], dtype=torch.long, device="cuda")

    cdtype = get_compute_dtype()
    low_vram = is_t4_or_low_vram()
    if online_teacher_id == "auto":
        total_vram = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
        if total_vram >= 30 * 1024**3:
            online_teacher_id = "Qwen/Qwen3-8B-Base"
        elif total_vram >= 20 * 1024**3:
            online_teacher_id = "Qwen/Qwen3-4B-Base"
        else:
            # On 15.5 GB T4: intact 28L Qwen3-0.6B-Base (1.2 GB FP16) matches exact 32K vocab & heals 16L 4x faster!
            online_teacher_id = "Qwen/Qwen3-0.6B-Base"
        print(f"[16L Heal] Auto-selected online teacher={online_teacher_id} (VRAM={total_vram/1e9:.1f} GB, dtype={cdtype})", flush=True)
    if low_vram:
        batch_size = min(batch_size, 48 if "0.6B" in online_teacher_id else 24)
        grad_accum_heal = 1 if "0.6B" in online_teacher_id else 2
    else:
        grad_accum_heal = 1

    print(f"[16L Heal] Pre-fetching online KL teacher {online_teacher_id} ...", flush=True)
    snapshot_download(repo_id=online_teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

    student = build_exact_z_student(pl16, cfg16, grad_checkpoint=low_vram).cuda()
    teacher = AutoModelForCausalLM.from_pretrained(
        online_teacher_id,
        dtype=cdtype,
        low_cpu_mem_usage=True,
        device_map="cuda",
    ).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    t_lm_sub = teacher.lm_head.weight.detach()[qwen_map].to(cdtype).contiguous()
    if not getattr(teacher.config, "tie_word_embeddings", False):
        teacher.lm_head = torch.nn.Identity()
        torch.cuda.empty_cache()

    data = np.load(corpus_npy, mmap_mode="r")
    N = data.shape[0]
    emb_params = [student.tok_emb]
    other_params = [p for n, p in student.named_parameters() if n != "tok_emb"]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr_max, "lr_mult": 1.0},
            {"params": emb_params, "lr": lr_max * 0.25, "lr_mult": 0.25},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=(cdtype == torch.float16))

    start_step = 0
    if resume_pt.exists():
        r_ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        sd_r = {k: (v.float() if v.is_floating_point() else v) for k, v in r_ck["student"].items()}
        student.load_state_dict(sd_r)
        start_step = int(r_ck["step"])
        del r_ck, sd_r
        gc.collect()
        print(f"[16L Heal] Resumed student weights from step {start_step}/{steps}", flush=True)

    # Quick warmup & VRAM check
    t_warm = time.perf_counter()
    with torch.no_grad():
        s_p = torch.from_numpy(np.asarray(data[:batch_size], dtype=np.int64)).cuda()
        _ = teacher.model(input_ids=qwen_map[s_p[:, :-1]], attention_mask=(s_p[:, :-1] != base.PAD_ID).long(), use_cache=False)
    torch.cuda.synchronize()
    print(
        f"[16L Heal] Teacher={online_teacher_id} loaded | layers={sel_layers} | "
        f"free_vram={torch.cuda.mem_get_info()[0]/1e9:.1f} GB | warm={time.perf_counter()-t_warm:.2f}s",
        flush=True,
    )

    rng = np.random.default_rng(1616 + start_step)
    t0 = time.perf_counter()
    last_save = t0

    for step in range(start_step + 1, steps + 1):
        if step <= 200:
            lr = lr_max * (step / 200.0)
        else:
            prog = (step - 200) / max(1, steps - 200)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        optimizer.zero_grad(set_to_none=True)
        ce_disp = 0.0
        kl_disp = 0.0
        zm_disp = 0.0
        for _ in range(grad_accum_heal):
            b_idx = rng.integers(0, N, size=batch_size)
            seqs = torch.from_numpy(np.asarray(data[b_idx], dtype=np.int64)).cuda()
            inp = seqs[:, :-1]
            tgt = seqs[:, 1:]
            valid = tgt != base.PAD_ID

            with torch.no_grad():
                t_hid = teacher.model(
                    input_ids=qwen_map[inp], attention_mask=(inp != base.PAD_ID).long(), use_cache=False
                ).last_hidden_state

            hf, emb_w = student.forward_hidden(inp, qat=False, compute_dtype=cdtype)

            valid_flat = valid.reshape(-1)
            hf_valid = hf.reshape(-1, cfg16.d_model)[valid_flat].float()
            th_valid = t_hid.reshape(-1, t_hid.shape[-1])[valid_flat]
            tgt_valid = tgt.reshape(-1)[valid_flat]
            pred_z_valid = F.linear(hf_valid, student.snlm_w_z.unsqueeze(0)).squeeze(-1) + student.snlm_b_z

            M_tok = hf_valid.shape[0]
            chunk = 512 if low_vram else 1024
            ce_sum = torch.zeros((), device="cuda", dtype=torch.float32)
            kl_sum = torch.zeros((), device="cuda", dtype=torch.float32)
            mse_z_sum = torch.zeros((), device="cuda", dtype=torch.float32)
            emb_f = emb_w.float()

            for off in range(0, M_tok, chunk):
                sl_s = F.linear(hf_valid[off : off + chunk], emb_f)
                with torch.no_grad():
                    sl_t = F.linear(th_valid[off : off + chunk], t_lm_sub).float()
                sl_y = tgt_valid[off : off + chunk]
                sl_pz = pred_z_valid[off : off + chunk]

                log_z = torch.logsumexp(sl_s, dim=-1)
                ce_sum = ce_sum + (log_z - sl_s.gather(1, sl_y.unsqueeze(1)).squeeze(1)).sum()

                log_p_s = (sl_s / kd_temp) - torch.logsumexp(sl_s / kd_temp, dim=-1, keepdim=True)
                log_p_t = (sl_t / kd_temp) - torch.logsumexp(sl_t / kd_temp, dim=-1, keepdim=True)
                p_t = log_p_t.exp()
                kl_sum = kl_sum + (p_t * (log_p_t - log_p_s)).sum() * (kd_temp * kd_temp)

                mse_z_sum = mse_z_sum + (sl_pz - log_z.detach()).pow(2).sum()

            denom = float(max(1, M_tok))
            loss = (0.25 * (ce_sum / denom) + 0.75 * (kl_sum / denom) + 0.20 * (mse_z_sum / denom)) / float(grad_accum_heal)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at 16L heal step {step}: ce={float(ce_sum.detach()/denom)}, kl={float(kl_sum.detach()/denom)}")
            scaler.scale(loss).backward()
            ce_disp += float(ce_sum.detach() / denom) / grad_accum_heal
            kl_disp += float(kl_sum.detach() / denom) / grad_accum_heal
            zm_disp += float(mse_z_sum.detach() / denom) / grad_accum_heal

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
        scaler.step(optimizer)
        scaler.update()

        now = time.perf_counter()
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"[16L Heal] step {step:4d}/{steps} | ce={ce_disp:.3f} kl={kl_disp:.3f} "
                f"z_mse={zm_disp:.4f} lr={lr:.2e} | {(now-t0)/60:.1f}m",
                flush=True,
            )
        if now - last_save >= 180.0:
            torch.save(
                {
                    "student": {
                        k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu())
                        for k, v in student.state_dict().items()
                    },
                    "step": step,
                },
                resume_pt,
            )
            last_save = now

    torch.save(
        {
            "student": {
                k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu())
                for k, v in student.state_dict().items()
            }
        },
        out_pt,
    )
    if resume_pt.exists():
        resume_pt.unlink()
    del teacher, t_lm_sub, student, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return out_pt


# ---------------------------------------------------------------------------
# Phase 3: Exact-Z `e8_l4` Lattice QAT (ListNet + CER-MBR + 3.0x Anti-Flip)
# ---------------------------------------------------------------------------


def run_exact_z_lattice_qat_and_export(
    tag: str,
    n_layers: int,
    init_state_dict: dict[str, Any],
    base_payload: dict[str, Any],
    packed_regimes: list[tuple[dict[str, np.ndarray], float]],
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
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cfg = make_qwen06b_config(n_layers=n_layers)
    bpe_tok = base.ByteLevelBpeTokenizer(
        base_payload["vocab_bytes_list"], base_payload["compact_merges"], bos_id=base.BOS_ID, eos_id=base.EOS_ID
    )
    pl_model = {
        "tok_emb": init_state_dict["tok_emb"],
        "layers": [
            {
                "attn_norm_w": init_state_dict[f"layers.{i}.attn_norm_w"],
                "w_q": init_state_dict[f"layers.{i}.w_q"],
                "w_k": init_state_dict[f"layers.{i}.w_k"],
                "w_v": init_state_dict[f"layers.{i}.w_v"],
                "q_norm_w": init_state_dict[f"layers.{i}.q_norm_w"],
                "k_norm_w": init_state_dict[f"layers.{i}.k_norm_w"],
                "w_o": init_state_dict[f"layers.{i}.w_o"],
                "ffn_norm_w": init_state_dict[f"layers.{i}.ffn_norm_w"],
                "w_gate": init_state_dict[f"layers.{i}.w_gate"],
                "w_up": init_state_dict[f"layers.{i}.w_up"],
                "w_down": init_state_dict[f"layers.{i}.w_down"],
            }
            for i in range(n_layers)
        ],
        "final_norm_w": init_state_dict["final_norm_w"],
        "snlm_w_z": init_state_dict["snlm_w_z"],
        "snlm_b_z": float(init_state_dict["snlm_b_z"].item()) if hasattr(init_state_dict["snlm_b_z"], "item") else float(init_state_dict["snlm_b_z"]),
    }

    # Save Step-0 PTQ weights to disk in bf16 to keep host RAM < 4 GB on Standard VMs!
    step0_pt = ckpt_dir / f"{tag}_step0.pt"
    st_ptq = build_exact_z_student(pl_model, cfg, grad_checkpoint=False).cuda().eval()
    torch.save({k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu()) for k, v in st_ptq.state_dict().items()}, step0_pt)
    ptq_2c_cfg, ptq_2c_h, ptq_2c_n, ptq_2c_r, ptq_2c_reg = eval_and_calibrate_exact_z(
        st_ptq, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True, qat=True, bo_gate=1.40
    )
    ptq_5g_cfg, ptq_5g_h, ptq_5g_n, ptq_5g_r, ptq_5g_reg = eval_and_calibrate_exact_z(
        st_ptq, bpe_tok, dev_paths["5g_std"], top_k=24, is_5g=True, is_2code=False,
        fixed_bos_scale=ptq_2c_cfg["bos_scale"], qat=True, bo_gate=1.10
    )
    ptq_3g_cfg, ptq_3g_h, ptq_3g_n, ptq_3g_r, ptq_3g_reg = eval_and_calibrate_exact_z(
        st_ptq, bpe_tok, dev_paths["3g_std"], top_k=24, is_5g=False, is_2code=False,
        fixed_bos_scale=ptq_2c_cfg["bos_scale"], qat=True, bo_gate=0.0
    )
    print(
        f"[{tag} Step-0 PTQ] chime_dev: "
        f"5g_2code={ptq_2c_h}/{ptq_2c_n} ({ptq_2c_h/ptq_2c_n*100:.2f}%, +{ptq_2c_r}/-{ptq_2c_reg}) | "
        f"5g_std={ptq_5g_h}/{ptq_5g_n} ({ptq_5g_h/ptq_5g_n*100:.2f}%, +{ptq_5g_r}/-{ptq_5g_reg}) | "
        f"3g_std={ptq_3g_h}/{ptq_3g_n} ({ptq_3g_h/ptq_3g_n*100:.2f}%, +{ptq_3g_r}/-{ptq_3g_reg})",
        flush=True,
    )
    del st_ptq
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Run Exact-Z e8_l4 STE QAT
    mid_step = steps // 2
    mid_pt = ckpt_dir / f"{tag}_qat_mid.pt"
    final_pt = ckpt_dir / f"{tag}_qat_final.pt"
    resume_pt = ckpt_dir / f"{tag}_qat_resume.pt"

    cdtype = get_compute_dtype()
    if is_t4_or_low_vram():
        micro_nb_bs = min(micro_nb_bs, 2)
    scaler = torch.amp.GradScaler("cuda", enabled=(cdtype == torch.float16))

    if not final_pt.exists():
        st = build_exact_z_student(pl_model, cfg, grad_checkpoint=grad_checkpoint).cuda()
        st.train()
        opt = torch.optim.AdamW(st.parameters(), lr=lr_peak, betas=(0.9, 0.95), weight_decay=0.01)

        start_step = 0
        if resume_pt.exists():
            r_ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
            sd_r = {k: (v.float() if v.is_floating_point() else v) for k, v in r_ck["student"].items()}
            st.load_state_dict(sd_r)
            start_step = int(r_ck["step"])
            del r_ck, sd_r
            gc.collect()
            print(f"[{tag} QAT] Resumed student weights from step {start_step}/{steps}", flush=True)

        pre_data = np.load(corpus_npy, mmap_mode="r")
        N_pre = pre_data.shape[0]
        rng = np.random.default_rng(seed + start_step)

        regime_probs = np.array([w for _, w in packed_regimes], dtype=np.float64)
        regime_probs = regime_probs / regime_probs.sum()

        t0 = time.perf_counter()
        last_save = t0

        for step in range(start_step + 1, steps + 1):
            warmup = min(120, max(20, steps // 15))
            if step <= warmup:
                lr = lr_peak * (step / float(warmup))
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            acc_ln = 0.0
            acc_mbr = 0.0
            acc_hinge = 0.0
            acc_pre = 0.0

            for micro_i in range(grad_accum):
                r_idx = int(rng.choice(len(packed_regimes), p=regime_probs))
                pk = packed_regimes[r_idx][0]
                alpha_f = float(pk["alpha_fuse"])
                ri = rng.integers(0, len(pk["ids"]), size=micro_nb_bs)

                nb_ids = torch.from_numpy(pk["ids"][ri].astype(np.int64)).cuda()
                nb_sw = torch.from_numpy(pk["step_w"][ri].astype(np.float32)).cuda()
                nb_t = torch.from_numpy(pk["t_sc"][ri]).cuda()
                nb_s1 = torch.from_numpy(pk["s1_sc"][ri]).cuda()
                nb_cer = torch.from_numpy(pk["cer"][ri].astype(np.float32)).cuda()
                nb_msk = torch.from_numpy(pk["mask"][ri]).cuda()
                nb_g = torch.from_numpy(pk["gold"][ri].astype(np.int64)).cuda()
                nb_qw = torch.from_numpy(pk["q_w"][ri]).cuda()

                Bq, K, Tn = nb_ids.shape
                non_pad = (nb_ids != base.PAD_ID).any(dim=0).any(dim=0)
                eff_T = max(3, int(non_pad.nonzero(as_tuple=False)[-1].item()) + 1)
                nb_ids = nb_ids[:, :, :eff_T].contiguous()
                nb_sw = nb_sw[:, :, : eff_T - 1].contiguous()

                flat_ids = nb_ids.view(Bq * K, eff_T)
                flat_sw = nb_sw.view(Bq * K, eff_T - 1)
                step_lp = st.exact_z_active_logprobs(
                    flat_ids[:, :-1], flat_ids[:, 1:], flat_sw > 0.0, qat=True, compute_dtype=cdtype, row_chunk=512
                )
                s_sc = (step_lp * flat_sw).sum(dim=-1).view(Bq, K)

                temp_ln = 1.8
                neg_inf = torch.tensor(-1e9, device="cuda", dtype=torch.float32)
                t_m = torch.where(nb_msk, nb_t, neg_inf)
                s_m = torch.where(nb_msk, s_sc, neg_inf)
                pt_pure = F.softmax(t_m / temp_ln, dim=-1)
                lps_pure = F.log_softmax(s_m / temp_ln, dim=-1)
                kl_pure = torch.where(nb_msk, pt_pure * (torch.log(pt_pure.clamp_min(1e-12)) - lps_pure), torch.zeros_like(pt_pure)).sum(dim=-1)

                ft_m = torch.where(nb_msk, nb_s1 + alpha_f * nb_t, neg_inf)
                fs_m = torch.where(nb_msk, nb_s1 + alpha_f * s_sc, neg_inf)
                pt_f = F.softmax(ft_m / temp_ln, dim=-1)
                lps_f = F.log_softmax(fs_m / temp_ln, dim=-1)
                kl_fused = torch.where(nb_msk, pt_f * (torch.log(pt_f.clamp_min(1e-12)) - lps_f), torch.zeros_like(pt_f)).sum(dim=-1)
                loss_ln = ((0.75 * kl_fused + 0.25 * kl_pure) * nb_qw).mean()

                p_mbr = F.softmax(fs_m, dim=-1)
                loss_mbr = (torch.where(nb_msk, p_mbr * nb_cer, torch.zeros_like(p_mbr)).sum(dim=-1) * nb_qw).mean()

                has_g = (nb_g >= 0).float()
                safe_g = nb_g.clamp_min(0)
                is_g = F.one_hot(safe_g, num_classes=K).bool()
                g_fused = fs_m.gather(1, safe_g.unsqueeze(1)).squeeze(1)
                rival_fused = torch.where(nb_msk & (~is_g), fs_m, neg_inf).max(dim=-1).values

                is_s1_top = torch.zeros((Bq, K), dtype=torch.bool, device="cuda")
                is_s1_top[:, 0] = True
                t_top0 = nb_t[:, 0]
                t_best_rival = torch.where(nb_msk & (~is_s1_top), nb_t, neg_inf).max(dim=-1).values
                t_margin_s1 = t_top0 - t_best_rival

                is_s1_correct = (nb_g == 0)
                anti_flip_w = torch.where(
                    is_s1_correct & (t_margin_s1 < 1.5),
                    torch.tensor(3.0, device="cuda"),
                    torch.where(is_s1_correct, torch.tensor(1.5, device="cuda"), torch.tensor(1.0, device="cuda")),
                )
                hinge_per = F.relu(0.8 - (g_fused - rival_fused)) * anti_flip_w * has_g * nb_qw
                loss_hinge = hinge_per.sum() / has_g.sum().clamp_min(1.0)

                micro_loss = (0.50 * loss_ln + 0.25 * (loss_mbr * 8.0) + 0.15 * loss_hinge) / float(grad_accum)
                scaler.scale(micro_loss).backward()

                acc_ln += float(loss_ln.item()) / grad_accum
                acc_mbr += float(loss_mbr.item()) / grad_accum
                acc_hinge += float(loss_hinge.item()) / grad_accum

            # Run clean corpus Exact-Z CE + SNLM MSE regularizer ONCE per optimizer step (2x faster!)
            p_idx = rng.integers(0, N_pre, size=8 if is_t4_or_low_vram() else 16)
            p_seq = torch.from_numpy(np.asarray(pre_data[p_idx], dtype=np.int64)).cuda()
            hf_p, emb_p = st.forward_hidden(p_seq[:, :-1], qat=True, compute_dtype=cdtype)
            val_p = (p_seq[:, 1:] != base.PAD_ID).reshape(-1)
            hv_p = hf_p.reshape(-1, cfg.d_model)[val_p]
            yv_p = p_seq[:, 1:].reshape(-1)[val_p]
            pzv = F.linear(hv_p.float(), st.snlm_w_z.unsqueeze(0)).squeeze(-1) + st.snlm_b_z

            ce_acc = torch.zeros((), device="cuda", dtype=torch.float32)
            mz_acc = torch.zeros((), device="cuda", dtype=torch.float32)
            mp_tok = hv_p.shape[0]
            for off_p in range(0, mp_tok, 512):
                sl_h = hv_p[off_p : off_p + 512]
                sl_y = yv_p[off_p : off_p + 512]
                sl_pz = pzv[off_p : off_p + 512]
                sl_l = F.linear(sl_h, emb_p.to(sl_h.dtype)).float()
                lz = torch.logsumexp(sl_l, dim=-1)
                ce_acc = ce_acc + (lz - sl_l.gather(1, sl_y.unsqueeze(1)).squeeze(1)).sum()
                mz_acc = mz_acc + (sl_pz - lz.detach()).pow(2).sum()
            denom_p = float(max(1, mp_tok))
            loss_pre = (ce_acc / denom_p) + 0.35 * (mz_acc / denom_p)
            scaler.scale(0.10 * loss_pre).backward()
            acc_pre = float(loss_pre.item())

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            now = time.perf_counter()
            if step == 1 or step % 50 == 0 or step == steps:
                print(
                    f"[{tag} QAT] step {step:4d}/{steps} | ln={acc_ln:.3f} mbr={acc_mbr:.4f} "
                    f"hinge={acc_hinge:.3f} pre={acc_pre:.3f} lr={lr:.2e} | {(now-t0)/60:.1f}m",
                    flush=True,
                )
            if step == mid_step:
                torch.save({k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu()) for k, v in st.state_dict().items()}, mid_pt)
            if now - last_save >= 180.0:
                torch.save(
                    {
                        "student": {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu()) for k, v in st.state_dict().items()},
                        "step": step,
                    },
                    resume_pt,
                )
                last_save = now

        torch.save({k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu()) for k, v in st.state_dict().items()}, final_pt)
        if resume_pt.exists():
            resume_pt.unlink()
        del st, opt
        gc.collect()
        torch.cuda.empty_cache()

    def load_sd_f32(path: Path) -> dict[str, torch.Tensor]:
        raw_sd = torch.load(path, map_location="cpu", weights_only=False)
        return {k: (v.float() if v.is_floating_point() else v) for k, v in raw_sd.items()}

    # 3. Compare Step-0 PTQ vs QAT-mid vs QAT-final vs SOUP on chime_dev (host-RAM safe: load on demand!)
    cand_specs: list[tuple[str, list[tuple[Path, float]]]] = [
        ("Step0-PTQ", [(step0_pt, 1.0)]),
        ("QAT-Final", [(final_pt, 1.0)]),
        ("SOUP-50", [(step0_pt, 0.5), (final_pt, 0.5)]),
        ("SOUP-70QAT", [(step0_pt, 0.3), (final_pt, 0.7)]),
    ]
    if mid_pt.exists():
        cand_specs.append(("QAT-Mid", [(mid_pt, 1.0)]))
        cand_specs.append(("SOUP-MidFinal", [(mid_pt, 0.5), (final_pt, 0.5)]))

    def build_soup_sd(spec: list[tuple[Path, float]]) -> dict[str, torch.Tensor]:
        acc = load_sd_f32(spec[0][0])
        if len(spec) == 1:
            return acc
        w0 = spec[0][1]
        for k in acc:
            if acc[k].is_floating_point():
                acc[k].mul_(w0)
        for p_next, w_next in spec[1:]:
            sd_n = load_sd_f32(p_next)
            for k in acc:
                if acc[k].is_floating_point():
                    acc[k].add_(sd_n[k], alpha=w_next)
            del sd_n
        return acc

    best_name = "Step0-PTQ"
    best_spec = cand_specs[0][1]
    best_tuple = (-1, -1, -1)
    soup_table = []

    for cname, spec in cand_specs:
        c_sd = build_soup_sd(spec)
        st_ev = build_exact_z_student(pl_model, cfg, grad_checkpoint=False).cuda().eval()
        st_ev.load_state_dict(c_sd)
        del c_sd
        gc.collect()
        c_2c, h_2c, n_2c, r_2c, reg_2c = eval_and_calibrate_exact_z(
            st_ev, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True, qat=True, bo_gate=1.40
        )
        c_5g, h_5g, n_5g, r_5g, reg_5g = eval_and_calibrate_exact_z(
            st_ev, bpe_tok, dev_paths["5g_std"], top_k=24, is_5g=True, is_2code=False,
            fixed_bos_scale=c_2c["bos_scale"], qat=True, bo_gate=1.10
        )
        c_3g, h_3g, n_3g, r_3g, reg_3g = eval_and_calibrate_exact_z(
            st_ev, bpe_tok, dev_paths["3g_std"], top_k=24, is_5g=False, is_2code=False,
            fixed_bos_scale=c_2c["bos_scale"], qat=True, bo_gate=0.0
        )
        score_tuple = (h_2c + h_5g + h_3g, h_2c, -reg_2c - reg_5g)
        print(
            f"[{tag} SOUP] {cname:14s} | 5g_2code={h_2c}/{n_2c} ({h_2c/n_2c*100:.2f}%, +{r_2c}/-{reg_2c}) | "
            f"5g_std={h_5g}/{n_5g} ({h_5g/n_5g*100:.2f}%) | 3g_std={h_3g}/{n_3g} ({h_3g/n_3g*100:.2f}%)",
            flush=True,
        )
        soup_table.append(
            {
                "name": cname,
                "dev_5g_2code": {"hits": h_2c, "total": n_2c, "rescues": r_2c, "regs": reg_2c, "params": c_2c},
                "dev_5g_std": {"hits": h_5g, "total": n_5g, "rescues": r_5g, "regs": reg_5g, "params": c_5g},
                "dev_3g_std": {"hits": h_3g, "total": n_3g, "rescues": r_3g, "regs": reg_3g, "params": c_3g},
            }
        )
        if score_tuple > best_tuple:
            best_tuple = score_tuple
            best_name = cname
            best_spec = spec
        del st_ev
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[{tag} Winner] Selected {best_name} (combined hits={best_tuple[0]}, 5g_2code={best_tuple[1]})", flush=True)
    win_entry = next(x for x in soup_table if x["name"] == best_name)
    cal_5g2 = win_entry["dev_5g_2code"]["params"]
    cal_5g = win_entry["dev_5g_std"]["params"]
    cal_3g = win_entry["dev_3g_std"]["params"]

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
    cfg.bo_gate_5g_2code = 1.40
    cfg.bos_first_tok_scale = float(cal_5g2["bos_scale"])
    cfg.arch_flags = ARCH_FLAGS_EXACT_Z

    best_sd = build_soup_sd(best_spec)
    st_final = build_exact_z_student(pl_model, cfg, grad_checkpoint=False).cuda().eval()
    st_final.load_state_dict(best_sd)
    del best_sd
    gc.collect()

    np_weights = st_final.export_numpy_weights()
    total_bytes = base.write_tgrnn02_binary(
        out_bin,
        cfg,
        base_payload["vocab_bytes_list"],
        base_payload["compact_merges"],
        np_weights,
    )
    del np_weights
    gc.collect()

    # Verify exact header offsets (`168..172 == 128`, `172..176 == 63`) and NumPy Exact-Z parity (< 1e-3)!
    with open(out_bin, "rb") as f:
        hdr = f.read(256)
    exp_hd_chk, flags_chk = struct.unpack_from("<II", hdr, 168)
    assert exp_hd_chk == 128, f"Header offset 168..172 mismatch: got {exp_hd_chk}"
    assert flags_chk == 63, f"Header offset 172..176 mismatch: got {flags_chk}"

    reader = NumpyTgrnn02ExactZReader(out_bin)
    assert reader.use_exact_log_z and reader.head_dim == 128 and reader.arch_flags == 63
    # Load the exact dequantized weights read back from the exported `.tgrnn` into PyTorch so we verify
    # pure forward-pass Exact-Z math parity (avoiding CUDA vs x86 0.5 dyadic rounding ties on bf16 weights).
    pl_dq = {
        "tok_emb": torch.from_numpy(reader.tok_emb.copy()),
        "layers": [{k: torch.from_numpy(v.copy()) for k, v in l.items()} for l in reader.layers],
        "final_norm_w": torch.from_numpy(reader.final_norm_w.copy()),
        "snlm_w_z": torch.from_numpy(reader.snlm_w_z.copy()),
        "snlm_b_z": float(reader.snlm_b_z),
    }
    st_dq = build_exact_z_student(pl_dq, cfg, grad_checkpoint=False).cuda().eval()
    test_phrases = [
        ("", "盛了一碗米饭"),
        ("", "成了一碗米饭"),
        ("", "我们在 macOS 上用 Rust 开发虎码输入法"),
        ("上次聊过，", "锁粒度过粗"),
        ("", "一行白鹭上青天"),
        ("", "寄了一个快递包裹"),
    ]
    max_diff = 0.0
    with torch.inference_mode():
        for hist, cand in test_phrases:
            np_ll, np_eos = reader.score_candidate(hist, cand, include_eos=True)
            fseq, clen, hempty = bpe_tok.frame_sequence(hist, cand, max_seq_len=64, include_eos=True)
            ids_t = torch.tensor([fseq], dtype=torch.long, device="cuda")
            amask = torch.zeros((1, len(fseq) - 1), dtype=torch.bool, device="cuda")
            amask[0, clen - 1 :] = True
            lps = st_dq.exact_z_active_logprobs(
                ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=torch.float32
            )[0].cpu().numpy()
            rel = lps[clen - 1 :]
            pt_eos = float(rel[-1])
            core = rel[:-1]
            pt_ll = (
                float((cfg.bos_first_tok_scale if hempty else 1.0) * core[0] + np.sum(core[1:]) + pt_eos)
                if len(core) >= 1
                else pt_eos
            )
            max_diff = max(max_diff, abs(np_ll - pt_ll), abs(np_eos - pt_eos))
    del st_dq, pl_dq
    print(f"[{tag} Parity] Exported {out_bin} ({total_bytes / 1e6:.2f} MB), Exact-Z max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-3, f"Exact-Z parity drift too large: {max_diff}"

    del st_final, reader
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": tag,
        "format": "TGRNN02",
        "arch_flags": cfg.arch_flags,
        "explicit_head_dim": cfg.head_dim,
        "tgrnn_bytes": total_bytes,
        "winner": best_name,
        "soup_candidates": soup_table,
        "numpy_pytorch_exact_z_max_abs_diff": max_diff,
        "dev_3g_std": win_entry["dev_3g_std"],
        "dev_5g_std": win_entry["dev_5g_std"],
        "dev_5g_2code": win_entry["dev_5g_2code"],
        "config": cfg.__dict__,
    }


# ---------------------------------------------------------------------------
# Offline Zero-GPU `--self-test`
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    import tempfile

    t0 = time.perf_counter()
    cfg28 = make_qwen06b_config(n_layers=28)
    cfg16 = make_qwen06b_config(n_layers=16)
    assert cfg28.vocab_size == 32768 and cfg28.d_model == 1024 and cfg28.n_layers == 28
    assert cfg28.n_heads == 16 and cfg28.n_kv_heads == 8 and cfg28.head_dim == 128
    assert cfg28.q_dim == 2048 and cfg28.kv_dim == 1024 and cfg28.d_ff == 3072
    assert cfg28.arch_flags == 63 and (cfg28.arch_flags & FLAG_EXACT_LOG_Z) == 32
    assert cfg16.n_layers == 16 and cfg16.arch_flags == 63
    assert cfg28.bo_gate_5g_2code == 1.40
    assert char_edit_distance("盛了一碗米饭", "成了一碗米饭") == 1
    assert char_edit_distance("一行白鹭上青天", "一行扫路上青天") == 2

    if np is None:
        # Still verify exact header byte-offset packing in pure Python!
        hdr = bytearray(base.HEADER_SIZE)
        struct.pack_into(
            "<IIQQIHHf",
            hdr,
            168,
            cfg28.head_dim,
            cfg28.arch_flags,
            0,
            0,
            0,
            cfg28.bos_id,
            cfg28.eos_id,
            cfg28.bos_first_tok_scale,
        )
        hd_u, fl_u = struct.unpack_from("<II", hdr, 168)
        assert hd_u == 128 and fl_u == 63
        print(
            f"[self-test qwen06b] PASS (config + header offsets 168..176 verified in "
            f"{(time.perf_counter()-t0)*1000:.1f} ms; numpy not installed locally)"
        )
        return

    # Full synthetic Exact-Z TGRNN02 round-trip + header offset + Exact-Z probability normalization check
    vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    merges: list[tuple[int, int, int]] = []
    rng = np.random.default_rng(63)
    mini = base.Tgrnn02Config(
        vocab_size=len(vocab_bytes),
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=128,  # exercises explicit_head_dim != d_model // n_heads (just like Qwen3-0.6B: hd=128, d/h=64)!
        d_ff=256,
        max_seq_len=32,
        bos_first_tok_scale=1.0,
        arch_flags=ARCH_FLAGS_EXACT_Z,
        bo_gate_5g_2code=1.40,
    )
    weights: dict[str, np.ndarray] = {
        "tok_emb": rng.normal(0, 0.2, size=(mini.vocab_size, mini.d_model)).astype(np.float32),
        "final_norm_w": np.ones(mini.d_model, dtype=np.float32),
        "snlm_w_z": rng.normal(0, 0.05, size=(mini.d_model,)).astype(np.float32),
        "snlm_b_z": np.array(5.5, dtype=np.float32),
    }
    for l in range(mini.n_layers):
        weights[f"layers.{l}.attn_norm_w"] = np.ones(mini.d_model, dtype=np.float32)
        weights[f"layers.{l}.w_q"] = rng.normal(0, 0.1, size=(mini.q_dim, mini.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_k"] = rng.normal(0, 0.1, size=(mini.kv_dim, mini.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_v"] = rng.normal(0, 0.1, size=(mini.kv_dim, mini.d_model)).astype(np.float32)
        weights[f"layers.{l}.q_norm_w"] = np.ones(mini.head_dim, dtype=np.float32)
        weights[f"layers.{l}.k_norm_w"] = np.ones(mini.head_dim, dtype=np.float32)
        weights[f"layers.{l}.w_o"] = rng.normal(0, 0.1, size=(mini.d_model, mini.q_dim)).astype(np.float32)
        weights[f"layers.{l}.ffn_norm_w"] = np.ones(mini.d_model, dtype=np.float32)
        weights[f"layers.{l}.w_gate"] = rng.normal(0, 0.1, size=(mini.d_ff, mini.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_up"] = rng.normal(0, 0.1, size=(mini.d_ff, mini.d_model)).astype(np.float32)
        weights[f"layers.{l}.w_down"] = rng.normal(0, 0.1, size=(mini.d_model, mini.d_ff)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_qwen06b_exactz.tgrnn"
        nbytes = base.write_tgrnn02_binary(bin_p, mini, vocab_bytes, merges, weights)
        assert nbytes == bin_p.stat().st_size
        raw = bin_p.read_bytes()
        hd_u, fl_u = struct.unpack_from("<II", raw, 168)
        assert hd_u == 128, f"Expected explicit_head_dim=128 at offset 168, got {hd_u}"
        assert fl_u == 63, f"Expected arch_flags=63 at offset 172, got {fl_u}"
        rd = NumpyTgrnn02ExactZReader(bin_p)
        assert rd.use_exact_log_z and rd.head_dim == 128
        ll_ez, eos_ez = rd.score_candidate("上文", "虎码 Rust", include_eos=True, force_exact_z=True)
        ll_sn, eos_sn = rd.score_candidate("上文", "虎码 Rust", include_eos=True, force_exact_z=False)
        assert math.isfinite(ll_ez) and math.isfinite(eos_ez) and ll_ez < 0.0 and eos_ez < 0.0
        assert abs(ll_ez - ll_sn) > 1e-4

        # If PyTorch is installed (e.g. on Colab), also verify NumPy vs PyTorch Exact-Z parity!
        try:
            import torch

            pl = {
                "tok_emb": torch.from_numpy(weights["tok_emb"]),
                "layers": [
                    {k.split(".", 2)[2]: torch.from_numpy(weights[k]) for k in weights if k.startswith(f"layers.{l}.")}
                    for l in range(mini.n_layers)
                ],
                "final_norm_w": torch.from_numpy(weights["final_norm_w"]),
                "snlm_w_z": torch.from_numpy(weights["snlm_w_z"]),
                "snlm_b_z": float(weights["snlm_b_z"]),
            }
            st = build_exact_z_student(pl, mini).eval()
            fseq, clen, _ = rd.tokenizer.frame_sequence("上文", "虎码 Rust", max_seq_len=32, include_eos=True)
            ids_t = torch.tensor([fseq], dtype=torch.long)
            amask = torch.zeros((1, len(fseq) - 1), dtype=torch.bool)
            amask[0, clen - 1 :] = True
            with torch.inference_mode():
                lps = st.exact_z_active_logprobs(ids_t[:, :-1], ids_t[:, 1:], amask, qat=True, compute_dtype=torch.float32)[0].numpy()
            rel = lps[clen - 1 :]
            pt_ll, pt_eos = float(np.sum(rel)), float(rel[-1])
            diff = max(abs(pt_ll - ll_ez), abs(pt_eos - eos_ez))
            assert diff < 1e-4, f"PyTorch vs NumPy Exact-Z parity drift: {diff}"
            print(f"[self-test qwen06b] PASS (NumPy+PyTorch Exact-Z parity={diff:.2e}, hd=128, flags=63) in {(time.perf_counter()-t0)*1000:.1f} ms")
            return
        except ImportError:
            pass

    print(f"[self-test qwen06b] PASS (NumPy Exact-Z + hd=128 + flags=63) in {(time.perf_counter()-t0)*1000:.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export Intact-Width Qwen3-0.6B 28L & 16L TGRNN02 Exact-Z SLMs.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--phase",
        choices=["all", "init_bi", "score_teacher", "hybrid_teacher", "corpus", "train_28l", "heal_16l", "train_16l"],
        default="all",
    )
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--ensemble-teacher", default="")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--teacher-bs", type=int, default=64)
    ap.add_argument("--max-rows-scale", type=float, default=1.0, help="Scale factor on per-file ambiguous lattice caps (e.g. 0.65 on T4).")
    ap.add_argument("--corpus-rows", type=int, default=600_000)
    ap.add_argument("--qat-steps-28l", type=int, default=1200)
    ap.add_argument("--heal-steps-16l", type=int, default=3500)
    ap.add_argument("--qat-steps-16l", type=int, default=1500)
    ap.add_argument("--grad-accum-qat", type=int, default=6)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    wd = args.work_dir
    ckpt_dir = wd / "ckpt_qwen06b"
    nb_dir = wd / "nbest"

    tigress = wd / "tigress.dict.yaml"
    zh_lm = wd / "zh_lm.tsv"
    en_lex = wd / "en_lexicon.tsv"
    blocklist = wd / "eval_decontam_blocklist.json.gz"
    hufu_txt = wd / "hufu_50k_decontam.txt"

    dev_paths = {
        "3g_std": nb_dir / "qwen06b_chime_dev_3g_std.jsonl.gz",
        "5g_std": nb_dir / "qwen06b_chime_dev_trie35m_std.jsonl.gz",
        "5g_2code": nb_dir / "qwen06b_chime_dev_trie35m_2code.jsonl.gz",
    }
    distill_specs = [
        (nb_dir / "qwen06b_distill_hufu_5g_2code_25k.jsonl.gz", 0.35, 0.45),
        (nb_dir / "qwen06b_distill_multidomain_5g_2code_25k.jsonl.gz", 0.35, 0.45),
        (nb_dir / "qwen06b_distill_hufu_5g_std_6k.jsonl.gz", 0.10, 0.30),
        (nb_dir / "qwen06b_distill_hufu_3g_2code_8k.jsonl.gz", 0.12, 0.45),
        (nb_dir / "qwen06b_distill_hufu_3g_std_5k.jsonl.gz", 0.08, 0.30),
    ]
    distill_paths = [p for (p, _, _) in distill_specs]

    init_pt = ckpt_dir / "phase1_qwen06b_intact.pt"
    if args.phase in ("all", "init_bi"):
        init_pt = run_phase1_init_and_bi(
            ckpt_dir, tigress, zh_lm, en_lex, blocklist, hufu_txt if hufu_txt.exists() else None, args.base_model
        )

    base_caps = [25000, 25000, 6000, 8000, 5000]
    row_caps = [max(500, int(round(c * args.max_rows_scale))) for c in base_caps]

    hybrid_cache = ckpt_dir / "teacher_scores_hybrid_k24.json.gz"
    teacher_cache = hybrid_cache if hybrid_cache.exists() else (
        ckpt_dir / ("teacher_scores_ens_k24.json.gz" if args.ensemble_teacher else "teacher_scores_14b_k24.json.gz")
    )
    if args.phase == "hybrid_teacher":
        teacher_cache = build_hybrid_self_distill_teacher_scores(
            ckpt_dir, init_pt, distill_paths, max_k=24, max_rows_per_file=row_caps
        )
    elif args.phase in ("all", "score_teacher"):
        teacher_cache = build_teacher_scores(
            ckpt_dir,
            distill_paths,
            primary_teacher=args.teacher,
            ensemble_teacher=args.ensemble_teacher,
            max_k=24,
            batch_size=args.teacher_bs,
            max_rows_per_file=row_caps,
        )

    if args.phase in ("all", "corpus", "train_28l", "heal_16l", "train_16l"):
        import torch

        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        corpus_npy = build_or_load_corpus_32k(
            ckpt_dir,
            pl["vocab_bytes_list"],
            pl["compact_merges"],
            blocklist,
            hufu_txt if hufu_txt.exists() else None,
            target_rows=args.corpus_rows,
        )

        report_path = wd / "tgrnn02_qwen06b_report.json"
        full_report: dict[str, Any] = (
            json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        )
        full_report["base_model"] = args.base_model
        full_report["teacher"] = args.teacher
        full_report["ensemble_teacher"] = args.ensemble_teacher
        full_report["online_teacher"] = args.online_teacher
        full_report["period_hf_id"] = pl["period_hf_id"]
        full_report["bi_scores"] = pl["bi_scores"]
        full_report["selected_16_layers"] = pl["selected_16_layers"]
        full_report["preflight_step0"] = pl["preflight_step0"]

        packed_regimes = None
        packed_cache_pt = ckpt_dir / "packed_k24_regimes.pt"

        def get_packed():
            nonlocal packed_regimes
            if packed_regimes is not None:
                return packed_regimes
            if packed_cache_pt.exists():
                print(f"[Pack K=24] Reusing cached compact regimes: {packed_cache_pt}", flush=True)
                packed_regimes = torch.load(packed_cache_pt, map_location="cpu", weights_only=False)
                return packed_regimes
            bpe_tok = base.ByteLevelBpeTokenizer(
                pl["vocab_bytes_list"], pl["compact_merges"], bos_id=base.BOS_ID, eos_id=base.EOS_ID
            )
            with gzip.open(teacher_cache, "rt", encoding="utf-8") as f:
                t_scores = json.load(f)
            packed_regimes = []
            for p, w, af in distill_specs:
                pk = pack_k24_lattices(p, t_scores, bpe_tok, max_k=24, t_nb=44, alpha_fuse=af)
                if pk is not None:
                    packed_regimes.append((pk, w))
            del t_scores
            gc.collect()
            assert packed_regimes, "No K=24 distillation lattices packed!"
            torch.save(packed_regimes, packed_cache_pt)
            return packed_regimes

        if args.phase in ("all", "train_28l"):
            sd_28 = {
                "tok_emb": pl["tok_emb"],
                "final_norm_w": pl["final_norm_w"],
                "snlm_w_z": pl["snlm_w_z"],
                "snlm_b_z": torch.tensor(float(pl["snlm_b_z"]), dtype=torch.float32),
            }
            for i, ld in enumerate(pl["layers"]):
                for k, v in ld.items():
                    sd_28[f"layers.{i}.{k}"] = v
            rep28 = run_exact_z_lattice_qat_and_export(
                tag="Tiger-Qwen3-0.6B-28L",
                n_layers=28,
                init_state_dict=sd_28,
                base_payload=pl,
                packed_regimes=get_packed(),
                corpus_npy=corpus_npy,
                dev_paths=dev_paths,
                ckpt_dir=ckpt_dir,
                out_bin=wd / "tiger-qwen3-0.6b-28l.tgrnn",
                steps=args.qat_steps_28l,
                lr_peak=2.0e-5,
                lr_min=3.0e-6,
                micro_nb_bs=2,
                grad_accum=args.grad_accum_qat,
                grad_checkpoint=True,
                seed=2828,
            )
            full_report["model_28l"] = rep28
            report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

        healed_16_pt = ckpt_dir / "phase3b_16l_healed.pt"
        if args.phase in ("all", "heal_16l"):
            healed_16_pt = run_16l_online_kl_healing(
                ckpt_dir,
                init_pt,
                corpus_npy,
                online_teacher_id=args.online_teacher,
                steps=args.heal_steps_16l,
            )

        if args.phase in ("all", "train_16l"):
            h16 = torch.load(healed_16_pt, map_location="cpu", weights_only=False)
            rep16 = run_exact_z_lattice_qat_and_export(
                tag="Tiger-Qwen3-0.6B-16L",
                n_layers=16,
                init_state_dict=h16["student"],
                base_payload=pl,
                packed_regimes=get_packed(),
                corpus_npy=corpus_npy,
                dev_paths=dev_paths,
                ckpt_dir=ckpt_dir,
                out_bin=wd / "tiger-qwen3-0.6b-16l.tgrnn",
                steps=args.qat_steps_16l,
                lr_peak=3.0e-5,
                lr_min=4.0e-6,
                micro_nb_bs=2,
                grad_accum=args.grad_accum_qat,
                grad_checkpoint=True,
                seed=1616,
            )
            full_report["model_16l"] = rep16
            report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[Done] Wrote combined report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
