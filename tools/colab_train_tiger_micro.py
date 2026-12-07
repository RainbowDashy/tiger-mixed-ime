#!/usr/bin/env python3
"""Colab GPU PyTorch trainer, STE int8 QAT distiller, and `TGRNN01` exporter for `Tiger-Micro-4L`."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse, gzip, json, math, random, sys, tarfile, tempfile, time
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import load_hf_token_silently, open_maybe_gz, score_queries_to_resumable_cache  # noqa: E402
from tgrnn01_common import (  # noqa: E402
    EOS_ID,
    PAD_ID,
    PARITY_32_CASES,
    NumpyTgrnn01Reader,
    TigerMicroConfig,
    build_char2id,
    build_pretrain_dataset,
    build_tiger_2code_confusion_table,
    build_vocab,
    calibrate_on_dev,
    collect_distill_queries,
    collect_framed_eval_candidates,
    evaluate_split,
    evaluate_teacher_baseline,
    extract_eval_splits,
    frame_sequence,
    load_distill_nbest_lists,
    load_nbest_rows,
    patch_tgrnn01_calibration,
    run_tgrnn01_base_self_test,
    synthesize_tiger_confusion_pairs,
    write_tgrnn01_from_arrays,
)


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
            self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
            return F.linear(x, ste_quant_per_row(self.weight) if qat else self.weight, self.bias)

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

    class TransformerBlock(nn.Module):
        def __init__(self, c: TigerMicroConfig) -> None:
            super().__init__()
            self.c, hd = c, c.head_dim
            self.attn_norm, self.ffn_norm = RMSNorm(c.d_model, c.rms_eps), RMSNorm(c.d_model, c.rms_eps)
            self.w_q, self.w_k, self.w_v = QLinear(c.d_model, c.n_heads * hd), QLinear(c.d_model, c.n_kv_heads * hd), QLinear(c.d_model, c.n_kv_heads * hd)
            self.w_o = QLinear(c.n_heads * hd, c.d_model)
            self.w_gate, self.w_up, self.w_down = QLinear(c.d_model, c.d_ff), QLinear(c.d_model, c.d_ff), QLinear(c.d_ff, c.d_model)
            res_std = 0.02 / math.sqrt(2.0 * c.n_layers)
            nn.init.normal_(self.w_o.weight, mean=0.0, std=res_std)
            nn.init.normal_(self.w_down.weight, mean=0.0, std=res_std)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, causal_mask: torch.Tensor, qat: bool) -> torch.Tensor:
            b, t_len, d = x.shape
            c, hd, half = self.c, self.c.head_dim, self.c.head_dim // 2
            h = self.attn_norm(x)
            q = self.w_q(h, qat).view(b, t_len, c.n_heads, hd).transpose(1, 2)
            k = self.w_k(h, qat).view(b, t_len, c.n_kv_heads, hd).transpose(1, 2)
            v = self.w_v(h, qat).view(b, t_len, c.n_kv_heads, hd).transpose(1, 2)
            q = torch.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
            k = torch.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)
            if c.kv_group > 1:
                k, v = k.repeat_interleave(c.kv_group, dim=1), v.repeat_interleave(c.kv_group, dim=1)
            attn_probs = F.softmax((torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(hd))) + causal_mask[:t_len, :t_len]).float(), dim=-1).to(q.dtype)
            x = x + self.w_o(torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(b, t_len, d), qat)
            h2 = self.ffn_norm(x)
            return x + self.w_down(F.silu(self.w_gate(h2, qat)) * self.w_up(h2, qat), qat)

    class TigerMicro4L(nn.Module):
        def __init__(self, c: TigerMicroConfig) -> None:
            super().__init__()
            self.cfg, self.qat_enabled = c, False
            self.tok_emb = nn.Parameter(torch.empty(c.vocab_size, c.d_model))
            nn.init.normal_(self.tok_emb, mean=0.0, std=0.02)
            self.layers = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
            self.final_norm = RMSNorm(c.d_model, c.rms_eps)
            self.lm_head = QLinear(c.d_model, c.vocab_size, bias=True)
            self.snlm_w_z = nn.Parameter(torch.zeros(c.d_model))
            self.snlm_b_z = nn.Parameter(torch.tensor([math.log(float(c.vocab_size))], dtype=torch.float32))
            inv_freq = 1.0 / (c.rope_theta ** (2.0 * torch.arange(c.head_dim // 2, dtype=torch.float32) / float(c.head_dim)))
            angles = torch.arange(c.max_seq_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
            self.register_buffer("rope_cos", torch.cos(angles)[None, None, :, :], persistent=False)
            self.register_buffer("rope_sin", torch.sin(angles)[None, None, :, :], persistent=False)
            self.register_buffer("causal_mask", torch.triu(torch.full((c.max_seq_len, c.max_seq_len), float("-inf")), diagonal=1), persistent=False)

        def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
            t_len = input_ids.shape[1]
            x = F.embedding(input_ids, ste_quant_per_row(self.tok_emb) if self.qat_enabled else self.tok_emb)
            cos, sin, mask = self.rope_cos[:, :, :t_len, :].to(x.dtype), self.rope_sin[:, :, :t_len, :].to(x.dtype), self.causal_mask[:t_len, :t_len].to(x.dtype)
            for layer in self.layers:
                x = layer(x, cos, sin, mask, self.qat_enabled)
            return self.final_norm(x)

        def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h_final = self.forward_hidden(input_ids)
            return self.lm_head(h_final, self.qat_enabled), F.linear(h_final, self.snlm_w_z.unsqueeze(0), self.snlm_b_z)

        def forward_snlm_targets(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            h_f = self.forward_hidden(input_ids).float()
            lm_w = ste_quant_per_row(self.lm_head.weight) if self.qat_enabled else self.lm_head.weight
            z_tgt = (h_f * F.embedding(targets, lm_w).float()).sum(dim=-1) + F.embedding(targets, self.lm_head.bias.unsqueeze(-1)).squeeze(-1).float()
            return z_tgt - F.linear(h_f, self.snlm_w_z.float().unsqueeze(0), self.snlm_b_z.float()).squeeze(-1)

        def export_tensors(self) -> dict[str, Any]:
            np_f = lambda t: t.detach().float().cpu().numpy()
            out: dict[str, Any] = {
                "tok_emb": np_f(self.tok_emb), "final_norm_w": np_f(self.final_norm.weight),
                "lm_head": np_f(self.lm_head.weight), "lm_bias": np_f(self.lm_head.bias),
                "snlm_w_z": np_f(self.snlm_w_z), "snlm_b_z": np_f(self.snlm_b_z),
            }
            for l, ly in enumerate(self.layers):
                out.update({
                    f"layers.{l}.attn_norm_w": np_f(ly.attn_norm.weight), f"layers.{l}.ffn_norm_w": np_f(ly.ffn_norm.weight),
                    **{f"layers.{l}.{k}": np_f(getattr(ly, k).weight) for k in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")},
                })
            return out

    return TigerMicro4L(cfg)


def compute_pretrain_loss(logits, pred_log_z, targets, pad_id: int = PAD_ID) -> tuple[Any, dict[str, float]]:
    import torch  # type: ignore[import-not-found]

    b, t_len, v = logits.shape
    flat_logits, flat_targets, flat_pred_z = logits.reshape(b * t_len, v).float(), targets.reshape(b * t_len), pred_log_z.reshape(b * t_len).float()
    valid = flat_targets != pad_id
    n_valid = valid.sum().clamp(min=1)
    ln_z = torch.logsumexp(flat_logits, dim=-1)
    tgt_z = flat_logits.gather(1, flat_targets.clamp(min=0).unsqueeze(1)).squeeze(1)
    loss_ce, loss_mse, loss_reg = ((ln_z - tgt_z) * valid).sum() / n_valid, ((flat_pred_z - ln_z.detach()).pow(2) * valid).sum() / n_valid, (ln_z.pow(2) * valid).sum() / n_valid
    mae_z = ((flat_pred_z.detach() - ln_z.detach()).abs() * valid).sum() / n_valid
    return loss_ce + 0.5 * loss_mse + 0.05 * loss_reg, {"ce": float(loss_ce.detach().item()), "mse_z": float(loss_mse.detach().item()), "reg_z": float(loss_reg.detach().item()), "mae_z": float(mae_z.item())}


def run_phase1_score_teacher(
    distill_paths: Sequence[str | Path], out_cache_path: str | Path, teacher_id: str = "Qwen/Qwen3.5-9B-Base",
    left_anchor: str = "。，", closure_token: str = "。", batch_size: int = 64, max_k_distill: int = 8, probe_only: bool = False,
) -> dict[str, list[float]]:
    queries, total_rows = collect_distill_queries(distill_paths, left_anchor=left_anchor, max_k_distill=max_k_distill)
    print(f"[Phase 1] Loaded {total_rows} distill rows (top-{max_k_distill}) -> {len(queries)} unique queries", flush=True)
    out_p = Path(out_cache_path)
    scores = score_queries_to_resumable_cache(
        queries, out_p, teacher_id=teacher_id, batch_size=batch_size,
        left_anchor=left_anchor, closure_token=closure_token,
        probe_only=probe_only, cleanup_hf_glob="models--Qwen*",
    )
    if not probe_only:
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"teacher": teacher_id, "scores": scores}, f, ensure_ascii=False)
        os.replace(tmp, out_p)
    return scores


def run_phase2_pretrain(
    cfg: TigerMicroConfig, pretrain_npy: str | Path, ckpt_out: str | Path,
    steps: int = 5000, batch_size: int = 512, lr_max: float = 3e-3, lr_min: float = 3e-4, warmup_steps: int = 200, seed: int = 42,
):
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    data = np.load(pretrain_npy, mmap_mode="r")
    n_rows, seq_l = data.shape
    model = build_torch_model(cfg).to(device)
    print(f"[Phase 2] Pretraining Tiger-Micro-4L ({sum(p.numel() for p in model.parameters()):,} params) on {n_rows}x{seq_l} for {steps} steps", flush=True)

    decay = [p for _, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for _, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}], lr=lr_max, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        lr = lr_max * (step / warmup_steps) if step <= warmup_steps else lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * ((step - warmup_steps) / max(1, steps - warmup_steps))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch = torch.from_numpy(np.array(data[rng.integers(0, n_rows, size=batch_size)], dtype=np.int64)).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, pred_log_z = model(batch[:, :-1])
            loss, stats = compute_pretrain_loss(logits, pred_log_z, batch[:, 1:])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 500 == 0 or step == 1 or step == steps:
            print(f"[Phase 2] step {step:5d}/{steps} | lr={lr:.2e} | loss={loss.item():.4f} (ce={stats['ce']:.4f}, mae_z={stats['mae_z']:.3f}) | {time.perf_counter()-t0:.1f}s", flush=True)

    ckpt_p = Path(ckpt_out)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_p)
    return model


def score_padded_snlm_batch(model, seqs: list[list[int]], ctx_lens: list[int], include_eos: list[bool], device, eos_w: float = 0.5):
    import torch  # type: ignore[import-not-found]

    bsz, max_l = len(seqs), max(len(s) for s in seqs)
    ids = torch.full((bsz, max_l), PAD_ID, dtype=torch.long, device=device)
    weights = torch.zeros((bsz, max_l - 1), dtype=torch.float32, device=device)
    for r, (seq, clen, has_eos) in enumerate(zip(seqs, ctx_lens, include_eos)):
        ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        start, end = max(0, clen - 1), len(seq) - 1
        if end > start:
            weights[r, start:end] = 1.0
            if has_eos and seq[-1] == EOS_ID:
                weights[r, end - 1] = eos_w
    return (model.forward_snlm_targets(ids[:, :-1], ids[:, 1:]) * weights).sum(dim=-1)


def score_nbest_rows_torch(
    model, rows: Sequence[dict[str, Any]], char2id: dict[str, int],
    max_seq_len: int = 64, top_k: int = 8, batch_size: int = 256,
) -> dict[tuple[str, str, bool], tuple[float, float]]:
    import torch  # type: ignore[import-not-found]

    device = next(model.parameters()).device
    model.eval()
    prev_qat, model.qat_enabled = model.qat_enabled, True
    framed = sorted(collect_framed_eval_candidates(rows, char2id, max_seq_len, top_k), key=lambda x: len(x[1]))
    out: dict[tuple[str, str, bool], tuple[float, float]] = {}
    with torch.inference_mode():
        for i in range(0, len(framed), batch_size):
            batch = framed[i : i + batch_size]
            max_l = max(len(x[1]) for x in batch)
            if max_l < 2:
                for k, _, _, _ in batch:
                    out[k] = (0.0, 0.0)
                continue
            ids = torch.full((len(batch), max_l), PAD_ID, dtype=torch.long, device=device)
            for r_i, (_, seq, _, _) in enumerate(batch):
                ids[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            step_lps = model.forward_snlm_targets(ids[:, :-1], ids[:, 1:]).cpu().tolist()
            for r_i, (k, seq, clen, tlen) in enumerate(batch):
                if tlen == 0 or len(seq) < 2:
                    out[k] = (0.0, 0.0)
                else:
                    lps = step_lps[r_i][clen - 1 : len(seq) - 1]
                    out[k] = (float(sum(lps[:-1])), float(lps[-1])) if (k[2] and seq[-1] == EOS_ID and lps) else (float(sum(lps)), 0.0)
    model.qat_enabled = prev_qat
    return out


def run_phase3_qat_distill(
    model, cfg: TigerMicroConfig, vocab: Sequence[str], pretrain_npy: str | Path, clean_sents_path: str | Path,
    distill_paths: Sequence[str | Path], teacher_scores: dict[str, list[float]], tigress_dict_path: str | Path,
    zh_lm_path: str | Path, dev_bundle_3g_path: str | Path | None, ckpt_out: str | Path,
    steps: int = 3000, pretrain_bs: int = 384, nbest_bs: int = 32, synth_bs: int = 128,
    lr_max: float = 5e-4, lr_min: float = 2e-5, kd_temp: float = 1.5, seed: int = 42,
):
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    device = next(model.parameters()).device
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    char2id = build_char2id(vocab)
    model.qat_enabled = True
    pre_data = np.load(pretrain_npy, mmap_mode="r")
    n_pre = pre_data.shape[0]
    nbest_groups = load_distill_nbest_lists(distill_paths, teacher_scores, char2id, max_seq_len=cfg.max_seq_len, max_k=cfg.top_k_rerank)
    assert nbest_groups, "No N-best distillation groups loaded"
    char2code, code2chars = build_tiger_2code_confusion_table(tigress_dict_path, zh_lm_path, char2id)
    synth_pairs = synthesize_tiger_confusion_pairs(clean_sents_path, char2code, code2chars, char2id, max_seq_len=cfg.max_seq_len, num_pairs=80_000, seed=seed)

    decay = [p for _, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for _, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.02}, {"params": nodecay, "weight_decay": 0.0}], lr=lr_max, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    rng, py_rng = np.random.default_rng(seed + 7), random.Random(seed + 7)
    best_dev_acc, best_state, t0 = -1.0, None, time.perf_counter()
    dev_rows = load_nbest_rows(dev_bundle_3g_path) if dev_bundle_3g_path and Path(dev_bundle_3g_path).exists() else []

    model.train()
    for step in range(1, steps + 1):
        lr = lr_max * (step / 150) if step <= 150 else lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * ((step - 150) / max(1, steps - 150))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        p_batch = torch.from_numpy(np.array(pre_data[rng.integers(0, n_pre, size=pretrain_bs)], dtype=np.int64)).to(device, non_blocking=True)
        flat_seqs, flat_clens, flat_eos, group_slices = [], [], [], []
        for _ in range(nbest_bs):
            g = nbest_groups[py_rng.randrange(len(nbest_groups))]
            s0 = len(flat_seqs)
            flat_seqs.extend(g["seqs"])
            flat_clens.extend(g["ctx_lens"])
            flat_eos.extend(g["include_eos"])
            group_slices.append((s0, len(flat_seqs), g))

        s_pos_seqs = [synth_pairs[py_rng.randrange(len(synth_pairs))] for _ in range(synth_bs)] if synth_pairs else []
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, pred_log_z = model(p_batch[:, :-1])
            loss_pre, pre_stats = compute_pretrain_loss(logits, pred_log_z, p_batch[:, 1:])
            student_nbest_scores = score_padded_snlm_batch(model, flat_seqs, flat_clens, flat_eos, device=device, eos_w=0.5)
            kd_losses, margin_losses, scale_losses = [], [], []
            for s0, s1, g in group_slices:
                s_vec, t_vec = student_nbest_scores[s0:s1], torch.tensor(g["t_scores"], dtype=torch.float32, device=device)
                kd_losses.append(F.kl_div(F.log_softmax(s_vec / kd_temp, dim=0), F.softmax(t_vec / kd_temp, dim=0), reduction="sum") * (kd_temp * kd_temp) * g["weight"])
                scale_losses.append(F.smooth_l1_loss(s_vec - s_vec[0].detach(), t_vec - t_vec[0], beta=2.0))
                if (gi := g["gold_idx"]) >= 0 and s_vec.numel() >= 2:
                    margin_losses.append(F.relu(1.5 - (s_vec[gi] - torch.cat([s_vec[:gi], s_vec[gi + 1 :]]).max())) * g["weight"])

            loss_kd, loss_scale = torch.stack(kd_losses).mean(), torch.stack(scale_losses).mean()
            loss_nbest_margin = torch.stack(margin_losses).mean() if margin_losses else torch.tensor(0.0, device=device)
            if s_pos_seqs:
                both = [p[0] for p in s_pos_seqs] + [p[1] for p in s_pos_seqs]
                both_scores = score_padded_snlm_batch(model, both, [1] * len(both), [True] * len(both), device=device, eos_w=0.5)
                loss_synth = F.relu(2.0 - (both_scores[: len(s_pos_seqs)] - both_scores[len(s_pos_seqs) :])).mean()
            else:
                loss_synth = torch.tensor(0.0, device=device)
            loss = 0.35 * loss_pre + 0.65 * (loss_kd + 0.30 * loss_nbest_margin + 0.25 * loss_synth + 0.05 * loss_scale)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 300 == 0 or step == 1 or step == steps:
            print(f"[Phase 3 QAT] step {step:4d}/{steps} | lr={lr:.2e} | tot={loss.item():.4f} (pre={loss_pre.item():.4f} mae_z={pre_stats['mae_z']:.3f} kd={loss_kd.item():.4f}) | {time.perf_counter()-t0:.1f}s", flush=True)
        if dev_rows and (step % 600 == 0 or step == steps):
            dev_scores = score_nbest_rows_torch(model, dev_rows, char2id, cfg.max_seq_len, cfg.top_k_rerank, batch_size=256)
            ev = evaluate_split(dev_rows, dev_scores, alpha=0.55, eos_w=0.5, gate_tau=math.inf, top_k=cfg.top_k_rerank)
            print(f"[Phase 3 Val] step {step}: chime_dev_3g_std Cur@1={ev['cur_at_1']*100:.2f}% -> Micro4L={ev['rerank_at_k']*100:.2f}%", flush=True)
            if ev["rerank_at_k"] >= best_dev_acc:
                best_dev_acc, best_state = ev["rerank_at_k"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_p = Path(ckpt_out)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_p)
    return model


def verify_numpy_torch_parity(model, tgrnn_path: str | Path, vocab: Sequence[str], test_cases: Sequence[tuple[str, str, bool]], tol: float = 1e-4) -> float:
    import torch  # type: ignore[import-not-found]

    reader, char2id, device = NumpyTgrnn01Reader(tgrnn_path), build_char2id(vocab), next(model.parameters()).device
    model.eval()
    model.qat_enabled = True
    max_diff = 0.0
    with torch.inference_mode():
        for hist, text, inc_eos in test_cases:
            np_text_ll, np_eos_lp, np_cand_ll = reader.score_sequence(hist, text, include_eos=inc_eos)
            seq, clen, tlen = frame_sequence(hist, text, char2id, max_seq_len=reader.cfg.max_seq_len, include_eos=inc_eos)
            if tlen == 0 or len(seq) < 2:
                pt_text_ll = pt_eos_lp = pt_cand_ll = 0.0
            else:
                ids = torch.tensor([seq], dtype=torch.long, device=device)
                sl = model.forward_snlm_targets(ids[:, :-1], ids[:, 1:])[0].cpu().tolist()[clen - 1 : len(seq) - 1]
                pt_cand_ll = float(sum(sl))
                pt_text_ll, pt_eos_lp = (float(sum(sl[:-1])), float(sl[-1])) if (inc_eos and seq[-1] == EOS_ID and sl) else (pt_cand_ll, 0.0)
            max_diff = max(max_diff, abs(np_text_ll - pt_text_ll), abs(np_eos_lp - pt_eos_lp), abs(np_cand_ll - pt_cand_ll))
    assert max_diff < tol, f"Parity check FAILED: max_abs_diff={max_diff} >= {tol}"
    return max_diff


def run_phase4_eval_and_export(
    model, cfg: TigerMicroConfig, vocab: Sequence[str], bundle_tar_path: str | Path, teacher_ensemble_cache: str | Path,
    out_tgrnn_path: str | Path, out_report_path: str | Path, fusion_mode: str = "rust_additive",
) -> dict[str, Any]:
    nbytes = write_tgrnn01_from_arrays(out_tgrnn_path, cfg, vocab, model.export_tensors())
    max_diff = verify_numpy_torch_parity(model, out_tgrnn_path, vocab, PARITY_32_CASES, tol=1e-4)
    split_names = ["chime_dev_3g_std", "chime_dev_3g_2code", "chime_dev_5g_2code", "chime_holdout_3g_std", "wanxiang_3g_std", "hufu100_3g_std", "chime_holdout_3g_2code", "chime_holdout_5g_2code"]
    splits, all_rows = extract_eval_splits(bundle_tar_path, Path(out_tgrnn_path).parent / "_nbest_eval_splits", split_names)
    all_scores = score_nbest_rows_torch(model, all_rows, build_char2id(vocab), cfg.max_seq_len, cfg.top_k_rerank, batch_size=256)
    alpha_3g, eos_w_3g, gate_tau_3g, cal_3g = calibrate_on_dev(splits["chime_dev_3g_std"], all_scores, top_k=cfg.top_k_rerank, fusion_mode=fusion_mode)
    alpha_5g, eos_w_5g, gate_tau_5g, cal_5g = calibrate_on_dev(splits["chime_dev_5g_2code"], all_scores, top_k=cfg.top_k_rerank, fusion_mode=fusion_mode)
    patch_tgrnn01_calibration(out_tgrnn_path, alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g)

    teacher_params = {"3g_std": (0.60, 0.85, 0.0), "3g_2code": (0.60, 2.00, 3.5), "5g_2code": (0.90, 1.50, 4.0)}
    report_splits: dict[str, Any] = {}
    for name, rows in splits.items():
        is_5g = "_5g_" in name
        a, ew, tau = (alpha_5g, eos_w_5g, gate_tau_5g) if is_5g else (alpha_3g, eos_w_3g, gate_tau_3g)
        ev = evaluate_split(rows, all_scores, alpha=a, eos_w=ew, gate_tau=tau, top_k=cfg.top_k_rerank, fusion_mode=fusion_mode)
        ta, tb, tg = teacher_params["5g_2code" if is_5g else ("3g_2code" if "2code" in name else "3g_std")]
        if t_ev := evaluate_teacher_baseline(rows, teacher_ensemble_cache, top_k=cfg.top_k_rerank, alpha=ta, beta=tb, gamma=tg):
            ev.update(t_ev)
        report_splits[name] = ev
        print(f"[Report] {name:24s} | Stage1={ev['cur_at_1']*100:6.2f}% | Micro4L={ev['rerank_at_k']*100:6.2f}% | Gated={ev['gated_at_k']*100:6.2f}%", flush=True)

    report = {
        "model": "Tiger-Micro-4L", "format": "TGRNN01", "fusion_mode": fusion_mode, "tgrnn_bytes": nbytes, "numpy_torch_max_abs_diff": max_diff,
        "architecture": {k: getattr(cfg, k) for k in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "rope_theta", "rms_eps", "top_k_rerank")},
        "calibration": {"alpha_3g": alpha_3g, "eos_w_3g": eos_w_3g, "gate_tau_3g": gate_tau_3g, "alpha_5g": alpha_5g, "eos_w_5g": eos_w_5g, "gate_tau_5g": gate_tau_5g, "dev_3g_curve": cal_3g["tau_curve"], "dev_5g_curve": cal_5g["tau_curve"]},
        "splits": report_splits,
    }
    rep_p = Path(out_report_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_self_test() -> None:
    t0 = time.perf_counter()
    vocab, tiny_cfg = run_tgrnn01_base_self_test()
    try:
        import numpy as _np  # noqa: F401
        import torch  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory() as td:
            torch.manual_seed(0)
            model = build_torch_model(tiny_cfg)
            model.qat_enabled = True
            p2 = Path(td) / "tiny_torch.tgrnn"
            write_tgrnn01_from_arrays(p2, tiny_cfg, vocab, model.export_tensors())
            diff = verify_numpy_torch_parity(model, p2, vocab, [("", "今天天气真不错", True), ("今天", "天气真不错", False), ("", "Rust 1.85", True)], tol=1e-4)
            print(f"[Self-Test] Full PyTorch QAT <-> NumPy parity PASS (max_abs_diff={diff:.2e})")
    except ImportError:
        print("[Self-Test] Pure-Python binary/tokenization/framing checks PASS (numpy/torch absent locally)")
    print(f"[Self-Test] ALL PASS in {time.perf_counter()-t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiger-Micro-4L Colab GPU Trainer & TGRNN01 Exporter")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--phase", choices=["all", "score_teacher", "pretrain", "qat", "eval_export"], default="all")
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
    load_hf_token_silently(wd / ".hf.env")
    ckpt_dir = wd / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = TigerMicroConfig()
    zh_lm, tigress_dict, blocklist = wd / "zh_lm.tsv", wd / "tigress.dict.yaml", wd / "eval_decontam_blocklist.json.gz"
    distill_std, distill_2c = wd / "distill_hufu_3g_std.jsonl.gz", wd / "distill_hufu_3g_2code.jsonl.gz"
    bundle_tar, teacher_ens = wd / "tiger_nbest_colab_bundle.tar.gz", wd / "scores_ensemble_top2_q14_q35.json.gz"

    vocab_path = ckpt_dir / "vocab_8192.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8")) if vocab_path.exists() else build_vocab(zh_lm, tigress_dict, cfg.vocab_size)
    if not vocab_path.exists():
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    teacher_cache = ckpt_dir / "scores_hufu_qwen35.json.gz"
    pretrain_npy, clean_sents = ckpt_dir / "pretrain_tokens.npy", ckpt_dir / "clean_sents.txt.gz"
    pretrain_ckpt, qat_ckpt = ckpt_dir / "tiger_micro_4l_pretrain.pt", ckpt_dir / "tiger_micro_4l_qat.pt"

    if args.phase in ("all", "score_teacher"):
        run_phase1_score_teacher([distill_std, distill_2c], teacher_cache, teacher_id=args.teacher, batch_size=args.teacher_bs, max_k_distill=args.max_k_distill, probe_only=args.probe_only)

    model = None
    if args.phase in ("all", "pretrain"):
        build_pretrain_dataset(vocab, blocklist, pretrain_npy, clean_sents, target_rows=args.pretrain_rows, pack_len=48)
        model = run_phase2_pretrain(cfg, pretrain_npy, pretrain_ckpt, steps=args.pretrain_steps)

    if args.phase in ("all", "qat"):
        import torch  # type: ignore[import-not-found]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            model = build_torch_model(cfg).to(device)
            model.load_state_dict(torch.load(pretrain_ckpt, map_location=device)["state_dict"])
        with open_maybe_gz(teacher_cache, "rt") as f:
            raw_tc = json.load(f)
        t_scores = raw_tc["scores"] if isinstance(raw_tc, dict) and "scores" in raw_tc else raw_tc
        dev_3g = ckpt_dir / "chime_dev_3g_std.jsonl.gz"
        if not dev_3g.exists() and bundle_tar.exists():
            with tarfile.open(bundle_tar, "r:gz") as tf:
                for m in tf.getmembers():
                    if Path(m.name).name == "chime_dev_3g_std.jsonl.gz" and (ef := tf.extractfile(m)) is not None:
                        dev_3g.write_bytes(ef.read())
                        break
        model = run_phase3_qat_distill(model, cfg, vocab, pretrain_npy, clean_sents, [distill_std, distill_2c], t_scores, tigress_dict, zh_lm, dev_3g, qat_ckpt, steps=args.qat_steps)

    if args.phase in ("all", "eval_export"):
        import torch  # type: ignore[import-not-found]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            model = build_torch_model(cfg).to(device)
            model.load_state_dict(torch.load(qat_ckpt, map_location=device)["state_dict"])
        run_phase4_eval_and_export(model, cfg, vocab, bundle_tar, teacher_ens, wd / "tiger-micro-4l.tgrnn", wd / "track2_micro4l_report.json", fusion_mode=args.fusion_mode)


if __name__ == "__main__":
    main()
