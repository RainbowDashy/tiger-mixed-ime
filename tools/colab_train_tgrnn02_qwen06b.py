#!/usr/bin/env python3
"""Colab GPU trainer for intact-width `Qwen3-0.6B` Stage-2 SLMs (`TGRNN02` + `FLAG_EXACT_LOG_Z`)."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, gc, gzip, json, math, struct, sys, tempfile, time
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import char_edit_distance, is_contaminated, load_decontam_blocklist, load_hf_token_silently  # noqa: E402
from tgrnn02_common import (  # noqa: E402
    ARCH_FLAGS_EXACT_Z, BOS_ID, EOS_ID, FLAG_EXACT_LOG_Z, HEADER_SIZE, PAD_ID,
    ByteLevelBpeTokenizer, NumpyTgrnn02ExactZReader, Tgrnn02Config,
    apply_calibrated_tgrnn02_params, build_or_load_bpe_corpus, build_student_module,
    collect_tgrnn02_distill_queries, compact_qwen3_bpe_and_init, eval_and_calibrate_tgrnn02,
    get_compute_dtype, is_t4_or_low_vram, make_synthetic_tgrnn02_weights, normalize_bpe_text,
    np, pack_nbest_lattices, resolve_chime_dev_paths, run_online_kl_distill,
    score_nbest_with_teacher, write_tgrnn02_binary,
)

PREFLIGHT_SANITY_PAIRS: list[tuple[str, str]] = [
    ("盛了一碗米饭", "成了一碗米饭"), ("锁粒度过粗", "钻粒度过粗"),
    ("搬了一把椅子过来", "拉了一把椅子过来"), ("寄了一个快递包裹", "完了一个快递包裹"),
    ("一行白鹭上青天", "一行扫路上青天"),
]


def make_qwen06b_config(n_layers: int = 28) -> Tgrnn02Config:
    assert 1 <= n_layers <= 32
    return Tgrnn02Config(
        vocab_size=32768, d_model=1024, n_layers=n_layers, n_heads=16, n_kv_heads=8, head_dim=128,
        d_ff=3072, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24,
        bos_id=BOS_ID, eos_id=EOS_ID, bos_first_tok_scale=1.0, arch_flags=ARCH_FLAGS_EXACT_Z,
        bo_gate_3g=0.0, bo_gate_5g=1.10, bo_gate_5g_2code=1.40,
    )


def run_phase1_init_and_bi(
    ckpt_dir: Path, tigress_dict_path: Path, zh_lm_path: Path, en_lexicon_path: Path | None,
    blocklist_gz: Path, hufu_decontam_txt: Path | None, base_model_id: str = "Qwen/Qwen3-0.6B-Base",
) -> Path:
    import torch

    init_pt = ckpt_dir / "phase1_qwen06b_intact.pt"
    if init_pt.exists() and "selected_16_layers" in torch.load(init_pt, map_location="cpu", weights_only=False):
        print(f"[Phase 1] Reusing intact Qwen3-0.6B init checkpoint: {init_pt}", flush=True)
        return init_pt

    cfg28 = make_qwen06b_config(n_layers=28)
    compact_qwen3_bpe_and_init(
        init_pt, cfg28, tigress_dict_path, zh_lm_path, en_lexicon_path=en_lexicon_path,
        base_model_id=base_model_id, top_cjk_chars=9500, top_en_words=3500,
        cjk_merges_first=True, use_period_bos_eos=True, svd_project=False,
    )
    payload = torch.load(init_pt, map_location="cpu", weights_only=False)
    bpe_tok = ByteLevelBpeTokenizer(payload["vocab_bytes_list"], payload["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    device, cdtype = ("cuda" if torch.cuda.is_available() else "cpu"), get_compute_dtype()
    st = build_student_module(payload, cfg28).to(device).eval()

    @torch.inference_mode()
    def score_pair(model_st, text: str, qat: bool, dt=torch.float32) -> tuple[float, float, float]:
        fseq, clen, _ = bpe_tok.frame_sequence("", text, max_seq_len=64, include_eos=True)
        ids, amask = torch.tensor([fseq], dtype=torch.long, device=device), torch.zeros((1, len(fseq) - 1), dtype=torch.bool, device=device)
        amask[0, clen - 1 :] = True
        rel = model_st.exact_z_active_logprobs(ids[:, :-1], ids[:, 1:], amask, qat=qat, compute_dtype=dt)[0, clen - 1 :].cpu().numpy()
        core_10 = float(np.sum(rel[:-1]))
        return core_10, (float(0.85 * rel[0] + np.sum(rel[1:-1])) if len(rel) >= 2 else core_10), float(rel[-1])

    preflight_results: dict[str, list[dict[str, Any]]] = {"fp32": [], "e8_l4_ptq": [], "e8_l4_cdtype": []}
    for mode_name, use_qat, dt in [("fp32", False, torch.float32), ("e8_l4_ptq", True, torch.float32), ("e8_l4_cdtype", True, cdtype)]:
        pass_10 = pass_085 = 0
        for good, bad in PREFLIGHT_SANITY_PAIRS:
            g10, g85, _ = score_pair(st, good, qat=use_qat, dt=dt)
            b10, b85, _ = score_pair(st, bad, qat=use_qat, dt=dt)
            assert math.isfinite(g10) and math.isfinite(b10)
            pass_10 += int(g10 > b10)
            pass_085 += int(g85 > b85)
            preflight_results[mode_name].append({"good": good, "bad": bad, "good_core_10": round(g10, 4), "bad_core_10": round(b10, 4), "margin_10": round(g10 - b10, 4), "margin_085": round(g85 - b85, 4)})
        assert pass_085 == 5 and pass_10 >= 4, f"Step-0 preflight FAILED ({mode_name}): {pass_10}/5, {pass_085}/5"

    bl_lines, bl_5g = load_decontam_blocklist(blocklist_gz)
    probe_sents: list[str] = []
    if hufu_decontam_txt is not None and hufu_decontam_txt.exists():
        for line in hufu_decontam_txt.read_text(encoding="utf-8").splitlines():
            if 8 <= len(s := normalize_bpe_text(line)) <= 32 and not is_contaminated(s, bl_lines, bl_5g):
                probe_sents.append(s)
                if len(probe_sents) >= 512:
                    break
    if len(probe_sents) < 64:
        probe_sents.extend([p[0] for p in PREFLIGHT_SANITY_PAIRS] * 16)

    bi_sum, bi_cnt, snlm_h_list, snlm_z_list = torch.zeros(28, dtype=torch.float64, device=device), 0.0, [], []
    with torch.inference_mode():
        emb_f = st.tok_emb.float()
        for off in range(0, len(probe_sents), 32):
            seqs = [bpe_tok.frame_sequence("", s, max_seq_len=48, include_eos=True)[0] for s in probe_sents[off : off + 32]]
            ids = torch.full((len(seqs), max(len(x) for x in seqs)), PAD_ID, dtype=torch.long, device=device)
            for i, sq in enumerate(seqs):
                ids[i, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            valid = ids[:, 1:] != PAD_ID
            hf, _, layer_bi = st.forward_hidden(ids[:, :-1], qat=False, compute_dtype=cdtype, return_layer_cos=True)
            vm = valid.float()
            for li in range(28):
                bi_sum[li] += float((layer_bi[li] * vm).sum().item())
            bi_cnt += float(vm.sum().item())
            if len(snlm_h_list) < 8:
                hf_v = hf.reshape(-1, cfg28.d_model)[valid.reshape(-1)].float()[:512]
                snlm_h_list.append(hf_v.cpu())
                snlm_z_list.append(torch.logsumexp(torch.nn.functional.linear(hf_v, emb_f), dim=-1).cpu())

    bi_scores = (bi_sum / max(1.0, bi_cnt)).cpu().tolist()
    selected_16_layers = sorted([0, 1] + sorted(range(2, 26), key=lambda li: -bi_scores[li])[:12] + [26, 27])
    h_cat, z_cat = torch.cat(snlm_h_list, dim=0), torch.cat(snlm_z_list, dim=0)
    h_aug = torch.cat([h_cat, torch.ones((h_cat.shape[0], 1), dtype=torch.float32)], dim=1)
    sol = torch.linalg.solve(h_aug.T @ h_aug + 1e-2 * torch.eye(h_aug.shape[1], dtype=torch.float32), h_aug.T @ z_cat)

    payload.update({"snlm_w_z": sol[:-1].contiguous(), "snlm_b_z": float(sol[-1].item()), "bi_scores": bi_scores, "selected_16_layers": selected_16_layers, "preflight_step0": preflight_results})
    torch.save(payload, init_pt)
    del st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return init_pt


def build_hybrid_self_distill_teacher_scores(
    ckpt_dir: Path, init_pt: Path, distill_paths: Sequence[Path], max_k: int = 24,
    left_anchor: str = "。", max_rows_per_file: Sequence[int] | None = None, w_4b: float = 0.40,
) -> Path:
    import torch

    out_gz = ckpt_dir / "teacher_scores_hybrid_k24.json.gz"
    if out_gz.exists():
        return out_gz

    ext_scores: dict[str, list[float]] = {}
    for cand_p in (ckpt_dir / "teacher_scores_14b_k24.json.gz", ckpt_dir / "teacher_scores_14b_k24.partial.jsonl"):
        if not cand_p.exists():
            continue
        if cand_p.suffix == ".gz":
            with gzip.open(cand_p, "rt", encoding="utf-8") as f:
                ext_scores.update(json.load(f))
        else:
            for line in cand_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        k, v0, v1 = json.loads(line)
                        ext_scores[k] = [float(v0), float(v1)]
                    except json.JSONDecodeError:
                        continue

    pl = torch.load(init_pt, map_location="cpu", weights_only=False)
    bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    queries = collect_tgrnn02_distill_queries(distill_paths, max_k=max_k, left_anchor=left_anchor, filter_ambiguous=True, max_rows_per_file=max_rows_per_file)
    todo = sorted(
        ((k, *(fseq_clen := bpe_tok.frame_sequence(ctx[len(left_anchor) :], ctext, max_seq_len=48, include_eos=ne))[:2], ne and len(fseq_clen[0]) >= 2 and fseq_clen[0][-1] == EOS_ID) for k, (ctx, ctext, ne) in queries.items()),
        key=lambda x: len(x[1]),
    )

    st, cdtype, bs = build_student_module(pl, make_qwen06b_config(28)).cuda().eval(), get_compute_dtype(), (96 if is_t4_or_low_vram() else 192)
    scores: dict[str, list[float]] = {}
    with torch.inference_mode():
        for off in range(0, len(todo), bs):
            sub = todo[off : off + bs]
            max_l = max(2, max((len(x[1]) for x in sub), default=2))
            ids_t, amask = torch.full((len(sub), max_l), PAD_ID, dtype=torch.long, device="cuda"), torch.zeros((len(sub), max_l - 1), dtype=torch.bool, device="cuda")
            for bi, (_, sq, clen, _) in enumerate(sub):
                if len(sq) >= 2 and clen > 0:
                    ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                    amask[bi, clen - 1 : len(sq) - 1] = True
            step_lps = st.exact_z_active_logprobs(ids_t[:, :-1], ids_t[:, 1:], amask, qat=False, compute_dtype=cdtype, row_chunk=1024).cpu().numpy()
            for bi, (key, sq, clen, has_eos) in enumerate(sub):
                lps = step_lps[bi, clen - 1 : len(sq) - 1] if (len(sq) >= 2 and clen > 0) else []
                s_core = float(np.sum(lps[:-1])) if (has_eos and len(lps) >= 1) else (float(np.sum(lps)) if len(lps) else 0.0)
                s_eos = float(lps[-1]) if (has_eos and len(lps) >= 1) else 0.0
                ext = ext_scores.get(key)
                scores[key] = [round((1.0 - w_4b) * s_core + w_4b * ext[0], 5), round((1.0 - w_4b) * s_eos + w_4b * ext[1], 5)] if (ext and math.isfinite(ext[0]) and math.isfinite(ext[1])) else [round(s_core, 5), round(s_eos, 5)]

    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False)
    del st
    gc.collect()
    torch.cuda.empty_cache()
    return out_gz


def build_teacher_scores(
    ckpt_dir: Path, distill_paths: Sequence[Path], primary_teacher: str = "Qwen/Qwen3-14B-Base",
    ensemble_teacher: str = "", max_k: int = 24, batch_size: int = 96, max_rows_per_file: Sequence[int] | None = None,
) -> Path:
    c1 = score_nbest_with_teacher(ckpt_dir / "teacher_scores_14b_k24.json.gz", distill_paths, teacher_id=primary_teacher, max_k=max_k, batch_size=batch_size, left_anchor="。", filter_ambiguous=True, max_rows_per_file=max_rows_per_file)
    if not ensemble_teacher:
        return c1
    ens_gz = ckpt_dir / "teacher_scores_ens_k24.json.gz"
    if ens_gz.exists():
        return ens_gz
    c2 = score_nbest_with_teacher(ckpt_dir / "teacher_scores_ens2_k24.json.gz", distill_paths, teacher_id=ensemble_teacher, max_k=max_k, batch_size=batch_size, left_anchor="。", filter_ambiguous=True)
    with gzip.open(c1, "rt", encoding="utf-8") as f1, gzip.open(c2, "rt", encoding="utf-8") as f2:
        s1, s2 = json.load(f1), json.load(f2)
    with gzip.open(ens_gz, "wt", encoding="utf-8") as f:
        json.dump({k: ([0.5 * (v1[0] + s2[k][0]), 0.5 * (v1[1] + s2[k][1])] if k in s2 else v1) for k, v1 in s1.items()}, f, ensure_ascii=False)
    return ens_gz


def run_exact_z_lattice_qat_and_export(
    tag: str, n_layers: int, init_state_dict: dict[str, Any], base_payload: dict[str, Any],
    packed_regimes: list[tuple[dict[str, Any], float]], corpus_npy: Path, dev_paths: dict[str, Path],
    ckpt_dir: Path, out_bin: Path, steps: int = 1800, lr_peak: float = 2.5e-5, lr_min: float = 3.0e-6,
    micro_nb_bs: int = 4, grad_accum: int = 4, grad_checkpoint: bool = True, seed: int = 2026,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cfg = make_qwen06b_config(n_layers=n_layers)
    bpe_tok = ByteLevelBpeTokenizer(base_payload["vocab_bytes_list"], base_payload["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    layer_keys = ("attn_norm_w", "w_q", "w_k", "w_v", "q_norm_w", "k_norm_w", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down")
    pl_model = {
        "tok_emb": init_state_dict["tok_emb"], "final_norm_w": init_state_dict["final_norm_w"], "snlm_w_z": init_state_dict["snlm_w_z"],
        "layers": [{k: init_state_dict[f"layers.{i}.{k}"] for k in layer_keys} for i in range(n_layers)],
        "snlm_b_z": float(init_state_dict["snlm_b_z"].item()) if hasattr(init_state_dict["snlm_b_z"], "item") else float(init_state_dict["snlm_b_z"]),
    }
    bf16_cpu = lambda sd: {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v.detach().cpu()) for k, v in sd.items()}

    step0_pt, mid_pt, final_pt, resume_pt = (ckpt_dir / f"{tag}_{s}.pt" for s in ("step0", "qat_mid", "qat_final", "qat_resume"))
    st_ptq = build_student_module(pl_model, cfg).cuda().eval()
    torch.save(bf16_cpu(st_ptq.state_dict()), step0_pt)
    del st_ptq
    gc.collect()
    torch.cuda.empty_cache()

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

                ft_m, fs_m = torch.where(nb_msk, nb_s1 + alpha_f * nb_t, neg_inf), torch.where(nb_msk, nb_s1 + alpha_f * s_sc, neg_inf)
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
            pzv = F.linear(hv_p.float(), st.snlm_w_z.unsqueeze(0)).squeeze(-1) + st.snlm_b_z
            ce_acc = mz_acc = torch.zeros((), device="cuda", dtype=torch.float32)
            for off_p in range(0, hv_p.shape[0], 512):
                sl_l = F.linear(hv_p[off_p : off_p + 512], emb_p.to(hv_p.dtype)).float()
                lz = torch.logsumexp(sl_l, dim=-1)
                ce_acc = ce_acc + (lz - sl_l.gather(1, yv_p[off_p : off_p + 512].unsqueeze(1)).squeeze(1)).sum()
                mz_acc = mz_acc + (pzv[off_p : off_p + 512] - lz.detach()).pow(2).sum()
            denom_p = float(max(1, hv_p.shape[0]))
            loss_pre = (ce_acc / denom_p) + 0.35 * (mz_acc / denom_p)
            scaler.scale(0.10 * loss_pre).backward()

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            now = time.perf_counter()
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"[{tag} QAT] step {step:4d}/{steps} | ln={acc_ln:.3f} mbr={acc_mbr:.4f} hinge={acc_hinge:.3f} pre={float(loss_pre.item()):.3f} lr={lr:.2e} | {(now - t0) / 60:.1f}m", flush=True)
            if step == steps // 2:
                torch.save(bf16_cpu(st.state_dict()), mid_pt)
            if now - last_save >= 180.0:
                torch.save({"student": bf16_cpu(st.state_dict()), "step": step}, resume_pt)
                last_save = now

        torch.save(bf16_cpu(st.state_dict()), final_pt)
        resume_pt.unlink(missing_ok=True)
        del st, opt
        gc.collect()
        torch.cuda.empty_cache()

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

    best_name, best_spec, best_tuple, soup_table = "Step0-PTQ", cand_specs[0][1], (-1, -1, -1), []
    for cname, spec in cand_specs:
        st_ev = build_student_module(pl_model, cfg).cuda().eval()
        st_ev.load_state_dict(build_soup_sd(spec))
        c_2c, h_2c, n_2c, r_2c, reg_2c = eval_and_calibrate_tgrnn02(st_ev, bpe_tok, dev_paths["5g_2code"], top_k=24, is_5g=True, is_2code=True, use_exact_z=True, qat=True, bo_gate=1.40)
        c_5g, h_5g, n_5g, r_5g, reg_5g = eval_and_calibrate_tgrnn02(st_ev, bpe_tok, dev_paths["5g_std"], top_k=24, is_5g=True, is_2code=False, fixed_bos_scale=c_2c["bos_scale"], use_exact_z=True, qat=True, bo_gate=1.10)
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
    apply_calibrated_tgrnn02_params(cfg, win_entry["dev_3g_std"]["params"], win_entry["dev_5g_std"]["params"], win_entry["dev_5g_2code"]["params"], bo_5g2=1.40)
    cfg.arch_flags = ARCH_FLAGS_EXACT_Z

    st_final = build_student_module(pl_model, cfg).cuda().eval()
    st_final.load_state_dict(build_soup_sd(best_spec))
    total_bytes = write_tgrnn02_binary(out_bin, cfg, base_payload["vocab_bytes_list"], base_payload["compact_merges"], st_final.export_numpy_weights())

    reader = NumpyTgrnn02ExactZReader(out_bin)
    assert reader.use_exact_log_z and reader.head_dim == 128 and reader.arch_flags == 63
    pl_dq = {"tok_emb": torch.from_numpy(reader.tok_emb.copy()), "layers": [{k: torch.from_numpy(v.copy()) for k, v in l.items()} for l in reader.layers], "final_norm_w": torch.from_numpy(reader.final_norm_w.copy()), "snlm_w_z": torch.from_numpy(reader.snlm_w_z.copy()), "snlm_b_z": float(reader.snlm_b_z)}
    st_dq, max_diff = build_student_module(pl_dq, cfg).cuda().eval(), 0.0
    with torch.inference_mode():
        for hist, cand in [("", "盛了一碗米饭"), ("", "成了一碗米饭"), ("", "我们在 macOS 上用 Rust 开发虎码输入法"), ("上次聊过，", "锁粒度过粗")]:
            np_ll, np_eos = reader.score_candidate(hist, cand, include_eos=True)
            fseq, clen, hempty = bpe_tok.frame_sequence(hist, cand, max_seq_len=64, include_eos=True)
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
        "tgrnn_bytes": total_bytes, "winner": best_name, "soup_candidates": soup_table,
        "numpy_pytorch_exact_z_max_abs_diff": max_diff, "dev_3g_std": win_entry["dev_3g_std"],
        "dev_5g_std": win_entry["dev_5g_std"], "dev_5g_2code": win_entry["dev_5g_2code"], "config": cfg.__dict__,
    }


def run_self_test() -> None:
    t0 = time.perf_counter()
    cfg28, cfg16 = make_qwen06b_config(28), make_qwen06b_config(16)
    assert cfg28.vocab_size == 32768 and cfg28.d_model == 1024 and cfg28.n_layers == 28 and cfg16.n_layers == 16
    assert cfg28.n_heads == 16 and cfg28.n_kv_heads == 8 and cfg28.head_dim == 128
    assert cfg28.q_dim == 2048 and cfg28.kv_dim == 1024 and cfg28.d_ff == 3072
    assert cfg28.arch_flags == 63 and (cfg28.arch_flags & FLAG_EXACT_LOG_Z) == 32 and cfg28.bo_gate_5g_2code == 1.40
    assert char_edit_distance("盛了一碗米饭", "成了一碗米饭") == 1 and char_edit_distance("一行白鹭上青天", "一行扫路上青天") == 2

    with tempfile.TemporaryDirectory() as td_pref:
        nb_pref = Path(td_pref)
        (nb_pref / "chime_dev_3g_std.jsonl.gz").write_bytes(b"")
        (nb_pref / "qwen06b_chime_dev_3g_std.jsonl.gz").write_bytes(b"")
        assert resolve_chime_dev_paths(nb_pref, prefer_prefix="qwen06b_")["3g_std"].name == "qwen06b_chime_dev_3g_std.jsonl.gz"

    if np is None:
        hdr = bytearray(HEADER_SIZE)
        struct.pack_into("<IIQQIHHf", hdr, 168, cfg28.head_dim, cfg28.arch_flags, 0, 0, 0, cfg28.bos_id, cfg28.eos_id, cfg28.bos_first_tok_scale)
        assert struct.unpack_from("<II", hdr, 168) == (128, 63)
        print(f"[self-test qwen06b] PASS (config + header offsets verified in {(time.perf_counter() - t0)*1000:.1f} ms)")
        return

    vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    mini = Tgrnn02Config(vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=128, d_ff=256, max_seq_len=32, bos_first_tok_scale=1.0, arch_flags=ARCH_FLAGS_EXACT_Z, bo_gate_5g_2code=1.40)
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_qwen06b_exactz.tgrnn"
        assert write_tgrnn02_binary(bin_p, mini, vocab_bytes, [], make_synthetic_tgrnn02_weights(mini, seed=63)) == bin_p.stat().st_size
        assert struct.unpack_from("<II", bin_p.read_bytes(), 168) == (128, 63)
        rd = NumpyTgrnn02ExactZReader(bin_p)
        assert rd.use_exact_log_z and rd.head_dim == 128
        ll_ez, eos_ez = rd.score_candidate("上文", "虎码 Rust", include_eos=True, force_exact_z=True)
        ll_sn, _ = rd.score_candidate("上文", "虎码 Rust", include_eos=True, force_exact_z=False)
        assert math.isfinite(ll_ez) and math.isfinite(eos_ez) and ll_ez < 0.0 and eos_ez < 0.0 and abs(ll_ez - ll_sn) > 1e-4
    print(f"[self-test qwen06b] PASS (NumPy Exact-Z + hd=128 + flags=63) in {(time.perf_counter() - t0)*1000:.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export Intact-Width Qwen3-0.6B 28L & 16L TGRNN02 Exact-Z SLMs.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase", choices=["all", "init_bi", "score_teacher", "hybrid_teacher", "corpus", "train_28l", "heal_16l", "train_16l"], default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--ensemble-teacher", default="")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--teacher-bs", type=int, default=64)
    ap.add_argument("--max-rows-scale", type=float, default=1.0)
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
    load_hf_token_silently(wd / ".hf.env")
    ckpt_dir, nb_dir = wd / "ckpt_qwen06b", wd / "nbest"
    tigress, zh_lm, en_lex = wd / "tigress.dict.yaml", wd / "zh_lm.tsv", wd / "en_lexicon.tsv"
    blocklist, hufu_txt = wd / "eval_decontam_blocklist.json.gz", wd / "hufu_50k_decontam.txt"
    dev_paths = resolve_chime_dev_paths(nb_dir, prefer_prefix="qwen06b_")
    distill_specs = [
        (nb_dir / "qwen06b_distill_hufu_5g_2code_25k.jsonl.gz", 0.35, 0.45),
        (nb_dir / "qwen06b_distill_multidomain_5g_2code_25k.jsonl.gz", 0.35, 0.45),
        (nb_dir / "qwen06b_distill_hufu_5g_std_6k.jsonl.gz", 0.10, 0.30),
        (nb_dir / "qwen06b_distill_hufu_3g_2code_8k.jsonl.gz", 0.12, 0.45),
        (nb_dir / "qwen06b_distill_hufu_3g_std_5k.jsonl.gz", 0.08, 0.30),
    ]
    distill_paths = [p for p, _, _ in distill_specs]

    init_pt = ckpt_dir / "phase1_qwen06b_intact.pt"
    if args.phase in ("all", "init_bi"):
        init_pt = run_phase1_init_and_bi(ckpt_dir, tigress, zh_lm, en_lex, blocklist, hufu_txt if hufu_txt.exists() else None, args.base_model)

    row_caps = [max(500, int(round(c * args.max_rows_scale))) for c in (25000, 25000, 6000, 8000, 5000)]
    hybrid_cache = ckpt_dir / "teacher_scores_hybrid_k24.json.gz"
    teacher_cache = hybrid_cache if hybrid_cache.exists() else (ckpt_dir / ("teacher_scores_ens_k24.json.gz" if args.ensemble_teacher else "teacher_scores_14b_k24.json.gz"))
    if args.phase == "hybrid_teacher":
        teacher_cache = build_hybrid_self_distill_teacher_scores(ckpt_dir, init_pt, distill_paths, max_k=24, max_rows_per_file=row_caps)
    elif args.phase in ("all", "score_teacher"):
        teacher_cache = build_teacher_scores(ckpt_dir, distill_paths, primary_teacher=args.teacher, ensemble_teacher=args.ensemble_teacher, max_k=24, batch_size=args.teacher_bs, max_rows_per_file=row_caps)

    if args.phase in ("all", "corpus", "train_28l", "heal_16l", "train_16l"):
        import torch

        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        corpus_npy, _ = build_or_load_bpe_corpus(ckpt_dir, pl["vocab_bytes_list"], pl["compact_merges"], blocklist, hufu_txt if hufu_txt.exists() else None, target_rows=args.corpus_rows, seed=2026, corpus_prefix="corpus_32k", save_sents_sample=False)

        report_path = wd / "tgrnn02_qwen06b_report.json"
        full_report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        full_report.update({
            "base_model": args.base_model, "teacher": args.teacher, "ensemble_teacher": args.ensemble_teacher,
            "online_teacher": args.online_teacher, "period_hf_id": pl["period_hf_id"], "bi_scores": pl["bi_scores"],
            "selected_16_layers": pl["selected_16_layers"], "preflight_step0": pl["preflight_step0"],
        })

        packed_cache_pt = ckpt_dir / "packed_k24_regimes.pt"

        def get_packed():
            if packed_cache_pt.exists():
                return torch.load(packed_cache_pt, map_location="cpu", weights_only=False)
            bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
            with gzip.open(teacher_cache, "rt", encoding="utf-8") as f:
                t_scores = json.load(f)
            packed = [(pk, w) for p, w, af in distill_specs if (pk := pack_nbest_lattices(p, t_scores, bpe_tok, max_k=24, t_nb=44, left_anchor="。", filter_ambiguous=True, include_cer=True, eos_weight=0.25, alpha_fuse=af)) is not None]
            assert packed, "No K=24 distillation lattices packed!"
            torch.save(packed, packed_cache_pt)
            return packed

        if args.phase in ("all", "train_28l"):
            sd_28 = {"tok_emb": pl["tok_emb"], "final_norm_w": pl["final_norm_w"], "snlm_w_z": pl["snlm_w_z"], "snlm_b_z": torch.tensor(float(pl["snlm_b_z"]), dtype=torch.float32), **{f"layers.{i}.{k}": v for i, ld in enumerate(pl["layers"]) for k, v in ld.items()}}
            full_report["model_28l"] = run_exact_z_lattice_qat_and_export("Tiger-Qwen3-0.6B-28L", 28, sd_28, pl, get_packed(), corpus_npy, dev_paths, ckpt_dir, wd / "tiger-qwen3-0.6b-28l.tgrnn", steps=args.qat_steps_28l, lr_peak=2.0e-5, lr_min=3.0e-6, micro_nb_bs=2, grad_accum=args.grad_accum_qat, seed=2828)
            report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

        healed_16_pt = ckpt_dir / "phase3b_16l_healed.pt"
        if args.phase in ("all", "heal_16l"):
            pl16 = {"tok_emb": pl["tok_emb"], "layers": [pl["layers"][li] for li in pl["selected_16_layers"]], "final_norm_w": pl["final_norm_w"], "snlm_w_z": pl["snlm_w_z"], "snlm_b_z": pl["snlm_b_z"]}
            healed_16_pt = run_online_kl_distill(healed_16_pt, ckpt_dir / "phase3b_16l_heal_resume.pt", pl16, pl["qwen_ids_for_compact"], corpus_npy, make_qwen06b_config(16), online_teacher_id=args.online_teacher, steps=args.heal_steps_16l, batch_size=64, lr_max=3.5e-5, lr_min=5.0e-6, emb_lr_mult=0.25, grad_clip=0.5, save_bf16=True, tag="16L Heal")

        if args.phase in ("all", "train_16l"):
            h16 = torch.load(healed_16_pt, map_location="cpu", weights_only=False)
            full_report["model_16l"] = run_exact_z_lattice_qat_and_export("Tiger-Qwen3-0.6B-16L", 16, h16["student"], pl, get_packed(), corpus_npy, dev_paths, ckpt_dir, wd / "tiger-qwen3-0.6b-16l.tgrnn", steps=args.qat_steps_16l, lr_peak=3.0e-5, lr_min=4.0e-6, micro_nb_bs=2, grad_accum=args.grad_accum_qat, seed=1616)
            report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
