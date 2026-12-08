#!/usr/bin/env python3
"""Colab GPU trainer for `Qwen3-0.6B` Stage-2 SLMs: intact `28L`/`16L` (`e8_l4`) and Minitron `16L-768` (~77.0 MB `e4_l4` `16K` `Exact-Z`)."""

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
    ARCH_FLAGS_E4_EXACT_Z, ARCH_FLAGS_EXACT_Z, ARCH_FLAGS_TGRNN03, BOS_ID, EOS_ID, FLAG_EMB_INT4_G64,
    FLAG_EXACT_LOG_Z, FLAG_TILE_4X128_S4_F16, FLAG_WHT128_WDOWN, HEADER_SIZE, PAD_ID,
    ByteLevelBpeTokenizer, NumpyTgrnn02ExactZReader, NumpyTgrnn03ExactZReader, Tgrnn02Config, Tgrnn03Config,
    blend_tgrnn_specialist_teacher_scores, build_or_load_bpe_corpus, build_student_module,
    collect_tgrnn02_distill_queries, compact_qwen3_bpe_and_init, estimate_tgrnn02_bytes, estimate_tgrnn03_bytes,
    find_existing_bpe_corpus, get_compute_dtype, is_t4_or_low_vram, make_synthetic_tgrnn02_weights,
    make_synthetic_tgrnn03_weights, normalize_bpe_text, np, pack_nbest_lattices, resolve_chime_dev_paths,
    resolve_k24_distill_specs, run_exact_z_lattice_qat_and_export, run_online_kl_distill,
    score_hf_model_block_influence, score_nbest_with_teacher, select_bi_layers, write_tgrnn02_binary,
    write_tgrnn03_binary,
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


def make_qwen06b_768_config(n_layers: int = 16) -> Tgrnn02Config:
    assert 1 <= n_layers <= 28
    return Tgrnn02Config(
        vocab_size=16384, d_model=768, n_layers=n_layers, n_heads=12, n_kv_heads=4, head_dim=64,
        d_ff=2304, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24,
        bos_id=BOS_ID, eos_id=EOS_ID, bos_first_tok_scale=1.0, arch_flags=ARCH_FLAGS_E4_EXACT_Z,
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
    selected_16_layers = select_bi_layers(bi_scores, target_layers=16, pin_first=2, pin_last=2)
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


def _resolve_16l_768_bi_layers(wd: Path, ckpt_dir: Path, base_model: str, blocklist: Path, hufu_opt: Path | None) -> tuple[list[float], list[int]]:
    import torch

    shared_bi_json = wd / "ckpt_tgrnn02" / "qwen06b_bi_scores.json"
    intact_pt = ckpt_dir / "phase1_qwen06b_intact.pt"
    if shared_bi_json.exists():
        rec = json.loads(shared_bi_json.read_text(encoding="utf-8"))
        if rec.get("base_model_id") == base_model and isinstance(rec.get("bi_scores"), list):
            bi_scores = [float(x) for x in rec["bi_scores"]]
            return bi_scores, select_bi_layers(bi_scores, target_layers=16, pin_first=2, pin_last=2)
    if intact_pt.exists():
        pl_int = torch.load(intact_pt, map_location="cpu", weights_only=False)
        if "bi_scores" in pl_int:
            bi_scores = [float(x) for x in pl_int["bi_scores"]]
            sel = [int(x) for x in pl_int.get("selected_16_layers", select_bi_layers(bi_scores, target_layers=16, pin_first=2, pin_last=2))]
            del pl_int
            return bi_scores, sel
        del pl_int
    bi_scores = score_hf_model_block_influence(base_model, blocklist, hufu_opt, n_sents=512, cache_json=shared_bi_json)
    return bi_scores, select_bi_layers(bi_scores, target_layers=16, pin_first=2, pin_last=2)


def run_16l_768_phases(
    phase: str,
    wd: Path,
    ckpt_dir: Path,
    nb_dir: Path,
    tigress: Path,
    zh_lm: Path,
    en_lex: Path,
    blocklist: Path,
    hufu_opt: Path | None,
    args: argparse.Namespace,
) -> None:
    import torch

    cfg768 = make_qwen06b_768_config(n_layers=16)
    shared_ckpt = wd / "ckpt_tgrnn02"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    init_768_pt = ckpt_dir / "phase1_16l_768_svd_init.pt"
    healed_768_pt = ckpt_dir / "phase3_16l_768_healed.pt"
    report_path = wd / "tgrnn02_16l_768_report.json"

    bi_scores: list[float] | None = None
    selected_16: list[int] | None = None
    reuse_vocab_cand = shared_ckpt / "phase1_v3_16k_10l_init.pt"
    reuse_vocab_from = reuse_vocab_cand if reuse_vocab_cand.exists() else None

    if phase in ("pipeline_16l_768", "init_16l_768"):
        bi_scores, selected_16 = _resolve_16l_768_bi_layers(wd, ckpt_dir, args.base_model, blocklist, hufu_opt)
        print(f"[16L-768 Init] BI-selected 16 layers: {selected_16}", flush=True)
        init_768_pt = compact_qwen3_bpe_and_init(
            init_768_pt, cfg768, tigress, zh_lm, en_lexicon_path=en_lex,
            base_model_id=args.base_model, top_cjk_chars=8800, top_en_words=2200,
            cjk_merges_first=True, use_period_bos_eos=True, svd_project=True, gqa_group_align=True,
            selected_layers=selected_16, reuse_vocab_from=reuse_vocab_from,
        )

    if phase == "init_16l_768":
        return

    pl768 = torch.load(init_768_pt, map_location="cpu", weights_only=False)
    corpus_npy = find_existing_bpe_corpus([shared_ckpt, ckpt_dir], corpus_prefix="corpus_16k")
    if corpus_npy is not None:
        print(f"[16L-768 Corpus] Reusing shared 16K BPE corpus: {corpus_npy}", flush=True)
    else:
        corpus_npy, _ = build_or_load_bpe_corpus(
            shared_ckpt if shared_ckpt.exists() else ckpt_dir,
            pl768["vocab_bytes_list"], pl768["compact_merges"], blocklist, hufu_opt,
            target_rows=args.corpus_rows_768, seed=2026, corpus_prefix="corpus_16k", save_sents_sample=False,
        )

    if phase in ("pipeline_16l_768", "heal_16l_768"):
        healed_768_pt = run_online_kl_distill(
            healed_768_pt, ckpt_dir / "phase3_16l_768_heal_resume.pt",
            pl768, pl768["qwen_ids_for_compact"], corpus_npy, cfg768,
            online_teacher_id=args.online_teacher, steps=args.heal_steps_768, batch_size=96,
            lr_max=4.0e-4, lr_min=3.0e-5, kd_temp=1.5, emb_lr_mult=0.5, grad_clip=1.0,
            save_bf16=True, tag="16L-768 Heal",
        )

    if phase not in ("pipeline_16l_768", "train_16l_768"):
        return

    distill_specs = resolve_k24_distill_specs(nb_dir)
    distill_paths = [p for p, _, _ in distill_specs]
    dev_paths = resolve_chime_dev_paths(nb_dir, prefer_prefix="qwen06b_")
    specialist_bin = args.specialist_tgrnn if args.specialist_tgrnn is not None else (wd / "tiger-qwen3-0.6b-28l.tgrnn")
    pct = int(round(args.specialist_weight * 100))

    # Reuse shared K=24 teacher cache (raw or blended) from ckpt_tgrnn02 or ckpt_qwen06b before scoring.
    teacher_cache: Path | None = None
    blend_cands = [shared_ckpt / f"teacher_scores_14b_k24_blend{pct}.json.gz", ckpt_dir / f"teacher_scores_14b_k24_blend{pct}.json.gz"]
    raw_cands = [shared_ckpt / "teacher_scores_14b_k24.json.gz", ckpt_dir / "teacher_scores_14b_k24.json.gz"]
    if args.specialist_weight > 0.0 and specialist_bin.exists():
        teacher_cache = next((p for p in blend_cands if p.exists()), None)
    if teacher_cache is None:
        raw_tc = next((p for p in raw_cands if p.exists()), None)
        if raw_tc is None:
            raw_tc = build_teacher_scores(ckpt_dir, distill_paths, primary_teacher=args.teacher, ensemble_teacher=args.ensemble_teacher, max_k=24, batch_size=args.teacher_bs)
        if args.specialist_weight > 0.0 and specialist_bin.exists():
            teacher_cache = blend_tgrnn_specialist_teacher_scores(
                specialist_bin, distill_paths, raw_tc, w_specialist=args.specialist_weight,
                max_k=24, left_anchor="。", out_cache_gz=ckpt_dir / f"teacher_scores_14b_k24_blend{pct}.json.gz",
            )
        else:
            teacher_cache = raw_tc
    else:
        print(f"[16L-768 Teacher] Reusing cached specialist blend: {teacher_cache}", flush=True)

    tc_tag = teacher_cache.name.replace(".json.gz", "")
    shared_packed_pt = shared_ckpt / f"packed_k24_16k_{tc_tag}.pt"
    local_packed_pt = ckpt_dir / f"packed_k24_16k_768_{tc_tag}.pt"
    if reuse_vocab_from is not None and shared_packed_pt.exists() and teacher_cache.parent == shared_ckpt:
        print(f"[16L-768 Pack] Reusing shared packed K=24 16K lattices: {shared_packed_pt}", flush=True)
        packed = torch.load(shared_packed_pt, map_location="cpu", weights_only=False)
    elif local_packed_pt.exists():
        packed = torch.load(local_packed_pt, map_location="cpu", weights_only=False)
    else:
        bpe_tok = ByteLevelBpeTokenizer(pl768["vocab_bytes_list"], pl768["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
        with gzip.open(teacher_cache, "rt", encoding="utf-8") as f:
            t_scores = json.load(f)
        packed = [
            (pk, w) for p, w, af in distill_specs
            if (pk := pack_nbest_lattices(p, t_scores, bpe_tok, max_k=24, t_nb=44, left_anchor="。", filter_ambiguous=True, include_cer=True, eos_weight=0.25, alpha_fuse=af)) is not None
        ]
        assert packed, "No K=24 distillation lattices packed for 16L-768!"
        torch.save(packed, local_packed_pt)

    if healed_768_pt.exists():
        init_sd = torch.load(healed_768_pt, map_location="cpu", weights_only=False)["student"]
    else:
        init_sd = {
            "tok_emb": pl768["tok_emb"], "final_norm_w": pl768["final_norm_w"],
            "snlm_w_z": pl768["snlm_w_z"], "snlm_b_z": torch.tensor(float(pl768["snlm_b_z"]), dtype=torch.float32),
            **{f"layers.{i}.{k}": v for i, ld in enumerate(pl768["layers"]) for k, v in ld.items()},
        }

    rep = run_exact_z_lattice_qat_and_export(
        "Tiger-Qwen3-16L-768", cfg768, init_sd, pl768, packed, corpus_npy, dev_paths,
        ckpt_dir, wd / "tiger-qwen3-16l-768.tgrnn", steps=args.qat_steps_768,
        lr_peak=4.0e-5, lr_min=4.0e-6, micro_nb_bs=2, grad_accum=args.grad_accum_qat,
        grad_checkpoint=True, seed=16768,
    )
    rep.update({
        "base_model": args.base_model, "online_teacher": args.online_teacher,
        "teacher_cache": str(teacher_cache),
        "specialist_tgrnn": str(specialist_bin) if specialist_bin.exists() else None,
        "selected_16_layers": pl768.get("selected_layers", selected_16),
        "bi_scores_28l": bi_scores, "reused_vocab_from": str(reuse_vocab_from) if reuse_vocab_from else None,
    })
    report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


def run_self_test() -> None:
    t0 = time.perf_counter()
    cfg28, cfg16, cfg768 = make_qwen06b_config(28), make_qwen06b_config(16), make_qwen06b_768_config(16)
    assert cfg28.vocab_size == 32768 and cfg28.d_model == 1024 and cfg28.n_layers == 28 and cfg16.n_layers == 16
    assert cfg28.n_heads == 16 and cfg28.n_kv_heads == 8 and cfg28.head_dim == 128
    assert cfg28.q_dim == 2048 and cfg28.kv_dim == 1024 and cfg28.d_ff == 3072
    assert cfg28.arch_flags == 63 and (cfg28.arch_flags & FLAG_EXACT_LOG_Z) == 32 and cfg28.bo_gate_5g_2code == 1.40

    assert cfg768.vocab_size == 16384 and cfg768.d_model == 768 and cfg768.n_layers == 16
    assert cfg768.n_heads == 12 and cfg768.n_kv_heads == 4 and cfg768.head_dim == 64
    assert cfg768.q_dim == 768 and cfg768.kv_dim == 256 and cfg768.d_ff == 2304
    assert cfg768.arch_flags == ARCH_FLAGS_E4_EXACT_Z == 127 and (cfg768.arch_flags & FLAG_EMB_INT4_G64) == 64
    assert cfg768.bo_gate_5g == 1.10 and cfg768.bo_gate_5g_2code == 1.40

    est_768 = estimate_tgrnn02_bytes(cfg768)
    assert 76_500_000 <= est_768 <= 77_500_000, f"Unexpected 16L-768 projected size: {est_768}"
    cfg20_v3 = Tgrnn03Config(vocab_size=32768, d_model=1024, n_layers=20, n_heads=16, n_kv_heads=8, head_dim=128, d_ff=2048)
    est_20_v3 = estimate_tgrnn03_bytes(cfg20_v3)
    assert 144.0 <= est_20_v3 / (1024**2) <= 148.0, f"Unexpected TGRNN03 20L-1024 projected MiB: {est_20_v3 / (1024**2):.2f}"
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
        struct.pack_into("<IIQQIHHf", hdr, 168, cfg768.head_dim, cfg768.arch_flags, 0, 0, 0, cfg768.bos_id, cfg768.eos_id, cfg768.bos_first_tok_scale)
        assert struct.unpack_from("<II", hdr, 168) == (64, 127)
        print(f"[self-test qwen06b] PASS (config + header offsets + 16L-768={est_768/1e6:.2f}MB in {(time.perf_counter() - t0)*1000:.1f} ms)")
        return

    vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    v_blob_len = sum(2 + len(b) for b in vocab_bytes)
    mini = Tgrnn02Config(vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=128, d_ff=256, max_seq_len=32, bos_first_tok_scale=1.0, arch_flags=ARCH_FLAGS_EXACT_Z, bo_gate_5g_2code=1.40)
    mini_768 = Tgrnn02Config(vocab_size=len(vocab_bytes), d_model=192, n_layers=2, n_heads=6, n_kv_heads=2, head_dim=64, d_ff=384, max_seq_len=32, bos_first_tok_scale=1.0, arch_flags=ARCH_FLAGS_E4_EXACT_Z, bo_gate_5g_2code=1.40)
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_qwen06b_exactz.tgrnn"
        n_b = write_tgrnn02_binary(bin_p, mini, vocab_bytes, [], make_synthetic_tgrnn02_weights(mini, seed=63))
        assert n_b == bin_p.stat().st_size == estimate_tgrnn02_bytes(mini, v_blob_len, 0)
        assert struct.unpack_from("<II", bin_p.read_bytes(), 168) == (128, 63)
        rd = NumpyTgrnn02ExactZReader(bin_p)
        assert rd.use_exact_log_z and not rd.use_emb_int4 and rd.head_dim == 128
        ll_ez, eos_ez = rd.score_candidate("上文", "虎码 Rust", include_eos=True, force_exact_z=True)
        ll_sn, _ = rd.score_candidate("上文", "虎码 Rust", include_eos=True, force_exact_z=False)
        assert math.isfinite(ll_ez) and math.isfinite(eos_ez) and ll_ez < 0.0 and eos_ez < 0.0 and abs(ll_ez - ll_sn) > 1e-4

        bin_768 = Path(td) / "test_16l_768_e4.tgrnn"
        n_768 = write_tgrnn02_binary(bin_768, mini_768, vocab_bytes, [], make_synthetic_tgrnn02_weights(mini_768, seed=127))
        assert n_768 == bin_768.stat().st_size == estimate_tgrnn02_bytes(mini_768, v_blob_len, 0)
        assert struct.unpack_from("<II", bin_768.read_bytes(), 168) == (64, 127)
        rd7 = NumpyTgrnn02ExactZReader(bin_768)
        assert rd7.use_exact_log_z and rd7.use_emb_int4 and rd7.head_dim == 64 and rd7.arch_flags == 127
        ll7, eos7 = rd7.score_candidate("上文", "虎码 Rust", include_eos=True)
        assert math.isfinite(ll7) and math.isfinite(eos7) and ll7 < 0.0 and eos7 < 0.0

        mini_v3 = Tgrnn03Config(vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64, d_ff=256, max_seq_len=32, arch_flags=ARCH_FLAGS_TGRNN03)
        bin_v3 = Path(td) / "test_qwen06b_tgrnn03.tgrnn"
        n_v3 = write_tgrnn03_binary(bin_v3, mini_v3, vocab_bytes, [], make_synthetic_tgrnn03_weights(mini_v3, seed=439))
        assert n_v3 == bin_v3.stat().st_size == estimate_tgrnn03_bytes(mini_v3, v_blob_len, 0)
        rd_v3 = NumpyTgrnn03ExactZReader(bin_v3)
        assert rd_v3.arch_flags == 439 and rd_v3.has_wht128_wdown
        ll3, eos3 = rd_v3.score_candidate("上文", "虎码 Rust", include_eos=True, has_fivegram=True, quant_mode="i8")
        assert math.isfinite(ll3) and math.isfinite(eos3) and ll3 < 0.0 and eos3 < 0.0
    print(f"[self-test qwen06b] PASS (NumPy Exact-Z hd=128/64 + e4_l4=127 + TGRNN03=439; 16L-768={est_768/1e6:.2f}MB, 20L-v3={est_20_v3/(1024**2):.2f}MiB) in {(time.perf_counter() - t0)*1000:.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export Qwen3-0.6B intact 28L/16L and Minitron 16L-768 (e4_l4 16K Exact-Z) SLMs.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--phase",
        choices=[
            "all", "init_bi", "score_teacher", "hybrid_teacher", "corpus", "train_28l", "heal_16l", "train_16l",
            "init_16l_768", "heal_16l_768", "train_16l_768", "pipeline_16l_768",
        ],
        default="all",
    )
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--ensemble-teacher", default="")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--specialist-tgrnn", type=Path, default=None, help="Optional specialist .tgrnn to blend for 16L-768 (default: <work-dir>/tiger-qwen3-0.6b-28l.tgrnn if present)")
    ap.add_argument("--specialist-weight", type=float, default=0.35)
    ap.add_argument("--teacher-bs", type=int, default=64)
    ap.add_argument("--max-rows-scale", type=float, default=1.0)
    ap.add_argument("--corpus-rows", type=int, default=600_000)
    ap.add_argument("--corpus-rows-768", type=int, default=1_200_000)
    ap.add_argument("--qat-steps-28l", type=int, default=1200)
    ap.add_argument("--heal-steps-16l", type=int, default=3500)
    ap.add_argument("--qat-steps-16l", type=int, default=1500)
    ap.add_argument("--heal-steps-768", type=int, default=3500)
    ap.add_argument("--qat-steps-768", type=int, default=1500)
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
    hufu_opt = hufu_txt if hufu_txt.exists() else None

    if args.phase in ("init_16l_768", "heal_16l_768", "train_16l_768", "pipeline_16l_768"):
        run_16l_768_phases(args.phase, wd, ckpt_dir, nb_dir, tigress, zh_lm, en_lex, blocklist, hufu_opt, args)
        return

    dev_paths = resolve_chime_dev_paths(nb_dir, prefer_prefix="qwen06b_")
    distill_specs = resolve_k24_distill_specs(nb_dir)
    distill_paths = [p for p, _, _ in distill_specs]

    init_pt = ckpt_dir / "phase1_qwen06b_intact.pt"
    if args.phase in ("all", "init_bi"):
        init_pt = run_phase1_init_and_bi(ckpt_dir, tigress, zh_lm, en_lex, blocklist, hufu_opt, args.base_model)

    row_caps = [max(500, int(round(c * args.max_rows_scale))) for c in (25000, 25000, 6000, 8000, 5000)[: len(distill_paths)]]
    hybrid_cache = ckpt_dir / "teacher_scores_hybrid_k24.json.gz"
    teacher_cache = hybrid_cache if hybrid_cache.exists() else (ckpt_dir / ("teacher_scores_ens_k24.json.gz" if args.ensemble_teacher else "teacher_scores_14b_k24.json.gz"))
    if args.phase == "hybrid_teacher":
        teacher_cache = build_hybrid_self_distill_teacher_scores(ckpt_dir, init_pt, distill_paths, max_k=24, max_rows_per_file=row_caps)
    elif args.phase in ("all", "score_teacher"):
        teacher_cache = build_teacher_scores(ckpt_dir, distill_paths, primary_teacher=args.teacher, ensemble_teacher=args.ensemble_teacher, max_k=24, batch_size=args.teacher_bs, max_rows_per_file=row_caps)

    if args.phase in ("all", "corpus", "train_28l", "heal_16l", "train_16l"):
        import torch

        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        corpus_npy, _ = build_or_load_bpe_corpus(
            ckpt_dir, pl["vocab_bytes_list"], pl["compact_merges"], blocklist, hufu_opt,
            target_rows=args.corpus_rows, seed=2026, corpus_prefix="corpus_32k", save_sents_sample=False,
            extra_search_dirs=[wd / "ckpt_tgrnn02", ckpt_dir],
        )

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
            full_report["model_28l"] = run_exact_z_lattice_qat_and_export("Tiger-Qwen3-0.6B-28L", make_qwen06b_config(28), sd_28, pl, get_packed(), corpus_npy, dev_paths, ckpt_dir, wd / "tiger-qwen3-0.6b-28l.tgrnn", steps=args.qat_steps_28l, lr_peak=2.0e-5, lr_min=3.0e-6, micro_nb_bs=2, grad_accum=args.grad_accum_qat, seed=2828)
            report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

        healed_16_pt = ckpt_dir / "phase3b_16l_healed.pt"
        if args.phase in ("all", "heal_16l"):
            pl16 = {"tok_emb": pl["tok_emb"], "layers": [pl["layers"][li] for li in pl["selected_16_layers"]], "final_norm_w": pl["final_norm_w"], "snlm_w_z": pl["snlm_w_z"], "snlm_b_z": pl["snlm_b_z"]}
            healed_16_pt = run_online_kl_distill(healed_16_pt, ckpt_dir / "phase3b_16l_heal_resume.pt", pl16, pl["qwen_ids_for_compact"], corpus_npy, make_qwen06b_config(16), online_teacher_id=args.online_teacher, steps=args.heal_steps_16l, batch_size=64, lr_max=3.5e-5, lr_min=5.0e-6, emb_lr_mult=0.25, grad_clip=0.5, save_bf16=True, tag="16L Heal")

        if args.phase in ("all", "train_16l"):
            h16 = torch.load(healed_16_pt, map_location="cpu", weights_only=False)
            full_report["model_16l"] = run_exact_z_lattice_qat_and_export("Tiger-Qwen3-0.6B-16L", make_qwen06b_config(16), h16["student"], pl, get_packed(), corpus_npy, dev_paths, ckpt_dir, wd / "tiger-qwen3-0.6b-16l.tgrnn", steps=args.qat_steps_16l, lr_peak=3.0e-5, lr_min=4.0e-6, micro_nb_bs=2, grad_accum=args.grad_accum_qat, seed=1616)
            report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
