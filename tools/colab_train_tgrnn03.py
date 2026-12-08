#!/usr/bin/env python3
"""Colab GPU trainer & exporter for `TGRNN03` (`Tile4x128` + `WHT-128` + 4-regime 5-fold CV `Exact-Z`).

Supports two intact-geometry tiers (`svd_project=False` on `Qwen3-0.6B`; no post-pretrain SVD on compact):
1. Ceiling Tier (`TGRNN03-20L-1024`, ~145 MiB, `V=32,768`, `d_ff: 3072 -> 2048`):
   - Intact 28L 32K CJK-first BPE init (`Qwen/Qwen3-0.6B-Base`) + Step-0 5/5 sanity preflight.
   - Iterative 2-layer-at-a-time Lattice-KL pruning (`28L -> 26L -> 24L -> 22L -> 20L`).
   - Calibration-activation SwiGLU channel pruning (`3072 -> 2048`) with closed-form `float64` ridge `w_down` refit.
   - Fast offline corpus retokenization + online-KL healing + `WHT-128` `Tile4x128` Exact-Z QAT + 5-fold CV export.
2. Compact Default Tier (`TGRNN03-10L-512` ~22.7 MiB & `TGRNN03-12L-640` ~35.2 MiB, `V=24,576`):
   - `24,576` CJK-first compound BPE (`top_cjk_chars=9200, top_en_words=2800`), Step-0 init before online-KL.
   - Fast offline retokenization `corpus_16k -> corpus_24k` + native BF16 `Qwen3-8B` online-KL + `WHT-128` QAT + export.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, gc, gzip, itertools, json, math, struct, sys, tempfile, time
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import is_contaminated, load_decontam_blocklist, load_hf_token_silently, open_maybe_gz  # noqa: E402
from tgrnn02_common import (  # noqa: E402
    ARCH_FLAGS_TGRNN03,
    BOS_ID,
    EOS_ID,
    FLAG_EXACT_LOG_Z,
    FLAG_TIED_LM_HEAD,
    FLAG_TILE_4X128_S4_F16,
    FLAG_WHT128_WDOWN,
    HEADER_SIZE,
    MAGIC_V3,
    PAD_ID,
    VERSION_V3,
    ByteLevelBpeTokenizer,
    NumpyTgrnn03ExactZReader,
    Tgrnn03Config,
    apply_calibrated_tgrnn03_params,
    blend_tgrnn_specialist_teacher_scores,
    build_or_load_bpe_corpus,
    build_student_module,
    calibrate_tgrnn03_5fold_cv_from_arrays,
    collect_heldout_val_lattice_rows,
    compact_qwen3_bpe_and_init,
    count_cjk_chars_in_token,
    estimate_tgrnn03_bytes,
    filter_eligible_candidates,
    find_existing_bpe_corpus,
    fwht128_numpy,
    get_compute_dtype,
    is_t4_or_low_vram,
    is_val_lattice_row,
    make_synthetic_tgrnn03_weights,
    normalize_bpe_text,
    np,
    open_numpy_tgrnn_reader,
    pack_nbest_lattices,
    patch_tgrnn03_calibration_header,
    resolve_chime_dev_paths,
    resolve_k24_distill_specs,
    retokenize_bpe_corpus_offline,
    run_exact_z_lattice_qat_and_export,
    run_online_kl_distill,
    score_nbest_with_teacher,
    write_tgrnn03_binary,
)

PREFLIGHT_SANITY_PAIRS: list[tuple[str, str]] = [
    ("盛了一碗米饭", "成了一碗米饭"),
    ("锁粒度过粗", "钻粒度过粗"),
    ("搬了一把椅子过来", "拉了一把椅子过来"),
    ("寄了一个快递包裹", "完了一个快递包裹"),
    ("一行白鹭上青天", "一行扫路上青天"),
]

_FALLBACK_CALIB_CLAUSES: tuple[str, ...] = (
    "盛了一碗米饭", "锁粒度过粗", "搬了一把椅子过来", "寄了一个快递包裹",
    "一行白鹭上青天", "我们在macOS上用Rust开发虎码输入法",
    "分组仿射量化兼顾了精度与访存带宽", "今天天气真不错我们一起去公园散步吧",
    "海内存知己天涯若比邻", "算法优化需要以实测基准为准",
)


def make_tgrnn03_20l_1024_config(n_layers: int = 20, d_ff: int = 2048) -> Tgrnn03Config:
    assert 1 <= n_layers <= 28 and d_ff % 128 == 0
    return Tgrnn03Config(
        vocab_size=32768, d_model=1024, n_layers=n_layers, n_heads=16, n_kv_heads=8, head_dim=128,
        d_ff=d_ff, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24,
        bos_id=BOS_ID, eos_id=EOS_ID, bos_first_tok_scale=1.0, bos_char_scale_3g=1.0, bos_char_scale_5g=1.0,
        arch_flags=ARCH_FLAGS_TGRNN03, bo_gate_3g=0.0, bo_gate_3g_2code=0.0, bo_gate_5g=1.10, bo_gate_5g_2code=1.40,
    )


def make_tgrnn03_10l_512_config(n_layers: int = 10) -> Tgrnn03Config:
    assert 1 <= n_layers <= 28
    return Tgrnn03Config(
        vocab_size=24576, d_model=512, n_layers=n_layers, n_heads=8, n_kv_heads=4, head_dim=64,
        d_ff=1536, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24,
        bos_id=BOS_ID, eos_id=EOS_ID, bos_first_tok_scale=1.0, bos_char_scale_3g=1.0, bos_char_scale_5g=1.0,
        arch_flags=ARCH_FLAGS_TGRNN03, bo_gate_3g=0.0, bo_gate_3g_2code=0.0, bo_gate_5g=1.10, bo_gate_5g_2code=1.40,
    )


def make_tgrnn03_12l_640_config(n_layers: int = 12) -> Tgrnn03Config:
    assert 1 <= n_layers <= 28
    return Tgrnn03Config(
        vocab_size=24576, d_model=640, n_layers=n_layers, n_heads=10, n_kv_heads=2, head_dim=64,
        d_ff=1792, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24,
        bos_id=BOS_ID, eos_id=EOS_ID, bos_first_tok_scale=1.0, bos_char_scale_3g=1.0, bos_char_scale_5g=1.0,
        arch_flags=ARCH_FLAGS_TGRNN03, bo_gate_3g=0.0, bo_gate_3g_2code=0.0, bo_gate_5g=1.10, bo_gate_5g_2code=1.40,
    )


def prune_swiglu_layer_ridge_from_gram(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    gram_zz: Any,
    target_dff: int,
    ridge_lambda_rel: float = 1e-3,
) -> tuple[Any, Any, Any, Any, float]:
    """Prune SwiGLU intermediate channels `(d_ff -> target_dff)` using Gram matrix `G = Z^T Z` and closed-form float64 ridge refit.

    Returns `(w_gate_new, w_up_new, w_down_new, keep_indices, rel_l2_err)`.
    """
    wg = np.asarray(w_gate, dtype=np.float32)
    wu = np.asarray(w_up, dtype=np.float32)
    wd = np.asarray(w_down, dtype=np.float64)
    g_mat = np.asarray(gram_zz, dtype=np.float64)
    d_ff = wg.shape[0]
    assert 1 <= target_dff <= d_ff and g_mat.shape == (d_ff, d_ff) and wd.shape[1] == d_ff

    diag_g = np.maximum(np.diag(g_mat), 0.0)
    z_l2 = np.sqrt(diag_g)
    wd_col_l2 = np.linalg.norm(wd, axis=0)
    importance = z_l2 * wd_col_l2

    keep_idx = np.sort(np.argpartition(-importance, target_dff - 1)[:target_dff])
    wg_new = wg[keep_idx, :].copy()
    wu_new = wu[keep_idx, :].copy()

    g_ss = g_mat[np.ix_(keep_idx, keep_idx)].copy()
    g_s_all = g_mat[keep_idx, :]  # (target_dff, d_ff)
    mean_diag = float(np.mean(np.diag(g_ss))) if target_dff > 0 else 1.0
    lam = float(ridge_lambda_rel) * max(mean_diag, 1e-12)
    g_ss.flat[:: target_dff + 1] += lam

    # Solve (G_SS + lam * I) X = G_{S,:} W_down^T  =>  W_down_new = X^T
    rhs = g_s_all @ wd.T  # (target_dff, d_model)
    x_sol = np.linalg.solve(g_ss, rhs)
    wd_new = x_sol.T  # (d_model, target_dff)

    # Exact reconstruction error from Gram matrix: ||Y - Y_hat||_F^2 = tr(W G W^T) - 2 tr(W_new G_{S,:} W^T) + tr(W_new G_SS W_new^T)
    y_norm_sq = float(np.sum((wd @ g_mat) * wd))
    g_ss_unreg = g_mat[np.ix_(keep_idx, keep_idx)]
    err_sq = (
        y_norm_sq
        - 2.0 * float(np.sum((wd_new @ g_s_all) * wd))
        + float(np.sum((wd_new @ g_ss_unreg) * wd_new))
    )
    rel_l2_err = math.sqrt(max(0.0, err_sq) / max(y_norm_sq, 1e-18))
    return wg_new, wu_new, wd_new.astype(np.float32), keep_idx, rel_l2_err


def prune_swiglu_layer_ridge_numpy(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    z_act: Any,
    target_dff: int,
    ridge_lambda_rel: float = 1e-3,
) -> tuple[Any, Any, Any, Any, float]:
    """Convenience wrapper taking post-SwiGLU activations `Z [N, d_ff]` directly."""
    z64 = np.asarray(z_act, dtype=np.float64)
    gram_zz = z64.T @ z64
    return prune_swiglu_layer_ridge_from_gram(w_gate, w_up, w_down, gram_zz, target_dff, ridge_lambda_rel=ridge_lambda_rel)


def _score_preflight_sanity(student, bpe_tok: ByteLevelBpeTokenizer, device: str, cdtype) -> dict[str, list[dict[str, Any]]]:
    import torch

    @torch.inference_mode()
    def score_pair(text: str, qat: bool, dt) -> tuple[float, float]:
        fseq, clen, _ = bpe_tok.frame_sequence("", text, max_seq_len=64, include_eos=True)
        ids = torch.tensor([fseq], dtype=torch.long, device=device)
        amask = torch.zeros((1, len(fseq) - 1), dtype=torch.bool, device=device)
        amask[0, clen - 1 :] = True
        rel = student.exact_z_active_logprobs(ids[:, :-1], ids[:, 1:], amask, qat=qat, compute_dtype=dt)[0, clen - 1 :].cpu().numpy()
        core = rel[:-1] if len(rel) >= 2 else rel
        return float(np.sum(core)), (float(0.85 * core[0] + np.sum(core[1:])) if len(core) >= 2 else float(np.sum(core)))

    out: dict[str, list[dict[str, Any]]] = {}
    for mode_name, use_qat, dt in [("fp32", False, torch.float32), ("tgrnn03_wht_ptq", True, torch.float32), ("tgrnn03_wht_cdtype", True, cdtype)]:
        pass_10 = pass_085 = 0
        rows = []
        for good, bad in PREFLIGHT_SANITY_PAIRS:
            g10, g85 = score_pair(good, qat=use_qat, dt=dt)
            b10, b85 = score_pair(bad, qat=use_qat, dt=dt)
            assert math.isfinite(g10) and math.isfinite(b10)
            pass_10 += int(g10 > b10)
            pass_085 += int(g85 > b85)
            rows.append({"good": good, "bad": bad, "margin_10": round(g10 - b10, 4), "margin_085": round(g85 - b85, 4)})
        assert pass_085 == 5 and pass_10 >= 4, f"Step-0 preflight FAILED ({mode_name}): {pass_10}/5, {pass_085}/5"
        out[mode_name] = rows
    return out


def run_step1_init_28l(
    ckpt_dir: Path,
    shared_q06b_dir: Path,
    tigress: Path,
    zh_lm: Path,
    en_lex: Path | None,
    base_model_id: str = "Qwen/Qwen3-0.6B-Base",
) -> Path:
    import torch

    existing_28 = shared_q06b_dir / "phase1_qwen06b_intact.pt"
    init_pt = ckpt_dir / "phase1_tgrnn03_28l_intact.pt"
    if init_pt.exists():
        print(f"[20L Step 1] Reusing intact 28L init: {init_pt}", flush=True)
        return init_pt

    cfg28 = make_tgrnn03_20l_1024_config(n_layers=28, d_ff=3072)
    if existing_28.exists():
        print(f"[20L Step 1] Reusing intact 28L weights from {existing_28}", flush=True)
        payload = torch.load(existing_28, map_location="cpu", weights_only=False)
        torch.save(payload, init_pt)
    else:
        compact_qwen3_bpe_and_init(
            init_pt, cfg28, tigress, zh_lm, en_lexicon_path=en_lex,
            base_model_id=base_model_id, top_cjk_chars=9500, top_en_words=3500,
            cjk_merges_first=True, use_period_bos_eos=True, svd_project=False,
        )
        payload = torch.load(init_pt, map_location="cpu", weights_only=False)

    bpe_tok = ByteLevelBpeTokenizer(payload["vocab_bytes_list"], payload["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdtype = get_compute_dtype() if device == "cuda" else torch.float32
    st = build_student_module(payload, cfg28).to(device).eval()
    preflight = _score_preflight_sanity(st, bpe_tok, device, cdtype)
    payload["preflight_tgrnn03_step0"] = preflight
    torch.save(payload, init_pt)
    del st
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"[20L Step 1] Step-0 5/5 WHT-128 Tile4x128 preflight PASSED -> {init_pt}", flush=True)
    return init_pt


def _load_kl_prune_lattices(
    nbest_paths: Sequence[Path], bpe_tok: ByteLevelBpeTokenizer, n_lattices: int = 384, max_k: int = 24, max_len: int = 44,
) -> list[list[tuple[list[int], int]]]:
    lattices: list[list[tuple[list[int], int]]] = []
    for p in nbest_paths:
        if not p.exists():
            continue
        with open_maybe_gz(p) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cands = filter_eligible_candidates(row, max_k=max_k)
                if len(cands) < 2:
                    continue
                comm = row.get("committed_prefix", "") or ""
                items: list[tuple[list[int], int]] = []
                for c in cands:
                    ne = not bool(c.get("has_incomplete_tail", False))
                    sq, clen, _ = bpe_tok.frame_sequence(comm, c["text"], max_seq_len=max_len, include_eos=ne)
                    if len(sq) >= 2 and clen > 0:
                        items.append((sq, clen))
                if len(items) >= 2:
                    lattices.append(items)
                if len(lattices) >= n_lattices:
                    return lattices
    return lattices


def prune_layers_iterative_lattice_kl(
    init_28l_pt: Path,
    nbest_paths: Sequence[Path],
    out_json: Path,
    target_layers: int = 20,
    step_drop: int = 2,
    pin_first: int = 2,
    pin_last: int = 2,
    n_lattices: int = 384,
    pair_pool_size: int = 6,
) -> list[int]:
    """Iterative 2-layer-at-a-time Lattice-KL pruning (`28L -> 26L -> 24L -> 22L -> 20L`)."""
    import torch
    import torch.nn.functional as F

    if out_json.exists():
        rec = json.loads(out_json.read_text(encoding="utf-8"))
        if len(rec.get("active_layers", [])) == target_layers:
            print(f"[20L Step 2] Reusing KL-pruned {target_layers}L selection: {rec['active_layers']}", flush=True)
            return [int(x) for x in rec["active_layers"]]
        active_layers = [int(x) for x in rec["active_layers"]]
        rounds_log = list(rec.get("rounds", []))
    else:
        active_layers = []
        rounds_log = []

    t0 = time.perf_counter()
    pl = torch.load(init_28l_pt, map_location="cpu", weights_only=False)
    n_src = len(pl["layers"])
    if not active_layers:
        active_layers = list(range(n_src))
    bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    lattices = _load_kl_prune_lattices(nbest_paths, bpe_tok, n_lattices=n_lattices, max_k=24, max_len=44)
    assert lattices, f"No calibration lattices found in {nbest_paths} for KL layer pruning"

    cfg28 = make_tgrnn03_20l_1024_config(n_layers=n_src, d_ff=int(pl["layers"][0]["w_gate"].shape[0]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdtype = get_compute_dtype() if device == "cuda" else torch.float32
    student = build_student_module(pl, cfg28).to(device).eval()

    # Flatten unique sequences for fast batched inference across all candidate layer subsets.
    flat_seqs: list[tuple[list[int], int]] = []
    lat_spans: list[tuple[int, int]] = []
    for items in lattices:
        s0 = len(flat_seqs)
        flat_seqs.extend(items)
        lat_spans.append((s0, len(flat_seqs)))
    seq_order = sorted(range(len(flat_seqs)), key=lambda i: len(flat_seqs[i][0]))
    bs = (96 if is_t4_or_low_vram() else 192) if device == "cuda" else 32

    @torch.inference_mode()
    def eval_layer_subset_logprobs(layer_indices: Sequence[int]) -> list[torch.Tensor]:
        all_layers = student.layers
        scores = np.zeros(len(flat_seqs), dtype=np.float64)
        for off in range(0, len(seq_order), bs):
            sub_idx = seq_order[off : off + bs]
            max_l = max(2, max(len(flat_seqs[i][0]) for i in sub_idx))
            ids_t = torch.full((len(sub_idx), max_l), PAD_ID, dtype=torch.long, device=device)
            amask = torch.zeros((len(sub_idx), max_l - 1), dtype=torch.bool, device=device)
            for bi, si in enumerate(sub_idx):
                sq, clen = flat_seqs[si]
                ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                amask[bi, clen - 1 : len(sq) - 1] = True
            inp, tgt = ids_t[:, :-1], ids_t[:, 1:]
            x = F.embedding(inp, student.tok_emb.to(cdtype))
            t_len, half = x.shape[1], cfg28.head_dim // 2
            cos = student.cos_buf[:t_len].view(1, 1, t_len, half).to(cdtype)
            sin = student.sin_buf[:t_len].view(1, 1, t_len, half).to(cdtype)
            for li in layer_indices:
                x = student._run_block(all_layers[li], x, cos, sin, False)
            hf = student._rms(x, student.final_norm_w)
            active_idx = amask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
            out_flat = torch.zeros(inp.numel(), dtype=torch.float32, device=device)
            if active_idx.numel() > 0:
                hf_act = hf.reshape(-1, cfg28.d_model).index_select(0, active_idx)
                tgt_act = tgt.reshape(-1).index_select(0, active_idx)
                emb_c = student.tok_emb.to(hf_act.dtype)
                lp_chunks = []
                for ro in range(0, hf_act.shape[0], 512):
                    lg = F.linear(hf_act[ro : ro + 512], emb_c).float()
                    lp_chunks.append(lg.gather(1, tgt_act[ro : ro + 512].unsqueeze(1)).squeeze(1) - torch.logsumexp(lg, dim=-1))
                out_flat = out_flat.scatter(0, active_idx, torch.cat(lp_chunks, dim=0))
            step_lps = out_flat.view(len(sub_idx), max_l - 1).cpu().numpy()
            for bi, si in enumerate(sub_idx):
                sq, clen = flat_seqs[si]
                scores[si] = float(np.sum(step_lps[bi, clen - 1 : len(sq) - 1]))
        return [torch.tensor(scores[s0:s1], dtype=torch.float64) for s0, s1 in lat_spans]

    parent_scores = eval_layer_subset_logprobs(list(range(n_src)))
    parent_probs = [F.softmax(sc, dim=0) for sc in parent_scores]
    parent_logp = [F.log_softmax(sc, dim=0) for sc in parent_scores]

    def mean_lattice_kl(cand_scores: list[torch.Tensor]) -> float:
        kl_tot = 0.0
        for p, lp, c_sc in zip(parent_probs, parent_logp, cand_scores):
            q_lp = F.log_softmax(c_sc, dim=0)
            kl_tot += float(torch.sum(p * (lp - q_lp)).item())
        return kl_tot / max(1, len(parent_probs))

    while len(active_layers) > target_layers:
        drop_now = min(step_drop, len(active_layers) - target_layers)
        interior = active_layers[pin_first : len(active_layers) - pin_last]
        single_kls: list[tuple[float, int]] = []
        for li in interior:
            sub = [x for x in active_layers if x != li]
            kl_v = mean_lattice_kl(eval_layer_subset_logprobs(sub))
            single_kls.append((kl_v, li))
        single_kls.sort(key=lambda x: x[0])

        if drop_now == 1 or len(single_kls) < 2:
            dropped = [single_kls[0][1]]
            best_kl = single_kls[0][0]
        else:
            pool = [li for _, li in single_kls[: max(drop_now, pair_pool_size)]]
            best_kl, best_combo = float("inf"), tuple(pool[:drop_now])
            for combo in itertools.combinations(pool, drop_now):
                drop_set = set(combo)
                sub = [x for x in active_layers if x not in drop_set]
                kl_v = mean_lattice_kl(eval_layer_subset_logprobs(sub))
                if kl_v < best_kl:
                    best_kl, best_combo = kl_v, combo
            dropped = sorted(best_combo)

        active_layers = [x for x in active_layers if x not in set(dropped)]
        rounds_log.append({
            "remaining_layers": len(active_layers),
            "dropped": dropped,
            "mean_lattice_kl": round(best_kl, 6),
            "single_top6": [(li, round(kl_v, 6)) for kl_v, li in single_kls[:6]],
        })
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({
            "target_layers": target_layers, "n_lattices": len(lattices),
            "active_layers": active_layers, "rounds": rounds_log,
        }, indent=2), encoding="utf-8")
        print(
            f"[20L Step 2] Pruned {dropped} -> {len(active_layers)}L | mean_KL={best_kl:.5f} | "
            f"elapsed={(time.perf_counter() - t0) / 60:.1f}m",
            flush=True,
        )

    del student
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return active_layers


def _collect_calib_clauses(blocklist_gz: Path, hufu_txt: Path | None, n_clauses: int = 512) -> list[str]:
    bl_lines, bl_5g = load_decontam_blocklist(blocklist_gz) if blocklist_gz.exists() else (set(), set())
    clauses: list[str] = []
    if hufu_txt is not None and hufu_txt.exists():
        for line in hufu_txt.read_text(encoding="utf-8").splitlines():
            s = normalize_bpe_text(line)
            if 8 <= len(s) <= 44 and not is_contaminated(s, bl_lines, bl_5g):
                clauses.append(s)
                if len(clauses) >= n_clauses:
                    break
    if len(clauses) < 64:
        clauses.extend(list(_FALLBACK_CALIB_CLAUSES) * max(1, (64 - len(clauses) + len(_FALLBACK_CALIB_CLAUSES) - 1) // len(_FALLBACK_CALIB_CLAUSES)))
    return clauses[:n_clauses]


def prune_swiglu_channels_ridge(
    init_28l_pt: Path,
    selected_layers: Sequence[int],
    out_pruned_pt: Path,
    blocklist_gz: Path,
    hufu_txt: Path | None,
    target_dff: int = 2048,
    n_clauses: int = 512,
    ridge_lambda_rel: float = 1e-3,
) -> Path:
    """Sequential layer-by-layer calibration-activation SwiGLU channel pruning (`3072 -> 2048`) with float64 ridge `w_down` refit."""
    import torch
    import torch.nn.functional as F

    if out_pruned_pt.exists():
        print(f"[20L Step 3] Reusing SwiGLU-pruned checkpoint: {out_pruned_pt}", flush=True)
        return out_pruned_pt

    t0 = time.perf_counter()
    pl28 = torch.load(init_28l_pt, map_location="cpu", weights_only=False)
    bpe_tok = ByteLevelBpeTokenizer(pl28["vocab_bytes_list"], pl28["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    clauses = _collect_calib_clauses(blocklist_gz, hufu_txt, n_clauses=n_clauses)

    src_dff = int(pl28["layers"][0]["w_gate"].shape[0])
    n_layers = len(selected_layers)
    cfg_src = make_tgrnn03_20l_1024_config(n_layers=n_layers, d_ff=src_dff)
    pl20 = {
        "tok_emb": pl28["tok_emb"],
        "layers": [pl28["layers"][int(li)] for li in selected_layers],
        "final_norm_w": pl28["final_norm_w"],
        "snlm_w_z": pl28.get("snlm_w_z", torch.zeros(cfg_src.d_model, dtype=torch.float32)),
        "snlm_b_z": float(pl28.get("snlm_b_z", math.log(cfg_src.vocab_size))),
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdtype = get_compute_dtype() if device == "cuda" else torch.float32
    student = build_student_module(pl20, cfg_src).to(device).eval()

    seqs = [bpe_tok.frame_sequence("", s, max_seq_len=64, include_eos=True)[0] for s in clauses]
    seqs = [sq for sq in seqs if len(sq) >= 3]
    bs = 32 if device == "cuda" else 16
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for off in range(0, len(seqs), bs):
        sub = seqs[off : off + bs]
        max_l = max(len(x) for x in sub)
        ids = torch.full((len(sub), max_l), PAD_ID, dtype=torch.long)
        for bi, sq in enumerate(sub):
            ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
        batches.append((ids[:, :-1], ids[:, :-1] != PAD_ID))

    # Propagate hidden states layer-by-layer on CPU/GPU so each pruned layer's ridge refit adapts to earlier layers.
    hidden_batches: list[torch.Tensor] = []
    with torch.inference_mode():
        emb_c = student.tok_emb.to(cdtype)
        for inp_cpu, _ in batches:
            hidden_batches.append(F.embedding(inp_cpu.to(device), emb_c).cpu())

    pruned_layers: list[dict[str, torch.Tensor]] = []
    layer_errs: list[float] = []
    half = cfg_src.head_dim // 2
    kv_rep = cfg_src.n_heads // cfg_src.n_kv_heads

    with torch.inference_mode():
        for li in range(n_layers):
            blk = student.layers[li]
            gram_zz = torch.zeros((src_dff, src_dff), dtype=torch.float64, device=device)
            post_attn_batches: list[torch.Tensor] = []
            tok_count = 0

            for (inp_cpu, valid_cpu), x_cpu in zip(batches, hidden_batches):
                x = x_cpu.to(device, dtype=cdtype)
                valid = valid_cpu.to(device)
                b_sz, t_len, _ = x.shape
                cos = student.cos_buf[:t_len].view(1, 1, t_len, half).to(cdtype)
                sin = student.sin_buf[:t_len].view(1, 1, t_len, half).to(cdtype)
                h = student._rms(x, blk.attn_norm_w)
                q = student._rms(F.linear(h, blk.w_q.to(cdtype)).view(b_sz, t_len, cfg_src.n_heads, cfg_src.head_dim), blk.q_norm_w).transpose(1, 2)
                k = student._rms(F.linear(h, blk.w_k.to(cdtype)).view(b_sz, t_len, cfg_src.n_kv_heads, cfg_src.head_dim), blk.k_norm_w).transpose(1, 2)
                v = F.linear(h, blk.w_v.to(cdtype)).view(b_sz, t_len, cfg_src.n_kv_heads, cfg_src.head_dim).transpose(1, 2)
                q = torch.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
                k = torch.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)
                if kv_rep > 1:
                    k, v = k.repeat_interleave(kv_rep, dim=1), v.repeat_interleave(kv_rep, dim=1)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(b_sz, t_len, cfg_src.q_dim)
                x_pa = x + F.linear(ao, blk.w_o.to(cdtype))
                post_attn_batches.append(x_pa.cpu())

                h2 = student._rms(x_pa, blk.ffn_norm_w)
                z = (F.silu(F.linear(h2, blk.w_gate.to(cdtype)).float()) * F.linear(h2, blk.w_up.to(cdtype)).float())
                z_v = z[valid].to(torch.float64)  # (N_batch, src_dff)
                gram_zz.add_(z_v.T @ z_v)
                tok_count += int(z_v.shape[0])

            wg_new, wu_new, wd_new, _, rel_err = prune_swiglu_layer_ridge_from_gram(
                blk.w_gate.detach().cpu().float().numpy(),
                blk.w_up.detach().cpu().float().numpy(),
                blk.w_down.detach().cpu().float().numpy(),
                gram_zz.cpu().numpy(),
                target_dff=target_dff,
                ridge_lambda_rel=ridge_lambda_rel,
            )
            layer_errs.append(rel_err)

            wg_t = torch.from_numpy(wg_new).to(device, dtype=cdtype)
            wu_t = torch.from_numpy(wu_new).to(device, dtype=cdtype)
            wd_t = torch.from_numpy(wd_new).to(device, dtype=cdtype)
            next_hidden: list[torch.Tensor] = []
            for x_pa_cpu in post_attn_batches:
                x_pa = x_pa_cpu.to(device, dtype=cdtype)
                h2 = student._rms(x_pa, blk.ffn_norm_w)
                z_new = (F.silu(F.linear(h2, wg_t).float()) * F.linear(h2, wu_t).float()).to(cdtype)
                next_hidden.append((x_pa + F.linear(z_new, wd_t)).cpu())
            hidden_batches = next_hidden

            pruned_layers.append({
                "attn_norm_w": blk.attn_norm_w.detach().cpu().float().clone(),
                "w_q": blk.w_q.detach().cpu().to(torch.bfloat16).clone(),
                "w_k": blk.w_k.detach().cpu().to(torch.bfloat16).clone(),
                "w_v": blk.w_v.detach().cpu().to(torch.bfloat16).clone(),
                "q_norm_w": blk.q_norm_w.detach().cpu().float().clone(),
                "k_norm_w": blk.k_norm_w.detach().cpu().float().clone(),
                "w_o": blk.w_o.detach().cpu().to(torch.bfloat16).clone(),
                "ffn_norm_w": blk.ffn_norm_w.detach().cpu().float().clone(),
                "w_gate": torch.from_numpy(wg_new).to(torch.bfloat16),
                "w_up": torch.from_numpy(wu_new).to(torch.bfloat16),
                "w_down": torch.from_numpy(wd_new).to(torch.bfloat16),
            })
            print(
                f"[20L Step 3] Layer {li:2d}/{n_layers} (src={selected_layers[li]:2d}): d_ff {src_dff}->{target_dff} | "
                f"tokens={tok_count:,} | ridge_rel_L2={rel_err:.4f}",
                flush=True,
            )

    cfg20 = make_tgrnn03_20l_1024_config(n_layers=n_layers, d_ff=target_dff)
    out_pruned_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "cfg": cfg20.__dict__,
        "vocab_bytes_list": pl28["vocab_bytes_list"],
        "compact_merges": pl28["compact_merges"],
        "qwen_ids_for_compact": pl28["qwen_ids_for_compact"],
        "period_hf_id": pl28.get("period_hf_id"),
        "selected_layers": [int(x) for x in selected_layers],
        "swiglu_ridge_rel_l2": layer_errs,
        "tok_emb": pl28["tok_emb"],
        "layers": pruned_layers,
        "final_norm_w": pl28["final_norm_w"],
        "snlm_w_z": torch.zeros(cfg20.d_model, dtype=torch.float32),
        "snlm_b_z": float(math.log(cfg20.vocab_size)),
    }, out_pruned_pt)
    del student
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[20L Step 3] Saved SwiGLU-pruned 20L (mean rel_L2={sum(layer_errs)/len(layer_errs):.4f}) -> "
        f"{out_pruned_pt} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_pruned_pt


def _resolve_teacher_cache(
    wd: Path, ckpt_dir: Path, distill_paths: Sequence[Path], args: argparse.Namespace,
) -> Path:
    shared_ckpt = wd / "ckpt_tgrnn02"
    q06b_ckpt = wd / "ckpt_qwen06b"
    specialist_bin = args.specialist_tgrnn if args.specialist_tgrnn is not None else (wd / "tiger-qwen3-0.6b-28l.tgrnn")
    pct = int(round(args.specialist_weight * 100))
    blend_cands = [
        shared_ckpt / f"teacher_scores_14b_k24_blend{pct}.json.gz",
        ckpt_dir / f"teacher_scores_14b_k24_blend{pct}.json.gz",
        q06b_ckpt / f"teacher_scores_14b_k24_blend{pct}.json.gz",
    ]
    raw_cands = [
        shared_ckpt / "teacher_scores_14b_k24.json.gz",
        q06b_ckpt / "teacher_scores_14b_k24.json.gz",
        ckpt_dir / "teacher_scores_14b_k24.json.gz",
    ]
    if args.specialist_weight > 0.0:
        for p in blend_cands:
            if p.exists():
                print(f"[Teacher] Reusing cached specialist blend: {p}", flush=True)
                return p
    raw_tc = next((p for p in raw_cands if p.exists()), None)
    if raw_tc is None:
        raw_tc = score_nbest_with_teacher(
            ckpt_dir / "teacher_scores_14b_k24.json.gz", distill_paths,
            teacher_id=args.teacher, max_k=24, batch_size=args.teacher_bs, left_anchor="。", filter_ambiguous=True,
        )
    if args.specialist_weight > 0.0 and specialist_bin.exists():
        return blend_tgrnn_specialist_teacher_scores(
            specialist_bin, distill_paths, raw_tc, w_specialist=args.specialist_weight,
            max_k=24, left_anchor="。", out_cache_gz=ckpt_dir / f"teacher_scores_14b_k24_blend{pct}.json.gz",
        )
    return raw_tc


def _collect_val_rows_by_regime(distill_specs: Sequence[tuple[Path, float, float]], val_mod: int = 20) -> dict[str, list[dict[str, Any]]]:
    by_reg: dict[str, list[Path]] = {"5g_2code": [], "5g_std": [], "3g_2code": [], "3g_std": []}
    for p, _, _ in distill_specs:
        name = p.name
        if "5g_2code" in name:
            by_reg["5g_2code"].append(p)
        elif "5g_std" in name:
            by_reg["5g_std"].append(p)
        elif "3g_2code" in name:
            by_reg["3g_2code"].append(p)
        elif "3g_std" in name:
            by_reg["3g_std"].append(p)
    return {
        reg: collect_heldout_val_lattice_rows(paths, val_mod=val_mod, max_rows=1800)
        for reg, paths in by_reg.items()
    }


def _pack_train_lattices_disjoint(
    cache_pt: Path, distill_specs: Sequence[tuple[Path, float, float]], teacher_cache: Path,
    bpe_tok: ByteLevelBpeTokenizer, val_mod: int = 20,
):
    import torch

    if cache_pt.exists():
        print(f"[Pack] Reusing disjoint train K=24 lattices: {cache_pt}", flush=True)
        return torch.load(cache_pt, map_location="cpu", weights_only=False)
    with gzip.open(teacher_cache, "rt", encoding="utf-8") as f:
        t_scores = json.load(f)
    packed = [
        (pk, w)
        for p, w, af in distill_specs
        if (pk := pack_nbest_lattices(
            p, t_scores, bpe_tok, max_k=24, t_nb=44, left_anchor="。",
            filter_ambiguous=True, include_cer=True, eos_weight=0.25, alpha_fuse=af,
            exclude_val_split=True, val_mod=val_mod,
        )) is not None
    ]
    assert packed, "No K=24 train lattices packed!"
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, cache_pt)
    return packed


def _prepare_corpus_fast(
    wd: Path, ckpt_dir: Path, payload: dict[str, Any], corpus_prefix: str,
    target_rows: int, blocklist: Path, hufu_opt: Path | None,
) -> Path:
    search_dirs = [ckpt_dir, wd / "ckpt_tgrnn02", wd / "ckpt_qwen06b"]
    existing = find_existing_bpe_corpus(search_dirs, corpus_prefix=corpus_prefix)
    if existing is not None:
        print(f"[Corpus] Reusing existing {corpus_prefix} corpus: {existing}", flush=True)
        return existing
    npy_path, _ = build_or_load_bpe_corpus(
        ckpt_dir, payload["vocab_bytes_list"], payload["compact_merges"], blocklist, hufu_opt,
        target_rows=target_rows, seed=2026, corpus_prefix=corpus_prefix, save_sents_sample=False,
        extra_search_dirs=search_dirs,
    )
    return npy_path


def run_20l_1024_pipeline(phase: str, wd: Path, args: argparse.Namespace) -> None:
    import torch

    ckpt_dir = wd / "ckpt_tgrnn03"
    shared_q06b = wd / "ckpt_qwen06b"
    nb_dir = wd / "nbest"
    tigress, zh_lm, en_lex = wd / "tigress.dict.yaml", wd / "zh_lm.tsv", wd / "en_lexicon.tsv"
    blocklist, hufu_txt = wd / "eval_decontam_blocklist.json.gz", wd / "hufu_50k_decontam.txt"
    hufu_opt = hufu_txt if hufu_txt.exists() else None
    distill_specs = resolve_k24_distill_specs(nb_dir)
    distill_paths = [p for p, _, _ in distill_specs]
    dev_paths = resolve_chime_dev_paths(nb_dir, prefer_prefix="qwen06b_")

    init_28_pt = ckpt_dir / "phase1_tgrnn03_28l_intact.pt"
    kl_json = ckpt_dir / "phase2_20l_kl_prune.json"
    pruned_20_pt = ckpt_dir / "phase3_20l_dff2048_pruned.pt"
    healed_20_pt = ckpt_dir / "phase4_20l_healed.pt"

    if phase in ("pipeline_20l", "init_28l"):
        init_28_pt = run_step1_init_28l(ckpt_dir, shared_q06b, tigress, zh_lm, en_lex, args.base_model)
    if phase == "init_28l":
        return

    kl_sources = [p for p in distill_paths if "5g_2code" in p.name] + [dev_paths["5g_2code"]]
    if phase in ("pipeline_20l", "kl_prune_20l"):
        selected_20 = prune_layers_iterative_lattice_kl(
            init_28_pt, kl_sources, kl_json, target_layers=20, step_drop=2, pin_first=2, pin_last=2, n_lattices=args.kl_lattices,
        )
    else:
        selected_20 = [int(x) for x in json.loads(kl_json.read_text(encoding="utf-8"))["active_layers"]]
    if phase == "kl_prune_20l":
        return

    if phase in ("pipeline_20l", "swiglu_prune_20l"):
        pruned_20_pt = prune_swiglu_channels_ridge(
            init_28_pt, selected_20, pruned_20_pt, blocklist, hufu_opt, target_dff=2048, n_clauses=args.swiglu_clauses,
        )
    if phase == "swiglu_prune_20l":
        return

    pl20 = torch.load(pruned_20_pt, map_location="cpu", weights_only=False)
    cfg20 = make_tgrnn03_20l_1024_config(n_layers=20, d_ff=2048)
    corpus_npy = _prepare_corpus_fast(wd, ckpt_dir, pl20, "corpus_32k", args.corpus_rows_20l, blocklist, hufu_opt)

    if phase in ("pipeline_20l", "heal_20l"):
        healed_20_pt = run_online_kl_distill(
            healed_20_pt, ckpt_dir / "phase4_20l_heal_resume.pt",
            pl20, pl20["qwen_ids_for_compact"], corpus_npy, cfg20,
            online_teacher_id=args.online_teacher, steps=args.heal_steps_20l, batch_size=64,
            lr_max=3.5e-5, lr_min=4.0e-6, kd_temp=1.5, emb_lr_mult=0.25, grad_clip=0.5,
            save_bf16=True, tag="TGRNN03-20L Heal", save_every_sec=args.save_every_sec,
        )
    if phase == "heal_20l":
        return

    teacher_cache = _resolve_teacher_cache(wd, ckpt_dir, distill_paths, args)
    bpe_tok = ByteLevelBpeTokenizer(pl20["vocab_bytes_list"], pl20["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    tc_tag = teacher_cache.name.replace(".json.gz", "")
    packed = _pack_train_lattices_disjoint(ckpt_dir / f"packed_k24_32k_disjoint_{tc_tag}.pt", distill_specs, teacher_cache, bpe_tok, val_mod=args.val_mod)
    extra_val = _collect_val_rows_by_regime(distill_specs, val_mod=args.val_mod)

    if healed_20_pt.exists():
        init_sd = torch.load(healed_20_pt, map_location="cpu", weights_only=False)["student"]
    else:
        init_sd = {
            "tok_emb": pl20["tok_emb"], "final_norm_w": pl20["final_norm_w"],
            "snlm_w_z": pl20["snlm_w_z"], "snlm_b_z": torch.tensor(float(pl20["snlm_b_z"]), dtype=torch.float32),
            **{f"layers.{i}.{k}": v for i, ld in enumerate(pl20["layers"]) for k, v in ld.items()},
        }

    out_bin = args.out_bin or (wd / "tiger-qwen3-tgrnn03-20l.tgrnn")
    out_rep = args.out_report or (wd / "tgrnn03_20l_report.json")
    rep = run_exact_z_lattice_qat_and_export(
        "Tiger-Qwen3-TGRNN03-20L", cfg20, init_sd, pl20, packed, corpus_npy, dev_paths,
        ckpt_dir, out_bin, steps=args.qat_steps_20l, lr_peak=2.5e-5, lr_min=3.0e-6,
        micro_nb_bs=2, grad_accum=args.grad_accum_qat, grad_checkpoint=True, seed=2030,
        extra_val_rows_by_regime=extra_val, save_every_sec=args.save_every_sec,
    )
    rep.update({
        "base_model": args.base_model, "online_teacher": args.online_teacher,
        "teacher_cache": str(teacher_cache), "selected_20_layers": selected_20,
        "swiglu_ridge_rel_l2": pl20.get("swiglu_ridge_rel_l2"),
    })
    out_rep.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


def run_compact_24k_pipeline(tier: str, phase: str, wd: Path, args: argparse.Namespace) -> None:
    import torch

    assert tier in ("10l", "12l")
    ckpt_dir = wd / "ckpt_tgrnn03"
    nb_dir = wd / "nbest"
    tigress, zh_lm, en_lex = wd / "tigress.dict.yaml", wd / "zh_lm.tsv", wd / "en_lexicon.tsv"
    blocklist, hufu_txt = wd / "eval_decontam_blocklist.json.gz", wd / "hufu_50k_decontam.txt"
    hufu_opt = hufu_txt if hufu_txt.exists() else None
    distill_specs = resolve_k24_distill_specs(nb_dir)
    distill_paths = [p for p, _, _ in distill_specs]
    dev_paths = resolve_chime_dev_paths(nb_dir, prefer_prefix="qwen06b_")

    cfg = make_tgrnn03_10l_512_config(10) if tier == "10l" else make_tgrnn03_12l_640_config(12)
    tag_short = "10l_512" if tier == "10l" else "12l_640"
    tag_name = "Tiger-Qwen3-TGRNN03-10L" if tier == "10l" else "Tiger-Qwen3-TGRNN03-12L"
    default_bin = wd / (f"tiger-qwen3-tgrnn03-{tier}.tgrnn")
    default_rep = wd / (f"tgrnn03_{tier}_report.json")

    vocab_24k_pt = ckpt_dir / "phase1_tgrnn03_24k_10l_512_init.pt"
    init_pt = ckpt_dir / f"phase1_tgrnn03_24k_{tag_short}_init.pt"
    distilled_pt = ckpt_dir / f"phase3_tgrnn03_24k_{tag_short}_distilled.pt"

    if phase in (f"pipeline_{tier}", f"init_{tier}"):
        reuse_v = vocab_24k_pt if (vocab_24k_pt != init_pt and vocab_24k_pt.exists()) else None
        # Step-0 initialization BEFORE online-KL distillation (never apply post-pretrain SVD or wipe trained RMSNorms).
        compact_qwen3_bpe_and_init(
            init_pt, cfg, tigress, zh_lm, en_lexicon_path=en_lex,
            base_model_id=args.base_model, top_cjk_chars=9200, top_en_words=2800,
            cjk_merges_first=True, use_period_bos_eos=True,
            svd_project=(args.compact_init == "svd"), gqa_group_align=(args.compact_init == "svd"),
            reuse_vocab_from=reuse_v, fresh_init=(args.compact_init == "fresh"),
            init_seed=(10512 if tier == "10l" else 12640),
        )
    if phase == f"init_{tier}":
        return

    pl = torch.load(init_pt, map_location="cpu", weights_only=False)
    corpus_npy = _prepare_corpus_fast(wd, ckpt_dir, pl, "corpus_24k", args.corpus_rows_compact, blocklist, hufu_opt)

    if phase in (f"pipeline_{tier}", f"distill_{tier}"):
        distilled_pt = run_online_kl_distill(
            distilled_pt, ckpt_dir / f"phase3_tgrnn03_24k_{tag_short}_resume.pt",
            pl, pl["qwen_ids_for_compact"], corpus_npy, cfg,
            online_teacher_id=args.online_teacher, steps=args.distill_steps_compact, batch_size=128,
            lr_max=1.0e-3, lr_min=8.0e-5, kd_temp=1.5, emb_lr_mult=1.0, grad_clip=1.0,
            save_bf16=True, tag=f"{tag_name} Online-KL", save_every_sec=args.save_every_sec,
        )
    if phase == f"distill_{tier}":
        return

    teacher_cache = _resolve_teacher_cache(wd, ckpt_dir, distill_paths, args)
    bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    tc_tag = teacher_cache.name.replace(".json.gz", "")
    packed = _pack_train_lattices_disjoint(ckpt_dir / f"packed_k24_24k_disjoint_{tc_tag}.pt", distill_specs, teacher_cache, bpe_tok, val_mod=args.val_mod)
    extra_val = _collect_val_rows_by_regime(distill_specs, val_mod=args.val_mod)

    d_ck = torch.load(distilled_pt, map_location="cpu", weights_only=False)
    out_bin = args.out_bin or default_bin
    out_rep = args.out_report or default_rep
    rep = run_exact_z_lattice_qat_and_export(
        tag_name, cfg, d_ck["student"], pl, packed, corpus_npy, dev_paths,
        ckpt_dir, out_bin, steps=args.qat_steps_compact, lr_peak=5.0e-5, lr_min=5.0e-6,
        micro_nb_bs=4, grad_accum=4, grad_checkpoint=False, seed=(1030 if tier == "10l" else 1230),
        extra_val_rows_by_regime=extra_val, save_every_sec=args.save_every_sec,
    )
    rep.update({
        "base_model": args.base_model, "online_teacher": args.online_teacher,
        "compact_init": args.compact_init, "teacher_cache": str(teacher_cache),
    })
    out_rep.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


def run_self_test() -> None:
    t0 = time.perf_counter()
    cfg20 = make_tgrnn03_20l_1024_config()
    cfg10 = make_tgrnn03_10l_512_config()
    cfg12 = make_tgrnn03_12l_640_config()

    assert ARCH_FLAGS_TGRNN03 == 439
    assert cfg20.arch_flags == 439 and cfg10.arch_flags == 439 and cfg12.arch_flags == 439
    assert cfg20.vocab_size == 32768 and cfg20.d_model == 1024 and cfg20.n_layers == 20 and cfg20.d_ff == 2048
    assert cfg20.n_heads == 16 and cfg20.n_kv_heads == 8 and cfg20.head_dim == 128 and cfg20.q_dim == 2048 and cfg20.kv_dim == 1024
    assert cfg10.vocab_size == 24576 and cfg10.d_model == 512 and cfg10.n_layers == 10 and cfg10.d_ff == 1536
    assert cfg12.vocab_size == 24576 and cfg12.d_model == 640 and cfg12.n_layers == 12 and cfg12.d_ff == 1792
    assert cfg12.n_heads == 10 and cfg12.n_kv_heads == 2 and cfg12.head_dim == 64 and cfg12.q_dim == 640 and cfg12.kv_dim == 128

    est_20 = estimate_tgrnn03_bytes(cfg20)
    est_10 = estimate_tgrnn03_bytes(cfg10)
    est_12 = estimate_tgrnn03_bytes(cfg12)
    est_20_mib, est_10_mib, est_12_mib = est_20 / (1024**2), est_10 / (1024**2), est_12 / (1024**2)
    assert 144.0 <= est_20_mib <= 148.0, f"Unexpected 20L-1024 projected MiB: {est_20_mib:.2f}"
    assert 21.0 <= est_10_mib <= 24.0, f"Unexpected 10L-512 projected MiB: {est_10_mib:.2f}"
    assert 33.0 <= est_12_mib <= 37.0, f"Unexpected 12L-640 projected MiB: {est_12_mib:.2f}"

    assert count_cjk_chars_in_token("我".encode("utf-8")) == 1
    assert count_cjk_chars_in_token("我们".encode("utf-8")) == 2
    assert count_cjk_chars_in_token(b"Rust") == 1
    assert count_cjk_chars_in_token(b"\xe6\x88") == 1  # partial UTF-8 -> clamped to 1

    # Verify deterministic val split predicate across stdlib path.
    val_hits = sum(1 for i in range(1000) if is_val_lattice_row({"expected": [f"测试句子{i}"]}, val_mod=20))
    assert 30 <= val_hits <= 75, f"Unexpected 5% val split count: {val_hits}/1000"

    if np is None:
        hdr = bytearray(HEADER_SIZE)
        hdr[0:8] = MAGIC_V3
        struct.pack_into("<IIQQIHHf", hdr, 168, cfg20.head_dim, cfg20.arch_flags, 0, 0, 0, cfg20.bos_id, cfg20.eos_id, 0.85)
        struct.pack_into("<7f", hdr, 204, 0.45, 0.12, 4.2, 0.18, 0.0, 0.0, 1.0)
        assert hdr[0:8] == b"TGRNN03\x00" and struct.unpack_from("<II", hdr, 168) == (128, 439)
        assert abs(struct.unpack_from("<f", hdr, 200)[0] - 0.85) < 1e-6
        assert abs(struct.unpack_from("<f", hdr, 228)[0] - 1.0) < 1e-6
        print(
            f"[self-test tgrnn03 stdlib] PASS (20L={est_20_mib:.2f} MiB, 10L={est_10_mib:.2f} MiB, "
            f"12L={est_12_mib:.2f} MiB in {(time.perf_counter() - t0)*1000:.1f} ms)"
        )
        return

    # 1. Verify WHT-128 orthogonality, self-inverse, inner-product invariance, and outlier flattening.
    rng = np.random.default_rng(128)
    x_wht = rng.normal(0.0, 1.0, size=(8, 256)).astype(np.float32)
    y_wht = fwht128_numpy(x_wht)
    x_back = fwht128_numpy(y_wht)
    assert float(np.max(np.abs(x_back - x_wht))) < 1e-5
    w_wht = rng.normal(0.0, 0.2, size=(16, 256)).astype(np.float32)
    dot_orig = x_wht @ w_wht.T
    dot_rot = y_wht @ fwht128_numpy(w_wht).T
    assert float(np.max(np.abs(dot_orig - dot_rot))) < 1e-4
    spike = np.zeros((1, 128), dtype=np.float32)
    spike[0, 17] = 64.0
    spike_rot = fwht128_numpy(spike)
    assert float(np.max(np.abs(spike_rot))) < 6.0  # 64 / sqrt(128) = 5.657

    # 2. Synthetic TGRNN03 binary round-trip: non-multiple-of-4 vocab (263), WHT-128, Exact-Z, 4-regime header, BOS char scaling.
    vocab_bytes: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    merges: list[tuple[int, int, int]] = []

    def add_m(l_id: int, r_id: int) -> int:
        nid = len(vocab_bytes)
        vocab_bytes.append(vocab_bytes[l_id] + vocab_bytes[r_id])
        merges.append((l_id, r_id, nid))
        return nid

    b2id = lambda b: 3 + b
    wo_id = add_m(add_m(b2id(0xE6), b2id(0x88)), b2id(0x91))
    men_id = add_m(add_m(b2id(0xE4), b2id(0xBB)), b2id(0xAC))
    women_id = add_m(wo_id, men_id)
    _ab_id = add_m(b2id(ord("a")), b2id(ord("b")))
    v_blob_len = sum(2 + len(b) for b in vocab_bytes)
    assert len(vocab_bytes) == 265 and len(vocab_bytes) % 4 == 1  # exercise padded_rows tail!

    mini = Tgrnn03Config(
        vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64,
        d_ff=256, max_seq_len=32, bos_first_tok_scale=0.75, bos_char_scale_3g=0.75, bos_char_scale_5g=1.0,
        alpha_3g=0.30, eos_w_3g=0.10, gate_tau_3g=3.2, lambda_3g=0.15, gamma_3g=0.0, bo_gate_3g=0.0,
        alpha_3g_2code=0.58, eos_w_3g_2code=0.15, gate_tau_3g_2code=5.5, lambda_3g_2code=0.22, gamma_3g_2code=0.0, bo_gate_3g_2code=0.0,
        alpha_5g=0.25, eos_w_5g=0.08, gate_tau_5g=2.4, lambda_5g=0.10, gamma_5g=0.0, bo_gate_5g=1.10,
        alpha_5g_2code=0.50, eos_w_5g_2code=0.12, gate_tau_5g_2code=4.2, lambda_5g_2code=0.18, gamma_5g_2code=0.0, bo_gate_5g_2code=1.40,
        arch_flags=ARCH_FLAGS_TGRNN03,
    )
    mini_plain = Tgrnn03Config(**{**mini.__dict__, "arch_flags": ARCH_FLAGS_TGRNN03 & ~FLAG_WHT128_WDOWN})
    mini_untied = Tgrnn03Config(**{**mini.__dict__, "arch_flags": ARCH_FLAGS_TGRNN03 & ~FLAG_TIED_LM_HEAD})
    w_syn = make_synthetic_tgrnn03_weights(mini, seed=42)
    w_untied = make_synthetic_tgrnn03_weights(mini_untied, seed=42)

    with tempfile.TemporaryDirectory() as td:
        p_wht = Path(td) / "mini_wht.tgrnn"
        p_plain = Path(td) / "mini_plain.tgrnn"
        p_untied = Path(td) / "mini_untied.tgrnn"

        n_wht = write_tgrnn03_binary(p_wht, mini, vocab_bytes, merges, w_syn)
        assert n_wht == p_wht.stat().st_size == estimate_tgrnn03_bytes(mini, v_blob_len, len(merges))
        n_plain = write_tgrnn03_binary(p_plain, mini_plain, vocab_bytes, merges, w_syn)
        assert n_plain == p_plain.stat().st_size == estimate_tgrnn03_bytes(mini_plain, v_blob_len, len(merges))
        n_unt = write_tgrnn03_binary(p_untied, mini_untied, vocab_bytes, merges, w_untied)
        assert n_unt == p_untied.stat().st_size == estimate_tgrnn03_bytes(mini_untied, v_blob_len, len(merges))

        rd_wht = open_numpy_tgrnn_reader(p_wht)
        assert isinstance(rd_wht, NumpyTgrnn03ExactZReader) and rd_wht.has_wht128_wdown
        assert rd_wht.active_fusion_params(False, False)["alpha"] == np.float32(0.30)
        assert rd_wht.active_fusion_params(False, True)["alpha"] == np.float32(0.58)
        assert rd_wht.active_fusion_params(True, False)["alpha"] == np.float32(0.25)
        assert rd_wht.active_fusion_params(True, True)["alpha"] == np.float32(0.50)
        assert abs(rd_wht.bos_char_scale(False) - 0.75) < 1e-6 and abs(rd_wht.bos_char_scale(True) - 1.0) < 1e-6

        # Exact-Z sum_v P(v|h) == 1.0 +- 1e-5
        hf0 = rd_wht.forward_hidden([BOS_ID], quant_mode="f32")[0]
        logits0 = (rd_wht.lm_head @ hf0).astype(np.float64)
        lse0 = float(np.max(logits0)) + math.log(float(np.sum(np.exp(logits0 - np.max(logits0)))))
        prob_sum = float(np.sum(np.exp(logits0 - lse0)))
        assert abs(prob_sum - 1.0) < 1e-5, f"Exact-Z sum drift: {prob_sum}"

        # WHT-128 folded vs plain unfolded close agreement (< 2e-2 nats under s4 quant)
        rd_plain = NumpyTgrnn03ExactZReader(p_plain)
        ll_w, eos_w = rd_wht.score_candidate("我们", "我们", include_eos=True, has_fivegram=True, quant_mode="i8")
        ll_p, eos_p = rd_plain.score_candidate("我们", "我们", include_eos=True, has_fivegram=True, quant_mode="i8")
        assert abs(ll_w - ll_p) < 2e-2 and abs(eos_w - eos_p) < 2e-2

        # Character-normalized BOS scaling invariance: 1-char "我" -> 0.75x, merged 2-char "我们" -> 0.875x
        assert rd_wht.tokenizer.encode("我") == [wo_id] and rd_wht.tokenizer.encode("我们") == [women_id]
        ll_wo_5g, _ = rd_wht.score_candidate("", "我", include_eos=False, has_fivegram=True, quant_mode="i8")
        ll_wo_3g, _ = rd_wht.score_candidate("", "我", include_eos=False, has_fivegram=False, quant_mode="i8")
        ll_wm_5g, _ = rd_wht.score_candidate("", "我们", include_eos=False, has_fivegram=True, quant_mode="i8")
        ll_wm_3g, _ = rd_wht.score_candidate("", "我们", include_eos=False, has_fivegram=False, quant_mode="i8")
        assert abs(ll_wo_3g - 0.75 * ll_wo_5g) < 1e-6
        assert abs(ll_wm_3g - 0.875 * ll_wm_5g) < 1e-6

        # Header patch round-trip
        mini_patch = Tgrnn03Config(**mini.__dict__)
        mini_patch.alpha_3g_2code = 0.20
        mini_patch.bos_char_scale_3g = 0.85
        patch_tgrnn03_calibration_header(p_wht, mini_patch)
        rd_patched = NumpyTgrnn03ExactZReader(p_wht)
        assert abs(rd_patched.active_fusion_params(False, True)["alpha"] - 0.20) < 1e-6
        assert abs(rd_patched.bos_char_scale(False) - 0.85) < 1e-6

        # 3. Fast offline corpus retokenizer round-trip (stdlib/NumPy fallback)
        src_npy = Path(td) / "src_corpus.npy"
        dst_npy = Path(td) / "dst_corpus.npy"
        src_vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
        src_tok = ByteLevelBpeTokenizer(src_vocab_bytes, [], bos_id=BOS_ID, eos_id=EOS_ID)
        sample_texts = ["我们", "我", "我们abc", "abc我们"] * 8
        src_arr = np.full((len(sample_texts), 32), PAD_ID, dtype=np.uint16)
        for ri, txt in enumerate(sample_texts):
            sq = [BOS_ID] + src_tok.encode(txt) + [EOS_ID]
            src_arr[ri, : len(sq)] = sq
        np.save(src_npy, src_arr)
        retokenize_bpe_corpus_offline(src_npy, src_vocab_bytes, vocab_bytes, merges, dst_npy, pack_len=32)
        dst_arr = np.load(dst_npy)
        # "我" and "我们" each merge to 1 token (filtered by len >= 2), leaving "我们abc" and "abc我们" (16 rows).
        assert dst_arr.shape[0] == 16, f"Expected 16 retokenized rows, got {dst_arr.shape}"
        assert int(dst_arr[0, 0]) == BOS_ID and int(dst_arr[0, 1]) == women_id and int(dst_arr[0, 2]) == _ab_id

    # 4. SwiGLU ridge refit unit test: low-rank / sparse-channel FFN should reconstruct with < 1e-3 relative L2 error!
    rng_s = np.random.default_rng(77)
    d_model_s, d_ff_s, target_s, n_tok_s = 64, 96, 64, 256
    wg_s = rng_s.normal(0, 0.2, size=(d_ff_s, d_model_s)).astype(np.float32)
    wu_s = rng_s.normal(0, 0.2, size=(d_ff_s, d_model_s)).astype(np.float32)
    wd_s = rng_s.normal(0, 0.2, size=(d_model_s, d_ff_s)).astype(np.float32)
    # Make 32 channels tiny so pruning 96 -> 64 should have near-zero error; ridge refit must beat naive slicing!
    z_s = rng_s.normal(0, 1.0, size=(n_tok_s, d_ff_s)).astype(np.float64)
    z_s[:, 64:] *= 0.05
    # Add correlation between kept and dropped channels so ridge refit strictly beats naive slicing
    z_s[:, 64:] += 0.4 * z_s[:, :32]
    y_true = z_s @ wd_s.astype(np.float64).T
    wg_p, wu_p, wd_p, keep_idx, rel_err = prune_swiglu_layer_ridge_numpy(wg_s, wu_s, wd_s, z_s, target_dff=target_s)
    assert wg_p.shape == (target_s, d_model_s) and wu_p.shape == (target_s, d_model_s) and wd_p.shape == (d_model_s, target_s)
    naive_err = float(np.linalg.norm(y_true - z_s[:, keep_idx] @ wd_s[:, keep_idx].T) / np.linalg.norm(y_true))
    actual_err = float(np.linalg.norm(y_true - z_s[:, keep_idx] @ wd_p.T) / np.linalg.norm(y_true))
    assert abs(actual_err - rel_err) < 1e-6, f"Gram error formula drift: {actual_err} vs {rel_err}"
    assert actual_err < naive_err * 0.5, f"Ridge refit did not beat naive slice: ridge={actual_err:.5f} naive={naive_err:.5f}"

    # 5. Stratified 5-fold CV 4-regime calibrator unit test (verifying alpha=0.15 floor & char_gamma=0.0).
    rng_c = np.random.default_rng(99)
    n_cv, k_cv = 100, 4
    s1_tot = np.zeros((n_cv, k_cv), dtype=np.float64)
    lm1_arr = np.zeros((n_cv, k_cv), dtype=np.float64)
    f_lp = rng_c.normal(-3.0, 0.3, size=(n_cv, k_cv))
    r_ll = rng_c.normal(-5.0, 0.3, size=(n_cv, k_cv))
    e_lp = rng_c.normal(-1.0, 0.2, size=(n_cv, k_cv))
    fcjk = np.ones((n_cv, k_cv), dtype=np.float64)
    hempty = np.ones((n_cv, k_cv), dtype=np.bool_)
    gold = np.zeros((n_cv, k_cv), dtype=np.bool_)
    valid = np.ones((n_cv, k_cv), dtype=np.bool_)
    tail = np.zeros((n_cv, k_cv), dtype=np.bool_)
    jx = np.zeros((n_cv, k_cv), dtype=np.bool_)
    dom = np.array([0 if i < 50 else 1 for i in range(n_cv)], dtype=np.int32)
    for i in range(n_cv):
        s1_tot[i] = [-10.0, -10.4, -12.0, -13.0]
        lm1_arr[i] = [-9.0, -9.4, -11.0, -12.0]
        if i % 3 == 0:
            # Stage-1 missed, neural rescues candidate #1 strongly
            gold[i, 1] = True
            r_ll[i, 1] += 4.5
        else:
            # Stage-1 correct; slight neural noise on #1 so moderate alpha avoids regressions
            gold[i, 0] = True
            r_ll[i, 1] += 0.6
    cv_res = calibrate_tgrnn03_5fold_cv_from_arrays(
        s1_tot, lm1_arr, f_lp, r_ll, e_lp, fcjk, hempty, gold, valid, tail, jx,
        domain_ids=dom, is_5g=True, is_2code=True, fixed_bos_scale=1.0, n_folds=5,
    )
    assert cv_res["params"]["char_gamma"] == 0.0 and cv_res["params"]["bos_scale"] == 1.0
    assert 0.15 <= cv_res["params"]["alpha"] <= 0.96
    assert cv_res["cv_oof_hits"] >= 90, f"Unexpected low CV hits on synthetic data: {cv_res}"

    print(
        f"[self-test tgrnn03] PASS in {(time.perf_counter() - t0)*1000:.1f} ms "
        f"(WHT-128 + Tile4x128 + Exact-Z + 4-regime CV + SwiGLU ridge + offline retok; "
        f"20L={est_20_mib:.2f} MiB, 10L={est_10_mib:.2f} MiB, 12L={est_12_mib:.2f} MiB)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export TGRNN03 Tile4x128 WHT-128 SLMs (20L-1024 ceiling & 24K 10L-512 / 12L-640 compact).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--phase",
        choices=[
            "pipeline_20l", "init_28l", "kl_prune_20l", "swiglu_prune_20l", "heal_20l", "qat_20l",
            "pipeline_10l", "init_10l", "distill_10l", "qat_10l",
            "pipeline_12l", "init_12l", "distill_12l", "qat_12l",
        ],
        default="pipeline_20l",
    )
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--specialist-tgrnn", type=Path, default=None)
    ap.add_argument("--specialist-weight", type=float, default=0.35)
    ap.add_argument("--teacher-bs", type=int, default=64)
    ap.add_argument("--compact-init", choices=["fresh", "svd"], default="fresh")
    ap.add_argument("--kl-lattices", type=int, default=384)
    ap.add_argument("--swiglu-clauses", type=int, default=512)
    ap.add_argument("--corpus-rows-20l", type=int, default=600_000)
    ap.add_argument("--corpus-rows-compact", type=int, default=1_200_000)
    ap.add_argument("--heal-steps-20l", type=int, default=2000)
    ap.add_argument("--qat-steps-20l", type=int, default=1400)
    ap.add_argument("--distill-steps-compact", type=int, default=6000)
    ap.add_argument("--qat-steps-compact", type=int, default=1600)
    ap.add_argument("--grad-accum-qat", type=int, default=6)
    ap.add_argument("--val-mod", type=int, default=20)
    ap.add_argument("--save-every-sec", type=float, default=105.0)
    ap.add_argument("--out-bin", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    load_hf_token_silently(args.work_dir / ".hf.env")
    if args.phase.endswith("_20l") or args.phase == "init_28l":
        run_20l_1024_pipeline(args.phase, args.work_dir, args)
    elif args.phase.endswith("_10l"):
        run_compact_24k_pipeline("10l", args.phase, args.work_dir, args)
    elif args.phase.endswith("_12l"):
        run_compact_24k_pipeline("12l", args.phase, args.work_dir, args)


if __name__ == "__main__":
    main()
