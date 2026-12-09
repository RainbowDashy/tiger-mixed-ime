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

import argparse, contextlib, gc, gzip, inspect, io, itertools, json, math, shutil, struct, sys, tempfile, time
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
    NumpyTgrnn02Reader,
    NumpyTgrnn03ExactZReader,
    Tgrnn03Config,
    _atomic_torch_save,
    _clear_cuda_and_ipython_refs,
    _extract_row_dynamic_gates,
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
    neural_rerank_k_cap,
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
    select_online_teacher_id,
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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_hardware_and_throughput_preflight(
    student,
    bpe_tok: ByteLevelBpeTokenizer,
    sample_texts: Sequence[str],
    device: str,
    cdtype,
    total_dataset_items: int = 0,
    batch_size: int = 32,
    check_sanity_pairs: bool = False,
) -> dict[str, Any]:
    """5-second Colab pre-flight probe (`docs/COLAB.md` §3.3): `4096x4096` matmul TFLOPS + 64-sample throughput."""
    import torch

    report: dict[str, Any] = {"device": device, "dtype": str(cdtype)}
    free_disk = shutil.disk_usage("/").free
    report["free_disk_gb"] = round(free_disk / 1e9, 2)

    if device == "cuda" and torch.cuda.is_available():
        free_vram, total_vram = torch.cuda.mem_get_info()
        cap = torch.cuda.get_device_capability()
        a = torch.randn((4096, 4096), device="cuda", dtype=cdtype)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = a @ a
        torch.cuda.synchronize()
        tflops = (10 * 2 * 4096**3) / max(1e-9, time.perf_counter() - t0) / 1e12
        del a
        print(
            f"[Preflight] GPU={torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} dtype={cdtype} "
            f"matmul={tflops:.1f} TFLOPS | VRAM free={free_vram / 1e9:.1f}/{total_vram / 1e9:.1f} GB | Disk free={free_disk / 1e9:.1f} GB",
            flush=True,
        )
        assert tflops > 8.0, f"Low matmul throughput ({tflops:.1f} TFLOPS); check dtype vs GPU arch"
        report.update({"tflops": round(tflops, 2), "sm": f"sm_{cap[0]}{cap[1]}", "free_vram_gb": round(free_vram / 1e9, 2)})

    pool = [t for t in sample_texts if t]
    if len(pool) < 64:
        pool = (pool + list(_FALLBACK_CALIB_CLAUSES) * 8)[:64]
    by_len = sorted(pool, key=len)
    sample_64 = by_len[:: max(1, len(by_len) // 64)][:64]
    framed = [bpe_tok.frame_sequence("", t, max_seq_len=64, include_eos=True) for t in sample_64]
    framed = [(sq, cl) for sq, cl, _ in framed if len(sq) >= 2 and cl > 0]

    @torch.inference_mode()
    def _run_batch(sub: list[tuple[list[int], int]]) -> torch.Tensor:
        max_l = max(2, max(len(sq) for sq, _ in sub))
        ids = torch.full((len(sub), max_l), PAD_ID, dtype=torch.long, device=device)
        amask = torch.zeros((len(sub), max_l - 1), dtype=torch.bool, device=device)
        for bi, (sq, cl) in enumerate(sub):
            ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            amask[bi, cl - 1 : len(sq) - 1] = True
        return student.exact_z_active_logprobs(ids[:, :-1], ids[:, 1:], amask, qat=True, compute_dtype=cdtype, row_chunk=512)

    if framed:
        _ = _run_batch(framed[: min(4, len(framed))])
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = []
        for i in range(0, len(framed), max(1, batch_size)):
            outs.append(_run_batch(framed[i : i + batch_size]))
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        assert all(torch.isfinite(o).all().item() for o in outs), "NaN/Inf detected in 64-sample pre-flight probe"
        n_proj = total_dataset_items if total_dataset_items > 0 else len(pool)
        proj_min = (elapsed / max(1, len(framed))) * n_proj / 60.0
        print(f"[Preflight] {len(framed)} samples in {elapsed:.2f}s -> projected ({n_proj:,} items): {proj_min:.1f} min", flush=True)
        report.update({"probe_samples": len(framed), "probe_sec": round(elapsed, 3), "projected_min": round(proj_min, 2)})

    if check_sanity_pairs:
        report["sanity_pairs"] = _score_preflight_sanity(student, bpe_tok, device, cdtype)
    return report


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
    init_raw_pt = ckpt_dir / "phase1_tgrnn03_28l_intact.raw.pt"
    cfg28 = make_tgrnn03_20l_1024_config(n_layers=28, d_ff=3072)

    if init_pt.exists():
        payload = torch.load(init_pt, map_location="cpu", weights_only=False)
        if "preflight_tgrnn03_step0" in payload:
            print(f"[20L Step 1] Reusing preflight-verified intact 28L init: {init_pt}", flush=True)
            del payload
            return init_pt
        print(f"[20L Step 1] Existing {init_pt} lacks preflight_tgrnn03_step0; running Step-0 preflight...", flush=True)
    elif existing_28.exists():
        print(f"[20L Step 1] Reusing intact 28L weights from {existing_28}", flush=True)
        payload = torch.load(existing_28, map_location="cpu", weights_only=False)
    else:
        compact_qwen3_bpe_and_init(
            init_raw_pt, cfg28, tigress, zh_lm, en_lexicon_path=en_lex,
            base_model_id=base_model_id, top_cjk_chars=9500, top_en_words=3500,
            cjk_merges_first=True, use_period_bos_eos=True, svd_project=False,
        )
        payload = torch.load(init_raw_pt, map_location="cpu", weights_only=False)

    bpe_tok = ByteLevelBpeTokenizer(payload["vocab_bytes_list"], payload["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdtype = get_compute_dtype() if device == "cuda" else torch.float32
    st = build_student_module(payload, cfg28).to(device).eval()
    preflight = run_hardware_and_throughput_preflight(
        st, bpe_tok, list(_FALLBACK_CALIB_CLAUSES) * 8, device, cdtype, total_dataset_items=384, check_sanity_pairs=True,
    )
    payload["preflight_tgrnn03_step0"] = preflight
    _atomic_torch_save(payload, init_pt)
    if init_raw_pt.exists():
        init_raw_pt.unlink()
    del st, payload
    _clear_cuda_and_ipython_refs()
    print(f"[20L Step 1] Step-0 5/5 WHT-128 Tile4x128 preflight PASSED -> {init_pt}", flush=True)
    return init_pt


def compute_kl_prune_dist_logits(
    raw_ll: Any,
    s1_scores: Sequence[float | None] | None = None,
    alpha_scale: float = 0.38,
) -> Any:
    """Compute calibrated candidate logits for Lattice-KL pruning (`s1 + 0.38*raw_ll`, or `0.38*raw_ll`)."""
    raw_arr = np.asarray(raw_ll, dtype=np.float64)
    if s1_scores is not None and len(s1_scores) == len(raw_arr) and all(v is not None for v in s1_scores):
        return np.asarray(s1_scores, dtype=np.float64) + float(alpha_scale) * raw_arr
    return float(alpha_scale) * raw_arr


def _load_kl_prune_lattices(
    nbest_paths: Sequence[Path],
    bpe_tok: ByteLevelBpeTokenizer,
    n_lattices: int = 384,
    max_k: int = 24,
    max_len: int = 44,
    val_mod: int = 20,
    val_salt: str = "tgrnn03_val_v1",
) -> list[list[tuple[list[int], int, float | None]]]:
    """Load strictly training-split N-best lattices (excluding 5% `is_val_lattice_row` rows) with Stage-1 scores."""
    lattices: list[list[tuple[list[int], int, float | None]]] = []
    for p in nbest_paths:
        if not p.exists():
            continue
        with open_maybe_gz(p) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if is_val_lattice_row(row, val_mod=val_mod, salt=val_salt):
                    continue
                cands = filter_eligible_candidates(row, max_k=max_k)
                if len(cands) < 2:
                    continue
                comm = row.get("committed_prefix", "") or ""
                items: list[tuple[list[int], int, float | None]] = []
                for c in cands:
                    ne = not bool(c.get("has_incomplete_tail", False))
                    sq, clen, _ = bpe_tok.frame_sequence(comm, c["text"], max_seq_len=max_len, include_eos=ne)
                    if len(sq) >= 2 and clen > 0:
                        s1_val = float(c["total_score"]) if ("total_score" in c and c["total_score"] is not None) else None
                        items.append((sq, clen, s1_val))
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
    val_mod: int = 20,
    alpha_scale: float = 0.38,
) -> list[int]:
    """Iterative 2-layer-at-a-time Lattice-KL pruning (`28L -> 26L -> 24L -> 22L -> 20L`), strictly train-split only."""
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
    lattices = _load_kl_prune_lattices(nbest_paths, bpe_tok, n_lattices=n_lattices, max_k=24, max_len=44, val_mod=val_mod)
    assert lattices, f"No calibration lattices found in {nbest_paths} for KL layer pruning"

    cfg28 = make_tgrnn03_20l_1024_config(n_layers=n_src, d_ff=int(pl["layers"][0]["w_gate"].shape[0]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdtype = get_compute_dtype() if device == "cuda" else torch.float32
    student = build_student_module(pl, cfg28).to(device).eval()

    # Flatten unique sequences for fast length-sorted batched inference across all candidate layer subsets.
    flat_seqs: list[tuple[list[int], int]] = []
    lat_spans: list[tuple[int, int, list[float | None]]] = []
    for items in lattices:
        s0 = len(flat_seqs)
        flat_seqs.extend((sq, clen) for sq, clen, _ in items)
        lat_spans.append((s0, len(flat_seqs), [s1 for _, _, s1 in items]))
    seq_order = sorted(range(len(flat_seqs)), key=lambda i: len(flat_seqs[i][0]))
    bs = (96 if is_t4_or_low_vram() else 192) if device == "cuda" else 32

    @torch.inference_mode()
    def eval_layer_subset_logprobs(layer_indices: Sequence[int]) -> list[torch.Tensor]:
        all_layers = student.layers
        scores = np.zeros(len(flat_seqs), dtype=np.float64)
        pos = 0
        step = bs
        while pos < len(seq_order):
            sub_idx = seq_order[pos : pos + step]
            try:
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
                pos += len(sub_idx)
            except torch.cuda.OutOfMemoryError:
                sys.last_traceback = None
                if device == "cuda":
                    torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)
        return [
            torch.tensor(compute_kl_prune_dist_logits(scores[s0:s1], s1_sc, alpha_scale=alpha_scale), dtype=torch.float64)
            for s0, s1, s1_sc in lat_spans
        ]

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
        _atomic_write_text(
            out_json,
            json.dumps({
                "target_layers": target_layers, "n_lattices": len(lattices),
                "val_mod": val_mod, "alpha_scale": alpha_scale,
                "active_layers": active_layers, "rounds": rounds_log,
            }, indent=2),
        )
        print(
            f"[20L Step 2] Pruned {dropped} -> {len(active_layers)}L | mean_KL={best_kl:.5f} | "
            f"elapsed={(time.perf_counter() - t0) / 60:.1f}m",
            flush=True,
        )

    del student
    _clear_cuda_and_ipython_refs()
    return active_layers


def _extract_lattice_target_clause(row: dict[str, Any]) -> str:
    exp = row.get("expected")
    if isinstance(exp, str) and exp.strip():
        return exp.split("|", 1)[0]
    if isinstance(exp, (list, tuple)):
        for item in exp:
            if s := str(item).split("|", 1)[0].strip():
                return s
    if isinstance(row.get("target"), str) and row["target"].strip():
        return row["target"].split("|", 1)[0]
    if cands := row.get("candidates"):
        comm = str(row.get("committed_prefix", "") or "")
        c0 = str(cands[0].get("text", "") or "")
        return f"{comm}{c0}" if comm and not c0.startswith(comm) else c0
    return ""


def _collect_calib_clauses(
    blocklist_gz: Path | None,
    hufu_txt: Path | None,
    n_clauses: int = 2048,
    distill_paths: Sequence[Path] | None = None,
    val_mod: int = 20,
    val_salt: str = "tgrnn03_val_v1",
) -> list[str]:
    bl_lines, bl_5g = (
        load_decontam_blocklist(blocklist_gz)
        if (blocklist_gz is not None and blocklist_gz.exists())
        else (set(), set())
    )
    clauses: list[str] = []
    seen: set[str] = set()
    has_hufu = hufu_txt is not None and hufu_txt.exists()
    existing_distill = [p for p in (distill_paths or ()) if p.exists()]

    if has_hufu and hufu_txt is not None:
        for line in hufu_txt.read_text(encoding="utf-8").splitlines():
            s = normalize_bpe_text(line)
            if 8 <= len(s) <= 44 and s not in seen and not is_contaminated(s, bl_lines, bl_5g):
                seen.add(s)
                clauses.append(s)
                if len(clauses) >= n_clauses:
                    return clauses

    if len(clauses) < n_clauses and existing_distill:
        with contextlib.ExitStack() as stack:
            iters = [iter(stack.enter_context(open_maybe_gz(p))) for p in existing_distill]
            while len(clauses) < n_clauses and iters:
                next_iters = []
                for it in iters:
                    if len(clauses) >= n_clauses:
                        break
                    found_one = False
                    for line in it:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if is_val_lattice_row(row, val_mod=val_mod, salt=val_salt):
                            continue
                        s = normalize_bpe_text(_extract_lattice_target_clause(row))
                        if 8 <= len(s) <= 36 and s not in seen and not is_contaminated(s, bl_lines, bl_5g):
                            seen.add(s)
                            clauses.append(s)
                            found_one = True
                            break
                    if found_one:
                        next_iters.append(it)
                iters = next_iters

    # Fall back to PREFLIGHT_SANITY_PAIRS only in tiny synthetic unit tests where neither hufu_txt nor distill_paths exists.
    if not clauses and not has_hufu and not existing_distill:
        fallback = [good for good, _ in PREFLIGHT_SANITY_PAIRS]
        target_n = min(n_clauses, max(len(fallback), 64))
        reps = (target_n + len(fallback) - 1) // len(fallback)
        clauses.extend((fallback * reps)[:target_n])
    return clauses[:n_clauses]


def prune_swiglu_channels_ridge(
    init_28l_pt: Path,
    selected_layers: Sequence[int],
    out_pruned_pt: Path,
    blocklist_gz: Path,
    hufu_txt: Path | None,
    target_dff: int = 2048,
    n_clauses: int = 2048,
    ridge_lambda_rel: float = 1e-3,
    distill_paths: Sequence[Path] | None = None,
    val_mod: int = 20,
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
    clauses = _collect_calib_clauses(
        blocklist_gz, hufu_txt, n_clauses=n_clauses, distill_paths=distill_paths, val_mod=val_mod,
    )
    assert clauses, f"No clean SwiGLU calibration clauses collected (hufu_txt={hufu_txt}, distill_paths={distill_paths})"
    print(
        f"[20L Step 3] Collected {len(clauses):,} unique SwiGLU calibration clauses "
        f"(hufu={'yes' if (hufu_txt is not None and hufu_txt.exists()) else 'no'}, "
        f"distill_files={sum(1 for p in (distill_paths or ()) if p.exists())})",
        flush=True,
    )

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
    seqs = sorted((sq for sq in seqs if len(sq) >= 3), key=len)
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

            for (_, valid_cpu), x_cpu in zip(batches, hidden_batches):
                b_total = x_cpu.shape[0]
                pa_chunks: list[torch.Tensor] = []
                pos, step = 0, b_total
                while pos < b_total:
                    try:
                        x = x_cpu[pos : pos + step].to(device, dtype=cdtype)
                        valid = valid_cpu[pos : pos + step].to(device)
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
                        h2 = student._rms(x_pa, blk.ffn_norm_w)
                        z = F.silu(F.linear(h2, blk.w_gate.to(cdtype)).float()) * F.linear(h2, blk.w_up.to(cdtype)).float()
                        z_v = z[valid].to(torch.float64)
                        gram_zz.add_(z_v.T @ z_v)
                        tok_count += int(z_v.shape[0])
                        pa_chunks.append(x_pa.cpu())
                        pos += b_sz
                    except torch.cuda.OutOfMemoryError:
                        sys.last_traceback = None
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        if step == 1:
                            raise
                        step = max(1, step // 2)
                post_attn_batches.append(torch.cat(pa_chunks, dim=0) if len(pa_chunks) > 1 else pa_chunks[0])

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
                b_total = x_pa_cpu.shape[0]
                nh_chunks: list[torch.Tensor] = []
                pos, step = 0, b_total
                while pos < b_total:
                    try:
                        x_pa = x_pa_cpu[pos : pos + step].to(device, dtype=cdtype)
                        h2 = student._rms(x_pa, blk.ffn_norm_w)
                        z_new = (F.silu(F.linear(h2, wg_t).float()) * F.linear(h2, wu_t).float()).to(cdtype)
                        nh_chunks.append((x_pa + F.linear(z_new, wd_t)).cpu())
                        pos += x_pa.shape[0]
                    except torch.cuda.OutOfMemoryError:
                        sys.last_traceback = None
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        if step == 1:
                            raise
                        step = max(1, step // 2)
                next_hidden.append(torch.cat(nh_chunks, dim=0) if len(nh_chunks) > 1 else nh_chunks[0])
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
    _atomic_torch_save({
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
    _clear_cuda_and_ipython_refs()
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
    _atomic_torch_save(packed, cache_pt)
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

    kl_sources = [p for p in distill_paths if "5g_2code" in p.name] or list(distill_paths)
    if phase in ("pipeline_20l", "kl_prune_20l"):
        selected_20 = prune_layers_iterative_lattice_kl(
            init_28_pt, kl_sources, kl_json, target_layers=20, step_drop=2, pin_first=2, pin_last=2,
            n_lattices=args.kl_lattices, val_mod=args.val_mod,
        )
    else:
        selected_20 = [int(x) for x in json.loads(kl_json.read_text(encoding="utf-8"))["active_layers"]]
    if phase == "kl_prune_20l":
        return

    if phase in ("pipeline_20l", "swiglu_prune_20l"):
        pruned_20_pt = prune_swiglu_channels_ridge(
            init_28_pt, selected_20, pruned_20_pt, blocklist, hufu_opt,
            target_dff=2048, n_clauses=args.swiglu_clauses,
            distill_paths=distill_paths, val_mod=args.val_mod,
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
    _atomic_write_text(out_rep, json.dumps(rep, indent=2, ensure_ascii=False))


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
        # Step-0 clean fresh initialization BEFORE full-vocab online-KL distillation (svd_project=False per spec).
        compact_qwen3_bpe_and_init(
            init_pt, cfg, tigress, zh_lm, en_lexicon_path=en_lex,
            base_model_id=args.base_model, top_cjk_chars=9200, top_en_words=2800,
            cjk_merges_first=True, use_period_bos_eos=True,
            svd_project=False, gqa_group_align=False,
            reuse_vocab_from=reuse_v, fresh_init=True,
            init_seed=(10512 if tier == "10l" else 12640),
        )
    if phase == f"init_{tier}":
        return

    pl = torch.load(init_pt, map_location="cpu", weights_only=False)
    corpus_npy = _prepare_corpus_fast(wd, ckpt_dir, pl, "corpus_24k", args.corpus_rows_compact, blocklist, hufu_opt)

    if phase in (f"pipeline_{tier}", f"distill_{tier}"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cdtype = get_compute_dtype() if device == "cuda" else torch.float32
        bpe_pf = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
        st_pf = build_student_module(pl, cfg).to(device).eval()
        run_hardware_and_throughput_preflight(
            st_pf, bpe_pf, _collect_calib_clauses(blocklist, hufu_opt, n_clauses=128, distill_paths=distill_paths, val_mod=args.val_mod),
            device, cdtype, total_dataset_items=args.distill_steps_compact * 128, check_sanity_pairs=False,
        )
        del st_pf
        _clear_cuda_and_ipython_refs()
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
    _atomic_write_text(out_rep, json.dumps(rep, indent=2, ensure_ascii=False))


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

    # Verify resolve_chime_dev_paths TGRLM06 discovery order and host-RAM teacher selection guard (stdlib path).
    with tempfile.TemporaryDirectory() as td_dev:
        nb_d = Path(td_dev)
        (nb_d / "chime_dev_trie35m_2code.jsonl.gz").write_bytes(b"")
        (nb_d / "chime_dev_trie35m_std.jsonl.gz").write_bytes(b"")
        assert resolve_chime_dev_paths(nb_d)["5g_2code"].name == "chime_dev_trie35m_2code.jsonl.gz"
        (nb_d / "chime_dev_trie98m_2code.jsonl.gz").write_bytes(b"")
        assert resolve_chime_dev_paths(nb_d)["5g_2code"].name == "chime_dev_trie98m_2code.jsonl.gz"
        (nb_d / "chime_dev_tgrlm06_2code.jsonl.gz").write_bytes(b"")
        (nb_d / "chime_dev_tgrlm06_std.jsonl.gz").write_bytes(b"")
        assert resolve_chime_dev_paths(nb_d)["5g_2code"].name == "chime_dev_tgrlm06_2code.jsonl.gz"
        assert resolve_chime_dev_paths(nb_d)["5g_std"].name == "chime_dev_tgrlm06_std.jsonl.gz"
        assert resolve_chime_dev_paths(nb_d, prefer_prefix="qwen06b_")["5g_2code"].name == "chime_dev_tgrlm06_2code.jsonl.gz"

    assert select_online_teacher_id("auto", 22 * 1024**3, 12 * 1024**3) == "Qwen/Qwen3-4B-Base"
    assert select_online_teacher_id("auto", 22 * 1024**3, 52 * 1024**3) == "Qwen/Qwen3-8B-Base"
    assert select_online_teacher_id("auto", 40 * 1024**3, 12 * 1024**3) == "Qwen/Qwen3-8B-Base"
    assert select_online_teacher_id("auto", 15 * 1024**3, 52 * 1024**3) == "Qwen/Qwen3-0.6B-Base"
    assert neural_rerank_k_cap(24, True, False) == 5
    assert neural_rerank_k_cap(24, False, False) == 8
    assert neural_rerank_k_cap(24, True, True) == 24 and neural_rerank_k_cap(24, False, True) == 24

    # Verify --compact-init rejects falsified "svd" and --swiglu-clauses defaults to 2048.
    ap_check = build_arg_parser()
    assert ap_check.parse_args([]).swiglu_clauses == 2048
    sig_sw = inspect.signature(prune_swiglu_channels_ridge)
    assert sig_sw.parameters["n_clauses"].default == 2048
    assert "distill_paths" in sig_sw.parameters and sig_sw.parameters["val_mod"].default == 20
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ap_check.parse_args(["--compact-init", "svd"])
        raise AssertionError("--compact-init svd must be rejected")
    except SystemExit:
        pass

    # Verify SwiGLU calibration clause harvesting from synthetic .jsonl.gz lattices when hufu_txt is None
    # (strictly excluding val-split rows, contaminated rows, duplicates, and out-of-range lengths).
    with tempfile.TemporaryDirectory() as td_cal:
        cal_dir = Path(td_cal)
        bl_p = cal_dir / "eval_decontam_blocklist.json.gz"
        with gzip.open(bl_p, "wt", encoding="utf-8") as f_bl:
            json.dump({
                "blocked_lines": ["这是需要过滤的盲测泄露句子"],
                "blocked_5grams": ["盲测五元组"],
            }, f_bl, ensure_ascii=False)

        syn_distill_p = cal_dir / "distill_hufu_5g_2code_syn.jsonl.gz"
        syn_rows: list[dict[str, Any]] = []
        expected_clean_non_val: list[str] = []
        val_excluded_texts: set[str] = set()
        for i in range(80):
            txt = f"今天我们在公园里散步讨论输入法模型优化第{i:02d}条"
            row = {"expected": [txt], "committed_prefix": "", "candidates": [{"text": txt, "total_score": -10.0}]}
            syn_rows.append(row)
            if is_val_lattice_row(row, val_mod=20):
                val_excluded_texts.add(txt)
            else:
                expected_clean_non_val.append(txt)
        # Add edge cases: duplicate non-val, pipe alternative, contaminated line, contaminated 5-gram, too short, too long.
        assert expected_clean_non_val and val_excluded_texts
        dup_txt = expected_clean_non_val[0]
        pipe_row = {"expected": ["我们一起去图书馆看书学习吧|我们一起去自习室看书学习吧"], "committed_prefix": "", "candidates": []}
        syn_rows.extend([
            {"expected": [dup_txt], "committed_prefix": "", "candidates": []},
            pipe_row,
            {"expected": ["这是需要过滤的盲测泄露句子"], "committed_prefix": "", "candidates": []},
            {"expected": ["包含盲测五元组的样本必须被彻底剔除"], "committed_prefix": "", "candidates": []},
            {"expected": ["太短了"], "committed_prefix": "", "candidates": []},
            {"expected": ["这是一条长度明显超过三十六个字符上限的校准语句用于验证最大长度过滤逻辑边界条件"], "committed_prefix": "", "candidates": []},
        ])
        if not is_val_lattice_row(pipe_row, val_mod=20):
            expected_clean_non_val.append("我们一起去图书馆看书学习吧")
        with gzip.open(syn_distill_p, "wt", encoding="utf-8") as f_syn:
            for r in syn_rows:
                f_syn.write(json.dumps(r, ensure_ascii=False) + "\n")

        harvested = _collect_calib_clauses(bl_p, None, n_clauses=2048, distill_paths=[syn_distill_p], val_mod=20)
        assert harvested == expected_clean_non_val, f"Unexpected harvested clauses: got {len(harvested)} vs {len(expected_clean_non_val)}"
        assert not (set(harvested) & val_excluded_texts), "Held-out validation row leaked into SwiGLU calibration clauses!"
        assert not any(good in harvested for good, _ in PREFLIGHT_SANITY_PAIRS), "Fallback sanity pairs leaked when distill_paths existed!"

        # When hufu_txt has fewer than n_clauses clean lines, top up from distill_paths without duplicates.
        tiny_hufu = cal_dir / "tiny_hufu.txt"
        tiny_hufu.write_text(f"虎码整句输入法校准首句示例\n{dup_txt}\n这是需要过滤的盲测泄露句子\n", encoding="utf-8")
        topped = _collect_calib_clauses(bl_p, tiny_hufu, n_clauses=10, distill_paths=[syn_distill_p], val_mod=20)
        assert len(topped) == 10 and topped[0] == "虎码整句输入法校准首句示例" and topped[1] == dup_txt
        assert len(set(topped)) == 10 and not (set(topped) & val_excluded_texts)

        # Fallback to PREFLIGHT_SANITY_PAIRS ONLY when neither hufu_txt nor distill_paths exists.
        fb_only = _collect_calib_clauses(bl_p, None, n_clauses=64, distill_paths=None, val_mod=20)
        assert len(fb_only) == 64 and set(fb_only) == {good for good, _ in PREFLIGHT_SANITY_PAIRS}
        empty_distill = cal_dir / "empty_distill.jsonl.gz"
        with gzip.open(empty_distill, "wt", encoding="utf-8") as f_em:
            f_em.write(json.dumps({"expected": ["太短了"]}, ensure_ascii=False) + "\n")
        assert _collect_calib_clauses(bl_p, None, n_clauses=64, distill_paths=[empty_distill], val_mod=20) == []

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

        # Pure NumpyTgrnn02Reader rejects TGRNN03 (no magic __new__ class switch); open_numpy_tgrnn_reader dispatches.
        try:
            NumpyTgrnn02Reader(p_wht)
            raise AssertionError("NumpyTgrnn02Reader must reject TGRNN03 magic")
        except AssertionError as exc:
            assert "Expected TGRNN02 magic" in str(exc)

        # Exact-Z sum_v exp(step_ln_prob(h, v)) == 1.0 (< 1e-6) identically under i8, i16, AND f32!
        for qm in ("i8", "i16", "f32"):
            hf_qm = rd_wht.forward_hidden([BOS_ID], quant_mode=qm)[0]
            lps_qm = rd_wht.exact_z_step_log_probs(hf_qm, quant_mode=qm)
            prob_sum_qm = float(np.sum(np.exp(lps_qm)))
            assert abs(prob_sum_qm - 1.0) < 1e-6, f"Exact-Z sum drift under quant_mode={qm}: {prob_sum_qm}"
            assert float(np.max(lps_qm)) <= 1e-12, f"Exact-Z positive log-prob under quant_mode={qm}: {np.max(lps_qm)}"
            ll_single, _ = rd_wht.score_candidate("", "我", include_eos=False, has_fivegram=True, quant_mode=qm)
            assert abs(ll_single - float(lps_qm[wo_id])) < 1e-12, f"score_candidate numerator mismatch under {qm}"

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

        # 3b. Lattice-KL loader strictly excludes 5% val split & scales logits by (s1 + 0.38*raw_ll) / (0.38*raw_ll).
        kl_nb_p = Path(td) / "kl_prune_test.jsonl.gz"
        raw_kl_rows = []
        for idx_k in range(80):
            raw_kl_rows.append({
                "expected": [f"训练验证样本{idx_k}"],
                "committed_prefix": "",
                "candidates": [
                    {"text": "我们", "total_score": -10.0, "has_incomplete_tail": False},
                    {"text": "我", "total_score": -10.5, "has_incomplete_tail": False},
                ],
            })
        with gzip.open(kl_nb_p, "wt", encoding="utf-8") as f_kl:
            for r_kl in raw_kl_rows:
                f_kl.write(json.dumps(r_kl, ensure_ascii=False) + "\n")
        n_val_kl = sum(1 for r_kl in raw_kl_rows if is_val_lattice_row(r_kl, val_mod=20))
        assert n_val_kl > 0
        loaded_kl = _load_kl_prune_lattices([kl_nb_p], rd_wht.tokenizer, n_lattices=100, val_mod=20)
        assert len(loaded_kl) == len(raw_kl_rows) - n_val_kl, f"Val rows leaked into KL pruner: {len(loaded_kl)} vs {len(raw_kl_rows) - n_val_kl}"
        assert loaded_kl[0][0][2] == -10.0 and loaded_kl[0][1][2] == -10.5
        d_fused = compute_kl_prune_dist_logits([-20.0, -10.0], [-10.0, -10.5], alpha_scale=0.38)
        d_scaled = compute_kl_prune_dist_logits([-20.0, -10.0], None, alpha_scale=0.38)
        assert abs(d_fused[0] - (-17.6)) < 1e-9 and abs(d_fused[1] - (-14.3)) < 1e-9
        assert abs(d_scaled[0] - (-7.6)) < 1e-9 and abs(d_scaled[1] - (-3.8)) < 1e-9

        # Dynamic gate extraction check: bo_boost_mult ({0.0, 0.5, 1.0}), legacy top0_min_fg_order mapping,
        # <4-key cap, unk_cjk (empty & non-empty top0), and top0_isolated_2char_w.
        dyn_row = {
            "keystrokes": "abc", "committed_prefix": "", "bo_boost_mult": 0.5, "top0_isolated_2char_w": 0.90,
            "candidates": [
                {"text": "我们", "total_score": -10.0, "min_fg_order": 2},
                {"text": "我们", "total_score": -10.5, "last_matched_word_w": 0.85},  # blocked by iso2_w (<= 0.90 + 0.10)
                {"text": "鹭", "total_score": -10.5, "last_matched_word_w": 2.0},     # blocked by unk_cjk
                {"text": "我", "total_score": -10.5, "last_matched_word_w": 2.0},     # eligible
            ],
        }
        b_mult, s_cap, e_blk = _extract_row_dynamic_gates(dyn_row, dyn_row["candidates"], rd_wht.tokenizer, is_5g=True, is_2code=False)
        assert b_mult == 0.5 and s_cap is True and e_blk == [False, True, True, False], (b_mult, s_cap, e_blk)

        # Legacy top0_min_fg_order fallback must map strictly to {0.0, 0.5, 1.0} (never 5 - ord = 3.0..4.0).
        for ord_in, exp_mult in [(1, 1.0), (2, 1.0), (3, 0.5), (4, 0.0), (5, 0.0)]:
            leg_row = {
                "keystrokes": "abcd", "committed_prefix": "", "top0_min_fg_order": ord_in,
                "candidates": [{"text": "我们", "total_score": -10.0}, {"text": "我", "total_score": -10.5}],
            }
            bm, sc, eb = _extract_row_dynamic_gates(leg_row, leg_row["candidates"], rd_wht.tokenizer, is_5g=True, is_2code=False)
            assert bm == exp_mult and sc is False and eb == [False, False], (ord_in, bm, sc, eb)

        # Non-empty top0 <unk> CJK guard: rival keeping top0's <unk> char A AND adding a NEW <unk> char B must be blocked,
        # rival dropping A for a known char must be blocked, while rival preserving exact <unk> set {A} stays eligible.
        unk_row = {
            "keystrokes": "abcd", "committed_prefix": "", "bo_boost_mult": 1.0,
            "candidates": [
                {"text": "鹭我", "total_score": -10.0},   # top0 has <unk> A="鹭"
                {"text": "鹭我们", "total_score": -10.2},  # keeps A only -> eligible
                {"text": "鹭饕", "total_score": -10.3},   # keeps A AND adds new <unk> B="饕" -> blocked
                {"text": "我们", "total_score": -10.4},   # replaces A with known chars -> blocked
            ],
        }
        bm_u, _, eb_u = _extract_row_dynamic_gates(unk_row, unk_row["candidates"], rd_wht.tokenizer, is_5g=True, is_2code=False)
        assert bm_u == 1.0 and eb_u == [False, False, True, True], (bm_u, eb_u)

        # Verify pack_nbest_lattices prefers pure_lm1_score over lm_score when present.
        pk_nb_p = Path(td) / "pack_pure_lm1_test.jsonl.gz"
        pk_row = {
            "expected": ["我们"], "committed_prefix": "",
            "candidates": [
                {"text": "我们", "total_score": -10.0, "lm_score": -9.0, "pure_lm1_score": -11.5, "has_incomplete_tail": False},
                {"text": "我", "total_score": -10.5, "lm_score": -9.5, "pure_lm1_score": -12.0, "has_incomplete_tail": False},
            ],
        }
        with gzip.open(pk_nb_p, "wt", encoding="utf-8") as f_pk:
            f_pk.write(json.dumps(pk_row, ensure_ascii=False) + "\n")
        t_sc_map = {"。\t我们\t1": [-4.0, -0.5], "。\t我\t1": [-5.0, -0.6]}
        pk_out = pack_nbest_lattices(pk_nb_p, t_sc_map, rd_wht.tokenizer, max_k=4, t_nb=16, left_anchor="。", include_cer=True)
        assert pk_out is not None and abs(float(pk_out["lm1_sc"][0, 0]) - (-11.5)) < 1e-5 and abs(float(pk_out["lm1_sc"][0, 1]) - (-12.0)) < 1e-5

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
    assert cv_res["params"] in cv_res["fold_params"], "Exported params must come from CV fold-validated winners"
    assert cv_res["cv_oof_hits"] >= 90, f"Unexpected low CV hits on synthetic data: {cv_res}"

    # 5b. Verify exact decoder.rs top_k cap (5g_std=5, 3g_std=8) & bo_gate / <4-key dynamic gates in CV calibrator.
    n_cap, k_full = 20, 10
    s1_c = np.tile(np.array([-10.0, -10.3, -10.4, -10.5, -10.6, -10.7, -10.8, -10.9, -11.0, -11.1]), (n_cap, 1))
    lm1_c = s1_c + 1.0
    f_c = np.full((n_cap, k_full), -2.0)
    r_c = np.full((n_cap, k_full), -5.0)
    e_c = np.full((n_cap, k_full), -1.0)
    r_c[:, 5] = 15.0  # gold at rank #6 (index 5): outside 5g_std top_k=5, inside 3g_std top_k=8!
    gold_c = np.zeros((n_cap, k_full), dtype=np.bool_)
    gold_c[:, 5] = True
    valid_c = np.ones((n_cap, k_full), dtype=np.bool_)
    z_bool = np.zeros((n_cap, k_full), dtype=np.bool_)
    res_5s = calibrate_tgrnn03_5fold_cv_from_arrays(
        s1_c, lm1_c, f_c, r_c, e_c, np.ones((n_cap, k_full)), valid_c, gold_c, valid_c, z_bool, z_bool,
        is_5g=True, is_2code=False, fixed_bos_scale=1.0, n_folds=5,
    )
    res_3s = calibrate_tgrnn03_5fold_cv_from_arrays(
        s1_c, lm1_c, f_c, r_c, e_c, np.ones((n_cap, k_full)), valid_c, gold_c, valid_c, z_bool, z_bool,
        is_5g=False, is_2code=False, fixed_bos_scale=1.0, n_folds=5,
    )
    assert res_5s["top_k_cap"] == 5 and res_5s["selected_cv_hits"] == 0, f"5g_std leaked rank #6: {res_5s}"
    assert res_3s["top_k_cap"] == 8 and res_3s["selected_cv_hits"] == n_cap, f"3g_std missed rank #6: {res_3s}"

    # Verify bo_gate opens gate above max(gates)=4.5 in 5g_std, and short_key_cap enforces min(eff_gate, 1.2).
    s1_bo = np.tile(np.array([-10.0, -15.0]), (n_cap, 1))  # gap = 5.0 > 4.5
    lm1_bo = s1_bo + 1.0
    r_bo = np.tile(np.array([-5.0, 20.0]), (n_cap, 1))
    gold_bo = np.tile(np.array([False, True]), (n_cap, 1))
    val_bo = np.ones((n_cap, 2), dtype=np.bool_)
    z_bo = np.zeros((n_cap, 2), dtype=np.bool_)
    res_no_bo = calibrate_tgrnn03_5fold_cv_from_arrays(
        s1_bo, lm1_bo, np.zeros((n_cap, 2)), r_bo, np.zeros((n_cap, 2)), np.ones((n_cap, 2)), val_bo, gold_bo, val_bo, z_bo, z_bo,
        is_5g=True, is_2code=False, fixed_bos_scale=1.0, bo_gate=1.10, bo_mult=np.zeros(n_cap), n_folds=5,
    )
    res_with_bo = calibrate_tgrnn03_5fold_cv_from_arrays(
        s1_bo, lm1_bo, np.zeros((n_cap, 2)), r_bo, np.zeros((n_cap, 2)), np.ones((n_cap, 2)), val_bo, gold_bo, val_bo, z_bo, z_bo,
        is_5g=True, is_2code=False, fixed_bos_scale=1.0, bo_gate=1.10, bo_mult=np.ones(n_cap), n_folds=5,
    )
    res_short_cap = calibrate_tgrnn03_5fold_cv_from_arrays(
        s1_bo, lm1_bo, np.zeros((n_cap, 2)), r_bo, np.zeros((n_cap, 2)), np.ones((n_cap, 2)), val_bo, gold_bo, val_bo, z_bo, z_bo,
        is_5g=True, is_2code=False, fixed_bos_scale=1.0, bo_gate=1.10, bo_mult=np.ones(n_cap), short_key_cap=np.ones(n_cap, dtype=np.bool_), n_folds=5,
    )
    assert res_no_bo["selected_cv_hits"] == 0 and res_with_bo["selected_cv_hits"] == n_cap and res_short_cap["selected_cv_hits"] == 0

    print(
        f"[self-test tgrnn03] PASS in {(time.perf_counter() - t0)*1000:.1f} ms "
        f"(WHT-128 + Tile4x128 + Exact-Z + 4-regime CV + SwiGLU ridge + offline retok; "
        f"20L={est_20_mib:.2f} MiB, 10L={est_10_mib:.2f} MiB, 12L={est_12_mib:.2f} MiB)"
    )


def build_arg_parser() -> argparse.ArgumentParser:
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
    ap.add_argument("--compact-init", choices=["fresh"], default="fresh")
    ap.add_argument("--kl-lattices", type=int, default=384)
    ap.add_argument("--swiglu-clauses", type=int, default=2048)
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
    return ap


def main() -> None:
    ap = build_arg_parser()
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
