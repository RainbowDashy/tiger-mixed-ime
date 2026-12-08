#!/usr/bin/env python3
"""Colab GPU trainer and exporter for `Tiger-Qwen-BPE-10L` (~25.2 MB) -> BI-pruned `8L` (~21.2 MB) `e4_l4` `16K` `Exact-Z`."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, gc, gzip, json, math, sys, tempfile, time
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import (  # noqa: E402
    ASSISTANT_HONORIFIC_RE,
    CODE_FENCE_RE,
    SENT_SPLIT_RE,
    URL_RE,
    is_cjk_cp,
    is_contaminated,
    load_decontam_blocklist,
    load_hf_token_silently,
    open_maybe_gz,
    parse_expected_alts,
    synthesize_2code_confusion_pairs,
)
from tgrnn02_common import (  # noqa: E402
    ARCH_FLAGS_E4_EXACT_Z,
    ARCH_FLAGS_E4_SNLM,
    ARCH_FLAGS_EXACT_Z,
    ARCH_FLAGS_TGRNN03,
    BOS_ID,
    EOS_ID,
    FLAG_BPE_TOKENIZER,
    FLAG_EMB_INT4_G64,
    FLAG_EXACT_LOG_Z,
    FLAG_LAYER_INT4_G64,
    FLAG_NO_LM_BIAS,
    FLAG_QK_NORM,
    FLAG_TIED_LM_HEAD,
    FLAG_TILE_4X128_S4_F16,
    FLAG_WHT128_WDOWN,
    GPT2_B2U,
    HEADER_SIZE,
    MAX_HIST_TOKENS,
    PAD_ID,
    ByteLevelBpeTokenizer,
    NumpyTgrnn02ExactZReader,
    NumpyTgrnn02Reader,
    NumpyTgrnn03ExactZReader,
    Tgrnn02Config,
    Tgrnn03Config,
    blend_tgrnn_specialist_teacher_scores,
    build_or_load_bpe_corpus,
    build_student_module,
    compact_qwen3_bpe_and_init,
    estimate_tgrnn02_bytes,
    estimate_tgrnn03_bytes,
    find_existing_bpe_corpus,
    make_synthetic_tgrnn02_weights,
    make_synthetic_tgrnn03_weights,
    normalize_bpe_text,
    np,
    open_numpy_tgrnn_reader,
    pack_nbest_lattices,
    qwen_piece_to_bytes,
    resolve_chime_dev_paths,
    resolve_k24_distill_specs,
    run_exact_z_lattice_qat_and_export,
    run_online_kl_distill,
    run_snlm_qat_soup_export,
    score_hf_model_block_influence,
    score_nbest_with_teacher,
    score_student_block_influence,
    select_bi_layers,
    stage2_max_cand_gap,
    write_tgrnn02_binary,
    write_tgrnn03_binary,
)


def make_v3_512_config(n_layers: int = 10) -> Tgrnn02Config:
    assert 1 <= n_layers <= 28
    return Tgrnn02Config(
        vocab_size=16384, d_model=512, n_layers=n_layers, n_heads=8, n_kv_heads=4, head_dim=64,
        d_ff=1536, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24,
        bos_id=BOS_ID, eos_id=EOS_ID, bos_first_tok_scale=1.0, arch_flags=ARCH_FLAGS_E4_EXACT_Z,
        bo_gate_3g=0.0, bo_gate_5g=1.10, bo_gate_5g_2code=1.40,
    )


def compact_qwen3_bpe_and_svd_init(
    work_dir: Path, cfg: Tgrnn02Config, tigress_dict_path: Path, zh_lm_path: Path,
    en_lexicon_path: Path | None = None, base_model_id: str = "Qwen/Qwen3-0.6B-Base",
    selected_layers: Sequence[int] | None = None, init_pt: Path | None = None,
    cjk_merges_first: bool = True, use_period_bos_eos: bool = True,
    top_cjk_chars: int = 8800, top_en_words: int = 2200,
) -> Path:
    return compact_qwen3_bpe_and_init(
        init_pt or (work_dir / "ckpt_tgrnn02" / "phase1_v3_16k_10l_init.pt"), cfg, tigress_dict_path, zh_lm_path,
        en_lexicon_path=en_lexicon_path, base_model_id=base_model_id,
        top_cjk_chars=top_cjk_chars, top_en_words=top_en_words,
        cjk_merges_first=cjk_merges_first, use_period_bos_eos=use_period_bos_eos,
        svd_project=True, gqa_group_align=True, selected_layers=selected_layers,
    )


def run_phase2_score_teacher_14b(
    work_dir: Path, distill_paths: Sequence[Path], teacher_id: str = "auto",
    max_k: int = 24, batch_size: int = 0, left_anchor: str = "。",
    filter_ambiguous: bool = True, specialist_tgrnn: Path | None = None, w_specialist: float = 0.35,
) -> Path:
    ckpt_dir = work_dir / "ckpt_tgrnn02"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_cache = ckpt_dir / "teacher_scores_14b_k24.json.gz"
    alt_cache = work_dir / "ckpt_qwen06b" / "teacher_scores_14b_k24.json.gz"
    if not raw_cache.exists() and alt_cache.exists():
        print(f"[Phase 2] Reusing existing K=24 teacher cache: {alt_cache}", flush=True)
        raw_cache = alt_cache
    elif not raw_cache.exists():
        raw_cache = score_nbest_with_teacher(
            raw_cache, distill_paths, teacher_id=teacher_id, max_k=max_k,
            batch_size=batch_size, left_anchor=left_anchor, filter_ambiguous=filter_ambiguous,
        )
    if specialist_tgrnn is not None and specialist_tgrnn.exists() and w_specialist > 0.0:
        out_blend = ckpt_dir / f"teacher_scores_14b_k24_blend{int(round(w_specialist * 100))}.json.gz"
        return blend_tgrnn_specialist_teacher_scores(
            specialist_tgrnn, distill_paths, raw_cache, w_specialist=w_specialist,
            max_k=max_k, left_anchor=left_anchor, out_cache_gz=out_blend,
        )
    return raw_cache


def build_or_load_pretrain_corpus(
    work_dir: Path, bpe_tok: ByteLevelBpeTokenizer, blocklist_gz: Path,
    hufu_decontam_txt: Path | None, target_rows: int = 1_200_000, pack_len: int = 64, seed: int = 42,
    corpus_prefix: str = "corpus_16k", save_sents_sample: bool = False,
) -> tuple[Path, Path]:
    ckpt_dir = work_dir / "ckpt_tgrnn02"
    existing = find_existing_bpe_corpus([ckpt_dir], corpus_prefix=corpus_prefix)
    if existing is not None and not save_sents_sample:
        print(f"[Corpus] Reusing existing {corpus_prefix} corpus: {existing}", flush=True)
        return existing, ckpt_dir / "clean_sents_2code_sample.txt.gz"
    return build_or_load_bpe_corpus(
        ckpt_dir, bpe_tok.vocab_bytes, bpe_tok.merges, blocklist_gz, hufu_decontam_txt,
        target_rows=target_rows, pack_len=pack_len, seed=seed,
        corpus_prefix=corpus_prefix, save_sents_sample=save_sents_sample,
    )


def run_phase3_online_distill(
    work_dir: Path, init_pt: Path, corpus_npy: Path, cfg: Tgrnn02Config,
    base_model_id: str = "auto", steps: int = 5000, batch_size: int = 128,
    lr_max: float = 1.0e-3, lr_min: float = 1.0e-4, kd_temp: float = 1.5,
    out_pt: Path | None = None, resume_pt: Path | None = None, tag: str = "Phase 3 10L-v3",
) -> Path:
    import torch

    ckpt_dir = work_dir / "ckpt_tgrnn02"
    pl = torch.load(init_pt, map_location="cpu", weights_only=False)
    return run_online_kl_distill(
        out_pt or (ckpt_dir / "phase3_v3_10l_distilled.pt"),
        resume_pt or (ckpt_dir / "phase3_v3_10l_resume.pt"),
        pl, pl["qwen_ids_for_compact"], corpus_npy, cfg,
        online_teacher_id=base_model_id, steps=steps, batch_size=batch_size,
        lr_max=lr_max, lr_min=lr_min, kd_temp=kd_temp, save_bf16=True, tag=tag,
    )


run_phase4_qat_soup_export = run_snlm_qat_soup_export


def run_prune_heal_qat_8l(
    wd: Path,
    init_10l_pt: Path,
    distilled_10l_pt: Path,
    corpus_npy: Path,
    packed_regimes: list[tuple[dict[str, Any], float]],
    dev_paths: dict[str, Path],
    blocklist_gz: Path,
    hufu_txt: Path | None,
    out_bin_8l: Path,
    out_report_8l: Path,
    online_teacher_id: str = "auto",
    heal_steps_8l: int = 1800,
    qat_steps_8l: int = 1200,
    qat_lr_8l: float = 5.0e-5,
    seed: int = 808,
) -> dict[str, Any]:
    import torch

    ckpt_dir = wd / "ckpt_tgrnn02"
    cfg10, cfg8 = make_v3_512_config(n_layers=10), make_v3_512_config(n_layers=8)
    pl10 = torch.load(init_10l_pt, map_location="cpu", weights_only=False)
    bpe_tok = ByteLevelBpeTokenizer(pl10["vocab_bytes_list"], pl10["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)

    # Prefer the trained 10L QAT winner (falling back to qat_final or distilled 10L) as the pruning parent.
    src_sd: dict[str, Any]
    src_label: str
    winner_10_pt = ckpt_dir / "Tiger-Qwen-BPE-10L_winner.pt"
    qat_final_10_pt = ckpt_dir / "Tiger-Qwen-BPE-10L_qat_final.pt"
    if winner_10_pt.exists():
        src_sd, src_label = torch.load(winner_10_pt, map_location="cpu", weights_only=False), winner_10_pt.name
    elif qat_final_10_pt.exists():
        src_sd, src_label = torch.load(qat_final_10_pt, map_location="cpu", weights_only=False), qat_final_10_pt.name
    else:
        d10 = torch.load(distilled_10l_pt, map_location="cpu", weights_only=False)
        src_sd, src_label = d10["student"], distilled_10l_pt.name
    src_sd = {k: (v.float() if hasattr(v, "is_floating_point") and v.is_floating_point() else v) for k, v in src_sd.items()}

    layer_keys = ("attn_norm_w", "w_q", "w_k", "w_v", "q_norm_w", "k_norm_w", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down")
    pl10_trained = {
        "tok_emb": src_sd["tok_emb"], "final_norm_w": src_sd["final_norm_w"], "snlm_w_z": src_sd["snlm_w_z"],
        "layers": [{k: src_sd[f"layers.{i}.{k}"] for k in layer_keys} for i in range(10)],
        "snlm_b_z": float(src_sd["snlm_b_z"].item()) if hasattr(src_sd["snlm_b_z"], "item") else float(src_sd["snlm_b_z"]),
    }

    bi_10l_json = ckpt_dir / "bi_scores_10l_to_8l.json"
    if bi_10l_json.exists():
        bi_rec = json.loads(bi_10l_json.read_text(encoding="utf-8"))
        bi_10l, sel_8 = [float(x) for x in bi_rec["bi_scores_10l"]], [int(x) for x in bi_rec["selected_8_from_10"]]
        print(f"[Phase 5 8L] Reusing 10L->8L BI selection {sel_8} from {bi_10l_json}", flush=True)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st10 = build_student_module(pl10_trained, cfg10).to(device).eval()
        bi_10l = score_student_block_influence(st10, bpe_tok, blocklist_gz, hufu_txt, n_sents=512)
        sel_8 = select_bi_layers(bi_10l, target_layers=8, pin_first=1, pin_last=1)
        bi_10l_json.write_text(json.dumps({"parent": src_label, "bi_scores_10l": bi_10l, "selected_8_from_10": sel_8}, indent=2), encoding="utf-8")
        print(f"[Phase 5 8L] Pruned 10L ({src_label}) -> 8L layers={sel_8} (BI={[round(x, 4) for x in bi_10l]})", flush=True)
        del st10
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pl8 = {
        "tok_emb": pl10_trained["tok_emb"], "final_norm_w": pl10_trained["final_norm_w"],
        "snlm_w_z": pl10_trained["snlm_w_z"], "snlm_b_z": pl10_trained["snlm_b_z"],
        "layers": [pl10_trained["layers"][li] for li in sel_8],
    }
    healed_8l_pt = run_online_kl_distill(
        ckpt_dir / "phase5_v3_8l_healed.pt", ckpt_dir / "phase5_v3_8l_heal_resume.pt",
        pl8, pl10["qwen_ids_for_compact"], corpus_npy, cfg8,
        online_teacher_id=online_teacher_id, steps=heal_steps_8l, batch_size=128,
        lr_max=2.5e-4, lr_min=2.0e-5, kd_temp=1.5, emb_lr_mult=0.35, grad_clip=1.0,
        save_bf16=True, tag="Phase 5 8L Heal",
    )

    h8 = torch.load(healed_8l_pt, map_location="cpu", weights_only=False)
    rep_8l = run_exact_z_lattice_qat_and_export(
        "Tiger-Qwen-BPE-8L", cfg8, h8["student"], pl10, packed_regimes, corpus_npy, dev_paths,
        ckpt_dir, out_bin_8l, steps=qat_steps_8l, lr_peak=qat_lr_8l, lr_min=5.0e-6,
        micro_nb_bs=4, grad_accum=4, grad_checkpoint=False, seed=seed,
    )
    rep_8l.update({
        "pruned_from": src_label, "bi_scores_10l": bi_10l, "selected_8_from_10": sel_8,
        "online_teacher": online_teacher_id, "heal_steps_8l": heal_steps_8l, "qat_steps_8l": qat_steps_8l,
    })
    out_report_8l.write_text(json.dumps(rep_8l, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep_8l


def run_self_test() -> None:
    t0 = time.perf_counter()
    assert normalize_bpe_text("  我们在 macOS 上用 Rust 开发  ") == "我们在macOS上用Rust开发"
    assert normalize_bpe_text("git   commit -m  test") == "git commit -m test"
    assert normalize_bpe_text("帮我 review PR") == "帮我review PR"
    assert parse_expected_alts(["今天天气真不错"]) == {"今天天气真不错"}
    assert parse_expected_alts(["帮我 review PR|帮我review一下PR"]) == {"帮我reviewPR", "帮我review一下PR"}
    assert parse_expected_alts("选项一|选项二") == {"选项一", "选项二"}

    # Verify v3 10L & 8L e4_l4 16K Exact-Z configs & exact projected binary byte sizes.
    cfg10, cfg8 = make_v3_512_config(10), make_v3_512_config(8)
    assert cfg10.vocab_size == 16384 and cfg10.d_model == 512 and cfg10.n_layers == 10 and cfg8.n_layers == 8
    assert cfg10.n_heads == 8 and cfg10.n_kv_heads == 4 and cfg10.head_dim == 64 and cfg10.d_ff == 1536
    assert cfg10.arch_flags == ARCH_FLAGS_E4_EXACT_Z == 127 and ARCH_FLAGS_E4_SNLM == 95
    assert (cfg10.arch_flags & FLAG_EMB_INT4_G64) == 64 and (cfg10.arch_flags & FLAG_EXACT_LOG_Z) == 32
    assert cfg10.bo_gate_5g == 1.10 and cfg10.bo_gate_5g_2code == 1.40

    est_8l = estimate_tgrnn02_bytes(cfg8)
    est_10l = estimate_tgrnn02_bytes(cfg10)
    assert 20_800_000 <= est_8l <= 21_600_000, f"Unexpected 8L-v3 projected size: {est_8l}"
    assert 24_800_000 <= est_10l <= 25_600_000, f"Unexpected 10L-v3 projected size: {est_10l}"
    est_v3_10l = estimate_tgrnn03_bytes(Tgrnn03Config(vocab_size=24576, d_model=512, n_layers=10, n_heads=8, n_kv_heads=4, head_dim=64, d_ff=1536))
    est_v3_12l = estimate_tgrnn03_bytes(Tgrnn03Config(vocab_size=24576, d_model=640, n_layers=12, n_heads=10, n_kv_heads=2, head_dim=64, d_ff=1792))
    assert 21.0 <= est_v3_10l / (1024**2) <= 24.0, f"Unexpected TGRNN03 10L-512 projected MiB: {est_v3_10l / (1024**2):.2f}"
    assert 33.0 <= est_v3_12l / (1024**2) <= 37.0, f"Unexpected TGRNN03 12L-640 projected MiB: {est_v3_12l / (1024**2):.2f}"

    # Verify BI layer selection invariants: [0] + top_k_interior + [last].
    sel_10 = select_bi_layers([0.1 + 0.01 * ((i * 7) % 13) for i in range(28)], target_layers=10, pin_first=1, pin_last=1)
    assert len(sel_10) == 10 and sel_10[0] == 0 and sel_10[-1] == 27 and sel_10 == sorted(set(sel_10))
    sel_8 = select_bi_layers([0.2, 0.9, 0.1, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.2], target_layers=8, pin_first=1, pin_last=1)
    assert sel_8 == [0, 1, 3, 5, 6, 7, 8, 9]

    with tempfile.TemporaryDirectory() as td_dev:
        nb_d = Path(td_dev)
        (nb_d / "chime_dev_3g_std_v2.jsonl.gz").write_bytes(b"")
        assert resolve_chime_dev_paths(nb_d)["3g_std"].name == "chime_dev_3g_std_v2.jsonl.gz"
        (nb_d / "chime_dev_3g_std.jsonl.gz").write_bytes(b"")
        assert resolve_chime_dev_paths(nb_d)["3g_std"].name == "chime_dev_3g_std.jsonl.gz"

    vocab_bytes: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    merges: list[tuple[int, int, int]] = []

    def add_merge(l_id: int, r_id: int) -> int:
        nid = len(vocab_bytes)
        vocab_bytes.append(vocab_bytes[l_id] + vocab_bytes[r_id])
        merges.append((l_id, r_id, nid))
        return nid

    b2id = lambda b: 3 + b
    hu_id = add_merge(add_merge(b2id(0xE8), b2id(0x99)), b2id(0x8E))
    ma_id = add_merge(add_merge(b2id(0xE7), b2id(0xA0)), b2id(0x81))
    huma_id = add_merge(hu_id, ma_id)
    rust_id = add_merge(add_merge(b2id(ord("R")), b2id(ord("u"))), add_merge(b2id(ord("s")), b2id(ord("t"))))

    tok = ByteLevelBpeTokenizer(vocab_bytes, merges, bos_id=BOS_ID, eos_id=EOS_ID)
    assert tok.encode("虎码") == [huma_id]
    assert tok.encode("虎码 Rust") == [huma_id, rust_id] and tok.encode("虎 码  Rust") == [huma_id, rust_id]
    assert ord("虎") in tok.known_single_cjk and ord("码") in tok.known_single_cjk and ord("鹭") not in tok.known_single_cjk
    assert MAX_HIST_TOKENS == 24
    _, clen_20, _ = tok.frame_sequence("虎" * 20, "码", max_seq_len=64, include_eos=True)
    seq_30, clen_30, _ = tok.frame_sequence("虎" * 30, "码", max_seq_len=64, include_eos=True)
    assert clen_20 == 21 and clen_30 == 24 and seq_30[0] == hu_id
    assert stage2_max_cand_gap(True, True, 0.42, 0.05) == 10.5
    assert stage2_max_cand_gap(False, False, 0.22, 0.20) == 5.5
    assert abs(stage2_max_cand_gap(True, False, 0.25, 0.15) - 18.0 * 0.25 * 0.85) < 1e-12
    assert stage2_max_cand_gap(True, False, 0.15, 0.20) == 3.6
    assert stage2_max_cand_gap(True, False, 0.45, 0.10) == 5.5

    mix_pairs = synthesize_2code_confusion_pairs(
        ["虎虎虎虎虎虎"], {"虎": "zh", "码": "zh"}, {"zh": ["虎", "码"]},
        target_pairs=200, seed=2026, extra_sentences=["码码码码码码"], extra_prob=0.55,
    )
    md_ratio = sum(1 for pos_s, _ in mix_pairs if pos_s == "码码码码码码") / max(1, len(mix_pairs))
    assert 0.45 <= md_ratio <= 0.65, f"Expected ~55% multi-domain confusion ratio, got {md_ratio:.3f}"

    if np is None:
        print(
            f"[self-test] PASS (stdlib BPE + e4_l4 sizes: 8L={est_8l/1e6:.2f}MB, 10L={est_10l/1e6:.2f}MB in "
            f"{(time.perf_counter() - t0)*1000:.1f} ms)"
        )
        return

    v_blob_len = sum(2 + len(b) for b in vocab_bytes)
    cfg = Tgrnn02Config(vocab_size=len(vocab_bytes), d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64, d_ff=128, max_seq_len=32, bos_first_tok_scale=0.40)
    cfg_i8 = Tgrnn02Config(
        vocab_size=len(vocab_bytes), d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64,
        d_ff=128, max_seq_len=32, bos_first_tok_scale=0.40,
        arch_flags=FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS,
    )
    cfg_e4_ez = Tgrnn02Config(
        vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64,
        d_ff=256, max_seq_len=32, bos_first_tok_scale=0.90, arch_flags=ARCH_FLAGS_E4_EXACT_Z,
    )
    cfg_e4_untied = Tgrnn02Config(
        vocab_size=len(vocab_bytes), d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=64,
        d_ff=128, max_seq_len=32, bos_first_tok_scale=1.0,
        arch_flags=ARCH_FLAGS_E4_EXACT_Z & ~FLAG_TIED_LM_HEAD,
    )
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_v2.tgrnn"
        n_v2 = write_tgrnn02_binary(bin_p, cfg, vocab_bytes, merges, make_synthetic_tgrnn02_weights(cfg, seed=7))
        assert n_v2 == bin_p.stat().st_size == estimate_tgrnn02_bytes(cfg, v_blob_len, len(merges))
        rd = NumpyTgrnn02Reader(bin_p)
        s_a, s_b = rd.score_candidate("", "虎码 Rust", include_eos=True), rd.score_candidate("", "虎 码 Rust", include_eos=True)
        assert abs(s_a[0] - s_b[0]) < 1e-9 and abs(s_a[1] - s_b[1]) < 1e-9
        assert math.isfinite(s_a[0]) and math.isfinite(rd.score_candidate("上文", "虎码 Rust", include_eos=True)[0])

        bin_i8 = Path(td) / "test_v2_i8.tgrnn"
        n_i8 = write_tgrnn02_binary(bin_i8, cfg_i8, vocab_bytes, merges, make_synthetic_tgrnn02_weights(cfg_i8, seed=9))
        assert n_i8 == bin_i8.stat().st_size == estimate_tgrnn02_bytes(cfg_i8, v_blob_len, len(merges))
        assert math.isfinite(NumpyTgrnn02Reader(bin_i8).score_candidate("", "虎码 Rust", include_eos=True)[0])

        bin_e4 = Path(td) / "test_v2_e4_ez.tgrnn"
        n_e4 = write_tgrnn02_binary(bin_e4, cfg_e4_ez, vocab_bytes, merges, make_synthetic_tgrnn02_weights(cfg_e4_ez, seed=127))
        assert n_e4 == bin_e4.stat().st_size == estimate_tgrnn02_bytes(cfg_e4_ez, v_blob_len, len(merges))
        rd_e4 = NumpyTgrnn02ExactZReader(bin_e4)
        assert rd_e4.use_emb_int4 and rd_e4.use_exact_log_z and rd_e4.arch_flags == 127 and rd_e4.head_dim == 64
        s_ez = rd_e4.score_candidate("上文", "虎码 Rust", include_eos=True)
        assert math.isfinite(s_ez[0]) and s_ez[0] < 0.0 and math.isfinite(s_ez[1]) and s_ez[1] < 0.0

        bin_e4_u = Path(td) / "test_v2_e4_untied.tgrnn"
        n_e4u = write_tgrnn02_binary(bin_e4_u, cfg_e4_untied, vocab_bytes, merges, make_synthetic_tgrnn02_weights(cfg_e4_untied, seed=125))
        assert n_e4u == bin_e4_u.stat().st_size == estimate_tgrnn02_bytes(cfg_e4_untied, v_blob_len, len(merges))
        rd_e4u = NumpyTgrnn02ExactZReader(bin_e4_u)
        assert rd_e4u.use_emb_int4 and rd_e4u.lm_head is not rd_e4u.tok_emb
        assert math.isfinite(rd_e4u.score_candidate("", "虎码 Rust", include_eos=True)[0])

        cfg_v3 = Tgrnn03Config(vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64, d_ff=256, max_seq_len=32, arch_flags=ARCH_FLAGS_TGRNN03)
        bin_v3 = Path(td) / "test_v3_tile.tgrnn"
        n_v3 = write_tgrnn03_binary(bin_v3, cfg_v3, vocab_bytes, merges, make_synthetic_tgrnn03_weights(cfg_v3, seed=439))
        assert n_v3 == bin_v3.stat().st_size == estimate_tgrnn03_bytes(cfg_v3, v_blob_len, len(merges))
        rd_v3 = NumpyTgrnn02ExactZReader(bin_v3)
        assert isinstance(rd_v3, NumpyTgrnn03ExactZReader) and rd_v3.has_wht128_wdown
        assert math.isfinite(rd_v3.score_candidate("上文", "虎码 Rust", include_eos=True, has_fivegram=True)[0])

    print(
        f"[self-test] PASS in {(time.perf_counter() - t0)*1000:.1f} ms "
        f"(TGRNN02 + TGRNN03 Tile4x128 WHT-128 verified; 8L={est_8l/1e6:.2f}MB, 10L={est_10l/1e6:.2f}MB, "
        f"v3-10L={est_v3_10l/(1024**2):.2f}MiB, v3-12L={est_v3_12l/(1024**2):.2f}MiB)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export TGRNN02 Qwen3-BPE 10L (~25.2 MB) -> 8L (~21.2 MB) e4_l4 16K Exact-Z SLMs.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--phase",
        choices=["all", "vocab_init", "score_teacher", "distill_10l", "qat_10l", "prune_heal_qat_8l", "distill_pretrain", "qat_soup_export"],
        default="all",
    )
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--specialist-tgrnn", type=Path, default=None, help="Optional specialist .tgrnn to blend (default: <work-dir>/tiger-qwen3-0.6b-28l.tgrnn if present)")
    ap.add_argument("--specialist-weight", type=float, default=0.35)
    ap.add_argument("--pretrain-rows", type=int, default=1_200_000)
    ap.add_argument("--pretrain-steps", type=int, default=5000)
    ap.add_argument("--qat-steps", type=int, default=1600)
    ap.add_argument("--qat-lr", type=float, default=6.0e-5)
    ap.add_argument("--heal-steps-8l", type=int, default=1800)
    ap.add_argument("--qat-steps-8l", type=int, default=1200)
    ap.add_argument("--qat-lr-8l", type=float, default=5.0e-5)
    ap.add_argument("--teacher-batch-size", type=int, default=0)
    ap.add_argument("--ckpt-suffix", default="")
    ap.add_argument("--out-bin", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=None)
    ap.add_argument("--out-bin-8l", type=Path, default=None)
    ap.add_argument("--out-report-8l", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    phase = {"distill_pretrain": "distill_10l", "qat_soup_export": "qat_10l"}.get(args.phase, args.phase)
    wd = args.work_dir
    ckpt_dir = wd / "ckpt_tgrnn02"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg10 = make_v3_512_config(n_layers=10)
    load_hf_token_silently(wd / ".hf.env")

    tigress, zh_lm, en_lex = wd / "tigress.dict.yaml", wd / "zh_lm.tsv", wd / "en_lexicon.tsv"
    blocklist, hufu_txt = wd / "eval_decontam_blocklist.json.gz", wd / "hufu_50k_decontam.txt"
    hufu_opt = hufu_txt if hufu_txt.exists() else None
    nb_dir = wd / "nbest"
    distill_specs = resolve_k24_distill_specs(nb_dir)
    distill_paths = [p for p, _, _ in distill_specs]
    dev_paths = resolve_chime_dev_paths(nb_dir, prefer_prefix="qwen06b_")

    bi_json = ckpt_dir / "qwen06b_bi_scores.json"
    init_10l_pt = ckpt_dir / "phase1_v3_16k_10l_init.pt"
    bi_scores_28l: list[float] | None = None
    selected_10: list[int] | None = None
    if phase in ("all", "vocab_init"):
        bi_scores_28l = score_hf_model_block_influence(args.base_model, blocklist, hufu_opt, n_sents=512, cache_json=bi_json)
        selected_10 = select_bi_layers(bi_scores_28l, target_layers=10, pin_first=1, pin_last=1)
        print(f"[Phase 1] Selected 10L from 28L BI: {selected_10}", flush=True)
        init_10l_pt = compact_qwen3_bpe_and_svd_init(
            wd, cfg10, tigress, zh_lm, en_lexicon_path=en_lex, base_model_id=args.base_model,
            selected_layers=selected_10, init_pt=init_10l_pt,
            cjk_merges_first=True, use_period_bos_eos=True, top_cjk_chars=8800, top_en_words=2200,
        )

    specialist_bin = args.specialist_tgrnn if args.specialist_tgrnn is not None else (wd / "tiger-qwen3-0.6b-28l.tgrnn")
    pct = int(round(args.specialist_weight * 100))
    blended_cache = ckpt_dir / f"teacher_scores_14b_k24_blend{pct}.json.gz"
    raw_cache = ckpt_dir / "teacher_scores_14b_k24.json.gz"
    alt_raw = wd / "ckpt_qwen06b" / "teacher_scores_14b_k24.json.gz"
    teacher_cache = blended_cache if (blended_cache.exists() and args.specialist_weight > 0.0) else (raw_cache if raw_cache.exists() else alt_raw)
    if phase in ("all", "score_teacher"):
        teacher_cache = run_phase2_score_teacher_14b(
            wd, distill_paths, teacher_id=args.teacher, max_k=24, batch_size=args.teacher_batch_size,
            left_anchor="。", filter_ambiguous=True, specialist_tgrnn=specialist_bin, w_specialist=args.specialist_weight,
        )

    distilled_10l_pt = ckpt_dir / "phase3_v3_10l_distilled.pt"
    if phase in ("all", "distill_10l", "qat_10l", "prune_heal_qat_8l"):
        import torch

        pl = torch.load(init_10l_pt, map_location="cpu", weights_only=False)
        bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
        corpus_npy, _ = build_or_load_pretrain_corpus(
            wd, bpe_tok, blocklist, hufu_opt, target_rows=args.pretrain_rows, corpus_prefix="corpus_16k", save_sents_sample=False,
        )

        if phase in ("all", "distill_10l"):
            distilled_10l_pt = run_phase3_online_distill(
                wd, init_10l_pt, corpus_npy, cfg10, base_model_id=args.online_teacher,
                steps=args.pretrain_steps, batch_size=128, out_pt=distilled_10l_pt,
            )

        tc_tag = teacher_cache.name.replace(".json.gz", "")
        packed_cache_pt = ckpt_dir / f"packed_k24_16k_{tc_tag}.pt"

        def get_packed():
            if packed_cache_pt.exists():
                return torch.load(packed_cache_pt, map_location="cpu", weights_only=False)
            with gzip.open(teacher_cache, "rt", encoding="utf-8") as f:
                t_scores = json.load(f)
            packed = [
                (pk, w) for p, w, af in distill_specs
                if (pk := pack_nbest_lattices(p, t_scores, bpe_tok, max_k=24, t_nb=44, left_anchor="。", filter_ambiguous=True, include_cer=True, eos_weight=0.25, alpha_fuse=af)) is not None
            ]
            assert packed, "No K=24 distillation lattices packed!"
            torch.save(packed, packed_cache_pt)
            return packed

        if phase in ("all", "qat_10l"):
            d10 = torch.load(distilled_10l_pt, map_location="cpu", weights_only=False)
            out_bin_10l = args.out_bin or (wd / "tiger-qwen-bpe-10l.tgrnn")
            out_rep_10l = args.out_report or (wd / "tgrnn02_10l_report.json")
            rep_10l = run_exact_z_lattice_qat_and_export(
                f"Tiger-Qwen-BPE-10L{args.ckpt_suffix}", cfg10, d10["student"], pl, get_packed(),
                corpus_npy, dev_paths, ckpt_dir, out_bin_10l, steps=args.qat_steps,
                lr_peak=args.qat_lr, lr_min=5.0e-6, micro_nb_bs=4, grad_accum=4, grad_checkpoint=False, seed=1010,
            )
            rep_10l.update({
                "base_model": args.base_model, "online_teacher": args.online_teacher,
                "teacher_cache": str(teacher_cache),
                "specialist_tgrnn": str(specialist_bin) if specialist_bin.exists() else None,
                "selected_10_layers": pl.get("selected_layers", selected_10),
                "bi_scores_28l": bi_scores_28l,
            })
            out_rep_10l.write_text(json.dumps(rep_10l, indent=2, ensure_ascii=False), encoding="utf-8")

        if phase in ("all", "prune_heal_qat_8l"):
            run_prune_heal_qat_8l(
                wd, init_10l_pt, distilled_10l_pt, corpus_npy, get_packed(), dev_paths,
                blocklist, hufu_opt,
                out_bin_8l=args.out_bin_8l or (wd / "tiger-qwen-bpe-8l.tgrnn"),
                out_report_8l=args.out_report_8l or (wd / "tgrnn02_8l_report.json"),
                online_teacher_id=args.online_teacher,
                heal_steps_8l=args.heal_steps_8l, qat_steps_8l=args.qat_steps_8l, qat_lr_8l=args.qat_lr_8l,
            )


__all__ = [
    "ARCH_FLAGS_E4_EXACT_Z",
    "ARCH_FLAGS_E4_SNLM",
    "ARCH_FLAGS_EXACT_Z",
    "ARCH_FLAGS_TGRNN03",
    "ASSISTANT_HONORIFIC_RE",
    "BOS_ID",
    "ByteLevelBpeTokenizer",
    "CODE_FENCE_RE",
    "EOS_ID",
    "FLAG_BPE_TOKENIZER",
    "FLAG_EMB_INT4_G64",
    "FLAG_EXACT_LOG_Z",
    "FLAG_LAYER_INT4_G64",
    "FLAG_NO_LM_BIAS",
    "FLAG_QK_NORM",
    "FLAG_TIED_LM_HEAD",
    "FLAG_TILE_4X128_S4_F16",
    "FLAG_WHT128_WDOWN",
    "GPT2_B2U",
    "HEADER_SIZE",
    "MAX_HIST_TOKENS",
    "NumpyTgrnn02ExactZReader",
    "NumpyTgrnn02Reader",
    "NumpyTgrnn03ExactZReader",
    "PAD_ID",
    "SENT_SPLIT_RE",
    "Tgrnn02Config",
    "Tgrnn03Config",
    "URL_RE",
    "build_or_load_pretrain_corpus",
    "build_student_module",
    "compact_qwen3_bpe_and_svd_init",
    "estimate_tgrnn02_bytes",
    "estimate_tgrnn03_bytes",
    "is_cjk_cp",
    "is_contaminated",
    "load_decontam_blocklist",
    "main",
    "make_v3_512_config",
    "normalize_bpe_text",
    "open_maybe_gz",
    "open_numpy_tgrnn_reader",
    "parse_expected_alts",
    "qwen_piece_to_bytes",
    "resolve_chime_dev_paths",
    "run_phase2_score_teacher_14b",
    "run_phase3_online_distill",
    "run_phase4_qat_soup_export",
    "run_prune_heal_qat_8l",
    "run_self_test",
    "stage2_max_cand_gap",
    "write_tgrnn02_binary",
    "write_tgrnn03_binary",
]


if __name__ == "__main__":
    main()
