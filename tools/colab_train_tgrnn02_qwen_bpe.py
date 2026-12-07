#!/usr/bin/env python3
"""Colab GPU trainer and exporter for `Tiger-Qwen-BPE-8L` (`TGRNN02` ~28.77 MB `e8_l4`)."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse, math, sys, tempfile, time
from pathlib import Path
from typing import Sequence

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
    BOS_ID,
    EOS_ID,
    FLAG_BPE_TOKENIZER,
    FLAG_LAYER_INT4_G64,
    FLAG_NO_LM_BIAS,
    FLAG_QK_NORM,
    FLAG_TIED_LM_HEAD,
    GPT2_B2U,
    HEADER_SIZE,
    MAX_HIST_TOKENS,
    PAD_ID,
    ByteLevelBpeTokenizer,
    NumpyTgrnn02Reader,
    Tgrnn02Config,
    build_or_load_bpe_corpus,
    build_student_module,
    compact_qwen3_bpe_and_init,
    make_synthetic_tgrnn02_weights,
    normalize_bpe_text,
    np,
    qwen_piece_to_bytes,
    resolve_chime_dev_paths,
    run_online_kl_distill,
    run_snlm_qat_soup_export,
    score_nbest_with_teacher,
    stage2_max_cand_gap,
    write_tgrnn02_binary,
)


def compact_qwen3_bpe_and_svd_init(
    work_dir: Path, cfg: Tgrnn02Config, tigress_dict_path: Path, zh_lm_path: Path,
    en_lexicon_path: Path | None = None, base_model_id: str = "Qwen/Qwen3-0.6B-Base",
) -> Path:
    return compact_qwen3_bpe_and_init(
        work_dir / "ckpt_tgrnn02" / "phase1_svd_init.pt", cfg, tigress_dict_path, zh_lm_path,
        en_lexicon_path=en_lexicon_path, base_model_id=base_model_id, top_cjk_chars=9500, top_en_words=4000, svd_project=True,
    )


def run_phase2_score_teacher_14b(
    work_dir: Path, distill_paths: Sequence[Path], teacher_id: str = "Qwen/Qwen3-14B-Base",
    max_k: int = 16, batch_size: int = 0, left_anchor: str = "。，",
) -> Path:
    return score_nbest_with_teacher(work_dir / "ckpt_tgrnn02" / "teacher_scores_14b.json.gz", distill_paths, teacher_id=teacher_id, max_k=max_k, batch_size=batch_size, left_anchor=left_anchor)


def build_or_load_pretrain_corpus(
    work_dir: Path, bpe_tok: ByteLevelBpeTokenizer, blocklist_gz: Path,
    hufu_decontam_txt: Path | None, target_rows: int = 2_400_000, pack_len: int = 64, seed: int = 42,
) -> tuple[Path, Path]:
    return build_or_load_bpe_corpus(work_dir / "ckpt_tgrnn02", bpe_tok.vocab_bytes, bpe_tok.merges, blocklist_gz, hufu_decontam_txt, target_rows=target_rows, pack_len=pack_len, seed=seed)


def run_phase3_online_distill(
    work_dir: Path, init_pt: Path, corpus_npy: Path, cfg: Tgrnn02Config,
    base_model_id: str = "Qwen/Qwen3-0.6B-Base", steps: int = 8000, batch_size: int = 192,
    lr_max: float = 1.2e-3, lr_min: float = 1.0e-4, kd_temp: float = 1.5,
) -> Path:
    import torch

    ckpt_dir = work_dir / "ckpt_tgrnn02"
    pl = torch.load(init_pt, map_location="cpu", weights_only=False)
    return run_online_kl_distill(
        ckpt_dir / "phase3_distilled.pt", ckpt_dir / "phase3_resume.pt", pl, pl["qwen_ids_for_compact"],
        corpus_npy, cfg, online_teacher_id=base_model_id, steps=steps, batch_size=batch_size,
        lr_max=lr_max, lr_min=lr_min, kd_temp=kd_temp, tag="Phase 3 8L",
    )


run_phase4_qat_soup_export = run_snlm_qat_soup_export


def run_self_test() -> None:
    t0 = time.perf_counter()
    assert normalize_bpe_text("  我们在 macOS 上用 Rust 开发  ") == "我们在macOS上用Rust开发"
    assert normalize_bpe_text("git   commit -m  test") == "git commit -m test"
    assert normalize_bpe_text("帮我 review PR") == "帮我review PR"
    assert parse_expected_alts(["今天天气真不错"]) == {"今天天气真不错"}
    assert parse_expected_alts(["帮我 review PR|帮我review一下PR"]) == {"帮我reviewPR", "帮我review一下PR"}
    assert parse_expected_alts("选项一|选项二") == {"选项一", "选项二"}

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
        print(f"[self-test] PASS (stdlib BPE & normalization verified in {(time.perf_counter() - t0)*1000:.1f} ms)")
        return

    cfg = Tgrnn02Config(vocab_size=len(vocab_bytes), d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64, d_ff=128, max_seq_len=32, bos_first_tok_scale=0.40)
    cfg_i8 = Tgrnn02Config(
        vocab_size=len(vocab_bytes), d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64,
        d_ff=128, max_seq_len=32, bos_first_tok_scale=0.40,
        arch_flags=FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS,
    )
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_v2.tgrnn"
        assert write_tgrnn02_binary(bin_p, cfg, vocab_bytes, merges, make_synthetic_tgrnn02_weights(cfg, seed=7)) == bin_p.stat().st_size
        rd = NumpyTgrnn02Reader(bin_p)
        s_a, s_b = rd.score_candidate("", "虎码 Rust", include_eos=True), rd.score_candidate("", "虎 码 Rust", include_eos=True)
        assert abs(s_a[0] - s_b[0]) < 1e-9 and abs(s_a[1] - s_b[1]) < 1e-9
        assert math.isfinite(s_a[0]) and math.isfinite(rd.score_candidate("上文", "虎码 Rust", include_eos=True)[0])
        bin_i8 = Path(td) / "test_v2_i8.tgrnn"
        assert write_tgrnn02_binary(bin_i8, cfg_i8, vocab_bytes, merges, make_synthetic_tgrnn02_weights(cfg_i8, seed=9)) == bin_i8.stat().st_size
        assert math.isfinite(NumpyTgrnn02Reader(bin_i8).score_candidate("", "虎码 Rust", include_eos=True)[0])
    print(f"[self-test] PASS in {(time.perf_counter() - t0)*1000:.1f} ms (TGRNN02 BPE + e8_l4 + QK-Norm verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export TGRNN02 Qwen3-BPE e8_l4 Stage-2 LM.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase", choices=["all", "vocab_init", "score_teacher", "distill_pretrain", "qat_soup_export"], default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--online-teacher", default="auto")
    ap.add_argument("--teacher", default="auto")
    ap.add_argument("--pretrain-rows", type=int, default=2_400_000)
    ap.add_argument("--pretrain-steps", type=int, default=8000)
    ap.add_argument("--qat-steps", type=int, default=2000)
    ap.add_argument("--teacher-batch-size", type=int, default=0)
    ap.add_argument("--ckpt-suffix", default="")
    ap.add_argument("--out-bin", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    wd, cfg = args.work_dir, Tgrnn02Config()
    load_hf_token_silently(wd / ".hf.env")
    tigress, zh_lm, en_lex = wd / "tigress.dict.yaml", wd / "zh_lm.tsv", wd / "en_lexicon.tsv"
    blocklist, hufu_txt = wd / "eval_decontam_blocklist.json.gz", wd / "hufu_50k_decontam.txt"

    init_pt = wd / "ckpt_tgrnn02" / "phase1_svd_init.pt"
    if args.phase in ("all", "vocab_init"):
        init_pt = compact_qwen3_bpe_and_svd_init(wd, cfg, tigress, zh_lm, en_lex, args.base_model)

    distill_specs = [
        (wd / "nbest" / "distill_multidomain_5g_2code_24k.jsonl.gz", 0.42), (wd / "nbest" / "distill_multidomain_3g_2code_8k.jsonl.gz", 0.13),
        (wd / "nbest" / "distill_hufu_5g_2code_20k.jsonl.gz", 0.25), (wd / "nbest" / "distill_hufu_5g_2code.jsonl.gz", 0.06),
        (wd / "nbest" / "distill_hufu_3g_2code.jsonl.gz", 0.07), (wd / "nbest" / "distill_hufu_3g_std.jsonl.gz", 0.07),
    ]
    teacher_cache = wd / "ckpt_tgrnn02" / "teacher_scores_14b.json.gz"
    if args.phase in ("all", "score_teacher"):
        teacher_cache = run_phase2_score_teacher_14b(wd, [p for p, _ in distill_specs], teacher_id=args.teacher, max_k=16, batch_size=args.teacher_batch_size)

    distilled_pt = wd / "ckpt_tgrnn02" / "phase3_distilled.pt"
    if args.phase in ("all", "distill_pretrain", "qat_soup_export"):
        import torch

        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        bpe_tok = ByteLevelBpeTokenizer(pl["vocab_bytes_list"], pl["compact_merges"], bos_id=BOS_ID, eos_id=EOS_ID)
        corpus_npy, sents_gz = build_or_load_pretrain_corpus(wd, bpe_tok, blocklist, hufu_txt if hufu_txt.exists() else None, target_rows=args.pretrain_rows)
        if args.phase in ("all", "distill_pretrain"):
            distilled_pt = run_phase3_online_distill(wd, init_pt, corpus_npy, cfg, base_model_id=args.online_teacher, steps=args.pretrain_steps)
        if args.phase in ("all", "qat_soup_export"):
            run_phase4_qat_soup_export(
                wd, init_pt, distilled_pt, corpus_npy, sents_gz, teacher_cache, distill_specs, tigress, zh_lm,
                resolve_chime_dev_paths(wd / "nbest"), args.out_bin or (wd / "tiger-qwen-bpe-8l.tgrnn"),
                args.out_report or (wd / "tgrnn02_qwen_bpe_report.json"), cfg, steps_per_parent=args.qat_steps,
                ckpt_suffix=args.ckpt_suffix, model_name="Tiger-Qwen-BPE-8L",
            )


__all__ = [
    "ASSISTANT_HONORIFIC_RE",
    "BOS_ID",
    "ByteLevelBpeTokenizer",
    "CODE_FENCE_RE",
    "EOS_ID",
    "FLAG_BPE_TOKENIZER",
    "FLAG_LAYER_INT4_G64",
    "FLAG_NO_LM_BIAS",
    "FLAG_QK_NORM",
    "FLAG_TIED_LM_HEAD",
    "GPT2_B2U",
    "HEADER_SIZE",
    "MAX_HIST_TOKENS",
    "NumpyTgrnn02Reader",
    "PAD_ID",
    "SENT_SPLIT_RE",
    "Tgrnn02Config",
    "URL_RE",
    "build_or_load_pretrain_corpus",
    "build_student_module",
    "compact_qwen3_bpe_and_svd_init",
    "is_cjk_cp",
    "is_contaminated",
    "load_decontam_blocklist",
    "main",
    "normalize_bpe_text",
    "open_maybe_gz",
    "parse_expected_alts",
    "qwen_piece_to_bytes",
    "resolve_chime_dev_paths",
    "run_phase2_score_teacher_14b",
    "run_phase3_online_distill",
    "run_phase4_qat_soup_export",
    "run_self_test",
    "stage2_max_cand_gap",
    "write_tgrnn02_binary",
]


if __name__ == "__main__":
    main()
