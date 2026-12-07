#!/usr/bin/env python3
"""Colab GPU trainer for `Tiger-Qwen-BPE-12L-768` (`TGRNN02` ~77.43 MB `e8_l4`)."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse, json, math, sys, tempfile, time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import load_hf_token_silently  # noqa: E402
from tgrnn02_common import (  # noqa: E402
    NumpyTgrnn02Reader, Tgrnn02Config, build_or_load_bpe_corpus, compact_qwen3_bpe_and_init,
    make_synthetic_tgrnn02_weights, np, resolve_chime_dev_paths, run_online_kl_distill,
    run_snlm_qat_soup_export, score_nbest_with_teacher, write_tgrnn02_binary,
)


def make_12l_config() -> Tgrnn02Config:
    return Tgrnn02Config(
        vocab_size=32768, d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, head_dim=64,
        d_ff=2304, max_seq_len=64, rope_theta=1000000.0, rms_eps=1e-6, top_k_rerank=24, bos_first_tok_scale=0.45,
    )


def run_self_test() -> None:
    t0 = time.perf_counter()
    cfg12 = make_12l_config()
    assert cfg12.vocab_size == 32768 and cfg12.n_layers == 12 and cfg12.d_model == 768
    assert cfg12.n_heads == 12 and cfg12.n_kv_heads == 4 and cfg12.head_dim == 64
    assert cfg12.q_dim == 768 and cfg12.kv_dim == 256 and cfg12.d_ff == 2304
    assert cfg12.d_model % 64 == 0 and cfg12.q_dim % 64 == 0 and cfg12.d_ff % 64 == 0

    if np is None:
        print(f"[self-test 12L] PASS (config verified in {(time.perf_counter() - t0)*1000:.1f} ms)")
        return

    vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    mini = Tgrnn02Config(vocab_size=len(vocab_bytes), d_model=192, n_layers=3, n_heads=6, n_kv_heads=2, head_dim=64, d_ff=384, max_seq_len=32, bos_first_tok_scale=0.45)
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_12l_gqa3.tgrnn"
        assert write_tgrnn02_binary(bin_p, mini, vocab_bytes, [], make_synthetic_tgrnn02_weights(mini, seed=12)) == bin_p.stat().st_size
        s = NumpyTgrnn02Reader(bin_p).score_candidate("上文", "虎码 Rust", include_eos=True)
        assert math.isfinite(s[0]) and math.isfinite(s[1])
    print(f"[self-test 12L] PASS in {(time.perf_counter() - t0)*1000:.1f} ms (kv_rep=3 + Group-64 e8_l4 verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export Tiger-Qwen-BPE-12L-768 (TGRNN02, ~77.43 MB e8_l4).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase", choices=["all", "vocab_init", "score_teacher", "distill_pretrain", "qat_soup_export"], default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("/content"))
    ap.add_argument("--init-model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--online-teacher", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--lattice-teacher", default="auto")
    ap.add_argument("--pretrain-rows", type=int, default=2_000_000)
    ap.add_argument("--pretrain-steps", type=int, default=6000)
    ap.add_argument("--qat-steps", type=int, default=2000)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    wd, ckpt_12l, cfg = args.work_dir, args.work_dir / "ckpt_tgrnn02_12l", make_12l_config()
    load_hf_token_silently(wd / ".hf.env")
    tigress, zh_lm, en_lex = wd / "tigress.dict.yaml", wd / "zh_lm.tsv", wd / "en_lexicon.tsv"
    blocklist, hufu_txt = wd / "eval_decontam_blocklist.json.gz", wd / "hufu_50k_decontam.txt"

    init_pt = ckpt_12l / "phase1_svd_init_12l.pt"
    if args.phase in ("all", "vocab_init"):
        init_pt = compact_qwen3_bpe_and_init(init_pt, cfg, tigress, zh_lm, en_lexicon_path=en_lex, base_model_id=args.init_model, top_cjk_chars=11000, top_en_words=6000, svd_project=True, gqa_group_align=True)

    distill_specs = [
        (wd / "nbest" / "distill_hufu_5g_2code_20k.jsonl.gz", 0.50), (wd / "nbest" / "distill_hufu_5g_2code.jsonl.gz", 0.20),
        (wd / "nbest" / "distill_hufu_3g_2code.jsonl.gz", 0.15), (wd / "nbest" / "distill_hufu_3g_std.jsonl.gz", 0.15),
    ]
    teacher_cache = wd / "ckpt_tgrnn02" / "teacher_scores_14b.json.gz"
    if args.phase in ("all", "score_teacher") and not teacher_cache.exists():
        teacher_cache = score_nbest_with_teacher(teacher_cache, [p for p, _ in distill_specs], teacher_id=args.lattice_teacher, max_k=16)

    distilled_pt = ckpt_12l / "phase3_distilled_12l.pt"
    if args.phase in ("all", "distill_pretrain", "qat_soup_export"):
        import torch

        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        corpus_npy, sents_gz = build_or_load_bpe_corpus(ckpt_12l, pl["vocab_bytes_list"], pl["compact_merges"], blocklist, hufu_txt if hufu_txt.exists() else None, target_rows=args.pretrain_rows, corpus_prefix="bpe32k_corpus", repack_from_ckpt=wd / "ckpt_tgrnn02")
        if args.phase in ("all", "distill_pretrain"):
            distilled_pt = run_online_kl_distill(distilled_pt, ckpt_12l / "phase3_resume_12l.pt", pl, pl["qwen_ids_for_compact"], corpus_npy, cfg, online_teacher_id=args.online_teacher, steps=args.pretrain_steps, batch_size=128, lr_max=9.0e-4, lr_min=8.0e-5, tag="Phase 3 12L")
        if args.phase in ("all", "qat_soup_export"):
            out_rep = wd / "tgrnn02_qwen_bpe_12l_report.json"
            run_snlm_qat_soup_export(wd, init_pt, distilled_pt, corpus_npy, sents_gz, teacher_cache, distill_specs, tigress, zh_lm, resolve_chime_dev_paths(wd / "nbest"), wd / "tiger-qwen-bpe-12l.tgrnn", out_rep, cfg, steps_per_parent=args.qat_steps, model_name="Tiger-Qwen-BPE-12L-768")
            rep = {**json.loads(out_rep.read_text(encoding="utf-8")), "init_model": args.init_model, "online_teacher": args.online_teacher}
            out_rep.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
