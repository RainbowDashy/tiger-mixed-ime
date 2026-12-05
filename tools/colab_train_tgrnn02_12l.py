#!/usr/bin/env python3
"""Colab A100 Trainer for `Tiger-Qwen-BPE-12L-768` (`TGRNN02`, ~76.0 MB `e8_l4`, ~112M params).

Scales Option 1 up to Chime-115M desktop capacity while reusing Phase 2's `Qwen/Qwen3-14B-Base`
lattice score cache (`/content/ckpt_tgrnn02/teacher_scores_14b.json.gz`) from the `8L` run:
  - Student Architecture (`TGRNN02` `e8_l4`):
      `vocab_size=32,768` merge-closed Qwen3 byte-level BPE (`~10,500` single CJK chars + `~22,000`
      multi-char Chinese compounds & mixed-EN subwords), `n_layers=12`, `d_model=768`, `n_heads=12`,
      `n_kv_heads=4` (`kv_rep=3`), `head_dim=64`, `d_ff=2304`, `max_seq_len=64`, per-head `QK-Norm`,
      Split-Half RoPE, tied `int8` embeddings + `Group-64 int4` affine blocks + `O(d_model)` `SNLM`.
  - Pretrained Initialization (`Phase 1`):
      Frequency-weighted SVD subspace projection (`2048 -> 768`) + stratified 12-layer extraction from
      `Qwen/Qwen3-1.7B-Base`.
  - Dense Online Token-Level KL Teacher (`Phase 3`):
      `Qwen/Qwen3-8B-Base` (`16.4 GB` BF16 on A100-40GB) supervising all `32,768` compact BPE logits
      online (`KL + CE + constant-anchor SNLM`).
  - Lattice Teacher & Two-Parent `SOUP` QAT (`Phase 4`):
      Reuses `/content/ckpt_tgrnn02/teacher_scores_14b.json.gz` (`Qwen/Qwen3-14B-Base` BF16 `Top-16`
      lattice scores) for `Parent-A` + `Parent-B` `e8_l4` STE QAT, selects the `chime_dev` `SOUP`
      winner, calibrates all 3 regime slots under unified `bos_first_tok_scale`, verifies `< 5e-4`
      pure-NumPy `TGRNN02` parity, and exports `tiger-qwen-bpe-12l.tgrnn`.

Local zero-GPU self-test (< 2s):
    uv run --with numpy python3 tools/colab_train_tgrnn02_12l.py --self-test
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import colab_train_tgrnn02_qwen_bpe as base  # noqa: E402

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]


def make_12l_config() -> base.Tgrnn02Config:
    return base.Tgrnn02Config(
        vocab_size=32768,
        d_model=768,
        n_layers=12,
        n_heads=12,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2304,
        max_seq_len=64,
        rope_theta=1000000.0,
        rms_eps=1e-6,
        top_k_rerank=24,
        bos_first_tok_scale=0.45,
    )


def compact_qwen3_32k_and_svd_init_12l(
    ckpt_dir: Path,
    cfg: base.Tgrnn02Config,
    tigress_dict_path: Path,
    zh_lm_path: Path,
    en_lexicon_path: Path | None = None,
    init_model_id: str = "Qwen/Qwen3-1.7B-Base",
) -> Path:
    """Compact Qwen3 151,936 BPE -> 32,768 merge-closed BPE & SVD-project `Qwen3-1.7B-Base` (2048 -> 768, 28L -> 12L)."""
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    init_pt = ckpt_dir / "phase1_svd_init_12l.pt"
    if init_pt.exists():
        print(f"[Phase 1 12L] Reusing existing SVD-init checkpoint: {init_pt}", flush=True)
        return init_pt

    t0 = time.perf_counter()
    assert shutil.disk_usage("/").free > 30 * 1024**3, "Insufficient free disk (<30 GB)"
    print(f"[Phase 1 12L] Pre-fetching {init_model_id} ...", flush=True)
    snapshot_download(repo_id=init_model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
    tok_json_path = Path(hf_hub_download(repo_id=init_model_id, filename="tokenizer.json"))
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
            if p not in selected_set and len(selected_pieces) < cfg.vocab_size - 3:
                selected_set.add(p)
                selected_pieces.append(p)

    for b in range(256):
        bp = base.GPT2_B2U[b]
        assert bp in hf_vocab, f"Missing base byte {b} in Qwen3 vocab"
        selected_set.add(bp)
        selected_pieces.append(bp)

    for ch in "，。！？、；：“”‘’（）《》【】—…·,.!?;:'\"()-_/0123456789 ":
        raw_b = ch.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # Top 11,000 single CJK characters for 32K vocab
    for ch, _ in sorted(char_weights.items(), key=lambda x: -x[1])[:11000]:
        raw_b = ch.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # High-cohesion Chinese words in `zh_lm.tsv`
    for _, w in sorted(word_weights, key=lambda x: -x[0]):
        if len(selected_pieces) >= cfg.vocab_size - 3:
            break
        raw_b = w.encode("utf-8")
        if raw_b in bytes_to_piece:
            add_with_closure(bytes_to_piece[raw_b])

    # Top 6,000 English words (bare + space-prefixed + lowercase)
    for ew in en_words[:6000]:
        if len(selected_pieces) >= cfg.vocab_size - 3:
            break
        for variant in (ew, " " + ew, ew.lower(), " " + ew.lower()):
            raw_b = variant.encode("utf-8")
            if raw_b in bytes_to_piece:
                add_with_closure(bytes_to_piece[raw_b])

    # Backfill in natural Qwen3 BPE merge-rank order
    for lp, rp in merge_pairs:
        if len(selected_pieces) >= cfg.vocab_size - 3:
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

    if len(selected_pieces) < cfg.vocab_size - 3:
        for piece, _ in sorted(hf_vocab.items(), key=lambda x: x[1]):
            if len(selected_pieces) >= cfg.vocab_size - 3:
                break
            if piece not in selected_set and base.qwen_piece_to_bytes(piece) is not None:
                add_with_closure(piece)

    selected_pieces = selected_pieces[: cfg.vocab_size - 3]
    assert len(selected_pieces) == cfg.vocab_size - 3

    vocab_bytes_list: list[bytes] = [b"<pad>", b"<bos>", b"<eos>"]
    piece_to_new_id: dict[str, int] = {}
    eot_id = hf_vocab.get("<|endoftext|>", 151643)
    qwen_ids_for_compact: list[int] = [eot_id, eot_id, eot_id]
    for piece in selected_pieces:
        nid = len(vocab_bytes_list)
        piece_to_new_id[piece] = nid
        raw_b = base.qwen_piece_to_bytes(piece)
        assert raw_b is not None
        vocab_bytes_list.append(raw_b)
        qwen_ids_for_compact.append(hf_vocab[piece])

    compact_merges_ranked: list[tuple[int, int, int, int]] = []
    for piece, nid in piece_to_new_id.items():
        if piece in piece_parents:
            lp, rp, rank = piece_parents[piece]
            if lp in piece_to_new_id and rp in piece_to_new_id:
                compact_merges_ranked.append((rank, piece_to_new_id[lp], piece_to_new_id[rp], nid))
    compact_merges_ranked.sort(key=lambda x: x[0])
    compact_merges = [(l, r, m) for (_, l, r, m) in compact_merges_ranked]

    bpe_tok = base.ByteLevelBpeTokenizer(vocab_bytes_list, compact_merges, bos_id=base.BOS_ID, eos_id=base.EOS_ID)
    probe_ids = bpe_tok.encode("我们在 macOS 上用 Rust 开发虎码输入法")
    print(
        f"[Phase 1 12L] Built compact BPE: V={len(vocab_bytes_list)}, merges={len(compact_merges)}, "
        f"single_cjk={len(bpe_tok.known_single_cjk)}, probe_len={len(probe_ids)} tokens",
        flush=True,
    )

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        init_model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="cpu",
    ).eval()
    sd = base_model.state_dict()
    qwen_emb_all = sd["model.embed_tokens.weight"].float()  # [151936, src_d]
    src_d = int(qwen_emb_all.shape[1])
    idx_tensor = torch.tensor(qwen_ids_for_compact, dtype=torch.long)
    emb_sub = qwen_emb_all[idx_tensor]  # [32768, src_d]

    svd_dev = "cuda" if torch.cuda.is_available() else "cpu"
    row_w = torch.linspace(2.0, 0.5, steps=cfg.vocab_size, dtype=torch.float32, device=svd_dev).unsqueeze(1)
    row_w[:3] = 1.5
    _, _, vh = torch.linalg.svd(emb_sub.to(svd_dev) * row_w, full_matrices=False)
    basis = vh[: cfg.d_model, :].T.cpu().contiguous()  # [src_d, d_model]
    del vh, row_w
    if svd_dev == "cuda":
        torch.cuda.empty_cache()

    tok_emb_init = (emb_sub @ basis).contiguous()
    tok_emb_init[base.PAD_ID].zero_()

    n_src_layers = int(base_model.config.num_hidden_layers)
    src_indices = [int(round(i * (n_src_layers - 1) / max(1, cfg.n_layers - 1))) for i in range(cfg.n_layers)]
    print(
        f"[Phase 1 12L] Projecting {init_model_id} (src_d={src_d}) layers {src_indices} -> "
        f"d_model={cfg.d_model}, d_ff={cfg.d_ff}",
        flush=True,
    )

    def proj_norm(w_src: torch.Tensor) -> torch.Tensor:
        return torch.ones(cfg.d_model, dtype=torch.float32) * float(w_src.float().mean().clamp(0.5, 2.0))

    scale_in = math.sqrt(float(src_d) / float(cfg.d_model))
    init_layers: list[dict[str, torch.Tensor]] = []
    for li in src_indices:
        p = f"model.layers.{li}"
        qw = sd[f"{p}.self_attn.q_proj.weight"].float()
        kw = sd[f"{p}.self_attn.k_proj.weight"].float()
        vw = sd[f"{p}.self_attn.v_proj.weight"].float()
        ow = sd[f"{p}.self_attn.o_proj.weight"].float()
        qnw = sd[f"{p}.self_attn.q_norm.weight"].float()
        knw = sd[f"{p}.self_attn.k_norm.weight"].float()
        gw = sd[f"{p}.mlp.gate_proj.weight"].float()
        uw = sd[f"{p}.mlp.up_proj.weight"].float()
        dw = sd[f"{p}.mlp.down_proj.weight"].float()

        src_hd = int(qnw.numel())
        src_n_heads = qw.shape[0] // src_hd
        src_n_kv = kw.shape[0] // src_hd
        src_kv_rep = src_n_heads // src_n_kv
        dst_kv_rep = cfg.n_heads // cfg.n_kv_heads

        # Select KV groups evenly and matching Q heads within each selected KV group so GQA alignment holds!
        kv_sel = [int(i * src_n_kv // cfg.n_kv_heads) for i in range(cfg.n_kv_heads)]
        q_sel: list[int] = []
        for kvi in kv_sel:
            for r in range(dst_kv_rep):
                q_sel.append(kvi * src_kv_rep + min(r, src_kv_rep - 1))

        hd_idx = torch.cat(
            [torch.arange(0, cfg.head_dim // 2), torch.arange(src_hd // 2, src_hd // 2 + cfg.head_dim // 2)]
        )
        q_heads = qw.view(src_n_heads, src_hd, src_d)[q_sel][:, hd_idx, :].reshape(cfg.q_dim, src_d)
        k_heads = kw.view(src_n_kv, src_hd, src_d)[kv_sel][:, hd_idx, :].reshape(cfg.kv_dim, src_d)
        v_heads = vw.view(src_n_kv, src_hd, src_d)[kv_sel][:, : cfg.head_dim, :].reshape(cfg.kv_dim, src_d)
        o_heads = ow.view(src_d, src_n_heads, src_hd)[:, q_sel, :][:, :, : cfg.head_dim].reshape(src_d, cfg.q_dim)

        ff_imp = gw.norm(dim=1) * uw.norm(dim=1) * dw.norm(dim=0)
        top_ff = torch.topk(ff_imp, k=cfg.d_ff, largest=True).indices.sort().values

        init_layers.append(
            {
                "attn_norm_w": proj_norm(sd[f"{p}.input_layernorm.weight"]),
                "w_q": ((q_heads @ basis) * scale_in).contiguous(),
                "w_k": ((k_heads @ basis) * scale_in).contiguous(),
                "w_v": ((v_heads @ basis) * scale_in).contiguous(),
                "q_norm_w": qnw[hd_idx].clone().contiguous(),
                "k_norm_w": knw[hd_idx].clone().contiguous(),
                "w_o": (basis.T @ o_heads).contiguous(),
                "ffn_norm_w": proj_norm(sd[f"{p}.post_attention_layernorm.weight"]),
                "w_gate": ((gw[top_ff] @ basis) * scale_in).contiguous(),
                "w_up": ((uw[top_ff] @ basis) * scale_in).contiguous(),
                "w_down": (basis.T @ dw[:, top_ff]).contiguous(),
            }
        )

    payload = {
        "cfg": cfg.__dict__,
        "vocab_bytes_list": vocab_bytes_list,
        "compact_merges": compact_merges,
        "qwen_ids_for_compact": qwen_ids_for_compact,
        "tok_emb": tok_emb_init,
        "layers": init_layers,
        "final_norm_w": proj_norm(sd["model.norm.weight"]),
        "snlm_w_z": torch.zeros(cfg.d_model, dtype=torch.float32),
        "snlm_b_z": float(math.log(cfg.vocab_size)),
    }
    torch.save(payload, init_pt)
    del base_model, sd
    gc.collect()
    print(f"[Phase 1 12L] Saved SVD-projected init -> {init_pt} in {time.perf_counter() - t0:.1f}s", flush=True)
    return init_pt


def build_fast_rust_bpe_encoder(vocab_bytes_list: list[bytes], compact_merges: list[tuple[int, int, int]]):
    """Build a native Rust `tokenizers.Tokenizer` for ~100x faster batch corpus encoding."""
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


def build_or_load_pretrain_corpus_32k(
    ckpt_dir: Path,
    bpe_tok: base.ByteLevelBpeTokenizer,
    vocab_bytes_list: list[bytes],
    compact_merges: list[tuple[int, int, int]],
    blocklist_gz: Path,
    hufu_decontam_txt: Path | None,
    target_rows: int = 2_000_000,
    pack_len: int = 64,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Build or reuse 32K-vocab packed BPE corpus in `ckpt_dir` (~15s fast repack from 8L corpus when present!)."""
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npy_path = ckpt_dir / f"bpe32k_corpus_{target_rows // 1000}k.npy"
    sents_gz = ckpt_dir / "clean_sents_2code_sample.txt.gz"
    if npy_path.exists() and sents_gz.exists():
        print(f"[Corpus 12L] Reusing packed 32K BPE corpus: {npy_path}", flush=True)
        return npy_path, sents_gz

    # Fast path: re-tokenize the already-decontaminated 8L packed corpus via Rust `tokenizers` in ~15s!
    ckpt_8l = ckpt_dir.parent / "ckpt_tgrnn02"
    npy_8l = ckpt_8l / f"bpe_corpus_{target_rows // 1000}k.npy"
    init_8l = ckpt_8l / "phase1_svd_init.pt"
    sents_8l = ckpt_8l / "clean_sents_2code_sample.txt.gz"
    if npy_8l.exists() and init_8l.exists() and sents_8l.exists():
        t0 = time.perf_counter()
        print(f"[Corpus 12L] Fast-repacking decontaminated 8L corpus {npy_8l} -> 32K BPE via Rust tokenizers ...", flush=True)
        pl8 = torch.load(init_8l, map_location="cpu", weights_only=False)
        vb8: list[bytes] = pl8["vocab_bytes_list"]
        src_arr = np.load(npy_8l, mmap_mode="r")
        n_rows = src_arr.shape[0]
        dst_arr = np.full((n_rows, pack_len), base.PAD_ID, dtype=np.uint16)
        rust_tok = build_fast_rust_bpe_encoder(vocab_bytes_list, compact_merges)

        chunk_sz = 16384
        out_idx = 0
        for off in range(0, n_rows, chunk_sz):
            sub = np.asarray(src_arr[off : off + chunk_sz])
            texts: list[str] = []
            for row in sub:
                raw_b = b"".join(vb8[int(tid)] for tid in row if int(tid) >= 3)
                texts.append(raw_b.decode("utf-8", errors="ignore"))
            encs = rust_tok.encode_batch(texts)
            for enc in encs:
                ids = enc.ids
                if 2 <= len(ids) <= pack_len - 2:
                    seq = [base.BOS_ID] + ids + [base.EOS_ID]
                    dst_arr[out_idx, : len(seq)] = seq
                    out_idx += 1
        dst_arr = dst_arr[:out_idx]
        np.save(npy_path, dst_arr)
        shutil.copyfile(sents_8l, sents_gz)
        del pl8
        gc.collect()
        print(f"[Corpus 12L] Repacked {out_idx:,} rows -> {npy_path} in {time.perf_counter()-t0:.1f}s!", flush=True)
        return npy_path, sents_gz

    shim_root = ckpt_dir.parent / "_12l_shim"
    shim_ckpt = shim_root / "ckpt_tgrnn02"
    shim_ckpt.mkdir(parents=True, exist_ok=True)
    built_npy, built_sents = base.build_or_load_pretrain_corpus(
        shim_root,
        bpe_tok,
        blocklist_gz,
        hufu_decontam_txt,
        target_rows=target_rows,
        pack_len=pack_len,
        seed=seed,
    )
    shutil.move(str(built_npy), str(npy_path))
    shutil.move(str(built_sents), str(sents_gz))
    shutil.rmtree(shim_root, ignore_errors=True)
    return npy_path, sents_gz


def run_phase3_online_distill_8b(
    ckpt_dir: Path,
    init_pt: Path,
    corpus_npy: Path,
    cfg: base.Tgrnn02Config,
    online_teacher_id: str = "Qwen/Qwen3-8B-Base",
    steps: int = 6000,
    batch_size: int = 128,
    lr_max: float = 9.0e-4,
    lr_min: float = 8.0e-5,
    kd_temp: float = 1.5,
) -> Path:
    """Online 32,768-vocab dense KL + CE + constant-anchor SNLM distillation from `Qwen/Qwen3-8B-Base` on A100."""
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    out_pt = ckpt_dir / "phase3_distilled_12l.pt"
    resume_pt = ckpt_dir / "phase3_resume_12l.pt"
    if out_pt.exists():
        print(f"[Phase 3 12L] Reusing distilled checkpoint: {out_pt}", flush=True)
        return out_pt

    print(f"[Phase 3 12L] Pre-fetching online KL teacher {online_teacher_id} ...", flush=True)
    snapshot_download(repo_id=online_teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

    payload = torch.load(init_pt, map_location="cpu", weights_only=False)
    student = base.build_student_module(payload, cfg).cuda()
    qwen_map = torch.tensor(payload["qwen_ids_for_compact"], dtype=torch.long, device="cuda")  # [32768]

    teacher = AutoModelForCausalLM.from_pretrained(
        online_teacher_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cuda",
    ).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Pre-slice teacher's 32,768 compact lm_head rows ([32768, 4096] = 268 MB BF16) and free full 152K lm_head!
    t_lm_sub = teacher.lm_head.weight.detach()[qwen_map].to(torch.bfloat16).contiguous()
    if not getattr(teacher.config, "tie_word_embeddings", False):
        teacher.lm_head = torch.nn.Identity()  # Reclaim ~1.24 GB VRAM from untied 152K lm_head!
        torch.cuda.empty_cache()

    data = np.load(corpus_npy, mmap_mode="r")
    N = data.shape[0]
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    c_z_anchor = float(math.log(cfg.vocab_size))
    if resume_pt.exists():
        r_ck = torch.load(resume_pt, map_location="cuda", weights_only=False)
        student.load_state_dict(r_ck["student"])
        optimizer.load_state_dict(r_ck["opt"])
        start_step = int(r_ck["step"])
        c_z_anchor = float(r_ck.get("c_z_anchor", c_z_anchor))
        print(f"[Phase 3 12L] Resumed from step {start_step}/{steps}", flush=True)

    # Quick 2-step preflight throughput probe
    t_probe = time.perf_counter()
    with torch.no_grad():
        s_probe = torch.from_numpy(np.asarray(data[:batch_size], dtype=np.int64)).cuda()
        _ = teacher.model(input_ids=qwen_map[s_probe[:, :-1]], attention_mask=(s_probe[:, :-1] != base.PAD_ID).long(), use_cache=False)
    torch.cuda.synchronize()
    print(
        f"[Phase 3 12L] Teacher={online_teacher_id} loaded cleanly | free_vram={torch.cuda.mem_get_info()[0]/1e9:.1f} GB "
        f"| warmup={time.perf_counter()-t_probe:.2f}s",
        flush=True,
    )

    rng = np.random.default_rng(142 + start_step)
    t0 = time.perf_counter()
    last_save = t0

    for step in range(start_step + 1, steps + 1):
        if step <= 300:
            lr = lr_max * (step / 300.0)
        else:
            prog = (step - 300) / max(1, steps - 300)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        b_idx = rng.integers(0, N, size=batch_size)
        seqs = torch.from_numpy(np.asarray(data[b_idx], dtype=np.int64)).cuda()
        inp = seqs[:, :-1]
        tgt = seqs[:, 1:]
        valid = tgt != base.PAD_ID

        with torch.no_grad():
            t_inp = qwen_map[inp]
            t_attn = (inp != base.PAD_ID).long()
            t_hid = teacher.model(input_ids=t_inp, attention_mask=t_attn, use_cache=False).last_hidden_state
            t_logits_sub = F.linear(t_hid, t_lm_sub)  # [B, 63, 32768] bf16

        hf, emb_w = student.forward_hidden(inp, qat=False, compute_dtype=torch.bfloat16)
        s_logits = F.linear(hf, emb_w.to(torch.bfloat16))

        valid_flat = valid.reshape(-1)
        s_valid = s_logits.reshape(-1, cfg.vocab_size)[valid_flat]
        t_valid = t_logits_sub.reshape(-1, cfg.vocab_size)[valid_flat]
        tgt_valid = tgt.reshape(-1)[valid_flat]
        hf_valid = hf.reshape(-1, cfg.d_model)[valid_flat].float()
        pred_z_valid = F.linear(hf_valid, student.snlm_w_z.unsqueeze(0)).squeeze(-1) + student.snlm_b_z

        M_tok = s_valid.shape[0]
        chunk = 1024
        ce_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        kl_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        mse_z_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        var_z_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        z_mean_acc = 0.0

        for off in range(0, M_tok, chunk):
            sl_s = s_valid[off : off + chunk].float()
            sl_t = t_valid[off : off + chunk].float()
            sl_y = tgt_valid[off : off + chunk]
            sl_pz = pred_z_valid[off : off + chunk]

            log_z = torch.logsumexp(sl_s, dim=-1)
            z_mean_acc += float(log_z.detach().sum().item())
            ce_sum = ce_sum + (log_z - sl_s.gather(1, sl_y.unsqueeze(1)).squeeze(1)).sum()

            log_p_s = (sl_s / kd_temp) - torch.logsumexp(sl_s / kd_temp, dim=-1, keepdim=True)
            log_p_t = (sl_t / kd_temp) - torch.logsumexp(sl_t / kd_temp, dim=-1, keepdim=True)
            p_t = log_p_t.exp()
            kl_sum = kl_sum + (p_t * (log_p_t - log_p_s)).sum() * (kd_temp * kd_temp)

            mse_z_sum = mse_z_sum + (sl_pz - log_z.detach()).pow(2).sum()
            var_z_sum = var_z_sum + (log_z - c_z_anchor).pow(2).sum()

        denom = float(max(1, M_tok))
        c_z_anchor = 0.99 * c_z_anchor + 0.01 * (z_mean_acc / denom)
        loss = (
            0.30 * (ce_sum / denom)
            + 0.70 * (kl_sum / denom)
            + 0.50 * (mse_z_sum / denom)
            + 0.04 * (var_z_sum / denom)
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        now = time.perf_counter()
        if step == 1 or step % 200 == 0 or step == steps:
            print(
                f"[Phase 3 12L] step {step:5d}/{steps} | ce={float(ce_sum/denom):.3f} kl={float(kl_sum/denom):.3f} "
                f"z_mse={float(mse_z_sum/denom):.4f} c_z={c_z_anchor:.2f} lr={lr:.2e} | {(now-t0)/60:.1f}m",
                flush=True,
            )
        if now - last_save >= 120.0:
            torch.save(
                {"student": student.state_dict(), "opt": optimizer.state_dict(), "step": step, "c_z_anchor": c_z_anchor},
                resume_pt,
            )
            last_save = now

    torch.save({"student": student.state_dict(), "c_z_anchor": c_z_anchor}, out_pt)
    if resume_pt.exists():
        resume_pt.unlink()
    del teacher, t_lm_sub, student, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return out_pt


def run_self_test() -> None:
    import tempfile

    t0 = time.perf_counter()
    cfg12 = make_12l_config()
    assert cfg12.vocab_size == 32768
    assert cfg12.n_layers == 12
    assert cfg12.d_model == 768
    assert cfg12.n_heads == 12 and cfg12.n_kv_heads == 4 and cfg12.head_dim == 64
    assert cfg12.q_dim == 768 and cfg12.kv_dim == 256 and cfg12.d_ff == 2304
    assert cfg12.d_model % 64 == 0 and cfg12.q_dim % 64 == 0 and cfg12.d_ff % 64 == 0

    if np is None:
        print(f"[self-test 12L] PASS (config verified in {(time.perf_counter()-t0)*1000:.1f} ms; numpy not installed)")
        return

    # Synthetic 12-head / 4-KV (`kv_rep=3`) Group-64 `TGRNN02` round-trip check
    vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
    merges: list[tuple[int, int, int]] = []
    rng = np.random.default_rng(12)
    mini = base.Tgrnn02Config(
        vocab_size=len(vocab_bytes),
        d_model=192,
        n_layers=3,
        n_heads=6,
        n_kv_heads=2,  # exercises exact kv_rep = 3 GQA ratio!
        head_dim=64,
        d_ff=384,
        max_seq_len=32,
        bos_first_tok_scale=0.45,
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
        bin_p = Path(td) / "test_12l_gqa3.tgrnn"
        nbytes = base.write_tgrnn02_binary(bin_p, mini, vocab_bytes, merges, weights)
        assert nbytes == bin_p.stat().st_size
        rd = base.NumpyTgrnn02Reader(bin_p)
        s = rd.score_candidate("上文", "虎码 Rust", include_eos=True)
        assert math.isfinite(s[0]) and math.isfinite(s[1])

    print(f"[self-test 12L] PASS in {(time.perf_counter()-t0)*1000:.1f} ms (kv_rep=3 + Group-64 e8_l4 verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export Tiger-Qwen-BPE-12L-768 (TGRNN02, ~76 MB e8_l4).")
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

    wd = args.work_dir
    ckpt_12l = wd / "ckpt_tgrnn02_12l"
    cfg = make_12l_config()

    tigress = wd / "tigress.dict.yaml"
    zh_lm = wd / "zh_lm.tsv"
    en_lex = wd / "en_lexicon.tsv"
    blocklist = wd / "eval_decontam_blocklist.json.gz"
    hufu_txt = wd / "hufu_50k_decontam.txt"

    init_pt = ckpt_12l / "phase1_svd_init_12l.pt"
    if args.phase in ("all", "vocab_init"):
        init_pt = compact_qwen3_32k_and_svd_init_12l(ckpt_12l, cfg, tigress, zh_lm, en_lex, args.init_model)

    distill_files = [
        wd / "nbest" / "distill_hufu_5g_2code_20k.jsonl.gz",
        wd / "nbest" / "distill_hufu_5g_2code.jsonl.gz",
        wd / "nbest" / "distill_hufu_3g_2code.jsonl.gz",
        wd / "nbest" / "distill_hufu_3g_std.jsonl.gz",
    ]
    # Reuse `/content/ckpt_tgrnn02/teacher_scores_14b.json.gz` from the 8L run!
    teacher_cache = wd / "ckpt_tgrnn02" / "teacher_scores_14b.json.gz"
    if args.phase in ("all", "score_teacher") and not teacher_cache.exists():
        teacher_cache = base.run_phase2_score_teacher_14b(wd, distill_files, teacher_id=args.lattice_teacher, max_k=16)
    elif args.phase == "score_teacher":
        print(f"[Phase 2 12L] Reusing existing 14B teacher cache: {teacher_cache}", flush=True)

    distilled_pt = ckpt_12l / "phase3_distilled_12l.pt"
    if args.phase in ("all", "distill_pretrain", "qat_soup_export"):
        import torch

        pl = torch.load(init_pt, map_location="cpu", weights_only=False)
        bpe_tok = base.ByteLevelBpeTokenizer(
            pl["vocab_bytes_list"], pl["compact_merges"], bos_id=base.BOS_ID, eos_id=base.EOS_ID
        )
        corpus_npy, sents_gz = build_or_load_pretrain_corpus_32k(
            ckpt_12l,
            bpe_tok,
            pl["vocab_bytes_list"],
            pl["compact_merges"],
            blocklist,
            hufu_txt if hufu_txt.exists() else None,
            target_rows=args.pretrain_rows,
        )
        if args.phase in ("all", "distill_pretrain"):
            distilled_pt = run_phase3_online_distill_8b(
                ckpt_12l,
                init_pt,
                corpus_npy,
                cfg,
                online_teacher_id=args.online_teacher,
                steps=args.pretrain_steps,
            )
        if args.phase in ("all", "qat_soup_export"):
            dev_paths = {
                "3g_std": wd / "nbest" / "chime_dev_3g_std_v2.jsonl.gz",
                "5g_std": wd / "nbest" / "chime_dev_trie35m_std_v2.jsonl.gz",
                "5g_2code": wd / "nbest" / "chime_dev_trie35m_2code_v2.jsonl.gz",
            }
            out_bin = wd / "tiger-qwen-bpe-12l.tgrnn"
            out_rep = wd / "tgrnn02_qwen_bpe_12l_report.json"
            base.run_phase4_qat_soup_export(
                wd,
                init_pt,
                distilled_pt,
                corpus_npy,
                sents_gz,
                teacher_cache,
                [
                    (wd / "nbest" / "distill_hufu_5g_2code_20k.jsonl.gz", 0.50),
                    (wd / "nbest" / "distill_hufu_5g_2code.jsonl.gz", 0.20),
                    (wd / "nbest" / "distill_hufu_3g_2code.jsonl.gz", 0.15),
                    (wd / "nbest" / "distill_hufu_3g_std.jsonl.gz", 0.15),
                ],
                tigress,
                zh_lm,
                dev_paths,
                out_bin,
                out_rep,
                cfg,
                steps_per_parent=args.qat_steps,
            )
            # Patch model name in report JSON to reflect 12L-768
            rep = json.loads(out_rep.read_text(encoding="utf-8"))
            rep["model"] = "Tiger-Qwen-BPE-12L-768"
            rep["init_model"] = args.init_model
            rep["online_teacher"] = args.online_teacher
            out_rep.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
