#!/usr/bin/env python3
"""Colab TPU v6e-1 pure-JAX trainer, STE int8 QAT distiller, and `TGRNN01` exporter for `Tiger-Micro-6L`."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse, gc, gzip, json, math, shutil, sys, tarfile, tempfile, time
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import load_hf_token_silently, open_maybe_gz  # noqa: E402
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
    load_nbest_rows,
    make_micro_6l_config,
    pack_distill_regime_arrays,
    patch_tgrnn01_calibration,
    run_tgrnn01_base_self_test,
    synthesize_tiger_confusion_arrays,
    write_tgrnn01_from_arrays,
)

_LAYER_WEIGHT_KEYS = ("attn_norm_w", "w_q", "w_k", "w_v", "w_o", "ffn_norm_w", "w_gate", "w_up", "w_down")
_TOP_WEIGHT_KEYS = ("tok_emb", "final_norm_w", "lm_head", "lm_bias", "snlm_w_z", "snlm_b_z")


def _load_safetensor_shard_bf16(shard_path: Path):
    import jax.numpy as jnp  # type: ignore[import-not-found]

    try:
        from safetensors.torch import load_file as torch_load_file  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        sd = torch_load_file(str(shard_path), device="cpu")
        return {k: (t.contiguous() if t.dtype == torch.bfloat16 else t.contiguous().to(torch.bfloat16)).view(torch.uint16).numpy().view(jnp.bfloat16) for k, t in sd.items()}
    except ImportError:
        from safetensors.flax import load_file as flax_load_file  # type: ignore[import-not-found]

        return flax_load_file(str(shard_path))


def load_qwen3_jax_params(local_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    cfg_raw = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    rope_theta = float(cfg_raw.get("rope_theta") or (cfg_raw.get("rope_parameters") or {}).get("rope_theta") or 1_000_000.0)
    qcfg = {
        "model_type": cfg_raw.get("model_type", "qwen3"), "vocab_size": int(cfg_raw["vocab_size"]),
        "hidden_size": int(cfg_raw["hidden_size"]), "num_hidden_layers": int(cfg_raw["num_hidden_layers"]),
        "num_attention_heads": int(cfg_raw["num_attention_heads"]), "num_key_value_heads": int(cfg_raw["num_key_value_heads"]),
        "head_dim": int(cfg_raw.get("head_dim", int(cfg_raw["hidden_size"]) // int(cfg_raw["num_attention_heads"]))),
        "intermediate_size": int(cfg_raw["intermediate_size"]), "rms_norm_eps": float(cfg_raw.get("rms_norm_eps", 1e-6)),
        "rope_theta": rope_theta, "tie_word_embeddings": bool(cfg_raw.get("tie_word_embeddings", False)),
    }
    assert qcfg["model_type"] == "qwen3", f"Expected qwen3 model_type, got {qcfg['model_type']}"

    index_path = local_dir / "model.safetensors.index.json"
    shard_files = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values())) if index_path.exists() else ["model.safetensors"]
    n_layers = qcfg["num_hidden_layers"]
    layer_keys = (
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
        "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    )
    per_layer: dict[str, list[Any]] = {k: [None] * n_layers for k in layer_keys}
    embed_w = norm_w = lm_head_w = None

    t0 = time.perf_counter()
    for sf in shard_files:
        shard = _load_safetensor_shard_bf16(local_dir / sf)
        for name, arr in shard.items():
            arr_np = np.asarray(arr, dtype=jnp.bfloat16)
            if name == "model.embed_tokens.weight":
                embed_w = arr_np
            elif name == "model.norm.weight":
                norm_w = arr_np
            elif name == "lm_head.weight":
                lm_head_w = arr_np
            elif name.startswith("model.layers."):
                rest = name[len("model.layers.") :]
                dot = rest.find(".")
                l_idx, sub = int(rest[:dot]), rest[dot + 1 :]
                if sub in per_layer:
                    per_layer[sub][l_idx] = arr_np
        del shard
        gc.collect()

    assert embed_w is not None and norm_w is not None
    if lm_head_w is None:
        assert qcfg["tie_word_embeddings"], "Missing lm_head.weight when tie_word_embeddings=False"
        lm_head_w = embed_w

    tpu_dev = jax.devices()[0]
    stacked_layers = {}
    for k, lst in per_layer.items():
        assert all(x is not None for x in lst), f"Missing layer weights for {k}"
        stacked_layers[k] = jax.device_put(jnp.asarray(np.stack(lst, axis=0), dtype=jnp.bfloat16), tpu_dev)
        per_layer[k] = []
        gc.collect()

    params = {
        "embed_tokens": jax.device_put(jnp.asarray(embed_w, dtype=jnp.bfloat16), tpu_dev),
        "norm": jax.device_put(jnp.asarray(norm_w, dtype=jnp.bfloat16), tpu_dev),
        "lm_head": jax.device_put(jnp.asarray(lm_head_w, dtype=jnp.bfloat16), tpu_dev),
        "layers": stacked_layers,
    }
    del embed_w, norm_w, lm_head_w
    gc.collect()
    print(f"[Phase 1] Loaded {n_layers}L Qwen3 onto {tpu_dev} in {time.perf_counter()-t0:.1f}s", flush=True)
    return params, qcfg


def make_qwen3_static_scorer(qcfg: dict[str, Any], seq_len: int, num_lm_chunks: int = 4):
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    if num_lm_chunks < 1:
        raise ValueError(f"num_lm_chunks must be >= 1, got {num_lm_chunks}")
    n_q, n_kv, hd = qcfg["num_attention_heads"], qcfg["num_key_value_heads"], qcfg["head_dim"]
    kv_group, eps, inv_sqrt_hd, half = n_q // n_kv, qcfg["rms_norm_eps"], 1.0 / math.sqrt(float(hd)), hd // 2
    inv_freq = 1.0 / (qcfg["rope_theta"] ** (jnp.arange(0, hd, 2, dtype=jnp.float32) / float(hd)))
    angles = jnp.arange(seq_len, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    rope_cos, rope_sin = jnp.cos(angles)[None, :, None, :], jnp.sin(angles)[None, :, None, :]
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[None, None, None, :, :]

    def rms_norm(x: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
        xf = x.astype(jnp.float32)
        return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(jnp.bfloat16) * w

    def apply_rope(x: jnp.ndarray) -> jnp.ndarray:
        xf = x.astype(jnp.float32)
        return jnp.concatenate([xf[..., :half] * rope_cos - xf[..., half:] * rope_sin, xf[..., half:] * rope_cos + xf[..., :half] * rope_sin], axis=-1).astype(jnp.bfloat16)

    @jax.jit
    def score_tokens(params: dict[str, Any], input_ids: jnp.ndarray) -> jnp.ndarray:
        b, t_len = input_ids.shape
        if b < 1 or t_len < 2:
            raise ValueError(f"Expected static input_ids shape (B>=1, T>=2), got {(b, t_len)}")
        bf_dot = lambda a, w: jnp.dot(a, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

        def layer_step(carry_x: jnp.ndarray, lw: dict[str, jnp.ndarray]):
            h = rms_norm(carry_x, lw["input_layernorm.weight"])
            q = apply_rope(rms_norm(bf_dot(h, lw["self_attn.q_proj.weight"]).reshape(b, t_len, n_q, hd), lw["self_attn.q_norm.weight"]))
            k = apply_rope(rms_norm(bf_dot(h, lw["self_attn.k_proj.weight"]).reshape(b, t_len, n_kv, hd), lw["self_attn.k_norm.weight"]))
            v = bf_dot(h, lw["self_attn.v_proj.weight"]).reshape(b, t_len, n_kv, hd)
            q_g, k_t, v_t = q.transpose(0, 2, 1, 3).reshape(b, n_kv, kv_group, t_len, hd), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
            probs = jax.nn.softmax(jnp.where(causal_mask, jnp.einsum("bngtd,bnsd->bngts", q_g, k_t, preferred_element_type=jnp.float32) * inv_sqrt_hd, jnp.float32(-1e9)), axis=-1).astype(jnp.bfloat16)
            attn_out = jnp.einsum("bngts,bnsd->bngtd", probs, v_t, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(b, n_q, t_len, hd).transpose(0, 2, 1, 3).reshape(b, t_len, n_q * hd)
            carry_x = carry_x + bf_dot(attn_out, lw["self_attn.o_proj.weight"])
            h2 = rms_norm(carry_x, lw["post_attention_layernorm.weight"])
            gate = jax.nn.silu(jnp.dot(h2, lw["mlp.gate_proj.weight"].T, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
            return carry_x + bf_dot(gate * bf_dot(h2, lw["mlp.up_proj.weight"]), lw["mlp.down_proj.weight"]), None

        x, _ = jax.lax.scan(layer_step, params["embed_tokens"][input_ids], params["layers"])
        h_norm = rms_norm(x, params["norm"])[:, :-1, :]
        tgts = input_ids[:, 1:]
        rem = b % num_lm_chunks
        if rem != 0:
            pad_b = num_lm_chunks - rem
            h_norm = jnp.pad(h_norm, ((0, pad_b), (0, 0), (0, 0)))
            tgts = jnp.pad(tgts, ((0, pad_b), (0, 0)))
        b_pad = h_norm.shape[0]
        chunk_b = b_pad // num_lm_chunks
        h_chunks = h_norm.reshape(num_lm_chunks, chunk_b * (t_len - 1), qcfg["hidden_size"])
        t_chunks = tgts.reshape(num_lm_chunks, chunk_b * (t_len - 1))
        lm_w_t = params["lm_head"].T

        def lm_chunk_step(_, pair):
            logits = jnp.dot(pair[0], lm_w_t, preferred_element_type=jnp.float32)
            return None, jnp.take_along_axis(logits, pair[1][:, None], axis=-1).squeeze(-1) - jax.scipy.special.logsumexp(logits, axis=-1)

        _, lp_chunks = jax.lax.scan(lm_chunk_step, None, (h_chunks, t_chunks))
        return lp_chunks.reshape(b_pad, t_len - 1)[:b]

    return score_tokens


def run_phase1_score_teacher_tpu(
    distill_paths: Sequence[str | Path], out_cache_path: str | Path, teacher_id: str = "Qwen/Qwen3-8B-Base",
    left_anchor: str = "。，", closure_token: str = "。", batch_size: int = 64, chunk_items: int = 8000,
    max_k_distill: int = 8, probe_only: bool = False,
) -> dict[str, list[float]]:
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    out_p = Path(out_cache_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    queries, total_rows = collect_distill_queries(distill_paths, left_anchor=left_anchor, max_k_distill=max_k_distill)
    print(f"[Phase 1] Total distill rows={total_rows} (top-{max_k_distill}) -> {len(queries)} unique queries", flush=True)

    scores: dict[str, list[float]] = {}
    if out_p.exists():
        try:
            with open_maybe_gz(out_p, "rt") as f:
                cached = json.load(f)
            scores = cached["scores"] if isinstance(cached, dict) and "scores" in cached else cached
            print(f"[Phase 1] Resumed {len(scores)} cached scores from {out_p}", flush=True)
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            print(f"[Phase 1] Warning: failed to resume cache ({exc}), starting fresh", flush=True)

    missing = [k for k in queries if k not in scores]
    if not missing and not probe_only:
        return scores

    devs = jax.devices()
    hbm_limit_gb = ((devs[0].memory_stats() or {}).get("bytes_limit", 0)) / (1024**3)
    assert shutil.disk_usage("/").free / (1024**3) > 25.0, "Low root disk (<25 GB free)"
    if teacher_id == "auto":
        teacher_id = "Qwen/Qwen3-14B-Base" if hbm_limit_gb >= 30.8 else "Qwen/Qwen3-8B-Base"
    print(f"[Phase 1] TPU={devs[0]} HBM={hbm_limit_gb:.2f} GiB teacher={teacher_id}", flush=True)

    local_dir = Path(snapshot_download(repo_id=teacher_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"]))
    tok = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    encode_plain = lambda text: list(tok.encode(text, add_special_tokens=False)) if text else []

    def encode_prefix(text: str) -> list[int]:
        plain, bos = encode_plain(text), tok.bos_token_id
        if bos is not None:
            with_sp = list(tok.encode(text, add_special_tokens=True))
            if with_sp and with_sp[0] == int(bos) and (not plain or plain[0] != int(bos)):
                return [int(bos)] + plain
            if not plain:
                return [int(bos)]
        return plain

    closure_ids = encode_plain(closure_token)
    assert closure_ids
    qwen_params, qcfg = load_qwen3_jax_params(local_dir)
    scorer_t32, scorer_t64 = make_qwen3_static_scorer(qcfg, seq_len=32), make_qwen3_static_scorer(qcfg, seq_len=64)

    static_bs = max(4, ((max(1, batch_size) + 3) // 4) * 4)

    def run_static_bucket(q_params: dict[str, Any], items: list[tuple[str, list[int], int, int, int, bool]], bucket_t: int, scorer_fn) -> dict[str, list[float]]:
        out_map: dict[str, list[float]] = {}
        for i in range(0, len(items), static_bs):
            sub = items[i : i + static_bs]
            arr = np.full((static_bs, bucket_t), pad_id, dtype=np.int32)
            for r, (_, seq, _, _, _, _) in enumerate(sub):
                arr[r, : min(len(seq), bucket_t)] = seq[:bucket_t]
            lps = np.asarray(jax.device_get(scorer_fn(q_params, jnp.asarray(arr))))[: len(sub)]
            for r, (k, _, p_len, c_len, e_len, need_eos) in enumerate(sub):
                row_lp, c_start, c_end = lps[r], p_len - 1, min(p_len - 1 + c_len, bucket_t - 1)
                cand_ll = float(np.sum(row_lp[c_start:c_end])) if c_end > c_start else 0.0
                e_start, e_end = p_len + c_len - 1, min(p_len + c_len - 1 + e_len, bucket_t - 1)
                eos_lp = float(np.sum(row_lp[e_start:e_end])) if (need_eos and e_end > e_start) else 0.0
                out_map[k] = [cand_ll, eos_lp]
        return out_map

    parity_pairs = [("锁粒度过粗会导致并发下降", "钻粒度过粗会导致并发下降"), ("桌上的水杯是谁留下的", "桌上的水杯是边留下的"), ("今天天气真不错", "今天甜气真不措"), ("早上起来先喝一杯温水", "早上起来先喝一杯沿水")]
    p_base = encode_prefix(left_anchor)
    parity_items = [(tag, p_base + (c_ids := encode_plain(txt)) + closure_ids, len(p_base), len(c_ids), len(closure_ids), True) for idx_p, (good, bad) in enumerate(parity_pairs) for tag, txt in ((f"p{idx_p}_g", good), (f"p{idx_p}_b", bad))]
    jax_parity = run_static_bucket(qwen_params, parity_items, 32, scorer_t32)

    hf_model = AutoModelForCausalLM.from_pretrained(str(local_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    hf_scores: dict[str, list[float]] = {}
    with torch.inference_mode():
        for tag, seq, p_len, c_len, e_len, _ in parity_items:
            inp = torch.tensor([seq], dtype=torch.long)
            logits = hf_model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            tok_lp = (logits - torch.logsumexp(logits, dim=-1, keepdim=True)).gather(1, inp[0, 1:][:, None]).squeeze(1).tolist()
            hf_scores[tag] = [float(sum(tok_lp[p_len - 1 : p_len - 1 + c_len])), float(sum(tok_lp[p_len + c_len - 1 : p_len + c_len - 1 + e_len]))]
    del hf_model
    gc.collect()

    max_parity_diff = max_per_tok_diff = 0.0
    for idx_p, (good, bad) in enumerate(parity_pairs):
        kg, kb = f"p{idx_p}_g", f"p{idx_p}_b"
        dg, db = abs(jax_parity[kg][0] - hf_scores[kg][0]), abs(jax_parity[kb][0] - hf_scores[kb][0])
        max_per_tok_diff = max(max_per_tok_diff, dg / max(1, len(encode_plain(good))), db / max(1, len(encode_plain(bad))))
        max_parity_diff = max(max_parity_diff, dg, db, abs(jax_parity[kg][1] - hf_scores[kg][1]), abs(jax_parity[kb][1] - hf_scores[kb][1]))
        assert jax_parity[kg][0] + 0.5 * jax_parity[kg][1] > jax_parity[kb][0] + 0.5 * jax_parity[kb][1]
    assert max_parity_diff < 0.50 and max_per_tok_diff < 0.05, f"Qwen3 JAX vs HF parity FAILED: {max_parity_diff:.4f}"

    prefix_cache: dict[str, list[int]] = {}
    bucket_32, bucket_64 = [], []
    for k in missing:
        ctx_prefix, ctext, need_eos = queries[k]
        p_ids = prefix_cache.setdefault(ctx_prefix, encode_prefix(ctx_prefix))
        c_ids, e_ids = encode_plain(ctext), (closure_ids if need_eos else [])
        seq = p_ids + c_ids + e_ids
        if len(seq) > 64:
            overflow = len(seq) - 64
            p_ids, seq = (p_ids[overflow:], p_ids[overflow:] + c_ids + e_ids) if len(p_ids) > overflow + 1 else (p_ids, seq[:64])
        (bucket_32 if len(seq) <= 32 else bucket_64).append((k, seq, len(p_ids), len(c_ids), len(e_ids), need_eos))

    if bucket_64:
        _ = run_static_bucket(qwen_params, bucket_64[:batch_size], 64, scorer_t64)
    if bucket_32:
        t0 = time.perf_counter()
        s32 = run_static_bucket(qwen_params, bucket_32[:batch_size], 32, scorer_t32)
        assert all(math.isfinite(v[0]) and math.isfinite(v[1]) for v in s32.values())
        print(f"[Pre-Flight] T=32 probe {len(s32)} seqs in {time.perf_counter()-t0:.3f}s", flush=True)

    if not probe_only:
        t_all, done_total = time.perf_counter(), 0
        for b_label, items, b_t, fn in (("T=32", bucket_32, 32, scorer_t32), ("T=64", bucket_64, 64, scorer_t64)):
            for start in range(0, len(items), chunk_items):
                chunk = items[start : start + chunk_items]
                scores.update(run_static_bucket(qwen_params, chunk, b_t, fn))
                done_total += len(chunk)
                tmp = out_p.with_suffix(out_p.suffix + ".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as f:
                    json.dump({"teacher": teacher_id, "parity_max_abs_diff": max_parity_diff, "scores": scores}, f, ensure_ascii=False)
                os.replace(tmp, out_p)
                print(f"[Phase 1] [{b_label}] Checkpointed {done_total}/{len(missing)} ({done_total / max(1e-6, time.perf_counter() - t_all):.1f} seq/s)", flush=True)

    del qwen_params, scorer_t32, scorer_t64
    gc.collect()
    jax.clear_caches()
    return scores


def init_tiger_micro_jax_params(cfg: TigerMicroConfig, seed: int = 42) -> dict[str, Any]:
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    key, d, hd = jax.random.PRNGKey(seed), cfg.d_model, cfg.head_dim
    q_dim, kv_dim, res_std = cfg.n_heads * hd, cfg.n_kv_heads * hd, 0.02 / math.sqrt(2.0 * cfg.n_layers)

    def next_norm(shape: tuple[int, ...], std: float = 0.02) -> jnp.ndarray:
        nonlocal key
        key, sk = jax.random.split(key)
        return (jax.random.normal(sk, shape, dtype=jnp.float32) * std).astype(jnp.float32)

    layers = [
        {"attn_norm_w": jnp.ones((d,), dtype=jnp.float32), "w_q": next_norm((q_dim, d)), "w_k": next_norm((kv_dim, d)), "w_v": next_norm((kv_dim, d)), "w_o": next_norm((d, q_dim), res_std), "ffn_norm_w": jnp.ones((d,), dtype=jnp.float32), "w_gate": next_norm((cfg.d_ff, d)), "w_up": next_norm((cfg.d_ff, d)), "w_down": next_norm((d, cfg.d_ff), res_std)}
        for _ in range(cfg.n_layers)
    ]
    return {"tok_emb": next_norm((cfg.vocab_size, d)), "layers": layers, "final_norm_w": jnp.ones((d,), dtype=jnp.float32), "lm_head": next_norm((cfg.vocab_size, d)), "lm_bias": jnp.zeros((cfg.vocab_size,), dtype=jnp.float32), "snlm_w_z": jnp.zeros((d,), dtype=jnp.float32), "snlm_b_z": jnp.array([math.log(float(cfg.vocab_size))], dtype=jnp.float32)}


def export_jax_params_to_tensors(params: dict[str, Any]) -> dict[str, Any]:
    import jax, numpy as np  # type: ignore[import-not-found]

    host_p = jax.device_get(params)
    out = {k: np.asarray(host_p[k], dtype=np.float32) for k in _TOP_WEIGHT_KEYS}
    for l, layer in enumerate(host_p["layers"]):
        out.update({f"layers.{l}.{k}": np.asarray(layer[k], dtype=np.float32) for k in _LAYER_WEIGHT_KEYS})
    return out


def _tensors_to_jax_params(z: Any, n_layers: int) -> dict[str, Any]:
    import jax.numpy as jnp  # type: ignore[import-not-found]

    out = {k: jnp.asarray(z[k], dtype=jnp.float32) for k in _TOP_WEIGHT_KEYS}
    out["layers"] = [{k: jnp.asarray(z[f"layers.{l}.{k}"], dtype=jnp.float32) for k in _LAYER_WEIGHT_KEYS} for l in range(n_layers)]
    return out


def save_jax_params_npz(params: dict[str, Any], path: str | Path) -> None:
    import numpy as np  # type: ignore[import-not-found]

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **export_jax_params_to_tensors(params))
    os.replace(tmp, p)


def load_jax_params_npz(path: str | Path, n_layers: int) -> dict[str, Any]:
    import numpy as np  # type: ignore[import-not-found]

    return _tensors_to_jax_params(np.load(path), n_layers)


def make_tiger_micro_forward_fns(cfg: TigerMicroConfig):
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    d, hd, n_h, n_kv, kv_group, eps = cfg.d_model, cfg.head_dim, cfg.n_heads, cfg.n_kv_heads, cfg.kv_group, cfg.rms_eps
    inv_sqrt_hd, half = 1.0 / math.sqrt(float(hd)), hd // 2
    angles = jnp.arange(cfg.max_seq_len, dtype=jnp.float32)[:, None] / (cfg.rope_theta ** (2.0 * jnp.arange(half, dtype=jnp.float32)[None, :] / float(hd)))
    rope_cos_full, rope_sin_full = jnp.cos(angles), jnp.sin(angles)
    causal_mask_full = jnp.tril(jnp.ones((cfg.max_seq_len, cfg.max_seq_len), dtype=jnp.bool_))

    def ste_quant_per_row(w: jnp.ndarray) -> jnp.ndarray:
        scale = jnp.maximum(jnp.max(jnp.abs(jax.lax.stop_gradient(w)), axis=-1, keepdims=True), 1e-8) / 127.0
        return w + jax.lax.stop_gradient(jnp.clip(jnp.round(w / scale), -127.0, 127.0) * scale - w)

    def qlinear(x: jnp.ndarray, w: jnp.ndarray, quantize: bool, act_dtype, dot_prec) -> jnp.ndarray:
        w_eff = ste_quant_per_row(w) if quantize else w
        if act_dtype == jnp.bfloat16:
            return jnp.dot(x.astype(jnp.bfloat16), w_eff.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        return jnp.dot(x.astype(jnp.float32), w_eff.astype(jnp.float32).T, precision=dot_prec)

    def rms_norm(x: jnp.ndarray, w: jnp.ndarray, act_dtype) -> jnp.ndarray:
        xf = x.astype(jnp.float32)
        return ((xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)) * w.astype(jnp.float32)).astype(act_dtype)

    def forward_hidden(params: dict[str, Any], input_ids: jnp.ndarray, quantize: bool, use_bf16: bool) -> jnp.ndarray:
        b, t_len = input_ids.shape
        act_dtype = jnp.bfloat16 if use_bf16 else jnp.float32
        dot_prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST
        x = (ste_quant_per_row(params["tok_emb"]) if quantize else params["tok_emb"])[input_ids].astype(act_dtype)
        cos, sin, mask = rope_cos_full[:t_len][None, None, :, :], rope_sin_full[:t_len][None, None, :, :], causal_mask_full[:t_len, :t_len][None, None, None, :, :]
        for layer in params["layers"]:
            h = rms_norm(x, layer["attn_norm_w"], act_dtype)
            q = qlinear(h, layer["w_q"], quantize, act_dtype, dot_prec).reshape(b, t_len, n_h, hd).transpose(0, 2, 1, 3)
            k = qlinear(h, layer["w_k"], quantize, act_dtype, dot_prec).reshape(b, t_len, n_kv, hd).transpose(0, 2, 1, 3)
            v = qlinear(h, layer["w_v"], quantize, act_dtype, dot_prec).reshape(b, t_len, n_kv, hd).transpose(0, 2, 1, 3)
            qf, kf = q.astype(jnp.float32), k.astype(jnp.float32)
            q = jnp.concatenate([qf[..., :half] * cos - qf[..., half:] * sin, qf[..., half:] * cos + qf[..., :half] * sin], axis=-1).astype(act_dtype)
            k = jnp.concatenate([kf[..., :half] * cos - kf[..., half:] * sin, kf[..., half:] * cos + kf[..., :half] * sin], axis=-1).astype(act_dtype)
            scores = jnp.where(mask, jnp.einsum("bngtd,bnsd->bngts", q.reshape(b, n_kv, kv_group, t_len, hd), k, preferred_element_type=jnp.float32, precision=dot_prec) * inv_sqrt_hd, jnp.float32(-1e9))
            attn = jnp.einsum("bngts,bnsd->bngtd", jax.nn.softmax(scores, axis=-1).astype(act_dtype), v, precision=dot_prec).reshape(b, n_h, t_len, hd).transpose(0, 2, 1, 3).reshape(b, t_len, d)
            x = x + qlinear(attn, layer["w_o"], quantize, act_dtype, dot_prec)
            h2 = rms_norm(x, layer["ffn_norm_w"], act_dtype)
            silu_gate = jax.nn.silu(qlinear(h2, layer["w_gate"], quantize, act_dtype, dot_prec).astype(jnp.float32)).astype(act_dtype)
            x = x + qlinear(silu_gate * qlinear(h2, layer["w_up"], quantize, act_dtype, dot_prec), layer["w_down"], quantize, act_dtype, dot_prec)
        return rms_norm(x, params["final_norm_w"], jnp.float32)

    def forward_full(params: dict[str, Any], input_ids: jnp.ndarray, quantize: bool, use_bf16: bool) -> tuple[jnp.ndarray, jnp.ndarray]:
        h_final = forward_hidden(params, input_ids, quantize=quantize, use_bf16=use_bf16)
        lm_w = ste_quant_per_row(params["lm_head"]) if quantize else params["lm_head"]
        logits = (jnp.dot(h_final.astype(jnp.bfloat16), lm_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32) if use_bf16 else jnp.dot(h_final, lm_w.T, precision=jax.lax.Precision.HIGHEST)) + params["lm_bias"][None, None, :]
        return logits, jnp.dot(h_final, params["snlm_w_z"], precision=jax.lax.Precision.HIGHEST) + params["snlm_b_z"][0]

    def forward_snlm_targets(params: dict[str, Any], input_ids: jnp.ndarray, targets: jnp.ndarray, quantize: bool, use_bf16: bool) -> jnp.ndarray:
        h_final = forward_hidden(params, input_ids, quantize=quantize, use_bf16=use_bf16)
        lm_w = ste_quant_per_row(params["lm_head"]) if quantize else params["lm_head"]
        return (jnp.sum(h_final * lm_w[targets], axis=-1) + params["lm_bias"][targets]) - (jnp.sum(h_final * params["snlm_w_z"][None, None, :], axis=-1) + params["snlm_b_z"][0])

    return forward_full, forward_snlm_targets


def compute_pretrain_loss_jax(logits, pred_log_z, targets, pad_id: int = PAD_ID):
    import jax, jax.numpy as jnp  # type: ignore[import-not-found]

    valid = (targets != pad_id).astype(jnp.float32)
    n_valid = jnp.maximum(jnp.sum(valid), 1.0)
    ln_z = jax.scipy.special.logsumexp(logits, axis=-1)
    tgt_z = jnp.take_along_axis(logits, jnp.maximum(targets, 0)[..., None], axis=-1).squeeze(-1)
    ce_loss, mse_z = jnp.sum((ln_z - tgt_z) * valid) / n_valid, jnp.sum(jnp.square(pred_log_z - jax.lax.stop_gradient(ln_z)) * valid) / n_valid
    reg_z, mae_z = jnp.sum(jnp.square(ln_z) * valid) / n_valid, jnp.sum(jnp.abs(pred_log_z - ln_z) * valid) / n_valid
    return ce_loss + 0.5 * mse_z + 0.05 * reg_z, {"ce": ce_loss, "mse_z": mse_z, "reg_z": reg_z, "mae_z": mae_z}


def run_phase2_pretrain_tpu(
    cfg: TigerMicroConfig, pretrain_npy: str | Path, ckpt_out: str | Path, steps: int = 12_000,
    batch_size: int = 512, inner_steps: int = 20, lr_max: float = 2.5e-3, lr_min: float = 2e-4, warmup_steps: int = 400, seed: int = 42,
):
    import jax, jax.numpy as jnp, numpy as np, optax  # type: ignore[import-not-found]

    assert steps % inner_steps == 0
    data = np.load(pretrain_npy, mmap_mode="r")
    n_rows, seq_l = data.shape
    assert seq_l == cfg.max_seq_len
    params = init_tiger_micro_jax_params(cfg, seed=seed)
    lr_sched = optax.warmup_cosine_decay_schedule(init_value=0.0, peak_value=lr_max, warmup_steps=warmup_steps, decay_steps=steps, end_value=lr_min)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr_sched, b1=0.9, b2=0.95, weight_decay=0.01, mask=jax.tree_util.tree_map(lambda p: p.ndim >= 2, params)))
    opt_state = optimizer.init(params)
    forward_full, _ = make_tiger_micro_forward_fns(cfg)

    def loss_fn(p, seqs_u16):
        inp = seqs_u16.astype(jnp.int32)
        logits, pred_log_z = forward_full(p, inp, quantize=False, use_bf16=True)
        return compute_pretrain_loss_jax(logits, pred_log_z, jnp.pad(inp[:, 1:], ((0, 0), (0, 1)), constant_values=PAD_ID))

    val_and_grad = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit
    def train_chunk(p, o_state, super_batch):
        def step_body(carry, batch):
            (loss, stats), grads = val_and_grad(carry[0], batch)
            updates, new_opt = optimizer.update(grads, carry[1], carry[0])
            return (optax.apply_updates(carry[0], updates), new_opt), (loss, stats["ce"], stats["mse_z"], stats["mae_z"])

        (new_p, new_opt), metrics = jax.lax.scan(step_body, (p, o_state), super_batch)
        return new_p, new_opt, tuple(jnp.mean(m) for m in metrics)

    rng, t0, n_outer, last_stats = np.random.default_rng(seed), time.perf_counter(), steps // inner_steps, {}
    for outer in range(1, n_outer + 1):
        super_batch = np.asarray(data[rng.integers(0, n_rows, size=(inner_steps, batch_size))], dtype=np.uint16)
        params, opt_state, m = train_chunk(params, opt_state, jnp.asarray(super_batch))
        step_done = outer * inner_steps
        if outer == 1 or step_done % 1000 == 0 or outer == n_outer:
            tot_l, ce_l, mse_l, mae_l = [float(x) for x in jax.device_get(m)]
            tok_s = (step_done * batch_size * seq_l) / max(1e-6, time.perf_counter() - t0)
            last_stats = {"loss": tot_l, "ce": ce_l, "mse_z": mse_l, "mae_z": mae_l, "tok_per_sec": tok_s}
            print(f"[Phase 2] step {step_done:5d}/{steps} | loss={tot_l:.4f} (ce={ce_l:.4f}, mae_z={mae_l:.3f}) | {tok_s/1e6:.2f}M tok/s", flush=True)

    save_jax_params_npz(params, ckpt_out)
    return params, last_stats


def score_nbest_rows_jax_fp32(
    params: dict[str, Any], cfg: TigerMicroConfig, rows: Sequence[dict[str, Any]], char2id: dict[str, int],
    static_bs: int = 256, quantize: bool = True, compiled_scorer=None,
) -> tuple[dict[tuple[str, str, bool], tuple[float, float]], Any]:
    import jax, jax.numpy as jnp, numpy as np  # type: ignore[import-not-found]

    if compiled_scorer is None:
        _, forward_snlm = make_tiger_micro_forward_fns(cfg)
        compiled_scorer = jax.jit(lambda p, ids_i32: forward_snlm(p, ids_i32[:, :-1], ids_i32[:, 1:], quantize=quantize, use_bf16=False))

    framed = collect_framed_eval_candidates(rows, char2id, cfg.max_seq_len, cfg.top_k_rerank)
    out: dict[tuple[str, str, bool], tuple[float, float]] = {}
    for i in range(0, len(framed), static_bs):
        sub = framed[i : i + static_bs]
        ids_np = np.full((static_bs, cfg.max_seq_len), PAD_ID, dtype=np.int32)
        for r_i, (_, seq, _, _) in enumerate(sub):
            ids_np[r_i, : len(seq)] = seq
        step_lps = np.asarray(jax.device_get(compiled_scorer(params, jnp.asarray(ids_np))))[: len(sub)]
        for r_i, (k, seq, clen, tlen) in enumerate(sub):
            if tlen == 0 or len(seq) < 2:
                out[k] = (0.0, 0.0)
            else:
                lps = step_lps[r_i, clen - 1 : len(seq) - 1]
                out[k] = (float(np.sum(lps[:-1])), float(lps[-1])) if (k[2] and seq[-1] == EOS_ID and len(lps) > 0) else (float(np.sum(lps)), 0.0)
    return out, compiled_scorer


def run_phase3_qat_distill_tpu(
    params: dict[str, Any], cfg: TigerMicroConfig, vocab: Sequence[str], pretrain_npy: str | Path,
    clean_sents_path: str | Path, distill_regime_specs: Sequence[tuple[str | Path, float]],
    teacher_scores: dict[str, list[float]], tigress_dict_path: str | Path, zh_lm_path: str | Path,
    dev_monitor_paths: dict[str, str | Path], ckpt_out: str | Path, steps: int = 2_500,
    pretrain_bs: int = 256, nbest_bs: int = 64, synth_bs: int = 128, t_nb: int = 48,
    lr_max: float = 2.0e-4, lr_min: float = 1.5e-5, warmup_steps: int = 150, kd_temp: float = 2.0,
    alpha_teacher: float = 0.40, alpha_student: float = 0.40, seed: int = 42,
):
    import jax, jax.numpy as jnp, numpy as np, optax  # type: ignore[import-not-found]

    char2id = build_char2id(vocab)
    pre_data = np.load(pretrain_npy, mmap_mode="r")
    n_pre, k_max = pre_data.shape[0], cfg.top_k_rerank
    regimes = [(packed, frac) for dp, frac in distill_regime_specs if (packed := pack_distill_regime_arrays(dp, teacher_scores, char2id, max_k=k_max, t_nb=t_nb)) is not None]
    assert regimes, "No N-best distillation regimes loaded"

    total_frac, rem, regime_counts = sum(f for _, f in regimes), nbest_bs, []
    for i, (_, frac) in enumerate(regimes):
        cnt = rem if i == len(regimes) - 1 else min(max(1, int(round(nbest_bs * (frac / total_frac)))), rem - (len(regimes) - 1 - i))
        regime_counts.append(cnt)
        rem -= cnt

    char2code, code2chars = build_tiger_2code_confusion_table(tigress_dict_path, zh_lm_path, char2id)
    s_pos_ids, s_pos_w, s_neg_ids, s_neg_w = synthesize_tiger_confusion_arrays(clean_sents_path, char2code, code2chars, char2id, t_synth=t_nb, num_pairs=120_000, seed=seed)
    n_synth = s_pos_ids.shape[0]
    dev_splits = {dn: load_nbest_rows(dp) for dn, dp in dev_monitor_paths.items() if Path(dp).exists()}

    lr_sched = optax.warmup_cosine_decay_schedule(init_value=0.0, peak_value=lr_max, warmup_steps=warmup_steps, decay_steps=steps, end_value=lr_min)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr_sched, b1=0.9, b2=0.95, weight_decay=0.02, mask=jax.tree_util.tree_map(lambda p: p.ndim >= 2, params)))
    opt_state = optimizer.init(params)
    forward_full, forward_snlm = make_tiger_micro_forward_fns(cfg)

    def forward_snlm_sg_z(p, input_ids, targets):
        return forward_snlm({**p, "snlm_w_z": jax.lax.stop_gradient(p["snlm_w_z"]), "snlm_b_z": jax.lax.stop_gradient(p["snlm_b_z"])}, input_ids, targets, quantize=True, use_bf16=True)

    def qat_loss_fn(p, pre_u16, nb_ids_u16, nb_step_w, nb_t_scores, nb_s1_scores, nb_cand_mask, nb_gold_idx, nb_q_weight, syn_ids_u16, syn_w):
        pre_inp = pre_u16.astype(jnp.int32)
        logits, pred_log_z = forward_full(p, pre_inp, quantize=True, use_bf16=True)
        loss_pre, pre_stats = compute_pretrain_loss_jax(logits, pred_log_z, jnp.pad(pre_inp[:, 1:], ((0, 0), (0, 1)), constant_values=PAD_ID))

        bq = nb_ids_u16.shape[0]
        flat_nb_ids = nb_ids_u16.reshape(bq * k_max, t_nb).astype(jnp.int32)
        s_scores = jnp.sum(forward_snlm_sg_z(p, flat_nb_ids[:, :-1], flat_nb_ids[:, 1:]) * nb_step_w.reshape(bq * k_max, t_nb - 1), axis=-1).reshape(bq, k_max)

        mask_bool, neg_big = nb_cand_mask > 0.5, jnp.float32(-1e9)
        t_masked, s_masked = jnp.where(mask_bool, nb_t_scores, neg_big), jnp.where(mask_bool, s_scores, neg_big)
        p_t_lm = jax.nn.softmax(t_masked / kd_temp, axis=-1)
        kl_lm = jnp.sum(jnp.where(mask_bool, p_t_lm * (jnp.log(jnp.maximum(p_t_lm, 1e-12)) - jax.nn.log_softmax(s_masked / kd_temp, axis=-1)), 0.0), axis=-1)

        fused_t, fused_s = jnp.where(mask_bool, nb_s1_scores + alpha_teacher * nb_t_scores, neg_big), jnp.where(mask_bool, nb_s1_scores + alpha_student * s_scores, neg_big)
        p_t_fused = jax.nn.softmax(fused_t / kd_temp, axis=-1)
        kl_fused = jnp.sum(jnp.where(mask_bool, p_t_fused * (jnp.log(jnp.maximum(p_t_fused, 1e-12)) - jax.nn.log_softmax(fused_s / kd_temp, axis=-1)), 0.0), axis=-1)
        loss_kd = jnp.mean((0.5 * kl_lm + 0.5 * kl_fused) * nb_q_weight)

        has_gold, safe_gold = (nb_gold_idx >= 0).astype(jnp.float32), jnp.maximum(nb_gold_idx, 0)
        gold_s = jnp.take_along_axis(s_scores, safe_gold[:, None], axis=-1).squeeze(-1)
        hardest_neg = jnp.max(jnp.where(mask_bool & ~(jax.nn.one_hot(safe_gold, k_max) > 0.5), s_scores, neg_big), axis=-1)
        loss_nbest_margin = jnp.sum(jax.nn.relu(1.0 - (gold_s - hardest_neg)) * has_gold * nb_q_weight) / jnp.maximum(jnp.sum(has_gold), 1.0)

        syn_i32 = syn_ids_u16.astype(jnp.int32)
        syn_scores = jnp.sum(forward_snlm_sg_z(p, syn_i32[:, :-1], syn_i32[:, 1:]) * syn_w, axis=-1)
        loss_margin = jnp.mean(jax.nn.relu(1.5 - (syn_scores[:synth_bs] - syn_scores[synth_bs:])))
        return 0.55 * loss_pre + 0.35 * (loss_kd + 0.10 * loss_nbest_margin) + 0.10 * loss_margin, {"pre": loss_pre, "mae_z": pre_stats["mae_z"], "kd": loss_kd, "nb_m": loss_nbest_margin, "syn_m": loss_margin}

    val_and_grad = jax.value_and_grad(qat_loss_fn, has_aux=True)

    @jax.jit
    def qat_step(p, o_state, *batch_args):
        (loss, stats), grads = val_and_grad(p, *batch_args)
        updates, new_opt = optimizer.update(grads, o_state, p)
        return optax.apply_updates(p, updates), new_opt, loss, stats

    rng, t0 = np.random.default_rng(seed + 17), time.perf_counter()
    best_dev_score, best_host_params, compiled_val_scorer, last_qat_stats = -1.0, None, None, {}
    part_keys = ("ids", "step_w", "t_scores", "s1_scores", "cand_mask", "gold_idx", "q_weight")

    for step in range(1, steps + 1):
        pre_batch = np.asarray(pre_data[rng.integers(0, n_pre, size=pretrain_bs)], dtype=np.uint16)
        r_indices = [(reg, rng.integers(0, reg["M"], size=cnt)) for (reg, _), cnt in zip(regimes, regime_counts)]
        s_idx = rng.integers(0, n_synth, size=synth_bs)
        params, opt_state, loss_val, stats = qat_step(
            params, opt_state, jnp.asarray(pre_batch),
            *(jnp.asarray(np.concatenate([reg[k][ri] for reg, ri in r_indices], axis=0)) for k in part_keys),
            jnp.asarray(np.concatenate([s_pos_ids[s_idx], s_neg_ids[s_idx]], axis=0)),
            jnp.asarray(np.concatenate([s_pos_w[s_idx], s_neg_w[s_idx]], axis=0)),
        )
        if step == 1 or step % 400 == 0 or step == steps:
            lv, st = float(jax.device_get(loss_val)), {k: float(v) for k, v in jax.device_get(stats).items()}
            last_qat_stats = {"tot": lv, **st}
            print(f"[Phase 3 QAT] step {step:4d}/{steps} | tot={lv:.4f} (pre={st['pre']:.4f} kd={st['kd']:.4f}) | {time.perf_counter()-t0:.1f}s", flush=True)
        if dev_splits and (step % 500 == 0 or step == steps):
            dev_scores, compiled_val_scorer = score_nbest_rows_jax_fp32(params, cfg, [r for rows in dev_splits.values() for r in rows], char2id, static_bs=256, quantize=True, compiled_scorer=compiled_val_scorer)
            weighted_acc = w_sum = 0.0
            for dname, drows in dev_splits.items():
                ev = evaluate_split(drows, dev_scores, alpha=(0.30 if "2code" in dname else 0.15), eos_w=0.20, gate_tau=0.0, top_k=k_max)
                w_d = 0.40 if dname == "chime_dev_3g_std" else (0.35 if dname == "chime_dev_26m_2code" else 0.25)
                weighted_acc += w_d * ev["rerank_at_k"]
                w_sum += w_d
            comb = weighted_acc / max(1e-6, w_sum)
            print(f"[Phase 3 Val] step {step}: weighted_dev={comb*100:.2f}%", flush=True)
            if comb >= best_dev_score:
                best_dev_score, best_host_params = comb, jax.device_get(params)

    if best_host_params is not None:
        params = jax.device_put(best_host_params)
    save_jax_params_npz(params, ckpt_out)
    return params, {"best_dev_weighted_avg": best_dev_score, **last_qat_stats}


def verify_numpy_jax_parity(params: dict[str, Any], cfg: TigerMicroConfig, tgrnn_path: str | Path, vocab: Sequence[str], test_cases: Sequence[tuple[str, str, bool]], tol: float = 1e-4) -> float:
    import jax, jax.numpy as jnp, numpy as np  # type: ignore[import-not-found]

    reader, char2id = NumpyTgrnn01Reader(tgrnn_path), build_char2id(vocab)
    _, forward_snlm = make_tiger_micro_forward_fns(cfg)
    score_fp32_static = jax.jit(lambda p, ids_i32: forward_snlm(p, ids_i32[:, :-1], ids_i32[:, 1:], quantize=True, use_bf16=False))

    ids_np = np.full((len(test_cases), cfg.max_seq_len), PAD_ID, dtype=np.int32)
    meta = []
    for i, (hist, text, inc_eos) in enumerate(test_cases):
        seq, clen, tlen = frame_sequence(hist, text, char2id, max_seq_len=cfg.max_seq_len, include_eos=inc_eos)
        ids_np[i, : len(seq)] = seq
        meta.append((seq, clen, tlen))
    jax_lps = np.asarray(jax.device_get(score_fp32_static(params, jnp.asarray(ids_np))))

    max_diff = 0.0
    for i, ((hist, text, inc_eos), (seq, clen, tlen)) in enumerate(zip(test_cases, meta)):
        np_text_ll, np_eos_lp, np_cand_ll = reader.score_sequence(hist, text, include_eos=inc_eos)
        if tlen == 0 or len(seq) < 2:
            jx_text_ll = jx_eos_lp = jx_cand_ll = 0.0
        else:
            sl = jax_lps[i, clen - 1 : len(seq) - 1]
            jx_cand_ll = float(np.sum(sl))
            jx_text_ll, jx_eos_lp = (float(np.sum(sl[:-1])), float(sl[-1])) if (inc_eos and seq[-1] == EOS_ID and len(sl) > 0) else (jx_cand_ll, 0.0)
        max_diff = max(max_diff, abs(np_text_ll - jx_text_ll), abs(np_eos_lp - jx_eos_lp), abs(np_cand_ll - jx_cand_ll))
    assert max_diff < tol, f"Parity check FAILED: max_abs_diff={max_diff} >= {tol}"
    return max_diff


def snap_params_to_tgrnn_int8_grid(params: dict[str, Any], n_layers: int) -> dict[str, Any]:
    import numpy as np  # type: ignore[import-not-found]

    snapped: dict[str, Any] = {}
    for k, arr in export_jax_params_to_tensors(params).items():
        w = np.asarray(arr, dtype=np.float32)
        if w.ndim == 2:
            scales = (np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0).astype(np.float32)
            snapped[k] = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8).astype(np.float32) * scales[:, None]
        else:
            snapped[k] = w
    return _tensors_to_jax_params(snapped, n_layers)


def run_phase4_eval_and_export_tpu(
    params: dict[str, Any], cfg: TigerMicroConfig, vocab: Sequence[str], work_dir: str | Path, bundle_tar_path: str | Path,
    teacher_ensemble_cache: str | Path, out_tgrnn_path: str | Path, out_report_path: str | Path, extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wd = Path(work_dir)
    nbytes = write_tgrnn01_from_arrays(out_tgrnn_path, cfg, vocab, export_jax_params_to_tensors(params))
    params = snap_params_to_tgrnn_int8_grid(params, cfg.n_layers)
    max_diff = verify_numpy_jax_parity(params, cfg, out_tgrnn_path, vocab, PARITY_32_CASES, tol=1e-4)

    split_names = [
        "chime_dev_3g_std", "chime_dev_3g_2code", "chime_dev_trie35m_std", "chime_dev_trie35m_2code",
        "chime_dev_26m_std", "chime_dev_26m_2code", "chime_dev_5g_2code",
        "chime_holdout_3g_std", "wanxiang_3g_std", "hufu100_3g_std", "chime_holdout_3g_2code", "chime_holdout_5g_2code",
    ]
    splits, all_rows = extract_eval_splits(bundle_tar_path, Path(out_tgrnn_path).parent / "_nbest_eval_splits", split_names, search_dir=wd)
    all_scores, _ = score_nbest_rows_jax_fp32(params, cfg, all_rows, build_char2id(vocab), static_bs=256, quantize=True)

    alpha_3g, eos_w_3g, gate_tau_3g, cal_3g = calibrate_on_dev(splits["chime_dev_3g_std"], all_scores, top_k=cfg.top_k_rerank, tau_pref_range=(1.8, 2.5))
    dev_5g_std_key = "chime_dev_trie35m_std" if "chime_dev_trie35m_std" in splits else ("chime_dev_26m_std" if "chime_dev_26m_std" in splits else "chime_dev_5g_2code")
    alpha_5g, eos_w_5g, gate_tau_5g, cal_5g_std = calibrate_on_dev(splits[dev_5g_std_key], all_scores, top_k=cfg.top_k_rerank, tau_pref_range=(1.8, 2.2))

    dev_5g_2c_rows = list(splits["chime_dev_trie35m_2code"]) if "chime_dev_trie35m_2code" in splits else (list(splits.get("chime_dev_26m_2code", [])) + list(splits.get("chime_dev_5g_2code", [])))
    assert dev_5g_2c_rows, "Need chime_dev_trie35m_2code, chime_dev_26m_2code, or chime_dev_5g_2code"
    alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code, cal_5g_2code = calibrate_on_dev(
        dev_5g_2c_rows, all_scores, top_k=cfg.top_k_rerank, alphas=(0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
        eos_ws=(-0.10, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50), taus=(2.0, 2.5, 3.0, 4.0, 5.0, 0.0), tau_pref_range=None,
    )

    patch_tgrnn01_calibration(out_tgrnn_path, alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g, alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code)
    teacher_params = {"3g_std": (0.60, 0.85, 0.0), "3g_2code": (0.60, 2.00, 3.5), "5g_2code": (0.90, 1.50, 4.0)}
    report_splits: dict[str, Any] = {}
    for name, rows in splits.items():
        if "_5g_2code" in name or "_26m_2code" in name or "_trie35m_2code" in name:
            a, ew, tau, t_key = alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code, "5g_2code"
        elif "_26m_std" in name or "_5g_std" in name or "_trie35m_std" in name:
            a, ew, tau, t_key = alpha_5g, eos_w_5g, gate_tau_5g, "3g_std"
        else:
            a, ew, tau, t_key = alpha_3g, eos_w_3g, gate_tau_3g, ("3g_2code" if "2code" in name else "3g_std")
        ev = evaluate_split(rows, all_scores, alpha=a, eos_w=ew, gate_tau=tau, top_k=cfg.top_k_rerank)
        ta, tb, tg = teacher_params[t_key]
        if t_ev := evaluate_teacher_baseline(rows, teacher_ensemble_cache, top_k=cfg.top_k_rerank, alpha=ta, beta=tb, gamma=tg):
            ev.update(t_ev)
        ev["used_params"] = {"alpha": a, "eos_w": ew, "gate_tau": tau}
        report_splits[name] = ev
        print(f"[Report] {name:24s} | Stage1={ev['cur_at_1']*100:6.2f}% | Micro6L={ev['rerank_at_k']*100:6.2f}% | Gated={ev['gated_at_k']*100:6.2f}%", flush=True)

    report = {
        "model": "Tiger-Micro-6L", "format": "TGRNN01", "backend": "JAX-TPU", "fusion_mode": "rust_additive",
        "tgrnn_bytes": nbytes, "numpy_jax_max_abs_diff": max_diff,
        "architecture": {k: getattr(cfg, k) for k in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "rope_theta", "rms_eps", "top_k_rerank")},
        "calibration": {
            "alpha_3g": alpha_3g, "eos_w_3g": eos_w_3g, "gate_tau_3g": gate_tau_3g,
            "alpha_5g": alpha_5g, "eos_w_5g": eos_w_5g, "gate_tau_5g": gate_tau_5g,
            "alpha_5g_2code": alpha_5g_2code, "eos_w_5g_2code": eos_w_5g_2code, "gate_tau_5g_2code": gate_tau_5g_2code,
            "dev_3g_curve": cal_3g["tau_curve"], "dev_5g_std_curve": cal_5g_std["tau_curve"], "dev_5g_2code_curve": cal_5g_2code["tau_curve"],
        },
        "meta": extra_meta or {}, "splits": report_splits,
    }
    rep_p = Path(out_report_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_self_test() -> None:
    t0 = time.perf_counter()
    vocab, tiny_cfg = run_tgrnn01_base_self_test()
    try:
        import jax, numpy as _np  # noqa: F401

        with tempfile.TemporaryDirectory() as td:
            params = init_tiger_micro_jax_params(tiny_cfg, seed=0)
            p2 = Path(td) / "tiny_jax.tgrnn"
            write_tgrnn01_from_arrays(p2, tiny_cfg, vocab, export_jax_params_to_tensors(params))
            diff = verify_numpy_jax_parity(params, tiny_cfg, p2, vocab, [("", "今天天气真不错", True), ("今天", "天气真不错", False), ("", "Rust 1.85", True)], tol=1e-4)
            print(f"[Self-Test] Full JAX QAT FP32 <-> NumPy parity PASS (max_abs_diff={diff:.2e})")
    except ImportError:
        print("[Self-Test] Pure-Python binary/tokenization/framing/120..132 header checks PASS (jax absent locally)")
    print(f"[Self-Test] ALL PASS in {time.perf_counter()-t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiger-Micro-6L Pure-JAX TPU v6e-1 Trainer & TGRNN01 Exporter")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--phase", choices=["all", "score_teacher", "pretrain", "qat", "eval_export"], default="all")
    parser.add_argument("--work-dir", default="/content")
    parser.add_argument("--teacher", default="auto")
    parser.add_argument("--teacher-bs", type=int, default=64)
    parser.add_argument("--max-k-distill", type=int, default=8)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--pretrain-rows", type=int, default=3_000_000)
    parser.add_argument("--pretrain-steps", type=int, default=12_000)
    parser.add_argument("--qat-steps", type=int, default=4_000)
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return

    wd = Path(args.work_dir)
    load_hf_token_silently(wd / ".hf.env")
    ckpt_dir = wd / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_micro_6l_config()
    zh_lm, tigress_dict, blocklist = wd / "zh_lm.tsv", wd / "tigress.dict.yaml", wd / "eval_decontam_blocklist.json.gz"
    distill_3g_std, distill_3g_2c, distill_5g_2c = wd / "distill_hufu_3g_std.jsonl.gz", wd / "distill_hufu_3g_2code.jsonl.gz", wd / "distill_hufu_5g_2code.jsonl.gz"
    bundle_tar, teacher_ens = wd / "tiger_nbest_colab_bundle.tar.gz", wd / "scores_ensemble_top2_q14_q35.json.gz"

    vocab_path = ckpt_dir / "vocab_8192.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8")) if vocab_path.exists() else build_vocab(zh_lm, tigress_dict, cfg.vocab_size)
    if not vocab_path.exists():
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    teacher_cache = ckpt_dir / "scores_hufu_all_qwen3.json.gz"
    pretrain_npy, clean_sents = ckpt_dir / "pretrain_tokens_64.npy", ckpt_dir / "clean_sents.txt.gz"
    pretrain_ckpt, qat_ckpt = ckpt_dir / "tiger_micro_6l_pretrain.npz", ckpt_dir / "tiger_micro_6l_qat.npz"
    meta: dict[str, Any] = {}

    if args.phase in ("all", "score_teacher"):
        run_phase1_score_teacher_tpu([distill_3g_std, distill_3g_2c, distill_5g_2c], teacher_cache, teacher_id=args.teacher, batch_size=args.teacher_bs, max_k_distill=args.max_k_distill, probe_only=args.probe_only)

    params = None
    if args.phase in ("all", "pretrain"):
        build_pretrain_dataset(vocab, blocklist, pretrain_npy, clean_sents, target_rows=args.pretrain_rows, pack_len=cfg.max_seq_len, cross_sent_prob=0.30, cross_sent_hist=16, max_clean_sample=180_000)
        params, meta["pretrain"] = run_phase2_pretrain_tpu(cfg, pretrain_npy, pretrain_ckpt, steps=args.pretrain_steps)

    if args.phase in ("all", "qat"):
        if params is None:
            params = load_jax_params_npz(pretrain_ckpt, cfg.n_layers)
        with open_maybe_gz(teacher_cache, "rt") as f:
            tc_obj = json.load(f)
        meta["teacher"], meta["teacher_parity_max_abs_diff"] = tc_obj.get("teacher"), tc_obj.get("parity_max_abs_diff")
        dev_monitor: dict[str, str | Path] = {}
        for dname in ("chime_dev_3g_std", "chime_dev_5g_2code"):
            dp = ckpt_dir / f"{dname}.jsonl.gz"
            if not dp.exists() and bundle_tar.exists():
                with tarfile.open(bundle_tar, "r:gz") as tf:
                    for m in tf.getmembers():
                        if Path(m.name).name == f"{dname}.jsonl.gz" and (ef := tf.extractfile(m)) is not None:
                            dp.write_bytes(ef.read())
                            break
            if dp.exists():
                dev_monitor[dname] = dp
        if (wd / "chime_dev_26m_2code.jsonl.gz").exists():
            dev_monitor["chime_dev_26m_2code"] = wd / "chime_dev_26m_2code.jsonl.gz"
        params, meta["qat"] = run_phase3_qat_distill_tpu(params, cfg, vocab, pretrain_npy, clean_sents, [(distill_5g_2c, 0.40), (distill_3g_std, 0.35), (distill_3g_2c, 0.25)], tc_obj["scores"], tigress_dict, zh_lm, dev_monitor, qat_ckpt, steps=args.qat_steps)

    if args.phase in ("all", "eval_export"):
        if params is None:
            params = load_jax_params_npz(qat_ckpt, cfg.n_layers)
        if teacher_cache.exists() and "teacher" not in meta:
            try:
                with open_maybe_gz(teacher_cache, "rt") as f:
                    tc_obj = json.load(f)
                meta["teacher"], meta["teacher_parity_max_abs_diff"] = tc_obj.get("teacher"), tc_obj.get("parity_max_abs_diff")
            except (OSError, json.JSONDecodeError, KeyError) as exc:
                print(f"[Phase 4] Warning: failed to read teacher metadata ({exc})", flush=True)
        run_phase4_eval_and_export_tpu(params, cfg, vocab, wd, bundle_tar, teacher_ens, wd / "tiger-micro-6l.tgrnn", wd / "track2_micro6l_tpu_report.json", extra_meta=meta)


if __name__ == "__main__":
    main()
