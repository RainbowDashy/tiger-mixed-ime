#!/usr/bin/env python3
"""Shared utilities for `tiger-mixed-ime` data builders, LM distillation, and Colab training."""

from __future__ import annotations

import gc, gzip, json, math, os, random, re, shutil, string, sys, time
from pathlib import Path
from typing import Any, Iterator, Sequence

_ASCII_LOWER_TABLE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_SYMMETRY_GROUPS: tuple[frozenset[str], ...] = (frozenset(("你", "您")), frozenset(("他", "她", "它")))
PUNCT_STRIP = " \t\r\n。，、！？；：,.!?;:\"'“”‘’（）()【】[]《》<>—…·"
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]{1,120}`")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SENT_SPLIT_RE = re.compile(r"[\r\n。！？!?；;…]+")
CLAUSE_SPLIT_RE = re.compile(r"[，,、：:]+")
ASSISTANT_HONORIFIC_RE = re.compile(r"(如果您|请随时|希望这|祝您|为您服务|请问您|感谢您的|您可以尝试|如有疑问)")


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def is_cjk_cp(cp: int) -> bool:
    """Match `crates/tiger-core/src/lm.rs::is_cjk_char`."""
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x323AF) or (0xF900 <= cp <= 0xFAFF)


def is_cjk_char(ch: str) -> bool:
    return len(ch) == 1 and is_cjk_cp(ord(ch))


def is_cjk_word(text: str) -> bool:
    return bool(text) and all(0x2E80 <= ord(ch) and not (0xFF00 <= ord(ch) <= 0xFFFF) for ch in text)


def count_cjk_chars(text: str) -> int:
    return sum(1 for ch in text if is_cjk_cp(ord(ch)))


def strip_spaces(text: str) -> str:
    return "".join(text.split())


def ascii_lower(text: str) -> str:
    return text.translate(_ASCII_LOWER_TABLE)


def open_maybe_gz(path: str | Path, mode: str = "rt"):
    p, enc = Path(path), ("utf-8" if "t" in mode else None)
    if "r" in mode and p.exists():
        with p.open("rb") as probe:
            is_gz = p.suffix.lower() == ".gz" or probe.read(2) == b"\x1f\x8b"
        return gzip.open(p, mode, encoding=enc) if is_gz else p.open(mode, encoding=enc)
    return gzip.open(p, mode, encoding=enc) if str(p).endswith(".gz") else p.open(mode, encoding=enc)


def _is_colab_runtime() -> bool:
    return bool(
        "google.colab" in sys.modules
        or os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU") is not None
        or os.environ.get("COLAB_TPU_ADDR")
    )


def load_hf_token_silently(env_path: str | Path | None = "/content/.hf.env", unlink: bool = True) -> str | None:
    token = os.environ.get("HF_TOKEN")
    if not token and _is_colab_runtime():
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            if secret := userdata.get("HF_TOKEN"):
                token = os.environ["HF_TOKEN"] = str(secret).strip()
        except Exception:
            pass
    if env_path is not None and (p := Path(env_path)).exists():
        if not token:
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if (s := line.strip()).startswith("HF_TOKEN=") and (val := s.split("=", 1)[1].strip().strip("\"'")):
                    token = os.environ["HF_TOKEN"] = val
        if unlink:
            p.unlink(missing_ok=True)
    return token


load_hf_token = load_hf_token_silently


def parse_rime_dict_rows(path: str | Path) -> list[list[str]]:
    in_body, rows = False, []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            if not in_body:
                in_body = raw_line.strip() == "..."
            elif (s := raw_line.rstrip("\r\n").strip()) and not s.startswith("#"):
                rows.append(s.split("\t"))
    return rows


def load_zh_lm_uxw(path: str | Path) -> tuple[dict[str, float], list[str], dict[str, float]]:
    p, u_map, x_rows, w_map, seen_x = Path(path), {}, [], {}, set()
    if not p.exists():
        return u_map, x_rows, w_map
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n").strip()
            if not line or line.startswith("#") or len(parts := line.split("\t")) < 3:
                continue
            tag = parts[0].strip()
            if tag == "U" and is_cjk_char(parts[1]) and math.isfinite(val := float(parts[2].strip())):
                u_map[parts[1]] = clamp(val, -14.50, -3.60)
            elif tag == "W" and math.isfinite(val := float(parts[2].strip())):
                w_map[parts[1]] = val
            elif tag == "X" and len(parts) >= 4:
                side, ch, val_s = parts[1].strip(), parts[2], parts[3].strip()
                if side in ("L", "R") and len(ch) == 1 and math.isfinite(float(val_s)) and (side, ch) not in seen_x:
                    seen_x.add((side, ch))
                    x_rows.append(f"X\t{side}\t{ch}\t{val_s}")
    return u_map, x_rows, w_map


def load_decontam_blocklist(path: str | Path) -> tuple[set[str], set[str]]:
    p = Path(path)
    if not p.exists():
        return set(), set()
    with open_maybe_gz(p, "rt") as fh:
        obj = json.load(fh)
    blocked_lines: set[str] = set()
    for line in obj.get("blocked_lines", []):
        if s := str(line).strip():
            ns = strip_spaces(s)
            blocked_lines.update((s, ns))
            if len(cjk := "".join(c for c in ns if is_cjk_cp(ord(c)))) >= 3:
                blocked_lines.add(cjk)
    return blocked_lines, {str(g) for g in obj.get("blocked_5grams", []) if len(str(g)) >= 2}


def is_contaminated(text: str, blocked_lines: set[str], blocked_5grams: set[str]) -> bool:
    if not (norm := "".join(c for c in text.strip() if c not in PUNCT_STRIP).strip()):
        return True
    ns = strip_spaces(norm)
    cjk = "".join(c for c in ns if is_cjk_cp(ord(c)))
    if text.strip() in blocked_lines or norm in blocked_lines or ns in blocked_lines or cjk in blocked_lines:
        return True
    return any(cjk[i : i + 5] in blocked_5grams for i in range(len(cjk) - 4)) if len(cjk) >= 5 else (len(cjk) >= 2 and cjk in blocked_5grams)


def iter_hf_texts(repo_id: str, config_name: str | None = None, split: str = "train", text_fields: Sequence[str] = ("text",), hf_token: str | None = None) -> Iterator[str]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    kwargs: dict[str, Any] = {"split": split, "streaming": True, **({"token": hf_token} if hf_token else {})}
    ds = load_dataset(repo_id, config_name, **kwargs) if config_name else load_dataset(repo_id, **kwargs)
    for row in ds:
        if isinstance(row, dict) and (chunks := [v.strip() for f in text_fields if isinstance((v := row.get(f)), str) and v.strip()]):
            yield "\n".join(chunks)


def build_tiger_2code_confusions(tigress_dict_path: str | Path, zh_lm_path: str | Path, min_u: float = -10.8, max_peers: int = 8) -> tuple[dict[str, str], dict[str, list[str]]]:
    char_u, _, _ = load_zh_lm_uxw(zh_lm_path)
    best_code: dict[str, tuple[int, str]] = {}
    for row in parse_rime_dict_rows(tigress_dict_path):
        if len(row) < 3 or len(row[0]) != 1 or (char_u and row[0] not in char_u):
            continue
        ch, w, code, stem = row[0], (int(row[1]) if row[1].isdigit() else 0), row[2].strip(), (row[3].strip() if len(row) >= 4 else "")
        c2 = (stem[:2] if len(stem) >= 2 else code[:2]) if len(code) == 1 else code[:2]
        if len(c2) == 2 and c2.isalpha() and (ch not in best_code or w > best_code[ch][0]):
            best_code[ch] = (w, c2.lower())
    bucket: dict[str, list[tuple[float, str]]] = {}
    char_to_c2: dict[str, str] = {}
    for ch, (w, c2) in best_code.items():
        u = char_u.get(ch, math.log(max(w, 1)) - 18.0)
        if not char_u or u >= min_u:
            char_to_c2[ch] = c2
            bucket.setdefault(c2, []).append((u, ch))
    return char_to_c2, {c2: [c for _, c in sorted(items, reverse=True)[:max_peers]] for c2, items in bucket.items() if len(items) >= 2}


def synthesize_2code_confusion_pairs(
    sentences: Sequence[str], char_to_c2: dict[str, str], c2_to_chars: dict[str, list[str]],
    target_pairs: int = 100_000, seed: int = 42, multi_sub_prob: float = 0.35,
    extra_sentences: Sequence[str] | None = None, extra_prob: float = 0.55,
) -> list[tuple[str, str]]:
    if (not sentences and not extra_sentences) or not c2_to_chars:
        return []
    rng, pairs, n_sents, n_extra, attempts, skip = random.Random(seed), [], len(sentences), len(extra_sentences or ()), 0, ("你", "您", "他", "她", "它")
    while len(pairs) < target_pairs and attempts < target_pairs * 4:
        attempts += 1
        use_extra = n_extra > 0 and (n_sents == 0 or rng.random() < extra_prob)
        s = extra_sentences[rng.randrange(n_extra)] if use_extra else sentences[rng.randrange(n_sents)]  # type: ignore[index]
        if not (rep := [i for i, ch in enumerate(s) if (c2 := char_to_c2.get(ch)) is not None and c2 in c2_to_chars and ch not in skip]):
            continue
        k_subs = 2 if (len(rep) >= 3 and rng.random() < multi_sub_prob) else 1
        chars, changed = list(s), False
        for pos in rng.sample(rep, k=min(k_subs, len(rep))):
            orig = chars[pos]
            if alts := [c for c in c2_to_chars[char_to_c2[orig]][:5] if c != orig and c not in ("你", "您")]:
                chars[pos] = alts[0] if rng.random() < 0.65 else rng.choice(alts)
                changed = True
        if changed:
            pairs.append((s, "".join(chars)))
    return pairs


def parse_expected_alts(expected_field: Any) -> set[str]:
    items = [expected_field] if isinstance(expected_field, str) else list(expected_field or [])
    return {ns for item in items for alt in str(item).split("|") if (ns := strip_spaces(alt))}


def is_context_free_symmetric_pair(a_cmp: str, b_cmp: str) -> bool:
    if len(a_cmp) != len(b_cmp) or a_cmp == b_cmp:
        return False
    diffs = [(ca, cb) for ca, cb in zip(a_cmp, b_cmp) if ca != cb]
    return bool(diffs) and all(any(ca in grp and cb in grp for grp in _SYMMETRY_GROUPS) for ca, cb in diffs)


def is_unlocked_jx_ni_nin_flip(cand0: dict[str, Any], cand_j: dict[str, Any]) -> bool:
    t0, tj = strip_spaces(str(cand0.get("text", ""))), strip_spaces(str(cand_j.get("text", "")))
    if len(t0) != len(tj) or t0 == tj:
        return False
    diffs = [(a, b) for a, b in zip(t0, tj) if a != b]
    return bool(diffs) and all(d == ("你", "您") for d in diffs) and float(cand0.get("channel_score", 0.0)) >= float(cand_j.get("channel_score", 0.0)) + 0.05


def char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def wilson_95_ci(hits: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    n, z = float(total), 1.959963984540054
    p, z2 = hits / n, z * z
    denom = 1.0 + z2 / n
    center, margin = (p + z2 / (2.0 * n)) / denom, (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


class HuggingFaceCausalScorer:
    """Exact token-level causal-LM sequence scorer with row-chunked FP32 logsumexp."""

    def __init__(
        self, model_id: str, dtype_name: str = "auto", device_name: str = "auto",
        load_in_4bit: bool = False, trust_remote_code: bool = False, prefetch_snapshot: bool = False,
    ) -> None:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        self._torch, self.model_id = torch, model_id
        self.device = ("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")) if device_name == "auto" else device_name

        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        if dtype_name == "auto":
            if self.device == "cuda":
                bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8)
                self.torch_dtype = torch.bfloat16 if bf16_ok else torch.float16
            else:
                self.torch_dtype = torch.float16 if self.device == "mps" else torch.float32
        elif dtype_name in dtype_map:
            self.torch_dtype = dtype_map[dtype_name]
        else:
            raise ValueError(f"Unsupported --dtype {dtype_name!r}")

        source_id = model_id
        if prefetch_snapshot and not Path(model_id).exists():
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
            source_id = snapshot_download(repo_id=model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(source_id, trust_remote_code=trust_remote_code)
        pad_id = self.tokenizer.pad_token_id
        self.pad_id = int(pad_id if pad_id is not None else (self.tokenizer.eos_token_id or 0))

        kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code, "low_cpu_mem_usage": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.torch_dtype)
            kwargs["device_map"] = "auto"
        else:
            kwargs["dtype"] = self.torch_dtype
            if self.device == "cuda":
                kwargs["device_map"] = "auto"

        try:
            self.model = AutoModelForCausalLM.from_pretrained(source_id, **kwargs)
        except TypeError:
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(source_id, **kwargs)
        if not load_in_4bit and "device_map" not in kwargs:
            self.model.to(self.device)
        self.model.eval()
        self.input_device = next(self.model.parameters()).device
        print(f"[Teacher] Loaded {model_id!r} in {time.perf_counter() - t0:.2f}s (device={self.input_device}, dtype={self.torch_dtype}, 4bit={load_in_4bit})", flush=True)

    def encode_plain(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False)) if text else []

    def encode_prefix(self, text: str) -> list[int]:
        plain, bos = self.encode_plain(text), self.tokenizer.bos_token_id
        if bos is not None:
            with_sp = list(self.tokenizer.encode(text, add_special_tokens=True))
            if with_sp and with_sp[0] == int(bos) and (not plain or plain[0] != int(bos)):
                return [int(bos)] + plain
            if not plain:
                return [int(bos)]
        if not plain:
            raise ValueError(f"Context prefix {text!r} produced 0 tokens and tokenizer has no BOS")
        return plain

    def score_batch_tuples(
        self, items: Sequence[tuple[str, str, str, bool]], closure_token: str = "。",
        batch_size: int = 64, none_when_no_closure: bool = False,
    ) -> dict[str, tuple[float, float | None]]:
        if not items:
            return {}
        torch = self._torch
        if not (closure_ids := self.encode_plain(closure_token)):
            raise ValueError(f"Closure token {closure_token!r} tokenized to 0 tokens")

        prefix_cache: dict[str, list[int]] = {}
        prepared = []
        for key, ctx_prefix, cand_text, need_closure in items:
            p_ids = prefix_cache.get(ctx_prefix) or prefix_cache.setdefault(ctx_prefix, self.encode_prefix(ctx_prefix))
            c_ids, e_ids = self.encode_plain(cand_text), (closure_ids if need_closure else [])
            seq = p_ids + c_ids + e_ids
            prepared.append((len(seq), key, seq, len(p_ids), len(c_ids), len(e_ids), need_closure))
        prepared.sort(key=lambda it: it[0])

        results: dict[str, tuple[float, float | None]] = {}
        cur_bs, cursor, total = max(1, batch_size), 0, len(prepared)
        with torch.inference_mode():
            while cursor < total:
                sub = prepared[cursor : min(cursor + cur_bs, total)]
                bsz, max_len = len(sub), sub[-1][0]
                if max_len <= 1:
                    for _, k, _, _, _, _, need_eos in sub:
                        results[k] = (0.0, 0.0 if need_eos else (None if none_when_no_closure else 0.0))
                    cursor += bsz
                    continue
                try:
                    inp = torch.full((bsz, max_len), self.pad_id, dtype=torch.long, device=self.input_device)
                    attn = torch.zeros((bsz, max_len), dtype=torch.long, device=self.input_device)
                    for r, (slen, _, seq, _, _, _, _) in enumerate(sub):
                        inp[r, :slen], attn[r, :slen] = torch.tensor(seq, dtype=torch.long, device=self.input_device), 1
                    logits = self.model(input_ids=inp, attention_mask=attn, use_cache=False).logits
                    b_dim, t_dim, v_dim = logits.shape
                    flat_logits = logits.view(b_dim * t_dim, v_dim)
                    targets = torch.nn.functional.pad(inp[:, 1:], (0, 1), value=0).reshape(b_dim * t_dim, 1)
                    token_lp = torch.empty(b_dim * t_dim, dtype=torch.float32, device=logits.device)
                    for r0 in range(0, b_dim * t_dim, 2048):
                        sl = flat_logits[r0 : r0 + 2048]
                        token_lp[r0 : r0 + 2048] = sl.gather(1, targets[r0 : r0 + 2048]).squeeze(1).float() - torch.logsumexp(sl.float(), dim=-1)
                    lps_2d = token_lp.view(b_dim, t_dim)[:, :-1].cpu().tolist()
                    del logits, flat_logits, targets, token_lp, inp, attn
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        sys.last_traceback = None
                        cur_bs = max(1, cur_bs // 2)
                        if self.device == "cuda":
                            torch.cuda.empty_cache()
                        print(f"[Teacher] OOM at batch={bsz}; backing off to {cur_bs}", flush=True)
                        continue
                    raise
                for r, (_, k, _, p_len, c_len, e_len, need_eos) in enumerate(sub):
                    row_lp, c_start, e_start = lps_2d[r], p_len - 1, p_len + c_len - 1
                    cand_ll = float(sum(row_lp[c_start : c_start + c_len])) if c_len > 0 else 0.0
                    eos_lp = float(sum(row_lp[e_start : e_start + e_len])) if need_eos else (None if none_when_no_closure else 0.0)
                    results[k] = (cand_ll, eos_lp)
                cursor += bsz
        return results

    def run_preflight_probe(
        self, todo_items: Sequence[tuple[str, str, str, bool]], left_anchor: str = "。，",
        closure_token: str = "。", batch_size: int = 64, min_tflops: float = 8.0,
    ) -> float:
        torch, tflops = self._torch, 0.0
        if self.device == "cuda":
            a = torch.randn((4096, 4096), device="cuda", dtype=self.torch_dtype)
            _ = a @ a
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            for _ in range(10):
                _ = a @ a
            torch.cuda.synchronize()
            tflops = (10 * 2 * (4096**3)) / (time.perf_counter() - tp0) / 1e12
            del a
            assert tflops > min_tflops, f"Low GPU matmul throughput: {tflops:.1f} TFLOPS"

        sanity_q = [("s1", left_anchor, "盛了一碗米饭", True), ("s2", left_anchor, "成了一碗米饭", True), ("s3", left_anchor, "锁粒度过粗", True), ("s4", left_anchor, "钻粒度过粗", True)]
        s_res = self.score_batch_tuples(sanity_q, closure_token=closure_token, batch_size=8)
        assert s_res["s1"][0] > s_res["s2"][0] and s_res["s3"][0] > s_res["s4"][0], f"Sanity pair inverted: {s_res}"
        if not todo_items:
            return 0.0
        sample64 = list(todo_items[:: max(1, len(todo_items) // 64)][:64])
        _ = self.score_batch_tuples(sample64[:4], closure_token=closure_token, batch_size=batch_size)
        if self.device == "cuda":
            torch.cuda.synchronize()
        tp1 = time.perf_counter()
        s64 = self.score_batch_tuples(sample64, closure_token=closure_token, batch_size=batch_size)
        if self.device == "cuda":
            torch.cuda.synchronize()
        assert all(math.isfinite(v[0]) for v in s64.values()), "Non-finite preflight score"
        proj_min = ((time.perf_counter() - tp1) / max(1, len(sample64))) * len(todo_items) / 60.0
        print(f"[Preflight] tflops={tflops:.1f} | 64-sample ok | projected {len(todo_items):,} items: {proj_min:.2f} min", flush=True)
        return proj_min

    def close(self) -> None:
        torch = self._torch
        del self.model, self.tokenizer
        sys.last_traceback = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def score_queries_to_resumable_cache(
    queries: dict[str, tuple[str, str, bool]], cache_gz: Path, teacher_id: str,
    batch_size: int = 128, left_anchor: str = "。，", closure_token: str = "。",
    load_in_4bit: bool | None = None, probe_only: bool = False, cleanup_hf_glob: str | None = None,
) -> dict[str, list[float]]:
    import torch  # type: ignore[import-not-found]

    cache_gz.parent.mkdir(parents=True, exist_ok=True)
    partial_jsonl, scores = cache_gz.with_suffix(".partial.jsonl"), {}
    if cache_gz.exists():
        with open_maybe_gz(cache_gz, "rt") as f:
            raw = json.load(f)
        scores = raw["scores"] if isinstance(raw, dict) and "scores" in raw else raw
    elif partial_jsonl.exists():
        for line in partial_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                k, ll, elp = json.loads(line)
                scores[k] = [float(ll), float(elp)]
        print(f"[Teacher] Resumed {len(scores):,} partial scores from {partial_jsonl.name}", flush=True)

    todo = [(k, ctx, txt, ne) for k, (ctx, txt, ne) in queries.items() if k not in scores]
    if not todo and not probe_only:
        if not cache_gz.exists():
            with gzip.open(cache_gz, "wt", encoding="utf-8") as f:
                json.dump(scores, f, ensure_ascii=False)
        return scores

    todo.sort(key=lambda x: len(x[1]) + len(x[2]))
    if load_in_4bit is None and torch.cuda.is_available():
        load_in_4bit = (torch.cuda.mem_get_info()[1] < 25 * 1024**3) and any(tag in teacher_id.lower() for tag in ("9b", "14b", "32b"))

    scorer = HuggingFaceCausalScorer(teacher_id, load_in_4bit=bool(load_in_4bit), trust_remote_code=True, prefetch_snapshot=True)
    try:
        scorer.run_preflight_probe(todo, left_anchor=left_anchor, closure_token=closure_token, batch_size=batch_size)
        if probe_only:
            return scores
        t_start = last_ckpt = time.perf_counter()
        chunk = max(batch_size * 8, 1024)
        with partial_jsonl.open("a", encoding="utf-8") as pf:
            for start in range(0, len(todo), chunk):
                sub = todo[start : start + chunk]
                res = scorer.score_batch_tuples(sub, closure_token=closure_token, batch_size=batch_size)
                for k, _, _, _ in sub:
                    ll, elp = res[k]
                    scores[k] = [ll, float(elp or 0.0)]
                    pf.write(json.dumps([k, round(ll, 5), round(float(elp or 0.0), 5)], ensure_ascii=False) + "\n")
                now, done = time.perf_counter(), min(start + chunk, len(todo))
                if now - last_ckpt >= 90.0 or done == len(todo):
                    pf.flush()
                    os.fsync(pf.fileno())
                    last_ckpt = now
                    print(f"[Teacher] Scored {done:,}/{len(todo):,} ({done / len(todo) * 100:.1f}%) in {(now - t_start) / 60:.1f} min", flush=True)
        tmp_gz = cache_gz.with_suffix(cache_gz.suffix + ".tmp")
        with gzip.open(tmp_gz, "wt", encoding="utf-8") as f:
            json.dump(scores, f, ensure_ascii=False)
        os.replace(tmp_gz, cache_gz)
        partial_jsonl.unlink(missing_ok=True)
    finally:
        scorer.close()
        if cleanup_hf_glob and shutil.disk_usage("/").free < 45 * 1024**3:
            for d in (Path.home() / ".cache" / "huggingface" / "hub").glob(cleanup_hf_glob):
                shutil.rmtree(d, ignore_errors=True)
    return scores
