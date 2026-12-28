#!/usr/bin/env python3
"""Colab Teacher Ceiling and 4-Metric Attribution Evaluator (`tiger_nbest_v1`)."""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_common import (  # noqa: E402
    HuggingFaceCausalScorer,
    ascii_lower,
    count_cjk_chars,
    is_context_free_symmetric_pair,
    open_maybe_gz,
    strip_spaces,
    wilson_95_ci,
)

SCHEMA_VERSION = "tiger_nbest_v1"
DEFAULT_TEACHER = "Qwen/Qwen3-8B-Base"
DEFAULT_LEFT_ANCHOR = "。，"
DEFAULT_CLOSURE_TOKEN = "。"
DEFAULT_CLOSURE_WEIGHT = 0.50
DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_MARGIN_TAU = 0.55, 0.85, 1.80, math.inf

MARGIN_TAU_SWEEP: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, math.inf)
GRID_ALPHAS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00)
GRID_BETAS: tuple[float, ...] = (0.40, 0.60, 0.75, 0.85, 1.00, 1.15, 1.30, 1.50, 1.75, 2.00, 2.50)
GRID_GAMMAS: tuple[float, ...] = (-0.50, 0.00, 0.50, 1.00, 1.40, 1.80, 2.20, 2.60, 3.00, 3.50, 4.00)


def _try_import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]

        return np
    except ImportError:
        return None


@dataclass(slots=True)
class CandidateEntry:
    rank: int
    text: str
    text_cmp: str
    text_cmp_lower: str
    total_score: float
    lm_score: float
    channel_score: float
    has_incomplete_tail: bool
    span_kinds: list[str]
    cjk_len: int
    cand_ll: float = 0.0
    eos_lp: float = 0.0


@dataclass(slots=True)
class SentenceSnapshot:
    index: int
    category: str
    expected: list[str]
    expected_cmp: list[str]
    expected_cmp_lower: list[str]
    keystrokes: str
    code_mode: str
    app_profile: str
    stem2: bool
    has_fivegram: bool
    beam_width: int
    freeze_horizon_keys: int | None
    top_k: int
    committed_prefix: str
    left_context: str
    reported_hit_rank: int | None
    candidates: list[CandidateEntry]
    oracle_exp_cand: CandidateEntry | None = None

    @property
    def stage1_margin(self) -> float:
        return math.inf if len(self.candidates) < 2 else max(0.0, self.candidates[0].total_score - self.candidates[1].total_score)

    def matches_exact(self, cand_cmp: str) -> bool:
        return cand_cmp in self.expected_cmp

    def matches_nocase(self, cand_cmp_lower: str) -> bool:
        return cand_cmp_lower in self.expected_cmp_lower

    def stage1_hit_rank(self, max_k: int | None = None) -> int | None:
        pool = self.candidates if max_k is None else self.candidates[:max_k]
        for idx, cand in enumerate(pool):
            if cand.text_cmp in self.expected_cmp:
                return idx + 1
        return None


@dataclass(slots=True)
class DatasetBundle:
    name: str
    path: str
    rows: list[SentenceSnapshot]
    max_score_residual: float


@dataclass(frozen=True, slots=True)
class FusionParams:
    alpha: float = DEFAULT_ALPHA
    beta: float = DEFAULT_BETA
    gamma: float = DEFAULT_GAMMA
    closure_weight: float = DEFAULT_CLOSURE_WEIGHT
    margin_tau: float = DEFAULT_MARGIN_TAU
    symmetry_guard: bool = True
    symmetry_channel_margin: float = 0.25
    symmetry_max_teacher_gap: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(self.alpha, 6), "lm_scale_beta": round(self.beta, 6), "char_bonus_gamma": round(self.gamma, 6),
            "closure_weight": round(self.closure_weight, 6),
            "margin_tau": "inf" if math.isinf(self.margin_tau) else round(self.margin_tau, 6),
            "symmetry_guard": self.symmetry_guard, "symmetry_channel_margin": round(self.symmetry_channel_margin, 6),
            "symmetry_max_teacher_gap": "inf" if math.isinf(self.symmetry_max_teacher_gap) else round(self.symmetry_max_teacher_gap, 6),
        }


def _parse_expected_list(raw_expected: Any, line_no: int, path: Path) -> list[str]:
    if isinstance(raw_expected, str):
        raw_items = [raw_expected]
    elif isinstance(raw_expected, list):
        raw_items = raw_expected
    else:
        raise ValueError(f"{path}:{line_no}: 'expected' must be a list of strings")
    parsed: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise ValueError(f"{path}:{line_no}: non-string entry inside 'expected'")
        parsed.extend(cleaned for alt in item.split("|") if (cleaned := alt.strip()))
    if not parsed:
        raise ValueError(f"{path}:{line_no}: 'expected' must contain at least one target string")
    return parsed


def load_nbest_dataset(path: str | Path, score_tol: float = 0.02) -> DatasetBundle:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"N-best snapshot file not found: {p}")
    rows: list[SentenceSnapshot] = []
    max_residual = 0.0

    with open_maybe_gz(p, "rt") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc
            if (schema := obj.get("schema", SCHEMA_VERSION)) != SCHEMA_VERSION:
                raise ValueError(f"{p}:{line_no}: unsupported schema {schema!r} (expected {SCHEMA_VERSION!r})")

            expected = _parse_expected_list(obj.get("expected"), line_no, p)
            expected_cmp = [strip_spaces(s) for s in expected]
            expected_cmp_lower = [ascii_lower(s) for s in expected_cmp]
            committed_prefix = str(obj.get("committed_prefix", ""))
            left_context = str(obj.get("left_context", ""))
            raw_cands = obj.get("candidates")
            if not isinstance(raw_cands, list):
                raise ValueError(f"{p}:{line_no}: 'candidates' must be a JSON list")

            candidates: list[CandidateEntry] = []
            for c_idx, c_obj in enumerate(raw_cands):
                if not isinstance(c_obj, dict) or "text" not in c_obj:
                    raise ValueError(f"{p}:{line_no}: candidate #{c_idx + 1} missing 'text'")
                c_text = str(c_obj["text"])
                total_score, lm_score, channel_score = float(c_obj["total_score"]), float(c_obj["lm_score"]), float(c_obj["channel_score"])
                if not (math.isfinite(total_score) and math.isfinite(lm_score) and math.isfinite(channel_score)):
                    raise ValueError(f"{p}:{line_no}: candidate #{c_idx + 1} has non-finite score")
                residual = abs((lm_score + channel_score) - total_score)
                max_residual = max(max_residual, residual)
                if residual > score_tol:
                    raise ValueError(f"{p}:{line_no}: candidate #{c_idx + 1} failed score invariant [residual={residual:.6f} > tol={score_tol}]")
                sk_raw = c_obj.get("span_kinds", [])
                span_kinds = [str(sk) for sk in sk_raw] if isinstance(sk_raw, list) else []
                has_inc = bool(c_obj.get("has_incomplete_tail", False) or ("incomplete_tail" in span_kinds))
                c_cmp = strip_spaces(c_text)
                candidates.append(CandidateEntry(
                    rank=int(c_obj.get("rank", c_idx + 1)), text=c_text, text_cmp=c_cmp, text_cmp_lower=ascii_lower(c_cmp),
                    total_score=total_score, lm_score=lm_score, channel_score=channel_score,
                    has_incomplete_tail=has_inc, span_kinds=span_kinds, cjk_len=count_cjk_chars(c_text),
                ))

            if not candidates and committed_prefix:
                cp_cmp = strip_spaces(committed_prefix)
                candidates.append(CandidateEntry(1, committed_prefix, cp_cmp, ascii_lower(cp_cmp), 0.0, 0.0, 0.0, False, [], count_cjk_chars(committed_prefix)))
            candidates.sort(key=lambda c: (c.total_score, -c.rank), reverse=True)

            oracle_exp_cand = None
            if not any(c.text_cmp in expected_cmp for c in candidates):
                base_chan = candidates[0].channel_score if candidates else 0.0
                base_lm1 = candidates[0].lm_score if candidates else 0.0
                oracle_exp_cand = CandidateEntry(0, expected[0], expected_cmp[0], expected_cmp_lower[0], base_chan + base_lm1, base_lm1, base_chan, False, ["oracle_expected"], count_cjk_chars(expected[0]))

            hr = obj.get("hit_rank")
            rows.append(SentenceSnapshot(
                index=int(obj.get("index", len(rows))), category=str(obj.get("category", "general")),
                expected=expected, expected_cmp=expected_cmp, expected_cmp_lower=expected_cmp_lower,
                keystrokes=str(obj.get("keystrokes", "")), code_mode=str(obj.get("code_mode", "standard")),
                app_profile=str(obj.get("app_profile", "general")), stem2=bool(obj.get("stem2", False)),
                has_fivegram=bool(obj.get("has_fivegram", False)), beam_width=int(obj.get("beam_width", 48)),
                freeze_horizon_keys=(int(obj["freeze_horizon_keys"]) if obj.get("freeze_horizon_keys") is not None else None), top_k=int(obj.get("top_k", max(len(candidates), 1))),
                committed_prefix=committed_prefix, left_context=left_context,
                reported_hit_rank=(int(hr) if hr is not None else None), candidates=candidates, oracle_exp_cand=oracle_exp_cand,
            ))

    if not rows:
        raise ValueError(f"{p}: dataset contains 0 valid {SCHEMA_VERSION} rows")
    stem_name = p.name
    for suffix in (".jsonl.gz", ".jsonl", ".json.gz", ".json"):
        if stem_name.endswith(suffix):
            stem_name = stem_name[: -len(suffix)]
            break
    return DatasetBundle(name=stem_name, path=str(p), rows=rows, max_score_residual=max_residual)


@dataclass(slots=True)
class ScoreStats:
    unique_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    elapsed_sec: float = 0.0


def build_model_signature(teacher_id: str, load_in_4bit: bool, left_anchor: str, closure_token: str) -> str:
    return f"{teacher_id}|quant={'4bit' if load_in_4bit else 'full'}|anchor={left_anchor}|eos={closure_token}"


def load_score_cache(path: Path | None) -> dict[str, dict[str, list[float | None]]]:
    if path is None or not path.exists():
        return {}
    if path.suffix.lower() == ".pt":
        import torch  # type: ignore[import-not-found]

        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid .pt score cache structure in {path}")
        return data
    with open_maybe_gz(path, "rt") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or not isinstance(payload.get("models", {}), dict):
        raise ValueError(f"Invalid JSON score cache structure in {path}")
    return payload["models"]


def save_score_cache(path: Path | None, models_map: dict[str, dict[str, list[float | None]]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if path.suffix.lower() == ".pt":
        import torch  # type: ignore[import-not-found]

        torch.save(models_map, tmp_path)
    elif path.suffix.lower() == ".gz":
        with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
            json.dump({"schema": "tiger_teacher_cache_v1", "models": models_map}, fh, ensure_ascii=False)
    else:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump({"schema": "tiger_teacher_cache_v1", "models": models_map}, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


@dataclass(frozen=True, slots=True)
class ScoringQuery:
    cache_key: str
    context_prefix: str
    cand_text: str
    need_closure: bool


class TeacherBackend:
    def score_queries(self, queries: Sequence[ScoringQuery], closure_token: str, batch_size: int) -> dict[str, tuple[float, float | None]]:
        raise NotImplementedError


class MockTeacherBackend(TeacherBackend):
    def __init__(self, phrase_ll_overrides: dict[str, float] | None = None, eos_overrides: dict[str, float] | None = None, forbid_inference: bool = False) -> None:
        self.phrase_ll_overrides = phrase_ll_overrides or {}
        self.eos_overrides = eos_overrides or {}
        self.forbid_inference = forbid_inference
        self.calls = 0

    def score_queries(self, queries: Sequence[ScoringQuery], closure_token: str, batch_size: int) -> dict[str, tuple[float, float | None]]:
        del closure_token, batch_size
        if queries and self.forbid_inference:
            raise RuntimeError(f"MockTeacherBackend invoked on {len(queries)} uncached queries while forbid_inference=True")
        results: dict[str, tuple[float, float | None]] = {}
        for q in queries:
            self.calls += 1
            text = q.cand_text
            if text in self.phrase_ll_overrides:
                cand_ll = self.phrase_ll_overrides[text]
            else:
                cand_ll = sum(-2.35 - (((ord(ch) * 1315423911) ^ ((idx + 1) * 2654435761)) & 0xFFFFFFFF) % 600 / 1000.0 for idx, ch in enumerate(text))
            results[q.cache_key] = (cand_ll, self.eos_overrides.get(text, -0.65) if q.need_closure else None)
        return results


class HuggingFaceTeacherBackend(TeacherBackend):
    """Batched exact token-level causal-LM scorer delegating to `colab_common.HuggingFaceCausalScorer`."""

    def __init__(self, teacher_id: str, dtype_name: str = "auto", device_name: str = "auto", load_in_4bit: bool = False, trust_remote_code: bool = False, left_anchor: str = DEFAULT_LEFT_ANCHOR) -> None:
        self._left_anchor = left_anchor
        self._probed = False
        self.scorer = HuggingFaceCausalScorer(
            model_id=teacher_id, dtype_name=dtype_name, device_name=device_name,
            load_in_4bit=load_in_4bit, trust_remote_code=trust_remote_code, prefetch_snapshot=True,
        )

    def score_queries(self, queries: Sequence[ScoringQuery], closure_token: str, batch_size: int) -> dict[str, tuple[float, float | None]]:
        if not queries:
            return {}
        tuples = [(q.cache_key, q.context_prefix, q.cand_text, q.need_closure) for q in queries]
        if not self._probed and self.scorer.device == "cuda" and len(tuples) >= 16:
            self.scorer.run_preflight_probe(tuples, left_anchor=self._left_anchor, closure_token=closure_token, batch_size=batch_size)
            self._probed = True
        return self.scorer.score_batch_tuples(tuples, closure_token=closure_token, batch_size=batch_size, none_when_no_closure=True)


def populate_teacher_scores(
    bundles: Sequence[DatasetBundle], backend_factory: Callable[[], TeacherBackend],
    teacher_id: str, load_in_4bit: bool, left_anchor: str, closure_token: str, batch_size: int, cache_path: Path | None,
) -> ScoreStats:
    t0 = time.perf_counter()
    models_cache = load_score_cache(cache_path)
    model_bucket = models_cache.setdefault(build_model_signature(teacher_id, load_in_4bit, left_anchor, closure_token), {})
    unique_reqs: dict[str, tuple[str, str, bool]] = {}

    def register(ctx_prefix: str, cand: CandidateEntry) -> None:
        key = f"{ctx_prefix}\t{cand.text}" if ctx_prefix != left_anchor else cand.text
        need_eos = not cand.has_incomplete_tail
        prev = unique_reqs.get(key)
        if prev is None or (need_eos and not prev[2]):
            unique_reqs[key] = (ctx_prefix, cand.text, need_eos)

    for bundle in bundles:
        for row in bundle.rows:
            ctx_prefix = f"{left_anchor}{row.left_context}" if row.left_context else left_anchor
            for cand in row.candidates:
                register(ctx_prefix, cand)
            if row.oracle_exp_cand is not None:
                register(ctx_prefix, row.oracle_exp_cand)

    missing_queries: list[ScoringQuery] = []
    cache_hits = 0
    for key, (ctx_prefix, cand_text, need_eos) in unique_reqs.items():
        cached = model_bucket.get(key)
        if cached is not None and len(cached) == 2 and cached[0] is not None and (not need_eos or cached[1] is not None):
            cache_hits += 1
        else:
            missing_queries.append(ScoringQuery(key, ctx_prefix, cand_text, need_eos))

    if missing_queries:
        fresh = backend_factory().score_queries(missing_queries, closure_token=closure_token, batch_size=batch_size)
        for key, (cand_ll, eos_lp) in fresh.items():
            prev = model_bucket.get(key)
            merged_eos = eos_lp if eos_lp is not None else (prev[1] if prev and len(prev) == 2 else None)
            model_bucket[key] = [round(float(cand_ll), 6), round(float(merged_eos), 6) if merged_eos is not None else None]
        save_score_cache(cache_path, models_cache)

    for bundle in bundles:
        for row in bundle.rows:
            ctx_prefix = f"{left_anchor}{row.left_context}" if row.left_context else left_anchor
            targets = list(row.candidates) + ([row.oracle_exp_cand] if row.oracle_exp_cand is not None else [])
            for cand in targets:
                key = f"{ctx_prefix}\t{cand.text}" if ctx_prefix != left_anchor else cand.text
                rec = model_bucket[key]
                cand.cand_ll = float(rec[0])  # type: ignore[arg-type]
                cand.eos_lp = 0.0 if cand.has_incomplete_tail else (float(rec[1]) if rec[1] is not None else 0.0)

    return ScoreStats(unique_queries=len(unique_reqs), cache_hits=cache_hits, cache_misses=len(missing_queries), elapsed_sec=time.perf_counter() - t0)


def _teacher_ll_effective(cand: CandidateEntry, closure_weight: float) -> float:
    return cand.cand_ll if cand.has_incomplete_tail else cand.cand_ll + closure_weight * cand.eos_lp


def _is_symmetry_locked(cand0: CandidateEntry, cand_j: CandidateEntry, params: FusionParams) -> bool:
    if not params.symmetry_guard or not is_context_free_symmetric_pair(cand0.text_cmp, cand_j.text_cmp):
        return False
    if cand_j.channel_score > cand0.channel_score + params.symmetry_channel_margin:
        return False
    return (_teacher_ll_effective(cand_j, params.closure_weight) - _teacher_ll_effective(cand0, params.closure_weight)) <= params.symmetry_max_teacher_gap


def score_pool(pool: Sequence[CandidateEntry], params: FusionParams) -> list[float]:
    if not pool:
        return []
    oma = 1.0 - params.alpha
    scores = [
        c.channel_score + oma * c.lm_score + params.alpha * (params.beta * _teacher_ll_effective(c, params.closure_weight) + params.gamma * c.cjk_len)
        for c in pool
    ]
    if params.symmetry_guard and len(pool) >= 2:
        s0_cap = scores[0] - 1e-6
        for j in range(1, len(pool)):
            if scores[j] >= scores[0] and _is_symmetry_locked(pool[0], pool[j], params):
                scores[j] = s0_cap
    return scores


def calibrate_on_dev(
    dev_bundle: DatasetBundle, base_params: FusionParams, rerank_k: int = 0,
    alphas: Sequence[float] = GRID_ALPHAS, betas: Sequence[float] = GRID_BETAS, gammas: Sequence[float] = GRID_GAMMAS,
) -> tuple[FusionParams, dict[str, Any]]:
    t0 = time.perf_counter()
    rows = dev_bundle.rows
    n_rows = len(rows)
    max_m = max(1, max((len(r.candidates) if rerank_k <= 0 else min(len(r.candidates), rerank_k)) for r in rows))
    np = _try_import_numpy()
    cw = base_params.closure_weight
    best_tuple: tuple[int, int, float, float] | None = None
    best_abg = (base_params.alpha, base_params.beta, base_params.gamma)

    def reg_dist(a: float, b: float, g: float) -> float:
        return -(((a - DEFAULT_ALPHA) / 0.25) ** 2 + ((b - DEFAULT_BETA) / 0.50) ** 2 + ((g - DEFAULT_GAMMA) / 1.50) ** 2)

    if np is not None:
        neg_inf = -1e30
        c_chan = np.full((n_rows, max_m), neg_inf, dtype=np.float64)
        s_lm1, ll_t, cjk_l = np.zeros((n_rows, max_m)), np.zeros((n_rows, max_m)), np.zeros((n_rows, max_m))
        valid_mask, is_hit, sym_mask = np.zeros((n_rows, max_m), dtype=bool), np.zeros((n_rows, max_m), dtype=bool), np.zeros((n_rows, max_m), dtype=bool)
        gold_col = np.full(n_rows, -1, dtype=np.int64)

        for i, r in enumerate(rows):
            pool = r.candidates if rerank_k <= 0 else r.candidates[:rerank_k]
            for j, cand in enumerate(pool):
                c_chan[i, j], s_lm1[i, j], ll_t[i, j], cjk_l[i, j], valid_mask[i, j] = cand.channel_score, cand.lm_score, _teacher_ll_effective(cand, cw), float(cand.cjk_len), True
                if cand.text_cmp in r.expected_cmp:
                    is_hit[i, j] = True
                    if gold_col[i] < 0:
                        gold_col[i] = j
                if j >= 1 and _is_symmetry_locked(pool[0], cand, base_params):
                    sym_mask[i, j] = True

        has_sym = bool(np.any(sym_mask))
        gold_rows_idx = np.nonzero(gold_col >= 0)[0]
        gold_cols_idx = gold_col[gold_col >= 0]
        a_vec = np.asarray(alphas, dtype=np.float64)
        oma_vec = 1.0 - a_vec
        row_arange = np.arange(n_rows)[None, :]
        k8 = min(8, max_m)

        for beta in betas:
            for gamma in gammas:
                t_term = beta * ll_t + gamma * cjk_l
                scores = np.where(valid_mask[None, :, :], c_chan[None, :, :] + oma_vec[:, None, None] * s_lm1[None, :, :] + a_vec[:, None, None] * t_term[None, :, :], neg_inf)
                if has_sym:
                    scores = np.where(sym_mask[None, :, :], np.minimum(scores, scores[:, :, :1] - 1e-6), scores)
                hits_k_arr = is_hit[row_arange, np.argmax(scores, axis=2)].sum(axis=1)
                hits_8_arr = is_hit[row_arange, np.argmax(scores[:, :, :k8], axis=2)].sum(axis=1)
                if gold_rows_idx.size > 0:
                    sub = scores[:, gold_rows_idx, :]
                    m_max = np.max(sub, axis=2, keepdims=True)
                    mean_logp_arr = np.mean(scores[:, gold_rows_idx, gold_cols_idx] - (m_max.squeeze(2) + np.log(np.sum(np.exp(sub - m_max), axis=2))), axis=1)
                else:
                    mean_logp_arr = np.zeros(len(alphas), dtype=np.float64)
                for a_idx, alpha in enumerate(alphas):
                    cand_key = (int(hits_k_arr[a_idx]), int(hits_8_arr[a_idx]), round(float(mean_logp_arr[a_idx]), 6), round(reg_dist(alpha, beta, gamma), 6))
                    if best_tuple is None or cand_key > best_tuple:
                        best_tuple, best_abg = cand_key, (float(alpha), float(beta), float(gamma))
    else:
        precomp: list[tuple[list[tuple[float, float, float, int, bool, bool]], int]] = []
        for r in rows:
            pool = r.candidates if rerank_k <= 0 else r.candidates[:rerank_k]
            items, g_idx = [], -1
            for j, cand in enumerate(pool):
                hit = cand.text_cmp in r.expected_cmp
                if hit and g_idx < 0:
                    g_idx = j
                items.append((cand.channel_score, cand.lm_score, _teacher_ll_effective(cand, cw), cand.cjk_len, hit, j >= 1 and _is_symmetry_locked(pool[0], cand, base_params)))
            precomp.append((items, g_idx))

        for beta in betas:
            for gamma in gammas:
                for alpha in alphas:
                    oma, hits_k, hits_8, logp_sum, gold_cnt = 1.0 - alpha, 0, 0, 0.0, 0
                    for items, g_idx in precomp:
                        if not items:
                            continue
                        s_list = [ch_s + oma * lm1_s + alpha * (beta * llt + gamma * cjk_n) for ch_s, lm1_s, llt, cjk_n, _, _ in items]
                        s0_cap = s_list[0] - 1e-6
                        for j in range(1, len(s_list)):
                            if items[j][5] and s_list[j] >= s_list[0]:
                                s_list[j] = s0_cap
                        hits_k += int(items[max(range(len(s_list)), key=s_list.__getitem__)][4])
                        hits_8 += int(items[max(range(min(8, len(s_list))), key=s_list.__getitem__)][4])
                        if g_idx >= 0:
                            m_max = max(s_list)
                            logp_sum += s_list[g_idx] - (m_max + math.log(sum(math.exp(v - m_max) for v in s_list)))
                            gold_cnt += 1
                    cand_key = (hits_k, hits_8, round(logp_sum / gold_cnt if gold_cnt else 0.0, 6), round(reg_dist(alpha, beta, gamma), 6))
                    if best_tuple is None or cand_key > best_tuple:
                        best_tuple, best_abg = cand_key, (float(alpha), float(beta), float(gamma))

    tuned_no_gate = dataclasses.replace(base_params, alpha=best_abg[0], beta=best_abg[1], gamma=best_abg[2], margin_tau=math.inf)
    pareto_dev = compute_margin_pareto(dev_bundle, tuned_no_gate, rerank_k=rerank_k)
    full_hits = pareto_dev[-1]["hits_top_k"]
    calibrated_tau = next((p["tau_float"] for p in pareto_dev if p["tau_float"] > 0.0 and p["hits_top_k"] >= full_hits), math.inf)
    tuned = dataclasses.replace(tuned_no_gate, margin_tau=calibrated_tau)
    return tuned, {
        "calibrated_on": dev_bundle.name, "dev_sentences": n_rows,
        "grid_points_evaluated": len(alphas) * len(betas) * len(gammas), "vectorized_numpy": np is not None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "best_dev_hits_top_k": best_tuple[0] if best_tuple else 0,
        "best_dev_hits_top_8": best_tuple[1] if best_tuple else 0,
        "calibrated_params": tuned.to_dict(),
    }


def compute_margin_pareto(bundle: DatasetBundle, params: FusionParams, rerank_k: int = 0, taus: Sequence[float] = MARGIN_TAU_SWEEP) -> list[dict[str, Any]]:
    rows = bundle.rows
    n = len(rows)
    ungated = dataclasses.replace(params, margin_tau=math.inf)
    s1_hits, r8_hits, rk_hits, margins, multi = [], [], [], [], []
    for r in rows:
        cands = r.candidates
        if not cands:
            s1_hits.append(False); r8_hits.append(False); rk_hits.append(False); margins.append(math.inf); multi.append(False)
            continue
        s1_hits.append(r.matches_exact(cands[0].text_cmp))
        margins.append(r.stage1_margin)
        multi.append(len(cands) >= 2)
        p8, pk = cands[:8], (cands if rerank_k <= 0 else cands[:rerank_k])
        sc8, sck = score_pool(p8, ungated), score_pool(pk, ungated)
        r8_hits.append(r.matches_exact(p8[max(range(len(sc8)), key=sc8.__getitem__)].text_cmp))
        rk_hits.append(r.matches_exact(pk[max(range(len(sck)), key=sck.__getitem__)].text_cmp))

    cur_hits = sum(s1_hits)
    full_gain_k = sum(rk_hits) - cur_hits
    pareto: list[dict[str, Any]] = []
    for tau in taus:
        esc = hits8 = hitsk = 0
        for i in range(n):
            if multi[i] and ((tau > 0.0 and math.isinf(tau)) or margins[i] < tau):
                esc += 1
                hits8 += int(r8_hits[i])
                hitsk += int(rk_hits[i])
            elif s1_hits[i]:
                hits8 += 1
                hitsk += 1
        gain_k = hitsk - cur_hits
        gain_ret = (gain_k / full_gain_k * 100.0) if full_gain_k > 0 else (100.0 if full_gain_k == 0 and gain_k >= 0 else 0.0)
        esc_pct = (esc / n * 100.0) if n > 0 else 0.0
        pareto.append({
            "tau": "inf" if math.isinf(tau) else round(tau, 2), "tau_float": tau,
            "escalated": esc, "total": n, "escalated_pct": round(esc_pct, 2), "skipped_0us_pct": round(100.0 - esc_pct, 2),
            "hits_top_8": hits8, "acc_top_8": round(hits8 / max(1, n), 6),
            "hits_top_k": hitsk, "acc_top_k": round(hitsk / max(1, n), 6),
            "delta_acc_top_k": round(gain_k / max(1, n), 6), "gain_retained_pct": round(gain_ret, 2),
        })
    return pareto


def evaluate_dataset(
    bundle: DatasetBundle, params: FusionParams, rerank_k: int = 0,
    max_examples: int = 5, mode_label: str = "dev_calibrated", is_oracle_upper_bound: bool = False,
) -> dict[str, Any]:
    rows = bundle.rows
    n = len(rows)
    ungated = dataclasses.replace(params, margin_tau=math.inf)
    cur1 = cur1_nc = hit5 = hit8 = hitk = rr8 = rr8_nc = rrk = rrk_nc = gatedk = gated_esc = orc_exp = pure_k = pure_orc = 0
    wins = regs = rec_miss = rec_resc = bayes_fl = prior_lk = sym_saves = 0
    by_cat: dict[str, dict[str, int]] = {}
    b_wins, b_rec, b_bayes, b_regs = [], [], [], []
    eff_k_max = max((len(r.candidates) if rerank_k <= 0 else min(len(r.candidates), rerank_k)) for r in rows)

    for r in rows:
        cat_acc = by_cat.setdefault(r.category, {"n": 0, "cur1": 0, "hit8": 0, "hitk": 0, "rerank8": 0, "rerankk": 0, "oracle_exp": 0})
        cat_acc["n"] += 1
        poolk = r.candidates if rerank_k <= 0 else r.candidates[:rerank_k]
        pool8 = r.candidates[:8]
        if not poolk:
            rec_miss += 1
            continue

        s1_top = poolk[0]
        s1_ok = r.matches_exact(s1_top.text_cmp)
        cur1 += int(s1_ok)
        cat_acc["cur1"] += int(s1_ok)
        cur1_nc += int(r.matches_nocase(s1_top.text_cmp_lower))

        rk_full = r.stage1_hit_rank(max_k=len(poolk))
        hit5 += int(rk_full is not None and rk_full <= 5)
        if rk_full is not None and rk_full <= 8:
            hit8 += 1
            cat_acc["hit8"] += 1
        if rk_full is not None:
            hitk += 1
            cat_acc["hitk"] += 1

        sc8 = score_pool(pool8, ungated)
        c8 = pool8[max(range(len(sc8)), key=sc8.__getitem__)]
        if r.matches_exact(c8.text_cmp):
            rr8 += 1
            cat_acc["rerank8"] += 1
        rr8_nc += int(r.matches_nocase(c8.text_cmp_lower))

        sck = score_pool(poolk, ungated)
        ck = poolk[max(range(len(sck)), key=sck.__getitem__)]
        rk_ok = r.matches_exact(ck.text_cmp)
        if rk_ok:
            rrk += 1
            cat_acc["rerankk"] += 1
        rrk_nc += int(r.matches_nocase(ck.text_cmp_lower))

        if params.symmetry_guard and s1_ok and rk_ok:
            ns_sc = score_pool(poolk, dataclasses.replace(ungated, symmetry_guard=False))
            if not r.matches_exact(poolk[max(range(len(ns_sc)), key=ns_sc.__getitem__)].text_cmp):
                sym_saves += 1

        margin = r.stage1_margin
        if len(poolk) >= 2 and ((params.margin_tau > 0.0 and math.isinf(params.margin_tau)) or margin < params.margin_tau):
            gated_esc += 1
            gatedk += int(rk_ok)
        else:
            gatedk += int(s1_ok)

        pure_sc_k = [_teacher_ll_effective(c, params.closure_weight) for c in poolk]
        idx_pure_k = max(range(len(pure_sc_k)), key=pure_sc_k.__getitem__)
        pure_k_ok = r.matches_exact(poolk[idx_pure_k].text_cmp)
        pure_k += int(pure_k_ok)

        oracle_pool = poolk if (rk_full is not None or r.oracle_exp_cand is None) else (list(poolk) + [r.oracle_exp_cand])
        orc_sc = score_pool(oracle_pool, ungated)
        oracle_ok = r.matches_exact(oracle_pool[max(range(len(orc_sc)), key=orc_sc.__getitem__)].text_cmp)
        if oracle_ok:
            orc_exp += 1
            cat_acc["oracle_exp"] += 1
        pure_orc_sc = [_teacher_ll_effective(c, params.closure_weight) for c in oracle_pool]
        pure_orc += int(r.matches_exact(oracle_pool[max(range(len(pure_orc_sc)), key=pure_orc_sc.__getitem__)].text_cmp))

        m_val = None if math.isinf(margin) else round(margin, 3)
        ll_diff = round(_teacher_ll_effective(ck, params.closure_weight) - _teacher_ll_effective(s1_top, params.closure_weight), 3)
        if not s1_ok and rk_ok:
            wins += 1
            if len(b_wins) < max_examples:
                b_wins.append({"index": r.index, "category": r.category, "expected": "|".join(r.expected), "stage1_top1": s1_top.text, "teacher_top1": ck.text, "stage1_gold_rank": rk_full, "stage1_margin": m_val, "teacher_ll_gain": ll_diff})
        elif s1_ok and not rk_ok:
            regs += 1
            if len(b_regs) < max_examples:
                b_regs.append({"index": r.index, "category": r.category, "expected": "|".join(r.expected), "stage1_top1": s1_top.text, "teacher_top1": ck.text, "stage1_margin": m_val, "teacher_ll_diff": ll_diff})

        if rk_full is None:
            rec_miss += 1
            rec_resc += int(oracle_ok)
            if len(b_rec) < max_examples:
                b_rec.append({"index": r.index, "category": r.category, "expected": "|".join(r.expected), "stage1_top1": s1_top.text, "oracle_rescues_if_in_pool": oracle_ok, "keystrokes": r.keystrokes})
        elif not rk_ok:
            if not pure_k_ok:
                bayes_fl += 1
                if len(b_bayes) < max_examples:
                    pw = poolk[idx_pure_k]
                    b_bayes.append({
                        "index": r.index, "category": r.category, "expected": "|".join(r.expected),
                        "gold_stage1_rank": rk_full, "stage1_top1": s1_top.text, "teacher_top1": ck.text, "pure_teacher_top1": pw.text,
                        "teacher_ll_gold_minus_winner": round(_teacher_ll_effective(poolk[rk_full - 1], params.closure_weight) - _teacher_ll_effective(pw, params.closure_weight), 3),
                    })
            else:
                prior_lk += 1

    denom = max(1, n)
    ci_cur = wilson_95_ci(cur1, n)
    ci_rk = wilson_95_ci(rrk, n)
    cat_rows = [
        {
            "category": cn, "cases": st["n"], "cur_at_1": round(st["cur1"] / max(1, st["n"]), 6),
            "hit_at_8": round(st["hit8"] / max(1, st["n"]), 6), "hit_at_k": round(st["hitk"] / max(1, st["n"]), 6),
            "t_rerank_at_8": round(st["rerank8"] / max(1, st["n"]), 6), "t_rerank_at_k": round(st["rerankk"] / max(1, st["n"]), 6),
            "t_oracle_exp": round(st["oracle_exp"] / max(1, st["n"]), 6), "rerank_gain_at_k": round((st["rerankk"] - st["cur1"]) / max(1, st["n"]), 6),
        }
        for cn, st in sorted(by_cat.items())
    ]
    sr = rows[0]
    snapshot_meta: dict[str, Any] = {"code_mode": sr.code_mode, "app_profile": sr.app_profile, "stem2": sr.stem2, "has_fivegram": sr.has_fivegram, "beam_width": sr.beam_width, "max_score_residual": round(bundle.max_score_residual, 6)}
    if sr.freeze_horizon_keys is not None:
        snapshot_meta["freeze_horizon_keys"] = sr.freeze_horizon_keys
    return {
        "dataset": bundle.name, "path": bundle.path, "mode": mode_label, "is_oracle_upper_bound": is_oracle_upper_bound,
        "sentences": n, "pool_k": eff_k_max,
        "snapshot_meta": snapshot_meta,
        "params": params.to_dict(),
        "metrics": {
            "cur_at_1_hits": cur1, "cur_at_1": round(cur1 / denom, 6), "cur_at_1_wilson95": [round(ci_cur[0], 6), round(ci_cur[1], 6)],
            "cur_at_1_nocase": round(cur1_nc / denom, 6), "hit_at_5_hits": hit5, "hit_at_5": round(hit5 / denom, 6),
            "hit_at_8_hits": hit8, "hit_at_8": round(hit8 / denom, 6), "hit_at_k_hits": hitk, "hit_at_k": round(hitk / denom, 6),
            "t_rerank_at_8_hits": rr8, "t_rerank_at_8": round(rr8 / denom, 6), "t_rerank_at_8_nocase": round(rr8_nc / denom, 6),
            "t_rerank_at_k_hits": rrk, "t_rerank_at_k": round(rrk / denom, 6), "t_rerank_at_k_wilson95": [round(ci_rk[0], 6), round(ci_rk[1], 6)],
            "t_rerank_at_k_nocase": round(rrk_nc / denom, 6), "t_gated_at_k_hits": gatedk, "t_gated_at_k": round(gatedk / denom, 6),
            "gated_escalated_pct": round(gated_esc / denom * 100.0, 2), "t_oracle_exp_hits": orc_exp, "t_oracle_exp": round(orc_exp / denom, 6),
            "t_pure_teacher_at_k": round(pure_k / denom, 6), "t_pure_teacher_oracle_exp": round(pure_orc / denom, 6),
        },
        "decomposition": {
            "rerank_gain_at_8": round((rr8 - cur1) / denom, 6), "rerank_gain_at_k": round((rrk - cur1) / denom, 6),
            "rerank_wins": wins, "rerank_regressions": regs, "recall_gap_count": rec_miss, "recall_gap": round(rec_miss / denom, 6),
            "recall_gap_oracle_rescuable_count": rec_resc, "in_pool_unrecovered_count": hitk - rrk,
            "bayes_floor_count": bayes_fl, "bayes_floor": round(bayes_fl / denom, 6),
            "prior_locked_count": prior_lk, "prior_locked": round(prior_lk / denom, 6), "symmetry_guard_saves": sym_saves,
        },
        "by_category": cat_rows, "margin_pareto": compute_margin_pareto(bundle, ungated, rerank_k=rerank_k),
        "examples": {"teacher_recovered_wins": b_wins, "recall_misses": b_rec, "bayes_floor_disagreements": b_bayes, "teacher_regressions": b_regs},
    }


def _pct(val: float) -> str:
    return f"{val * 100.0:6.2f}%"


def _signed_pp(val: float) -> str:
    return f"{'+' if val >= 0 else ''}{val * 100.0:.2f}pp"


def print_overview_table(title: str, reports: Sequence[dict[str, Any]]) -> None:
    if not reports:
        return
    k = reports[0]["pool_k"]
    print(f"\n=== {title} ===")
    header = f"{'Dataset':<22} {'N':>5} {'Cur@1':>8} {'Hit@8':>8} {f'Hit@{k}':>8} {'T_Rer@8':>8} {f'T_Rer@{k}':>8} {'T_Orc+E':>8} {'Gain@K':>8} {'RecGap':>7} {'BayesFl':>8}"
    print(header + "\n" + "-" * len(header))
    for rep in reports:
        m, d = rep["metrics"], rep["decomposition"]
        print(f"{rep['dataset']:<22} {rep['sentences']:>5d} {_pct(m['cur_at_1']):>8} {_pct(m['hit_at_8']):>8} {_pct(m['hit_at_k']):>8} {_pct(m['t_rerank_at_8']):>8} {_pct(m['t_rerank_at_k']):>8} {_pct(m['t_oracle_exp']):>8} {_signed_pp(d['rerank_gain_at_k']):>8} {_pct(d['recall_gap']):>7} {_pct(d['bayes_floor']):>8}")


def print_detailed_report(rep: dict[str, Any], show_examples: int) -> None:
    meta, m, d, p, k = rep["snapshot_meta"], rep["metrics"], rep["decomposition"], rep["params"], rep["pool_k"]
    tag = " [ORACLE GRID UPPER BOUND - IN-SPLIT TUNED, NOT BLIND HOLDOUT!]" if rep["is_oracle_upper_bound"] else f" [{rep['mode']}]"
    print(f"\n--- Dataset: {rep['dataset']} ({rep['sentences']} sentences){tag} ---")
    freeze_str = f", freeze={meta['freeze_horizon_keys']}" if "freeze_horizon_keys" in meta else ""
    print(f"Snapshot   : code_mode={meta['code_mode']}, profile={meta['app_profile']}, stem2={meta['stem2']}, fivegram={meta['has_fivegram']}, beam={meta['beam_width']}{freeze_str}, K={k}")
    print(f"Params     : alpha={p['alpha']}, beta={p['lm_scale_beta']}, gamma={p['char_bonus_gamma']}, eos_w={p['closure_weight']}, tau={p['margin_tau']}, sym_guard={p['symmetry_guard']}")
    print(f"Stage-1    : Cur@1={_pct(m['cur_at_1']).strip()} (no-case {_pct(m['cur_at_1_nocase']).strip()}) | Hit@5={_pct(m['hit_at_5']).strip()} | Hit@8={_pct(m['hit_at_8']).strip()} | Hit@{k}={_pct(m['hit_at_k']).strip()}")
    print(f"Teacher    : T_Rerank@8={_pct(m['t_rerank_at_8']).strip()} ({_signed_pp(d['rerank_gain_at_8'])}) | T_Rerank@{k}={_pct(m['t_rerank_at_k']).strip()} ({_signed_pp(d['rerank_gain_at_k'])}, +{d['rerank_wins']}W/-{d['rerank_regressions']}L) | T_Oracle+Exp={_pct(m['t_oracle_exp']).strip()}")
    print(f"Attribution: Recall_Gap={d['recall_gap_count']} ({_pct(d['recall_gap']).strip()}, {d['recall_gap_oracle_rescuable_count']} rescuable) | Bayes_Floor={d['bayes_floor_count']} ({_pct(d['bayes_floor']).strip()}) | Prior_Locked={d['prior_locked_count']} | SymGuard_Saves={d['symmetry_guard_saves']}")
    if len(rep["by_category"]) > 1:
        print(f"\n  [Category Breakdown - {rep['dataset']}]\n  {'Category':<20} {'N':>5} {'Cur@1':>8} {'Hit@8':>8} {f'Hit@{k}':>8} {'T_Rer@8':>8} {f'T_Rer@{k}':>8} {'Gain@K':>8}")
        for c in rep["by_category"]:
            print(f"  {c['category']:<20} {c['cases']:>5d} {_pct(c['cur_at_1']):>8} {_pct(c['hit_at_8']):>8} {_pct(c['hit_at_k']):>8} {_pct(c['t_rerank_at_8']):>8} {_pct(c['t_rerank_at_k']):>8} {_signed_pp(c['rerank_gain_at_k']):>8}")
    print(f"\n  [Margin-Gate Pareto Curve (ds = s1 - s2 < tau) - {rep['dataset']}]\n  {'tau':>6} {'Escalated':>12} {'Esc%':>7} {'Skip@0us':>9} {'Acc@1(Top8)':>12} {f'Acc@1(Top{k})':>12} {'dAcc@K':>9} {'GainRet%':>9}")
    for pt in rep["margin_pareto"]:
        esc_s = f"{pt['escalated']}/{pt['total']}"
        print(f"  {str(pt['tau']):>6} {esc_s:>12} {pt['escalated_pct']:>6.2f}% {pt['skipped_0us_pct']:>8.2f}% {_pct(pt['acc_top_8']):>12} {_pct(pt['acc_top_k']):>12} {_signed_pp(pt['delta_acc_top_k']):>9} {pt['gain_retained_pct']:>8.1f}%")
    if show_examples <= 0:
        return
    exs = rep["examples"]
    for label, key, fmt_fn in (
        ("Teacher-Recovered Wins", "teacher_recovered_wins", lambda e: f"    #{e['index']} [{e['category']}] Stage1 #1={e['stage1_top1']!r} -> Teacher #1={e['teacher_top1']!r} (was #{e['stage1_gold_rank']}, ds1={e['stage1_margin']}, dll={e['teacher_ll_gain']:+.2f})"),
        (f"Stage-1 Recall Misses (not in Top-{k})", "recall_misses", lambda e: f"    #{e['index']} [{e['category']}] exp={e['expected']!r} | Stage1 #1={e['stage1_top1']!r} | {'Oracle=WIN' if e['oracle_rescues_if_in_pool'] else 'Oracle=MISS'} | keys={e['keystrokes']}"),
        ("Bayes Floor Disagreements", "bayes_floor_disagreements", lambda e: f"    #{e['index']} [{e['category']}] exp={e['expected']!r} (Stage1 #{e['gold_stage1_rank']}) | Teacher #1={e['teacher_top1']!r} (pure={e['pure_teacher_top1']!r}, ll_diff={e['teacher_ll_gold_minus_winner']:+.2f})"),
        ("Teacher Regressions", "teacher_regressions", lambda e: f"    #{e['index']} [{e['category']}] exp={e['expected']!r} | Stage1 #1={e['stage1_top1']!r} -> Flipped={e['teacher_top1']!r} (ds1={e['stage1_margin']}, dll={e['teacher_ll_diff']:+.2f})"),
    ):
        if exs[key]:
            print(f"\n  [Examples: {label}]")
            for item in exs[key]:
                print(fmt_fn(item))


def run_evaluation_pipeline(
    dev_path: str | None, eval_paths: Sequence[str], teacher_id: str, backend_factory: Callable[[], TeacherBackend],
    load_in_4bit: bool = False, batch_size: int = 32, left_anchor: str = DEFAULT_LEFT_ANCHOR,
    closure_token: str = DEFAULT_CLOSURE_TOKEN, base_params: FusionParams = FusionParams(),
    enable_grid_search: bool = True, rerank_k: int = 0, score_tol: float = 0.02, cache_path: Path | None = None,
    show_examples: int = 5, out_json_path: Path | None = None, quiet: bool = False,
) -> dict[str, Any]:
    dev_bundle = load_nbest_dataset(dev_path, score_tol=score_tol) if dev_path else None
    eval_bundles = [load_nbest_dataset(p, score_tol=score_tol) for p in eval_paths]
    all_bundles = ([dev_bundle] if dev_bundle is not None else []) + eval_bundles
    if not all_bundles:
        raise ValueError("At least one of --dev or --eval must be provided")

    score_stats = populate_teacher_scores(all_bundles, backend_factory, teacher_id, load_in_4bit, left_anchor, closure_token, batch_size, cache_path)
    if not quiet:
        print(f"[Scores] Teacher={teacher_id} | unique_seqs={score_stats.unique_queries} (cache_hits={score_stats.cache_hits}, gpu_scored={score_stats.cache_misses}) in {score_stats.elapsed_sec:.2f}s")

    calibration_meta, dev_report, oracle_reports = None, None, []
    if dev_bundle is not None:
        if enable_grid_search:
            active_params, calibration_meta = calibrate_on_dev(dev_bundle, base_params=base_params, rerank_k=rerank_k)
            primary_mode = "dev_calibrated"
            if not quiet:
                print(f"[Calibration] Tuned on --dev ({dev_bundle.name}, N={len(dev_bundle.rows)}) -> alpha={active_params.alpha}, beta={active_params.beta}, gamma={active_params.gamma}, tau={active_params.margin_tau}")
        else:
            active_params, primary_mode = base_params, "fixed_manual_with_dev"
        dev_report = evaluate_dataset(dev_bundle, params=active_params, rerank_k=rerank_k, max_examples=show_examples, mode_label=f"{primary_mode}_dev_split")
        eval_reports = [evaluate_dataset(b, params=active_params, rerank_k=rerank_k, max_examples=show_examples, mode_label="blind_holdout_from_dev") for b in eval_bundles]
    else:
        active_params, primary_mode = base_params, "fixed_defaults"
        eval_reports = [evaluate_dataset(b, params=active_params, rerank_k=rerank_k, max_examples=show_examples, mode_label="fixed_defaults_zero_tuning") for b in eval_bundles]
        if enable_grid_search:
            for b in eval_bundles:
                oracle_params, _ = calibrate_on_dev(b, base_params=base_params, rerank_k=rerank_k)
                oracle_reports.append(evaluate_dataset(b, params=oracle_params, rerank_k=rerank_k, max_examples=0, mode_label="ORACLE_GRID_UPPER_BOUND", is_oracle_upper_bound=True))

    if not quiet:
        if dev_report is not None:
            print_overview_table("Dev Calibration Split Summary", [dev_report])
        if eval_reports:
            print_overview_table("Blind Holdout Evaluation Summary (Frozen Dev Hyperparameters)" if dev_bundle is not None else "Evaluation Summary [FIXED DEFAULT PARAMS - ZERO HOLDOUT TUNING]", eval_reports)
        if oracle_reports:
            print("\nWARNING: [ORACLE GRID UPPER BOUND] --dev was NOT provided. Do NOT report these as blind holdout numbers!")
            print_overview_table("[ORACLE GRID UPPER BOUND] In-Split Ceiling", oracle_reports)
        if dev_report is not None:
            print_detailed_report(dev_report, show_examples=show_examples)
        for rep in eval_reports:
            print_detailed_report(rep, show_examples=show_examples)

    full_payload: dict[str, Any] = {
        "schema": "tiger_teacher_ceiling_report_v1", "timestamp_unix": int(time.time()), "teacher": teacher_id,
        "load_in_4bit": load_in_4bit, "left_anchor": left_anchor, "closure_token": closure_token,
        "primary_mode": primary_mode, "score_stats": dataclasses.asdict(score_stats), "calibration": calibration_meta,
        "active_params": active_params.to_dict(), "dev_report": dev_report, "eval_reports": eval_reports,
    }
    if oracle_reports:
        full_payload["oracle_in_split_upper_bound"] = oracle_reports
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if not quiet:
            print(f"\n[Report] Wrote JSON report to {out_json_path}")
    return full_payload


def _make_cand(rank: int, text: str, lm_score: float, channel_score: float, has_incomplete_tail: bool = False, span_kinds: list[str] | None = None) -> dict[str, Any]:
    return {
        "rank": rank, "text": text, "total_score": round(lm_score + channel_score, 6),
        "lm_score": round(lm_score, 6), "channel_score": round(channel_score, 6),
        "has_incomplete_tail": has_incomplete_tail,
        "span_kinds": span_kinds or (["primary2", "incomplete_tail"] if has_incomplete_tail else ["primary2"]),
    }


def _make_row(index: int, category: str, expected: list[str], keystrokes: str, hit_rank: int | None, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION, "index": index, "category": category, "expected": expected,
        "keystrokes": keystrokes, "code_mode": "standard", "app_profile": "general", "stem2": False,
        "has_fivegram": False, "beam_width": 48, "top_k": 16,
        "committed_prefix": "", "hit_rank": hit_rank, "candidates": candidates,
    }


def run_self_test() -> None:
    phrase_lls = {
        "早上起来选喝一杯温水": -27.5, "早上起来先喝一杯温水": -17.2,
        "我们需要重够这个模块": -28.0, "我们需要重构这个模块": -16.8,
        "今天下午三点开会": -14.5, "今天下午三点开回": -26.0,
        "请把配置文件发给我": -16.2, "请把配制文件发给我": -25.8,
        "打开终端运行测试": -15.4, "打开终端运形测试": -27.0,
        "用 github 提交代码": -22.5, "用 GitHub 提交代码": -15.8,
        "代码评审通过之后合并": -16.9, "代码评深通过之后合并": -27.4,
        "给你回电话": -13.4, "给您回电话": -11.6,
        "他今天在家休息": -14.8, "她今天在家休息": -13.3,
        "万先生今天到": -13.0, "武先生今天到": -14.9,
        "微服务架构零拷贝优化": -17.1, "微服务架够零拷贝优化": -28.5, "微服务架构零拷备优化": -29.2,
        "正在输入未完成前缀": -18.0,
    }
    with tempfile.TemporaryDirectory(prefix="tiger_ceiling_selftest_") as tmp:
        tmp_dir = Path(tmp)
        bad_path = tmp_dir / "corrupt.jsonl"
        bad_row = _make_row(0, "everyday_chat", ["测试"], "ceshi", 1, [{"rank": 1, "text": "测试", "total_score": -10.0, "lm_score": -15.0, "channel_score": 4.2, "has_incomplete_tail": False, "span_kinds": ["primary2"]}])
        bad_path.write_text(json.dumps(bad_row, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            load_nbest_dataset(bad_path, score_tol=0.02)
            raise AssertionError("Expected score invariant failure")
        except ValueError as exc:
            assert "failed score invariant" in str(exc)

        dev_rows = [
            _make_row(0, "everyday_chat", ["早上起来先喝一杯温水"], "onyfpvahbqpdonfiecbkoaks", 2, [_make_cand(1, "早上起来选喝一杯温水", -34.10, 15.68), _make_cand(2, "早上起来先喝一杯温水", -34.65, 15.68)]),
            _make_row(1, "tech_dev", ["我们需要重构这个模块"], "tuvjxy", 2, [_make_cand(1, "我们需要重够这个模块", -31.20, 14.20), _make_cand(2, "我们需要重构这个模块", -31.85, 14.20)]),
            _make_row(2, "everyday_chat", ["今天下午三点开会"], "jtxwsdkh", 1, [_make_cand(1, "今天下午三点开会", -21.00, 12.80), _make_cand(2, "今天下午三点开回", -25.20, 12.80)]),
            _make_row(3, "work_prose", ["请把配置文件发给我"], "qbpzwjfgw", 2, [_make_cand(1, "请把配制文件发给我", -29.00, 14.40), _make_cand(2, "请把配置文件发给我", -29.50, 14.40)]),
        ]
        dev_path = tmp_dir / "chime_dev.jsonl"
        dev_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_rows), encoding="utf-8")

        eval_rows = [
            _make_row(0, "tech_dev", ["打开终端运行测试"], "dkzdyxcs", 1, [_make_cand(1, "打开终端运行测试", -20.40, 12.80), _make_cand(2, "打开终端运形测试", -25.00, 12.80)]),
            _make_row(1, "mixed_zh_en", ["用GitHub提交代码"], "ygithubtjdm", 2, [_make_cand(1, "用 github 提交代码", -24.10, 11.20, span_kinds=["primary2", "eng_auto"]), _make_cand(2, "用 GitHub 提交代码", -24.60, 11.20, span_kinds=["primary2", "eng_cap"])]),
            _make_row(2, "tech_dev", ["代码评审通过之后合并"], "dmpstgzhhb", 2, [_make_cand(1, "代码评深通过之后合并", -32.00, 16.00), _make_cand(2, "代码评审通过之后合并", -32.45, 16.00)]),
            _make_row(3, "everyday_chat", ["给你回电话"], "gnhdh", 1, [_make_cand(1, "给你回电话", -16.20, 8.00), _make_cand(2, "给您回电话", -16.55, 8.00)]),
            _make_row(4, "everyday_chat", ["他今天在家休息"], "tjtzjxx", 1, [_make_cand(1, "他今天在家休息", -20.10, 11.20), _make_cand(2, "她今天在家休息", -20.45, 11.20)]),
            _make_row(5, "everyday_chat", ["武先生今天到"], "wxsjtd", 2, [_make_cand(1, "万先生今天到", -18.50, 9.60), _make_cand(2, "武先生今天到", -19.10, 9.60)]),
            _make_row(6, "tech_dev", ["微服务架构零拷贝优化"], "wfwjglkbyh", None, [_make_cand(1, "微服务架够零拷贝优化", -35.00, 16.00), _make_cand(2, "正在输入未完成前缀", -36.50, 15.20, has_incomplete_tail=True), _make_cand(3, "正在输入未完成前缀", -37.20, 15.20, has_incomplete_tail=False)]),
        ]
        eval_gz_path = tmp_dir / "chime_holdout.jsonl.gz"
        with gzip.open(eval_gz_path, "wt", encoding="utf-8") as gz_fh:
            for r in eval_rows:
                gz_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        cache_path, out_json = tmp_dir / "teacher_cache.json.gz", tmp_dir / "ceiling_report.json"
        mock_teacher = MockTeacherBackend(phrase_ll_overrides=phrase_lls, eos_overrides={"正在输入未完成前缀": -1.25})
        report1 = run_evaluation_pipeline(str(dev_path), [str(eval_gz_path)], "mock-qwen3-test", lambda: mock_teacher, cache_path=cache_path, out_json_path=out_json, quiet=True)
        assert mock_teacher.calls > 0 and report1["score_stats"]["cache_misses"] > 0 and report1["score_stats"]["cache_hits"] == 0
        exported = json.loads(out_json.read_text(encoding="utf-8"))
        assert exported["schema"] == "tiger_teacher_ceiling_report_v1" and exported["primary_mode"] == "dev_calibrated"

        check_bundle = load_nbest_dataset(eval_gz_path)
        populate_teacher_scores([check_bundle], lambda: MockTeacherBackend(forbid_inference=True), "mock-qwen3-test", False, DEFAULT_LEFT_ANCHOR, DEFAULT_CLOSURE_TOKEN, 8, cache_path)
        open_tail, closed = check_bundle.rows[6].candidates[1], check_bundle.rows[6].candidates[2]
        assert open_tail.eos_lp == 0.0 and abs(closed.eos_lp - (-1.25)) < 1e-5 and abs(open_tail.cand_ll - closed.cand_ll) < 1e-5

        report2 = run_evaluation_pipeline(str(dev_path), [str(eval_gz_path)], "mock-qwen3-test", lambda: MockTeacherBackend(forbid_inference=True), cache_path=cache_path, quiet=True)
        assert report2["score_stats"]["cache_misses"] == 0 and report2["score_stats"]["cache_hits"] == report1["score_stats"]["unique_queries"]
        assert report2["eval_reports"][0]["metrics"] == report1["eval_reports"][0]["metrics"]
        assert report1["dev_report"]["metrics"]["t_rerank_at_k_hits"] == 4

        ev = report1["eval_reports"][0]
        em, ed = ev["metrics"], ev["decomposition"]
        assert em["cur_at_1_hits"] == 3 and abs(em["cur_at_1_nocase"] - 4 / 7) < 1e-5 and em["hit_at_k_hits"] == 6
        assert ed["recall_gap_count"] == 1 and em["t_rerank_at_k_hits"] == 5 and ed["rerank_wins"] == 2 and ed["rerank_regressions"] == 0
        assert ed["bayes_floor_count"] == 1 and ed["symmetry_guard_saves"] == 2 and em["t_oracle_exp_hits"] == 6

        report_nosym = run_evaluation_pipeline(str(dev_path), [str(eval_gz_path)], "mock-qwen3-test", lambda: MockTeacherBackend(forbid_inference=True), base_params=FusionParams(symmetry_guard=False), cache_path=cache_path, quiet=True)
        assert report_nosym["eval_reports"][0]["metrics"]["t_rerank_at_k_hits"] == 3 and report_nosym["eval_reports"][0]["decomposition"]["rerank_regressions"] == 2

        pareto = ev["margin_pareto"]
        esc_seq = [pt["escalated"] for pt in pareto]
        assert esc_seq == sorted(esc_seq) and pareto[0]["tau"] == 0.0 and pareto[0]["escalated"] == 0
        tau1 = next(pt for pt in pareto if pt["tau"] == 1.0)
        assert tau1["escalated"] < 7 and tau1["hits_top_k"] == 5

        report_no_dev = run_evaluation_pipeline(None, [str(eval_gz_path)], "mock-qwen3-test", lambda: MockTeacherBackend(forbid_inference=True), cache_path=cache_path, quiet=True)
        assert report_no_dev["primary_mode"] == "fixed_defaults" and report_no_dev["oracle_in_split_upper_bound"][0]["is_oracle_upper_bound"] is True

    print("[TEACHER_CEILING_SELFTEST_OK]")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Teacher Ceiling & 4-Metric Attribution Evaluator for tiger-mixed-ime (tiger_nbest_v1).", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dev", type=str, default=None, help="Calibration split (.jsonl or .jsonl.gz). Hyperparameters tune ONLY on --dev.")
    p.add_argument("--eval", type=str, nargs="+", default=[], help="Blind evaluation splits (.jsonl or .jsonl.gz).")
    p.add_argument("--teacher", type=str, default=DEFAULT_TEACHER, help="HuggingFace causal LM repo ID or 'mock'.")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--left-anchor", type=str, default=DEFAULT_LEFT_ANCHOR)
    p.add_argument("--closure-token", type=str, default=DEFAULT_CLOSURE_TOKEN)
    p.add_argument("--closure-weight", type=float, default=DEFAULT_CLOSURE_WEIGHT)
    p.add_argument("--score-cache", type=Path, default=None)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--beta", type=float, default=DEFAULT_BETA)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--margin-tau", type=float, default=DEFAULT_MARGIN_TAU)
    p.add_argument("--no-grid-search", action="store_true")
    p.add_argument("--rerank-k", type=int, default=0)
    p.add_argument("--symmetry-guard", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--symmetry-channel-margin", type=float, default=0.25)
    p.add_argument("--symmetry-max-teacher-gap", type=float, default=4.0)
    p.add_argument("--score-tol", type=float, default=0.02)
    p.add_argument("--show-examples", type=int, default=5)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if not args.dev and not args.eval:
        parser.error("Provide at least one of --dev or --eval (or run --self-test).")

    base_params = FusionParams(
        alpha=args.alpha, beta=args.beta, gamma=args.gamma, closure_weight=args.closure_weight,
        margin_tau=args.margin_tau, symmetry_guard=args.symmetry_guard,
        symmetry_channel_margin=args.symmetry_channel_margin, symmetry_max_teacher_gap=args.symmetry_max_teacher_gap,
    )
    backend_factory: Callable[[], TeacherBackend] = (
        (lambda: MockTeacherBackend())
        if args.teacher == "mock"
        else (lambda: HuggingFaceTeacherBackend(args.teacher, args.dtype, args.device, args.load_in_4bit, args.trust_remote_code, left_anchor=args.left_anchor))
    )
    run_evaluation_pipeline(
        dev_path=args.dev, eval_paths=args.eval, teacher_id=args.teacher, backend_factory=backend_factory,
        load_in_4bit=args.load_in_4bit, batch_size=args.batch_size, left_anchor=args.left_anchor,
        closure_token=args.closure_token, base_params=base_params, enable_grid_search=not args.no_grid_search,
        rerank_k=args.rerank_k, score_tol=args.score_tol, cache_path=args.score_cache,
        show_examples=args.show_examples, out_json_path=args.out_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
