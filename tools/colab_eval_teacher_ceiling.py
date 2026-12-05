#!/usr/bin/env python3
"""Colab Teacher Ceiling Evaluator for `tiger-mixed-ime` (`tiger_nbest_v1` JSONL).

Inspired by `tyrchen/chime/tools/eval_teacher_ceiling.py` and tailored to
`tiger-mixed-ime`'s dual-track whole-sentence decoder (`sentence-bench --dump-nbest`).

Key capabilities:
  1. Strict Dev-Calibration / Blind-Holdout Discipline:
     - Hyperparameters `(alpha, lm_scale_beta, char_bonus_gamma, margin_tau)` are tuned
       exclusively on `--dev` when provided, then frozen for all `--eval` splits.
     - If `--eval` is run without `--dev`, primary metrics use fixed defaults and any
       in-split sweep is quarantined behind an explicit `[ORACLE GRID UPPER BOUND]` banner.
  2. Batched Exact Causal-LM Teacher Scoring (`Qwen/Qwen3-{0.6B,4B,8B,14B}-Base`):
     - Deduplicates `(context_prefix, candidate_text, need_closure)` across all splits,
       sorts by token length for minimal right-padding waste, and supports `--load-in-4bit`
       (NF4 on 15 GB Colab T4) plus persistent `--score-cache` (`.json`, `.json.gz`, `.pt`).
     - Enforces `tiger-core`'s `OpenPrefix` vs `ClosedSentence` invariant: candidates with
       `has_incomplete_tail == true` strictly receive `eos_lp = 0.0`.
  3. Chime 4-Metric Ceiling Attribution (`Cur@1`, `Hit@K`, `T_Rerank@K`, `T_Oracle+Exp`):
     - Decomposes remaining error into `Rerank_Gain` (Track 2 neural reranker ceiling),
       `Recall_Gap` (Track 1 lattice/beam/freeze/5-gram misses), and `Bayes_Floor`
       (context-free homocode ties where even the 8B/14B Teacher prefers another reading).
  4. Margin-Gate Pareto Curve & Politeness/Pronoun Symmetry Guard:
     - Evaluates Stage-1 top-2 margin `Δs = s_1 - s_2 < tau` to quantify how many
       sentences skip neural reranking at `0 µs` cost.
     - Guards context-free symmetric pairs (`你 <-> 您`, `他 <-> 她 <-> 它`) against
       unnecessary web-corpus prior flips when Stage-1 `#1` already has competitive channel score.

Usage (Colab GPU):
  python3 tools/colab_eval_teacher_ceiling.py \\
    --teacher Qwen/Qwen3-8B-Base --dtype auto \\
    --dev nbest/chime_dev_std_3g.jsonl \\
    --eval nbest/chime_holdout_std_3g.jsonl nbest/wanxiang_std_3g.jsonl \\
    --score-cache cache/qwen3_8b_scores.json.gz \\
    --out-json reports/ceiling_qwen3_8b.json

Offline verification (zero network/GPU/third-party packages required):
  python3 tools/colab_eval_teacher_ceiling.py --self-test
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import string
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

SCHEMA_VERSION = "tiger_nbest_v1"

DEFAULT_TEACHER = "Qwen/Qwen3-8B-Base"
DEFAULT_LEFT_ANCHOR = "。，"
DEFAULT_CLOSURE_TOKEN = "。"
DEFAULT_CLOSURE_WEIGHT = 0.50

# Sensible out-of-the-box fusion defaults when `--dev` is not supplied:
# S_final(c) = c_chan + (1 - alpha) * s_lm_stage1 + alpha * (beta * ll_teacher + gamma * cjk_len)
DEFAULT_ALPHA = 0.55
DEFAULT_BETA = 0.85
DEFAULT_GAMMA = 1.80
DEFAULT_MARGIN_TAU = math.inf

MARGIN_TAU_SWEEP: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, math.inf)

GRID_ALPHAS: tuple[float, ...] = (
    0.0,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.80,
    0.90,
    1.00,
)
GRID_BETAS: tuple[float, ...] = (0.40, 0.60, 0.75, 0.85, 1.00, 1.15, 1.30, 1.50, 1.75, 2.00, 2.50)
GRID_GAMMAS: tuple[float, ...] = (-0.50, 0.00, 0.50, 1.00, 1.40, 1.80, 2.20, 2.60, 3.00, 3.50, 4.00)

_ASCII_LOWER_TABLE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)

_SYMMETRY_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(("你", "您")),
    frozenset(("他", "她", "它")),
)


def _try_import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]

        return np
    except ImportError:
        return None


def strip_spaces(text: str) -> str:
    """Strip all Unicode whitespace, matching `sentence-bench::strip_spaces`."""
    return "".join(text.split())


def ascii_lower(text: str) -> str:
    """ASCII-only lowercase matching Rust `str::eq_ignore_ascii_case`."""
    return text.translate(_ASCII_LOWER_TABLE)


def count_cjk_chars(text: str) -> int:
    """Count CJK Unified Ideographs matching `tiger_core::lm::is_cjk_char`."""
    total = 0
    for ch in text:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x20000 <= cp <= 0x323AF
            or 0xF900 <= cp <= 0xFAFF
        ):
            total += 1
    return total


def wilson_95_ci(hits: int, total: int) -> tuple[float, float]:
    """Wilson score 95% confidence interval (z = 1.959964), matching `sentence-bench`."""
    if total <= 0:
        return (0.0, 0.0)
    n = float(total)
    p = hits / n
    z = 1.959963984540054
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def is_context_free_symmetric_pair(a_cmp: str, b_cmp: str) -> bool:
    """Return True iff whitespace-stripped `a_cmp` and `b_cmp` have equal length
    and differ solely via substitutions inside `{你, 您}` or `{他, 她, 它}`.
    """
    if len(a_cmp) != len(b_cmp) or a_cmp == b_cmp:
        return False
    diffs = 0
    for ca, cb in zip(a_cmp, b_cmp):
        if ca == cb:
            continue
        diffs += 1
        if not any(ca in grp and cb in grp for grp in _SYMMETRY_GROUPS):
            return False
    return diffs > 0


# ---------------------------------------------------------------------------
# Data Structures & JSONL Loader
# ---------------------------------------------------------------------------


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
    freeze_horizon_keys: int
    top_k: int
    committed_prefix: str
    left_context: str
    reported_hit_rank: int | None
    candidates: list[CandidateEntry]
    oracle_exp_cand: CandidateEntry | None = None

    @property
    def stage1_margin(self) -> float:
        """Top-2 Stage-1 `total_score` margin (`+inf` if fewer than 2 candidates)."""
        if len(self.candidates) < 2:
            return math.inf
        return max(0.0, self.candidates[0].total_score - self.candidates[1].total_score)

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
            "alpha": round(self.alpha, 6),
            "lm_scale_beta": round(self.beta, 6),
            "char_bonus_gamma": round(self.gamma, 6),
            "closure_weight": round(self.closure_weight, 6),
            "margin_tau": "inf" if math.isinf(self.margin_tau) else round(self.margin_tau, 6),
            "symmetry_guard": self.symmetry_guard,
            "symmetry_channel_margin": round(self.symmetry_channel_margin, 6),
            "symmetry_max_teacher_gap": (
                "inf"
                if math.isinf(self.symmetry_max_teacher_gap)
                else round(self.symmetry_max_teacher_gap, 6)
            ),
        }


def _open_jsonl_text(path: Path):
    with path.open("rb") as probe:
        magic = probe.read(2)
    if path.suffix.lower() == ".gz" or magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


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
        for alt in item.split("|"):
            cleaned = alt.strip()
            if cleaned:
                parsed.append(cleaned)
    if not parsed:
        raise ValueError(f"{path}:{line_no}: 'expected' must contain at least one target string")
    return parsed


def load_nbest_dataset(path: str | Path, score_tol: float = 0.02) -> DatasetBundle:
    """Load and validate a `tiger_nbest_v1` `.jsonl` or `.jsonl.gz` file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"N-best snapshot file not found: {p}")

    rows: list[SentenceSnapshot] = []
    max_residual = 0.0

    with _open_jsonl_text(p) as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc

            schema = obj.get("schema", SCHEMA_VERSION)
            if schema != SCHEMA_VERSION:
                raise ValueError(
                    f"{p}:{line_no}: unsupported schema {schema!r} (expected {SCHEMA_VERSION!r})"
                )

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
                total_score = float(c_obj["total_score"])
                lm_score = float(c_obj["lm_score"])
                channel_score = float(c_obj["channel_score"])

                if not (
                    math.isfinite(total_score)
                    and math.isfinite(lm_score)
                    and math.isfinite(channel_score)
                ):
                    raise ValueError(
                        f"{p}:{line_no}: candidate #{c_idx + 1} has non-finite score"
                    )

                residual = abs((lm_score + channel_score) - total_score)
                if residual > max_residual:
                    max_residual = residual
                if residual > score_tol:
                    raise ValueError(
                        f"{p}:{line_no}: candidate #{c_idx + 1} failed score invariant "
                        f"lm_score ({lm_score}) + channel_score ({channel_score}) != "
                        f"total_score ({total_score}) [residual={residual:.6f} > tol={score_tol}]"
                    )

                span_kinds_raw = c_obj.get("span_kinds", [])
                span_kinds = [str(sk) for sk in span_kinds_raw] if isinstance(span_kinds_raw, list) else []
                has_incomplete_tail = bool(
                    c_obj.get("has_incomplete_tail", False)
                    or ("incomplete_tail" in span_kinds)
                )
                c_cmp = strip_spaces(c_text)
                candidates.append(
                    CandidateEntry(
                        rank=int(c_obj.get("rank", c_idx + 1)),
                        text=c_text,
                        text_cmp=c_cmp,
                        text_cmp_lower=ascii_lower(c_cmp),
                        total_score=total_score,
                        lm_score=lm_score,
                        channel_score=channel_score,
                        has_incomplete_tail=has_incomplete_tail,
                        span_kinds=span_kinds,
                        cjk_len=count_cjk_chars(c_text),
                    )
                )

            # Edge case: sentence fully auto-committed into `committed_prefix` with empty `candidates`
            if not candidates and committed_prefix:
                cp_cmp = strip_spaces(committed_prefix)
                candidates.append(
                    CandidateEntry(
                        rank=1,
                        text=committed_prefix,
                        text_cmp=cp_cmp,
                        text_cmp_lower=ascii_lower(cp_cmp),
                        total_score=0.0,
                        lm_score=0.0,
                        channel_score=0.0,
                        has_incomplete_tail=False,
                        span_kinds=[],
                        cjk_len=count_cjk_chars(committed_prefix),
                    )
                )

            # Ensure descending Stage-1 order by (total_score, -rank) if not already ordered
            candidates.sort(key=lambda c: (c.total_score, -c.rank), reverse=True)

            # Prepare Oracle-injected expected[0] entry when expected is absent from candidates
            in_pool = any(c.text_cmp in expected_cmp for c in candidates)
            oracle_exp_cand: CandidateEntry | None = None
            if not in_pool:
                exp0 = expected[0]
                exp0_cmp = expected_cmp[0]
                base_chan = candidates[0].channel_score if candidates else 0.0
                base_lm1 = candidates[0].lm_score if candidates else 0.0
                oracle_exp_cand = CandidateEntry(
                    rank=0,
                    text=exp0,
                    text_cmp=exp0_cmp,
                    text_cmp_lower=expected_cmp_lower[0],
                    total_score=base_chan + base_lm1,
                    lm_score=base_lm1,
                    channel_score=base_chan,
                    has_incomplete_tail=False,
                    span_kinds=["oracle_expected"],
                    cjk_len=count_cjk_chars(exp0),
                )

            hit_rank_raw = obj.get("hit_rank")
            reported_hit_rank = int(hit_rank_raw) if hit_rank_raw is not None else None
            top_k = int(obj.get("top_k", max(len(candidates), 1)))

            rows.append(
                SentenceSnapshot(
                    index=int(obj.get("index", len(rows))),
                    category=str(obj.get("category", "general")),
                    expected=expected,
                    expected_cmp=expected_cmp,
                    expected_cmp_lower=expected_cmp_lower,
                    keystrokes=str(obj.get("keystrokes", "")),
                    code_mode=str(obj.get("code_mode", "standard")),
                    app_profile=str(obj.get("app_profile", "general")),
                    stem2=bool(obj.get("stem2", False)),
                    has_fivegram=bool(obj.get("has_fivegram", False)),
                    beam_width=int(obj.get("beam_width", 48)),
                    freeze_horizon_keys=int(obj.get("freeze_horizon_keys", 8)),
                    top_k=top_k,
                    committed_prefix=committed_prefix,
                    left_context=left_context,
                    reported_hit_rank=reported_hit_rank,
                    candidates=candidates,
                    oracle_exp_cand=oracle_exp_cand,
                )
            )

    if not rows:
        raise ValueError(f"{p}: dataset contains 0 valid {SCHEMA_VERSION} rows")

    stem_name = p.name
    for suffix in (".jsonl.gz", ".jsonl", ".json.gz", ".json"):
        if stem_name.endswith(suffix):
            stem_name = stem_name[: -len(suffix)]
            break

    return DatasetBundle(
        name=stem_name,
        path=str(p),
        rows=rows,
        max_score_residual=max_residual,
    )


# ---------------------------------------------------------------------------
# Persistent Score Cache & Batched Exact Teacher Scoring
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ScoreStats:
    unique_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    elapsed_sec: float = 0.0


def build_model_signature(
    teacher_id: str,
    load_in_4bit: bool,
    left_anchor: str,
    closure_token: str,
) -> str:
    quant = "4bit" if load_in_4bit else "full"
    return f"{teacher_id}|quant={quant}|anchor={left_anchor}|eos={closure_token}"


def load_score_cache(path: Path | None) -> dict[str, dict[str, list[float | None]]]:
    if path is None or not path.exists():
        return {}
    if path.suffix.lower() == ".pt":
        import torch  # type: ignore[import-not-found]

        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid .pt score cache structure in {path}")
        return data

    with _open_jsonl_text(path) as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or not isinstance(payload.get("models", {}), dict):
        raise ValueError(f"Invalid JSON score cache structure in {path}")
    return payload["models"]


def save_score_cache(
    path: Path | None,
    models_map: dict[str, dict[str, list[float | None]]],
) -> None:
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
            json.dump(
                {"schema": "tiger_teacher_cache_v1", "models": models_map},
                fh,
                ensure_ascii=False,
                indent=2,
            )
    os.replace(tmp_path, path)


@dataclass(frozen=True, slots=True)
class ScoringQuery:
    cache_key: str
    context_prefix: str
    cand_text: str
    need_closure: bool


class TeacherBackend:
    """Interface for exact causal-LM sequence scoring."""

    def score_queries(
        self,
        queries: Sequence[ScoringQuery],
        closure_token: str,
        batch_size: int,
    ) -> dict[str, tuple[float, float | None]]:
        raise NotImplementedError


class MockTeacherBackend(TeacherBackend):
    """Deterministic lightweight mock teacher for `--self-test` and offline CPU dry-runs."""

    def __init__(
        self,
        phrase_ll_overrides: dict[str, float] | None = None,
        eos_overrides: dict[str, float] | None = None,
        forbid_inference: bool = False,
    ) -> None:
        self.phrase_ll_overrides = phrase_ll_overrides or {}
        self.eos_overrides = eos_overrides or {}
        self.forbid_inference = forbid_inference
        self.calls = 0

    def score_queries(
        self,
        queries: Sequence[ScoringQuery],
        closure_token: str,
        batch_size: int,
    ) -> dict[str, tuple[float, float | None]]:
        del closure_token, batch_size
        if queries and self.forbid_inference:
            raise RuntimeError(
                f"MockTeacherBackend invoked on {len(queries)} uncached queries while forbid_inference=True"
            )
        results: dict[str, tuple[float, float | None]] = {}
        for q in queries:
            self.calls += 1
            text = q.cand_text
            if text in self.phrase_ll_overrides:
                cand_ll = self.phrase_ll_overrides[text]
            else:
                # Deterministic smooth character log-prob baseline (~ -2.65 nats/char)
                acc = 0.0
                for idx, ch in enumerate(text):
                    h = ((ord(ch) * 1315423911) ^ ((idx + 1) * 2654435761)) & 0xFFFFFFFF
                    acc += -2.35 - (h % 600) / 1000.0
                cand_ll = acc

            eos_lp: float | None = None
            if q.need_closure:
                eos_lp = self.eos_overrides.get(text, -0.65)
            results[q.cache_key] = (cand_ll, eos_lp)
        return results


class HuggingFaceTeacherBackend(TeacherBackend):
    """Batched exact token-level causal-LM scorer for Qwen3 / HuggingFace base models."""

    def __init__(
        self,
        teacher_id: str,
        dtype_name: str = "auto",
        device_name: str = "auto",
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Missing GPU inference dependencies (`torch`, `transformers`). "
                "On Colab run: pip install -q transformers accelerate safetensors bitsandbytes"
            ) from exc

        self._torch = torch
        if device_name == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        else:
            device = device_name
        self.device = device

        if dtype_name == "auto":
            if device == "cuda":
                bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
                torch_dtype = torch.bfloat16 if bf16_ok else torch.float16
            elif device == "mps":
                torch_dtype = torch.float16
            else:
                torch_dtype = torch.float32
        elif dtype_name == "bf16":
            torch_dtype = torch.bfloat16
        elif dtype_name == "fp16":
            torch_dtype = torch.float16
        elif dtype_name == "fp32":
            torch_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported --dtype {dtype_name!r}")

        self.dtype_label = str(torch_dtype).replace("torch.", "")
        print(
            f"[Teacher] Loading tokenizer & model {teacher_id!r} "
            f"(device={self.device}, dtype={self.dtype_label}, 4bit={load_in_4bit}) ...",
            flush=True,
        )
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            teacher_id,
            trust_remote_code=trust_remote_code,
        )
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        self.pad_id = int(pad_id)

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "--load-in-4bit requires `bitsandbytes` and `accelerate`: "
                    "pip install -q bitsandbytes accelerate"
                ) from exc
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["dtype"] = torch_dtype
            if device == "cuda":
                model_kwargs["device_map"] = "auto"

        try:
            self.model = AutoModelForCausalLM.from_pretrained(teacher_id, **model_kwargs)
        except TypeError:
            # Compatibility with older transformers versions expecting `torch_dtype`
            if "dtype" in model_kwargs:
                model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(teacher_id, **model_kwargs)

        if not load_in_4bit and "device_map" not in model_kwargs:
            self.model.to(self.device)
        self.model.eval()
        self.input_device = next(self.model.parameters()).device
        elapsed = time.perf_counter() - t0
        print(f"[Teacher] Loaded {teacher_id!r} in {elapsed:.2f}s (input_device={self.input_device})", flush=True)

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode_prefix(self, text: str) -> list[int]:
        plain = self._encode_plain(text)
        bos = self.tokenizer.bos_token_id
        if bos is not None:
            with_special = list(self.tokenizer.encode(text, add_special_tokens=True))
            if with_special and with_special[0] == int(bos) and (not plain or plain[0] != int(bos)):
                return [int(bos)] + plain
            if not plain:
                return [int(bos)]
        if not plain:
            raise ValueError(
                f"Context prefix {text!r} produced 0 tokens and tokenizer has no BOS"
            )
        return plain

    def score_queries(
        self,
        queries: Sequence[ScoringQuery],
        closure_token: str,
        batch_size: int,
    ) -> dict[str, tuple[float, float | None]]:
        if not queries:
            return {}
        torch = self._torch
        closure_ids = self._encode_plain(closure_token)
        if not closure_ids:
            raise ValueError(f"Closure token {closure_token!r} tokenized to 0 tokens")

        prefix_cache: dict[str, list[int]] = {}
        prepared: list[tuple[int, ScoringQuery, list[int], int, int, int]] = []
        for q in queries:
            p_ids = prefix_cache.get(q.context_prefix)
            if p_ids is None:
                p_ids = self._encode_prefix(q.context_prefix)
                prefix_cache[q.context_prefix] = p_ids

            c_ids = self._encode_plain(q.cand_text)
            e_ids = closure_ids if q.need_closure else []
            seq = p_ids + c_ids + e_ids
            prepared.append((len(seq), q, seq, len(p_ids), len(c_ids), len(e_ids)))

        # Sort by total token length so right-padding overhead within each batch is near zero
        prepared.sort(key=lambda item: item[0])

        results: dict[str, tuple[float, float | None]] = {}
        total = len(prepared)
        cur_bs = max(1, batch_size)
        cursor = 0
        t_start = time.perf_counter()
        last_log = t_start

        with torch.inference_mode():
            while cursor < total:
                end = min(cursor + cur_bs, total)
                batch = prepared[cursor:end]
                bsz = len(batch)
                max_len = batch[-1][0]

                if max_len <= 1:
                    for _, q, _, _, _, _ in batch:
                        results[q.cache_key] = (0.0, 0.0 if q.need_closure else None)
                    cursor = end
                    continue

                try:
                    input_ids = torch.full(
                        (bsz, max_len),
                        self.pad_id,
                        dtype=torch.long,
                        device=self.input_device,
                    )
                    attention_mask = torch.zeros(
                        (bsz, max_len),
                        dtype=torch.long,
                        device=self.input_device,
                    )
                    for row_i, (seq_len, _, seq, _, _, _) in enumerate(batch):
                        input_ids[row_i, :seq_len] = torch.tensor(
                            seq, dtype=torch.long, device=self.input_device
                        )
                        attention_mask[row_i, :seq_len] = 1

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    logits = outputs.logits  # (bsz, max_len, vocab)

                    # Compute exact fp32 target token log-probs in small row slices so peak VRAM
                    # on 151k-vocab Qwen models stays <120 MB even on 15 GB Colab T4 GPUs.
                    token_lps = torch.empty((bsz, max_len - 1), dtype=torch.float32, device="cpu")
                    row_chunk = 8
                    for r0 in range(0, bsz, row_chunk):
                        r1 = min(r0 + row_chunk, bsz)
                        step_logits = logits[r0:r1, :-1, :].float()
                        targets = input_ids[r0:r1, 1:].to(step_logits.device).unsqueeze(-1)
                        tgt_logits = step_logits.gather(-1, targets).squeeze(-1)
                        lse = torch.logsumexp(step_logits, dim=-1)
                        token_lps[r0:r1] = (tgt_logits - lse).cpu()

                    del outputs, logits, input_ids, attention_mask
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        if self.device == "cuda":
                            torch.cuda.empty_cache()
                        print(
                            f"[Teacher] CUDA OOM at batch_size={bsz}; backing off to batch_size={cur_bs}",
                            flush=True,
                        )
                        continue
                    raise

                token_lps_list = token_lps.tolist()
                for row_i, (_, q, _, p_len, c_len, e_len) in enumerate(batch):
                    row_lps = token_lps_list[row_i]
                    cand_start = p_len - 1
                    cand_end = cand_start + c_len
                    cand_ll = float(sum(row_lps[cand_start:cand_end])) if c_len > 0 else 0.0
                    eos_lp: float | None = None
                    if q.need_closure:
                        eos_start = p_len + c_len - 1
                        eos_end = eos_start + e_len
                        eos_lp = float(sum(row_lps[eos_start:eos_end]))
                    results[q.cache_key] = (cand_ll, eos_lp)

                cursor = end
                now = time.perf_counter()
                if now - last_log >= 5.0 or cursor == total:
                    rate = cursor / max(1e-6, now - t_start)
                    print(
                        f"[Teacher] Scored {cursor}/{total} unique sequences ({rate:.1f} seq/s)",
                        flush=True,
                    )
                    last_log = now

        return results


def populate_teacher_scores(
    bundles: Sequence[DatasetBundle],
    backend_factory: Callable[[], TeacherBackend],
    teacher_id: str,
    load_in_4bit: bool,
    left_anchor: str,
    closure_token: str,
    batch_size: int,
    cache_path: Path | None,
) -> ScoreStats:
    """Deduplicate all candidates + oracle injections across `bundles`, score missing
    entries via `backend_factory`, enforce `IncompleteTail -> eos_lp = 0.0`, and persist cache.
    """
    t0 = time.perf_counter()
    models_cache = load_score_cache(cache_path)
    sig = build_model_signature(teacher_id, load_in_4bit, left_anchor, closure_token)
    model_bucket = models_cache.setdefault(sig, {})

    # Map cache_key -> (context_prefix, cand_text, need_closure)
    unique_reqs: dict[str, tuple[str, str, bool]] = {}

    def _register(ctx_prefix: str, cand: CandidateEntry) -> None:
        key = f"{ctx_prefix}\t{cand.text}" if ctx_prefix != left_anchor else cand.text
        need_eos = not cand.has_incomplete_tail
        prev = unique_reqs.get(key)
        if prev is None:
            unique_reqs[key] = (ctx_prefix, cand.text, need_eos)
        elif need_eos and not prev[2]:
            unique_reqs[key] = (ctx_prefix, cand.text, True)

    for bundle in bundles:
        for row in bundle.rows:
            ctx_prefix = f"{left_anchor}{row.left_context}" if row.left_context else left_anchor
            for cand in row.candidates:
                _register(ctx_prefix, cand)
            if row.oracle_exp_cand is not None:
                _register(ctx_prefix, row.oracle_exp_cand)

    missing_queries: list[ScoringQuery] = []
    cache_hits = 0
    for key, (ctx_prefix, cand_text, need_eos) in unique_reqs.items():
        cached = model_bucket.get(key)
        if cached is not None and len(cached) == 2 and cached[0] is not None:
            if not need_eos or cached[1] is not None:
                cache_hits += 1
                continue
        missing_queries.append(
            ScoringQuery(
                cache_key=key,
                context_prefix=ctx_prefix,
                cand_text=cand_text,
                need_closure=need_eos,
            )
        )

    if missing_queries:
        backend = backend_factory()
        fresh = backend.score_queries(
            missing_queries,
            closure_token=closure_token,
            batch_size=batch_size,
        )
        for key, (cand_ll, eos_lp) in fresh.items():
            prev = model_bucket.get(key)
            merged_eos = eos_lp if eos_lp is not None else (prev[1] if prev and len(prev) == 2 else None)
            model_bucket[key] = [
                round(float(cand_ll), 6),
                round(float(merged_eos), 6) if merged_eos is not None else None,
            ]
        save_score_cache(cache_path, models_cache)

    # Populate candidate fields; strictly zero out `eos_lp` whenever `has_incomplete_tail` is True!
    for bundle in bundles:
        for row in bundle.rows:
            ctx_prefix = f"{left_anchor}{row.left_context}" if row.left_context else left_anchor
            for cand in row.candidates:
                key = f"{ctx_prefix}\t{cand.text}" if ctx_prefix != left_anchor else cand.text
                rec = model_bucket[key]
                cand.cand_ll = float(rec[0])  # type: ignore[arg-type]
                if cand.has_incomplete_tail:
                    cand.eos_lp = 0.0
                else:
                    cand.eos_lp = float(rec[1]) if rec[1] is not None else 0.0
            if row.oracle_exp_cand is not None:
                oc = row.oracle_exp_cand
                key = f"{ctx_prefix}\t{oc.text}" if ctx_prefix != left_anchor else oc.text
                rec = model_bucket[key]
                oc.cand_ll = float(rec[0])  # type: ignore[arg-type]
                oc.eos_lp = 0.0 if oc.has_incomplete_tail else (float(rec[1]) if rec[1] is not None else 0.0)

    return ScoreStats(
        unique_queries=len(unique_reqs),
        cache_hits=cache_hits,
        cache_misses=len(missing_queries),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Fused Scoring, Symmetry Guard, Vectorized Dev Grid Calibration & Evaluation
# ---------------------------------------------------------------------------


def _teacher_ll_effective(cand: CandidateEntry, closure_weight: float) -> float:
    if cand.has_incomplete_tail:
        return cand.cand_ll
    return cand.cand_ll + closure_weight * cand.eos_lp


def _is_symmetry_locked(
    cand0: CandidateEntry,
    cand_j: CandidateEntry,
    params: FusionParams,
) -> bool:
    if not params.symmetry_guard:
        return False
    if not is_context_free_symmetric_pair(cand0.text_cmp, cand_j.text_cmp):
        return False
    if cand_j.channel_score > cand0.channel_score + params.symmetry_channel_margin:
        return False
    ll0 = _teacher_ll_effective(cand0, params.closure_weight)
    llj = _teacher_ll_effective(cand_j, params.closure_weight)
    if (llj - ll0) > params.symmetry_max_teacher_gap:
        return False
    return True


def score_pool(
    pool: Sequence[CandidateEntry],
    params: FusionParams,
) -> list[float]:
    """Compute fused scores `S_final(c)` for `pool` with optional Symmetry Guard."""
    if not pool:
        return []
    alpha = params.alpha
    one_minus_alpha = 1.0 - alpha
    beta = params.beta
    gamma = params.gamma
    cw = params.closure_weight

    scores: list[float] = []
    for cand in pool:
        ll_t = _teacher_ll_effective(cand, cw)
        s = cand.channel_score + one_minus_alpha * cand.lm_score + alpha * (
            beta * ll_t + gamma * cand.cjk_len
        )
        scores.append(s)

    if params.symmetry_guard and len(pool) >= 2:
        cand0 = pool[0]
        s0_cap = scores[0] - 1e-6
        for j in range(1, len(pool)):
            if scores[j] >= scores[0] and _is_symmetry_locked(cand0, pool[j], params):
                scores[j] = s0_cap
    return scores


def calibrate_on_dev(
    dev_bundle: DatasetBundle,
    base_params: FusionParams,
    rerank_k: int = 0,
    alphas: Sequence[float] = GRID_ALPHAS,
    betas: Sequence[float] = GRID_BETAS,
    gammas: Sequence[float] = GRID_GAMMAS,
) -> tuple[FusionParams, dict[str, Any]]:
    """Vectorized coordinate/grid search strictly on `dev_bundle` (zero holdout access).

    Primary objective: maximize exact Top-1 hits on `Top-K` (and `Top-8` tie-breaker).
    Secondary tie-breakers: mean gold log-softmax margin, then proximity to sensible defaults
    `(alpha=0.55, beta=0.85, gamma=1.80)` so flat accuracy plateaus on compact dev suites
    pick well-regularized interior parameters.
    """
    t0 = time.perf_counter()
    rows = dev_bundle.rows
    n_rows = len(rows)
    max_m = max(
        (len(r.candidates) if rerank_k <= 0 else min(len(r.candidates), rerank_k))
        for r in rows
    )
    max_m = max(max_m, 1)

    np = _try_import_numpy()
    cw = base_params.closure_weight

    best_tuple: tuple[int, int, float, float] | None = None
    best_abg = (base_params.alpha, base_params.beta, base_params.gamma)

    if np is not None:
        neg_inf = -1e30
        c_chan = np.full((n_rows, max_m), neg_inf, dtype=np.float64)
        s_lm1 = np.zeros((n_rows, max_m), dtype=np.float64)
        ll_t = np.zeros((n_rows, max_m), dtype=np.float64)
        cjk_l = np.zeros((n_rows, max_m), dtype=np.float64)
        valid_mask = np.zeros((n_rows, max_m), dtype=bool)
        is_hit = np.zeros((n_rows, max_m), dtype=bool)
        sym_mask = np.zeros((n_rows, max_m), dtype=bool)
        gold_col = np.full(n_rows, -1, dtype=np.int64)

        for i, r in enumerate(rows):
            pool = r.candidates if rerank_k <= 0 else r.candidates[:rerank_k]
            if not pool:
                continue
            cand0 = pool[0]
            for j, cand in enumerate(pool):
                c_chan[i, j] = cand.channel_score
                s_lm1[i, j] = cand.lm_score
                ll_t[i, j] = _teacher_ll_effective(cand, cw)
                cjk_l[i, j] = float(cand.cjk_len)
                valid_mask[i, j] = True
                if cand.text_cmp in r.expected_cmp:
                    is_hit[i, j] = True
                    if gold_col[i] < 0:
                        gold_col[i] = j
                if j >= 1 and _is_symmetry_locked(cand0, cand, base_params):
                    sym_mask[i, j] = True

        has_sym = bool(np.any(sym_mask))
        has_gold_mask = gold_col >= 0
        gold_rows_idx = np.nonzero(has_gold_mask)[0]
        gold_cols_idx = gold_col[has_gold_mask]
        a_vec = np.asarray(alphas, dtype=np.float64)
        one_minus_a = 1.0 - a_vec
        row_arange = np.arange(n_rows)[None, :]
        k8 = min(8, max_m)

        for beta in betas:
            for gamma in gammas:
                t_term = beta * ll_t + gamma * cjk_l  # (N, M)
                scores = (
                    c_chan[None, :, :]
                    + one_minus_a[:, None, None] * s_lm1[None, :, :]
                    + a_vec[:, None, None] * t_term[None, :, :]
                )
                scores = np.where(valid_mask[None, :, :], scores, neg_inf)
                if has_sym:
                    s0_cap = scores[:, :, :1] - 1e-6
                    scores = np.where(sym_mask[None, :, :], np.minimum(scores, s0_cap), scores)

                best_k_idx = np.argmax(scores, axis=2)  # (A, N)
                hits_k_arr = is_hit[row_arange, best_k_idx].sum(axis=1)

                best_8_idx = np.argmax(scores[:, :, :k8], axis=2)
                hits_8_arr = is_hit[row_arange, best_8_idx].sum(axis=1)

                if gold_rows_idx.size > 0:
                    sub = scores[:, gold_rows_idx, :]  # (A, G, M)
                    m_max = np.max(sub, axis=2, keepdims=True)
                    lse = m_max.squeeze(2) + np.log(np.sum(np.exp(sub - m_max), axis=2))
                    gold_s = scores[:, gold_rows_idx, gold_cols_idx]
                    mean_logp_arr = np.mean(gold_s - lse, axis=1)
                else:
                    mean_logp_arr = np.zeros(len(alphas), dtype=np.float64)

                for a_idx, alpha in enumerate(alphas):
                    reg_neg_dist = -(
                        ((alpha - DEFAULT_ALPHA) / 0.25) ** 2
                        + ((beta - DEFAULT_BETA) / 0.50) ** 2
                        + ((gamma - DEFAULT_GAMMA) / 1.50) ** 2
                    )
                    cand_key = (
                        int(hits_k_arr[a_idx]),
                        int(hits_8_arr[a_idx]),
                        round(float(mean_logp_arr[a_idx]), 6),
                        round(reg_neg_dist, 6),
                    )
                    if best_tuple is None or cand_key > best_tuple:
                        best_tuple = cand_key
                        best_abg = (float(alpha), float(beta), float(gamma))
    else:
        # Pure-stdlib fallback (zero external dependencies) producing identical objective values
        precomp: list[tuple[list[tuple[float, float, float, int, bool, bool]], int]] = []
        for r in rows:
            pool = r.candidates if rerank_k <= 0 else r.candidates[:rerank_k]
            if not pool:
                precomp.append(([], -1))
                continue
            cand0 = pool[0]
            items: list[tuple[float, float, float, int, bool, bool]] = []
            g_idx = -1
            for j, cand in enumerate(pool):
                hit = cand.text_cmp in r.expected_cmp
                if hit and g_idx < 0:
                    g_idx = j
                sym = j >= 1 and _is_symmetry_locked(cand0, cand, base_params)
                items.append(
                    (
                        cand.channel_score,
                        cand.lm_score,
                        _teacher_ll_effective(cand, cw),
                        cand.cjk_len,
                        hit,
                        sym,
                    )
                )
            precomp.append((items, g_idx))

        for beta in betas:
            for gamma in gammas:
                for alpha in alphas:
                    oma = 1.0 - alpha
                    hits_k = 0
                    hits_8 = 0
                    logp_sum = 0.0
                    gold_cnt = 0
                    for items, g_idx in precomp:
                        if not items:
                            continue
                        s_list: list[float] = []
                        for ch_s, lm1_s, llt, cjk_n, _, _ in items:
                            s_list.append(ch_s + oma * lm1_s + alpha * (beta * llt + gamma * cjk_n))
                        s0_cap = s_list[0] - 1e-6
                        for j in range(1, len(s_list)):
                            if items[j][5] and s_list[j] >= s_list[0]:
                                s_list[j] = s0_cap

                        best_j = max(range(len(s_list)), key=s_list.__getitem__)
                        if items[best_j][4]:
                            hits_k += 1
                        k8 = min(8, len(s_list))
                        best_j8 = max(range(k8), key=s_list.__getitem__)
                        if items[best_j8][4]:
                            hits_8 += 1
                        if g_idx >= 0:
                            m_max = max(s_list)
                            lse = m_max + math.log(sum(math.exp(v - m_max) for v in s_list))
                            logp_sum += s_list[g_idx] - lse
                            gold_cnt += 1

                    mean_lp = (logp_sum / gold_cnt) if gold_cnt > 0 else 0.0
                    reg_neg_dist = -(
                        ((alpha - DEFAULT_ALPHA) / 0.25) ** 2
                        + ((beta - DEFAULT_BETA) / 0.50) ** 2
                        + ((gamma - DEFAULT_GAMMA) / 1.50) ** 2
                    )
                    cand_key = (
                        hits_k,
                        hits_8,
                        round(mean_lp, 6),
                        round(reg_neg_dist, 6),
                    )
                    if best_tuple is None or cand_key > best_tuple:
                        best_tuple = cand_key
                        best_abg = (float(alpha), float(beta), float(gamma))

    tuned_no_gate = dataclasses.replace(
        base_params,
        alpha=best_abg[0],
        beta=best_abg[1],
        gamma=best_abg[2],
        margin_tau=math.inf,
    )

    # Calibrate smallest `margin_tau` on dev that retains 100% of full-rerank dev Top-1 hits
    pareto_dev = compute_margin_pareto(dev_bundle, tuned_no_gate, rerank_k=rerank_k)
    full_hits = pareto_dev[-1]["hits_top_k"]
    calibrated_tau = math.inf
    for row_p in pareto_dev:
        tau_val = row_p["tau_float"]
        if tau_val > 0.0 and row_p["hits_top_k"] >= full_hits:
            calibrated_tau = tau_val
            break

    tuned = dataclasses.replace(tuned_no_gate, margin_tau=calibrated_tau)
    grid_meta = {
        "calibrated_on": dev_bundle.name,
        "dev_sentences": n_rows,
        "grid_points_evaluated": len(alphas) * len(betas) * len(gammas),
        "vectorized_numpy": np is not None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "best_dev_hits_top_k": best_tuple[0] if best_tuple else 0,
        "best_dev_hits_top_8": best_tuple[1] if best_tuple else 0,
        "calibrated_params": tuned.to_dict(),
    }
    return tuned, grid_meta


def compute_margin_pareto(
    bundle: DatasetBundle,
    params: FusionParams,
    rerank_k: int = 0,
    taus: Sequence[float] = MARGIN_TAU_SWEEP,
) -> list[dict[str, Any]]:
    """Evaluate Stage-1 top-2 margin gate `Δs = s_1 - s_2 < tau` across `taus`."""
    rows = bundle.rows
    n = len(rows)
    stage1_hits: list[bool] = []
    rerank8_hits: list[bool] = []
    rerankk_hits: list[bool] = []
    margins: list[float] = []
    multi_cand: list[bool] = []

    ungated = dataclasses.replace(params, margin_tau=math.inf)
    for r in rows:
        cands = r.candidates
        if not cands:
            stage1_hits.append(False)
            rerank8_hits.append(False)
            rerankk_hits.append(False)
            margins.append(math.inf)
            multi_cand.append(False)
            continue

        s1_ok = r.matches_exact(cands[0].text_cmp)
        stage1_hits.append(s1_ok)
        margins.append(r.stage1_margin)
        multi_cand.append(len(cands) >= 2)

        pool8 = cands[:8]
        scores8 = score_pool(pool8, ungated)
        best8 = max(range(len(scores8)), key=scores8.__getitem__)
        rerank8_hits.append(r.matches_exact(pool8[best8].text_cmp))

        poolk = cands if rerank_k <= 0 else cands[:rerank_k]
        scoresk = score_pool(poolk, ungated)
        bestk = max(range(len(scoresk)), key=scoresk.__getitem__)
        rerankk_hits.append(r.matches_exact(poolk[bestk].text_cmp))

    cur_hits = sum(stage1_hits)
    full_gain_k = sum(rerankk_hits) - cur_hits

    pareto: list[dict[str, Any]] = []
    for tau in taus:
        esc = 0
        hits8 = 0
        hitsk = 0
        for i in range(n):
            do_rerank = multi_cand[i] and (
                (tau > 0.0 and math.isinf(tau)) or (margins[i] < tau)
            )
            if do_rerank:
                esc += 1
                if rerank8_hits[i]:
                    hits8 += 1
                if rerankk_hits[i]:
                    hitsk += 1
            else:
                if stage1_hits[i]:
                    hits8 += 1
                    hitsk += 1

        gain_k = hitsk - cur_hits
        if full_gain_k > 0:
            gain_retained = (gain_k / full_gain_k) * 100.0
        elif full_gain_k == 0:
            gain_retained = 100.0 if gain_k >= 0 else 0.0
        else:
            gain_retained = 0.0

        esc_pct = (esc / n * 100.0) if n > 0 else 0.0
        pareto.append(
            {
                "tau": "inf" if math.isinf(tau) else round(tau, 2),
                "tau_float": tau,
                "escalated": esc,
                "total": n,
                "escalated_pct": round(esc_pct, 2),
                "skipped_0us_pct": round(100.0 - esc_pct, 2),
                "hits_top_8": hits8,
                "acc_top_8": round(hits8 / max(1, n), 6),
                "hits_top_k": hitsk,
                "acc_top_k": round(hitsk / max(1, n), 6),
                "delta_acc_top_k": round((hitsk - cur_hits) / max(1, n), 6),
                "gain_retained_pct": round(gain_retained, 2),
            }
        )
    return pareto


def evaluate_dataset(
    bundle: DatasetBundle,
    params: FusionParams,
    rerank_k: int = 0,
    max_examples: int = 5,
    mode_label: str = "dev_calibrated",
    is_oracle_upper_bound: bool = False,
) -> dict[str, Any]:
    """Run full Chime 4-metric Teacher Ceiling evaluation & error-bucket attribution."""
    rows = bundle.rows
    n = len(rows)
    ungated = dataclasses.replace(params, margin_tau=math.inf)

    cur1_hits = 0
    cur1_nocase_hits = 0
    hit5_hits = 0
    hit8_hits = 0
    hitk_hits = 0

    rerank8_hits = 0
    rerank8_nocase_hits = 0
    rerankk_hits = 0
    rerankk_nocase_hits = 0
    gatedk_hits = 0
    gated_escalated = 0

    oracle_exp_hits = 0
    pure_teacher_k_hits = 0
    pure_teacher_oracle_hits = 0

    rerank_wins_count = 0
    rerank_regressions_count = 0
    recall_miss_count = 0
    recall_miss_oracle_rescued = 0
    bayes_floor_count = 0
    prior_locked_count = 0
    sym_guard_saves = 0

    by_cat: dict[str, dict[str, int]] = {}

    bucket_wins: list[dict[str, Any]] = []
    bucket_recall_miss: list[dict[str, Any]] = []
    bucket_bayes_floor: list[dict[str, Any]] = []
    bucket_regressions: list[dict[str, Any]] = []

    effective_k_max = max(
        (len(r.candidates) if rerank_k <= 0 else min(len(r.candidates), rerank_k))
        for r in rows
    )

    for r in rows:
        cat_acc = by_cat.setdefault(
            r.category,
            {
                "n": 0,
                "cur1": 0,
                "hit8": 0,
                "hitk": 0,
                "rerank8": 0,
                "rerankk": 0,
                "oracle_exp": 0,
            },
        )
        cat_acc["n"] += 1

        cands = r.candidates
        poolk = cands if rerank_k <= 0 else cands[:rerank_k]
        pool8 = cands[:8]

        if not poolk:
            recall_miss_count += 1
            continue

        s1_top = poolk[0]
        s1_ok = r.matches_exact(s1_top.text_cmp)
        s1_nc = r.matches_nocase(s1_top.text_cmp_lower)
        if s1_ok:
            cur1_hits += 1
            cat_acc["cur1"] += 1
        if s1_nc:
            cur1_nocase_hits += 1

        rk_full = r.stage1_hit_rank(max_k=len(poolk))
        if rk_full is not None and rk_full <= 5:
            hit5_hits += 1
        if rk_full is not None and rk_full <= 8:
            hit8_hits += 1
            cat_acc["hit8"] += 1
        if rk_full is not None:
            hitk_hits += 1
            cat_acc["hitk"] += 1

        # Stage-2 Teacher Rerank @ 8
        scores8 = score_pool(pool8, ungated)
        idx8 = max(range(len(scores8)), key=scores8.__getitem__)
        top8_cand = pool8[idx8]
        r8_ok = r.matches_exact(top8_cand.text_cmp)
        if r8_ok:
            rerank8_hits += 1
            cat_acc["rerank8"] += 1
        if r.matches_nocase(top8_cand.text_cmp_lower):
            rerank8_nocase_hits += 1

        # Stage-2 Teacher Rerank @ K (ungated ceiling)
        scoresk = score_pool(poolk, ungated)
        idxk = max(range(len(scoresk)), key=scoresk.__getitem__)
        topk_cand = poolk[idxk]
        rk_ok = r.matches_exact(topk_cand.text_cmp)
        if rk_ok:
            rerankk_hits += 1
            cat_acc["rerankk"] += 1
        if r.matches_nocase(topk_cand.text_cmp_lower):
            rerankk_nocase_hits += 1

        # Track whether Symmetry Guard prevented an unnecessary flip on this sentence
        if params.symmetry_guard and s1_ok:
            no_sym_scores = score_pool(poolk, dataclasses.replace(ungated, symmetry_guard=False))
            idx_nosym = max(range(len(no_sym_scores)), key=no_sym_scores.__getitem__)
            if not r.matches_exact(poolk[idx_nosym].text_cmp) and rk_ok:
                sym_guard_saves += 1

        # Margin-gated evaluation using `params.margin_tau`
        margin = r.stage1_margin
        escalate = len(poolk) >= 2 and (
            (params.margin_tau > 0.0 and math.isinf(params.margin_tau))
            or (margin < params.margin_tau)
        )
        if escalate:
            gated_escalated += 1
            if rk_ok:
                gatedk_hits += 1
        else:
            if s1_ok:
                gatedk_hits += 1

        # Pure Teacher (no Stage-1 prior) diagnostic on Top-K
        pure_scores_k = [
            _teacher_ll_effective(c, params.closure_weight) for c in poolk
        ]
        idx_pure_k = max(range(len(pure_scores_k)), key=pure_scores_k.__getitem__)
        pure_k_ok = r.matches_exact(poolk[idx_pure_k].text_cmp)
        if pure_k_ok:
            pure_teacher_k_hits += 1

        # Oracle + Expected[0] Injection (`T_Oracle+Exp`)
        if rk_full is not None:
            oracle_pool = poolk
        elif r.oracle_exp_cand is not None:
            oracle_pool = list(poolk) + [r.oracle_exp_cand]
        else:
            oracle_pool = poolk

        oracle_scores = score_pool(oracle_pool, ungated)
        idx_oracle = max(range(len(oracle_scores)), key=oracle_scores.__getitem__)
        oracle_ok = r.matches_exact(oracle_pool[idx_oracle].text_cmp)
        if oracle_ok:
            oracle_exp_hits += 1
            cat_acc["oracle_exp"] += 1

        pure_oracle_scores = [
            _teacher_ll_effective(c, params.closure_weight) for c in oracle_pool
        ]
        idx_pure_oracle = max(range(len(pure_oracle_scores)), key=pure_oracle_scores.__getitem__)
        if r.matches_exact(oracle_pool[idx_pure_oracle].text_cmp):
            pure_teacher_oracle_hits += 1

        # Attribution into mutually informative diagnostic buckets
        if not s1_ok and rk_ok:
            rerank_wins_count += 1
            if len(bucket_wins) < max_examples:
                bucket_wins.append(
                    {
                        "index": r.index,
                        "category": r.category,
                        "expected": "|".join(r.expected),
                        "stage1_top1": s1_top.text,
                        "teacher_top1": topk_cand.text,
                        "stage1_gold_rank": rk_full,
                        "stage1_margin": None if math.isinf(margin) else round(margin, 3),
                        "teacher_ll_gain": round(
                            _teacher_ll_effective(topk_cand, params.closure_weight)
                            - _teacher_ll_effective(s1_top, params.closure_weight),
                            3,
                        ),
                    }
                )
        elif s1_ok and not rk_ok:
            rerank_regressions_count += 1
            if len(bucket_regressions) < max_examples:
                bucket_regressions.append(
                    {
                        "index": r.index,
                        "category": r.category,
                        "expected": "|".join(r.expected),
                        "stage1_top1": s1_top.text,
                        "teacher_top1": topk_cand.text,
                        "stage1_margin": None if math.isinf(margin) else round(margin, 3),
                        "teacher_ll_diff": round(
                            _teacher_ll_effective(topk_cand, params.closure_weight)
                            - _teacher_ll_effective(s1_top, params.closure_weight),
                            3,
                        ),
                    }
                )

        if rk_full is None:
            recall_miss_count += 1
            if oracle_ok:
                recall_miss_oracle_rescued += 1
            if len(bucket_recall_miss) < max_examples:
                bucket_recall_miss.append(
                    {
                        "index": r.index,
                        "category": r.category,
                        "expected": "|".join(r.expected),
                        "stage1_top1": s1_top.text,
                        "oracle_rescues_if_in_pool": oracle_ok,
                        "keystrokes": r.keystrokes,
                    }
                )
        elif not rk_ok:
            # Gold candidate IS in Top-K, yet fused Teacher did not rank it #1
            gold_cand = poolk[rk_full - 1]
            if not pure_k_ok:
                bayes_floor_count += 1
                if len(bucket_bayes_floor) < max_examples:
                    pure_winner = poolk[idx_pure_k]
                    bucket_bayes_floor.append(
                        {
                            "index": r.index,
                            "category": r.category,
                            "expected": "|".join(r.expected),
                            "gold_stage1_rank": rk_full,
                            "stage1_top1": s1_top.text,
                            "teacher_top1": topk_cand.text,
                            "pure_teacher_top1": pure_winner.text,
                            "teacher_ll_gold_minus_winner": round(
                                _teacher_ll_effective(gold_cand, params.closure_weight)
                                - _teacher_ll_effective(pure_winner, params.closure_weight),
                                3,
                            ),
                        }
                    )
            else:
                prior_locked_count += 1

    denom = max(1, n)
    ci_cur_lo, ci_cur_hi = wilson_95_ci(cur1_hits, n)
    ci_rk_lo, ci_rk_hi = wilson_95_ci(rerankk_hits, n)

    cat_rows: list[dict[str, Any]] = []
    for cat_name in sorted(by_cat):
         st = by_cat[cat_name]
         cn = max(1, st["n"])
         cat_rows.append(
             {
                 "category": cat_name,
                 "cases": st["n"],
                 "cur_at_1": round(st["cur1"] / cn, 6),
                 "hit_at_8": round(st["hit8"] / cn, 6),
                 "hit_at_k": round(st["hitk"] / cn, 6),
                 "t_rerank_at_8": round(st["rerank8"] / cn, 6),
                 "t_rerank_at_k": round(st["rerankk"] / cn, 6),
                 "t_oracle_exp": round(st["oracle_exp"] / cn, 6),
                 "rerank_gain_at_k": round((st["rerankk"] - st["cur1"]) / cn, 6),
             }
         )

    pareto = compute_margin_pareto(bundle, ungated, rerank_k=rerank_k)
    sample_row = rows[0]

    return {
        "dataset": bundle.name,
        "path": bundle.path,
        "mode": mode_label,
        "is_oracle_upper_bound": is_oracle_upper_bound,
        "sentences": n,
        "pool_k": effective_k_max,
        "snapshot_meta": {
            "code_mode": sample_row.code_mode,
            "app_profile": sample_row.app_profile,
            "stem2": sample_row.stem2,
            "has_fivegram": sample_row.has_fivegram,
            "beam_width": sample_row.beam_width,
            "freeze_horizon_keys": sample_row.freeze_horizon_keys,
            "max_score_residual": round(bundle.max_score_residual, 6),
        },
        "params": params.to_dict(),
        "metrics": {
            "cur_at_1_hits": cur1_hits,
            "cur_at_1": round(cur1_hits / denom, 6),
            "cur_at_1_wilson95": [round(ci_cur_lo, 6), round(ci_cur_hi, 6)],
            "cur_at_1_nocase": round(cur1_nocase_hits / denom, 6),
            "hit_at_5_hits": hit5_hits,
            "hit_at_5": round(hit5_hits / denom, 6),
            "hit_at_8_hits": hit8_hits,
            "hit_at_8": round(hit8_hits / denom, 6),
            "hit_at_k_hits": hitk_hits,
            "hit_at_k": round(hitk_hits / denom, 6),
            "t_rerank_at_8_hits": rerank8_hits,
            "t_rerank_at_8": round(rerank8_hits / denom, 6),
            "t_rerank_at_8_nocase": round(rerank8_nocase_hits / denom, 6),
            "t_rerank_at_k_hits": rerankk_hits,
            "t_rerank_at_k": round(rerankk_hits / denom, 6),
            "t_rerank_at_k_wilson95": [round(ci_rk_lo, 6), round(ci_rk_hi, 6)],
            "t_rerank_at_k_nocase": round(rerankk_nocase_hits / denom, 6),
            "t_gated_at_k_hits": gatedk_hits,
            "t_gated_at_k": round(gatedk_hits / denom, 6),
            "gated_escalated_pct": round(gated_escalated / denom * 100.0, 2),
            "t_oracle_exp_hits": oracle_exp_hits,
            "t_oracle_exp": round(oracle_exp_hits / denom, 6),
            "t_pure_teacher_at_k": round(pure_teacher_k_hits / denom, 6),
            "t_pure_teacher_oracle_exp": round(pure_teacher_oracle_hits / denom, 6),
        },
        "decomposition": {
            "rerank_gain_at_8": round((rerank8_hits - cur1_hits) / denom, 6),
            "rerank_gain_at_k": round((rerankk_hits - cur1_hits) / denom, 6),
            "rerank_wins": rerank_wins_count,
            "rerank_regressions": rerank_regressions_count,
            "recall_gap_count": recall_miss_count,
            "recall_gap": round(recall_miss_count / denom, 6),
            "recall_gap_oracle_rescuable_count": recall_miss_oracle_rescued,
            "in_pool_unrecovered_count": hitk_hits - rerankk_hits,
            "bayes_floor_count": bayes_floor_count,
            "bayes_floor": round(bayes_floor_count / denom, 6),
            "prior_locked_count": prior_locked_count,
            "prior_locked": round(prior_locked_count / denom, 6),
            "symmetry_guard_saves": sym_guard_saves,
        },
        "by_category": cat_rows,
        "margin_pareto": pareto,
        "examples": {
            "teacher_recovered_wins": bucket_wins,
            "recall_misses": bucket_recall_miss,
            "bayes_floor_disagreements": bucket_bayes_floor,
            "teacher_regressions": bucket_regressions,
        },
    }


# ---------------------------------------------------------------------------
# Human-Readable Console Formatting
# ---------------------------------------------------------------------------


def _pct(val: float) -> str:
    return f"{val * 100.0:6.2f}%"


def _signed_pp(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100.0:.2f}pp"


def print_overview_table(title: str, reports: Sequence[dict[str, Any]]) -> None:
    if not reports:
        return
    k = reports[0]["pool_k"]
    hit_k_col = f"Hit@{k}"
    rer_k_col = f"T_Rer@{k}"
    print(f"\n=== {title} ===")
    header = (
        f"{'Dataset':<22} {'N':>5} {'Cur@1':>8} {'Hit@8':>8} {hit_k_col:>8} "
        f"{'T_Rer@8':>8} {rer_k_col:>8} {'T_Orc+E':>8} "
        f"{'Gain@K':>8} {'RecGap':>7} {'BayesFl':>8}"
    )
    print(header)
    print("-" * len(header))
    for rep in reports:
        m = rep["metrics"]
        d = rep["decomposition"]
        print(
            f"{rep['dataset']:<22} {rep['sentences']:>5d} "
            f"{_pct(m['cur_at_1']):>8} {_pct(m['hit_at_8']):>8} {_pct(m['hit_at_k']):>8} "
            f"{_pct(m['t_rerank_at_8']):>8} {_pct(m['t_rerank_at_k']):>8} {_pct(m['t_oracle_exp']):>8} "
            f"{_signed_pp(d['rerank_gain_at_k']):>8} {_pct(d['recall_gap']):>7} {_pct(d['bayes_floor']):>8}"
        )


def print_detailed_report(rep: dict[str, Any], show_examples: int) -> None:
    meta = rep["snapshot_meta"]
    m = rep["metrics"]
    d = rep["decomposition"]
    p = rep["params"]
    k = rep["pool_k"]

    banner_tag = (
        " [ORACLE GRID UPPER BOUND — IN-SPLIT TUNED, NOT BLIND HOLDOUT!]"
        if rep["is_oracle_upper_bound"]
        else f" [{rep['mode']}]"
    )
    print(f"\n--- Dataset: {rep['dataset']} ({rep['sentences']} sentences){banner_tag} ---")
    print(
        f"Snapshot   : code_mode={meta['code_mode']}, profile={meta['app_profile']}, "
        f"stem2={meta['stem2']}, fivegram={meta['has_fivegram']}, "
        f"beam={meta['beam_width']}, freeze={meta['freeze_horizon_keys']}, K={k}"
    )
    print(
        f"Params     : alpha={p['alpha']}, beta={p['lm_scale_beta']}, gamma={p['char_bonus_gamma']}, "
        f"eos_w={p['closure_weight']}, tau={p['margin_tau']}, sym_guard={p['symmetry_guard']}"
    )
    print(
        f"Stage-1    : Cur@1={_pct(m['cur_at_1']).strip()} (no-case {_pct(m['cur_at_1_nocase']).strip()}) | "
        f"Hit@5={_pct(m['hit_at_5']).strip()} | Hit@8={_pct(m['hit_at_8']).strip()} | Hit@{k}={_pct(m['hit_at_k']).strip()}"
    )
    print(
        f"Teacher    : T_Rerank@8={_pct(m['t_rerank_at_8']).strip()} ({_signed_pp(d['rerank_gain_at_8'])}) | "
        f"T_Rerank@{k}={_pct(m['t_rerank_at_k']).strip()} ({_signed_pp(d['rerank_gain_at_k'])}, "
        f"+{d['rerank_wins']}W/-{d['rerank_regressions']}L) | "
        f"T_Oracle+Exp={_pct(m['t_oracle_exp']).strip()}"
    )
    print(
        f"Attribution: Recall_Gap={d['recall_gap_count']} ({_pct(d['recall_gap']).strip()}, "
        f"{d['recall_gap_oracle_rescuable_count']} rescuable if in pool) | "
        f"Bayes_Floor={d['bayes_floor_count']} ({_pct(d['bayes_floor']).strip()}) | "
        f"Prior_Locked={d['prior_locked_count']} | SymGuard_Saves={d['symmetry_guard_saves']}"
    )

    hit_k_col = f"Hit@{k}"
    rer_k_col = f"T_Rer@{k}"
    acc_k_col = f"Acc@1(Top{k})"

    if len(rep["by_category"]) > 1:
        print(f"\n  [Category Breakdown — {rep['dataset']}]")
        print(
            f"  {'Category':<20} {'N':>5} {'Cur@1':>8} {'Hit@8':>8} "
            f"{hit_k_col:>8} {'T_Rer@8':>8} {rer_k_col:>8} {'Gain@K':>8}"
        )
        for c in rep["by_category"]:
            print(
                f"  {c['category']:<20} {c['cases']:>5d} {_pct(c['cur_at_1']):>8} {_pct(c['hit_at_8']):>8} "
                f"{_pct(c['hit_at_k']):>8} {_pct(c['t_rerank_at_8']):>8} "
                f"{_pct(c['t_rerank_at_k']):>8} {_signed_pp(c['rerank_gain_at_k']):>8}"
            )

    print(f"\n  [Margin-Gate Pareto Curve (Δs = s1 - s2 < tau) — {rep['dataset']}]")
    print(
        f"  {'tau':>6} {'Escalated':>12} {'Esc%':>7} {'Skip@0µs':>9} "
        f"{'Acc@1(Top8)':>12} {acc_k_col:>12} {'ΔAcc@K':>9} {'GainRet%':>9}"
    )
    for pt in rep["margin_pareto"]:
        tau_str = str(pt["tau"])
        esc_str = f"{pt['escalated']}/{pt['total']}"
        print(
            f"  {tau_str:>6} {esc_str:>12} {pt['escalated_pct']:>6.2f}% {pt['skipped_0us_pct']:>8.2f}% "
            f"{_pct(pt['acc_top_8']):>12} {_pct(pt['acc_top_k']):>12} "
            f"{_signed_pp(pt['delta_acc_top_k']):>9} {pt['gain_retained_pct']:>8.1f}%"
        )

    if show_examples <= 0:
        return

    exs = rep["examples"]
    if exs["teacher_recovered_wins"]:
        print(f"\n  [Examples: Teacher-Recovered Wins (showing {len(exs['teacher_recovered_wins'])})]")
        for e in exs["teacher_recovered_wins"]:
            print(
                f"    #{e['index']} [{e['category']}] Stage1 #1={e['stage1_top1']!r} -> "
                f"Teacher #1={e['teacher_top1']!r} (was rank #{e['stage1_gold_rank']}, "
                f"Δs1={e['stage1_margin']}, Δll={e['teacher_ll_gain']:+.2f})"
            )
    if exs["recall_misses"]:
        print(f"\n  [Examples: Stage-1 Recall Misses (expected not in Top-{k})]")
        for e in exs["recall_misses"]:
            orc_tag = "Oracle=WIN" if e["oracle_rescues_if_in_pool"] else "Oracle=MISS"
            print(
                f"    #{e['index']} [{e['category']}] exp={e['expected']!r} | "
                f"Stage1 #1={e['stage1_top1']!r} | {orc_tag} | keys={e['keystrokes']}"
            )
    if exs["bayes_floor_disagreements"]:
        print(f"\n  [Examples: Bayes Floor / Context-Free Teacher Disagreements]")
        for e in exs["bayes_floor_disagreements"]:
            print(
                f"    #{e['index']} [{e['category']}] exp={e['expected']!r} (Stage1 #{e['gold_stage1_rank']}) | "
                f"Teacher #1={e['teacher_top1']!r} (pure={e['pure_teacher_top1']!r}, "
                f"ll_gold-winner={e['teacher_ll_gold_minus_winner']:+.2f})"
            )
    if exs["teacher_regressions"]:
        print(f"\n  [Examples: Teacher Regressions (Stage-1 #1 flipped wrong)]")
        for e in exs["teacher_regressions"]:
            print(
                f"    #{e['index']} [{e['category']}] exp={e['expected']!r} | "
                f"Stage1 #1={e['stage1_top1']!r} -> Flipped={e['teacher_top1']!r} "
                f"(Δs1={e['stage1_margin']}, Δll={e['teacher_ll_diff']:+.2f})"
            )


# ---------------------------------------------------------------------------
# End-to-End Orchestration Pipeline
# ---------------------------------------------------------------------------


def run_evaluation_pipeline(
    dev_path: str | None,
    eval_paths: Sequence[str],
    teacher_id: str,
    backend_factory: Callable[[], TeacherBackend],
    load_in_4bit: bool = False,
    batch_size: int = 32,
    left_anchor: str = DEFAULT_LEFT_ANCHOR,
    closure_token: str = DEFAULT_CLOSURE_TOKEN,
    base_params: FusionParams = FusionParams(),
    enable_grid_search: bool = True,
    rerank_k: int = 0,
    score_tol: float = 0.02,
    cache_path: Path | None = None,
    show_examples: int = 5,
    out_json_path: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    dev_bundle = load_nbest_dataset(dev_path, score_tol=score_tol) if dev_path else None
    eval_bundles = [load_nbest_dataset(p, score_tol=score_tol) for p in eval_paths]
    all_bundles = ([dev_bundle] if dev_bundle is not None else []) + eval_bundles
    if not all_bundles:
        raise ValueError("At least one of --dev or --eval must be provided")

    score_stats = populate_teacher_scores(
        bundles=all_bundles,
        backend_factory=backend_factory,
        teacher_id=teacher_id,
        load_in_4bit=load_in_4bit,
        left_anchor=left_anchor,
        closure_token=closure_token,
        batch_size=batch_size,
        cache_path=cache_path,
    )

    if not quiet:
        print(
            f"[Scores] Teacher={teacher_id} | unique_seqs={score_stats.unique_queries} "
            f"(cache_hits={score_stats.cache_hits}, gpu_scored={score_stats.cache_misses}) "
            f"in {score_stats.elapsed_sec:.2f}s"
        )

    calibration_meta: dict[str, Any] | None = None
    dev_report: dict[str, Any] | None = None
    oracle_reports: list[dict[str, Any]] = []

    if dev_bundle is not None:
        if enable_grid_search:
            active_params, calibration_meta = calibrate_on_dev(
                dev_bundle,
                base_params=base_params,
                rerank_k=rerank_k,
            )
            primary_mode = "dev_calibrated"
            if not quiet:
                print(
                    f"[Calibration] Tuned strictly on --dev ({dev_bundle.name}, N={len(dev_bundle.rows)}) "
                    f"in {calibration_meta['elapsed_ms']:.1f}ms -> "
                    f"alpha={active_params.alpha}, beta={active_params.beta}, "
                    f"gamma={active_params.gamma}, tau={active_params.margin_tau}"
                )
        else:
            active_params = base_params
            primary_mode = "fixed_manual_with_dev"

        dev_report = evaluate_dataset(
            dev_bundle,
            params=active_params,
            rerank_k=rerank_k,
            max_examples=show_examples,
            mode_label=f"{primary_mode}_dev_split",
            is_oracle_upper_bound=False,
        )
        eval_reports = [
            evaluate_dataset(
                b,
                params=active_params,
                rerank_k=rerank_k,
                max_examples=show_examples,
                mode_label="blind_holdout_from_dev",
                is_oracle_upper_bound=False,
            )
            for b in eval_bundles
        ]
    else:
        # Zero --dev provided: NEVER silently tune on holdout!
        active_params = base_params
        primary_mode = "fixed_defaults"
        eval_reports = [
            evaluate_dataset(
                b,
                params=active_params,
                rerank_k=rerank_k,
                max_examples=show_examples,
                mode_label="fixed_defaults_zero_tuning",
                is_oracle_upper_bound=False,
            )
            for b in eval_bundles
        ]
        if enable_grid_search:
            for b in eval_bundles:
                oracle_params, _ = calibrate_on_dev(
                    b,
                    base_params=base_params,
                    rerank_k=rerank_k,
                )
                oracle_reports.append(
                    evaluate_dataset(
                        b,
                        params=oracle_params,
                        rerank_k=rerank_k,
                        max_examples=0,
                        mode_label="ORACLE_GRID_UPPER_BOUND",
                        is_oracle_upper_bound=True,
                    )
                )

    if not quiet:
        if dev_report is not None:
            print_overview_table("Dev Calibration Split Summary", [dev_report])
        if eval_reports:
            title = (
                "Blind Holdout Evaluation Summary (Frozen Dev Hyperparameters)"
                if dev_bundle is not None
                else "Evaluation Summary [FIXED DEFAULT PARAMS — ZERO HOLDOUT TUNING]"
            )
            print_overview_table(title, eval_reports)

        if oracle_reports:
            print(
                "\nWARNING: [ORACLE GRID UPPER BOUND] --dev was NOT provided. "
                "The table below tunes (alpha, beta, gamma) in-split on each eval file "
                "solely as a theoretical diagnostic upper bound. DO NOT report these as blind holdout numbers!"
            )
            print_overview_table("[ORACLE GRID UPPER BOUND] In-Split Ceiling", oracle_reports)

        if dev_report is not None:
            print_detailed_report(dev_report, show_examples=show_examples)
        for rep in eval_reports:
            print_detailed_report(rep, show_examples=show_examples)

    full_payload: dict[str, Any] = {
        "schema": "tiger_teacher_ceiling_report_v1",
        "timestamp_unix": int(time.time()),
        "teacher": teacher_id,
        "load_in_4bit": load_in_4bit,
        "left_anchor": left_anchor,
        "closure_token": closure_token,
        "primary_mode": primary_mode,
        "score_stats": dataclasses.asdict(score_stats),
        "calibration": calibration_meta,
        "active_params": active_params.to_dict(),
        "dev_report": dev_report,
        "eval_reports": eval_reports,
    }
    if oracle_reports:
        full_payload["oracle_in_split_upper_bound"] = oracle_reports

    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with out_json_path.open("w", encoding="utf-8") as fh:
            json.dump(full_payload, fh, ensure_ascii=False, indent=2)
        if not quiet:
            print(f"\n[Report] Wrote JSON report to {out_json_path}")

    return full_payload


# ---------------------------------------------------------------------------
# Deterministic Offline `--self-test`
# ---------------------------------------------------------------------------


def _make_cand(
    rank: int,
    text: str,
    lm_score: float,
    channel_score: float,
    has_incomplete_tail: bool = False,
    span_kinds: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "text": text,
        "total_score": round(lm_score + channel_score, 6),
        "lm_score": round(lm_score, 6),
        "channel_score": round(channel_score, 6),
        "has_incomplete_tail": has_incomplete_tail,
        "span_kinds": span_kinds or (["primary2", "incomplete_tail"] if has_incomplete_tail else ["primary2"]),
    }


def _make_row(
    index: int,
    category: str,
    expected: list[str],
    keystrokes: str,
    hit_rank: int | None,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "index": index,
        "category": category,
        "expected": expected,
        "keystrokes": keystrokes,
        "code_mode": "standard",
        "app_profile": "general",
        "stem2": False,
        "has_fivegram": False,
        "beam_width": 48,
        "freeze_horizon_keys": 8,
        "top_k": 16,
        "committed_prefix": "",
        "hit_rank": hit_rank,
        "candidates": candidates,
    }


def run_self_test() -> None:
    """Comprehensive deterministic self-test (zero network, GPU, or pip packages needed)."""
    phrase_lls = {
        # Dev calibration cases
        "早上起来选喝一杯温水": -27.5,
        "早上起来先喝一杯温水": -17.2,  # Clear Teacher rescue
        "我们需要重够这个模块": -28.0,
        "我们需要重构这个模块": -16.8,  # Clear Teacher rescue
        "今天下午三点开会": -14.5,      # High-margin Stage-1 already correct
        "今天下午三点开回": -26.0,
        "请把配置文件发给我": -16.2,
        "请把配制文件发给我": -25.8,
        # Eval cases
        "打开终端运行测试": -15.4,      # Easy high-margin Stage-1 win (Δs = 4.5 -> skipped at tau=2.0)
        "打开终端运形测试": -27.0,
        "用 github 提交代码": -22.5,    # Case-insensitive Stage-1 hit, exact miss
        "用 GitHub 提交代码": -15.8,    # Teacher rescues exact casing!
        "代码评审通过之后合并": -16.9,  # Teacher rescue from rank #2 (close margin Δs = 0.45)
        "代码评深通过之后合并": -27.4,
        "给你回电话": -13.4,            # Stage-1 #1 (expected), symmetric with 给您回电话
        "给您回电话": -11.6,            # Mock web-LLM prefers 您 by +1.8 nats -> Symmetry Guard blocks flip!
        "他今天在家休息": -14.8,        # Stage-1 #1 (expected), pronoun symmetry with 她
        "她今天在家休息": -13.3,        # Mock web-LLM prefers 她 by +1.5 nats -> Symmetry Guard blocks flip!
        "万先生今天到": -13.0,          # Contextless surname tie: Teacher ALSO prefers 万先生 -> Bayes Floor!
        "武先生今天到": -14.9,
        "微服务架构零拷贝优化": -17.1,  # Absent from Stage-1 Top-K -> Recall Miss, rescued by T_Oracle+Exp!
        "微服务架够零拷贝优化": -28.5,
        "微服务架构零拷备优化": -29.2,
        "正在输入未完成前缀": -18.0,    # Tested with both has_incomplete_tail=True and False
    }
    eos_lps = {
        "正在输入未完成前缀": -1.25,
    }

    with tempfile.TemporaryDirectory(prefix="tiger_ceiling_selftest_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Verify `lm_score + channel_score == total_score` validation catches bad snapshots
        bad_path = tmp_dir / "corrupt.jsonl"
        bad_row = _make_row(
            0,
            "everyday_chat",
            ["测试"],
            "ceshi",
            1,
            [
                {
                    "rank": 1,
                    "text": "测试",
                    "total_score": -10.0,
                    "lm_score": -15.0,
                    "channel_score": 4.2,  # -15.0 + 4.2 = -10.8 != -10.0 (residual 0.8)
                    "has_incomplete_tail": False,
                    "span_kinds": ["primary2"],
                }
            ],
        )
        bad_path.write_text(json.dumps(bad_row, ensure_ascii=False) + "\n", encoding="utf-8")
        caught_bad_score = False
        try:
            load_nbest_dataset(bad_path, score_tol=0.02)
        except ValueError as exc:
            caught_bad_score = "failed score invariant" in str(exc)
        assert caught_bad_score, "Expected load_nbest_dataset to reject corrupted total_score"

        # 2. Construct synthetic dev (.jsonl) and blind eval (.jsonl.gz) snapshots
        dev_rows = [
            _make_row(
                0,
                "everyday_chat",
                ["早上起来先喝一杯温水"],
                "onyfpvahbqpdonfiecbkoaks",
                2,
                [
                    _make_cand(1, "早上起来选喝一杯温水", -34.10, 15.68),
                    _make_cand(2, "早上起来先喝一杯温水", -34.65, 15.68),
                ],
            ),
            _make_row(
                1,
                "tech_dev",
                ["我们需要重构这个模块"],
                "tuvjxy",
                2,
                [
                    _make_cand(1, "我们需要重够这个模块", -31.20, 14.20),
                    _make_cand(2, "我们需要重构这个模块", -31.85, 14.20),
                ],
            ),
            _make_row(
                2,
                "everyday_chat",
                ["今天下午三点开会"],
                "jtxwsdkh",
                1,
                [
                    _make_cand(1, "今天下午三点开会", -21.00, 12.80),
                    _make_cand(2, "今天下午三点开回", -25.20, 12.80),
                ],
            ),
            _make_row(
                3,
                "work_prose",
                ["请把配置文件发给我"],
                "qbpzwjfgw",
                2,
                [
                    _make_cand(1, "请把配制文件发给我", -29.00, 14.40),
                    _make_cand(2, "请把配置文件发给我", -29.50, 14.40),
                ],
            ),
        ]
        dev_path = tmp_dir / "chime_dev.jsonl"
        with dev_path.open("w", encoding="utf-8") as fh:
            for r in dev_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        eval_rows = [
            # Easy high-margin Stage-1 #1 (Δs = 4.60 -> skipped at tau <= 4.0)
            _make_row(
                0,
                "tech_dev",
                ["打开终端运行测试"],
                "dkzdyxcs",
                1,
                [
                    _make_cand(1, "打开终端运行测试", -20.40, 12.80),
                    _make_cand(2, "打开终端运形测试", -25.00, 12.80),
                ],
            ),
            # Mixed ZH/EN with Pangu whitespace & exact casing rescue (Δs = 0.50)
            _make_row(
                1,
                "mixed_zh_en",
                ["用GitHub提交代码"],
                "ygithubtjdm",
                2,
                [
                    _make_cand(1, "用 github 提交代码", -24.10, 11.20, span_kinds=["primary2", "eng_auto"]),
                    _make_cand(2, "用 GitHub 提交代码", -24.60, 11.20, span_kinds=["primary2", "eng_cap"]),
                ],
            ),
            # Pure ZH Teacher-recovered win (Δs = 0.45)
            _make_row(
                2,
                "tech_dev",
                ["代码评审通过之后合并"],
                "dmpstgzhhb",
                2,
                [
                    _make_cand(1, "代码评深通过之后合并", -32.00, 16.00),
                    _make_cand(2, "代码评审通过之后合并", -32.45, 16.00),
                ],
            ),
            # Politeness symmetry guard case: Stage-1 #1 is 给你回电话, Mock LLM prefers 给您回电话
            _make_row(
                3,
                "everyday_chat",
                ["给你回电话"],
                "gnhdh",
                1,
                [
                    _make_cand(1, "给你回电话", -16.20, 8.00),
                    _make_cand(2, "给您回电话", -16.55, 8.00),
                ],
            ),
            # Pronoun symmetry guard case: Stage-1 #1 is 他今天在家休息, Mock LLM prefers 她今天在家休息
            _make_row(
                4,
                "everyday_chat",
                ["他今天在家休息"],
                "tjtzjxx",
                1,
                [
                    _make_cand(1, "他今天在家休息", -20.10, 11.20),
                    _make_cand(2, "她今天在家休息", -20.45, 11.20),
                ],
            ),
            # Bayes floor case: 武先生今天到 at #2, both Stage-1 and Teacher prefer 万先生今天到
            _make_row(
                5,
                "everyday_chat",
                ["武先生今天到"],
                "wxsjtd",
                2,
                [
                    _make_cand(1, "万先生今天到", -18.50, 9.60),
                    _make_cand(2, "武先生今天到", -19.10, 9.60),
                ],
            ),
            # Recall miss case: expected absent from candidates, rescued by T_Oracle+Exp;
            # also includes an IncompleteTail candidate to verify eos_lp == 0.0!
            _make_row(
                6,
                "tech_dev",
                ["微服务架构零拷贝优化"],
                "wfwjglkbyh",
                None,
                [
                    _make_cand(1, "微服务架够零拷贝优化", -35.00, 16.00),
                    _make_cand(2, "正在输入未完成前缀", -36.50, 15.20, has_incomplete_tail=True),
                    _make_cand(3, "正在输入未完成前缀", -37.20, 15.20, has_incomplete_tail=False),
                ],
            ),
        ]
        eval_gz_path = tmp_dir / "chime_holdout.jsonl.gz"
        with gzip.open(eval_gz_path, "wt", encoding="utf-8") as gz_fh:
            for r in eval_rows:
                gz_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        cache_path = tmp_dir / "teacher_cache.json.gz"
        out_json = tmp_dir / "ceiling_report.json"
        mock_teacher = MockTeacherBackend(phrase_ll_overrides=phrase_lls, eos_overrides=eos_lps)

        # 3. Run full pipeline (Pass 1: populates cache, calibrates on dev, evaluates .jsonl.gz holdout)
        report1 = run_evaluation_pipeline(
            dev_path=str(dev_path),
            eval_paths=[str(eval_gz_path)],
            teacher_id="mock-qwen3-test",
            backend_factory=lambda: mock_teacher,
            cache_path=cache_path,
            out_json_path=out_json,
            quiet=True,
        )
        assert mock_teacher.calls > 0
        assert report1["score_stats"]["cache_misses"] > 0
        assert report1["score_stats"]["cache_hits"] == 0
        assert out_json.exists(), "Expected JSON report to be exported"
        exported = json.loads(out_json.read_text(encoding="utf-8"))
        assert exported["schema"] == "tiger_teacher_ceiling_report_v1"
        assert exported["primary_mode"] == "dev_calibrated"

        # 4. Verify IncompleteTail closure suppression directly on loaded bundle
        check_bundle = load_nbest_dataset(eval_gz_path)
        populate_teacher_scores(
            bundles=[check_bundle],
            backend_factory=lambda: MockTeacherBackend(forbid_inference=True),
            teacher_id="mock-qwen3-test",
            load_in_4bit=False,
            left_anchor=DEFAULT_LEFT_ANCHOR,
            closure_token=DEFAULT_CLOSURE_TOKEN,
            batch_size=8,
            cache_path=cache_path,
        )
        open_tail_cand = check_bundle.rows[6].candidates[1]
        closed_cand = check_bundle.rows[6].candidates[2]
        assert open_tail_cand.has_incomplete_tail is True
        assert open_tail_cand.eos_lp == 0.0, f"IncompleteTail must force eos_lp=0.0, got {open_tail_cand.eos_lp}"
        assert closed_cand.has_incomplete_tail is False
        assert abs(closed_cand.eos_lp - (-1.25)) < 1e-5, f"Closed cand should keep eos_lp=-1.25, got {closed_cand.eos_lp}"
        assert abs(open_tail_cand.cand_ll - closed_cand.cand_ll) < 1e-5

        # 5. Verify 100% cache hit on Pass 2 (forbid_inference=True guarantees zero backend calls)
        report2 = run_evaluation_pipeline(
            dev_path=str(dev_path),
            eval_paths=[str(eval_gz_path)],
            teacher_id="mock-qwen3-test",
            backend_factory=lambda: MockTeacherBackend(forbid_inference=True),
            cache_path=cache_path,
            quiet=True,
        )
        assert report2["score_stats"]["cache_misses"] == 0
        assert report2["score_stats"]["cache_hits"] == report1["score_stats"]["unique_queries"]
        assert report2["eval_reports"][0]["metrics"] == report1["eval_reports"][0]["metrics"]

        # 6. Verify 4-metric decomposition, whitespace/case matching, & Symmetry Guard
        dev_m = report1["dev_report"]["metrics"]
        assert dev_m["cur_at_1_hits"] == 1
        assert dev_m["t_rerank_at_k_hits"] == 4, f"Expected 4/4 on dev after calibration, got {dev_m}"

        ev = report1["eval_reports"][0]
        em = ev["metrics"]
        ed = ev["decomposition"]
        # Stage-1 exact hits on eval: rows 0, 3, 4 => 3/7; row 1 ('用 github 提交代码') is nocase hit => 4/7!
        assert em["cur_at_1_hits"] == 3, f"Unexpected Cur@1: {em}"
        assert abs(em["cur_at_1_nocase"] - 4 / 7) < 1e-5, f"Expected 4/7 nocase Cur@1: {em}"
        # Hit@K: rows 0..5 in pool (6/7), row 6 is Recall Miss (1/7)
        assert em["hit_at_k_hits"] == 6
        assert ed["recall_gap_count"] == 1
        # Teacher rerank with Symmetry Guard: rows 0, 1, 2, 3, 4 => 5/7! (row 5 is Bayes floor, row 6 is Recall miss)
        assert em["t_rerank_at_k_hits"] == 5, f"Expected 5/7 T_Rerank@K hits with Symmetry Guard, got {em}"
        assert ed["rerank_wins"] == 2
        assert ed["rerank_regressions"] == 0
        assert ed["bayes_floor_count"] == 1
        assert ed["symmetry_guard_saves"] == 2
        # Oracle+Exp rescues row 6 => 6/7!
        assert em["t_oracle_exp_hits"] == 6, f"Expected 6/7 T_Oracle+Exp hits, got {em}"
        assert em["t_rerank_at_8"] <= em["hit_at_8"] + 1e-9
        assert em["t_rerank_at_k"] <= em["hit_at_k"] + 1e-9

        # Disable Symmetry Guard and verify that rows 3 & 4 DO flip to 您 / 她 (3/7 instead of 5/7)
        report_nosym = run_evaluation_pipeline(
            dev_path=str(dev_path),
            eval_paths=[str(eval_gz_path)],
            teacher_id="mock-qwen3-test",
            backend_factory=lambda: MockTeacherBackend(forbid_inference=True),
            base_params=FusionParams(symmetry_guard=False),
            cache_path=cache_path,
            quiet=True,
        )
        nosym_ev = report_nosym["eval_reports"][0]
        assert nosym_ev["metrics"]["t_rerank_at_k_hits"] == 3, (
            f"Without symmetry guard, polite/pronoun web bias should flip rows 3 & 4: {nosym_ev['metrics']}"
        )
        assert nosym_ev["decomposition"]["rerank_regressions"] == 2

        # 7. Verify Margin Gate Pareto monotonicity & 0µs skipping of high-margin row 0
        pareto = ev["margin_pareto"]
        esc_seq = [pt["escalated"] for pt in pareto]
        assert esc_seq == sorted(esc_seq), f"Escalated count must be monotonic in tau: {esc_seq}"
        assert pareto[0]["tau"] == 0.0 and pareto[0]["escalated"] == 0
        assert pareto[0]["hits_top_k"] == em["cur_at_1_hits"]
        tau1_entry = next(pt for pt in pareto if pt["tau"] == 1.0)
        assert tau1_entry["escalated"] < 7, "High-margin row 0 (Δs=4.6) must skip reranking at tau=1.0"
        assert tau1_entry["hits_top_k"] == 5, "tau=1.0 should still capture close-margin wins (Δs=0.45, 0.50)"

        # 8. Verify Mode B (`--eval` without `--dev`): fixed defaults + quarantined ORACLE banner
        report_no_dev = run_evaluation_pipeline(
            dev_path=None,
            eval_paths=[str(eval_gz_path)],
            teacher_id="mock-qwen3-test",
            backend_factory=lambda: MockTeacherBackend(forbid_inference=True),
            cache_path=cache_path,
            quiet=True,
        )
        assert report_no_dev["primary_mode"] == "fixed_defaults"
        assert report_no_dev["eval_reports"][0]["is_oracle_upper_bound"] is False
        assert "oracle_in_split_upper_bound" in report_no_dev
        assert report_no_dev["oracle_in_split_upper_bound"][0]["is_oracle_upper_bound"] is True

    print("[TEACHER_CEILING_SELFTEST_OK]")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Teacher Ceiling & 4-Metric Attribution Evaluator for tiger-mixed-ime (tiger_nbest_v1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dev",
        type=str,
        default=None,
        help="Optional calibration split (.jsonl or .jsonl.gz), e.g. chime_dev. Hyperparameters tune ONLY on --dev.",
    )
    p.add_argument(
        "--eval",
        type=str,
        nargs="+",
        default=[],
        help="One or more blind evaluation splits (.jsonl or .jsonl.gz), e.g. chime_holdout wanxiang hufu_100.",
    )
    p.add_argument(
        "--teacher",
        type=str,
        default=DEFAULT_TEACHER,
        help="HuggingFace causal LM repo ID (e.g. Qwen/Qwen3-8B-Base, Qwen/Qwen3-14B-Base, Qwen/Qwen3-4B-Base, Qwen/Qwen3-0.6B-Base, or 'mock').",
    )
    p.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="Model floating-point precision.",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Torch execution device.",
    )
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load Teacher in 4-bit NF4 (bitsandbytes) so Qwen3-14B-Base fits on free 15 GB Colab T4 GPUs.",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model/tokenizer code from HuggingFace Hub if required.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batched length-sorted Teacher inference batch size (auto-halves on CUDA OOM).",
    )
    p.add_argument(
        "--left-anchor",
        type=str,
        default=DEFAULT_LEFT_ANCHOR,
        help="Sentence-start context anchor prepended before candidate text.",
    )
    p.add_argument(
        "--closure-token",
        type=str,
        default=DEFAULT_CLOSURE_TOKEN,
        help="Sentence-closure punctuation evaluated when has_incomplete_tail is false.",
    )
    p.add_argument(
        "--closure-weight",
        type=float,
        default=DEFAULT_CLOSURE_WEIGHT,
        help="Weight applied to closure log-prob eos_lp on closed candidates (0.0 for IncompleteTail).",
    )
    p.add_argument(
        "--score-cache",
        type=Path,
        default=None,
        help="Persistent Teacher log-prob cache path (.json, .json.gz, or .pt) for <1s re-runs.",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Default/manual Teacher interpolation weight alpha in [0, 1].",
    )
    p.add_argument(
        "--beta",
        type=float,
        default=DEFAULT_BETA,
        help="Default/manual Teacher log-prob scale beta.",
    )
    p.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help="Default/manual CJK character length compensation gamma.",
    )
    p.add_argument(
        "--margin-tau",
        type=float,
        default=DEFAULT_MARGIN_TAU,
        help="Default/manual Stage-1 top-2 margin threshold tau (use 'inf' to rerank all).",
    )
    p.add_argument(
        "--no-grid-search",
        action="store_true",
        help="Disable hyperparameter grid calibration and use explicit --alpha/--beta/--gamma/--margin-tau.",
    )
    p.add_argument(
        "--rerank-k",
        type=int,
        default=0,
        help="Cap candidate pool K for T_Rerank@K (0 uses full dumped top_k; T_Rerank@8 is always reported).",
    )
    p.add_argument(
        "--symmetry-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Guard context-free symmetric substitutions (你<->您, 他<->她<->它) against web-LLM prior drift.",
    )
    p.add_argument(
        "--symmetry-channel-margin",
        type=float,
        default=0.25,
        help="Max channel-score advantage a symmetric candidate may hold over Stage-1 #1 while guarded.",
    )
    p.add_argument(
        "--symmetry-max-teacher-gap",
        type=float,
        default=4.0,
        help="Max Teacher log-prob gap (nats) suppressed by Symmetry Guard (allows strong intra-sentence cues).",
    )
    p.add_argument(
        "--score-tol",
        type=float,
        default=0.02,
        help="Tolerance for verifying lm_score + channel_score == total_score in tiger_nbest_v1 inputs.",
    )
    p.add_argument(
        "--show-examples",
        type=int,
        default=5,
        help="Number of concrete examples to print per attribution bucket (0 to hide).",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for machine-readable JSON ceiling report.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic offline self-test suite and exit.",
    )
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
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        closure_weight=args.closure_weight,
        margin_tau=args.margin_tau,
        symmetry_guard=args.symmetry_guard,
        symmetry_channel_margin=args.symmetry_channel_margin,
        symmetry_max_teacher_gap=args.symmetry_max_teacher_gap,
    )

    if args.teacher == "mock":
        backend_factory: Callable[[], TeacherBackend] = lambda: MockTeacherBackend()
    else:
        backend_factory = lambda: HuggingFaceTeacherBackend(
            teacher_id=args.teacher,
            dtype_name=args.dtype,
            device_name=args.device,
            load_in_4bit=args.load_in_4bit,
            trust_remote_code=args.trust_remote_code,
        )

    run_evaluation_pipeline(
        dev_path=args.dev,
        eval_paths=args.eval,
        teacher_id=args.teacher,
        backend_factory=backend_factory,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        left_anchor=args.left_anchor,
        closure_token=args.closure_token,
        base_params=base_params,
        enable_grid_search=not args.no_grid_search,
        rerank_k=args.rerank_k,
        score_tol=args.score_tol,
        cache_path=args.score_cache,
        show_examples=args.show_examples,
        out_json_path=args.out_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
