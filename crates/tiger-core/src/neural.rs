//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero-external-dependency, `mmap`-backed
//! `TGRNN01` (`int8`) and `TGRNN02` (BPE + optional `QK-Norm`, tied `int8` embeddings,
//! `Group-64 4-bit affine` `e8_l4` layers) Causal Transformer Reranker (`TinyTransformerLm`).
//!
//! Designed for sub-millisecond Top-K reranking with:
//! - Zero-copy `mmap`-backed per-row `int8` and `Group-64 4-bit affine` weight matrices (`QLinear`)
//! - O(d_model) Self-Normalized Output Head (`SNLM`) avoiding O(vocab_size) softmax
//! - Single-buffer lexicographic Longest-Common-Prefix (LCP) KV cache reuse across Top-K candidates
//! - Lock-free cooperative preemption via `NeuralCancelToken`

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TGRNN01\0";
const MAGIC_V2: &[u8; 8] = b"TGRNN02\0";
const VERSION: u32 = 1;
const VERSION_V2: u32 = 2;
const HEADER_SIZE: usize = 256;
const BMP_TABLE_LEN: usize = 65_536;
const MAX_HIST_TOKENS: usize = 24;
const MAX_WEIGHTS_TRAILING_PAD: usize = 64;

pub const PAD_ID: u16 = 0;
pub const UNK_ID: u16 = 1;
pub const BOS_ID: u16 = 2;
pub const EOS_ID: u16 = 3;
pub const EN_ID: u16 = 4;
pub const NUM_ID: u16 = 5;

pub const FLAG_BPE_TOKENIZER: u32 = 1 << 0;
pub const FLAG_TIED_LM_HEAD: u32 = 1 << 1;
pub const FLAG_QK_NORM: u32 = 1 << 2;
pub const FLAG_LAYER_INT4_G64: u32 = 1 << 3;
pub const FLAG_NO_LM_BIAS: u32 = 1 << 4;
pub const FLAG_EXACT_LOG_Z: u32 = 1 << 5;
const KNOWN_ARCH_FLAGS_MASK: u32 = FLAG_BPE_TOKENIZER
    | FLAG_TIED_LM_HEAD
    | FLAG_QK_NORM
    | FLAG_LAYER_INT4_G64
    | FLAG_NO_LM_BIAS
    | FLAG_EXACT_LOG_Z;

const SPECIAL_TOKENS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];

/// Lock-free cooperative cancellation token checked between candidates during neural reranking.
#[derive(Debug, Clone, Copy)]
pub struct NeuralCancelToken<'a> {
    latest_seq: &'a AtomicU64,
    expected_seq: u64,
}

impl<'a> NeuralCancelToken<'a> {
    pub const fn new(latest_seq: &'a AtomicU64, expected_seq: u64) -> Self {
        Self {
            latest_seq,
            expected_seq,
        }
    }

    #[inline]
    pub fn is_cancelled(self) -> bool {
        self.latest_seq.load(Ordering::Relaxed) != self.expected_seq
    }
}

/// Canonical whitespace normalization for byte-level BPE inputs:
/// strips leading/trailing whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`, `'\u{3000}'`) and collapses
/// interior runs into a single `' '` ONLY when both adjacent kept characters are ASCII.
pub fn normalize_bpe_text(s: &str, buf: &mut String) {
    buf.clear();
    let mut last_kept: Option<char> = None;
    let mut pending_ws = false;
    for ch in s.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n' | '\u{3000}') {
            if last_kept.is_some() {
                pending_ws = true;
            }
        } else {
            if pending_ws {
                if last_kept.is_some_and(|prev| prev.is_ascii()) && ch.is_ascii() {
                    buf.push(' ');
                }
                pending_ws = false;
            }
            buf.push(ch);
            last_kept = Some(ch);
        }
    }
}

#[inline]
fn rd_u16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}

#[inline]
fn rd_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn rd_u64(d: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        d[off],
        d[off + 1],
        d[off + 2],
        d[off + 3],
        d[off + 4],
        d[off + 5],
        d[off + 6],
        d[off + 7],
    ])
}

#[inline]
fn rd_f32(d: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn align4(pos: usize) -> Result<usize, String> {
    pos.checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| "TGRNN01 weight cursor alignment overflow".to_string())
}

fn read_f32_vec(d: &[u8], pos: &mut usize, limit: usize, n: usize, label: &str) -> Result<Vec<f32>, String> {
    let start = align4(*pos)?;
    let byte_len = n
        .checked_mul(4)
        .ok_or_else(|| format!("TGRNN01 {label} byte length overflow"))?;
    let end = start
        .checked_add(byte_len)
        .ok_or_else(|| format!("TGRNN01 {label} offset overflow"))?;
    if end > limit {
        return Err(format!("TGRNN01 truncated while reading {label}"));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let v = rd_f32(d, start + i * 4);
        if !v.is_finite() {
            return Err(format!("TGRNN01 non-finite f32 in {label} at index {i}"));
        }
        out.push(v);
    }
    *pos = end;
    Ok(out)
}

#[derive(Debug, Clone)]
struct QLinearInt8 {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    w_off: usize,
    w_len: usize,
}

#[derive(Debug, Clone)]
struct QLinearInt4G64 {
    rows: usize,
    cols: usize,
    n_groups: usize,
    scales: Vec<f32>,
    mins: Vec<f32>,
    w_off: usize,
    w_len: usize,
}

#[derive(Debug, Clone)]
enum QLinear {
    Int8(QLinearInt8),
    Int4G64(QLinearInt4G64),
}

fn read_qlinear_int8(
    d: &[u8],
    pos: &mut usize,
    limit: usize,
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<QLinearInt8, String> {
    let scales = read_f32_vec(d, pos, limit, rows, label)?;
    let w_off = *pos;
    let w_len = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("TGRNN {label} int8 matrix size overflow"))?;
    let w_end = w_off
        .checked_add(w_len)
        .ok_or_else(|| format!("TGRNN {label} int8 matrix offset overflow"))?;
    if w_end > limit {
        return Err(format!("TGRNN truncated while reading {label} int8 weights"));
    }
    *pos = w_end;
    Ok(QLinearInt8 {
        rows,
        cols,
        scales,
        w_off,
        w_len,
    })
}

fn read_qlinear_int4_g64(
    d: &[u8],
    pos: &mut usize,
    limit: usize,
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<QLinearInt4G64, String> {
    if cols < 64 || cols % 64 != 0 {
        return Err(format!(
            "TGRNN02 {label} int4_g64 requires cols >= 64 and cols % 64 == 0, got {cols}"
        ));
    }
    let n_groups = cols / 64;
    let total_groups = rows
        .checked_mul(n_groups)
        .ok_or_else(|| format!("TGRNN02 {label} int4_g64 group count overflow"))?;
    let scales = read_f32_vec(d, pos, limit, total_groups, &format!("{label}.scales"))?;
    let mins = read_f32_vec(d, pos, limit, total_groups, &format!("{label}.mins"))?;
    let w_off = *pos;
    let row_bytes = cols / 2;
    let w_len = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("TGRNN02 {label} int4_g64 matrix size overflow"))?;
    let w_end = w_off
        .checked_add(w_len)
        .ok_or_else(|| format!("TGRNN02 {label} int4_g64 matrix offset overflow"))?;
    if w_end > limit {
        return Err(format!(
            "TGRNN02 truncated while reading {label} int4_g64 weights"
        ));
    }
    *pos = w_end;
    Ok(QLinearInt4G64 {
        rows,
        cols,
        n_groups,
        scales,
        mins,
        w_off,
        w_len,
    })
}

fn read_layer_qlinear(
    d: &[u8],
    pos: &mut usize,
    limit: usize,
    rows: usize,
    cols: usize,
    use_int4_g64: bool,
    label: &str,
) -> Result<QLinear, String> {
    if use_int4_g64 {
        read_qlinear_int4_g64(d, pos, limit, rows, cols, label).map(QLinear::Int4G64)
    } else {
        read_qlinear_int8(d, pos, limit, rows, cols, label).map(QLinear::Int8)
    }
}

#[derive(Debug, Clone)]
struct TransformerLayer {
    attn_norm_w: Vec<f32>,
    w_q: QLinear,
    w_k: QLinear,
    w_v: QLinear,
    q_norm_w: Option<Vec<f32>>,
    k_norm_w: Option<Vec<f32>>,
    w_o: QLinear,
    ffn_norm_w: Vec<f32>,
    w_gate: QLinear,
    w_up: QLinear,
    w_down: QLinear,
}

/// Reusable per-session scratch workspace for zero-allocation steady-state neural reranking.
#[derive(Debug, Clone, Default)]
pub struct NeuralScratch {
    x: Vec<f32>,
    h_norm: Vec<f32>,
    q: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    x_gsum: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    h_final_cache: Vec<f32>,
    log_z_cache: Vec<f32>,
    step_lp_cache: Vec<f64>,
    hist_tokens: Vec<u16>,
    base_ctx: Vec<u16>,
    cand_tokens_tmp: Vec<u16>,
    norm_buf: String,
    tree_tokens: Vec<u16>,
    tree_pos: Vec<usize>,
    tree_parent: Vec<usize>,
    seq_node_offsets: Vec<(usize, usize)>,
    seq_node_ids: Vec<usize>,
    tree_x: Vec<f32>,
    tree_h: Vec<f32>,
    tree_q: Vec<f32>,
    tree_k: Vec<f32>,
    tree_v: Vec<f32>,
    tree_attn: Vec<f32>,
    tree_gate: Vec<f32>,
    tree_up: Vec<f32>,
    tree_hf: Vec<f32>,
    tree_log_z: Vec<f32>,
    x_pack_16: Vec<[f32; 16]>,
    x_pack_8: Vec<[f32; 8]>,
    x_pack_4: Vec<[f32; 4]>,
    w_f32_buf: Vec<f32>,
    scored_nids: Vec<usize>,
    scored_nid_mark: Vec<u8>,
    logz_max: Vec<f32>,
    logz_sum: Vec<f32>,
    kv_model_fp: (usize, usize, usize, usize, usize),
    kv_root_tokens: Vec<u16>,
    kv_root_k: Vec<f32>,
    kv_root_v: Vec<f32>,
    kv_root_hf: Vec<f32>,
    kv_root_exact_z: Vec<f32>,
}

impl NeuralScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_capacity(&mut self, nn: &TinyTransformerLm) {
        let d_model = nn.d_model;
        let d_ff = nn.d_ff;
        let max_seq = nn.max_seq_len;
        let q_dim = nn.n_heads * nn.head_dim;
        let kv_dim = nn.n_kv_heads * nn.head_dim;
        let kv_total = nn.n_layers * max_seq * kv_dim;
        let hf_total = max_seq * d_model;
        let max_groups = d_model.max(q_dim).max(d_ff).div_ceil(64);

        if self.x.len() < d_model {
            self.x.resize(d_model, 0.0);
        }
        if self.h_norm.len() < d_model {
            self.h_norm.resize(d_model, 0.0);
        }
        if self.q.len() < q_dim {
            self.q.resize(q_dim, 0.0);
        }
        if self.attn_out.len() < q_dim {
            self.attn_out.resize(q_dim, 0.0);
        }
        if self.scores.len() < max_seq {
            self.scores.resize(max_seq, 0.0);
        }
        if self.gate.len() < d_ff {
            self.gate.resize(d_ff, 0.0);
        }
        if self.up.len() < d_ff {
            self.up.resize(d_ff, 0.0);
        }
        if self.x_gsum.len() < max_groups {
            self.x_gsum.resize(max_groups, 0.0);
        }
        if self.k_cache.len() < kv_total {
            self.k_cache.resize(kv_total, 0.0);
        }
        if self.v_cache.len() < kv_total {
            self.v_cache.resize(kv_total, 0.0);
        }
        if self.h_final_cache.len() < hf_total {
            self.h_final_cache.resize(hf_total, 0.0);
        }
        if self.log_z_cache.len() < max_seq {
            self.log_z_cache.resize(max_seq, f32::NAN);
        }
        if self.step_lp_cache.len() < max_seq {
            self.step_lp_cache.resize(max_seq, 0.0);
        }
        let model_fp = (
            nn.data.as_slice().as_ptr() as usize,
            nn.data.as_slice().len(),
            d_model,
            nn.n_layers,
            kv_dim,
        );
        if self.kv_model_fp != model_fp {
            self.kv_model_fp = model_fp;
            self.kv_root_tokens.clear();
        }
        if self.kv_root_k.len() < kv_total {
            self.kv_root_k.resize(kv_total, 0.0);
        }
        if self.kv_root_v.len() < kv_total {
            self.kv_root_v.resize(kv_total, 0.0);
        }
        if self.kv_root_hf.len() < hf_total {
            self.kv_root_hf.resize(hf_total, 0.0);
        }
        if self.kv_root_exact_z.len() < max_seq {
            self.kv_root_exact_z.resize(max_seq, f32::NAN);
        }
    }

    fn ensure_tree_capacity(&mut self, nn: &TinyTransformerLm, m_nodes: usize) {
        let d_model = nn.d_model;
        let d_ff = nn.d_ff;
        let q_dim = nn.n_heads * nn.head_dim;
        let kv_dim = nn.n_kv_heads * nn.head_dim;
        let max_cols = d_model.max(q_dim).max(d_ff);

        if self.scores.len() < nn.max_seq_len {
            self.scores.resize(nn.max_seq_len, 0.0);
        }
        if self.tree_x.len() < m_nodes * d_model {
            self.tree_x.resize(m_nodes * d_model, 0.0);
        }
        if self.tree_h.len() < m_nodes * d_model {
            self.tree_h.resize(m_nodes * d_model, 0.0);
        }
        if self.tree_q.len() < m_nodes * q_dim {
            self.tree_q.resize(m_nodes * q_dim, 0.0);
        }
        if self.tree_k.len() < m_nodes * kv_dim {
            self.tree_k.resize(m_nodes * kv_dim, 0.0);
        }
        if self.tree_v.len() < m_nodes * kv_dim {
            self.tree_v.resize(m_nodes * kv_dim, 0.0);
        }
        if self.tree_attn.len() < m_nodes * q_dim {
            self.tree_attn.resize(m_nodes * q_dim, 0.0);
        }
        if self.tree_gate.len() < m_nodes * d_ff {
            self.tree_gate.resize(m_nodes * d_ff, 0.0);
        }
        if self.tree_up.len() < m_nodes * d_ff {
            self.tree_up.resize(m_nodes * d_ff, 0.0);
        }
        if self.tree_hf.len() < m_nodes * d_model {
            self.tree_hf.resize(m_nodes * d_model, 0.0);
        }
        if self.tree_log_z.len() < m_nodes {
            self.tree_log_z.resize(m_nodes, f32::NAN);
        }
        // Packed L2-resident panel buffers across full `max_cols` so each weight row is
        // dequantized ONCE across all `m_nodes` and `out_batch` is written ONCE per row.
        let n_p16_max = (m_nodes / 16) + 1;
        let x16_need = n_p16_max * max_cols;
        if self.x_pack_16.len() < x16_need {
            self.x_pack_16.resize(x16_need, [0.0; 16]);
        }
        if self.x_pack_8.len() < max_cols {
            self.x_pack_8.resize(max_cols, [0.0; 8]);
        }
        if self.x_pack_4.len() < max_cols {
            self.x_pack_4.resize(max_cols, [0.0; 4]);
        }
        let w_f32_need = 4 * max_cols;
        if self.w_f32_buf.len() < w_f32_need {
            self.w_f32_buf.resize(w_f32_need, 0.0);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuralFusionParams {
    /// Neural candidate log-prob weight (`α = λ · β`).
    pub alpha: f32,
    /// Stage-1 pure n-gram interpolation weight `λ ∈ [0.0, 1.0]` (`(1 - λ) · S_lm1`).
    pub lambda_s1: f32,
    /// Per-CJK-character SNLM length bias compensation (`γ · |Y|_cjk`).
    pub char_gamma: f32,
    /// Neural `<eos>` log-prob weight.
    pub eos_w: f32,
    /// Base Stage-1 top-2 margin gate (`Δs_12 < gate_tau`) on full-order n-gram matches.
    pub gate_tau: f32,
    /// Additional margin gate allowance (nats) when Stage-1 5-gram backed off on diverging spans.
    pub backoff_gate_boost: f32,
}

pub struct TinyTransformerLm {
    data: MmapBytes,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    top_k_rerank: usize,
    alpha_3g: f32,
    eos_w_3g: f32,
    gate_tau_3g: f32,
    alpha_5g: f32,
    eos_w_5g: f32,
    gate_tau_5g: f32,
    alpha_5g_2code: f32,
    eos_w_5g_2code: f32,
    gate_tau_5g_2code: f32,
    lambda_3g: f32,
    gamma_3g: f32,
    bo_gate_3g: f32,
    lambda_5g: f32,
    gamma_5g: f32,
    bo_gate_5g: f32,
    lambda_5g_2code: f32,
    gamma_5g_2code: f32,
    bo_gate_5g_2code: f32,
    arch_flags: u32,
    bos_id: u16,
    eos_id: u16,
    bos_first_tok_scale: f32,
    byte_to_id: [u16; 256],
    bpe_merges: HashMap<u32, (u32, u16)>,
    bmp_cp2id: Box<[u16; BMP_TABLE_LEN]>,
    ext_cp2id: HashMap<u32, u16>,
    cos_table: Vec<f32>,
    sin_table: Vec<f32>,
    tok_emb: QLinearInt8,
    layers: Vec<TransformerLayer>,
    final_norm_w: Vec<f32>,
    lm_head: Option<QLinearInt8>,
    lm_bias: Vec<f32>,
    snlm_w_z: Vec<f32>,
    snlm_b_z: f32,
    exact_log_z: bool,
}

#[inline]
fn dot_i8_f32(w: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    let w_chunks = w.chunks_exact(8);
    let x_chunks = x.chunks_exact(8);
    let w_rem = w_chunks.remainder();
    let x_rem = x_chunks.remainder();

    for (wc, xc) in w_chunks.zip(x_chunks) {
        a0 += (wc[0] as i8 as f32) * xc[0];
        a1 += (wc[1] as i8 as f32) * xc[1];
        a2 += (wc[2] as i8 as f32) * xc[2];
        a3 += (wc[3] as i8 as f32) * xc[3];
        a4 += (wc[4] as i8 as f32) * xc[4];
        a5 += (wc[5] as i8 as f32) * xc[5];
        a6 += (wc[6] as i8 as f32) * xc[6];
        a7 += (wc[7] as i8 as f32) * xc[7];
    }

    let mut sum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for (&wb, &xv) in w_rem.iter().zip(x_rem.iter()) {
        sum += (wb as i8 as f32) * xv;
    }
    sum
}

/// Hardware FMA when enabled on the compile target (`+fma` on x86_64 -> `vfmadd231ps`, or
/// `aarch64` NEON -> `fmla`), falling back to `a * b + c` on targets without hardware FMA
/// (such as baseline `x86_64` SSE2 or `wasm32`) so LLVM auto-vectorizes instead of emitting
/// scalar software `libm::fmaf` calls.
#[inline(always)]
fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        a * b + c
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();

    for (x, y) in ac.zip(bc) {
        a0 = fma_f32(x[0], y[0], a0);
        a1 = fma_f32(x[1], y[1], a1);
        a2 = fma_f32(x[2], y[2], a2);
        a3 = fma_f32(x[3], y[3], a3);
        a4 = fma_f32(x[4], y[4], a4);
        a5 = fma_f32(x[5], y[5], a5);
        a6 = fma_f32(x[6], y[6], a6);
        a7 = fma_f32(x[7], y[7], a7);
    }

    let mut sum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for (&xv, &yv) in ar.iter().zip(br.iter()) {
        sum += xv * yv;
    }
    sum
}

const LOGZ_V_CHUNK: usize = 8;

/// Dequantize one Group-64 4-bit affine weight block (`32` packed bytes -> `64` `f32`s)
/// into de-interleaved layout `[even 32 | odd 32]` for contiguous SIMD stores.
#[inline(always)]
fn dequant_u4_g64_deinterleaved(w32: &[u8; 32], scale: f32, min: f32, dst: &mut [f32; 64]) {
    let (lo_dst, hi_dst) = dst.split_at_mut(32);
    for (d, &b) in lo_dst.iter_mut().zip(w32.iter()) {
        *d = fma_f32(u32::from(b & 0x0F) as f32, scale, min);
    }
    for (d, &b) in hi_dst.iter_mut().zip(w32.iter()) {
        *d = fma_f32(u32::from(b >> 4) as f32, scale, min);
    }
}

/// Dequantize an `i8` weight slice (`row_w * scale`) into contiguous `f32`.
#[inline(always)]
fn dequant_i8_row_to_f32(src: &[u8], scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &b) in dst.iter_mut().zip(src.iter()) {
        *d = (b as i8 as f32) * scale;
    }
}

/// Zero-spill, bounds-check-free `4 rows x 16 cols` FMA3/NEON microkernel (`vfmadd231ps`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fma_4x16_kernel(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    xp: &[[f32; 16]],
    acc: &mut [[f32; 16]; 4],
) {
    let k_len = xp
        .len()
        .min(w0.len())
        .min(w1.len())
        .min(w2.len())
        .min(w3.len());
    let mut a0 = acc[0];
    let mut a1 = acc[1];
    let mut a2 = acc[2];
    let mut a3 = acc[3];
    for k in 0..k_len {
        let x = xp[k];
        let v0 = w0[k];
        let v1 = w1[k];
        let v2 = w2[k];
        let v3 = w3[k];
        for c in 0..16 {
            let xc = x[c];
            a0[c] = fma_f32(v0, xc, a0[c]);
            a1[c] = fma_f32(v1, xc, a1[c]);
            a2[c] = fma_f32(v2, xc, a2[c]);
            a3[c] = fma_f32(v3, xc, a3[c]);
        }
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
}

/// Zero-spill, bounds-check-free `4 rows x 8 cols` FMA3/NEON microkernel (`vfmadd231ps`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fma_4x8_kernel(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    xp: &[[f32; 8]],
    acc: &mut [[f32; 8]; 4],
) {
    let k_len = xp
        .len()
        .min(w0.len())
        .min(w1.len())
        .min(w2.len())
        .min(w3.len());
    let mut a0 = acc[0];
    let mut a1 = acc[1];
    let mut a2 = acc[2];
    let mut a3 = acc[3];
    for k in 0..k_len {
        let x = xp[k];
        let v0 = w0[k];
        let v1 = w1[k];
        let v2 = w2[k];
        let v3 = w3[k];
        for c in 0..8 {
            let xc = x[c];
            a0[c] = fma_f32(v0, xc, a0[c]);
            a1[c] = fma_f32(v1, xc, a1[c]);
            a2[c] = fma_f32(v2, xc, a2[c]);
            a3[c] = fma_f32(v3, xc, a3[c]);
        }
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
}

/// Zero-spill, bounds-check-free `4 rows x 4 cols` FMA3/NEON microkernel.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fma_4x4_kernel(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    xp: &[[f32; 4]],
    acc: &mut [[f32; 4]; 4],
) {
    let k_len = xp
        .len()
        .min(w0.len())
        .min(w1.len())
        .min(w2.len())
        .min(w3.len());
    let mut a0 = acc[0];
    let mut a1 = acc[1];
    let mut a2 = acc[2];
    let mut a3 = acc[3];
    for k in 0..k_len {
        let x = xp[k];
        let v0 = w0[k];
        let v1 = w1[k];
        let v2 = w2[k];
        let v3 = w3[k];
        for c in 0..4 {
            let xc = x[c];
            a0[c] = fma_f32(v0, xc, a0[c]);
            a1[c] = fma_f32(v1, xc, a1[c]);
            a2[c] = fma_f32(v2, xc, a2[c]);
            a3[c] = fma_f32(v3, xc, a3[c]);
        }
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
}

/// Single-row tail kernels (`1 row x {16, 8, 4} cols`) for matrices with `rows % 4 != 0`.
#[inline(never)]
fn fma_1x16_kernel(w0: &[f32], xp: &[[f32; 16]], acc: &mut [f32; 16]) {
    let k_len = xp.len().min(w0.len());
    let mut a0 = *acc;
    for k in 0..k_len {
        let x = xp[k];
        let v0 = w0[k];
        for c in 0..16 {
            a0[c] = fma_f32(v0, x[c], a0[c]);
        }
    }
    *acc = a0;
}

#[inline(never)]
fn fma_1x8_kernel(w0: &[f32], xp: &[[f32; 8]], acc: &mut [f32; 8]) {
    let k_len = xp.len().min(w0.len());
    let mut a0 = *acc;
    for k in 0..k_len {
        let x = xp[k];
        let v0 = w0[k];
        for c in 0..8 {
            a0[c] = fma_f32(v0, x[c], a0[c]);
        }
    }
    *acc = a0;
}

#[inline(never)]
fn fma_1x4_kernel(w0: &[f32], xp: &[[f32; 4]], acc: &mut [f32; 4]) {
    let k_len = xp.len().min(w0.len());
    let mut a0 = *acc;
    for k in 0..k_len {
        let x = xp[k];
        let v0 = w0[k];
        for c in 0..4 {
            a0[c] = fma_f32(v0, x[c], a0[c]);
        }
    }
    *acc = a0;
}

#[inline(always)]
fn pack_x_panel_int4<const W: usize>(
    x_batch: &[f32],
    cols: usize,
    m_base: usize,
    p_len: usize,
    g_base: usize,
    g_end: usize,
    dst: &mut [[f32; W]],
) {
    let n_g = g_end - g_base;
    let k_len = n_g * 64;
    dst[..k_len].fill([0.0; W]);
    for c in 0..p_len {
        let x_m = &x_batch[(m_base + c) * cols..];
        for gl in 0..n_g {
            let xg = &x_m[(g_base + gl) * 64..(g_base + gl + 1) * 64];
            let k0 = gl * 64;
            for i in 0..32 {
                dst[k0 + i][c] = xg[2 * i];
                dst[k0 + 32 + i][c] = xg[2 * i + 1];
            }
        }
    }
}

#[inline(always)]
fn pack_x_panel_contiguous<const W: usize>(
    x_batch: &[f32],
    cols: usize,
    m_base: usize,
    p_len: usize,
    k_base: usize,
    k_end: usize,
    dst: &mut [[f32; W]],
) {
    let k_len = k_end - k_base;
    dst[..k_len].fill([0.0; W]);
    for c in 0..p_len {
        let x_m = &x_batch[(m_base + c) * cols + k_base..(m_base + c) * cols + k_end];
        for k in 0..k_len {
            dst[k][c] = x_m[k];
        }
    }
}

/// Fast, branchless, auto-vectorizable `exp(x)` for `x <= 0.0` (relative error `< 2e-7`).
#[inline(always)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693145751953125;
    const LN2_LO: f32 = 1.428606765330187e-6;
    let xc = x.max(-86.0);
    let k = fma_f32(xc, INV_LN2, -0.5) as i32;
    let kf = k as f32;
    let r = fma_f32(-kf, LN2_LO, fma_f32(-kf, LN2_HI, xc));
    let mut p = fma_f32(1.3888889e-3f32, r, 8.333334e-3f32);
    p = fma_f32(p, r, 4.1666668e-2f32);
    p = fma_f32(p, r, 1.6666667e-1f32);
    p = fma_f32(p, r, 0.5f32);
    p = fma_f32(p, r, 1.0f32);
    p = fma_f32(p, r, 1.0f32);
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    p * pow2
}

/// Branchless, 8-wide AVX2-vectorizable online `logsumexp` update across `W` columns for 4 rows.
#[inline(always)]
fn update_online_lse_4<const W: usize>(
    acc: &[[f32; W]; 4],
    max_dst: &mut [f32; W],
    sum_dst: &mut [f32; W],
) {
    for c in 0..W {
        let z0 = acc[0][c];
        let z1 = acc[1][c];
        let z2 = acc[2][c];
        let z3 = acc[3][c];
        let cm = z0.max(z1).max(z2.max(z3));
        let old_m = max_dst[c];
        let new_m = old_m.max(cm);
        let s = sum_dst[c] * fast_exp_neg_f32(old_m - new_m)
            + fast_exp_neg_f32(z0 - new_m)
            + fast_exp_neg_f32(z1 - new_m)
            + fast_exp_neg_f32(z2 - new_m)
            + fast_exp_neg_f32(z3 - new_m);
        max_dst[c] = new_m;
        sum_dst[c] = s;
    }
}

#[inline(always)]
fn update_online_lse_1<const W: usize>(
    acc: &[f32; W],
    max_dst: &mut [f32; W],
    sum_dst: &mut [f32; W],
) {
    for c in 0..W {
        let z = acc[c];
        let old_m = max_dst[c];
        let new_m = old_m.max(z);
        sum_dst[c] = sum_dst[c] * fast_exp_neg_f32(old_m - new_m) + fast_exp_neg_f32(z - new_m);
        max_dst[c] = new_m;
    }
}

/// Auto-vectorizable SiLU(g) * u = (g * sigmoid(g)) * u using `fast_exp_neg_f32` (`< 2e-7` err).
#[inline(never)]
fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        let e = fast_exp_neg_f32(-gv.abs());
        let inv = 1.0f32 / (1.0f32 + e);
        let sig = if gv >= 0.0 { inv } else { e * inv };
        *g = gv * sig * u;
    }
}

/// Execute `4` rows against L1-resident column panels (`m_len <= 32`) for `k_len` cols.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_4rows_on_panels(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x_pack_16: &[[f32; 16]],
    x_pack_8: &[[f32; 8]],
    x_pack_4: &[[f32; 4]],
    k_len: usize,
    m_base: usize,
    m_len: usize,
    rows: usize,
    r: usize,
    out_batch: &mut [f32],
    add_to_out: bool,
) {
    let mut ml = 0usize;
    let mut p16_idx = 0usize;
    while ml < m_len {
        let rem = m_len - ml;
        if rem > 8 {
            let p_len = rem.min(16);
            let mut acc = [[0.0f32; 16]; 4];
            fma_4x16_kernel(
                w0,
                w1,
                w2,
                w3,
                &x_pack_16[p16_idx * k_len..(p16_idx + 1) * k_len],
                &mut acc,
            );
            if add_to_out {
                for c in 0..p_len {
                    let dst = &mut out_batch
                        [(m_base + ml + c) * rows + r..(m_base + ml + c) * rows + r + 4];
                    dst[0] += acc[0][c];
                    dst[1] += acc[1][c];
                    dst[2] += acc[2][c];
                    dst[3] += acc[3][c];
                }
            } else {
                for c in 0..p_len {
                    let dst = &mut out_batch
                        [(m_base + ml + c) * rows + r..(m_base + ml + c) * rows + r + 4];
                    dst[0] = acc[0][c];
                    dst[1] = acc[1][c];
                    dst[2] = acc[2][c];
                    dst[3] = acc[3][c];
                }
            }
            ml += p_len;
            p16_idx += 1;
        } else if rem > 4 {
            let mut acc = [[0.0f32; 8]; 4];
            fma_4x8_kernel(w0, w1, w2, w3, &x_pack_8[..k_len], &mut acc);
            if add_to_out {
                for c in 0..rem {
                    let dst = &mut out_batch
                        [(m_base + ml + c) * rows + r..(m_base + ml + c) * rows + r + 4];
                    dst[0] += acc[0][c];
                    dst[1] += acc[1][c];
                    dst[2] += acc[2][c];
                    dst[3] += acc[3][c];
                }
            } else {
                for c in 0..rem {
                    let dst = &mut out_batch
                        [(m_base + ml + c) * rows + r..(m_base + ml + c) * rows + r + 4];
                    dst[0] = acc[0][c];
                    dst[1] = acc[1][c];
                    dst[2] = acc[2][c];
                    dst[3] = acc[3][c];
                }
            }
            ml += rem;
        } else {
            let mut acc = [[0.0f32; 4]; 4];
            fma_4x4_kernel(w0, w1, w2, w3, &x_pack_4[..k_len], &mut acc);
            if add_to_out {
                for c in 0..rem {
                    let dst = &mut out_batch
                        [(m_base + ml + c) * rows + r..(m_base + ml + c) * rows + r + 4];
                    dst[0] += acc[0][c];
                    dst[1] += acc[1][c];
                    dst[2] += acc[2][c];
                    dst[3] += acc[3][c];
                }
            } else {
                for c in 0..rem {
                    let dst = &mut out_batch
                        [(m_base + ml + c) * rows + r..(m_base + ml + c) * rows + r + 4];
                    dst[0] = acc[0][c];
                    dst[1] = acc[1][c];
                    dst[2] = acc[2][c];
                    dst[3] = acc[3][c];
                }
            }
            ml += rem;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_1row_on_panels(
    w0: &[f32],
    x_pack_16: &[[f32; 16]],
    x_pack_8: &[[f32; 8]],
    x_pack_4: &[[f32; 4]],
    k_len: usize,
    m_base: usize,
    m_len: usize,
    rows: usize,
    r: usize,
    out_batch: &mut [f32],
    add_to_out: bool,
) {
    let mut ml = 0usize;
    let mut p16_idx = 0usize;
    while ml < m_len {
        let rem = m_len - ml;
        if rem > 8 {
            let p_len = rem.min(16);
            let mut acc = [0.0f32; 16];
            fma_1x16_kernel(
                w0,
                &x_pack_16[p16_idx * k_len..(p16_idx + 1) * k_len],
                &mut acc,
            );
            if add_to_out {
                for c in 0..p_len {
                    out_batch[(m_base + ml + c) * rows + r] += acc[c];
                }
            } else {
                for c in 0..p_len {
                    out_batch[(m_base + ml + c) * rows + r] = acc[c];
                }
            }
            ml += p_len;
            p16_idx += 1;
        } else if rem > 4 {
            let mut acc = [0.0f32; 8];
            fma_1x8_kernel(w0, &x_pack_8[..k_len], &mut acc);
            if add_to_out {
                for c in 0..rem {
                    out_batch[(m_base + ml + c) * rows + r] += acc[c];
                }
            } else {
                for c in 0..rem {
                    out_batch[(m_base + ml + c) * rows + r] = acc[c];
                }
            }
            ml += rem;
        } else {
            let mut acc = [0.0f32; 4];
            fma_1x4_kernel(w0, &x_pack_4[..k_len], &mut acc);
            if add_to_out {
                for c in 0..rem {
                    out_batch[(m_base + ml + c) * rows + r] += acc[c];
                }
            } else {
                for c in 0..rem {
                    out_batch[(m_base + ml + c) * rows + r] = acc[c];
                }
            }
            ml += rem;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn qlinear_matmul_batch(
    data: &[u8],
    q: &QLinear,
    x_batch: &[f32],
    m_nodes: usize,
    out_batch: &mut [f32],
    accumulate: bool,
    x_pack_16: &mut [[f32; 16]],
    x_pack_8: &mut [[f32; 8]],
    x_pack_4: &mut [[f32; 4]],
    w_f32_buf: &mut [f32],
) {
    if m_nodes == 0 {
        return;
    }
    match q {
        QLinear::Int8(q8) => {
            let cols = q8.cols;
            let rows = q8.rows;
            debug_assert!(x_batch.len() >= m_nodes * cols);
            debug_assert!(out_batch.len() >= m_nodes * rows);
            let w_all = &data[q8.w_off..q8.w_off + q8.w_len];

            let mut ml = 0usize;
            let mut p16_idx = 0usize;
            while ml < m_nodes {
                let rem = m_nodes - ml;
                if rem > 8 {
                    let p_len = rem.min(16);
                    pack_x_panel_contiguous::<16>(
                        x_batch,
                        cols,
                        ml,
                        p_len,
                        0,
                        cols,
                        &mut x_pack_16[p16_idx * cols..(p16_idx + 1) * cols],
                    );
                    ml += p_len;
                    p16_idx += 1;
                } else if rem > 4 {
                    pack_x_panel_contiguous::<8>(
                        x_batch,
                        cols,
                        ml,
                        rem,
                        0,
                        cols,
                        &mut x_pack_8[..cols],
                    );
                    ml += rem;
                } else {
                    pack_x_panel_contiguous::<4>(
                        x_batch,
                        cols,
                        ml,
                        rem,
                        0,
                        cols,
                        &mut x_pack_4[..cols],
                    );
                    ml += rem;
                }
            }

            let mut r = 0usize;
            while r + 4 <= rows {
                let (w0, rest) = w_f32_buf[..4 * cols].split_at_mut(cols);
                let (w1, rest) = rest.split_at_mut(cols);
                let (w2, w3) = rest.split_at_mut(cols);
                dequant_i8_row_to_f32(&w_all[r * cols..(r + 1) * cols], q8.scales[r], w0);
                dequant_i8_row_to_f32(&w_all[(r + 1) * cols..(r + 2) * cols], q8.scales[r + 1], w1);
                dequant_i8_row_to_f32(&w_all[(r + 2) * cols..(r + 3) * cols], q8.scales[r + 2], w2);
                dequant_i8_row_to_f32(&w_all[(r + 3) * cols..(r + 4) * cols], q8.scales[r + 3], w3);

                run_4rows_on_panels(
                    w0, w1, w2, w3, x_pack_16, x_pack_8, x_pack_4, cols, 0, m_nodes, rows, r,
                    out_batch, accumulate,
                );
                r += 4;
            }
            while r < rows {
                let w0 = &mut w_f32_buf[..cols];
                dequant_i8_row_to_f32(&w_all[r * cols..(r + 1) * cols], q8.scales[r], w0);
                run_1row_on_panels(
                    w0, x_pack_16, x_pack_8, x_pack_4, cols, 0, m_nodes, rows, r, out_batch,
                    accumulate,
                );
                r += 1;
            }
        }
        QLinear::Int4G64(q4) => {
            let cols = q4.cols;
            let rows = q4.rows;
            let n_groups = q4.n_groups;
            debug_assert!(x_batch.len() >= m_nodes * cols);
            debug_assert!(out_batch.len() >= m_nodes * rows);

            let w_all = &data[q4.w_off..q4.w_off + q4.w_len];
            let row_bytes = cols / 2;

            // Single-pass 4x16/4x8/4x4 FMA3/NEON GEMM:
            // - Pack all `m_nodes` once across `0..cols` into L2-resident 16/8/4-col panels.
            // - Dequantize each 4-row weight slab ONCE across all `m_nodes` and write `out_batch`
            //   ONCE per row (eliminating duplicate weight reads and 2 KB L1d set-conflict stalls).
            let mut ml = 0usize;
            let mut p16_idx = 0usize;
            while ml < m_nodes {
                let rem = m_nodes - ml;
                if rem > 8 {
                    let p_len = rem.min(16);
                    pack_x_panel_int4::<16>(
                        x_batch,
                        cols,
                        ml,
                        p_len,
                        0,
                        n_groups,
                        &mut x_pack_16[p16_idx * cols..(p16_idx + 1) * cols],
                    );
                    ml += p_len;
                    p16_idx += 1;
                } else if rem > 4 {
                    pack_x_panel_int4::<8>(
                        x_batch,
                        cols,
                        ml,
                        rem,
                        0,
                        n_groups,
                        &mut x_pack_8[..cols],
                    );
                    ml += rem;
                } else {
                    pack_x_panel_int4::<4>(
                        x_batch,
                        cols,
                        ml,
                        rem,
                        0,
                        n_groups,
                        &mut x_pack_4[..cols],
                    );
                    ml += rem;
                }
            }

            let mut r = 0usize;
            while r + 4 <= rows {
                let (w0, rest) = w_f32_buf[..4 * cols].split_at_mut(cols);
                let (w1, rest) = rest.split_at_mut(cols);
                let (w2, w3) = rest.split_at_mut(cols);
                for g in 0..n_groups {
                    let k0 = g * 64;
                    dequant_u4_g64_deinterleaved(
                        w_all[r * row_bytes + g * 32..r * row_bytes + (g + 1) * 32]
                            .try_into()
                            .unwrap(),
                        q4.scales[r * n_groups + g],
                        q4.mins[r * n_groups + g],
                        (&mut w0[k0..k0 + 64]).try_into().unwrap(),
                    );
                    dequant_u4_g64_deinterleaved(
                        w_all[(r + 1) * row_bytes + g * 32..(r + 1) * row_bytes + (g + 1) * 32]
                            .try_into()
                            .unwrap(),
                        q4.scales[(r + 1) * n_groups + g],
                        q4.mins[(r + 1) * n_groups + g],
                        (&mut w1[k0..k0 + 64]).try_into().unwrap(),
                    );
                    dequant_u4_g64_deinterleaved(
                        w_all[(r + 2) * row_bytes + g * 32..(r + 2) * row_bytes + (g + 1) * 32]
                            .try_into()
                            .unwrap(),
                        q4.scales[(r + 2) * n_groups + g],
                        q4.mins[(r + 2) * n_groups + g],
                        (&mut w2[k0..k0 + 64]).try_into().unwrap(),
                    );
                    dequant_u4_g64_deinterleaved(
                        w_all[(r + 3) * row_bytes + g * 32..(r + 3) * row_bytes + (g + 1) * 32]
                            .try_into()
                            .unwrap(),
                        q4.scales[(r + 3) * n_groups + g],
                        q4.mins[(r + 3) * n_groups + g],
                        (&mut w3[k0..k0 + 64]).try_into().unwrap(),
                    );
                }

                run_4rows_on_panels(
                    w0, w1, w2, w3, x_pack_16, x_pack_8, x_pack_4, cols, 0, m_nodes, rows, r,
                    out_batch, accumulate,
                );
                r += 4;
            }
            while r < rows {
                let w0 = &mut w_f32_buf[..cols];
                for g in 0..n_groups {
                    let k0 = g * 64;
                    dequant_u4_g64_deinterleaved(
                        w_all[r * row_bytes + g * 32..r * row_bytes + (g + 1) * 32]
                            .try_into()
                            .unwrap(),
                        q4.scales[r * n_groups + g],
                        q4.mins[r * n_groups + g],
                        (&mut w0[k0..k0 + 64]).try_into().unwrap(),
                    );
                }
                run_1row_on_panels(
                    w0, x_pack_16, x_pack_8, x_pack_4, cols, 0, m_nodes, rows, r, out_batch,
                    accumulate,
                );
                r += 1;
            }
        }
    }
}

#[cfg(test)]
#[inline]
fn dot_u4_group64(w32: &[u8], x64: &[f32]) -> f32 {
    debug_assert_eq!(w32.len(), 32);
    debug_assert_eq!(x64.len(), 64);
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    for (bc, xc) in w32.chunks_exact(4).zip(x64.chunks_exact(8)) {
        let b0 = bc[0];
        let b1 = bc[1];
        let b2 = bc[2];
        let b3 = bc[3];
        a0 += ((b0 & 0x0F) as f32) * xc[0];
        a1 += ((b0 >> 4) as f32) * xc[1];
        a2 += ((b1 & 0x0F) as f32) * xc[2];
        a3 += ((b1 >> 4) as f32) * xc[3];
        a4 += ((b2 & 0x0F) as f32) * xc[4];
        a5 += ((b2 >> 4) as f32) * xc[5];
        a6 += ((b3 & 0x0F) as f32) * xc[6];
        a7 += ((b3 >> 4) as f32) * xc[7];
    }
    ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
}

#[cfg(test)]
#[inline]
fn compute_x_group_sums(x: &[f32], n_groups: usize, x_gsum: &mut [f32]) {
    debug_assert_eq!(x.len(), n_groups * 64);
    let gsums = &mut x_gsum[..n_groups];
    for (g, dst) in gsums.iter_mut().enumerate() {
        let xg = &x[g * 64..(g + 1) * 64];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for c in xg.chunks_exact(4) {
            s0 += c[0];
            s1 += c[1];
            s2 += c[2];
            s3 += c[3];
        }
        *dst = (s0 + s1) + (s2 + s3);
    }
}

#[cfg(test)]
#[inline]
fn qlinear_matvec(data: &[u8], q: &QLinear, x: &[f32], out: &mut [f32], x_gsum: &mut [f32]) {
    match q {
        QLinear::Int8(q8) => {
            debug_assert_eq!(x.len(), q8.cols);
            debug_assert_eq!(out.len(), q8.rows);
            let w_all = &data[q8.w_off..q8.w_off + q8.w_len];
            let cols = q8.cols;
            for (r, (dst, &scale)) in out.iter_mut().zip(q8.scales.iter()).enumerate() {
                let row = &w_all[r * cols..(r + 1) * cols];
                *dst = dot_i8_f32(row, x) * scale;
            }
        }
        QLinear::Int4G64(q4) => {
            debug_assert_eq!(x.len(), q4.cols);
            debug_assert_eq!(out.len(), q4.rows);
            let n_groups = q4.n_groups;
            compute_x_group_sums(x, n_groups, x_gsum);
            let gsums = &x_gsum[..n_groups];
            let w_all = &data[q4.w_off..q4.w_off + q4.w_len];
            let row_bytes = q4.cols / 2;
            for (r, dst) in out.iter_mut().enumerate() {
                let row_w = &w_all[r * row_bytes..(r + 1) * row_bytes];
                let s_row = &q4.scales[r * n_groups..(r + 1) * n_groups];
                let m_row = &q4.mins[r * n_groups..(r + 1) * n_groups];
                let mut acc_r = 0.0f32;
                for g in 0..n_groups {
                    let g_dot =
                        dot_u4_group64(&row_w[g * 32..(g + 1) * 32], &x[g * 64..(g + 1) * 64]);
                    acc_r += m_row[g] * gsums[g] + s_row[g] * g_dot;
                }
                *dst = acc_r;
            }
        }
    }
}

#[cfg(test)]
#[inline]
fn qlinear_matvec_add(data: &[u8], q: &QLinear, x: &[f32], acc: &mut [f32], x_gsum: &mut [f32]) {
    match q {
        QLinear::Int8(q8) => {
            debug_assert_eq!(x.len(), q8.cols);
            debug_assert_eq!(acc.len(), q8.rows);
            let w_all = &data[q8.w_off..q8.w_off + q8.w_len];
            let cols = q8.cols;
            for (r, (dst, &scale)) in acc.iter_mut().zip(q8.scales.iter()).enumerate() {
                let row = &w_all[r * cols..(r + 1) * cols];
                *dst += dot_i8_f32(row, x) * scale;
            }
        }
        QLinear::Int4G64(q4) => {
            debug_assert_eq!(x.len(), q4.cols);
            debug_assert_eq!(acc.len(), q4.rows);
            let n_groups = q4.n_groups;
            compute_x_group_sums(x, n_groups, x_gsum);
            let gsums = &x_gsum[..n_groups];
            let w_all = &data[q4.w_off..q4.w_off + q4.w_len];
            let row_bytes = q4.cols / 2;
            for (r, dst) in acc.iter_mut().enumerate() {
                let row_w = &w_all[r * row_bytes..(r + 1) * row_bytes];
                let s_row = &q4.scales[r * n_groups..(r + 1) * n_groups];
                let m_row = &q4.mins[r * n_groups..(r + 1) * n_groups];
                let mut acc_r = 0.0f32;
                for g in 0..n_groups {
                    let g_dot =
                        dot_u4_group64(&row_w[g * 32..(g + 1) * 32], &x[g * 64..(g + 1) * 64]);
                    acc_r += m_row[g] * gsums[g] + s_row[g] * g_dot;
                }
                *dst += acc_r;
            }
        }
    }
}

#[inline]
fn rms_norm(x: &[f32], norm_w: &[f32], rms_eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), norm_w.len());
    debug_assert_eq!(x.len(), out.len());
    let sq = dot_f32(x, x);
    let inv_rms = 1.0f32 / ((sq / (x.len() as f32)) + rms_eps).sqrt();
    for ((dst, &v), &w) in out.iter_mut().zip(x.iter()).zip(norm_w.iter()) {
        *dst = v * inv_rms * w;
    }
}

#[inline]
fn rms_norm_in_place(x: &mut [f32], norm_w: &[f32], rms_eps: f32) {
    debug_assert_eq!(x.len(), norm_w.len());
    let sq = dot_f32(x, x);
    let inv_rms = 1.0f32 / ((sq / (x.len() as f32)) + rms_eps).sqrt();
    for (v, &w) in x.iter_mut().zip(norm_w.iter()) {
        *v = *v * inv_rms * w;
    }
}

#[inline]
fn common_prefix_len(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactZMode {
    Disabled,
    AllPositions,
}

struct PreparedSeq {
    tokens: Vec<u16>,
    ctx_len: usize,
}

impl TinyTransformerLm {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = match MmapBytes::open_mmap(path) {
            Ok(mapped) => mapped,
            Err(mmap_err) => {
                let bytes = fs::read(path).map_err(|read_err| {
                    format!(
                        "Failed reading neural file {} (mmap: {mmap_err}; read: {read_err})",
                        path.display()
                    )
                })?;
                MmapBytes::from_vec(bytes)
            }
        };
        Self::from_mmap_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        Self::from_mmap_bytes(MmapBytes::from_vec(data))
    }

    pub fn is_mmap(&self) -> bool {
        self.data.is_mapped()
    }

    #[inline]
    pub fn format_tag(&self) -> &'static str {
        if self.is_bpe() {
            "TGRNN02"
        } else {
            "TGRNN01"
        }
    }

    #[inline]
    pub fn top_k_rerank(&self) -> usize {
        self.top_k_rerank
    }

    #[inline]
    pub fn active_params(&self, has_fivegram: bool, is_2code_cruise: bool) -> (f32, f32, f32) {
        if has_fivegram {
            if is_2code_cruise {
                (self.alpha_5g_2code, self.eos_w_5g_2code, self.gate_tau_5g_2code)
            } else {
                (self.alpha_5g, self.eos_w_5g, self.gate_tau_5g)
            }
        } else {
            (self.alpha_3g, self.eos_w_3g, self.gate_tau_3g)
        }
    }

    #[inline]
    pub fn active_fusion_params(
        &self,
        has_fivegram: bool,
        is_2code_cruise: bool,
    ) -> NeuralFusionParams {
        if has_fivegram {
            if is_2code_cruise {
                NeuralFusionParams {
                    alpha: self.alpha_5g_2code,
                    lambda_s1: self.lambda_5g_2code,
                    char_gamma: self.gamma_5g_2code,
                    eos_w: self.eos_w_5g_2code,
                    gate_tau: self.gate_tau_5g_2code,
                    backoff_gate_boost: self.bo_gate_5g_2code,
                }
            } else {
                NeuralFusionParams {
                    alpha: self.alpha_5g,
                    lambda_s1: self.lambda_5g,
                    char_gamma: self.gamma_5g,
                    eos_w: self.eos_w_5g,
                    gate_tau: self.gate_tau_5g,
                    backoff_gate_boost: self.bo_gate_5g,
                }
            }
        } else {
            NeuralFusionParams {
                alpha: self.alpha_3g,
                lambda_s1: self.lambda_3g,
                char_gamma: self.gamma_3g,
                eos_w: self.eos_w_3g,
                gate_tau: self.gate_tau_3g,
                backoff_gate_boost: self.bo_gate_3g,
            }
        }
    }

    pub fn set_exact_log_z(&mut self, exact: bool) {
        self.exact_log_z = exact;
    }

    #[inline]
    pub fn exact_log_z(&self) -> bool {
        self.exact_log_z
    }

    #[inline]
    pub fn is_bpe(&self) -> bool {
        (self.arch_flags & FLAG_BPE_TOKENIZER) != 0
    }

    /// Count candidate subword/character tokens produced by this model's tokenizer.
    pub fn count_candidate_tokens(&self, candidate: &str) -> usize {
        let mut norm_buf = String::new();
        let mut toks = Vec::new();
        self.tokenize_text_with_buf(candidate, &mut norm_buf, &mut toks);
        toks.len()
    }

    #[inline]
    pub fn bos_id(&self) -> u16 {
        self.bos_id
    }

    #[inline]
    pub fn eos_id(&self) -> u16 {
        self.eos_id
    }

    #[inline]
    pub fn bos_first_tok_scale(&self) -> f32 {
        self.bos_first_tok_scale
    }

    pub fn set_bos_first_tok_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.bos_first_tok_scale = scale.clamp(0.0, 2.0);
        }
    }

    pub fn override_params(
        &mut self,
        alpha: Option<f32>,
        eos_w: Option<f32>,
        gate_tau: Option<f32>,
    ) {
        if let Some(a) = alpha.filter(|v| v.is_finite()) {
            self.alpha_3g = a;
            self.alpha_5g = a;
            self.alpha_5g_2code = a;
        }
        if let Some(e) = eos_w.filter(|v| v.is_finite()) {
            self.eos_w_3g = e;
            self.eos_w_5g = e;
            self.eos_w_5g_2code = e;
        }
        if let Some(g) = gate_tau.filter(|v| v.is_finite()) {
            self.gate_tau_3g = g;
            self.gate_tau_5g = g;
            self.gate_tau_5g_2code = g;
        }
    }

    pub fn override_fusion_params(
        &mut self,
        lambda_s1: Option<f32>,
        char_gamma: Option<f32>,
        backoff_gate_boost: Option<f32>,
    ) {
        if let Some(l) = lambda_s1.filter(|v| v.is_finite()) {
            let clamped = l.clamp(0.0, 1.0);
            self.lambda_3g = clamped;
            self.lambda_5g = clamped;
            self.lambda_5g_2code = clamped;
        }
        if let Some(g) = char_gamma.filter(|v| v.is_finite()) {
            self.gamma_3g = g;
            self.gamma_5g = g;
            self.gamma_5g_2code = g;
        }
        if let Some(b) = backoff_gate_boost.filter(|v| v.is_finite()) {
            self.bo_gate_3g = b;
            self.bo_gate_5g = b;
            self.bo_gate_5g_2code = b;
        }
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < HEADER_SIZE {
            return Err("Invalid TGRNN magic header (file smaller than 256B header)".to_string());
        }
        let version = rd_u32(d, 8);
        let is_v2 = match (&d[0..8], version) {
            (m, v) if m == MAGIC && v == VERSION => false,
            (m, v) if m == MAGIC_V2 && v == VERSION_V2 => true,
            _ => {
                return Err(format!(
                    "Invalid TGRNN magic/version: magic={:?}, version={version}",
                    &d[0..8]
                ));
            }
        };
        let header_size = rd_u32(d, 12) as usize;
        if header_size != HEADER_SIZE {
            return Err(format!("Invalid TGRNN header_size: {header_size}"));
        }
        let total_file_bytes = usize::try_from(rd_u64(d, 16))
            .map_err(|_| "Invalid TGRNN total_file_bytes".to_string())?;
        if total_file_bytes != d.len() {
            return Err(format!(
                "TGRNN file size mismatch: header={total_file_bytes}, actual={}",
                d.len()
            ));
        }

        let vocab_size = rd_u32(d, 24) as usize;
        let d_model = rd_u32(d, 28) as usize;
        let n_layers = rd_u32(d, 32) as usize;
        let n_heads = rd_u32(d, 36) as usize;
        let n_kv_heads = rd_u32(d, 40) as usize;
        let d_ff = rd_u32(d, 44) as usize;
        let max_seq_len = rd_u32(d, 48) as usize;
        let rope_theta = rd_f32(d, 52);
        let rms_eps = rd_f32(d, 56);
        let top_k_rerank = rd_u32(d, 60) as usize;
        let alpha_3g = rd_f32(d, 64);
        let eos_w_3g = rd_f32(d, 68);
        let gate_tau_3g = rd_f32(d, 72);
        let alpha_5g = rd_f32(d, 76);
        let eos_w_5g = rd_f32(d, 80);
        let gate_tau_5g = rd_f32(d, 84);
        let vocab_offset = usize::try_from(rd_u64(d, 88))
            .map_err(|_| "Invalid TGRNN vocab_offset".to_string())?;
        let vocab_bytes = usize::try_from(rd_u64(d, 96))
            .map_err(|_| "Invalid TGRNN vocab_bytes".to_string())?;
        let weights_offset = usize::try_from(rd_u64(d, 104))
            .map_err(|_| "Invalid TGRNN weights_offset".to_string())?;
        let weights_bytes = usize::try_from(rd_u64(d, 112))
            .map_err(|_| "Invalid TGRNN weights_bytes".to_string())?;
        let raw_alpha_5g_2code = rd_f32(d, 120);
        let raw_eos_w_5g_2code = rd_f32(d, 124);
        let raw_gate_tau_5g_2code = rd_f32(d, 128);
        let h_lam_3g = rd_f32(d, 132);
        let h_gam_3g = rd_f32(d, 136);
        let h_bo_3g = rd_f32(d, 140);
        let h_lam_5g = rd_f32(d, 144);
        let h_gam_5g = rd_f32(d, 148);
        let h_bo_5g = rd_f32(d, 152);
        let h_lam_5g2 = rd_f32(d, 156);
        let h_gam_5g2 = rd_f32(d, 160);
        let h_bo_5g2 = rd_f32(d, 164);

        if is_v2 {
            if !(6..=65_535).contains(&vocab_size) {
                return Err(format!("Invalid TGRNN02 vocab_size: {vocab_size}"));
            }
        } else if !(6..=65_536).contains(&vocab_size) {
            return Err(format!("Invalid TGRNN01 vocab_size: {vocab_size}"));
        }
        if !(1..=32).contains(&n_layers) {
            return Err(format!("Invalid TGRNN n_layers: {n_layers}"));
        }
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(format!(
                "Invalid TGRNN head configuration: n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            ));
        }
        if d_model == 0 {
            return Err("Invalid TGRNN d_model: 0".to_string());
        }

        let (
            head_dim,
            arch_flags,
            merges_offset,
            merges_bytes,
            merges_count,
            bos_id,
            eos_id,
            bos_first_tok_scale,
        ) = if is_v2 {
            let explicit_head_dim = rd_u32(d, 168) as usize;
            let hd = if explicit_head_dim > 0 {
                explicit_head_dim
            } else {
                if d_model % n_heads != 0 {
                    return Err(format!(
                        "Invalid TGRNN02 d_model={d_model} for n_heads={n_heads} with explicit_head_dim=0"
                    ));
                }
                d_model / n_heads
            };
            if hd % 2 != 0 || !(2..=256).contains(&hd) {
                return Err(format!("Invalid TGRNN02 head_dim: {hd}"));
            }
            let flags = rd_u32(d, 172);
            if (flags & !KNOWN_ARCH_FLAGS_MASK) != 0 {
                return Err(format!("Unknown TGRNN02 arch_flags bits: 0x{flags:08X}"));
            }
            let m_off = usize::try_from(rd_u64(d, 176))
                .map_err(|_| "Invalid TGRNN02 merges_offset".to_string())?;
            let m_bytes = usize::try_from(rd_u64(d, 184))
                .map_err(|_| "Invalid TGRNN02 merges_bytes".to_string())?;
            let m_count = rd_u32(d, 192) as usize;
            let b_id = rd_u16(d, 196);
            let e_id = rd_u16(d, 198);
            if usize::from(b_id) >= vocab_size || usize::from(e_id) >= vocab_size {
                return Err(format!(
                    "Invalid TGRNN02 bos_id={b_id}/eos_id={e_id} for vocab_size={vocab_size}"
                ));
            }
            let raw_bos_scale = rd_f32(d, 200);
            if !raw_bos_scale.is_finite() {
                return Err(format!(
                    "Invalid TGRNN02 non-finite bos_first_tok_scale: {raw_bos_scale}"
                ));
            }
            let bos_scale = if raw_bos_scale == 0.0 {
                1.0
            } else {
                raw_bos_scale.clamp(0.0, 2.0)
            };
            (hd, flags, m_off, m_bytes, m_count, b_id, e_id, bos_scale)
        } else {
            if d_model % n_heads != 0 {
                return Err(format!(
                    "Invalid TGRNN01 d_model={d_model} for n_heads={n_heads}"
                ));
            }
            let hd = d_model / n_heads;
            if hd == 0 || hd % 2 != 0 || hd > 128 {
                return Err(format!("Invalid TGRNN01 head_dim: {hd}"));
            }
            (hd, 0u32, 0usize, 0usize, 0usize, BOS_ID, EOS_ID, 1.0f32)
        };

        if d_ff == 0 {
            return Err("Invalid TGRNN d_ff: 0".to_string());
        }
        if !(8..=512).contains(&max_seq_len) {
            return Err(format!("Invalid TGRNN max_seq_len: {max_seq_len}"));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("Invalid TGRNN rope_theta: {rope_theta}"));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(format!("Invalid TGRNN rms_eps: {rms_eps}"));
        }
        if top_k_rerank < 2 {
            return Err(format!("Invalid TGRNN top_k_rerank: {top_k_rerank}"));
        }
        for (name, val) in [
            ("alpha_3g", alpha_3g),
            ("eos_w_3g", eos_w_3g),
            ("gate_tau_3g", gate_tau_3g),
            ("alpha_5g", alpha_5g),
            ("eos_w_5g", eos_w_5g),
            ("gate_tau_5g", gate_tau_5g),
            ("alpha_5g_2code", raw_alpha_5g_2code),
            ("eos_w_5g_2code", raw_eos_w_5g_2code),
            ("gate_tau_5g_2code", raw_gate_tau_5g_2code),
            ("lambda_3g", h_lam_3g),
            ("gamma_3g", h_gam_3g),
            ("bo_gate_3g", h_bo_3g),
            ("lambda_5g", h_lam_5g),
            ("gamma_5g", h_gam_5g),
            ("bo_gate_5g", h_bo_5g),
            ("lambda_5g_2code", h_lam_5g2),
            ("gamma_5g_2code", h_gam_5g2),
            ("bo_gate_5g_2code", h_bo_5g2),
        ] {
            if !val.is_finite() {
                return Err(format!("Invalid TGRNN non-finite {name}: {val}"));
            }
        }
        let (alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code) =
            if raw_alpha_5g_2code == 0.0 && raw_gate_tau_5g_2code == 0.0 {
                (alpha_5g, eos_w_5g, gate_tau_5g)
            } else {
                (raw_alpha_5g_2code, raw_eos_w_5g_2code, raw_gate_tau_5g_2code)
            };
        let all_fusion_zero = h_lam_3g == 0.0
            && h_gam_3g == 0.0
            && h_bo_3g == 0.0
            && h_lam_5g == 0.0
            && h_gam_5g == 0.0
            && h_bo_5g == 0.0
            && h_lam_5g2 == 0.0
            && h_gam_5g2 == 0.0
            && h_bo_5g2 == 0.0;
        let (
            (lambda_3g, gamma_3g, bo_gate_3g),
            (lambda_5g, gamma_5g, bo_gate_5g),
            (lambda_5g_2code, gamma_5g_2code, bo_gate_5g_2code),
        ) = if all_fusion_zero {
            if n_layers >= 2 && d_model >= 64 {
                (
                    (0.20, 0.04, 0.00),
                    (0.15, 0.04, 1.10),
                    (0.00, 0.00, 0.00),
                )
            } else {
                ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            }
        } else {
            let s5g2 = if h_lam_5g2 == 0.0 && h_gam_5g2 == 0.0 && h_bo_5g2 == 0.0 {
                (h_lam_5g, h_gam_5g, h_bo_5g)
            } else {
                (h_lam_5g2, h_gam_5g2, h_bo_5g2)
            };
            (
                (h_lam_3g, h_gam_3g, h_bo_3g),
                (h_lam_5g, h_gam_5g, h_bo_5g),
                s5g2,
            )
        };

        let vocab_end = vocab_offset
            .checked_add(vocab_bytes)
            .ok_or_else(|| "TGRNN vocab bounds overflow".to_string())?;
        if vocab_offset < HEADER_SIZE || vocab_end > d.len() {
            return Err("Invalid TGRNN vocab bounds".to_string());
        }

        let weights_end = weights_offset
            .checked_add(weights_bytes)
            .ok_or_else(|| "TGRNN weights bounds overflow".to_string())?;
        if weights_offset < HEADER_SIZE || weights_end > d.len() {
            return Err("Invalid TGRNN weights bounds".to_string());
        }

        let use_bpe = (arch_flags & FLAG_BPE_TOKENIZER) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let use_int4_g64 = (arch_flags & FLAG_LAYER_INT4_G64) != 0;
        let no_lm_bias = (arch_flags & FLAG_NO_LM_BIAS) != 0;

        // Parse vocab section (and optional BPE merges table).
        let vb = &d[vocab_offset..vocab_end];
        let bmp_init = if use_bpe { u16::MAX } else { UNK_ID };
        let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> = vec![bmp_init; BMP_TABLE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("65536-element BMP lookup table");
        let mut ext_cp2id = HashMap::new();
        let mut byte_to_id = [u16::MAX; 256];
        let mut bpe_merges = HashMap::new();
        let mut vpos = 0usize;

        if use_bpe {
            for id in 0..vocab_size {
                let len_end = vpos
                    .checked_add(2)
                    .ok_or_else(|| "Truncated TGRNN02 vocab length".to_string())?;
                if len_end > vb.len() {
                    return Err(format!("Truncated TGRNN02 vocab at entry {id}"));
                }
                let len = rd_u16(vb, vpos) as usize;
                vpos = len_end;
                let tok_end = vpos
                    .checked_add(len)
                    .ok_or_else(|| "TGRNN02 vocab entry overflow".to_string())?;
                if tok_end > vb.len() {
                    return Err(format!("Truncated TGRNN02 vocab token bytes at entry {id}"));
                }
                let raw_bytes = &vb[vpos..tok_end];
                vpos = tok_end;

                let tid = id as u16;
                if len == 1 && tid != bos_id && tid != eos_id {
                    let b = raw_bytes[0] as usize;
                    if byte_to_id[b] == u16::MAX {
                        byte_to_id[b] = tid;
                    }
                }
                if tid != bos_id && tid != eos_id {
                    if let Ok(tok_str) = std::str::from_utf8(raw_bytes) {
                        let mut chars = tok_str.chars();
                        if let (Some(c), None) = (chars.next(), chars.next()) {
                            let cp = c as u32;
                            if cp < BMP_TABLE_LEN as u32 {
                                if bmp_cp2id[cp as usize] == u16::MAX {
                                    bmp_cp2id[cp as usize] = tid;
                                }
                            } else {
                                ext_cp2id.entry(cp).or_insert(tid);
                            }
                        }
                    }
                }
            }
            for (b, &tid) in byte_to_id.iter().enumerate() {
                if usize::from(tid) >= vocab_size {
                    return Err(format!(
                        "TGRNN02 BPE vocab missing single-byte token for 0x{b:02X}"
                    ));
                }
            }

            if merges_count > 0 {
                let expected_bytes = merges_count
                    .checked_mul(6)
                    .ok_or_else(|| "TGRNN02 merges_bytes overflow".to_string())?;
                if merges_bytes != expected_bytes {
                    return Err(format!(
                        "TGRNN02 merges_bytes mismatch: header={merges_bytes}, expected={expected_bytes}"
                    ));
                }
                let merges_end = merges_offset
                    .checked_add(merges_bytes)
                    .ok_or_else(|| "TGRNN02 merges bounds overflow".to_string())?;
                if merges_offset < HEADER_SIZE || merges_end > d.len() {
                    return Err("Invalid TGRNN02 merges bounds".to_string());
                }
                bpe_merges.reserve(merges_count);
                for rank in 0..merges_count {
                    let off = merges_offset + rank * 6;
                    let left = rd_u16(d, off);
                    let right = rd_u16(d, off + 2);
                    let merged = rd_u16(d, off + 4);
                    if usize::from(left) >= vocab_size
                        || usize::from(right) >= vocab_size
                        || usize::from(merged) >= vocab_size
                    {
                        return Err(format!(
                            "TGRNN02 merge entry {rank} token ID out of range: ({left}, {right}) -> {merged}"
                        ));
                    }
                    let key = (u32::from(left) << 16) | u32::from(right);
                    bpe_merges.entry(key).or_insert((rank as u32, merged));
                }
            } else if merges_bytes != 0 {
                return Err(format!(
                    "TGRNN02 merges_bytes={merges_bytes} must be 0 when merges_count=0"
                ));
            }
        } else {
            for id in 0..vocab_size {
                let len_end = vpos
                    .checked_add(2)
                    .ok_or_else(|| "Truncated TGRNN01 vocab length".to_string())?;
                if len_end > vb.len() {
                    return Err(format!("Truncated TGRNN01 vocab at entry {id}"));
                }
                let len = rd_u16(vb, vpos) as usize;
                vpos = len_end;
                let tok_end = vpos
                    .checked_add(len)
                    .ok_or_else(|| "TGRNN01 vocab entry overflow".to_string())?;
                if tok_end > vb.len() {
                    return Err(format!("Truncated TGRNN01 vocab token bytes at entry {id}"));
                }
                let tok_str = std::str::from_utf8(&vb[vpos..tok_end])
                    .map_err(|_| format!("Invalid UTF-8 in TGRNN01 vocab entry {id}"))?;
                vpos = tok_end;

                if id < SPECIAL_TOKENS.len() {
                    if tok_str != SPECIAL_TOKENS[id] {
                        return Err(format!(
                            "TGRNN01 special token mismatch at id {id}: expected '{}', got '{tok_str}'",
                            SPECIAL_TOKENS[id]
                        ));
                    }
                } else {
                    let mut chars = tok_str.chars();
                    if let (Some(c), None) = (chars.next(), chars.next()) {
                        let cp = c as u32;
                        if cp < BMP_TABLE_LEN as u32 {
                            bmp_cp2id[cp as usize] = id as u16;
                        } else {
                            ext_cp2id.insert(cp, id as u16);
                        }
                    }
                }
            }
        }

        // Parse weights section sequentially with align4 cursor.
        let mut wpos = weights_offset;
        let q_dim = n_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "TGRNN q_dim overflow".to_string())?;
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "TGRNN kv_dim overflow".to_string())?;

        let tok_emb =
            read_qlinear_int8(d, &mut wpos, weights_end, vocab_size, d_model, "tok_emb")?;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let attn_norm_w = read_f32_vec(
                d,
                &mut wpos,
                weights_end,
                d_model,
                &format!("layer[{l}].attn_norm_w"),
            )?;
            let w_q = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                q_dim,
                d_model,
                use_int4_g64,
                &format!("layer[{l}].w_q"),
            )?;
            let w_k = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                kv_dim,
                d_model,
                use_int4_g64,
                &format!("layer[{l}].w_k"),
            )?;
            let w_v = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                kv_dim,
                d_model,
                use_int4_g64,
                &format!("layer[{l}].w_v"),
            )?;
            let (q_norm_w, k_norm_w) = if has_qk_norm {
                let qnw = read_f32_vec(
                    d,
                    &mut wpos,
                    weights_end,
                    head_dim,
                    &format!("layer[{l}].q_norm_w"),
                )?;
                let knw = read_f32_vec(
                    d,
                    &mut wpos,
                    weights_end,
                    head_dim,
                    &format!("layer[{l}].k_norm_w"),
                )?;
                (Some(qnw), Some(knw))
            } else {
                (None, None)
            };
            let w_o = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_model,
                q_dim,
                use_int4_g64,
                &format!("layer[{l}].w_o"),
            )?;
            let ffn_norm_w = read_f32_vec(
                d,
                &mut wpos,
                weights_end,
                d_model,
                &format!("layer[{l}].ffn_norm_w"),
            )?;
            let w_gate = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_ff,
                d_model,
                use_int4_g64,
                &format!("layer[{l}].w_gate"),
            )?;
            let w_up = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_ff,
                d_model,
                use_int4_g64,
                &format!("layer[{l}].w_up"),
            )?;
            let w_down = read_layer_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_model,
                d_ff,
                use_int4_g64,
                &format!("layer[{l}].w_down"),
            )?;
            layers.push(TransformerLayer {
                attn_norm_w,
                w_q,
                w_k,
                w_v,
                q_norm_w,
                k_norm_w,
                w_o,
                ffn_norm_w,
                w_gate,
                w_up,
                w_down,
            });
        }

        let final_norm_w = read_f32_vec(d, &mut wpos, weights_end, d_model, "final_norm_w")?;
        let lm_head = if tied_lm_head {
            None
        } else {
            Some(read_qlinear_int8(
                d,
                &mut wpos,
                weights_end,
                vocab_size,
                d_model,
                "lm_head",
            )?)
        };
        let lm_bias = if no_lm_bias {
            Vec::new()
        } else {
            read_f32_vec(d, &mut wpos, weights_end, vocab_size, "lm_bias")?
        };
        let snlm_w_z = read_f32_vec(d, &mut wpos, weights_end, d_model, "snlm_w_z")?;
        let snlm_b_z_vec = read_f32_vec(d, &mut wpos, weights_end, 1, "snlm_b_z")?;
        let snlm_b_z = snlm_b_z_vec[0];

        if wpos > weights_end || weights_end - wpos > MAX_WEIGHTS_TRAILING_PAD {
            return Err(format!(
                "TGRNN weights size mismatch: parsed={}, weights_bytes={weights_bytes}",
                wpos - weights_offset
            ));
        }

        // Pre-fault 4 KB mmap PTEs for interactive-sized models (<= 64 MB) at load time
        // so the first keystroke escalation does not pay synchronous minor page-fault latency.
        if d.len() <= 64 * 1024 * 1024 {
            let page_touch = d[weights_offset..weights_end]
                .iter()
                .step_by(4096)
                .fold(0u8, |acc, &b| acc ^ b);
            std::hint::black_box(page_touch);
        }

        // Precompute split-half RoPE cos/sin tables: [max_seq_len][head_dim / 2].
        let half = head_dim / 2;
        let mut cos_table = Vec::with_capacity(max_seq_len * half);
        let mut sin_table = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            for i in 0..half {
                let freq = 1.0f32 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
                let angle = (pos as f32) * freq;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }

        Ok(Self {
            data,
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            d_ff,
            max_seq_len,
            rope_theta,
            rms_eps,
            top_k_rerank,
            alpha_3g,
            eos_w_3g,
            gate_tau_3g,
            alpha_5g,
            eos_w_5g,
            gate_tau_5g,
            alpha_5g_2code,
            eos_w_5g_2code,
            gate_tau_5g_2code,
            lambda_3g,
            gamma_3g,
            bo_gate_3g,
            lambda_5g,
            gamma_5g,
            bo_gate_5g,
            lambda_5g_2code,
            gamma_5g_2code,
            bo_gate_5g_2code,
            arch_flags,
            bos_id,
            eos_id,
            bos_first_tok_scale,
            byte_to_id,
            bpe_merges,
            bmp_cp2id,
            ext_cp2id,
            cos_table,
            sin_table,
            tok_emb,
            layers,
            final_norm_w,
            lm_head,
            lm_bias,
            snlm_w_z,
            snlm_b_z,
            exact_log_z: (arch_flags & FLAG_EXACT_LOG_Z) != 0,
        })
    }

    #[inline]
    pub fn cp_to_id(&self, cp: u32) -> u16 {
        let unmapped = if self.is_bpe() { u16::MAX } else { UNK_ID };
        if cp < BMP_TABLE_LEN as u32 {
            self.bmp_cp2id[cp as usize]
        } else {
            self.ext_cp2id.get(&cp).copied().unwrap_or(unmapped)
        }
    }

    #[inline]
    pub fn contains_unk_cjk(&self, text: &str) -> bool {
        let unmapped = if self.is_bpe() { u16::MAX } else { UNK_ID };
        for ch in text.chars() {
            let cp = ch as u32;
            if matches!(
                cp,
                0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x323AF
            ) && self.cp_to_id(cp) == unmapped
            {
                return true;
            }
        }
        false
    }

    /// Tokenize text according to the active model's tokenization contract:
    /// - `TGRNN02` with `FLAG_BPE_TOKENIZER`: canonical whitespace normalization (`normalize_bpe_text`),
    ///   UTF-8 byte mapping via `byte_to_id`, and greedy priority BPE merging.
    /// - `TGRNN01` (or char-level `TGRNN02`):
    ///   1. Skip ASCII whitespace (` `, `\t`, `\r`, `\n`) and `\u{3000}`.
    ///   2. ASCII alphabetic starts `[A-Za-z0-9_.-]*` -> single `EN_ID (4)`.
    ///   3. ASCII digit starts `[0-9]+(\.[0-9]+)?` -> single `NUM_ID (5)`.
    ///   4. Otherwise single char lookup (`cp_to_id`, fallback `UNK_ID (1)`).
    pub fn tokenize_text(&self, s: &str, out: &mut Vec<u16>) {
        if self.is_bpe() {
            let mut norm_buf = String::with_capacity(s.len());
            self.tokenize_text_with_buf(s, &mut norm_buf, out);
        } else {
            self.tokenize_char_v1(s, out);
        }
    }

    fn tokenize_text_with_buf(&self, s: &str, norm_buf: &mut String, out: &mut Vec<u16>) {
        if !self.is_bpe() {
            self.tokenize_char_v1(s, out);
            return;
        }
        normalize_bpe_text(s, norm_buf);
        if norm_buf.is_empty() {
            return;
        }
        let start_idx = out.len();
        for &b in norm_buf.as_bytes() {
            out.push(self.byte_to_id[b as usize]);
        }
        if !self.bpe_merges.is_empty() {
            while out.len() - start_idx >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_idx = usize::MAX;
                let mut best_merged = 0u16;
                let end = out.len() - 1;
                for i in start_idx..end {
                    let key = (u32::from(out[i]) << 16) | u32::from(out[i + 1]);
                    if let Some(&(rank, merged)) = self.bpe_merges.get(&key) {
                        if best_idx == usize::MAX || rank < best_rank {
                            best_rank = rank;
                            best_idx = i;
                            best_merged = merged;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                out[best_idx] = best_merged;
                out.remove(best_idx + 1);
            }
        }
    }

    fn tokenize_char_v1(&self, s: &str, out: &mut Vec<u16>) {
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if matches!(c, ' ' | '\t' | '\r' | '\n' | '\u{3000}') {
                continue;
            }
            if c.is_ascii_alphabetic() {
                while let Some(&next) = chars.peek() {
                    if next.is_ascii_alphanumeric() || matches!(next, '_' | '.' | '-') {
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push(EN_ID);
            } else if c.is_ascii_digit() {
                while let Some(&next) = chars.peek() {
                    if next.is_ascii_digit() {
                        chars.next();
                    } else {
                        break;
                    }
                }
                if chars.peek() == Some(&'.') {
                    let mut lookahead = chars.clone();
                    lookahead.next();
                    if lookahead.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                        chars.next();
                        while let Some(&next) = chars.peek() {
                            if next.is_ascii_digit() {
                                chars.next();
                            } else {
                                break;
                            }
                        }
                    }
                }
                out.push(NUM_ID);
            } else {
                out.push(self.cp_to_id(c as u32));
            }
        }
    }

    fn build_base_context(&self, committed_history: &str, scratch: &mut NeuralScratch) {
        scratch.hist_tokens.clear();
        self.tokenize_text_with_buf(
            committed_history,
            &mut scratch.norm_buf,
            &mut scratch.hist_tokens,
        );
        scratch.base_ctx.clear();
        if scratch.hist_tokens.len() < MAX_HIST_TOKENS {
            scratch.base_ctx.push(self.bos_id);
            scratch.base_ctx.extend_from_slice(&scratch.hist_tokens);
        } else {
            let start = scratch.hist_tokens.len() - MAX_HIST_TOKENS;
            scratch
                .base_ctx
                .extend_from_slice(&scratch.hist_tokens[start..]);
        }
    }

    fn prepare_sequence(
        &self,
        base_ctx: &[u16],
        cand_tokens: &[u16],
        include_eos: bool,
    ) -> PreparedSeq {
        let target_len = cand_tokens.len() + usize::from(include_eos);
        let max_seq = self.max_seq_len;

        let (ctx_slice, drop_target_left): (&[u16], usize) =
            if base_ctx.len() + target_len <= max_seq {
                (base_ctx, 0)
            } else if target_len < max_seq {
                let keep_ctx = max_seq - target_len;
                let ctx_start = base_ctx.len().saturating_sub(keep_ctx);
                (&base_ctx[ctx_start..], 0)
            } else {
                let ctx_start = base_ctx.len().saturating_sub(1);
                let keep_target = max_seq - 1;
                (&base_ctx[ctx_start..], target_len - keep_target)
            };

        let mut tokens = Vec::with_capacity(
            ctx_slice.len().max(1) + target_len.saturating_sub(drop_target_left),
        );
        if ctx_slice.is_empty() {
            tokens.push(self.bos_id);
        } else {
            tokens.extend_from_slice(ctx_slice);
        }
        let ctx_len = tokens.len();

        if drop_target_left < cand_tokens.len() {
            tokens.extend_from_slice(&cand_tokens[drop_target_left..]);
            if include_eos {
                tokens.push(self.eos_id);
            }
        } else if include_eos {
            tokens.push(self.eos_id);
        }

        PreparedSeq { tokens, ctx_len }
    }

    #[inline]
    fn apply_rope(&self, buf: &mut [f32], num_heads: usize, pos: usize) {
        let head_dim = self.head_dim;
        let half = head_dim / 2;
        let cos = &self.cos_table[pos * half..(pos + 1) * half];
        let sin = &self.sin_table[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let head = &mut buf[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let v0 = head[i];
                let v1 = head[i + half];
                let c = cos[i];
                let s = sin[i];
                head[i] = v0 * c - v1 * s;
                head[i + half] = v1 * c + v0 * s;
            }
        }
    }

    #[inline]
    fn lm_head_ref(&self) -> &QLinearInt8 {
        self.lm_head.as_ref().unwrap_or(&self.tok_emb)
    }

    #[inline]
    fn raw_token_logit(&self, h_final: &[f32], next_token_id: u16) -> f32 {
        let id = (next_token_id as usize).min(self.vocab_size - 1);
        let d = self.data.as_slice();
        let head = self.lm_head_ref();
        let row = &d[head.w_off + id * self.d_model..head.w_off + (id + 1) * self.d_model];
        let bias = if self.lm_bias.is_empty() {
            0.0
        } else {
            self.lm_bias[id]
        };
        dot_i8_f32(row, h_final) * head.scales[id] + bias
    }

    fn compute_exact_log_z(&self, h_final: &[f32]) -> f32 {
        let d = self.data.as_slice();
        let head = self.lm_head_ref();
        let w_all = &d[head.w_off..head.w_off + head.w_len];
        let cols = self.d_model;
        let has_bias = !self.lm_bias.is_empty();
        let mut max_logit = f32::NEG_INFINITY;
        let mut sum_exp = 0.0f64;
        for (r, &scale) in head.scales.iter().enumerate() {
            let row = &w_all[r * cols..(r + 1) * cols];
            let bias = if has_bias { self.lm_bias[r] } else { 0.0 };
            let z = dot_i8_f32(row, h_final) * scale + bias;
            if z > max_logit {
                if max_logit.is_finite() {
                    sum_exp *= f64::from(max_logit - z).exp();
                }
                max_logit = z;
                sum_exp += 1.0;
            } else {
                sum_exp += f64::from(z - max_logit).exp();
            }
        }
        max_logit + (sum_exp.ln() as f32)
    }

    fn compute_batched_exact_log_z(
        &self,
        scratch: &mut NeuralScratch,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        let m_scored = scratch.scored_nids.len();
        if m_scored == 0 {
            return Some(());
        }
        let d = self.data.as_slice();
        let head = self.lm_head_ref();
        let w_all = &d[head.w_off..head.w_off + head.w_len];
        let cols = self.d_model;
        let vocab_size = self.vocab_size;
        let has_bias = !self.lm_bias.is_empty();

        // Pack all `m_scored` hidden states once into contiguous 16/8/4-column panels so
        // the `vocab_size x d_model` i8 matrix is streamed from RAM/L3 EXACTLY ONCE!
        let m_pad16 = m_scored.div_ceil(16) * 16;
        let n_p16_max = (m_scored / 16) + 1;
        if scratch.x_pack_16.len() < n_p16_max * cols {
            scratch.x_pack_16.resize(n_p16_max * cols, [0.0; 16]);
        }
        if scratch.x_pack_8.len() < cols {
            scratch.x_pack_8.resize(cols, [0.0; 8]);
        }
        if scratch.x_pack_4.len() < cols {
            scratch.x_pack_4.resize(cols, [0.0; 4]);
        }
        if scratch.w_f32_buf.len() < 4 * cols {
            scratch.w_f32_buf.resize(4 * cols, 0.0);
        }
        if scratch.logz_max.len() < m_pad16 {
            scratch.logz_max.resize(m_pad16, -1e30);
        }
        if scratch.logz_sum.len() < m_pad16 {
            scratch.logz_sum.resize(m_pad16, 0.0);
        }
        scratch.logz_max[..m_pad16].fill(-1e30);
        scratch.logz_sum[..m_pad16].fill(0.0);

        let mut p_m = 0usize;
        let mut p16_count = 0usize;
        while p_m < m_scored {
            let rem = m_scored - p_m;
            if rem > 8 {
                let p_len = rem.min(16);
                let dst = &mut scratch.x_pack_16[p16_count * cols..(p16_count + 1) * cols];
                dst.fill([0.0; 16]);
                for c in 0..p_len {
                    let nid = scratch.scored_nids[p_m + c];
                    let h = &scratch.tree_hf[nid * cols..(nid + 1) * cols];
                    for k in 0..cols {
                        dst[k][c] = h[k];
                    }
                }
                p_m += p_len;
                p16_count += 1;
            } else if rem > 4 {
                let dst = &mut scratch.x_pack_8[..cols];
                dst.fill([0.0; 8]);
                for c in 0..rem {
                    let nid = scratch.scored_nids[p_m + c];
                    let h = &scratch.tree_hf[nid * cols..(nid + 1) * cols];
                    for k in 0..cols {
                        dst[k][c] = h[k];
                    }
                }
                p_m += rem;
            } else {
                let dst = &mut scratch.x_pack_4[..cols];
                dst.fill([0.0; 4]);
                for c in 0..rem {
                    let nid = scratch.scored_nids[p_m + c];
                    let h = &scratch.tree_hf[nid * cols..(nid + 1) * cols];
                    for k in 0..cols {
                        dst[k][c] = h[k];
                    }
                }
                p_m += rem;
            }
        }

        let x16 = &scratch.x_pack_16[..p16_count * cols];
        let x8 = &scratch.x_pack_8[..cols];
        let x4 = &scratch.x_pack_4[..cols];
        let w_buf = &mut scratch.w_f32_buf[..4 * cols];
        let max_all = &mut scratch.logz_max[..m_pad16];
        let sum_all = &mut scratch.logz_sum[..m_pad16];

        // Stream vocab_size in LOGZ_V_CHUNK=8 slabs (dequantizing 4 rows at a time into
        // <= 16 KB L1d-resident w0..w3), updating branchless AVX2 online logsumexp with
        // zero [V, M] allocation and cooperative cancellation every 2048 vocab rows.
        let mut v_base = 0usize;
        while v_base < vocab_size {
            if (v_base & 2047) == 0 && cancel.is_some_and(|c| c.is_cancelled()) {
                return None;
            }
            let v_len = (vocab_size - v_base).min(LOGZ_V_CHUNK);

            let mut vr = 0usize;
            while vr + 4 <= v_len {
                let v0 = v_base + vr;
                let (w0, rest) = w_buf.split_at_mut(cols);
                let (w1, rest) = rest.split_at_mut(cols);
                let (w2, w3) = rest.split_at_mut(cols);
                dequant_i8_row_to_f32(&w_all[v0 * cols..(v0 + 1) * cols], head.scales[v0], w0);
                dequant_i8_row_to_f32(
                    &w_all[(v0 + 1) * cols..(v0 + 2) * cols],
                    head.scales[v0 + 1],
                    w1,
                );
                dequant_i8_row_to_f32(
                    &w_all[(v0 + 2) * cols..(v0 + 3) * cols],
                    head.scales[v0 + 2],
                    w2,
                );
                dequant_i8_row_to_f32(
                    &w_all[(v0 + 3) * cols..(v0 + 4) * cols],
                    head.scales[v0 + 3],
                    w3,
                );

                let b0 = if has_bias { self.lm_bias[v0] } else { 0.0 };
                let b1 = if has_bias { self.lm_bias[v0 + 1] } else { 0.0 };
                let b2 = if has_bias { self.lm_bias[v0 + 2] } else { 0.0 };
                let b3 = if has_bias { self.lm_bias[v0 + 3] } else { 0.0 };

                let mut m = 0usize;
                let mut p16_idx = 0usize;
                while m < m_scored {
                    let rem = m_scored - m;
                    if rem > 8 {
                        let p_len = rem.min(16);
                        let mut acc = [[b0; 16], [b1; 16], [b2; 16], [b3; 16]];
                        fma_4x16_kernel(
                            w0,
                            w1,
                            w2,
                            w3,
                            &x16[p16_idx * cols..(p16_idx + 1) * cols],
                            &mut acc,
                        );
                        let md: &mut [f32; 16] = (&mut max_all[m..m + 16]).try_into().unwrap();
                        let sd: &mut [f32; 16] = (&mut sum_all[m..m + 16]).try_into().unwrap();
                        update_online_lse_4(&acc, md, sd);
                        m += p_len;
                        p16_idx += 1;
                    } else if rem > 4 {
                        let mut acc = [[b0; 8], [b1; 8], [b2; 8], [b3; 8]];
                        fma_4x8_kernel(w0, w1, w2, w3, x8, &mut acc);
                        let md: &mut [f32; 8] = (&mut max_all[m..m + 8]).try_into().unwrap();
                        let sd: &mut [f32; 8] = (&mut sum_all[m..m + 8]).try_into().unwrap();
                        update_online_lse_4(&acc, md, sd);
                        m += rem;
                    } else {
                        let mut acc = [[b0; 4], [b1; 4], [b2; 4], [b3; 4]];
                        fma_4x4_kernel(w0, w1, w2, w3, x4, &mut acc);
                        let md: &mut [f32; 4] = (&mut max_all[m..m + 4]).try_into().unwrap();
                        let sd: &mut [f32; 4] = (&mut sum_all[m..m + 4]).try_into().unwrap();
                        update_online_lse_4(&acc, md, sd);
                        m += rem;
                    }
                }
                vr += 4;
            }
            while vr < v_len {
                let v0 = v_base + vr;
                let w0 = &mut w_buf[..cols];
                dequant_i8_row_to_f32(&w_all[v0 * cols..(v0 + 1) * cols], head.scales[v0], w0);
                let b0 = if has_bias { self.lm_bias[v0] } else { 0.0 };
                let mut m = 0usize;
                let mut p16_idx = 0usize;
                while m < m_scored {
                    let rem = m_scored - m;
                    if rem > 8 {
                        let p_len = rem.min(16);
                        let mut acc = [b0; 16];
                        fma_1x16_kernel(
                            w0,
                            &x16[p16_idx * cols..(p16_idx + 1) * cols],
                            &mut acc,
                        );
                        let md: &mut [f32; 16] = (&mut max_all[m..m + 16]).try_into().unwrap();
                        let sd: &mut [f32; 16] = (&mut sum_all[m..m + 16]).try_into().unwrap();
                        update_online_lse_1(&acc, md, sd);
                        m += p_len;
                        p16_idx += 1;
                    } else if rem > 4 {
                        let mut acc = [b0; 8];
                        fma_1x8_kernel(w0, x8, &mut acc);
                        let md: &mut [f32; 8] = (&mut max_all[m..m + 8]).try_into().unwrap();
                        let sd: &mut [f32; 8] = (&mut sum_all[m..m + 8]).try_into().unwrap();
                        update_online_lse_1(&acc, md, sd);
                        m += rem;
                    } else {
                        let mut acc = [b0; 4];
                        fma_1x4_kernel(w0, x4, &mut acc);
                        let md: &mut [f32; 4] = (&mut max_all[m..m + 4]).try_into().unwrap();
                        let sd: &mut [f32; 4] = (&mut sum_all[m..m + 4]).try_into().unwrap();
                        update_online_lse_1(&acc, md, sd);
                        m += rem;
                    }
                }
                vr += 1;
            }
            v_base += v_len;
        }

        for (mi, &nid) in scratch.scored_nids.iter().enumerate() {
            scratch.tree_log_z[nid] = scratch.logz_max[mi] + scratch.logz_sum[mi].ln();
        }
        Some(())
    }

    #[inline]
    fn step_ln_prob_with_cached_z(
        &self,
        h_final: &[f32],
        next_token_id: u16,
        cached_log_z: &mut f32,
        use_exact_log_z: bool,
    ) -> f64 {
        let raw_logit = self.raw_token_logit(h_final, next_token_id);
        let log_z = if cached_log_z.is_finite() {
            *cached_log_z
        } else {
            let z = if use_exact_log_z {
                self.compute_exact_log_z(h_final)
            } else {
                dot_f32(&self.snlm_w_z, h_final) + self.snlm_b_z
            };
            *cached_log_z = z;
            z
        };
        f64::from(raw_logit - log_z)
    }

    #[cfg(test)]
    fn forward_step(&self, token_id: u16, pos: usize, scratch: &mut NeuralScratch) {
        let d = self.data.as_slice();
        let d_model = self.d_model;
        let d_ff = self.d_ff;
        let head_dim = self.head_dim;
        let n_heads = self.n_heads;
        let n_kv_heads = self.n_kv_heads;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let kv_group = n_heads / n_kv_heads;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let max_seq = self.max_seq_len;

        // 1. Token embedding dequantization.
        let tid = (token_id as usize).min(self.vocab_size - 1);
        let emb_row =
            &d[self.tok_emb.w_off + tid * d_model..self.tok_emb.w_off + (tid + 1) * d_model];
        let emb_scale = self.tok_emb.scales[tid];
        let x = &mut scratch.x[..d_model];
        for (dst, &wb) in x.iter_mut().zip(emb_row.iter()) {
            *dst = emb_scale * (wb as i8 as f32);
        }

        // 2. Transformer layers.
        for (l, layer) in self.layers.iter().enumerate() {
            let x = &mut scratch.x[..d_model];
            let h_norm = &mut scratch.h_norm[..d_model];
            rms_norm(x, &layer.attn_norm_w, self.rms_eps, h_norm);

            let q = &mut scratch.q[..q_dim];
            qlinear_matvec(d, &layer.w_q, h_norm, q, &mut scratch.x_gsum);
            if let Some(q_norm_w) = layer.q_norm_w.as_deref() {
                for h in 0..n_heads {
                    rms_norm_in_place(
                        &mut q[h * head_dim..(h + 1) * head_dim],
                        q_norm_w,
                        self.rms_eps,
                    );
                }
            }
            self.apply_rope(q, n_heads, pos);

            let layer_base = l * max_seq * kv_dim;
            let cur_kv_off = layer_base + pos * kv_dim;
            {
                let k_cur = &mut scratch.k_cache[cur_kv_off..cur_kv_off + kv_dim];
                qlinear_matvec(d, &layer.w_k, h_norm, k_cur, &mut scratch.x_gsum);
                if let Some(k_norm_w) = layer.k_norm_w.as_deref() {
                    for h in 0..n_kv_heads {
                        rms_norm_in_place(
                            &mut k_cur[h * head_dim..(h + 1) * head_dim],
                            k_norm_w,
                            self.rms_eps,
                        );
                    }
                }
                self.apply_rope(k_cur, n_kv_heads, pos);
            }
            {
                let v_cur = &mut scratch.v_cache[cur_kv_off..cur_kv_off + kv_dim];
                qlinear_matvec(d, &layer.w_v, h_norm, v_cur, &mut scratch.x_gsum);
            }

            let attn_out = &mut scratch.attn_out[..q_dim];
            let scores = &mut scratch.scores[..=pos];
            let k_layer = &scratch.k_cache[layer_base..layer_base + (pos + 1) * kv_dim];
            let v_layer = &scratch.v_cache[layer_base..layer_base + (pos + 1) * kv_dim];

            for qh in 0..n_heads {
                let kvh = qh / kv_group;
                let q_head = &q[qh * head_dim..(qh + 1) * head_dim];
                let kvh_off = kvh * head_dim;

                let mut max_s = f32::NEG_INFINITY;
                for (t, s_slot) in scores.iter_mut().enumerate() {
                    let k_head = &k_layer[t * kv_dim + kvh_off..t * kv_dim + kvh_off + head_dim];
                    let s = dot_f32(q_head, k_head) * attn_scale;
                    *s_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = 0.0f32;
                for s_slot in scores.iter_mut() {
                    let e = (*s_slot - max_s).exp();
                    *s_slot = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;

                let out_head = &mut attn_out[qh * head_dim..(qh + 1) * head_dim];
                out_head.fill(0.0);
                for (t, &e) in scores.iter().enumerate() {
                    let w = e * inv_sum;
                    let v_head = &v_layer[t * kv_dim + kvh_off..t * kv_dim + kvh_off + head_dim];
                    for (dst, &vv) in out_head.iter_mut().zip(v_head.iter()) {
                        *dst += w * vv;
                    }
                }
            }

            qlinear_matvec_add(d, &layer.w_o, attn_out, x, &mut scratch.x_gsum);

            // SwiGLU MLP.
            rms_norm(x, &layer.ffn_norm_w, self.rms_eps, h_norm);
            let gate = &mut scratch.gate[..d_ff];
            let up = &mut scratch.up[..d_ff];
            qlinear_matvec(d, &layer.w_gate, h_norm, gate, &mut scratch.x_gsum);
            qlinear_matvec(d, &layer.w_up, h_norm, up, &mut scratch.x_gsum);
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                let gv = *g;
                *g = (gv / (1.0f32 + (-gv).exp())) * u;
            }
            qlinear_matvec_add(d, &layer.w_down, gate, x, &mut scratch.x_gsum);
        }

        // 3. Final RMSNorm cached at `h_final_cache[pos]`.
        let hf_dst = &mut scratch.h_final_cache[pos * d_model..(pos + 1) * d_model];
        rms_norm(&scratch.x[..d_model], &self.final_norm_w, self.rms_eps, hf_dst);
    }

    /// Evaluate `m_nodes` of a candidate prefix tree simultaneously, reusing cached causal KV
    /// states for `0..reuse_nodes` along the primary root chain and reading each layer's quantized
    /// weight matrix once across the `m_nodes - reuse_nodes` newly added suffix nodes.
    fn forward_prefix_tree(
        &self,
        m_nodes: usize,
        reuse_nodes: usize,
        save_len: usize,
        scratch: &mut NeuralScratch,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        if m_nodes == 0 {
            return Some(());
        }
        scratch.ensure_tree_capacity(self, m_nodes);

        let d = self.data.as_slice();
        let d_model = self.d_model;
        let d_ff = self.d_ff;
        let head_dim = self.head_dim;
        let n_heads = self.n_heads;
        let n_kv_heads = self.n_kv_heads;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let kv_group = n_heads / n_kv_heads;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let delta_m = m_nodes - reuse_nodes;

        if delta_m > 0 {
            // 1. Dequantize token embeddings only for newly added `reuse_nodes..m_nodes`.
            for m in reuse_nodes..m_nodes {
                let tid = (scratch.tree_tokens[m] as usize).min(self.vocab_size - 1);
                let emb_row =
                    &d[self.tok_emb.w_off + tid * d_model..self.tok_emb.w_off + (tid + 1) * d_model];
                let emb_scale = self.tok_emb.scales[tid];
                let dst_x = &mut scratch.tree_x[m * d_model..(m + 1) * d_model];
                for (dst, &wb) in dst_x.iter_mut().zip(emb_row.iter()) {
                    *dst = emb_scale * (wb as i8 as f32);
                }
            }

            let mut anc_buf = [0usize; 512];

            // 2. Batched Transformer layers across `reuse_nodes..m_nodes`.
            for (l, layer) in self.layers.iter().enumerate() {
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    return None;
                }
                let l_kv_base = l * self.max_seq_len * kv_dim;
                if reuse_nodes > 0 {
                    scratch.tree_k[..reuse_nodes * kv_dim].copy_from_slice(
                        &scratch.kv_root_k[l_kv_base..l_kv_base + reuse_nodes * kv_dim],
                    );
                    scratch.tree_v[..reuse_nodes * kv_dim].copy_from_slice(
                        &scratch.kv_root_v[l_kv_base..l_kv_base + reuse_nodes * kv_dim],
                    );
                }

                for m in reuse_nodes..m_nodes {
                    rms_norm(
                        &scratch.tree_x[m * d_model..(m + 1) * d_model],
                        &layer.attn_norm_w,
                        self.rms_eps,
                        &mut scratch.tree_h[m * d_model..(m + 1) * d_model],
                    );
                }

                qlinear_matmul_batch(
                    d,
                    &layer.w_q,
                    &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model],
                    delta_m,
                    &mut scratch.tree_q[reuse_nodes * q_dim..m_nodes * q_dim],
                    false,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );
                qlinear_matmul_batch(
                    d,
                    &layer.w_k,
                    &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model],
                    delta_m,
                    &mut scratch.tree_k[reuse_nodes * kv_dim..m_nodes * kv_dim],
                    false,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );
                qlinear_matmul_batch(
                    d,
                    &layer.w_v,
                    &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model],
                    delta_m,
                    &mut scratch.tree_v[reuse_nodes * kv_dim..m_nodes * kv_dim],
                    false,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );

                for m in reuse_nodes..m_nodes {
                    let pos = scratch.tree_pos[m];
                    let q_m = &mut scratch.tree_q[m * q_dim..(m + 1) * q_dim];
                    if let Some(q_norm_w) = layer.q_norm_w.as_deref() {
                        for h in 0..n_heads {
                            rms_norm_in_place(
                                &mut q_m[h * head_dim..(h + 1) * head_dim],
                                q_norm_w,
                                self.rms_eps,
                            );
                        }
                    }
                    self.apply_rope(q_m, n_heads, pos);

                    let k_m = &mut scratch.tree_k[m * kv_dim..(m + 1) * kv_dim];
                    if let Some(k_norm_w) = layer.k_norm_w.as_deref() {
                        for h in 0..n_kv_heads {
                            rms_norm_in_place(
                                &mut k_m[h * head_dim..(h + 1) * head_dim],
                                k_norm_w,
                                self.rms_eps,
                            );
                        }
                    }
                    self.apply_rope(k_m, n_kv_heads, pos);
                }

                if save_len > reuse_nodes {
                    scratch.kv_root_k
                        [l_kv_base + reuse_nodes * kv_dim..l_kv_base + save_len * kv_dim]
                        .copy_from_slice(&scratch.tree_k[reuse_nodes * kv_dim..save_len * kv_dim]);
                    scratch.kv_root_v
                        [l_kv_base + reuse_nodes * kv_dim..l_kv_base + save_len * kv_dim]
                        .copy_from_slice(&scratch.tree_v[reuse_nodes * kv_dim..save_len * kv_dim]);
                }

                // Tree causal GQA attention along each new node's exact ancestor path `0..=pos`.
                for m in reuse_nodes..m_nodes {
                    let pos = scratch.tree_pos[m];
                    let mut cur = m;
                    for t in (0..=pos).rev() {
                        anc_buf[t] = cur;
                        cur = scratch.tree_parent[cur];
                    }
                    let ancs = &anc_buf[..=pos];
                    let q_m = &scratch.tree_q[m * q_dim..(m + 1) * q_dim];
                    let attn_m = &mut scratch.tree_attn[m * q_dim..(m + 1) * q_dim];
                    let scores = &mut scratch.scores[..=pos];

                    for qh in 0..n_heads {
                        let kvh = qh / kv_group;
                        let q_head = &q_m[qh * head_dim..(qh + 1) * head_dim];
                        let kvh_off = kvh * head_dim;

                        let mut max_s = f32::NEG_INFINITY;
                        for (s_slot, &anc_id) in scores.iter_mut().zip(ancs.iter()) {
                            let k_base = anc_id * kv_dim + kvh_off;
                            let k_head = &scratch.tree_k[k_base..k_base + head_dim];
                            let s = dot_f32(q_head, k_head) * attn_scale;
                            *s_slot = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }

                        let mut sum_exp = 0.0f32;
                        for s_slot in scores.iter_mut() {
                            let e = fast_exp_neg_f32(*s_slot - max_s);
                            *s_slot = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0f32 / sum_exp;

                        let out_head = &mut attn_m[qh * head_dim..(qh + 1) * head_dim];
                        out_head.fill(0.0);
                        for (&e, &anc_id) in scores.iter().zip(ancs.iter()) {
                            let w = e * inv_sum;
                            let v_base = anc_id * kv_dim + kvh_off;
                            let v_head = &scratch.tree_v[v_base..v_base + head_dim];
                            for (dst, &vv) in out_head.iter_mut().zip(v_head.iter()) {
                                *dst = fma_f32(w, vv, *dst);
                            }
                        }
                    }
                }

                qlinear_matmul_batch(
                    d,
                    &layer.w_o,
                    &scratch.tree_attn[reuse_nodes * q_dim..m_nodes * q_dim],
                    delta_m,
                    &mut scratch.tree_x[reuse_nodes * d_model..m_nodes * d_model],
                    true,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );

                for m in reuse_nodes..m_nodes {
                    rms_norm(
                        &scratch.tree_x[m * d_model..(m + 1) * d_model],
                        &layer.ffn_norm_w,
                        self.rms_eps,
                        &mut scratch.tree_h[m * d_model..(m + 1) * d_model],
                    );
                }

                qlinear_matmul_batch(
                    d,
                    &layer.w_gate,
                    &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model],
                    delta_m,
                    &mut scratch.tree_gate[reuse_nodes * d_ff..m_nodes * d_ff],
                    false,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );
                qlinear_matmul_batch(
                    d,
                    &layer.w_up,
                    &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model],
                    delta_m,
                    &mut scratch.tree_up[reuse_nodes * d_ff..m_nodes * d_ff],
                    false,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );

                swiglu_in_place(
                    &mut scratch.tree_gate[reuse_nodes * d_ff..m_nodes * d_ff],
                    &scratch.tree_up[reuse_nodes * d_ff..m_nodes * d_ff],
                );

                qlinear_matmul_batch(
                    d,
                    &layer.w_down,
                    &scratch.tree_gate[reuse_nodes * d_ff..m_nodes * d_ff],
                    delta_m,
                    &mut scratch.tree_x[reuse_nodes * d_model..m_nodes * d_model],
                    true,
                    &mut scratch.x_pack_16,
                    &mut scratch.x_pack_8,
                    &mut scratch.x_pack_4,
                    &mut scratch.w_f32_buf,
                );
            }
        }

        // 3. Final RMSNorm & reset per-node `log_z` cache, updating root KV cache.
        if reuse_nodes > 0 {
            scratch.tree_hf[..reuse_nodes * d_model]
                .copy_from_slice(&scratch.kv_root_hf[..reuse_nodes * d_model]);
        }
        for m in reuse_nodes..m_nodes {
            rms_norm(
                &scratch.tree_x[m * d_model..(m + 1) * d_model],
                &self.final_norm_w,
                self.rms_eps,
                &mut scratch.tree_hf[m * d_model..(m + 1) * d_model],
            );
        }
        scratch.tree_log_z[..m_nodes].fill(f32::NAN);
        if save_len > reuse_nodes {
            scratch.kv_root_hf[reuse_nodes * d_model..save_len * d_model]
                .copy_from_slice(&scratch.tree_hf[reuse_nodes * d_model..save_len * d_model]);
            scratch.kv_root_exact_z[reuse_nodes..save_len].fill(f32::NAN);
            scratch
                .kv_root_tokens
                .extend_from_slice(&scratch.tree_tokens[reuse_nodes..save_len]);
        }
        Some(())
    }

    /// Score a single candidate standalone. Returns `(cand_ll, eos_lp)`.
    pub fn score_candidate(
        &self,
        committed_history: &str,
        candidate_text: &str,
        include_eos: bool,
    ) -> (f64, f64) {
        let mut scratch = NeuralScratch::new();
        self.score_candidate_with_scratch(committed_history, candidate_text, include_eos, &mut scratch)
    }

    /// Score a single candidate reusing a `NeuralScratch` buffer. Returns `(cand_ll, eos_lp)`.
    pub fn score_candidate_with_scratch(
        &self,
        committed_history: &str,
        candidate_text: &str,
        include_eos: bool,
        scratch: &mut NeuralScratch,
    ) -> (f64, f64) {
        self.score_candidates_shared_prefix_with_scratch(
            committed_history,
            &[candidate_text],
            include_eos,
            scratch,
        )[0]
    }

    /// Score a batch of candidates sharing `committed_history` using lexicographic token-prefix
    /// sorting and single-buffer LCP KV cache reuse. Produces bit-identical `(cand_ll, eos_lp)`
    /// to standalone `score_candidate` for every candidate.
    pub fn score_candidates_shared_prefix<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        include_eos: bool,
    ) -> Vec<(f64, f64)> {
        let mut scratch = NeuralScratch::new();
        self.score_candidates_shared_prefix_with_scratch(
            committed_history,
            candidates,
            include_eos,
            &mut scratch,
        )
    }

    /// Score a batch of candidates reusing a caller-owned `NeuralScratch` buffer.
    pub fn score_candidates_shared_prefix_with_scratch<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        include_eos: bool,
        scratch: &mut NeuralScratch,
    ) -> Vec<(f64, f64)> {
        let mode = if self.exact_log_z {
            ExactZMode::AllPositions
        } else {
            ExactZMode::Disabled
        };
        self.score_candidates_shared_prefix_with_mode(
            committed_history,
            candidates,
            include_eos,
            mode,
            scratch,
            None,
        )
        .expect("uncancellable neural scoring cannot abort")
    }

    /// Score a batch of candidates with optional lock-free cooperative preemption between candidates.
    /// Returns `None` immediately when `cancel` observes an updated sequence number.
    pub fn score_candidates_shared_prefix_cancellable<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        include_eos: bool,
        scratch: &mut NeuralScratch,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        let mode = if self.exact_log_z {
            ExactZMode::AllPositions
        } else {
            ExactZMode::Disabled
        };
        self.score_candidates_shared_prefix_with_mode(
            committed_history,
            candidates,
            include_eos,
            mode,
            scratch,
            cancel,
        )
    }

    /// Score a batch of candidates using exact softmax log-Z without mutating `self`.
    pub fn score_candidates_shared_prefix_exact_z<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        include_eos: bool,
        scratch: &mut NeuralScratch,
    ) -> Vec<(f64, f64)> {
        self.score_candidates_shared_prefix_with_mode(
            committed_history,
            candidates,
            include_eos,
            ExactZMode::AllPositions,
            scratch,
            None,
        )
        .expect("uncancellable neural scoring cannot abort")
    }

    fn score_candidates_shared_prefix_with_mode<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        include_eos: bool,
        exact_mode: ExactZMode,
        scratch: &mut NeuralScratch,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        let n = candidates.len();
        let mut results = vec![(0.0f64, 0.0f64); n];
        if n == 0 {
            return Some(results);
        }

        scratch.ensure_capacity(self);
        self.build_base_context(committed_history, scratch);

        let mut prepared: Vec<Option<PreparedSeq>> = Vec::with_capacity(n);
        let mut order: Vec<usize> = Vec::with_capacity(n);

        for (i, cand) in candidates.iter().enumerate() {
            scratch.cand_tokens_tmp.clear();
            self.tokenize_text_with_buf(
                cand.as_ref(),
                &mut scratch.norm_buf,
                &mut scratch.cand_tokens_tmp,
            );
            if scratch.cand_tokens_tmp.is_empty() {
                prepared.push(None);
            } else {
                let prep = self.prepare_sequence(
                    &scratch.base_ctx,
                    &scratch.cand_tokens_tmp,
                    include_eos,
                );
                prepared.push(Some(prep));
                order.push(i);
            }
        }

        if order.is_empty() {
            return Some(results);
        }

        // Sort candidates prioritizing longest LCP with cross-keystroke `kv_root_tokens`,
        // then lexicographically to maximize intra-batch prefix-tree node sharing.
        order.sort_by(|&a, &b| {
            let ta = &prepared[a].as_ref().unwrap().tokens;
            let tb = &prepared[b].as_ref().unwrap().tokens;
            let la = common_prefix_len(&scratch.kv_root_tokens, &ta[..ta.len() - 1]);
            let lb = common_prefix_len(&scratch.kv_root_tokens, &tb[..tb.len() - 1]);
            lb.cmp(&la).then_with(|| ta.cmp(tb))
        });

        let exact_from_pos: usize = match exact_mode {
            ExactZMode::Disabled => usize::MAX,
            ExactZMode::AllPositions => 0,
        };

        let scale_bos_first = scratch.hist_tokens.is_empty()
            && (self.bos_first_tok_scale - 1.0).abs() > 1e-6;
        let bos_scale = f64::from(self.bos_first_tok_scale);

        // Build deduplicated prefix tree over lexicographically sorted candidate sequences.
        scratch.tree_tokens.clear();
        scratch.tree_pos.clear();
        scratch.tree_parent.clear();
        scratch.seq_node_ids.clear();
        scratch.seq_node_offsets.clear();
        scratch.seq_node_offsets.resize(n, (0, 0));

        let mut active_tokens = [0u16; 512];
        let mut active_nodes = [0usize; 512];
        let mut active_len = 0usize;

        for &idx in &order {
            let prep = prepared[idx].as_ref().unwrap();
            let seq = &prep.tokens;
            let needed_states = seq.len() - 1;
            let lcp = common_prefix_len(&active_tokens[..active_len], &seq[..needed_states]);
            for p in lcp..needed_states {
                let nid = scratch.tree_tokens.len();
                scratch.tree_tokens.push(seq[p]);
                scratch.tree_pos.push(p);
                scratch
                    .tree_parent
                    .push(if p == 0 { usize::MAX } else { active_nodes[p - 1] });
                active_tokens[p] = seq[p];
                active_nodes[p] = nid;
            }
            active_len = needed_states;
            let off = scratch.seq_node_ids.len();
            scratch
                .seq_node_ids
                .extend_from_slice(&active_nodes[..needed_states]);
            scratch.seq_node_offsets[idx] = (off, needed_states);
        }

        let m_nodes = scratch.tree_tokens.len();
        let save_len = prepared[order[0]].as_ref().unwrap().tokens.len() - 1;
        let reuse_nodes = common_prefix_len(&scratch.kv_root_tokens, &scratch.tree_tokens[..save_len]);
        scratch.kv_root_tokens.truncate(reuse_nodes);
        self.forward_prefix_tree(m_nodes, reuse_nodes, save_len, scratch, cancel)?;

        if exact_mode == ExactZMode::AllPositions {
            scratch.scored_nids.clear();
            if scratch.scored_nid_mark.len() < m_nodes {
                scratch.scored_nid_mark.resize(m_nodes, 0);
            }
            scratch.scored_nid_mark[..m_nodes].fill(0);
            for &idx in &order {
                let prep = prepared[idx].as_ref().unwrap();
                let score_start = prep.ctx_len - 1;
                let (node_off, needed_states) = scratch.seq_node_offsets[idx];
                for p in score_start..needed_states {
                    let nid = scratch.seq_node_ids[node_off + p];
                    if nid < reuse_nodes && scratch.kv_root_exact_z[nid].is_finite() {
                        scratch.tree_log_z[nid] = scratch.kv_root_exact_z[nid];
                        scratch.scored_nid_mark[nid] = 1;
                    } else if scratch.scored_nid_mark[nid] == 0 {
                        scratch.scored_nid_mark[nid] = 1;
                        scratch.scored_nids.push(nid);
                    }
                }
            }
            self.compute_batched_exact_log_z(scratch, cancel)?;
            for &nid in &scratch.scored_nids {
                if nid < save_len {
                    scratch.kv_root_exact_z[nid] = scratch.tree_log_z[nid];
                }
            }
        }

        let d_model = self.d_model;
        for idx in order {
            if cancel.is_some_and(|c| c.is_cancelled()) {
                return None;
            }
            let prep = prepared[idx].as_ref().unwrap();
            let seq = &prep.tokens;
            let score_start = prep.ctx_len - 1;
            let (node_off, needed_states) = scratch.seq_node_offsets[idx];

            let mut cand_ll = 0.0f64;
            let mut eos_lp = 0.0f64;
            for p in score_start..needed_states {
                let nid = scratch.seq_node_ids[node_off + p];
                let next_tok = seq[p + 1];
                let h_final = &scratch.tree_hf[nid * d_model..(nid + 1) * d_model];
                let z_slot = &mut scratch.tree_log_z[nid];
                let lp = self.step_ln_prob_with_cached_z(
                    h_final,
                    next_tok,
                    z_slot,
                    p >= exact_from_pos,
                );
                let is_eos_step = include_eos && p + 1 == needed_states;
                if scale_bos_first && p == score_start && !is_eos_step {
                    cand_ll += lp * bos_scale;
                } else {
                    cand_ll += lp;
                }
                if is_eos_step {
                    eos_lp = lp;
                }
            }
            results[idx] = (cand_ll, eos_lp);
        }

        Some(results)
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    pub(crate) struct SyntheticConfig {
        pub d_model: usize,
        pub n_layers: usize,
        pub n_heads: usize,
        pub n_kv_heads: usize,
        pub d_ff: usize,
        pub max_seq_len: usize,
        pub top_k_rerank: usize,
        pub alpha_3g: f32,
        pub eos_w_3g: f32,
        pub gate_tau_3g: f32,
        pub alpha_5g: f32,
        pub eos_w_5g: f32,
        pub gate_tau_5g: f32,
        pub alpha_5g_2code: f32,
        pub eos_w_5g_2code: f32,
        pub gate_tau_5g_2code: f32,
    }

    impl Default for SyntheticConfig {
        fn default() -> Self {
            Self {
                d_model: 16,
                n_layers: 2,
                n_heads: 4,
                n_kv_heads: 2,
                d_ff: 24,
                max_seq_len: 32,
                top_k_rerank: 8,
                alpha_3g: 0.35,
                eos_w_3g: 0.15,
                gate_tau_3g: 3.0,
                alpha_5g: 0.25,
                eos_w_5g: 0.10,
                gate_tau_5g: 2.0,
                alpha_5g_2code: 0.0,
                eos_w_5g_2code: 0.0,
                gate_tau_5g_2code: 0.0,
            }
        }
    }

    fn push_align4(buf: &mut Vec<u8>) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn push_f32_vec(buf: &mut Vec<u8>, vals: &[f32]) {
        push_align4(buf);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_qlinear(buf: &mut Vec<u8>, scales: &[f32], weights_i8: &[i8]) {
        push_f32_vec(buf, scales);
        for &w in weights_i8 {
            buf.push(w as u8);
        }
    }

    fn det_i8(seed: &mut u64, rows: usize, cols: usize) -> Vec<i8> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((*seed >> 56) as i8).clamp(-60, 60);
            out.push(v);
        }
        out
    }

    fn det_scales(seed: &mut u64, rows: usize, scale_mag: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows);
        for _ in 0..rows {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let frac = ((*seed >> 40) as f32) / ((1u64 << 24) as f32);
            out.push((0.5 + frac) * scale_mag);
        }
        out
    }

    /// Build a valid multi-layer `TGRNN01` binary in memory with deterministic weights
    /// and optional per-token `lm_bias` overrides (indexed by vocab ID) for controlled tests.
    pub(crate) fn build_synthetic_tgrnn01(
        cfg: &SyntheticConfig,
        extra_chars: &[char],
        lm_bias_overrides: &[(usize, f32)],
        zero_body: bool,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_SIZE];
        let vocab_size = SPECIAL_TOKENS.len() + extra_chars.len();

        // 1. Vocab section
        let vocab_offset = buf.len() as u64;
        for &tok in &SPECIAL_TOKENS {
            let b = tok.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        for &ch in extra_chars {
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;

        // 2. Weights section (align to 4 bytes)
        push_align4(&mut buf);
        let weights_offset = buf.len() as u64;

        let mut seed = 0x1234_5678_9abc_def0u64;
        let head_dim = cfg.d_model / cfg.n_heads;
        let kv_dim = cfg.n_kv_heads * head_dim;

        if zero_body {
            push_qlinear(&mut buf, &vec![0.0; vocab_size], &vec![0i8; vocab_size * cfg.d_model]);
            for _ in 0..cfg.n_layers {
                push_f32_vec(&mut buf, &vec![1.0; cfg.d_model]); // attn_norm_w
                push_qlinear(&mut buf, &vec![0.0; cfg.d_model], &vec![0i8; cfg.d_model * cfg.d_model]); // w_q
                push_qlinear(&mut buf, &vec![0.0; kv_dim], &vec![0i8; kv_dim * cfg.d_model]); // w_k
                push_qlinear(&mut buf, &vec![0.0; kv_dim], &vec![0i8; kv_dim * cfg.d_model]); // w_v
                push_qlinear(&mut buf, &vec![0.0; cfg.d_model], &vec![0i8; cfg.d_model * cfg.d_model]); // w_o
                push_f32_vec(&mut buf, &vec![1.0; cfg.d_model]); // ffn_norm_w
                push_qlinear(&mut buf, &vec![0.0; cfg.d_ff], &vec![0i8; cfg.d_ff * cfg.d_model]); // w_gate
                push_qlinear(&mut buf, &vec![0.0; cfg.d_ff], &vec![0i8; cfg.d_ff * cfg.d_model]); // w_up
                push_qlinear(&mut buf, &vec![0.0; cfg.d_model], &vec![0i8; cfg.d_model * cfg.d_ff]); // w_down
            }
            push_f32_vec(&mut buf, &vec![1.0; cfg.d_model]); // final_norm_w
            push_qlinear(&mut buf, &vec![0.0; vocab_size], &vec![0i8; vocab_size * cfg.d_model]); // lm_head
        } else {
            push_qlinear(
                &mut buf,
                &det_scales(&mut seed, vocab_size, 0.02),
                &det_i8(&mut seed, vocab_size, cfg.d_model),
            );
            for _ in 0..cfg.n_layers {
                push_f32_vec(&mut buf, &vec![1.0; cfg.d_model]);
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, cfg.d_model, 0.015),
                    &det_i8(&mut seed, cfg.d_model, cfg.d_model),
                );
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, kv_dim, 0.015),
                    &det_i8(&mut seed, kv_dim, cfg.d_model),
                );
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, kv_dim, 0.015),
                    &det_i8(&mut seed, kv_dim, cfg.d_model),
                );
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, cfg.d_model, 0.015),
                    &det_i8(&mut seed, cfg.d_model, cfg.d_model),
                );
                push_f32_vec(&mut buf, &vec![1.0; cfg.d_model]);
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, cfg.d_ff, 0.015),
                    &det_i8(&mut seed, cfg.d_ff, cfg.d_model),
                );
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, cfg.d_ff, 0.015),
                    &det_i8(&mut seed, cfg.d_ff, cfg.d_model),
                );
                push_qlinear(
                    &mut buf,
                    &det_scales(&mut seed, cfg.d_model, 0.015),
                    &det_i8(&mut seed, cfg.d_model, cfg.d_ff),
                );
            }
            push_f32_vec(&mut buf, &vec![1.0; cfg.d_model]);
            push_qlinear(
                &mut buf,
                &det_scales(&mut seed, vocab_size, 0.02),
                &det_i8(&mut seed, vocab_size, cfg.d_model),
            );
        }

        let mut lm_bias = vec![-2.0f32; vocab_size];
        for &(id, val) in lm_bias_overrides {
            if id < vocab_size {
                lm_bias[id] = val;
            }
        }
        push_f32_vec(&mut buf, &lm_bias);
        let snlm_w_z = if zero_body {
            vec![0.0f32; cfg.d_model]
        } else {
            det_scales(&mut seed, cfg.d_model, 0.05)
        };
        push_f32_vec(&mut buf, &snlm_w_z);
        push_f32_vec(&mut buf, &[0.25f32]); // snlm_b_z

        let weights_bytes = (buf.len() as u64) - weights_offset;
        let total_file_bytes = buf.len() as u64;

        // 3. Fill 256-byte header
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_file_bytes.to_le_bytes());
        buf[24..28].copy_from_slice(&(vocab_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(cfg.d_model as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(cfg.n_layers as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(cfg.n_heads as u32).to_le_bytes());
        buf[40..44].copy_from_slice(&(cfg.n_kv_heads as u32).to_le_bytes());
        buf[44..48].copy_from_slice(&(cfg.d_ff as u32).to_le_bytes());
        buf[48..52].copy_from_slice(&(cfg.max_seq_len as u32).to_le_bytes());
        buf[52..56].copy_from_slice(&10_000.0f32.to_le_bytes());
        buf[56..60].copy_from_slice(&1e-5f32.to_le_bytes());
        buf[60..64].copy_from_slice(&(cfg.top_k_rerank as u32).to_le_bytes());
        buf[64..68].copy_from_slice(&cfg.alpha_3g.to_le_bytes());
        buf[68..72].copy_from_slice(&cfg.eos_w_3g.to_le_bytes());
        buf[72..76].copy_from_slice(&cfg.gate_tau_3g.to_le_bytes());
        buf[76..80].copy_from_slice(&cfg.alpha_5g.to_le_bytes());
        buf[80..84].copy_from_slice(&cfg.eos_w_5g.to_le_bytes());
        buf[84..88].copy_from_slice(&cfg.gate_tau_5g.to_le_bytes());
        buf[88..96].copy_from_slice(&vocab_offset.to_le_bytes());
        buf[96..104].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[104..112].copy_from_slice(&weights_offset.to_le_bytes());
        buf[112..120].copy_from_slice(&weights_bytes.to_le_bytes());
        buf[120..124].copy_from_slice(&cfg.alpha_5g_2code.to_le_bytes());
        buf[124..128].copy_from_slice(&cfg.eos_w_5g_2code.to_le_bytes());
        buf[128..132].copy_from_slice(&cfg.gate_tau_5g_2code.to_le_bytes());

        buf
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
    use super::*;

    #[test]
    fn test_header_validation_and_corrupt_rejection() {
        let cfg = SyntheticConfig::default();
        let valid = build_synthetic_tgrnn01(&cfg, &['上', '的', '个', '我', '们'], &[], false);
        let nn = TinyTransformerLm::from_bytes(valid.clone()).expect("valid TGRNN01 must load");
        assert_eq!(nn.vocab_size, 11);
        assert_eq!(nn.d_model, 16);
        assert_eq!(nn.n_layers, 2);
        assert_eq!(nn.head_dim, 4);
        assert_eq!(nn.top_k_rerank(), 8);

        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(TinyTransformerLm::from_bytes(bad_magic).is_err());

        // Bad version
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_ver).is_err());

        // File size mismatch
        let mut truncated = valid.clone();
        truncated.pop();
        assert!(TinyTransformerLm::from_bytes(truncated).is_err());

        // Odd head_dim (d_model=12, n_heads=4 -> head_dim=3)
        let mut odd_hd = valid.clone();
        odd_hd[28..32].copy_from_slice(&12u32.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(odd_hd).is_err());

        // Invalid n_kv_heads (n_heads=4, n_kv_heads=3)
        let mut bad_gqa = valid.clone();
        bad_gqa[40..44].copy_from_slice(&3u32.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_gqa).is_err());

        // NaN rope_theta
        let mut nan_rope = valid.clone();
        nan_rope[52..56].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(nan_rope).is_err());

        // Weights bounds overflow
        let mut bad_woff = valid.clone();
        bad_woff[104..112].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_woff).is_err());

        // Special token mismatch
        let mut bad_spec = valid.clone();
        let voff = rd_u64(&bad_spec, 88) as usize;
        bad_spec[voff + 2] = b'X';
        assert!(TinyTransformerLm::from_bytes(bad_spec).is_err());
    }

    #[test]
    fn test_tokenization_contract() {
        let cfg = SyntheticConfig::default();
        let bytes = build_synthetic_tgrnn01(
            &cfg,
            &['上', '的', '个', '点', '\u{20000}'],
            &[],
            true,
        );
        let nn = TinyTransformerLm::from_bytes(bytes).expect("load");

        // Exact spec example: "GitHub 上的 42 个 PR" -> ["<en>", "上", "的", "<num>", "个", "<en>"]
        let mut toks = Vec::new();
        nn.tokenize_text("GitHub 上的 42 个 PR", &mut toks);
        assert_eq!(
            toks,
            vec![
                EN_ID,
                nn.cp_to_id('上' as u32),
                nn.cp_to_id('的' as u32),
                NUM_ID,
                nn.cp_to_id('个' as u32),
                EN_ID,
            ]
        );

        // Decimals, trailing dot, identifiers with _.-, fullwidth space, supplementary char & OOV
        toks.clear();
        nn.tokenize_text("v1.2-rc_3\u{3000}3.14 42. \u{20000}好", &mut toks);
        assert_eq!(
            toks,
            vec![
                EN_ID,                       // v1.2-rc_3
                NUM_ID,                      // 3.14
                NUM_ID,                      // 42
                UNK_ID,                      // '.' (not in vocab)
                nn.cp_to_id(0x20000),        // supplementary plane char
                UNK_ID,                      // '好' (OOV -> UNK)
            ]
        );
    }

    #[test]
    fn test_hand_verified_single_layer_numerical_forward() {
        // Construct a tiny 1-layer model with d_model=4, n_heads=2, n_kv_heads=1, head_dim=2, d_ff=4
        // where weights are hand-specified and compare exact output against analytical math.
        let d_model = 4usize;
        let n_layers = 1usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 2usize;
        let kv_dim = n_kv_heads * head_dim; // 2
        let d_ff = 4usize;
        let max_seq_len = 8usize;
        let extra = ['甲', '乙'];
        let vocab_size = SPECIAL_TOKENS.len() + extra.len(); // 8

        let mut buf = vec![0u8; HEADER_SIZE];
        let vocab_offset = buf.len() as u64;
        for &t in &SPECIAL_TOKENS {
            let b = t.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        for &ch in &extra {
            let mut tmp = [0u8; 4];
            let b = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let weights_offset = buf.len() as u64;

        let push_f32 = |b: &mut Vec<u8>, v: &[f32]| {
            while b.len() % 4 != 0 {
                b.push(0);
            }
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };
        let push_ql = |b: &mut Vec<u8>, scales: &[f32], w: &[i8]| {
            push_f32(b, scales);
            for &x in w {
                b.push(x as u8);
            }
        };

        // tok_emb: BOS (id=2) = [1, 0, -1, 0], 甲 (id=6) = [0, 2, 0, 2], others 0
        let mut emb_scales = vec![0.0f32; vocab_size];
        let mut emb_w = vec![0i8; vocab_size * d_model];
        emb_scales[BOS_ID as usize] = 1.0;
        emb_w[BOS_ID as usize * d_model..BOS_ID as usize * d_model + 4]
            .copy_from_slice(&[1, 0, -1, 0]);
        emb_scales[6] = 1.0;
        emb_w[6 * d_model..6 * d_model + 4].copy_from_slice(&[0, 2, 0, 2]);
        push_ql(&mut buf, &emb_scales, &emb_w);

        // Layer 0:
        // attn_norm_w = [1, 1, 1, 1]
        push_f32(&mut buf, &[1.0; 4]);
        // w_q = I_4 (scale=1)
        let eye4: [i8; 16] = [
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        ];
        push_ql(&mut buf, &[1.0; 4], &eye4);
        // w_k (2x4): rows [1,0,0,0], [0,1,0,0]
        push_ql(&mut buf, &[1.0; 2], &[1, 0, 0, 0, 0, 1, 0, 0]);
        // w_v (2x4): rows [0,0,1,0], [0,0,0,1]
        push_ql(&mut buf, &[1.0; 2], &[0, 0, 1, 0, 0, 0, 0, 1]);
        // w_o = 0.5 * I_4
        push_ql(&mut buf, &[0.5; 4], &eye4);
        // ffn_norm_w = [1, 1, 1, 1]
        push_f32(&mut buf, &[1.0; 4]);
        // w_gate = 0, w_up = 0, w_down = 0 (isolate attention + RoPE + RMSNorm + SNLM)
        push_ql(&mut buf, &[0.0; 4], &[0; 16]);
        push_ql(&mut buf, &[0.0; 4], &[0; 16]);
        push_ql(&mut buf, &[0.0; 4], &[0; 16]);

        // final_norm_w = [1, 1, 1, 1]
        push_f32(&mut buf, &[1.0; 4]);
        // lm_head: row 6 ('甲') = [2, 1, -1, 0] with scale 0.5; row 3 (EOS) = [1, 0, 1, 0] with scale 0.5
        let mut lm_scales = vec![0.0f32; vocab_size];
        let mut lm_w = vec![0i8; vocab_size * d_model];
        lm_scales[6] = 0.5;
        lm_w[6 * d_model..6 * d_model + 4].copy_from_slice(&[2, 1, -1, 0]);
        lm_scales[EOS_ID as usize] = 0.5;
        lm_w[EOS_ID as usize * d_model..EOS_ID as usize * d_model + 4]
            .copy_from_slice(&[1, 0, 1, 0]);
        push_ql(&mut buf, &lm_scales, &lm_w);

        let mut lm_bias = vec![0.0f32; vocab_size];
        lm_bias[6] = 0.75;
        lm_bias[EOS_ID as usize] = -0.25;
        push_f32(&mut buf, &lm_bias);
        push_f32(&mut buf, &[0.25, 0.0, 0.25, 0.0]); // snlm_w_z
        push_f32(&mut buf, &[1.5]); // snlm_b_z

        let weights_bytes = (buf.len() as u64) - weights_offset;
        let total = buf.len() as u64;
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total.to_le_bytes());
        buf[24..28].copy_from_slice(&(vocab_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(d_model as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(n_layers as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(n_heads as u32).to_le_bytes());
        buf[40..44].copy_from_slice(&(n_kv_heads as u32).to_le_bytes());
        buf[44..48].copy_from_slice(&(d_ff as u32).to_le_bytes());
        buf[48..52].copy_from_slice(&(max_seq_len as u32).to_le_bytes());
        buf[52..56].copy_from_slice(&10_000.0f32.to_le_bytes());
        buf[56..60].copy_from_slice(&1e-5f32.to_le_bytes());
        buf[60..64].copy_from_slice(&8u32.to_le_bytes());
        buf[64..68].copy_from_slice(&0.5f32.to_le_bytes());
        buf[68..72].copy_from_slice(&0.1f32.to_le_bytes());
        buf[72..76].copy_from_slice(&3.0f32.to_le_bytes());
        buf[76..80].copy_from_slice(&0.5f32.to_le_bytes());
        buf[80..84].copy_from_slice(&0.1f32.to_le_bytes());
        buf[84..88].copy_from_slice(&3.0f32.to_le_bytes());
        buf[88..96].copy_from_slice(&vocab_offset.to_le_bytes());
        buf[96..104].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[104..112].copy_from_slice(&weights_offset.to_le_bytes());
        buf[112..120].copy_from_slice(&weights_bytes.to_le_bytes());

        let nn = TinyTransformerLm::from_bytes(buf).expect("handcrafted model should load");

        // Analytical calculation at pos=0 (token = BOS, predicting '甲' id=6):
        // x0 = [1, 0, -1, 0]
        // mean(x0^2) = 2/4 = 0.5 -> inv_rms = 1/sqrt(0.5 + 1e-5)
        let inv_rms0 = 1.0f32 / (0.5f32 + 1e-5f32).sqrt();
        // h_norm0 = [inv_rms0, 0, -inv_rms0, 0]
        // At pos=0: only t=0 in causal attention -> softmax weight = 1.0, v0 = [-inv_rms0, 0]
        // Both query heads attend to kv head 0 -> attn_out = [-inv_rms0, 0, -inv_rms0, 0]
        // x1 = x0 + 0.5 * attn_out = [1 - 0.5*inv_rms0, 0, -1 - 0.5*inv_rms0, 0]
        let x1 = [1.0 - 0.5 * inv_rms0, 0.0, -1.0 - 0.5 * inv_rms0, 0.0];
        let sq1 = x1[0] * x1[0] + x1[2] * x1[2];
        let inv_rms_f = 1.0f32 / (sq1 / 4.0 + 1e-5f32).sqrt();
        let hf = [x1[0] * inv_rms_f, 0.0, x1[2] * inv_rms_f, 0.0];
        let expected_logit = (2.0 * hf[0] - 1.0 * hf[2]) * 0.5 + 0.75;
        let expected_logz = 0.25 * hf[0] + 0.25 * hf[2] + 1.5;
        let expected_lp0 = f64::from(expected_logit - expected_logz);

        let (cand_ll_no_eos, eos_lp_no_eos) = nn.score_candidate("", "甲", false);
        assert_eq!(eos_lp_no_eos, 0.0);
        assert!(
            (cand_ll_no_eos - expected_lp0).abs() < 1e-5,
            "expected {expected_lp0}, got {cand_ll_no_eos}"
        );

        let (cand_ll_with_eos, eos_lp) = nn.score_candidate("", "甲", true);
        assert!(eos_lp.is_finite());
        assert!(
            ((cand_ll_with_eos - eos_lp) - expected_lp0).abs() < 1e-5,
            "prefix token log-prob should match regardless of EOS"
        );
        let _ = kv_dim;
    }

    #[test]
    fn test_lcp_shared_prefix_kv_cache_bit_exact_parity() {
        let cfg = SyntheticConfig {
            d_model: 16,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 24,
            max_seq_len: 32,
            ..SyntheticConfig::default()
        };
        let chars = ['我', '们', '在', '写', '代', '码', '测', '试', '项', '目', '的', '人'];
        let bytes = build_synthetic_tgrnn01(&cfg, &chars, &[], false);
        let nn = TinyTransformerLm::from_bytes(bytes).expect("load");

        // 6 candidates sharing various partial prefixes (including strict prefix + identical + EN/NUM)
        let cands_shuffled = vec![
            "我们在写代码测试",
            "我们在写项目",
            "我们在写代码",
            "我在写 Rust 代码",
            "我们在写代码测试", // exact duplicate
            "我们写测试 42",
        ];
        let mut cands_sorted = cands_shuffled.clone();
        cands_sorted.sort();

        for history in ["", "的人", "我们在写代码测试项目的我们写代码测试项目"] {
            for include_eos in [true, false] {
                let batch_shuffled =
                    nn.score_candidates_shared_prefix(history, &cands_shuffled, include_eos);
                let batch_sorted =
                    nn.score_candidates_shared_prefix(history, &cands_sorted, include_eos);

                for (i, &cand) in cands_shuffled.iter().enumerate() {
                    let solo = nn.score_candidate(history, cand, include_eos);
                    assert_eq!(
                        batch_shuffled[i].0.to_bits(),
                        solo.0.to_bits(),
                        "cand_ll mismatch (shuffled) for '{cand}' hist='{history}' eos={include_eos}"
                    );
                    assert_eq!(
                        batch_shuffled[i].1.to_bits(),
                        solo.1.to_bits(),
                        "eos_lp mismatch (shuffled) for '{cand}' hist='{history}' eos={include_eos}"
                    );
                }

                for (i, &cand) in cands_sorted.iter().enumerate() {
                    let solo = nn.score_candidate(history, cand, include_eos);
                    assert_eq!(
                        batch_sorted[i].0.to_bits(),
                        solo.0.to_bits(),
                        "cand_ll mismatch (sorted) for '{cand}' hist='{history}' eos={include_eos}"
                    );
                    assert_eq!(
                        batch_sorted[i].1.to_bits(),
                        solo.1.to_bits(),
                        "eos_lp mismatch (sorted) for '{cand}' hist='{history}' eos={include_eos}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_max_seq_len_truncation_and_empty_candidate_safety() {
        let cfg = SyntheticConfig {
            max_seq_len: 8,
            ..SyntheticConfig::default()
        };
        let chars = ['一', '二', '三', '四', '五', '六', '七', '八', '九', '十'];
        let bytes = build_synthetic_tgrnn01(&cfg, &chars, &[], false);
        let nn = TinyTransformerLm::from_bytes(bytes).expect("load");

        // Empty / whitespace-only candidates return (0.0, 0.0)
        assert_eq!(nn.score_candidate("一二", "", true), (0.0, 0.0));
        assert_eq!(nn.score_candidate("一二", "   \u{3000}\t", true), (0.0, 0.0));

        // Long history + long candidate exceeding max_seq_len=8 never panics and matches solo bit-for-bit
        let long_hist = "一二三四五六七八九十一二三四五六七八";
        let batch_cands = vec!["", "一二三四五六七八九十", "一二三四五六七八九", "一二三"];
        let batch = nn.score_candidates_shared_prefix(long_hist, &batch_cands, true);
        assert_eq!(batch[0], (0.0, 0.0));
        for (i, &c) in batch_cands.iter().enumerate() {
            let solo = nn.score_candidate(long_hist, c, true);
            assert!(solo.0.is_finite() && solo.1.is_finite());
            assert_eq!(batch[i].0.to_bits(), solo.0.to_bits());
            assert_eq!(batch[i].1.to_bits(), solo.1.to_bits());
        }
    }

    #[test]
    fn test_5g_2code_header_fallback_and_active_override() {
        // 1. Legacy header with bytes 120..132 == 0.0 falls back to 5g params on (has_fivegram=true, is_2code_cruise=true).
        let cfg_legacy = SyntheticConfig {
            alpha_3g: 0.35,
            eos_w_3g: 0.15,
            gate_tau_3g: 3.0,
            alpha_5g: 0.25,
            eos_w_5g: 0.10,
            gate_tau_5g: 2.0,
            alpha_5g_2code: 0.0,
            eos_w_5g_2code: 0.0,
            gate_tau_5g_2code: 0.0,
            ..SyntheticConfig::default()
        };
        let nn_legacy = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &cfg_legacy,
            &['我', '们'],
            &[],
            true,
        ))
        .expect("legacy header should load");
        assert_eq!(nn_legacy.active_params(false, false), (0.35, 0.15, 3.0));
        assert_eq!(nn_legacy.active_params(false, true), (0.35, 0.15, 3.0));
        assert_eq!(nn_legacy.active_params(true, false), (0.25, 0.10, 2.0));
        assert_eq!(nn_legacy.active_params(true, true), (0.25, 0.10, 2.0));

        // 2. Populated 120..132 bytes activate dedicated 5g_2code calibration and still honor override_params.
        let cfg_2code = SyntheticConfig {
            alpha_5g: 0.25,
            eos_w_5g: 0.10,
            gate_tau_5g: 2.0,
            alpha_5g_2code: 0.42,
            eos_w_5g_2code: 0.12,
            gate_tau_5g_2code: 4.5,
            ..SyntheticConfig::default()
        };
        let mut nn_2code = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &cfg_2code,
            &['我', '们'],
            &[],
            true,
        ))
        .expect("5g_2code header should load");
        assert_eq!(nn_2code.active_params(true, false), (0.25, 0.10, 2.0));
        assert_eq!(nn_2code.active_params(true, true), (0.42, 0.12, 4.5));

        nn_2code.override_params(Some(0.60), None, Some(6.0));
        assert_eq!(nn_2code.active_params(true, false), (0.60, 0.10, 6.0));
        assert_eq!(nn_2code.active_params(true, true), (0.60, 0.12, 6.0));
        assert_eq!(nn_2code.active_params(false, false), (0.60, 0.15, 6.0));

        // 3. Non-finite f32 in bytes 120..132 is rejected cleanly.
        let mut bad_nan = build_synthetic_tgrnn01(&cfg_2code, &['我', '们'], &[], true);
        bad_nan[120..124].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_nan).is_err());
    }

    #[test]
    fn test_exact_log_z_normalized_probs_and_lcp_parity() {
        let cfg = SyntheticConfig {
            d_model: 16,
            n_layers: 2,
            ..SyntheticConfig::default()
        };
        let chars = ['我', '们', '今', '天'];
        let bytes = build_synthetic_tgrnn01(&cfg, &chars, &[(6, 3.0), (7, 1.5)], false);
        let mut nn = TinyTransformerLm::from_bytes(bytes).expect("load");
        nn.set_exact_log_z(true);
        assert!(nn.exact_log_z());

        // Single-token probability distribution over the entire vocab sums to 1.0.
        let mut scratch = NeuralScratch::new();
        scratch.ensure_capacity(&nn);
        nn.forward_step(BOS_ID, 0, &mut scratch);
        let mut z_slot = f32::NAN;
        let h0 = &scratch.h_final_cache[..nn.d_model];
        let mut prob_sum = 0.0f64;
        for tok in 0..(nn.vocab_size as u16) {
            let lp = nn.step_ln_prob_with_cached_z(h0, tok, &mut z_slot, nn.exact_log_z());
            prob_sum += lp.exp();
        }
        assert!(
            (prob_sum - 1.0).abs() < 1e-5,
            "exact_log_z probabilities must sum to 1.0, got {prob_sum}"
        );

        // LCP shared-prefix batch scoring matches standalone scoring bit-for-bit under exact_log_z.
        let cands = ["我们今天", "我们今", "我今", "今天"];
        let batch = nn.score_candidates_shared_prefix("我", &cands, true);
        for (i, &c) in cands.iter().enumerate() {
            let solo = nn.score_candidate("我", c, true);
            assert_eq!(batch[i].0.to_bits(), solo.0.to_bits());
            assert_eq!(batch[i].1.to_bits(), solo.1.to_bits());
        }
    }

    #[test]
    fn test_fusion_params_defaults_header_overrides_and_contains_unk_cjk() {
        // 1. Tiny synthetic fixture (d_model=16 < 64) defaults all extended fusion fields to 0.0.
        let cfg_tiny = SyntheticConfig::default();
        let mut nn_tiny = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &cfg_tiny,
            &['我', '们', '\u{20000}'],
            &[],
            true,
        ))
        .expect("tiny synthetic model should load");
        assert_eq!(
            nn_tiny.active_fusion_params(false, false),
            NeuralFusionParams {
                alpha: 0.35,
                lambda_s1: 0.0,
                char_gamma: 0.0,
                eos_w: 0.15,
                gate_tau: 3.0,
                backoff_gate_boost: 0.0,
            }
        );
        assert_eq!(
            nn_tiny.active_fusion_params(true, false),
            NeuralFusionParams {
                alpha: 0.25,
                lambda_s1: 0.0,
                char_gamma: 0.0,
                eos_w: 0.10,
                gate_tau: 2.0,
                backoff_gate_boost: 0.0,
            }
        );
        assert_eq!(
            nn_tiny.active_fusion_params(true, true),
            NeuralFusionParams {
                alpha: 0.25,
                lambda_s1: 0.0,
                char_gamma: 0.0,
                eos_w: 0.10,
                gate_tau: 2.0,
                backoff_gate_boost: 0.0,
            }
        );

        // override_fusion_params clamps lambda_s1 to [0.0, 1.0] and updates all 3 regimes.
        nn_tiny.override_fusion_params(Some(1.4), Some(0.09), Some(1.25));
        for (has_5g, cruise) in [(false, false), (true, false), (true, true)] {
            let fp = nn_tiny.active_fusion_params(has_5g, cruise);
            assert_eq!(fp.lambda_s1, 1.0);
            assert_eq!(fp.char_gamma, 0.09);
            assert_eq!(fp.backoff_gate_boost, 1.25);
        }
        nn_tiny.override_fusion_params(Some(-0.2), None, None);
        assert_eq!(nn_tiny.active_fusion_params(true, false).lambda_s1, 0.0);

        // 2. Production-sized fixture (n_layers >= 2 && d_model >= 64) with zeroed 132..168 gets calibrated defaults.
        let cfg_prod = SyntheticConfig {
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            ..SyntheticConfig::default()
        };
        let bytes_prod = build_synthetic_tgrnn01(&cfg_prod, &['我', '们'], &[], true);
        let nn_prod = TinyTransformerLm::from_bytes(bytes_prod.clone()).expect("prod fixture load");
        assert_eq!(
            nn_prod.active_fusion_params(false, false),
            NeuralFusionParams {
                alpha: 0.35,
                lambda_s1: 0.20,
                char_gamma: 0.04,
                eos_w: 0.15,
                gate_tau: 3.0,
                backoff_gate_boost: 0.00,
            }
        );
        assert_eq!(
            nn_prod.active_fusion_params(true, false),
            NeuralFusionParams {
                alpha: 0.25,
                lambda_s1: 0.15,
                char_gamma: 0.04,
                eos_w: 0.10,
                gate_tau: 2.0,
                backoff_gate_boost: 1.10,
            }
        );
        assert_eq!(
            nn_prod.active_fusion_params(true, true),
            NeuralFusionParams {
                alpha: 0.25,
                lambda_s1: 0.00,
                char_gamma: 0.00,
                eos_w: 0.10,
                gate_tau: 2.0,
                backoff_gate_boost: 0.00,
            }
        );

        // 3. Explicit header bytes 132..168 override defaults; zeroed 5g_2code slot falls back to 5g slot.
        let mut bytes_hdr = bytes_prod.clone();
        bytes_hdr[132..136].copy_from_slice(&0.18f32.to_le_bytes());
        bytes_hdr[136..140].copy_from_slice(&0.04f32.to_le_bytes());
        bytes_hdr[140..144].copy_from_slice(&0.60f32.to_le_bytes());
        bytes_hdr[144..148].copy_from_slice(&0.31f32.to_le_bytes());
        bytes_hdr[148..152].copy_from_slice(&0.07f32.to_le_bytes());
        bytes_hdr[152..156].copy_from_slice(&1.45f32.to_le_bytes());
        let nn_hdr = TinyTransformerLm::from_bytes(bytes_hdr.clone()).expect("hdr load");
        assert_eq!(nn_hdr.active_fusion_params(false, false).lambda_s1, 0.18);
        assert_eq!(nn_hdr.active_fusion_params(true, false).lambda_s1, 0.31);
        assert_eq!(nn_hdr.active_fusion_params(true, true).lambda_s1, 0.31);
        assert_eq!(nn_hdr.active_fusion_params(true, true).backoff_gate_boost, 1.45);

        // Populated 5g_2code slot (bytes 156..168) activates independently.
        bytes_hdr[156..160].copy_from_slice(&0.35f32.to_le_bytes());
        bytes_hdr[160..164].copy_from_slice(&0.11f32.to_le_bytes());
        bytes_hdr[164..168].copy_from_slice(&1.10f32.to_le_bytes());
        let nn_hdr2 = TinyTransformerLm::from_bytes(bytes_hdr).expect("hdr2 load");
        assert_eq!(nn_hdr2.active_fusion_params(true, true).lambda_s1, 0.35);
        assert_eq!(nn_hdr2.active_fusion_params(true, true).char_gamma, 0.11);
        assert_eq!(nn_hdr2.active_fusion_params(true, true).backoff_gate_boost, 1.10);

        // Non-finite float in 132..168 is rejected cleanly.
        let mut bad_nan = bytes_prod;
        bad_nan[144..148].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_nan).is_err());

        // 4. contains_unk_cjk: false for in-vocab CJK (BMP & Ext-B), ASCII, digits, punct; true for unmapped CJK.
        assert!(!nn_tiny.contains_unk_cjk("我们 Rust 42! \u{20000}"));
        assert!(nn_tiny.contains_unk_cjk("我们好"));
        assert!(nn_tiny.contains_unk_cjk("\u{20001}"));
        assert!(!nn_tiny.contains_unk_cjk("hello-world_123"));
    }

    fn build_synthetic_tgrnn02(
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        explicit_head_dim: usize,
        d_ff: usize,
        arch_flags: u32,
        bos_first_tok_scale: f32,
        extra_tokens: &[&[u8]],
        merges: &[(u16, u16, u16)],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_SIZE];

        // Vocab layout for BPE tests:
        // 0..256: all 256 raw single-byte tokens (0x00..=0xFF)
        // 256: <bos>, 257: <eos>
        // 258..: extra_tokens (merged multi-byte CJK / ASCII / subword tokens)
        let bos_id = 256u16;
        let eos_id = 257u16;
        let vocab_size = 258 + extra_tokens.len();

        let vocab_offset = buf.len() as u64;
        for b in 0u16..256u16 {
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.push(b as u8);
        }
        for spec in [b"<|im_start|>".as_slice(), b"<|im_end|>".as_slice()] {
            buf.extend_from_slice(&(spec.len() as u16).to_le_bytes());
            buf.extend_from_slice(spec);
        }
        for tok in extra_tokens {
            buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
            buf.extend_from_slice(tok);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;

        // Merges section
        let (merges_offset, merges_bytes, merges_count) = if !merges.is_empty() {
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            let m_off = buf.len() as u64;
            for &(l, r, m) in merges {
                buf.extend_from_slice(&l.to_le_bytes());
                buf.extend_from_slice(&r.to_le_bytes());
                buf.extend_from_slice(&m.to_le_bytes());
            }
            let m_bytes = (buf.len() as u64) - m_off;
            (m_off, m_bytes, merges.len() as u32)
        } else {
            (0u64, 0u64, 0u32)
        };

        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let weights_offset = buf.len() as u64;

        let head_dim = if explicit_head_dim > 0 {
            explicit_head_dim
        } else {
            d_model / n_heads
        };
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let use_int4 = (arch_flags & FLAG_LAYER_INT4_G64) != 0;
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let no_lm_bias = (arch_flags & FLAG_NO_LM_BIAS) != 0;

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let push_f32_slice = |out: &mut Vec<u8>, vals: &[f32]| {
            while out.len() % 4 != 0 {
                out.push(0);
            }
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_i8_mat = |out: &mut Vec<u8>, s: &mut u64, rows: usize, cols: usize, mag: f32| {
            let mut scales = Vec::with_capacity(rows);
            for _ in 0..rows {
                let frac = ((next_u64(s) >> 40) as f32) / ((1u64 << 24) as f32);
                scales.push((0.5 + frac) * mag);
            }
            push_f32_slice(out, &scales);
            for _ in 0..(rows * cols) {
                let v = ((next_u64(s) >> 56) as i8).clamp(-60, 60);
                out.push(v as u8);
            }
        };
        let push_i4_mat = |out: &mut Vec<u8>, s: &mut u64, rows: usize, cols: usize, mag: f32| {
            let n_groups = cols / 64;
            let mut scales = Vec::with_capacity(rows * n_groups);
            let mut mins = Vec::with_capacity(rows * n_groups);
            for _ in 0..(rows * n_groups) {
                let f1 = ((next_u64(s) >> 40) as f32) / ((1u64 << 24) as f32);
                let f2 = ((next_u64(s) >> 40) as f32) / ((1u64 << 24) as f32);
                scales.push((0.4 + f1) * mag);
                mins.push(-((0.3 + f2) * 7.5 * mag));
            }
            push_f32_slice(out, &scales);
            push_f32_slice(out, &mins);
            for _ in 0..(rows * (cols / 2)) {
                let b = (next_u64(s) >> 56) as u8;
                out.push(b);
            }
        };
        let push_layer_mat =
            |out: &mut Vec<u8>, s: &mut u64, rows: usize, cols: usize, mag: f32| {
                if use_int4 {
                    push_i4_mat(out, s, rows, cols, mag);
                } else {
                    push_i8_mat(out, s, rows, cols, mag);
                }
            };

        // tok_emb (int8)
        push_i8_mat(&mut buf, &mut seed, vocab_size, d_model, 0.02);

        // Layers
        for _ in 0..n_layers {
            push_f32_slice(&mut buf, &vec![1.0f32; d_model]); // attn_norm_w
            push_layer_mat(&mut buf, &mut seed, q_dim, d_model, 0.015); // w_q
            push_layer_mat(&mut buf, &mut seed, kv_dim, d_model, 0.015); // w_k
            push_layer_mat(&mut buf, &mut seed, kv_dim, d_model, 0.015); // w_v
            if has_qk_norm {
                let mut qnw = Vec::with_capacity(head_dim);
                let mut knw = Vec::with_capacity(head_dim);
                for i in 0..head_dim {
                    qnw.push(0.8 + 0.01 * (i as f32));
                    knw.push(1.1 - 0.005 * (i as f32));
                }
                push_f32_slice(&mut buf, &qnw);
                push_f32_slice(&mut buf, &knw);
            }
            push_layer_mat(&mut buf, &mut seed, d_model, q_dim, 0.015); // w_o
            push_f32_slice(&mut buf, &vec![1.0f32; d_model]); // ffn_norm_w
            push_layer_mat(&mut buf, &mut seed, d_ff, d_model, 0.015); // w_gate
            push_layer_mat(&mut buf, &mut seed, d_ff, d_model, 0.015); // w_up
            push_layer_mat(&mut buf, &mut seed, d_model, d_ff, 0.015); // w_down
        }

        // final_norm_w
        push_f32_slice(&mut buf, &vec![1.0f32; d_model]);
        // lm_head (if untied)
        if !tied_lm_head {
            push_i8_mat(&mut buf, &mut seed, vocab_size, d_model, 0.02);
        }
        // lm_bias (if present)
        if !no_lm_bias {
            push_f32_slice(&mut buf, &vec![-0.5f32; vocab_size]);
        }
        // snlm_w_z & snlm_b_z
        let mut snlm_w_z = Vec::with_capacity(d_model);
        for _ in 0..d_model {
            let f = ((next_u64(&mut seed) >> 40) as f32) / ((1u64 << 24) as f32);
            snlm_w_z.push((f - 0.5) * 0.1);
        }
        push_f32_slice(&mut buf, &snlm_w_z);
        push_f32_slice(&mut buf, &[0.3f32]);

        let weights_bytes = (buf.len() as u64) - weights_offset;
        let total_file_bytes = buf.len() as u64;

        buf[0..8].copy_from_slice(MAGIC_V2);
        buf[8..12].copy_from_slice(&VERSION_V2.to_le_bytes());
        buf[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_file_bytes.to_le_bytes());
        buf[24..28].copy_from_slice(&(vocab_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(d_model as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(n_layers as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(n_heads as u32).to_le_bytes());
        buf[40..44].copy_from_slice(&(n_kv_heads as u32).to_le_bytes());
        buf[44..48].copy_from_slice(&(d_ff as u32).to_le_bytes());
        buf[48..52].copy_from_slice(&64u32.to_le_bytes()); // max_seq_len
        buf[52..56].copy_from_slice(&1_000_000.0f32.to_le_bytes()); // Qwen3 rope_theta
        buf[56..60].copy_from_slice(&1e-6f32.to_le_bytes()); // rms_eps
        buf[60..64].copy_from_slice(&8u32.to_le_bytes()); // top_k_rerank
        buf[64..68].copy_from_slice(&0.35f32.to_le_bytes());
        buf[68..72].copy_from_slice(&0.15f32.to_le_bytes());
        buf[72..76].copy_from_slice(&3.0f32.to_le_bytes());
        buf[76..80].copy_from_slice(&0.25f32.to_le_bytes());
        buf[80..84].copy_from_slice(&0.10f32.to_le_bytes());
        buf[84..88].copy_from_slice(&2.0f32.to_le_bytes());
        buf[88..96].copy_from_slice(&vocab_offset.to_le_bytes());
        buf[96..104].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[104..112].copy_from_slice(&weights_offset.to_le_bytes());
        buf[112..120].copy_from_slice(&weights_bytes.to_le_bytes());
        // TGRNN02 extensions (168..204)
        buf[168..172].copy_from_slice(&(explicit_head_dim as u32).to_le_bytes());
        buf[172..176].copy_from_slice(&arch_flags.to_le_bytes());
        buf[176..184].copy_from_slice(&merges_offset.to_le_bytes());
        buf[184..192].copy_from_slice(&merges_bytes.to_le_bytes());
        buf[192..196].copy_from_slice(&merges_count.to_le_bytes());
        buf[196..198].copy_from_slice(&bos_id.to_le_bytes());
        buf[198..200].copy_from_slice(&eos_id.to_le_bytes());
        buf[200..204].copy_from_slice(&bos_first_tok_scale.to_le_bytes());

        buf
    }

    #[test]
    fn test_tgrnn02_normalize_bpe_text_and_bpe_tokenization() {
        let mut norm = String::new();
        normalize_bpe_text("我们在 macOS 上", &mut norm);
        assert_eq!(norm, "我们在macOS上");

        let mut norm2 = String::new();
        normalize_bpe_text("我们在macOS上", &mut norm2);
        assert_eq!(norm, norm2);

        normalize_bpe_text("  git   \t\u{3000} commit  ", &mut norm);
        assert_eq!(norm, "git commit");

        normalize_bpe_text("   \t\r\n\u{3000}  ", &mut norm);
        assert_eq!(norm, "");

        normalize_bpe_text("中 文  foo 123  bar， baz", &mut norm);
        assert_eq!(norm, "中文foo 123 bar，baz");

        // Build BPE merges for '我' (UTF-8: E6 88 91) and '们' (UTF-8: E4 BB AC), and "我们", and "git":
        // Single-byte tokens have ID == byte value (0..256), BOS=256, EOS=257.
        // 258: [0xE6, 0x88] (non-UTF-8 intermediate!)
        // 259: "我" ([0xE6, 0x88, 0x91])
        // 260: [0xE4, 0xBB] (non-UTF-8 intermediate!)
        // 261: "们" ([0xE4, 0xBB, 0xAC])
        // 262: "我们" (259 + 261)
        // 263: "gi" ('g' + 'i')
        // 264: "git" (263 + 't')
        let extra_tokens: [&[u8]; 7] = [
            &[0xE6, 0x88],
            "我".as_bytes(),
            &[0xE4, 0xBB],
            "们".as_bytes(),
            "我们".as_bytes(),
            b"gi",
            b"git",
        ];
        let merges: [(u16, u16, u16); 7] = [
            (0xE6, 0x88, 258),
            (258, 0x91, 259),
            (0xE4, 0xBB, 260),
            (260, 0xAC, 261),
            (259, 261, 262),
            (b'g' as u16, b'i' as u16, 263),
            (263, b't' as u16, 264),
        ];

        let flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS;
        let bytes = build_synthetic_tgrnn02(
            64,
            1,
            2,
            1,
            32,
            64,
            flags,
            0.0,
            &extra_tokens,
            &merges,
        );
        let nn = TinyTransformerLm::from_bytes(bytes).expect("TGRNN02 BPE model should load");
        assert!(nn.is_bpe());
        assert_eq!(nn.bos_id(), 256);
        assert_eq!(nn.eos_id(), 257);
        assert_eq!(nn.bos_first_tok_scale(), 1.0);

        // Multi-byte CJK merges & whitespace equivalence:
        let mut t1 = Vec::new();
        let mut t2 = Vec::new();
        nn.tokenize_text("我们 git commit", &mut t1);
        nn.tokenize_text("我 们   git\tcommit", &mut t2);
        assert_eq!(t1, t2);
        // Expected: "我们"(262), "git"(264), ' '(32), 'c','o','m','m','i','t'
        let mut expected = vec![262u16, 264u16, b' ' as u16];
        expected.extend("commit".bytes().map(u16::from));
        assert_eq!(t1, expected);

        // contains_unk_cjk: false for merged single-char CJK ('我', '们') and ASCII;
        // true for byte-fallback CJK ('上', '的') not present as a single-char token in vocab.
        assert!(!nn.contains_unk_cjk("我们 git commit"));
        assert!(nn.contains_unk_cjk("我们在"));
        assert!(nn.contains_unk_cjk("上"));
    }

    #[test]
    fn test_tgrnn02_full_flags_explicit_head_dim_int4_g64_and_lcp_parity() {
        // Full Qwen3-style TGRNN02 configuration:
        // d_model = 64, n_heads = 2, n_kv_heads = 1, explicit_head_dim = 64 -> q_dim = 128 (!= d_model),
        // d_ff = 128, all 5 flags enabled: BPE + Tied LM head + QK-Norm + Int4G64 + No LM bias.
        let extra_tokens: [&[u8]; 6] = [
            &[0xE6, 0x88],
            "我".as_bytes(),
            &[0xE4, 0xBB],
            "们".as_bytes(),
            "我们".as_bytes(),
            b"macOS",
        ];
        let merges: [(u16, u16, u16); 5] = [
            (0xE6, 0x88, 258),
            (258, 0x91, 259),
            (0xE4, 0xBB, 260),
            (260, 0xAC, 261),
            (259, 261, 262),
        ];
        let all_flags = FLAG_BPE_TOKENIZER
            | FLAG_TIED_LM_HEAD
            | FLAG_QK_NORM
            | FLAG_LAYER_INT4_G64
            | FLAG_NO_LM_BIAS;
        let bytes = build_synthetic_tgrnn02(
            64,
            2,
            2,
            1,
            64, // explicit_head_dim = 64 => q_dim = 128 != d_model (64)
            128,
            all_flags,
            0.0,
            &extra_tokens,
            &merges,
        );
        let mut nn = TinyTransformerLm::from_bytes(bytes.clone()).expect("full TGRNN02 should load");
        assert_eq!(nn.d_model, 64);
        assert_eq!(nn.n_heads, 2);
        assert_eq!(nn.n_kv_heads, 1);
        assert_eq!(nn.head_dim, 64);
        assert!(nn.is_bpe());

        // Reject unknown arch_flags bit cleanly (bit 5 is now FLAG_EXACT_LOG_Z).
        let mut bad_flags = bytes.clone();
        bad_flags[172..176].copy_from_slice(&(all_flags | (1u32 << 6)).to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_flags).is_err());

        // Verify QLinearInt4G64 algebraic group dot product matches naive float dequantization.
        if let QLinear::Int4G64(ref q4) = nn.layers[0].w_q {
            let x: Vec<f32> = (0..q4.cols).map(|i| ((i as f32) * 0.13).sin()).collect();
            let mut fast_out = vec![0.0f32; q4.rows];
            let mut x_gsum = vec![0.0f32; q4.n_groups];
            qlinear_matvec(nn.data.as_slice(), &nn.layers[0].w_q, &x, &mut fast_out, &mut x_gsum);
            let w_all = &nn.data.as_slice()[q4.w_off..q4.w_off + q4.w_len];
            let row_bytes = q4.cols / 2;
            for r in 0..q4.rows {
                let mut ref_dot = 0.0f32;
                for g in 0..q4.n_groups {
                    let s = q4.scales[r * q4.n_groups + g];
                    let m = q4.mins[r * q4.n_groups + g];
                    for j in 0..32 {
                        let b = w_all[r * row_bytes + g * 32 + j];
                        let w_even = m + s * ((b & 0x0F) as f32);
                        let w_odd = m + s * ((b >> 4) as f32);
                        ref_dot += w_even * x[g * 64 + 2 * j] + w_odd * x[g * 64 + 2 * j + 1];
                    }
                }
                assert!(
                    (fast_out[r] - ref_dot).abs() < 1e-4,
                    "int4_g64 matvec mismatch at row {r}: fast={} ref={ref_dot}",
                    fast_out[r]
                );
            }
        } else {
            panic!("expected QLinear::Int4G64 for layer[0].w_q");
        }

        // Verify standalone score_candidate == score_candidates_shared_prefix LCP KV reuse (< 1e-6).
        let cands = [
            "我们在 macOS 上写代码",
            "我们在macOS上写测试",
            "我们 git commit",
            "我们在 macOS 上",
            "git commit",
        ];
        for history in ["", "我们", "git commit"] {
            for include_eos in [true, false] {
                let batch = nn.score_candidates_shared_prefix(history, &cands, include_eos);
                for (i, &cand) in cands.iter().enumerate() {
                    let solo = nn.score_candidate(history, cand, include_eos);
                    assert!(solo.0.is_finite() && solo.1.is_finite());
                    assert!(
                        (batch[i].0 - solo.0).abs() < 1e-6,
                        "TGRNN02 cand_ll mismatch for '{cand}' hist='{history}' eos={include_eos}: batch={} solo={}",
                        batch[i].0,
                        solo.0
                    );
                    assert!(
                        (batch[i].1 - solo.1).abs() < 1e-6,
                        "TGRNN02 eos_lp mismatch for '{cand}' hist='{history}' eos={include_eos}: batch={} solo={}",
                        batch[i].1,
                        solo.1
                    );
                }
            }
        }

        // Verify exact_log_z with FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS sums to 1.0 over entire vocab.
        nn.set_exact_log_z(true);
        let mut scratch = NeuralScratch::new();
        scratch.ensure_capacity(&nn);
        nn.forward_step(nn.bos_id(), 0, &mut scratch);
        let mut z_slot = f32::NAN;
        let h0 = &scratch.h_final_cache[..nn.d_model];
        let mut prob_sum = 0.0f64;
        for tok in 0..(nn.vocab_size as u16) {
            prob_sum += nn
                .step_ln_prob_with_cached_z(h0, tok, &mut z_slot, true)
                .exp();
        }
        assert!(
            (prob_sum - 1.0).abs() < 1e-4,
            "TGRNN02 tied-head exact_log_z probs must sum to 1.0, got {prob_sum}"
        );
    }

    #[test]
    fn test_tgrnn02_bos_first_tok_scale_and_neural_cancel_token() {
        let extra_tokens: [&[u8]; 4] = [
            &[0xE6, 0x88],
            "我".as_bytes(),
            &[0xE4, 0xBB],
            "们".as_bytes(),
        ];
        let merges: [(u16, u16, u16); 4] = [
            (0xE6, 0x88, 258),
            (258, 0x91, 259),
            (0xE4, 0xBB, 260),
            (260, 0xAC, 261),
        ];
        let flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS;
        let bytes_unscaled =
            build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, flags, 0.0, &extra_tokens, &merges);
        let bytes_scaled =
            build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, flags, 0.35, &extra_tokens, &merges);

        let nn_1 = TinyTransformerLm::from_bytes(bytes_unscaled).expect("load unscaled");
        let nn_s = TinyTransformerLm::from_bytes(bytes_scaled).expect("load scaled");
        assert_eq!(nn_1.bos_first_tok_scale(), 1.0);
        assert!((nn_s.bos_first_tok_scale() - 0.35).abs() < 1e-6);

        // 1. With empty committed_history: first token lp is scaled by 0.35, rest & eos_lp unchanged.
        // Single-token candidate "我" (id 259): without eos, cand_ll_s == 0.35 * cand_ll_1.
        let (ll1_tok0, _) = nn_1.score_candidate("", "我", false);
        let (lls_tok0, _) = nn_s.score_candidate("", "我", false);
        assert!(
            (lls_tok0 - 0.35 * ll1_tok0).abs() < 1e-6,
            "bos_first_tok_scale should scale tok_0 by 0.35: got {lls_tok0}, expected {}",
            0.35 * ll1_tok0
        );

        // Two-token candidate "我们" with EOS: delta = (0.35 - 1.0) * ll1_tok0, eos_lp untouched.
        let (ll1_full, eos1_full) = nn_1.score_candidate("", "我们", true);
        let (lls_full, eoss_full) = nn_s.score_candidate("", "我们", true);
        assert_eq!(eos1_full.to_bits(), eoss_full.to_bits());
        assert!(
            ((lls_full - ll1_full) - (0.35 - 1.0) * ll1_tok0).abs() < 1e-6,
            "only tok_0 should be scaled on empty history: diff={}, expected={}",
            lls_full - ll1_full,
            (0.35 - 1.0) * ll1_tok0
        );

        // Shared-prefix batch scoring matches standalone scoring bit-for-bit with bos_first_tok_scale=0.35.
        let cands = ["我", "我们", "我们git"];
        let batch_s = nn_s.score_candidates_shared_prefix("", &cands, true);
        for (i, &c) in cands.iter().enumerate() {
            let solo = nn_s.score_candidate("", c, true);
            assert_eq!(batch_s[i].0.to_bits(), solo.0.to_bits());
            assert_eq!(batch_s[i].1.to_bits(), solo.1.to_bits());
        }

        // 2. With non-empty committed_history: bos_first_tok_scale does NOT scale anything.
        let (h1_ll, h1_eos) = nn_1.score_candidate("我", "们", true);
        let (hs_ll, hs_eos) = nn_s.score_candidate("我", "们", true);
        assert_eq!(h1_ll.to_bits(), hs_ll.to_bits());
        assert_eq!(h1_eos.to_bits(), hs_eos.to_bits());

        let batch_h1 = nn_1.score_candidates_shared_prefix("我", &cands, true);
        let batch_hs = nn_s.score_candidates_shared_prefix("我", &cands, true);
        assert_eq!(batch_h1, batch_hs);

        // 3. NeuralCancelToken: matching seq completes with Some; advancing AtomicU64 aborts with None.
        let seq = AtomicU64::new(7);
        let mut scratch = NeuralScratch::new();
        let ok_tok = NeuralCancelToken::new(&seq, 7);
        assert!(!ok_tok.is_cancelled());
        let completed = nn_s.score_candidates_shared_prefix_cancellable(
            "",
            &cands,
            true,
            &mut scratch,
            Some(ok_tok),
        );
        assert_eq!(completed.as_deref(), Some(batch_s.as_slice()));

        seq.store(8, Ordering::Relaxed);
        assert!(ok_tok.is_cancelled());
        let aborted = nn_s.score_candidates_shared_prefix_cancellable(
            "",
            &cands,
            true,
            &mut scratch,
            Some(ok_tok),
        );
        assert!(aborted.is_none());
    }

    #[test]
    fn test_tiled_gemm_numerical_parity_int4_g64_and_int8() {
        // Test tiled qlinear_matmul_batch across all panel widths & boundaries:
        // m_nodes in {1, 3, 4, 5, 8, 9, 16, 17, 32, 37} covering 4x4, 4x8, 4x16, and M_TILE=32 wraps.
        let extra_tokens: [&[u8]; 4] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes()];
        let merges: [(u16, u16, u16); 4] = [
            (0xE6, 0x88, 258),
            (258, 0x91, 259),
            (0xE4, 0xBB, 260),
            (260, 0xAC, 261),
        ];

        // 1. Int4G64 (cols=320 => 5 groups crossing GEMM_G_TILE=4 boundary, rows=131 => rows%4=3 tail)
        // Use d_model=320, d_ff=320 (multiple of 64) and also test Int8 with cols=131, rows=67.
        let flags_i4 = FLAG_BPE_TOKENIZER
            | FLAG_TIED_LM_HEAD
            | FLAG_QK_NORM
            | FLAG_LAYER_INT4_G64
            | FLAG_NO_LM_BIAS;
        let bytes_i4 =
            build_synthetic_tgrnn02(320, 1, 5, 1, 64, 320, flags_i4, 0.0, &extra_tokens, &merges);
        let nn_i4 = TinyTransformerLm::from_bytes(bytes_i4).expect("load i4");

        let flags_i8 = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS;
        let bytes_i8 =
            build_synthetic_tgrnn02(130, 1, 2, 1, 64, 130, flags_i8, 0.0, &extra_tokens, &merges);
        let nn_i8 = TinyTransformerLm::from_bytes(bytes_i8).expect("load i8");

        let mut x16 = vec![[0.0f32; 16]; 8 * 512];
        let mut x8 = vec![[0.0f32; 8]; 512];
        let mut x4 = vec![[0.0f32; 4]; 512];
        let mut w_buf = vec![0.0f32; 4 * 512];

        for (label, nn, q_mat) in [
            ("Int4G64 w_q (320x320, 5 groups)", &nn_i4, &nn_i4.layers[0].w_q),
            ("Int8 w_o (130x128, rows%4=2)", &nn_i8, &nn_i8.layers[0].w_o),
            ("Int8 w_gate (130x130, cols%64!=0)", &nn_i8, &nn_i8.layers[0].w_gate),
        ] {
            let (rows, cols, n_groups) = match q_mat {
                QLinear::Int4G64(q4) => (q4.rows, q4.cols, q4.n_groups),
                QLinear::Int8(q8) => (q8.rows, q8.cols, 1),
            };
            let mut x_gsum = vec![0.0f32; n_groups];
            for &m_nodes in &[1usize, 3, 4, 5, 8, 9, 16, 17, 32, 37, 64, 69] {
                let x_batch: Vec<f32> = (0..m_nodes * cols)
                    .map(|i| (((i * 17 + 5) % 101) as f32 - 50.0) * 0.03)
                    .collect();
                let mut out_batch = vec![0.5f32; m_nodes * rows];
                qlinear_matmul_batch(
                    nn.data.as_slice(),
                    q_mat,
                    &x_batch,
                    m_nodes,
                    &mut out_batch,
                    false,
                    &mut x16,
                    &mut x8,
                    &mut x4,
                    &mut w_buf,
                );
                let mut ref_row = vec![0.0f32; rows];
                let mut max_diff = 0.0f32;
                for m in 0..m_nodes {
                    qlinear_matvec(
                        nn.data.as_slice(),
                        q_mat,
                        &x_batch[m * cols..(m + 1) * cols],
                        &mut ref_row,
                        &mut x_gsum,
                    );
                    for r in 0..rows {
                        let d = (out_batch[m * rows + r] - ref_row[r]).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                    }
                }
                let tol = match q_mat {
                    QLinear::Int4G64(_) => 1e-5f32,
                    QLinear::Int8(_) => 5e-5f32,
                };
                assert!(
                    max_diff < tol,
                    "{label} m_nodes={m_nodes} exceeded {tol} parity: max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn test_flag_exact_log_z_batched_parity_history_skip_and_max_hist_24() {
        let extra_tokens: [&[u8]; 6] = [
            &[0xE6, 0x88],
            "我".as_bytes(),
            &[0xE4, 0xBB],
            "们".as_bytes(),
            "我们".as_bytes(),
            b"Rust",
        ];
        let merges: [(u16, u16, u16); 5] = [
            (0xE6, 0x88, 258),
            (258, 0x91, 259),
            (0xE4, 0xBB, 260),
            (260, 0xAC, 261),
            (259, 261, 262),
        ];

        // 1. FLAG_EXACT_LOG_Z (1 << 5) defaults exact_log_z = true, overridable to false.
        let flags_ez = FLAG_BPE_TOKENIZER
            | FLAG_TIED_LM_HEAD
            | FLAG_QK_NORM
            | FLAG_LAYER_INT4_G64
            | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z;
        let bytes_ez =
            build_synthetic_tgrnn02(64, 2, 2, 1, 64, 128, flags_ez, 0.0, &extra_tokens, &merges);
        let mut nn_ez = TinyTransformerLm::from_bytes(bytes_ez).expect("FLAG_EXACT_LOG_Z load");
        assert!(nn_ez.exact_log_z(), "FLAG_EXACT_LOG_Z must enable exact_log_z by default");
        nn_ez.set_exact_log_z(false);
        assert!(!nn_ez.exact_log_z(), "set_exact_log_z(false) must override FLAG_EXACT_LOG_Z");
        nn_ez.set_exact_log_z(true);

        // 2. Verify MAX_HIST_TOKENS = 24 keeps up to 24 history tokens when max_seq_len >= 64.
        let mut scratch = NeuralScratch::new();
        let long_hist = "a b c d e f g h i j k l m n o p q r s t u v w x y z";
        nn_ez.build_base_context(long_hist, &mut scratch);
        assert_eq!(scratch.base_ctx.len(), MAX_HIST_TOKENS);
        assert_eq!(MAX_HIST_TOKENS, 24);

        // 3. Verify batched online streaming exact_log_z matches scalar compute_exact_log_z (< 1e-4 nats)
        //    AND skips history nodes (0..score_start) completely, across both tied/no-bias and untied/with-bias!
        let flags_untied = FLAG_BPE_TOKENIZER | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_EXACT_LOG_Z;
        let bytes_untied = build_synthetic_tgrnn02(
            64,
            1,
            2,
            1,
            32,
            128,
            flags_untied,
            0.0,
            &extra_tokens,
            &merges,
        );
        let nn_untied = TinyTransformerLm::from_bytes(bytes_untied).expect("untied exact_z load");

        let cands = [
            "我们写Rust",
            "我们Rust",
            "我Rust",
            "Rust我们",
            "我们写代码",
            "abc",
            "def",
            "ghi",
            "jkl",
            "mno",
            "pqr",
            "stu",
        ];

        for (label, nn) in [("tied_no_bias", &nn_ez), ("untied_with_bias", &nn_untied)] {
            let mut sc = NeuralScratch::new();
            let hist = "我们Rust";
            let batch = nn.score_candidates_shared_prefix_exact_z(hist, &cands, true, &mut sc);
            let m_nodes = sc.tree_tokens.len();
            assert!(
                sc.scored_nids.len() < m_nodes,
                "{label}: history nodes (0..score_start) must be skipped from batched exact_log_z ({} vs {})",
                sc.scored_nids.len(),
                m_nodes
            );

            // Check every scored node's batched log_z vs exact scalar compute_exact_log_z.
            let mut max_z_diff = 0.0f32;
            for &nid in &sc.scored_nids {
                let h = &sc.tree_hf[nid * nn.d_model..(nid + 1) * nn.d_model];
                let ref_z = nn.compute_exact_log_z(h);
                let got_z = sc.tree_log_z[nid];
                assert!(got_z.is_finite());
                let diff = (got_z - ref_z).abs();
                if diff > max_z_diff {
                    max_z_diff = diff;
                }
            }
            assert!(
                max_z_diff < 1e-4,
                "{label}: batched exact_log_z max_diff={max_z_diff} >= 1e-4"
            );

            // Verify batch == solo bit-for-bit under batched exact_log_z!
            for (i, &c) in cands.iter().enumerate() {
                let solo = nn.score_candidate(hist, c, true);
                assert_eq!(
                    batch[i].0.to_bits(),
                    solo.0.to_bits(),
                    "{label} cand_ll solo vs batch mismatch for '{c}'"
                );
                assert_eq!(
                    batch[i].1.to_bits(),
                    solo.1.to_bits(),
                    "{label} eos_lp solo vs batch mismatch for '{c}'"
                );
            }

            // Verify cross-call incremental KV root-chain reuse across growing, backspace,
            // and SNLM <-> Exact-Z switches matches a cold NeuralScratch bit-for-bit!
            let mut warm = NeuralScratch::new();
            for step_cands in [
                &["我", "我们"][..],
                &["我们写", "我们用", "我写"][..],
                &["我们写Rust", "我们写代码", "我们Rust"][..],
                &["我们写", "我Rust"][..], // backspace / shorter prefix
                &cands[..],
            ] {
                let got_ez =
                    nn.score_candidates_shared_prefix_exact_z(hist, step_cands, true, &mut warm);
                let ref_ez = nn.score_candidates_shared_prefix_exact_z(
                    hist,
                    step_cands,
                    true,
                    &mut NeuralScratch::new(),
                );
                for (g, r) in got_ez.iter().zip(ref_ez.iter()) {
                    assert_eq!(g.0.to_bits(), r.0.to_bits(), "{label} warm exact_z ll mismatch");
                    assert_eq!(g.1.to_bits(), r.1.to_bits(), "{label} warm exact_z eos mismatch");
                }
            }
        }
    }
}
