//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero-external-dependency, `mmap`-backed
//! `TGRNN01` `int8` Causal Tiny-Transformer Reranker (`TinyTransformerLm`).
//!
//! Designed for `< 80 µs` sub-millisecond Top-K reranking with:
//! - Zero-copy `mmap`-backed per-row `int8` weight matrices (`QLinear`)
//! - O(d_model) Self-Normalized Output Head (`SNLM`) avoiding O(vocab_size) softmax
//! - Single-buffer lexicographic Longest-Common-Prefix (LCP) KV cache reuse across Top-K candidates

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TGRNN01\0";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 256;
const BMP_TABLE_LEN: usize = 65_536;
const MAX_HIST_TOKENS: usize = 16;
const MAX_WEIGHTS_TRAILING_PAD: usize = 64;
const UNSCORED_NEXT: u32 = u32::MAX;

pub const PAD_ID: u16 = 0;
pub const UNK_ID: u16 = 1;
pub const BOS_ID: u16 = 2;
pub const EOS_ID: u16 = 3;
pub const EN_ID: u16 = 4;
pub const NUM_ID: u16 = 5;

const SPECIAL_TOKENS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];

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
struct QLinear {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    w_off: usize,
    w_len: usize,
}

fn read_qlinear(
    d: &[u8],
    pos: &mut usize,
    limit: usize,
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<QLinear, String> {
    let scales = read_f32_vec(d, pos, limit, rows, label)?;
    let w_off = *pos;
    let w_len = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("TGRNN01 {label} int8 matrix size overflow"))?;
    let w_end = w_off
        .checked_add(w_len)
        .ok_or_else(|| format!("TGRNN01 {label} int8 matrix offset overflow"))?;
    if w_end > limit {
        return Err(format!("TGRNN01 truncated while reading {label} int8 weights"));
    }
    *pos = w_end;
    Ok(QLinear {
        rows,
        cols,
        scales,
        w_off,
        w_len,
    })
}

#[derive(Debug, Clone)]
struct TransformerLayer {
    attn_norm_w: Vec<f32>,
    w_q: QLinear,
    w_k: QLinear,
    w_v: QLinear,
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
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    h_final_cache: Vec<f32>,
    log_z_cache: Vec<f32>,
    step_lp_cache: Vec<f64>,
    computed_tokens: Vec<u16>,
    scored_next: Vec<u32>,
    hist_tokens: Vec<u16>,
    base_ctx: Vec<u16>,
    cand_tokens_tmp: Vec<u16>,
}

impl NeuralScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_capacity(&mut self, nn: &TinyTransformerLm) {
        let d_model = nn.d_model;
        let d_ff = nn.d_ff;
        let max_seq = nn.max_seq_len;
        let kv_dim = nn.n_kv_heads * nn.head_dim;
        let kv_total = nn.n_layers * max_seq * kv_dim;
        let hf_total = max_seq * d_model;

        if self.x.len() < d_model {
            self.x.resize(d_model, 0.0);
        }
        if self.h_norm.len() < d_model {
            self.h_norm.resize(d_model, 0.0);
        }
        if self.q.len() < d_model {
            self.q.resize(d_model, 0.0);
        }
        if self.attn_out.len() < d_model {
            self.attn_out.resize(d_model, 0.0);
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
    bmp_cp2id: Box<[u16; BMP_TABLE_LEN]>,
    ext_cp2id: HashMap<u32, u16>,
    cos_table: Vec<f32>,
    sin_table: Vec<f32>,
    tok_emb: QLinear,
    layers: Vec<TransformerLayer>,
    final_norm_w: Vec<f32>,
    lm_head: QLinear,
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
        a0 += x[0] * y[0];
        a1 += x[1] * y[1];
        a2 += x[2] * y[2];
        a3 += x[3] * y[3];
        a4 += x[4] * y[4];
        a5 += x[5] * y[5];
        a6 += x[6] * y[6];
        a7 += x[7] * y[7];
    }

    let mut sum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for (&xv, &yv) in ar.iter().zip(br.iter()) {
        sum += xv * yv;
    }
    sum
}

#[inline]
fn qlinear_matvec(data: &[u8], q: &QLinear, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), q.cols);
    debug_assert_eq!(out.len(), q.rows);
    let w_all = &data[q.w_off..q.w_off + q.w_len];
    let cols = q.cols;
    for (r, (dst, &scale)) in out.iter_mut().zip(q.scales.iter()).enumerate() {
        let row = &w_all[r * cols..(r + 1) * cols];
        *dst = dot_i8_f32(row, x) * scale;
    }
}

#[inline]
fn qlinear_matvec_add(data: &[u8], q: &QLinear, x: &[f32], acc: &mut [f32]) {
    debug_assert_eq!(x.len(), q.cols);
    debug_assert_eq!(acc.len(), q.rows);
    let w_all = &data[q.w_off..q.w_off + q.w_len];
    let cols = q.cols;
    for (r, (dst, &scale)) in acc.iter_mut().zip(q.scales.iter()).enumerate() {
        let row = &w_all[r * cols..(r + 1) * cols];
        *dst += dot_i8_f32(row, x) * scale;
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
        if d.len() < HEADER_SIZE || &d[0..8] != MAGIC {
            return Err("Invalid TGRNN01 magic header".to_string());
        }
        let version = rd_u32(d, 8);
        if version != VERSION {
            return Err(format!("Unsupported TGRNN01 version: {version}"));
        }
        let header_size = rd_u32(d, 12) as usize;
        if header_size != HEADER_SIZE {
            return Err(format!("Invalid TGRNN01 header_size: {header_size}"));
        }
        let total_file_bytes = usize::try_from(rd_u64(d, 16))
            .map_err(|_| "Invalid TGRNN01 total_file_bytes".to_string())?;
        if total_file_bytes != d.len() {
            return Err(format!(
                "TGRNN01 file size mismatch: header={total_file_bytes}, actual={}",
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
            .map_err(|_| "Invalid TGRNN01 vocab_offset".to_string())?;
        let vocab_bytes = usize::try_from(rd_u64(d, 96))
            .map_err(|_| "Invalid TGRNN01 vocab_bytes".to_string())?;
        let weights_offset = usize::try_from(rd_u64(d, 104))
            .map_err(|_| "Invalid TGRNN01 weights_offset".to_string())?;
        let weights_bytes = usize::try_from(rd_u64(d, 112))
            .map_err(|_| "Invalid TGRNN01 weights_bytes".to_string())?;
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

        if !(6..=65_536).contains(&vocab_size) {
            return Err(format!("Invalid TGRNN01 vocab_size: {vocab_size}"));
        }
        if !(1..=16).contains(&n_layers) {
            return Err(format!("Invalid TGRNN01 n_layers: {n_layers}"));
        }
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(format!(
                "Invalid TGRNN01 head configuration: n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            ));
        }
        if d_model == 0 || d_model % n_heads != 0 {
            return Err(format!(
                "Invalid TGRNN01 d_model={d_model} for n_heads={n_heads}"
            ));
        }
        let head_dim = d_model / n_heads;
        if head_dim == 0 || head_dim % 2 != 0 || head_dim > 128 {
            return Err(format!("Invalid TGRNN01 head_dim: {head_dim}"));
        }
        if d_ff == 0 {
            return Err("Invalid TGRNN01 d_ff: 0".to_string());
        }
        if !(8..=512).contains(&max_seq_len) {
            return Err(format!("Invalid TGRNN01 max_seq_len: {max_seq_len}"));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("Invalid TGRNN01 rope_theta: {rope_theta}"));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(format!("Invalid TGRNN01 rms_eps: {rms_eps}"));
        }
        if top_k_rerank < 2 {
            return Err(format!("Invalid TGRNN01 top_k_rerank: {top_k_rerank}"));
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
                return Err(format!("Invalid TGRNN01 non-finite {name}: {val}"));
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
            .ok_or_else(|| "TGRNN01 vocab bounds overflow".to_string())?;
        if vocab_offset < HEADER_SIZE || vocab_end > d.len() {
            return Err("Invalid TGRNN01 vocab bounds".to_string());
        }

        let weights_end = weights_offset
            .checked_add(weights_bytes)
            .ok_or_else(|| "TGRNN01 weights bounds overflow".to_string())?;
        if weights_offset < HEADER_SIZE || weights_end > d.len() {
            return Err("Invalid TGRNN01 weights bounds".to_string());
        }

        // Parse vocab section.
        let vb = &d[vocab_offset..vocab_end];
        let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> = vec![UNK_ID; BMP_TABLE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("65536-element BMP lookup table");
        let mut ext_cp2id = HashMap::new();
        let mut vpos = 0usize;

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

        // Parse weights section sequentially with align4 cursor.
        let mut wpos = weights_offset;
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "TGRNN01 kv_dim overflow".to_string())?;

        let tok_emb = read_qlinear(d, &mut wpos, weights_end, vocab_size, d_model, "tok_emb")?;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let attn_norm_w = read_f32_vec(
                d,
                &mut wpos,
                weights_end,
                d_model,
                &format!("layer[{l}].attn_norm_w"),
            )?;
            let w_q = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_model,
                d_model,
                &format!("layer[{l}].w_q"),
            )?;
            let w_k = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                kv_dim,
                d_model,
                &format!("layer[{l}].w_k"),
            )?;
            let w_v = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                kv_dim,
                d_model,
                &format!("layer[{l}].w_v"),
            )?;
            let w_o = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_model,
                d_model,
                &format!("layer[{l}].w_o"),
            )?;
            let ffn_norm_w = read_f32_vec(
                d,
                &mut wpos,
                weights_end,
                d_model,
                &format!("layer[{l}].ffn_norm_w"),
            )?;
            let w_gate = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_ff,
                d_model,
                &format!("layer[{l}].w_gate"),
            )?;
            let w_up = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_ff,
                d_model,
                &format!("layer[{l}].w_up"),
            )?;
            let w_down = read_qlinear(
                d,
                &mut wpos,
                weights_end,
                d_model,
                d_ff,
                &format!("layer[{l}].w_down"),
            )?;
            layers.push(TransformerLayer {
                attn_norm_w,
                w_q,
                w_k,
                w_v,
                w_o,
                ffn_norm_w,
                w_gate,
                w_up,
                w_down,
            });
        }

        let final_norm_w = read_f32_vec(d, &mut wpos, weights_end, d_model, "final_norm_w")?;
        let lm_head = read_qlinear(d, &mut wpos, weights_end, vocab_size, d_model, "lm_head")?;
        let lm_bias = read_f32_vec(d, &mut wpos, weights_end, vocab_size, "lm_bias")?;
        let snlm_w_z = read_f32_vec(d, &mut wpos, weights_end, d_model, "snlm_w_z")?;
        let snlm_b_z_vec = read_f32_vec(d, &mut wpos, weights_end, 1, "snlm_b_z")?;
        let snlm_b_z = snlm_b_z_vec[0];

        if wpos > weights_end || weights_end - wpos > MAX_WEIGHTS_TRAILING_PAD {
            return Err(format!(
                "TGRNN01 weights size mismatch: parsed={}, weights_bytes={weights_bytes}",
                wpos - weights_offset
            ));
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
            exact_log_z: false,
        })
    }

    #[inline]
    pub fn cp_to_id(&self, cp: u32) -> u16 {
        if cp < BMP_TABLE_LEN as u32 {
            self.bmp_cp2id[cp as usize]
        } else {
            self.ext_cp2id.get(&cp).copied().unwrap_or(UNK_ID)
        }
    }

    #[inline]
    pub fn contains_unk_cjk(&self, text: &str) -> bool {
        for ch in text.chars() {
            let cp = ch as u32;
            if matches!(
                cp,
                0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x323AF
            ) && self.cp_to_id(cp) == UNK_ID
            {
                return true;
            }
        }
        false
    }

    /// Tokenize text according to the frozen TGRNN01 tokenization contract:
    /// 1. Skip ASCII whitespace (` `, `\t`, `\r`, `\n`) and `\u{3000}`.
    /// 2. ASCII alphabetic starts `[A-Za-z0-9_.-]*` -> single `EN_ID (4)`.
    /// 3. ASCII digit starts `[0-9]+(\.[0-9]+)?` -> single `NUM_ID (5)`.
    /// 4. Otherwise single char lookup (`cp_to_id`, fallback `UNK_ID (1)`).
    pub fn tokenize_text(&self, s: &str, out: &mut Vec<u16>) {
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
        self.tokenize_text(committed_history, &mut scratch.hist_tokens);
        scratch.base_ctx.clear();
        if scratch.hist_tokens.len() < MAX_HIST_TOKENS {
            scratch.base_ctx.push(BOS_ID);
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
            tokens.push(BOS_ID);
        } else {
            tokens.extend_from_slice(ctx_slice);
        }
        let ctx_len = tokens.len();

        if drop_target_left < cand_tokens.len() {
            tokens.extend_from_slice(&cand_tokens[drop_target_left..]);
            if include_eos {
                tokens.push(EOS_ID);
            }
        } else if include_eos {
            tokens.push(EOS_ID);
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
    fn raw_token_logit(&self, h_final: &[f32], next_token_id: u16) -> f32 {
        let id = (next_token_id as usize).min(self.vocab_size - 1);
        let d = self.data.as_slice();
        let row = &d[self.lm_head.w_off + id * self.d_model
            ..self.lm_head.w_off + (id + 1) * self.d_model];
        dot_i8_f32(row, h_final) * self.lm_head.scales[id] + self.lm_bias[id]
    }

    fn compute_exact_log_z(&self, h_final: &[f32]) -> f32 {
        let d = self.data.as_slice();
        let w_all = &d[self.lm_head.w_off..self.lm_head.w_off + self.lm_head.w_len];
        let cols = self.d_model;
        let mut max_logit = f32::NEG_INFINITY;
        let mut sum_exp = 0.0f64;
        for (r, (&scale, &bias)) in self
            .lm_head
            .scales
            .iter()
            .zip(self.lm_bias.iter())
            .enumerate()
        {
            let row = &w_all[r * cols..(r + 1) * cols];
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

    fn forward_step(&self, token_id: u16, pos: usize, scratch: &mut NeuralScratch) {
        let d = self.data.as_slice();
        let d_model = self.d_model;
        let d_ff = self.d_ff;
        let head_dim = self.head_dim;
        let n_heads = self.n_heads;
        let n_kv_heads = self.n_kv_heads;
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

            let q = &mut scratch.q[..d_model];
            qlinear_matvec(d, &layer.w_q, h_norm, q);
            self.apply_rope(q, n_heads, pos);

            let layer_base = l * max_seq * kv_dim;
            let cur_kv_off = layer_base + pos * kv_dim;
            {
                let k_cur = &mut scratch.k_cache[cur_kv_off..cur_kv_off + kv_dim];
                qlinear_matvec(d, &layer.w_k, h_norm, k_cur);
                self.apply_rope(k_cur, n_kv_heads, pos);
            }
            {
                let v_cur = &mut scratch.v_cache[cur_kv_off..cur_kv_off + kv_dim];
                qlinear_matvec(d, &layer.w_v, h_norm, v_cur);
            }

            let attn_out = &mut scratch.attn_out[..d_model];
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

            qlinear_matvec_add(d, &layer.w_o, attn_out, x);

            // SwiGLU MLP.
            rms_norm(x, &layer.ffn_norm_w, self.rms_eps, h_norm);
            let gate = &mut scratch.gate[..d_ff];
            let up = &mut scratch.up[..d_ff];
            qlinear_matvec(d, &layer.w_gate, h_norm, gate);
            qlinear_matvec(d, &layer.w_up, h_norm, up);
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                let gv = *g;
                *g = (gv / (1.0f32 + (-gv).exp())) * u;
            }
            qlinear_matvec_add(d, &layer.w_down, gate, x);
        }

        // 3. Final RMSNorm cached at `h_final_cache[pos]`.
        let hf_dst = &mut scratch.h_final_cache[pos * d_model..(pos + 1) * d_model];
        rms_norm(&scratch.x[..d_model], &self.final_norm_w, self.rms_eps, hf_dst);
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
        scratch.ensure_capacity(self);
        self.build_base_context(committed_history, scratch);
        scratch.cand_tokens_tmp.clear();
        self.tokenize_text(candidate_text, &mut scratch.cand_tokens_tmp);
        if scratch.cand_tokens_tmp.is_empty() {
            return (0.0, 0.0);
        }
        let prep = self.prepare_sequence(&scratch.base_ctx, &scratch.cand_tokens_tmp, include_eos);
        let needed_states = prep.tokens.len() - 1;
        let d_model = self.d_model;
        let mut cand_ll = 0.0f64;
        let mut eos_lp = 0.0f64;
        for p in 0..needed_states {
            self.forward_step(prep.tokens[p], p, scratch);
            if p + 1 >= prep.ctx_len {
                let mut z_slot = f32::NAN;
                let h_final = &scratch.h_final_cache[p * d_model..(p + 1) * d_model];
                let lp = self.step_ln_prob_with_cached_z(
                    h_final,
                    prep.tokens[p + 1],
                    &mut z_slot,
                    self.exact_log_z,
                );
                cand_ll += lp;
                if include_eos && p + 1 == needed_states {
                    eos_lp = lp;
                }
            }
        }
        (cand_ll, eos_lp)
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
        )
    }

    fn score_candidates_shared_prefix_with_mode<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        include_eos: bool,
        exact_mode: ExactZMode,
        scratch: &mut NeuralScratch,
    ) -> Vec<(f64, f64)> {
        let n = candidates.len();
        let mut results = vec![(0.0f64, 0.0f64); n];
        if n == 0 {
            return results;
        }

        scratch.ensure_capacity(self);
        self.build_base_context(committed_history, scratch);

        let mut prepared: Vec<Option<PreparedSeq>> = Vec::with_capacity(n);
        let mut order: Vec<usize> = Vec::with_capacity(n);

        for (i, cand) in candidates.iter().enumerate() {
            scratch.cand_tokens_tmp.clear();
            self.tokenize_text(cand.as_ref(), &mut scratch.cand_tokens_tmp);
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
            return results;
        }

        // Lexicographically sort non-empty sequences to maximize adjacent LCP KV reuse.
        order.sort_by(|&a, &b| {
            let ta = &prepared[a].as_ref().unwrap().tokens;
            let tb = &prepared[b].as_ref().unwrap().tokens;
            ta.cmp(tb)
        });

        let exact_from_pos: usize = match exact_mode {
            ExactZMode::Disabled => usize::MAX,
            ExactZMode::AllPositions => 0,
        };

        scratch.computed_tokens.clear();
        scratch.scored_next.clear();
        let d_model = self.d_model;

        for idx in order {
            let prep = prepared[idx].as_ref().unwrap();
            let seq = &prep.tokens;
            let ctx_len = prep.ctx_len;
            let needed_states = seq.len() - 1;
            let score_start = ctx_len - 1;

            let lcp = common_prefix_len(&scratch.computed_tokens, &seq[..needed_states]);
            scratch.computed_tokens.truncate(lcp);
            scratch.scored_next.truncate(lcp);

            // Reuse cached Transformer hidden states & log_z for `0..lcp`; only re-evaluate target
            // logit at positions `>= score_start` whose predicted next token changed (or wasn't scored).
            for p in score_start..lcp {
                let next_tok = seq[p + 1];
                if scratch.scored_next[p] != u32::from(next_tok) {
                    let h_final = &scratch.h_final_cache[p * d_model..(p + 1) * d_model];
                    let z_slot = &mut scratch.log_z_cache[p];
                    scratch.step_lp_cache[p] = self.step_ln_prob_with_cached_z(
                        h_final,
                        next_tok,
                        z_slot,
                        p >= exact_from_pos,
                    );
                    scratch.scored_next[p] = u32::from(next_tok);
                }
            }

            // Run Transformer forward ONLY for newly diverging suffix `lcp..needed_states`.
            for p in lcp..needed_states {
                self.forward_step(seq[p], p, scratch);
                scratch.computed_tokens.push(seq[p]);
                scratch.log_z_cache[p] = f32::NAN;
                if p >= score_start {
                    let next_tok = seq[p + 1];
                    let h_final = &scratch.h_final_cache[p * d_model..(p + 1) * d_model];
                    let z_slot = &mut scratch.log_z_cache[p];
                    scratch.step_lp_cache[p] = self.step_ln_prob_with_cached_z(
                        h_final,
                        next_tok,
                        z_slot,
                        p >= exact_from_pos,
                    );
                    scratch.scored_next.push(u32::from(next_tok));
                } else {
                    scratch.scored_next.push(UNSCORED_NEXT);
                }
            }

            let mut cand_ll = 0.0f64;
            for &lp in &scratch.step_lp_cache[score_start..needed_states] {
                cand_ll += lp;
            }
            let eos_lp = if include_eos {
                scratch.step_lp_cache[needed_states - 1]
            } else {
                0.0
            };
            results[idx] = (cand_ll, eos_lp);
        }

        results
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
}
