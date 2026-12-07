//! Safe, `mmap`-backed `TGRNN01` (`int8`) and `TGRNN02` (BPE + optional `QK-Norm`, tied `int8`
//! embeddings, `Group-64 4-bit affine` `e8_l4` layers) Causal Transformer Reranker.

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
const LOGZ_V_CHUNK: usize = 8;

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
const KNOWN_ARCH_FLAGS_MASK: u32 = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD
    | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS | FLAG_EXACT_LOG_Z;

const SPECIAL_TOKENS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];

/// Lock-free cooperative cancellation token checked during neural reranking.
#[derive(Debug, Clone, Copy)]
pub struct NeuralCancelToken<'a> {
    latest_seq: &'a AtomicU64,
    expected_seq: u64,
}

impl<'a> NeuralCancelToken<'a> {
    pub const fn new(latest_seq: &'a AtomicU64, expected_seq: u64) -> Self {
        Self { latest_seq, expected_seq }
    }

    #[inline]
    pub fn is_cancelled(self) -> bool {
        self.latest_seq.load(Ordering::Relaxed) != self.expected_seq
    }
}

/// Canonical whitespace normalization for byte-level BPE inputs: strips outer whitespace
/// and collapses interior runs into `' '` only when both adjacent kept characters are ASCII.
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
fn rd_u16(d: &[u8], off: usize) -> u16 { u16::from_le_bytes([d[off], d[off + 1]]) }
#[inline]
fn rd_u32(d: &[u8], off: usize) -> u32 { u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]) }
#[inline]
fn rd_u64(d: &[u8], off: usize) -> u64 { u64::from_le_bytes(d[off..off + 8].try_into().unwrap()) }
#[inline]
fn rd_f32(d: &[u8], off: usize) -> f32 { f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]) }

#[inline]
fn align4(pos: usize) -> Result<usize, String> {
    pos.checked_add(3).map(|v| v & !3).ok_or_else(|| "TGRNN weight cursor alignment overflow".to_string())
}

fn read_f32_vec(d: &[u8], pos: &mut usize, limit: usize, n: usize, label: &str) -> Result<Vec<f32>, String> {
    let start = align4(*pos)?;
    let end = n.checked_mul(4).and_then(|b| start.checked_add(b)).ok_or_else(|| format!("TGRNN {label} overflow"))?;
    if end > limit {
        return Err(format!("TGRNN truncated while reading {label}"));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let v = rd_f32(d, start + i * 4);
        if !v.is_finite() {
            return Err(format!("TGRNN non-finite f32 in {label} at index {i}"));
        }
        out.push(v);
    }
    *pos = end;
    Ok(out)
}

#[derive(Debug, Clone)]
struct QLinearInt8 { rows: usize, cols: usize, scales: Vec<f32>, w_off: usize, w_len: usize }

#[derive(Debug, Clone)]
struct QLinearInt4G64 {
    rows: usize, cols: usize, n_groups: usize, scales: Vec<f32>, mins: Vec<f32>, w_off: usize, w_len: usize,
}

#[derive(Debug, Clone)]
enum QLinear { Int8(QLinearInt8), Int4G64(QLinearInt4G64) }

fn read_qlinear_int8(d: &[u8], pos: &mut usize, limit: usize, rows: usize, cols: usize, label: &str) -> Result<QLinearInt8, String> {
    let scales = read_f32_vec(d, pos, limit, rows, label)?;
    let w_off = *pos;
    let w_len = rows.checked_mul(cols).ok_or_else(|| format!("TGRNN {label} int8 size overflow"))?;
    let w_end = w_off.checked_add(w_len).ok_or_else(|| format!("TGRNN {label} int8 offset overflow"))?;
    if w_end > limit {
        return Err(format!("TGRNN truncated while reading {label} int8 weights"));
    }
    *pos = w_end;
    Ok(QLinearInt8 { rows, cols, scales, w_off, w_len })
}

fn read_qlinear_int4_g64(d: &[u8], pos: &mut usize, limit: usize, rows: usize, cols: usize, label: &str) -> Result<QLinearInt4G64, String> {
    if cols < 64 || !cols.is_multiple_of(64) {
        return Err(format!("TGRNN02 {label} int4_g64 requires cols >= 64 and cols % 64 == 0, got {cols}"));
    }
    let n_groups = cols / 64;
    let total_groups = rows.checked_mul(n_groups).ok_or_else(|| format!("TGRNN02 {label} group overflow"))?;
    let scales = read_f32_vec(d, pos, limit, total_groups, &format!("{label}.scales"))?;
    let mins = read_f32_vec(d, pos, limit, total_groups, &format!("{label}.mins"))?;
    let w_off = *pos;
    let w_len = rows.checked_mul(cols / 2).ok_or_else(|| format!("TGRNN02 {label} int4 size overflow"))?;
    let w_end = w_off.checked_add(w_len).ok_or_else(|| format!("TGRNN02 {label} int4 offset overflow"))?;
    if w_end > limit {
        return Err(format!("TGRNN02 truncated while reading {label} int4_g64 weights"));
    }
    *pos = w_end;
    Ok(QLinearInt4G64 { rows, cols, n_groups, scales, mins, w_off, w_len })
}

fn read_layer_qlinear(d: &[u8], pos: &mut usize, limit: usize, rows: usize, cols: usize, use_int4_g64: bool, label: &str) -> Result<QLinear, String> {
    if use_int4_g64 {
        read_qlinear_int4_g64(d, pos, limit, rows, cols, label).map(QLinear::Int4G64)
    } else {
        read_qlinear_int8(d, pos, limit, rows, cols, label).map(QLinear::Int8)
    }
}

#[derive(Debug, Clone)]
struct TransformerLayer {
    attn_norm_w: Vec<f32>, w_q: QLinear, w_k: QLinear, w_v: QLinear,
    q_norm_w: Option<Vec<f32>>, k_norm_w: Option<Vec<f32>>, w_o: QLinear,
    ffn_norm_w: Vec<f32>, w_gate: QLinear, w_up: QLinear, w_down: QLinear,
}

/// Reusable per-session scratch workspace for zero-allocation steady-state neural reranking.
#[derive(Debug, Clone, Default)]
pub struct NeuralScratch {
    scores: Vec<f32>, hist_tokens: Vec<u16>, base_ctx: Vec<u16>, cand_tokens_tmp: Vec<u16>,
    norm_buf: String, tree_tokens: Vec<u16>, tree_pos: Vec<usize>, tree_parent: Vec<usize>,
    seq_node_offsets: Vec<(usize, usize)>, seq_node_ids: Vec<usize>,
    tree_x: Vec<f32>, tree_h: Vec<f32>, tree_q: Vec<f32>, tree_k: Vec<f32>, tree_v: Vec<f32>,
    tree_attn: Vec<f32>, tree_gate: Vec<f32>, tree_up: Vec<f32>, tree_hf: Vec<f32>, tree_log_z: Vec<f32>,
    x_pack_16: Vec<[f32; 16]>, x_pack_8: Vec<[f32; 8]>, x_pack_4: Vec<[f32; 4]>, w_f32_buf: Vec<f32>,
    scored_nids: Vec<usize>, scored_nid_mark: Vec<u8>, logz_max: Vec<f32>, logz_sum: Vec<f32>,
    kv_model_fp: (usize, usize, usize, usize, usize), kv_root_tokens: Vec<u16>,
    kv_root_k: Vec<f32>, kv_root_v: Vec<f32>, kv_root_hf: Vec<f32>, kv_root_exact_z: Vec<f32>,
}

#[inline]
fn grow<T: Copy>(v: &mut Vec<T>, min_len: usize, fill: T) {
    if v.len() < min_len {
        v.resize(min_len, fill);
    }
}

impl NeuralScratch {
    pub fn new() -> Self { Self::default() }

    fn ensure_capacity(&mut self, nn: &TinyTransformerLm) {
        let (d_model, max_seq, kv_dim) = (nn.d_model, nn.max_seq_len, nn.n_kv_heads * nn.head_dim);
        let (kv_total, hf_total) = (nn.n_layers * max_seq * kv_dim, max_seq * d_model);
        let model_fp = (nn.data.as_slice().as_ptr() as usize, nn.data.as_slice().len(), d_model, nn.n_layers, kv_dim);
        if self.kv_model_fp != model_fp {
            self.kv_model_fp = model_fp;
            self.kv_root_tokens.clear();
        }
        grow(&mut self.scores, max_seq, 0.0);
        grow(&mut self.kv_root_k, kv_total, 0.0);
        grow(&mut self.kv_root_v, kv_total, 0.0);
        grow(&mut self.kv_root_hf, hf_total, 0.0);
        grow(&mut self.kv_root_exact_z, max_seq, f32::NAN);
    }

    fn ensure_tree_capacity(&mut self, nn: &TinyTransformerLm, m_nodes: usize) {
        let (d_model, d_ff) = (nn.d_model, nn.d_ff);
        let (q_dim, kv_dim) = (nn.n_heads * nn.head_dim, nn.n_kv_heads * nn.head_dim);
        let max_cols = d_model.max(q_dim).max(d_ff);
        grow(&mut self.scores, nn.max_seq_len, 0.0);
        grow(&mut self.tree_x, m_nodes * d_model, 0.0);
        grow(&mut self.tree_h, m_nodes * d_model, 0.0);
        grow(&mut self.tree_q, m_nodes * q_dim, 0.0);
        grow(&mut self.tree_k, m_nodes * kv_dim, 0.0);
        grow(&mut self.tree_v, m_nodes * kv_dim, 0.0);
        grow(&mut self.tree_attn, m_nodes * q_dim, 0.0);
        grow(&mut self.tree_gate, m_nodes * d_ff, 0.0);
        grow(&mut self.tree_up, m_nodes * d_ff, 0.0);
        grow(&mut self.tree_hf, m_nodes * d_model, 0.0);
        grow(&mut self.tree_log_z, m_nodes, f32::NAN);
        grow(&mut self.x_pack_16, ((m_nodes / 16) + 1) * max_cols, [0.0; 16]);
        grow(&mut self.x_pack_8, max_cols, [0.0; 8]);
        grow(&mut self.x_pack_4, max_cols, [0.0; 4]);
        grow(&mut self.w_f32_buf, 4 * max_cols, 0.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuralFusionParams {
    pub alpha: f32, pub lambda_s1: f32, pub char_gamma: f32,
    pub eos_w: f32, pub gate_tau: f32, pub backoff_gate_boost: f32,
}

pub struct TinyTransformerLm {
    data: MmapBytes, pub vocab_size: usize, pub d_model: usize, pub n_layers: usize,
    pub n_heads: usize, pub n_kv_heads: usize, pub head_dim: usize, pub d_ff: usize,
    pub max_seq_len: usize, pub rope_theta: f32, pub rms_eps: f32, top_k_rerank: usize,
    regimes: [NeuralFusionParams; 3], arch_flags: u32, bos_id: u16, eos_id: u16,
    bos_first_tok_scale: f32, byte_to_id: [u16; 256], bpe_merges: HashMap<u32, (u32, u16)>,
    bmp_cp2id: Box<[u16; BMP_TABLE_LEN]>, ext_cp2id: HashMap<u32, u16>,
    cos_table: Vec<f32>, sin_table: Vec<f32>, tok_emb: QLinearInt8, layers: Vec<TransformerLayer>,
    final_norm_w: Vec<f32>, lm_head: Option<QLinearInt8>, lm_bias: Vec<f32>,
    snlm_w_z: Vec<f32>, snlm_b_z: f32, exact_log_z: bool,
}

impl std::fmt::Debug for TinyTransformerLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyTransformerLm").field("vocab_size", &self.vocab_size).field("n_layers", &self.n_layers).finish()
    }
}

/// Hardware FMA where supported (`+fma` on x86_64, NEON on `aarch64`), falling back to
/// auto-vectorizable `a * b + c` on targets without native FMA (`wasm32` / baseline SSE2).
#[inline(always)]
fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    { a.mul_add(b, c) }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    { a * b + c }
}

#[inline]
fn dot_i8_f32(w: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut a = [0.0f32; 8];
    let (wc, wr) = w.as_chunks::<8>();
    let (xc, xr) = x.as_chunks::<8>();
    for (w8, x8) in wc.iter().zip(xc) {
        for i in 0..8 {
            a[i] += (w8[i] as i8 as f32) * x8[i];
        }
    }
    let mut sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (&wb, &xv) in wr.iter().zip(xr) {
        sum += (wb as i8 as f32) * xv;
    }
    sum
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            acc[i] = fma_f32(x[i], y[i], acc[i]);
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&xv, &yv) in ar.iter().zip(br) {
        sum += xv * yv;
    }
    sum
}

/// Dequantize one Group-64 4-bit affine block (`32` bytes -> `64` `f32`s) into `[even 32 | odd 32]`.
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

#[inline(always)]
fn dequant_i8_row_to_f32(src: &[u8], scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &b) in dst.iter_mut().zip(src.iter()) {
        *d = (b as i8 as f32) * scale;
    }
}

#[inline(always)]
fn dequant_q4_row_to_f32(w_all: &[u8], q4: &QLinearInt4G64, r: usize, dst: &mut [f32]) {
    let row_bytes = q4.cols / 2;
    for g in 0..q4.n_groups {
        let k0 = g * 64;
        dequant_u4_g64_deinterleaved(
            w_all[r * row_bytes + g * 32..r * row_bytes + (g + 1) * 32].try_into().unwrap(),
            q4.scales[r * q4.n_groups + g],
            q4.mins[r * q4.n_groups + g],
            (&mut dst[k0..k0 + 64]).try_into().unwrap(),
        );
    }
}

/// Monomorphized `4 rows x W cols` (`W in {16, 8, 4}`) FMA3/NEON microkernel.
#[inline(never)]
fn fma_4x_kernel<const W: usize>(w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32], xp: &[[f32; W]], acc: &mut [[f32; W]; 4]) {
    let k_len = xp.len().min(w0.len()).min(w1.len()).min(w2.len()).min(w3.len());
    let (mut a0, mut a1, mut a2, mut a3) = (acc[0], acc[1], acc[2], acc[3]);
    for k in 0..k_len {
        let (x, v0, v1, v2, v3) = (xp[k], w0[k], w1[k], w2[k], w3[k]);
        for c in 0..W {
            let xc = x[c];
            a0[c] = fma_f32(v0, xc, a0[c]);
            a1[c] = fma_f32(v1, xc, a1[c]);
            a2[c] = fma_f32(v2, xc, a2[c]);
            a3[c] = fma_f32(v3, xc, a3[c]);
        }
    }
    *acc = [a0, a1, a2, a3];
}

#[inline(never)]
fn fma_1x_kernel<const W: usize>(w0: &[f32], xp: &[[f32; W]], acc: &mut [f32; W]) {
    let k_len = xp.len().min(w0.len());
    let mut a0 = *acc;
    for k in 0..k_len {
        let (x, v0) = (xp[k], w0[k]);
        for c in 0..W { a0[c] = fma_f32(v0, x[c], a0[c]); }
    }
    *acc = a0;
}

#[inline(always)]
fn pack_x_panel_int4<const W: usize>(x_batch: &[f32], cols: usize, m_base: usize, p_len: usize, n_g: usize, dst: &mut [[f32; W]]) {
    dst[..n_g * 64].fill([0.0; W]);
    for c in 0..p_len {
        let x_m = &x_batch[(m_base + c) * cols..];
        for gl in 0..n_g {
            let (xg, k0) = (&x_m[gl * 64..(gl + 1) * 64], gl * 64);
            for i in 0..32 {
                dst[k0 + i][c] = xg[2 * i];
                dst[k0 + 32 + i][c] = xg[2 * i + 1];
            }
        }
    }
}

#[inline(always)]
fn fill_panel<'a, const W: usize, F: FnMut(usize) -> &'a [f32]>(dst: &mut [[f32; W]], cols: usize, ml: usize, p_len: usize, row_at: &mut F) {
    dst.fill([0.0; W]);
    for c in 0..p_len {
        for (slot, &val) in dst[..cols].iter_mut().zip(row_at(ml + c)) {
            slot[c] = val;
        }
    }
}

#[inline(always)]
fn pack_contiguous_panels<'a, F: FnMut(usize) -> &'a [f32]>(
    m_count: usize, cols: usize, x16: &mut [[f32; 16]], x8: &mut [[f32; 8]], x4: &mut [[f32; 4]], mut row_at: F,
) -> usize {
    let (mut ml, mut p16_idx) = (0usize, 0usize);
    while ml < m_count {
        let rem = m_count - ml;
        if rem > 8 {
            let p_len = rem.min(16);
            fill_panel(&mut x16[p16_idx * cols..(p16_idx + 1) * cols], cols, ml, p_len, &mut row_at);
            ml += p_len;
            p16_idx += 1;
        } else if rem > 4 {
            fill_panel(&mut x8[..cols], cols, ml, rem, &mut row_at);
            ml += rem;
        } else {
            fill_panel(&mut x4[..cols], cols, ml, rem, &mut row_at);
            ml += rem;
        }
    }
    p16_idx
}

/// Fast branchless `exp(x)` for `x <= 0.0` (relative error `< 2e-7`).
#[inline(always)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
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
    p * f32::from_bits(((k + 127) as u32) << 23)
}

#[inline(always)]
fn update_online_lse_4_slice(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], max_dst: &mut [f32], sum_dst: &mut [f32]) {
    let w = max_dst.len().min(sum_dst.len()).min(a0.len());
    for c in 0..w {
        let (z0, z1, z2, z3) = (a0[c], a1[c], a2[c], a3[c]);
        let old_m = max_dst[c];
        let new_m = old_m.max(z0.max(z1).max(z2.max(z3)));
        sum_dst[c] = sum_dst[c] * fast_exp_neg_f32(old_m - new_m)
            + fast_exp_neg_f32(z0 - new_m)
            + fast_exp_neg_f32(z1 - new_m)
            + fast_exp_neg_f32(z2 - new_m)
            + fast_exp_neg_f32(z3 - new_m);
        max_dst[c] = new_m;
    }
}

#[inline(always)]
fn update_online_lse_1_slice(acc: &[f32], max_dst: &mut [f32], sum_dst: &mut [f32]) {
    let w = max_dst.len().min(sum_dst.len()).min(acc.len());
    for c in 0..w {
        let (z, old_m) = (acc[c], max_dst[c]);
        let new_m = old_m.max(z);
        sum_dst[c] = sum_dst[c] * fast_exp_neg_f32(old_m - new_m) + fast_exp_neg_f32(z - new_m);
        max_dst[c] = new_m;
    }
}

#[inline(never)]
fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        let e = fast_exp_neg_f32(-gv.abs());
        let inv = 1.0f32 / (1.0f32 + e);
        *g = gv * (if gv >= 0.0 { inv } else { e * inv }) * u;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_4rows_slice(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], out_batch: &mut [f32], m_off: usize, n_cols: usize, rows: usize, r: usize, add: bool) {
    for c in 0..n_cols {
        let dst = &mut out_batch[(m_off + c) * rows + r..(m_off + c) * rows + r + 4];
        if add {
            dst[0] += a0[c]; dst[1] += a1[c]; dst[2] += a2[c]; dst[3] += a3[c];
        } else {
            dst[0] = a0[c]; dst[1] = a1[c]; dst[2] = a2[c]; dst[3] = a3[c];
        }
    }
}

#[inline(always)]
fn store_1row_slice(acc: &[f32], out_batch: &mut [f32], m_off: usize, n_cols: usize, rows: usize, r: usize, add: bool) {
    for (c, &v) in acc.iter().enumerate().take(n_cols) {
        let idx = (m_off + c) * rows + r;
        if add { out_batch[idx] += v; } else { out_batch[idx] = v; }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_4rows_on_panels(
    w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32],
    x_pack_16: &[[f32; 16]], x_pack_8: &[[f32; 8]], x_pack_4: &[[f32; 4]],
    k_len: usize, m_len: usize, init: [f32; 4],
    mut on_panel: impl FnMut(&[f32], &[f32], &[f32], &[f32], usize, usize, usize),
) {
    let (mut ml, mut p16_idx) = (0usize, 0usize);
    while ml < m_len {
        let rem = m_len - ml;
        if rem > 8 {
            let p_len = rem.min(16);
            let mut acc = [[init[0]; 16], [init[1]; 16], [init[2]; 16], [init[3]; 16]];
            fma_4x_kernel(w0, w1, w2, w3, &x_pack_16[p16_idx * k_len..(p16_idx + 1) * k_len], &mut acc);
            on_panel(&acc[0], &acc[1], &acc[2], &acc[3], ml, p_len, 16);
            ml += p_len;
            p16_idx += 1;
        } else if rem > 4 {
            let mut acc = [[init[0]; 8], [init[1]; 8], [init[2]; 8], [init[3]; 8]];
            fma_4x_kernel(w0, w1, w2, w3, &x_pack_8[..k_len], &mut acc);
            on_panel(&acc[0], &acc[1], &acc[2], &acc[3], ml, rem, 8);
            ml += rem;
        } else {
            let mut acc = [[init[0]; 4], [init[1]; 4], [init[2]; 4], [init[3]; 4]];
            fma_4x_kernel(w0, w1, w2, w3, &x_pack_4[..k_len], &mut acc);
            on_panel(&acc[0], &acc[1], &acc[2], &acc[3], ml, rem, 4);
            ml += rem;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_1row_on_panels(
    w0: &[f32], x_pack_16: &[[f32; 16]], x_pack_8: &[[f32; 8]], x_pack_4: &[[f32; 4]],
    k_len: usize, m_len: usize, init: f32, mut on_panel: impl FnMut(&[f32], usize, usize, usize),
) {
    let (mut ml, mut p16_idx) = (0usize, 0usize);
    while ml < m_len {
        let rem = m_len - ml;
        if rem > 8 {
            let p_len = rem.min(16);
            let mut acc = [init; 16];
            fma_1x_kernel(w0, &x_pack_16[p16_idx * k_len..(p16_idx + 1) * k_len], &mut acc);
            on_panel(&acc, ml, p_len, 16);
            ml += p_len;
            p16_idx += 1;
        } else if rem > 4 {
            let mut acc = [init; 8];
            fma_1x_kernel(w0, &x_pack_8[..k_len], &mut acc);
            on_panel(&acc, ml, rem, 8);
            ml += rem;
        } else {
            let mut acc = [init; 4];
            fma_1x_kernel(w0, &x_pack_4[..k_len], &mut acc);
            on_panel(&acc, ml, rem, 4);
            ml += rem;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn qlinear_matmul_batch(
    data: &[u8], q: &QLinear, x_batch: &[f32], m_nodes: usize, out_batch: &mut [f32], accumulate: bool,
    x_pack_16: &mut [[f32; 16]], x_pack_8: &mut [[f32; 8]], x_pack_4: &mut [[f32; 4]], w_f32_buf: &mut [f32],
) {
    if m_nodes == 0 {
        return;
    }
    let (rows, cols) = match q {
        QLinear::Int8(q8) => {
            pack_contiguous_panels(m_nodes, q8.cols, x_pack_16, x_pack_8, x_pack_4, |m| {
                &x_batch[m * q8.cols..(m + 1) * q8.cols]
            });
            (q8.rows, q8.cols)
        }
        QLinear::Int4G64(q4) => {
            let (cols, n_g) = (q4.cols, q4.n_groups);
            let (mut ml, mut p16_idx) = (0usize, 0usize);
            while ml < m_nodes {
                let rem = m_nodes - ml;
                if rem > 8 {
                    let p_len = rem.min(16);
                    pack_x_panel_int4(x_batch, cols, ml, p_len, n_g, &mut x_pack_16[p16_idx * cols..(p16_idx + 1) * cols]);
                    ml += p_len;
                    p16_idx += 1;
                } else if rem > 4 {
                    pack_x_panel_int4(x_batch, cols, ml, rem, n_g, &mut x_pack_8[..cols]);
                    ml += rem;
                } else {
                    pack_x_panel_int4(x_batch, cols, ml, rem, n_g, &mut x_pack_4[..cols]);
                    ml += rem;
                }
            }
            (q4.rows, cols)
        }
    };

    let dequant_row = |row_idx: usize, dst: &mut [f32]| match q {
        QLinear::Int8(q8) => dequant_i8_row_to_f32(&data[q8.w_off + row_idx * cols..q8.w_off + (row_idx + 1) * cols], q8.scales[row_idx], dst),
        QLinear::Int4G64(q4) => dequant_q4_row_to_f32(&data[q4.w_off..q4.w_off + q4.w_len], q4, row_idx, dst),
    };

    let mut r = 0usize;
    while r + 4 <= rows {
        let (w0, rest) = w_f32_buf[..4 * cols].split_at_mut(cols);
        let (w1, rest) = rest.split_at_mut(cols);
        let (w2, w3) = rest.split_at_mut(cols);
        dequant_row(r, w0);
        dequant_row(r + 1, w1);
        dequant_row(r + 2, w2);
        dequant_row(r + 3, w3);
        eval_4rows_on_panels(w0, w1, w2, w3, x_pack_16, x_pack_8, x_pack_4, cols, m_nodes, [0.0; 4], |a0, a1, a2, a3, ml, pl, _| {
            store_4rows_slice(a0, a1, a2, a3, out_batch, ml, pl, rows, r, accumulate);
        });
        r += 4;
    }
    while r < rows {
        let w0 = &mut w_f32_buf[..cols];
        dequant_row(r, w0);
        eval_1row_on_panels(w0, x_pack_16, x_pack_8, x_pack_4, cols, m_nodes, 0.0, |acc, ml, pl, _| {
            store_1row_slice(acc, out_batch, ml, pl, rows, r, accumulate);
        });
        r += 1;
    }
}

#[inline]
fn rms_norm(x: &[f32], norm_w: &[f32], rms_eps: f32, out: &mut [f32]) {
    let inv_rms = 1.0f32 / ((dot_f32(x, x) / (x.len() as f32)) + rms_eps).sqrt();
    for ((dst, &v), &w) in out.iter_mut().zip(x.iter()).zip(norm_w.iter()) {
        *dst = v * inv_rms * w;
    }
}

#[inline]
fn rms_norm_in_place(x: &mut [f32], norm_w: &[f32], rms_eps: f32) {
    let inv_rms = 1.0f32 / ((dot_f32(x, x) / (x.len() as f32)) + rms_eps).sqrt();
    for (v, &w) in x.iter_mut().zip(norm_w.iter()) {
        *v = *v * inv_rms * w;
    }
}

#[inline]
fn common_prefix_len(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

struct PreparedSeq {
    tokens: Vec<u16>,
    ctx_len: usize,
}

impl TinyTransformerLm {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = match MmapBytes::open_mmap(path) {
            Ok(mapped) => mapped,
            Err(e1) => MmapBytes::from_vec(fs::read(path).map_err(|e2| {
                format!("Failed reading neural file {} (mmap: {e1}; read: {e2})", path.display())
            })?),
        };
        Self::from_mmap_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> { Self::from_mmap_bytes(MmapBytes::from_vec(data)) }
    pub fn is_mmap(&self) -> bool { self.data.is_mapped() }
    pub fn format_tag(&self) -> &'static str { if self.is_bpe() { "TGRNN02" } else { "TGRNN01" } }
    pub fn top_k_rerank(&self) -> usize { self.top_k_rerank }
    pub fn set_exact_log_z(&mut self, exact: bool) { self.exact_log_z = exact; }
    pub fn exact_log_z(&self) -> bool { self.exact_log_z }
    pub fn is_bpe(&self) -> bool { (self.arch_flags & FLAG_BPE_TOKENIZER) != 0 }
    pub fn bos_id(&self) -> u16 { self.bos_id }
    pub fn eos_id(&self) -> u16 { self.eos_id }
    pub fn bos_first_tok_scale(&self) -> f32 { self.bos_first_tok_scale }

    #[inline]
    pub fn active_fusion_params(&self, has_fivegram: bool, is_2code_cruise: bool) -> NeuralFusionParams {
        self.regimes[if !has_fivegram { 0 } else if is_2code_cruise { 2 } else { 1 }]
    }

    pub fn count_candidate_tokens(&self, candidate: &str) -> usize {
        let (mut norm_buf, mut toks) = (String::new(), Vec::new());
        self.tokenize_text_with_buf(candidate, &mut norm_buf, &mut toks);
        toks.len()
    }

    pub fn set_bos_first_tok_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.bos_first_tok_scale = scale.clamp(0.0, 2.0);
        }
    }

    pub fn override_params(&mut self, alpha: Option<f32>, eos_w: Option<f32>, gate_tau: Option<f32>) {
        for r in &mut self.regimes {
            if let Some(a) = alpha.filter(|v| v.is_finite()) { r.alpha = a; }
            if let Some(e) = eos_w.filter(|v| v.is_finite()) { r.eos_w = e; }
            if let Some(g) = gate_tau.filter(|v| v.is_finite()) { r.gate_tau = g; }
        }
    }

    pub fn override_fusion_params(
        &mut self,
        lambda_s1: Option<f32>,
        char_gamma: Option<f32>,
        backoff_gate_boost: Option<f32>,
    ) {
        for r in &mut self.regimes {
            if let Some(l) = lambda_s1.filter(|v| v.is_finite()) { r.lambda_s1 = l.clamp(0.0, 1.0); }
            if let Some(g) = char_gamma.filter(|v| v.is_finite()) { r.char_gamma = g; }
            if let Some(b) = backoff_gate_boost.filter(|v| v.is_finite()) { r.backoff_gate_boost = b; }
        }
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < HEADER_SIZE {
            return Err("Invalid TGRNN magic header (file smaller than 256B header)".to_string());
        }
        let version = rd_u32(d, 8);
        let is_v2 = match (&d[0..8], version) {
            (m, VERSION) if m == MAGIC => false,
            (m, VERSION_V2) if m == MAGIC_V2 => true,
            _ => return Err(format!("Invalid TGRNN magic/version: magic={:?}, version={version}", &d[0..8])),
        };
        if rd_u32(d, 12) as usize != HEADER_SIZE
            || usize::try_from(rd_u64(d, 16)).ok() != Some(d.len())
        {
            return Err("TGRNN header_size / file size mismatch".to_string());
        }

        let (vocab_size, d_model, n_layers) = (rd_u32(d, 24) as usize, rd_u32(d, 28) as usize, rd_u32(d, 32) as usize);
        let (n_heads, n_kv_heads, d_ff, max_seq_len) = (
            rd_u32(d, 36) as usize, rd_u32(d, 40) as usize, rd_u32(d, 44) as usize, rd_u32(d, 48) as usize,
        );
        let (rope_theta, rms_eps, top_k_rerank) = (rd_f32(d, 52), rd_f32(d, 56), rd_u32(d, 60) as usize);
        let max_vocab = if is_v2 { 65_535 } else { 65_536 };
        if !(6..=max_vocab).contains(&vocab_size)
            || !(1..=32).contains(&n_layers)
            || n_heads == 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || d_model == 0
            || d_ff == 0
            || !(8..=512).contains(&max_seq_len)
            || !rope_theta.is_finite()
            || rope_theta <= 0.0
            || !rms_eps.is_finite()
            || rms_eps <= 0.0
            || top_k_rerank < 2
        {
            return Err("Invalid TGRNN architecture dimensions or hyperparameters".to_string());
        }

        let vocab_offset = usize::try_from(rd_u64(d, 88)).map_err(|_| "Invalid TGRNN vocab_offset".to_string())?;
        let vocab_bytes = usize::try_from(rd_u64(d, 96)).map_err(|_| "Invalid TGRNN vocab_bytes".to_string())?;
        let weights_offset = usize::try_from(rd_u64(d, 104)).map_err(|_| "Invalid TGRNN weights_offset".to_string())?;
        let weights_bytes = usize::try_from(rd_u64(d, 112)).map_err(|_| "Invalid TGRNN weights_bytes".to_string())?;

        let hdr_floats: [f32; 15] = [
            rd_f32(d, 64), rd_f32(d, 68), rd_f32(d, 72),
            rd_f32(d, 76), rd_f32(d, 80), rd_f32(d, 84),
            rd_f32(d, 120), rd_f32(d, 124), rd_f32(d, 128),
            rd_f32(d, 132), rd_f32(d, 136), rd_f32(d, 140),
            rd_f32(d, 144), rd_f32(d, 148), rd_f32(d, 152),
        ];
        let hdr_5g2_ext = [rd_f32(d, 156), rd_f32(d, 160), rd_f32(d, 164)];
        if hdr_floats.iter().chain(hdr_5g2_ext.iter()).any(|v| !v.is_finite()) {
            return Err("Invalid TGRNN non-finite fusion parameter".to_string());
        }

        let [a3, e3, g3, a5, e5, g5, ra52, re52, rg52, l3, m3, b3, l5, m5, b5] = hdr_floats;
        let [l52, m52, b52] = hdr_5g2_ext;
        let (a52, e52, g52) = if ra52 == 0.0 && rg52 == 0.0 { (a5, e5, g5) } else { (ra52, re52, rg52) };
        let ((lam3, gam3, bo3), (lam5, gam5, bo5), (lam52, gam52, bo52)) =
            if [l3, m3, b3, l5, m5, b5, l52, m52, b52].into_iter().all(|v| v == 0.0) {
                if n_layers >= 2 && d_model >= 64 {
                    ((0.20, 0.04, 0.00), (0.15, 0.04, 1.10), (0.00, 0.00, 0.00))
                } else {
                    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                }
            } else {
                let s52 = if l52 == 0.0 && m52 == 0.0 && b52 == 0.0 { (l5, m5, b5) } else { (l52, m52, b52) };
                ((l3, m3, b3), (l5, m5, b5), s52)
            };
        let regimes = [
            NeuralFusionParams { alpha: a3, lambda_s1: lam3, char_gamma: gam3, eos_w: e3, gate_tau: g3, backoff_gate_boost: bo3 },
            NeuralFusionParams { alpha: a5, lambda_s1: lam5, char_gamma: gam5, eos_w: e5, gate_tau: g5, backoff_gate_boost: bo5 },
            NeuralFusionParams { alpha: a52, lambda_s1: lam52, char_gamma: gam52, eos_w: e52, gate_tau: g52, backoff_gate_boost: bo52 },
        ];

        let (head_dim, arch_flags, merges_offset, merges_bytes, merges_count, bos_id, eos_id, bos_first_tok_scale) =
            if is_v2 {
                let exp_hd = rd_u32(d, 168) as usize;
                let hd = if exp_hd > 0 {
                    exp_hd
                } else if d_model % n_heads == 0 {
                    d_model / n_heads
                } else {
                    return Err("Invalid TGRNN02 d_model % n_heads != 0".to_string());
                };
                let flags = rd_u32(d, 172);
                if hd % 2 != 0 || !(2..=256).contains(&hd) || (flags & !KNOWN_ARCH_FLAGS_MASK) != 0 {
                    return Err("Invalid TGRNN02 head_dim or arch_flags".to_string());
                }
                let m_off = usize::try_from(rd_u64(d, 176)).map_err(|_| "Invalid merges_offset".to_string())?;
                let m_bytes = usize::try_from(rd_u64(d, 184)).map_err(|_| "Invalid merges_bytes".to_string())?;
                let m_count = rd_u32(d, 192) as usize;
                let (b_id, e_id, raw_bs) = (rd_u16(d, 196), rd_u16(d, 198), rd_f32(d, 200));
                if usize::from(b_id) >= vocab_size || usize::from(e_id) >= vocab_size || !raw_bs.is_finite() {
                    return Err("Invalid TGRNN02 bos/eos/bos_scale".to_string());
                }
                let bos_scale = if raw_bs == 0.0 { 1.0 } else { raw_bs.clamp(0.0, 2.0) };
                (hd, flags, m_off, m_bytes, m_count, b_id, e_id, bos_scale)
            } else {
                if d_model % n_heads != 0 {
                    return Err("Invalid TGRNN01 d_model % n_heads != 0".to_string());
                }
                let hd = d_model / n_heads;
                if hd == 0 || hd % 2 != 0 || hd > 128 {
                    return Err(format!("Invalid TGRNN01 head_dim: {hd}"));
                }
                (hd, 0u32, 0usize, 0usize, 0usize, BOS_ID, EOS_ID, 1.0f32)
            };

        let vocab_end = vocab_offset.checked_add(vocab_bytes).ok_or_else(|| "TGRNN vocab overflow".to_string())?;
        let weights_end = weights_offset.checked_add(weights_bytes).ok_or_else(|| "TGRNN weights overflow".to_string())?;
        if vocab_offset < HEADER_SIZE || vocab_end > d.len() || weights_offset < HEADER_SIZE || weights_end > d.len() {
            return Err("Invalid TGRNN vocab/weights bounds".to_string());
        }

        let use_bpe = (arch_flags & FLAG_BPE_TOKENIZER) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let use_int4_g64 = (arch_flags & FLAG_LAYER_INT4_G64) != 0;
        let no_lm_bias = (arch_flags & FLAG_NO_LM_BIAS) != 0;

        let vb = &d[vocab_offset..vocab_end];
        let bmp_init = if use_bpe { u16::MAX } else { UNK_ID };
        let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> =
            vec![bmp_init; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
        let mut ext_cp2id = HashMap::new();
        let mut byte_to_id = [u16::MAX; 256];
        let mut bpe_merges = HashMap::new();
        let mut vpos = 0usize;

        for id in 0..vocab_size {
            let len_end = vpos.checked_add(2).filter(|&e| e <= vb.len()).ok_or_else(|| "Truncated TGRNN vocab".to_string())?;
            let len = rd_u16(vb, vpos) as usize;
            let tok_end = len_end.checked_add(len).filter(|&e| e <= vb.len()).ok_or_else(|| "Truncated TGRNN vocab token".to_string())?;
            let raw_bytes = &vb[len_end..tok_end];
            vpos = tok_end;
            let tid = id as u16;

            if use_bpe {
                if len == 1 && tid != bos_id && tid != eos_id && byte_to_id[raw_bytes[0] as usize] == u16::MAX {
                    byte_to_id[raw_bytes[0] as usize] = tid;
                }
                if tid != bos_id && tid != eos_id {
                    if let Ok(tok_str) = std::str::from_utf8(raw_bytes) {
                        let mut chars = tok_str.chars();
                        if let (Some(c), None) = (chars.next(), chars.next()) {
                            let cp = c as u32;
                            if cp < BMP_TABLE_LEN as u32 {
                                if bmp_cp2id[cp as usize] == u16::MAX { bmp_cp2id[cp as usize] = tid; }
                            } else {
                                ext_cp2id.entry(cp).or_insert(tid);
                            }
                        }
                    }
                }
            } else {
                let tok_str = std::str::from_utf8(raw_bytes).map_err(|_| "Invalid UTF-8 in TGRNN01 vocab".to_string())?;
                if let Some(&expected) = SPECIAL_TOKENS.get(id) {
                    if tok_str != expected {
                        return Err(format!("TGRNN01 special token mismatch at id {id}"));
                    }
                } else {
                    let mut chars = tok_str.chars();
                    if let (Some(c), None) = (chars.next(), chars.next()) {
                        let cp = c as u32;
                        if cp < BMP_TABLE_LEN as u32 { bmp_cp2id[cp as usize] = tid; } else { ext_cp2id.insert(cp, tid); }
                    }
                }
            }
        }

        if use_bpe {
            if byte_to_id.iter().any(|&tid| usize::from(tid) >= vocab_size) {
                return Err("TGRNN02 BPE vocab missing single-byte token".to_string());
            }
            if merges_count > 0 {
                let expected = merges_count.checked_mul(6).ok_or_else(|| "TGRNN02 merges overflow".to_string())?;
                let merges_end = merges_offset.checked_add(merges_bytes).ok_or_else(|| "TGRNN02 merges bounds overflow".to_string())?;
                if merges_bytes != expected || merges_offset < HEADER_SIZE || merges_end > d.len() {
                    return Err("Invalid TGRNN02 merges table bounds".to_string());
                }
                bpe_merges.reserve(merges_count);
                for rank in 0..merges_count {
                    let off = merges_offset + rank * 6;
                    let (left, right, merged) = (rd_u16(d, off), rd_u16(d, off + 2), rd_u16(d, off + 4));
                    if [left, right, merged].into_iter().any(|t| usize::from(t) >= vocab_size) {
                        return Err("TGRNN02 merge token ID out of range".to_string());
                    }
                    bpe_merges.entry((u32::from(left) << 16) | u32::from(right)).or_insert((rank as u32, merged));
                }
            } else if merges_bytes != 0 {
                return Err("TGRNN02 merges_bytes must be 0 when merges_count=0".to_string());
            }
        }

        let mut wpos = weights_offset;
        let q_dim = n_heads.checked_mul(head_dim).ok_or_else(|| "TGRNN q_dim overflow".to_string())?;
        let kv_dim = n_kv_heads.checked_mul(head_dim).ok_or_else(|| "TGRNN kv_dim overflow".to_string())?;
        let tok_emb = read_qlinear_int8(d, &mut wpos, weights_end, vocab_size, d_model, "tok_emb")?;

        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let attn_norm_w = read_f32_vec(d, &mut wpos, weights_end, d_model, "attn_norm_w")?;
            let w_q = read_layer_qlinear(d, &mut wpos, weights_end, q_dim, d_model, use_int4_g64, "w_q")?;
            let w_k = read_layer_qlinear(d, &mut wpos, weights_end, kv_dim, d_model, use_int4_g64, "w_k")?;
            let w_v = read_layer_qlinear(d, &mut wpos, weights_end, kv_dim, d_model, use_int4_g64, "w_v")?;
            let (q_norm_w, k_norm_w) = if has_qk_norm {
                (Some(read_f32_vec(d, &mut wpos, weights_end, head_dim, "q_norm_w")?), Some(read_f32_vec(d, &mut wpos, weights_end, head_dim, "k_norm_w")?))
            } else {
                (None, None)
            };
            let w_o = read_layer_qlinear(d, &mut wpos, weights_end, d_model, q_dim, use_int4_g64, "w_o")?;
            let ffn_norm_w = read_f32_vec(d, &mut wpos, weights_end, d_model, "ffn_norm_w")?;
            let w_gate = read_layer_qlinear(d, &mut wpos, weights_end, d_ff, d_model, use_int4_g64, "w_gate")?;
            let w_up = read_layer_qlinear(d, &mut wpos, weights_end, d_ff, d_model, use_int4_g64, "w_up")?;
            let w_down = read_layer_qlinear(d, &mut wpos, weights_end, d_model, d_ff, use_int4_g64, "w_down")?;
            layers.push(TransformerLayer { attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, ffn_norm_w, w_gate, w_up, w_down });
        }

        let final_norm_w = read_f32_vec(d, &mut wpos, weights_end, d_model, "final_norm_w")?;
        let lm_head = if tied_lm_head { None } else { Some(read_qlinear_int8(d, &mut wpos, weights_end, vocab_size, d_model, "lm_head")?) };
        let lm_bias = if no_lm_bias { Vec::new() } else { read_f32_vec(d, &mut wpos, weights_end, vocab_size, "lm_bias")? };
        let snlm_w_z = read_f32_vec(d, &mut wpos, weights_end, d_model, "snlm_w_z")?;
        let snlm_b_z = read_f32_vec(d, &mut wpos, weights_end, 1, "snlm_b_z")?[0];

        if wpos > weights_end || weights_end - wpos > MAX_WEIGHTS_TRAILING_PAD {
            return Err("TGRNN weights size mismatch".to_string());
        }

        // Pre-fault 4 KB mmap PTEs for interactive-sized models (<= 64 MB) at load time.
        if d.len() <= 64 * 1024 * 1024 {
            let touch = d[weights_offset..weights_end].iter().step_by(4096).fold(0u8, |acc, &b| acc ^ b);
            std::hint::black_box(touch);
        }

        let half = head_dim / 2;
        let mut cos_table = Vec::with_capacity(max_seq_len * half);
        let mut sin_table = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            for i in 0..half {
                let angle = (pos as f32) / rope_theta.powf((2 * i) as f32 / head_dim as f32);
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }

        Ok(Self {
            data, vocab_size, d_model, n_layers, n_heads, n_kv_heads, head_dim, d_ff, max_seq_len,
            rope_theta, rms_eps, top_k_rerank, regimes, arch_flags, bos_id, eos_id, bos_first_tok_scale,
            byte_to_id, bpe_merges, bmp_cp2id, ext_cp2id, cos_table, sin_table, tok_emb, layers,
            final_norm_w, lm_head, lm_bias, snlm_w_z, snlm_b_z,
            exact_log_z: (arch_flags & FLAG_EXACT_LOG_Z) != 0,
        })
    }

    #[inline]
    pub fn cp_to_id(&self, cp: u32) -> u16 {
        let unmapped = if self.is_bpe() { u16::MAX } else { UNK_ID };
        if cp < BMP_TABLE_LEN as u32 { self.bmp_cp2id[cp as usize] } else { self.ext_cp2id.get(&cp).copied().unwrap_or(unmapped) }
    }

    #[inline]
    pub fn contains_unk_cjk(&self, text: &str) -> bool {
        let unmapped = if self.is_bpe() { u16::MAX } else { UNK_ID };
        text.chars().any(|ch| {
            let cp = ch as u32;
            matches!(cp, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x323AF)
                && self.cp_to_id(cp) == unmapped
        })
    }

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
        out.extend(norm_buf.as_bytes().iter().map(|&b| self.byte_to_id[b as usize]));
        if !self.bpe_merges.is_empty() {
            while out.len() - start_idx >= 2 {
                let (mut best_rank, mut best_idx, mut best_merged) = (u32::MAX, usize::MAX, 0u16);
                for i in start_idx..(out.len() - 1) {
                    let key = (u32::from(out[i]) << 16) | u32::from(out[i + 1]);
                    if let Some(&(rank, merged)) = self.bpe_merges.get(&key) {
                        if best_idx == usize::MAX || rank < best_rank {
                            (best_rank, best_idx, best_merged) = (rank, i, merged);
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
                while chars.peek().is_some_and(|n| n.is_ascii_alphanumeric() || matches!(n, '_' | '.' | '-')) {
                    chars.next();
                }
                out.push(EN_ID);
            } else if c.is_ascii_digit() {
                while chars.peek().is_some_and(|n| n.is_ascii_digit()) {
                    chars.next();
                }
                if chars.peek() == Some(&'.') {
                    let mut la = chars.clone();
                    la.next();
                    if la.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                        chars.next();
                        while chars.peek().is_some_and(|n| n.is_ascii_digit()) {
                            chars.next();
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
        self.tokenize_text_with_buf(committed_history, &mut scratch.norm_buf, &mut scratch.hist_tokens);
        scratch.base_ctx.clear();
        if scratch.hist_tokens.len() < MAX_HIST_TOKENS {
            scratch.base_ctx.push(self.bos_id);
            scratch.base_ctx.extend_from_slice(&scratch.hist_tokens);
        } else {
            scratch.base_ctx.extend_from_slice(&scratch.hist_tokens[scratch.hist_tokens.len() - MAX_HIST_TOKENS..]);
        }
    }

    fn prepare_sequence(&self, base_ctx: &[u16], cand_tokens: &[u16], include_eos: bool) -> PreparedSeq {
        let target_len = cand_tokens.len() + usize::from(include_eos);
        let max_seq = self.max_seq_len;
        let (ctx_slice, drop_target_left) = if base_ctx.len() + target_len <= max_seq {
            (base_ctx, 0)
        } else if target_len < max_seq {
            (&base_ctx[base_ctx.len().saturating_sub(max_seq - target_len)..], 0)
        } else {
            (&base_ctx[base_ctx.len().saturating_sub(1)..], target_len - (max_seq - 1))
        };

        let mut tokens = Vec::with_capacity(ctx_slice.len().max(1) + target_len.saturating_sub(drop_target_left));
        if ctx_slice.is_empty() {
            tokens.push(self.bos_id);
        } else {
            tokens.extend_from_slice(ctx_slice);
        }
        let ctx_len = tokens.len();
        if drop_target_left < cand_tokens.len() {
            tokens.extend_from_slice(&cand_tokens[drop_target_left..]);
        }
        if include_eos {
            tokens.push(self.eos_id);
        }
        PreparedSeq { tokens, ctx_len }
    }

    #[inline]
    fn apply_rope(&self, buf: &mut [f32], num_heads: usize, pos: usize) {
        let (head_dim, half) = (self.head_dim, self.head_dim / 2);
        let cos = &self.cos_table[pos * half..(pos + 1) * half];
        let sin = &self.sin_table[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let head = &mut buf[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let (v0, v1, c, s) = (head[i], head[i + half], cos[i], sin[i]);
                head[i] = v0 * c - v1 * s;
                head[i + half] = v1 * c + v0 * s;
            }
        }
    }

    #[inline]
    fn lm_head_ref(&self) -> &QLinearInt8 { self.lm_head.as_ref().unwrap_or(&self.tok_emb) }

    #[inline]
    fn raw_token_logit(&self, h_final: &[f32], next_token_id: u16) -> f32 {
        let id = (next_token_id as usize).min(self.vocab_size - 1);
        let head = self.lm_head_ref();
        let row = &self.data.as_slice()[head.w_off + id * self.d_model..head.w_off + (id + 1) * self.d_model];
        let bias = if self.lm_bias.is_empty() { 0.0 } else { self.lm_bias[id] };
        dot_i8_f32(row, h_final) * head.scales[id] + bias
    }

    fn compute_exact_log_z(&self, h_final: &[f32]) -> f32 {
        let head = self.lm_head_ref();
        let w_all = &self.data.as_slice()[head.w_off..head.w_off + head.w_len];
        let (cols, has_bias) = (self.d_model, !self.lm_bias.is_empty());
        let (mut max_logit, mut sum_exp) = (f32::NEG_INFINITY, 0.0f64);
        for (r, &scale) in head.scales.iter().enumerate() {
            let z = dot_i8_f32(&w_all[r * cols..(r + 1) * cols], h_final) * scale
                + if has_bias { self.lm_bias[r] } else { 0.0 };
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
        let head = self.lm_head_ref();
        let w_all = &self.data.as_slice()[head.w_off..head.w_off + head.w_len];
        let (cols, vocab_size, has_bias) = (self.d_model, self.vocab_size, !self.lm_bias.is_empty());

        let m_pad16 = m_scored.div_ceil(16) * 16;
        grow(&mut scratch.x_pack_16, ((m_scored / 16) + 1) * cols, [0.0; 16]);
        grow(&mut scratch.x_pack_8, cols, [0.0; 8]);
        grow(&mut scratch.x_pack_4, cols, [0.0; 4]);
        grow(&mut scratch.w_f32_buf, 4 * cols, 0.0);
        grow(&mut scratch.logz_max, m_pad16, -1e30);
        grow(&mut scratch.logz_sum, m_pad16, 0.0);
        scratch.logz_max[..m_pad16].fill(-1e30);
        scratch.logz_sum[..m_pad16].fill(0.0);

        let p16_count = {
            let (nids, hf) = (&scratch.scored_nids, &scratch.tree_hf);
            pack_contiguous_panels(m_scored, cols, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, |m| {
                &hf[nids[m] * cols..(nids[m] + 1) * cols]
            })
        };

        let (x16, x8, x4) = (&scratch.x_pack_16[..p16_count * cols], &scratch.x_pack_8[..cols], &scratch.x_pack_4[..cols]);
        let w_buf = &mut scratch.w_f32_buf[..4 * cols];
        let (max_all, sum_all) = (&mut scratch.logz_max[..m_pad16], &mut scratch.logz_sum[..m_pad16]);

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
                for (i, w) in [w0, w1, w2, w3].into_iter().enumerate() {
                    dequant_i8_row_to_f32(&w_all[(v0 + i) * cols..(v0 + i + 1) * cols], head.scales[v0 + i], w);
                }
                let [w0, rest] = { let (a, b) = w_buf.split_at(cols); [a, b] };
                let (w1, rest) = rest.split_at(cols);
                let (w2, w3) = rest.split_at(cols);
                let biases = std::array::from_fn(|i| if has_bias { self.lm_bias[v0 + i] } else { 0.0 });
                eval_4rows_on_panels(w0, w1, w2, w3, x16, x8, x4, cols, m_scored, biases, |a0, a1, a2, a3, m, _, w| {
                    update_online_lse_4_slice(a0, a1, a2, a3, &mut max_all[m..m + w], &mut sum_all[m..m + w]);
                });
                vr += 4;
            }
            while vr < v_len {
                let v0 = v_base + vr;
                let w0 = &mut w_buf[..cols];
                dequant_i8_row_to_f32(&w_all[v0 * cols..(v0 + 1) * cols], head.scales[v0], w0);
                let b0 = if has_bias { self.lm_bias[v0] } else { 0.0 };
                eval_1row_on_panels(w0, x16, x8, x4, cols, m_scored, b0, |acc, m, _, w| {
                    update_online_lse_1_slice(acc, &mut max_all[m..m + w], &mut sum_all[m..m + w]);
                });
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
    fn step_ln_prob_with_cached_z(&self, h_final: &[f32], next_token_id: u16, cached_log_z: &mut f32, use_exact_log_z: bool) -> f64 {
        let raw_logit = self.raw_token_logit(h_final, next_token_id);
        let log_z = if cached_log_z.is_finite() {
            *cached_log_z
        } else {
            let z = if use_exact_log_z { self.compute_exact_log_z(h_final) } else { dot_f32(&self.snlm_w_z, h_final) + self.snlm_b_z };
            *cached_log_z = z;
            z
        };
        f64::from(raw_logit - log_z)
    }

    fn forward_prefix_tree(
        &self, m_nodes: usize, reuse_nodes: usize, save_len: usize, scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        if m_nodes == 0 {
            return Some(());
        }
        scratch.ensure_tree_capacity(self, m_nodes);

        let d = self.data.as_slice();
        let (d_model, d_ff, head_dim) = (self.d_model, self.d_ff, self.head_dim);
        let (n_heads, n_kv_heads) = (self.n_heads, self.n_kv_heads);
        let (q_dim, kv_dim, kv_group) = (n_heads * head_dim, n_kv_heads * head_dim, n_heads / n_kv_heads);
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let delta_m = m_nodes - reuse_nodes;

        if delta_m > 0 {
            for m in reuse_nodes..m_nodes {
                let tid = (scratch.tree_tokens[m] as usize).min(self.vocab_size - 1);
                let emb_row = &d[self.tok_emb.w_off + tid * d_model..self.tok_emb.w_off + (tid + 1) * d_model];
                dequant_i8_row_to_f32(
                    emb_row,
                    self.tok_emb.scales[tid],
                    &mut scratch.tree_x[m * d_model..(m + 1) * d_model],
                );
            }

            let mut anc_buf = [0usize; 512];
            for (l, layer) in self.layers.iter().enumerate() {
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    return None;
                }
                let l_kv_base = l * self.max_seq_len * kv_dim;
                if reuse_nodes > 0 {
                    scratch.tree_k[..reuse_nodes * kv_dim]
                        .copy_from_slice(&scratch.kv_root_k[l_kv_base..l_kv_base + reuse_nodes * kv_dim]);
                    scratch.tree_v[..reuse_nodes * kv_dim]
                        .copy_from_slice(&scratch.kv_root_v[l_kv_base..l_kv_base + reuse_nodes * kv_dim]);
                }

                for m in reuse_nodes..m_nodes {
                    rms_norm(
                        &scratch.tree_x[m * d_model..(m + 1) * d_model],
                        &layer.attn_norm_w,
                        self.rms_eps,
                        &mut scratch.tree_h[m * d_model..(m + 1) * d_model],
                    );
                }

                let h_new = &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model];
                qlinear_matmul_batch(d, &layer.w_q, h_new, delta_m, &mut scratch.tree_q[reuse_nodes * q_dim..m_nodes * q_dim], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);
                qlinear_matmul_batch(d, &layer.w_k, h_new, delta_m, &mut scratch.tree_k[reuse_nodes * kv_dim..m_nodes * kv_dim], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);
                qlinear_matmul_batch(d, &layer.w_v, h_new, delta_m, &mut scratch.tree_v[reuse_nodes * kv_dim..m_nodes * kv_dim], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);

                for m in reuse_nodes..m_nodes {
                    let pos = scratch.tree_pos[m];
                    let q_m = &mut scratch.tree_q[m * q_dim..(m + 1) * q_dim];
                    if let Some(qnw) = layer.q_norm_w.as_deref() {
                        for h in 0..n_heads {
                            rms_norm_in_place(&mut q_m[h * head_dim..(h + 1) * head_dim], qnw, self.rms_eps);
                        }
                    }
                    self.apply_rope(q_m, n_heads, pos);

                    let k_m = &mut scratch.tree_k[m * kv_dim..(m + 1) * kv_dim];
                    if let Some(knw) = layer.k_norm_w.as_deref() {
                        for h in 0..n_kv_heads {
                            rms_norm_in_place(&mut k_m[h * head_dim..(h + 1) * head_dim], knw, self.rms_eps);
                        }
                    }
                    self.apply_rope(k_m, n_kv_heads, pos);
                }

                if save_len > reuse_nodes {
                    scratch.kv_root_k[l_kv_base + reuse_nodes * kv_dim..l_kv_base + save_len * kv_dim]
                        .copy_from_slice(&scratch.tree_k[reuse_nodes * kv_dim..save_len * kv_dim]);
                    scratch.kv_root_v[l_kv_base + reuse_nodes * kv_dim..l_kv_base + save_len * kv_dim]
                        .copy_from_slice(&scratch.tree_v[reuse_nodes * kv_dim..save_len * kv_dim]);
                }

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
                        let kvh_off = (qh / kv_group) * head_dim;
                        let q_head = &q_m[qh * head_dim..(qh + 1) * head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for (s_slot, &anc_id) in scores.iter_mut().zip(ancs.iter()) {
                            let k_base = anc_id * kv_dim + kvh_off;
                            let s = dot_f32(q_head, &scratch.tree_k[k_base..k_base + head_dim]) * attn_scale;
                            *s_slot = s;
                            max_s = max_s.max(s);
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
                            for (dst, &vv) in out_head.iter_mut().zip(scratch.tree_v[v_base..v_base + head_dim].iter()) {
                                *dst = fma_f32(w, vv, *dst);
                            }
                        }
                    }
                }

                qlinear_matmul_batch(d, &layer.w_o, &scratch.tree_attn[reuse_nodes * q_dim..m_nodes * q_dim], delta_m, &mut scratch.tree_x[reuse_nodes * d_model..m_nodes * d_model], true, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);

                for m in reuse_nodes..m_nodes {
                    rms_norm(
                        &scratch.tree_x[m * d_model..(m + 1) * d_model],
                        &layer.ffn_norm_w,
                        self.rms_eps,
                        &mut scratch.tree_h[m * d_model..(m + 1) * d_model],
                    );
                }

                let h_ffn = &scratch.tree_h[reuse_nodes * d_model..m_nodes * d_model];
                qlinear_matmul_batch(d, &layer.w_gate, h_ffn, delta_m, &mut scratch.tree_gate[reuse_nodes * d_ff..m_nodes * d_ff], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);
                qlinear_matmul_batch(d, &layer.w_up, h_ffn, delta_m, &mut scratch.tree_up[reuse_nodes * d_ff..m_nodes * d_ff], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);
                swiglu_in_place(&mut scratch.tree_gate[reuse_nodes * d_ff..m_nodes * d_ff], &scratch.tree_up[reuse_nodes * d_ff..m_nodes * d_ff]);
                qlinear_matmul_batch(d, &layer.w_down, &scratch.tree_gate[reuse_nodes * d_ff..m_nodes * d_ff], delta_m, &mut scratch.tree_x[reuse_nodes * d_model..m_nodes * d_model], true, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf);
            }
        }

        if reuse_nodes > 0 {
            scratch.tree_hf[..reuse_nodes * d_model].copy_from_slice(&scratch.kv_root_hf[..reuse_nodes * d_model]);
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
            scratch.kv_root_tokens.extend_from_slice(&scratch.tree_tokens[reuse_nodes..save_len]);
        }
        Some(())
    }

    pub fn score_candidates_shared_prefix_cancellable<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S], include_eos: bool, scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        self.score_candidates_shared_prefix_with_mode(committed_history, candidates, include_eos, self.exact_log_z, scratch, cancel)
    }

    pub fn score_candidates_shared_prefix_exact_z<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S], include_eos: bool, scratch: &mut NeuralScratch,
    ) -> Vec<(f64, f64)> {
        self.score_candidates_shared_prefix_with_mode(committed_history, candidates, include_eos, true, scratch, None)
            .expect("uncancellable neural scoring cannot abort")
    }

    fn score_candidates_shared_prefix_with_mode<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S], include_eos: bool, use_exact_z: bool,
        scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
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
            self.tokenize_text_with_buf(cand.as_ref(), &mut scratch.norm_buf, &mut scratch.cand_tokens_tmp);
            if scratch.cand_tokens_tmp.is_empty() {
                prepared.push(None);
            } else {
                prepared.push(Some(self.prepare_sequence(&scratch.base_ctx, &scratch.cand_tokens_tmp, include_eos)));
                order.push(i);
            }
        }
        if order.is_empty() {
            return Some(results);
        }

        order.sort_by(|&a, &b| {
            let ta = &prepared[a].as_ref().unwrap().tokens;
            let tb = &prepared[b].as_ref().unwrap().tokens;
            let la = common_prefix_len(&scratch.kv_root_tokens, &ta[..ta.len() - 1]);
            let lb = common_prefix_len(&scratch.kv_root_tokens, &tb[..tb.len() - 1]);
            lb.cmp(&la).then_with(|| ta.cmp(tb))
        });

        let scale_bos_first = scratch.hist_tokens.is_empty() && (self.bos_first_tok_scale - 1.0).abs() > 1e-6;
        let bos_scale = f64::from(self.bos_first_tok_scale);

        scratch.tree_tokens.clear();
        scratch.tree_pos.clear();
        scratch.tree_parent.clear();
        scratch.seq_node_ids.clear();
        scratch.seq_node_offsets.clear();
        scratch.seq_node_offsets.resize(n, (0, 0));

        let (mut active_tokens, mut active_nodes, mut active_len) = ([0u16; 512], [0usize; 512], 0usize);
        for &idx in &order {
            let seq = &prepared[idx].as_ref().unwrap().tokens;
            let needed_states = seq.len() - 1;
            let lcp = common_prefix_len(&active_tokens[..active_len], &seq[..needed_states]);
            for p in lcp..needed_states {
                let nid = scratch.tree_tokens.len();
                scratch.tree_tokens.push(seq[p]);
                scratch.tree_pos.push(p);
                scratch.tree_parent.push(if p == 0 { usize::MAX } else { active_nodes[p - 1] });
                active_tokens[p] = seq[p];
                active_nodes[p] = nid;
            }
            active_len = needed_states;
            let off = scratch.seq_node_ids.len();
            scratch.seq_node_ids.extend_from_slice(&active_nodes[..needed_states]);
            scratch.seq_node_offsets[idx] = (off, needed_states);
        }

        let m_nodes = scratch.tree_tokens.len();
        let save_len = prepared[order[0]].as_ref().unwrap().tokens.len() - 1;
        let reuse_nodes = common_prefix_len(&scratch.kv_root_tokens, &scratch.tree_tokens[..save_len]);
        scratch.kv_root_tokens.truncate(reuse_nodes);
        self.forward_prefix_tree(m_nodes, reuse_nodes, save_len, scratch, cancel)?;

        if use_exact_z {
            scratch.scored_nids.clear();
            grow(&mut scratch.scored_nid_mark, m_nodes, 0);
            scratch.scored_nid_mark[..m_nodes].fill(0);
            for &idx in &order {
                let score_start = prepared[idx].as_ref().unwrap().ctx_len - 1;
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
            let score_start = prep.ctx_len - 1;
            let (node_off, needed_states) = scratch.seq_node_offsets[idx];
            let (mut cand_ll, mut eos_lp) = (0.0f64, 0.0f64);
            for p in score_start..needed_states {
                let nid = scratch.seq_node_ids[node_off + p];
                let h_final = &scratch.tree_hf[nid * d_model..(nid + 1) * d_model];
                let lp = self.step_ln_prob_with_cached_z(
                    h_final,
                    prep.tokens[p + 1],
                    &mut scratch.tree_log_z[nid],
                    use_exact_z,
                );
                let is_eos_step = include_eos && p + 1 == needed_states;
                cand_ll += if scale_bos_first && p == score_start && !is_eos_step { lp * bos_scale } else { lp };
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
        pub d_model: usize, pub n_layers: usize, pub n_heads: usize, pub n_kv_heads: usize,
        pub d_ff: usize, pub max_seq_len: usize, pub top_k_rerank: usize,
        pub alpha_3g: f32, pub eos_w_3g: f32, pub gate_tau_3g: f32,
        pub alpha_5g: f32, pub eos_w_5g: f32, pub gate_tau_5g: f32,
        pub alpha_5g_2code: f32, pub eos_w_5g_2code: f32, pub gate_tau_5g_2code: f32,
    }

    impl Default for SyntheticConfig {
        fn default() -> Self {
            Self {
                d_model: 16, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 24, max_seq_len: 32,
                top_k_rerank: 8, alpha_3g: 0.35, eos_w_3g: 0.15, gate_tau_3g: 3.0,
                alpha_5g: 0.25, eos_w_5g: 0.10, gate_tau_5g: 2.0,
                alpha_5g_2code: 0.0, eos_w_5g_2code: 0.0, gate_tau_5g_2code: 0.0,
            }
        }
    }

    pub(super) fn push_align4(buf: &mut Vec<u8>) {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    }

    pub(super) fn push_f32_vec(buf: &mut Vec<u8>, vals: &[f32]) {
        push_align4(buf);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub(super) fn next_lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    pub(super) fn push_i8_mat(buf: &mut Vec<u8>, seed: &mut u64, rows: usize, cols: usize, mag: f32, zero: bool) {
        if zero {
            push_f32_vec(buf, &vec![0.0; rows]);
            buf.resize(buf.len() + rows * cols, 0);
        } else {
            let scales: Vec<f32> = (0..rows)
                .map(|_| (0.5 + ((next_lcg(seed) >> 40) as f32) / ((1u64 << 24) as f32)) * mag)
                .collect();
            push_f32_vec(buf, &scales);
            for _ in 0..(rows * cols) {
                buf.push(((next_lcg(seed) >> 56) as i8).clamp(-60, 60) as u8);
            }
        }
    }

    pub(super) fn push_i4_mat(buf: &mut Vec<u8>, seed: &mut u64, rows: usize, cols: usize, mag: f32) {
        let total_g = rows * (cols / 64);
        let mut scales = Vec::with_capacity(total_g);
        let mut mins = Vec::with_capacity(total_g);
        for _ in 0..total_g {
            let f1 = ((next_lcg(seed) >> 40) as f32) / ((1u64 << 24) as f32);
            let f2 = ((next_lcg(seed) >> 40) as f32) / ((1u64 << 24) as f32);
            scales.push((0.4 + f1) * mag);
            mins.push(-((0.3 + f2) * 7.5 * mag));
        }
        push_f32_vec(buf, &scales);
        push_f32_vec(buf, &mins);
        for _ in 0..(rows * (cols / 2)) {
            buf.push((next_lcg(seed) >> 56) as u8);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_synthetic_weights(
        buf: &mut Vec<u8>, mut seed: u64, vocab_size: usize, d_model: usize, n_layers: usize,
        q_dim: usize, kv_dim: usize, head_dim: usize, d_ff: usize, arch_flags: u32,
        lm_bias_default: f32, lm_bias_overrides: &[(usize, f32)], snlm_b_z: f32, zero_body: bool,
    ) -> (u64, u64) {
        push_align4(buf);
        let weights_offset = buf.len() as u64;
        let use_int4 = (arch_flags & FLAG_LAYER_INT4_G64) != 0;
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let no_lm_bias = (arch_flags & FLAG_NO_LM_BIAS) != 0;

        push_i8_mat(buf, &mut seed, vocab_size, d_model, 0.02, zero_body);
        let push_l = |out: &mut Vec<u8>, s: &mut u64, r: usize, c: usize| {
            if use_int4 { push_i4_mat(out, s, r, c, 0.015); } else { push_i8_mat(out, s, r, c, 0.015, zero_body); }
        };
        for _ in 0..n_layers {
            push_f32_vec(buf, &vec![1.0; d_model]);
            push_l(buf, &mut seed, q_dim, d_model);
            push_l(buf, &mut seed, kv_dim, d_model);
            push_l(buf, &mut seed, kv_dim, d_model);
            if has_qk_norm {
                let qnw: Vec<f32> = (0..head_dim).map(|i| 0.8 + 0.01 * (i as f32)).collect();
                let knw: Vec<f32> = (0..head_dim).map(|i| 1.1 - 0.005 * (i as f32)).collect();
                push_f32_vec(buf, &qnw);
                push_f32_vec(buf, &knw);
            }
            push_l(buf, &mut seed, d_model, q_dim);
            push_f32_vec(buf, &vec![1.0; d_model]);
            push_l(buf, &mut seed, d_ff, d_model);
            push_l(buf, &mut seed, d_ff, d_model);
            push_l(buf, &mut seed, d_model, d_ff);
        }
        push_f32_vec(buf, &vec![1.0; d_model]);
        if !tied_lm_head {
            push_i8_mat(buf, &mut seed, vocab_size, d_model, 0.02, zero_body);
        }
        if !no_lm_bias {
            let mut lm_bias = vec![lm_bias_default; vocab_size];
            for &(id, val) in lm_bias_overrides {
                if id < vocab_size { lm_bias[id] = val; }
            }
            push_f32_vec(buf, &lm_bias);
        }
        let snlm_w_z: Vec<f32> = if zero_body {
            vec![0.0; d_model]
        } else {
            (0..d_model).map(|_| (((next_lcg(&mut seed) >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.1).collect()
        };
        push_f32_vec(buf, &snlm_w_z);
        push_f32_vec(buf, &[snlm_b_z]);
        (weights_offset, (buf.len() as u64) - weights_offset)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill_common_header(
        buf: &mut [u8], magic: &[u8; 8], version: u32, vocab_size: usize, cfg: &SyntheticConfig,
        rope_theta: f32, rms_eps: f32, vocab_offset: u64, vocab_bytes: u64, weights_offset: u64, weights_bytes: u64,
    ) {
        let total = buf.len() as u64;
        buf[0..8].copy_from_slice(magic);
        for (off, v) in [
            (8, version), (12, HEADER_SIZE as u32), (24, vocab_size as u32), (28, cfg.d_model as u32),
            (32, cfg.n_layers as u32), (36, cfg.n_heads as u32), (40, cfg.n_kv_heads as u32),
            (44, cfg.d_ff as u32), (48, cfg.max_seq_len as u32), (60, cfg.top_k_rerank as u32),
        ] {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(16, total), (88, vocab_offset), (96, vocab_bytes), (104, weights_offset), (112, weights_bytes)] {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [
            (52, rope_theta), (56, rms_eps),
            (64, cfg.alpha_3g), (68, cfg.eos_w_3g), (72, cfg.gate_tau_3g),
            (76, cfg.alpha_5g), (80, cfg.eos_w_5g), (84, cfg.gate_tau_5g),
            (120, cfg.alpha_5g_2code), (124, cfg.eos_w_5g_2code), (128, cfg.gate_tau_5g_2code),
        ] {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    pub(crate) fn build_synthetic_tgrnn01(
        cfg: &SyntheticConfig,
        extra_chars: &[char],
        lm_bias_overrides: &[(usize, f32)],
        zero_body: bool,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_SIZE];
        let vocab_size = SPECIAL_TOKENS.len() + extra_chars.len();
        let vocab_offset = buf.len() as u64;
        for &tok in &SPECIAL_TOKENS {
            buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
            buf.extend_from_slice(tok.as_bytes());
        }
        for &ch in extra_chars {
            let mut tmp = [0u8; 4];
            let b = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;
        let head_dim = cfg.d_model / cfg.n_heads;
        let (weights_offset, weights_bytes) = write_synthetic_weights(
            &mut buf, 0x1234_5678_9abc_def0, vocab_size, cfg.d_model, cfg.n_layers,
            cfg.d_model, cfg.n_kv_heads * head_dim, head_dim, cfg.d_ff, 0,
            -2.0, lm_bias_overrides, 0.25, zero_body,
        );
        fill_common_header(
            &mut buf, MAGIC, VERSION, vocab_size, cfg, 10_000.0, 1e-5,
            vocab_offset, vocab_bytes, weights_offset, weights_bytes,
        );
        buf
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{
        build_synthetic_tgrnn01, fill_common_header, push_align4, push_f32_vec,
        write_synthetic_weights, SyntheticConfig,
    };
    use super::*;

    fn score_one(nn: &TinyTransformerLm, hist: &str, cand: &str, include_eos: bool) -> (f64, f64) {
        score_batch(nn, hist, &[cand], include_eos)[0]
    }

    fn score_batch<S: AsRef<str>>(
        nn: &TinyTransformerLm,
        hist: &str,
        cands: &[S],
        include_eos: bool,
    ) -> Vec<(f64, f64)> {
        nn.score_candidates_shared_prefix_cancellable(hist, cands, include_eos, &mut NeuralScratch::new(), None)
            .expect("uncancellable test score")
    }

    fn single_node_h_final(nn: &TinyTransformerLm, tok_id: u16) -> Vec<f32> {
        let mut sc = NeuralScratch::new();
        sc.tree_tokens.push(tok_id);
        sc.tree_pos.push(0);
        sc.tree_parent.push(usize::MAX);
        nn.forward_prefix_tree(1, 0, 0, &mut sc, None).unwrap();
        sc.tree_hf[..nn.d_model].to_vec()
    }

    fn ref_qlinear_row_dot(data: &[u8], q: &QLinear, r: usize, x: &[f32]) -> f32 {
        match q {
            QLinear::Int8(q8) => {
                let w = &data[q8.w_off + r * q8.cols..q8.w_off + (r + 1) * q8.cols];
                w.iter().zip(x.iter()).map(|(&b, &xv)| (b as i8 as f32) * q8.scales[r] * xv).sum()
            }
            QLinear::Int4G64(q4) => {
                let w_all = &data[q4.w_off..q4.w_off + q4.w_len];
                let row_bytes = q4.cols / 2;
                let mut sum = 0.0f32;
                for g in 0..q4.n_groups {
                    let (s, m) = (q4.scales[r * q4.n_groups + g], q4.mins[r * q4.n_groups + g]);
                    for j in 0..32 {
                        let b = w_all[r * row_bytes + g * 32 + j];
                        sum += (m + s * ((b & 0x0F) as f32)) * x[g * 64 + 2 * j]
                            + (m + s * ((b >> 4) as f32)) * x[g * 64 + 2 * j + 1];
                    }
                }
                sum
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_synthetic_tgrnn02(
        d_model: usize, n_layers: usize, n_heads: usize, n_kv_heads: usize, explicit_head_dim: usize,
        d_ff: usize, arch_flags: u32, bos_first_tok_scale: f32, extra_tokens: &[&[u8]], merges: &[(u16, u16, u16)],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_SIZE];
        let (bos_id, eos_id, vocab_size) = (256u16, 257u16, 258 + extra_tokens.len());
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

        let (merges_offset, merges_bytes, merges_count) = if !merges.is_empty() {
            push_align4(&mut buf);
            let m_off = buf.len() as u64;
            for &(l, r, m) in merges {
                buf.extend_from_slice(&l.to_le_bytes());
                buf.extend_from_slice(&r.to_le_bytes());
                buf.extend_from_slice(&m.to_le_bytes());
            }
            (m_off, (buf.len() as u64) - m_off, merges.len() as u32)
        } else {
            (0, 0, 0)
        };

        let head_dim = if explicit_head_dim > 0 { explicit_head_dim } else { d_model / n_heads };
        let (weights_offset, weights_bytes) = write_synthetic_weights(
            &mut buf, 0x9E37_79B9_7F4A_7C15, vocab_size, d_model, n_layers,
            n_heads * head_dim, n_kv_heads * head_dim, head_dim, d_ff, arch_flags,
            -0.5, &[], 0.3, false,
        );
        let cfg = SyntheticConfig {
            d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len: 64, ..SyntheticConfig::default()
        };
        fill_common_header(
            &mut buf, MAGIC_V2, VERSION_V2, vocab_size, &cfg, 1_000_000.0, 1e-6,
            vocab_offset, vocab_bytes, weights_offset, weights_bytes,
        );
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
    fn test_header_validation_and_corrupt_rejection() {
        let cfg = SyntheticConfig::default();
        let valid = build_synthetic_tgrnn01(&cfg, &['上', '的', '个', '我', '们'], &[], false);
        let nn = TinyTransformerLm::from_bytes(valid.clone()).expect("valid TGRNN01 must load");
        assert_eq!((nn.vocab_size, nn.d_model, nn.n_layers, nn.head_dim, nn.top_k_rerank()), (11, 16, 2, 4, 8));

        let mut truncated = valid.clone();
        truncated.pop();
        assert!(TinyTransformerLm::from_bytes(truncated).is_err());

        let voff = rd_u64(&valid, 88) as usize;
        for &(off, patch) in &[
            (0, b"X".as_slice()),
            (8, &2u32.to_le_bytes()),
            (28, &12u32.to_le_bytes()),
            (40, &3u32.to_le_bytes()),
            (52, &f32::NAN.to_le_bytes()),
            (104, &(u64::MAX - 8).to_le_bytes()),
            (voff + 2, b"X".as_slice()),
        ] {
            let mut corrupt = valid.clone();
            corrupt[off..off + patch.len()].copy_from_slice(patch);
            assert!(TinyTransformerLm::from_bytes(corrupt).is_err());
        }
    }

    #[test]
    fn test_tokenization_contract() {
        let bytes = build_synthetic_tgrnn01(&SyntheticConfig::default(), &['上', '的', '个', '点', '\u{20000}'], &[], true);
        let nn = TinyTransformerLm::from_bytes(bytes).expect("load");

        let mut toks = Vec::new();
        nn.tokenize_text("GitHub 上的 42 个 PR", &mut toks);
        assert_eq!(toks, vec![EN_ID, nn.cp_to_id('上' as u32), nn.cp_to_id('的' as u32), NUM_ID, nn.cp_to_id('个' as u32), EN_ID]);

        toks.clear();
        nn.tokenize_text("v1.2-rc_3\u{3000}3.14 42. \u{20000}好", &mut toks);
        assert_eq!(toks, vec![EN_ID, NUM_ID, NUM_ID, UNK_ID, nn.cp_to_id(0x20000), UNK_ID]);
    }

    #[test]
    fn test_hand_verified_single_layer_numerical_forward() {
        let (d_model, vocab_size) = (4usize, 8usize);
        let mut buf = vec![0u8; HEADER_SIZE];
        let vocab_offset = buf.len() as u64;
        for &t in &SPECIAL_TOKENS {
            buf.extend_from_slice(&(t.len() as u16).to_le_bytes());
            buf.extend_from_slice(t.as_bytes());
        }
        for ch in ['甲', '乙'] {
            let mut tmp = [0u8; 4];
            let b = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;
        push_align4(&mut buf);
        let weights_offset = buf.len() as u64;
        let push_ql = |b: &mut Vec<u8>, scales: &[f32], w: &[i8]| {
            push_f32_vec(b, scales);
            b.extend(w.iter().map(|&x| x as u8));
        };

        let (mut emb_scales, mut emb_w) = (vec![0.0f32; vocab_size], vec![0i8; vocab_size * d_model]);
        emb_scales[BOS_ID as usize] = 1.0;
        emb_w[BOS_ID as usize * 4..BOS_ID as usize * 4 + 4].copy_from_slice(&[1, 0, -1, 0]);
        emb_scales[6] = 1.0;
        emb_w[24..28].copy_from_slice(&[0, 2, 0, 2]);
        push_ql(&mut buf, &emb_scales, &emb_w);

        let eye4: [i8; 16] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
        push_f32_vec(&mut buf, &[1.0; 4]);
        push_ql(&mut buf, &[1.0; 4], &eye4);
        push_ql(&mut buf, &[1.0; 2], &[1, 0, 0, 0, 0, 1, 0, 0]);
        push_ql(&mut buf, &[1.0; 2], &[0, 0, 1, 0, 0, 0, 0, 1]);
        push_ql(&mut buf, &[0.5; 4], &eye4);
        push_f32_vec(&mut buf, &[1.0; 4]);
        for _ in 0..3 {
            push_ql(&mut buf, &[0.0; 4], &[0; 16]);
        }
        push_f32_vec(&mut buf, &[1.0; 4]);

        let (mut lm_scales, mut lm_w) = (vec![0.0f32; vocab_size], vec![0i8; vocab_size * d_model]);
        lm_scales[6] = 0.5;
        lm_w[24..28].copy_from_slice(&[2, 1, -1, 0]);
        lm_scales[EOS_ID as usize] = 0.5;
        lm_w[EOS_ID as usize * 4..EOS_ID as usize * 4 + 4].copy_from_slice(&[1, 0, 1, 0]);
        push_ql(&mut buf, &lm_scales, &lm_w);

        let mut lm_bias = vec![0.0f32; vocab_size];
        lm_bias[6] = 0.75;
        lm_bias[EOS_ID as usize] = -0.25;
        push_f32_vec(&mut buf, &lm_bias);
        push_f32_vec(&mut buf, &[0.25, 0.0, 0.25, 0.0]);
        push_f32_vec(&mut buf, &[1.5]);

        let weights_bytes = (buf.len() as u64) - weights_offset;
        let cfg = SyntheticConfig {
            d_model: 4, n_layers: 1, n_heads: 2, n_kv_heads: 1, d_ff: 4, max_seq_len: 8,
            alpha_3g: 0.5, eos_w_3g: 0.1, gate_tau_3g: 3.0,
            alpha_5g: 0.5, eos_w_5g: 0.1, gate_tau_5g: 3.0, ..SyntheticConfig::default()
        };
        fill_common_header(&mut buf, MAGIC, VERSION, vocab_size, &cfg, 10_000.0, 1e-5, vocab_offset, vocab_bytes, weights_offset, weights_bytes);

        let nn = TinyTransformerLm::from_bytes(buf).expect("handcrafted model should load");
        let inv_rms0 = 1.0f32 / (0.5f32 + 1e-5f32).sqrt();
        let x1 = [1.0 - 0.5 * inv_rms0, 0.0, -1.0 - 0.5 * inv_rms0, 0.0];
        let inv_rms_f = 1.0f32 / ((x1[0] * x1[0] + x1[2] * x1[2]) / 4.0 + 1e-5f32).sqrt();
        let hf = [x1[0] * inv_rms_f, 0.0, x1[2] * inv_rms_f, 0.0];
        let expected_lp0 = f64::from(((2.0 * hf[0] - hf[2]) * 0.5 + 0.75) - (0.25 * hf[0] + 0.25 * hf[2] + 1.5));

        let (cand_ll_no_eos, eos_lp_no_eos) = score_one(&nn, "", "甲", false);
        assert_eq!(eos_lp_no_eos, 0.0);
        assert!((cand_ll_no_eos - expected_lp0).abs() < 1e-5);

        let (cand_ll_with_eos, eos_lp) = score_one(&nn, "", "甲", true);
        assert!(eos_lp.is_finite() && ((cand_ll_with_eos - eos_lp) - expected_lp0).abs() < 1e-5);
    }

    #[test]
    fn test_lcp_shared_prefix_kv_cache_bit_exact_parity() {
        let chars = ['我', '们', '在', '写', '代', '码', '测', '试', '项', '目', '的', '人'];
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&SyntheticConfig::default(), &chars, &[], false)).unwrap();
        let cands_shuffled = vec!["我们在写代码测试", "我们在写项目", "我们在写代码", "我在写 Rust 代码", "我们在写代码测试", "我们写测试 42"];
        let mut cands_sorted = cands_shuffled.clone();
        cands_sorted.sort();

        for history in ["", "的人", "我们在写代码测试项目的我们写代码测试项目"] {
            for include_eos in [true, false] {
                for cands in [&cands_shuffled, &cands_sorted] {
                    let batch = score_batch(&nn, history, cands, include_eos);
                    for (i, &cand) in cands.iter().enumerate() {
                        let solo = score_one(&nn, history, cand, include_eos);
                        assert_eq!((batch[i].0.to_bits(), batch[i].1.to_bits()), (solo.0.to_bits(), solo.1.to_bits()));
                    }
                }
            }
        }
    }

    #[test]
    fn test_max_seq_len_truncation_and_empty_candidate_safety() {
        let cfg = SyntheticConfig { max_seq_len: 8, ..SyntheticConfig::default() };
        let chars = ['一', '二', '三', '四', '五', '六', '七', '八', '九', '十'];
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg, &chars, &[], false)).unwrap();

        assert_eq!(score_one(&nn, "一二", "", true), (0.0, 0.0));
        assert_eq!(score_one(&nn, "一二", "   \u{3000}\t", true), (0.0, 0.0));

        let long_hist = "一二三四五六七八九十一二三四五六七八";
        let batch_cands = vec!["", "一二三四五六七八九十", "一二三四五六七八九", "一二三"];
        let batch = score_batch(&nn, long_hist, &batch_cands, true);
        assert_eq!(batch[0], (0.0, 0.0));
        for (i, &c) in batch_cands.iter().enumerate() {
            let solo = score_one(&nn, long_hist, c, true);
            assert!(solo.0.is_finite() && solo.1.is_finite());
            assert_eq!((batch[i].0.to_bits(), batch[i].1.to_bits()), (solo.0.to_bits(), solo.1.to_bits()));
        }
    }

    #[test]
    fn test_5g_2code_header_fallback_and_active_override() {
        let aeg = |nn: &TinyTransformerLm, fg: bool, c2: bool| {
            let fp = nn.active_fusion_params(fg, c2);
            (fp.alpha, fp.eos_w, fp.gate_tau)
        };
        let nn_legacy = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我', '们'], &[], true)).unwrap();
        assert_eq!(aeg(&nn_legacy, false, false), (0.35, 0.15, 3.0));
        assert_eq!(aeg(&nn_legacy, false, true), (0.35, 0.15, 3.0));
        assert_eq!(aeg(&nn_legacy, true, false), (0.25, 0.10, 2.0));
        assert_eq!(aeg(&nn_legacy, true, true), (0.25, 0.10, 2.0));

        let cfg_2code = SyntheticConfig {
            alpha_5g_2code: 0.42, eos_w_5g_2code: 0.12, gate_tau_5g_2code: 4.5, ..SyntheticConfig::default()
        };
        let mut nn_2code = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg_2code, &['我', '们'], &[], true)).unwrap();
        assert_eq!(aeg(&nn_2code, true, false), (0.25, 0.10, 2.0));
        assert_eq!(aeg(&nn_2code, true, true), (0.42, 0.12, 4.5));

        nn_2code.override_params(Some(0.60), None, Some(6.0));
        assert_eq!(aeg(&nn_2code, true, false), (0.60, 0.10, 6.0));
        assert_eq!(aeg(&nn_2code, true, true), (0.60, 0.12, 6.0));
        assert_eq!(aeg(&nn_2code, false, false), (0.60, 0.15, 6.0));

        let mut bad_nan = build_synthetic_tgrnn01(&cfg_2code, &['我', '们'], &[], true);
        bad_nan[120..124].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_nan).is_err());
    }

    #[test]
    fn test_exact_log_z_normalized_probs_and_lcp_parity() {
        let bytes = build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我', '们', '今', '天'], &[(6, 3.0), (7, 1.5)], false);
        let mut nn = TinyTransformerLm::from_bytes(bytes).unwrap();
        nn.set_exact_log_z(true);
        assert!(nn.exact_log_z());

        let h0 = single_node_h_final(&nn, BOS_ID);
        let mut z_slot = f32::NAN;
        let prob_sum: f64 = (0..(nn.vocab_size as u16))
            .map(|tok| nn.step_ln_prob_with_cached_z(&h0, tok, &mut z_slot, nn.exact_log_z()).exp())
            .sum();
        assert!((prob_sum - 1.0).abs() < 1e-5);

        let cands = ["我们今天", "我们今", "我今", "今天"];
        let batch = score_batch(&nn, "我", &cands, true);
        for (i, &c) in cands.iter().enumerate() {
            let solo = score_one(&nn, "我", c, true);
            assert_eq!((batch[i].0.to_bits(), batch[i].1.to_bits()), (solo.0.to_bits(), solo.1.to_bits()));
        }
    }

    #[test]
    fn test_fusion_params_defaults_header_overrides_and_contains_unk_cjk() {
        let mut nn_tiny = TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我', '们', '\u{20000}'], &[], true),
        ).unwrap();
        assert_eq!(nn_tiny.active_fusion_params(false, false), NeuralFusionParams { alpha: 0.35, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.15, gate_tau: 3.0, backoff_gate_boost: 0.0 });
        assert_eq!(nn_tiny.active_fusion_params(true, false), NeuralFusionParams { alpha: 0.25, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.10, gate_tau: 2.0, backoff_gate_boost: 0.0 });
        assert_eq!(nn_tiny.active_fusion_params(true, true), NeuralFusionParams { alpha: 0.25, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.10, gate_tau: 2.0, backoff_gate_boost: 0.0 });

        nn_tiny.override_fusion_params(Some(1.4), Some(0.09), Some(1.25));
        for (has_5g, cruise) in [(false, false), (true, false), (true, true)] {
            let fp = nn_tiny.active_fusion_params(has_5g, cruise);
            assert_eq!((fp.lambda_s1, fp.char_gamma, fp.backoff_gate_boost), (1.0, 0.09, 1.25));
        }
        nn_tiny.override_fusion_params(Some(-0.2), None, None);
        assert_eq!(nn_tiny.active_fusion_params(true, false).lambda_s1, 0.0);

        let cfg_prod = SyntheticConfig { d_model: 64, d_ff: 64, ..SyntheticConfig::default() };
        let bytes_prod = build_synthetic_tgrnn01(&cfg_prod, &['我', '们'], &[], true);
        let nn_prod = TinyTransformerLm::from_bytes(bytes_prod.clone()).unwrap();
        assert_eq!(nn_prod.active_fusion_params(false, false), NeuralFusionParams { alpha: 0.35, lambda_s1: 0.20, char_gamma: 0.04, eos_w: 0.15, gate_tau: 3.0, backoff_gate_boost: 0.00 });
        assert_eq!(nn_prod.active_fusion_params(true, false), NeuralFusionParams { alpha: 0.25, lambda_s1: 0.15, char_gamma: 0.04, eos_w: 0.10, gate_tau: 2.0, backoff_gate_boost: 1.10 });
        assert_eq!(nn_prod.active_fusion_params(true, true), NeuralFusionParams { alpha: 0.25, lambda_s1: 0.00, char_gamma: 0.00, eos_w: 0.10, gate_tau: 2.0, backoff_gate_boost: 0.00 });

        let mut bytes_hdr = bytes_prod.clone();
        for (off, val) in [(132, 0.18f32), (136, 0.04), (140, 0.60), (144, 0.31), (148, 0.07), (152, 1.45)] {
            bytes_hdr[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        let nn_hdr = TinyTransformerLm::from_bytes(bytes_hdr.clone()).unwrap();
        assert_eq!((nn_hdr.active_fusion_params(false, false).lambda_s1, nn_hdr.active_fusion_params(true, false).lambda_s1), (0.18, 0.31));
        assert_eq!((nn_hdr.active_fusion_params(true, true).lambda_s1, nn_hdr.active_fusion_params(true, true).backoff_gate_boost), (0.31, 1.45));

        for (off, val) in [(156, 0.35f32), (160, 0.11), (164, 1.10)] {
            bytes_hdr[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        let nn_hdr2 = TinyTransformerLm::from_bytes(bytes_hdr).unwrap();
        let fp2 = nn_hdr2.active_fusion_params(true, true);
        assert_eq!((fp2.lambda_s1, fp2.char_gamma, fp2.backoff_gate_boost), (0.35, 0.11, 1.10));

        let mut bad_nan = bytes_prod;
        bad_nan[144..148].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_nan).is_err());

        assert!(!nn_tiny.contains_unk_cjk("我们 Rust 42! \u{20000}") && !nn_tiny.contains_unk_cjk("hello-world_123"));
        assert!(nn_tiny.contains_unk_cjk("我们好") && nn_tiny.contains_unk_cjk("\u{20001}"));
    }

    #[test]
    fn test_tgrnn02_normalize_bpe_text_and_bpe_tokenization() {
        let (mut norm, mut norm2) = (String::new(), String::new());
        normalize_bpe_text("我们在 macOS 上", &mut norm);
        normalize_bpe_text("我们在macOS上", &mut norm2);
        assert_eq!(norm, "我们在macOS上");
        assert_eq!(norm, norm2);
        normalize_bpe_text("  git   \t\u{3000} commit  ", &mut norm);
        assert_eq!(norm, "git commit");
        normalize_bpe_text("   \t\r\n\u{3000}  ", &mut norm);
        assert_eq!(norm, "");
        normalize_bpe_text("中 文  foo 123  bar， baz", &mut norm);
        assert_eq!(norm, "中文foo 123 bar，baz");

        let extra_tokens: [&[u8]; 7] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes(), b"gi", b"git"];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261), (259, 261, 262), (b'g' as u16, b'i' as u16, 263), (263, b't' as u16, 264)];
        let bytes = build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS, 0.0, &extra_tokens, &merges);
        let nn = TinyTransformerLm::from_bytes(bytes).unwrap();
        assert!(nn.is_bpe() && nn.bos_id() == 256 && nn.eos_id() == 257 && nn.bos_first_tok_scale() == 1.0);

        let (mut t1, mut t2) = (Vec::new(), Vec::new());
        nn.tokenize_text("我们 git commit", &mut t1);
        nn.tokenize_text("我 们   git\tcommit", &mut t2);
        let mut expected = vec![262u16, 264u16, b' ' as u16];
        expected.extend("commit".bytes().map(u16::from));
        assert_eq!(t1, t2);
        assert_eq!(t1, expected);
        assert!(!nn.contains_unk_cjk("我们 git commit") && nn.contains_unk_cjk("我们在") && nn.contains_unk_cjk("上"));
    }

    #[test]
    fn test_tgrnn02_full_flags_explicit_head_dim_int4_g64_and_lcp_parity() {
        let extra_tokens: [&[u8]; 6] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes(), b"macOS"];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261), (259, 261, 262)];
        let all_flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS;
        let bytes = build_synthetic_tgrnn02(64, 2, 2, 1, 64, 128, all_flags, 0.0, &extra_tokens, &merges);
        let mut nn = TinyTransformerLm::from_bytes(bytes.clone()).unwrap();
        assert_eq!((nn.d_model, nn.n_heads, nn.n_kv_heads, nn.head_dim, nn.is_bpe()), (64, 2, 1, 64, true));

        let mut bad_flags = bytes;
        bad_flags[172..176].copy_from_slice(&(all_flags | (1u32 << 6)).to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_flags).is_err());

        let QLinear::Int4G64(ref q4) = nn.layers[0].w_q else { panic!("expected QLinear::Int4G64") };
        let x: Vec<f32> = (0..q4.cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut fast_out = vec![0.0f32; q4.rows];
        qlinear_matmul_batch(
            nn.data.as_slice(), &nn.layers[0].w_q, &x, 1, &mut fast_out, false,
            &mut vec![[0.0; 16]; q4.cols], &mut vec![[0.0; 8]; q4.cols],
            &mut vec![[0.0; 4]; q4.cols], &mut vec![0.0; 4 * q4.cols],
        );
        for (r, &got) in fast_out.iter().enumerate().take(q4.rows) {
            let ref_dot = ref_qlinear_row_dot(nn.data.as_slice(), &nn.layers[0].w_q, r, &x);
            assert!((got - ref_dot).abs() < 1e-4);
        }

        let cands = ["我们在 macOS 上写代码", "我们在macOS上写测试", "我们 git commit", "我们在 macOS 上", "git commit"];
        for history in ["", "我们", "git commit"] {
            for include_eos in [true, false] {
                let batch = score_batch(&nn, history, &cands, include_eos);
                for (i, &cand) in cands.iter().enumerate() {
                    let solo = score_one(&nn, history, cand, include_eos);
                    assert!(solo.0.is_finite() && solo.1.is_finite());
                    assert!((batch[i].0 - solo.0).abs() < 1e-6 && (batch[i].1 - solo.1).abs() < 1e-6);
                }
            }
        }

        nn.set_exact_log_z(true);
        let h0 = single_node_h_final(&nn, nn.bos_id());
        let mut z_slot = f32::NAN;
        let prob_sum: f64 = (0..(nn.vocab_size as u16))
            .map(|tok| nn.step_ln_prob_with_cached_z(&h0, tok, &mut z_slot, true).exp())
            .sum();
        assert!((prob_sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_tgrnn02_bos_first_tok_scale_and_neural_cancel_token() {
        let extra_tokens: [&[u8]; 4] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261)];
        let flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS;
        let nn_1 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, flags, 0.0, &extra_tokens, &merges)).unwrap();
        let nn_s = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, flags, 0.35, &extra_tokens, &merges)).unwrap();
        assert_eq!(nn_1.bos_first_tok_scale(), 1.0);
        assert!((nn_s.bos_first_tok_scale() - 0.35).abs() < 1e-6);

        let (ll1_tok0, _) = score_one(&nn_1, "", "我", false);
        let (lls_tok0, _) = score_one(&nn_s, "", "我", false);
        assert!((lls_tok0 - 0.35 * ll1_tok0).abs() < 1e-6);

        let (ll1_full, eos1_full) = score_one(&nn_1, "", "我们", true);
        let (lls_full, eoss_full) = score_one(&nn_s, "", "我们", true);
        assert_eq!(eos1_full.to_bits(), eoss_full.to_bits());
        assert!(((lls_full - ll1_full) - (0.35 - 1.0) * ll1_tok0).abs() < 1e-6);

        let cands = ["我", "我们", "我们git"];
        let batch_s = score_batch(&nn_s, "", &cands, true);
        for (i, &c) in cands.iter().enumerate() {
            let solo = score_one(&nn_s, "", c, true);
            assert_eq!((batch_s[i].0.to_bits(), batch_s[i].1.to_bits()), (solo.0.to_bits(), solo.1.to_bits()));
        }

        let (h1_ll, h1_eos) = score_one(&nn_1, "我", "们", true);
        let (hs_ll, hs_eos) = score_one(&nn_s, "我", "们", true);
        assert_eq!((h1_ll.to_bits(), h1_eos.to_bits()), (hs_ll.to_bits(), hs_eos.to_bits()));
        assert_eq!(score_batch(&nn_1, "我", &cands, true), score_batch(&nn_s, "我", &cands, true));

        let seq = AtomicU64::new(7);
        let mut scratch = NeuralScratch::new();
        let ok_tok = NeuralCancelToken::new(&seq, 7);
        assert!(!ok_tok.is_cancelled());
        assert_eq!(nn_s.score_candidates_shared_prefix_cancellable("", &cands, true, &mut scratch, Some(ok_tok)).as_deref(), Some(batch_s.as_slice()));

        seq.store(8, Ordering::Relaxed);
        assert!(ok_tok.is_cancelled());
        assert!(nn_s.score_candidates_shared_prefix_cancellable("", &cands, true, &mut scratch, Some(ok_tok)).is_none());
    }

    #[test]
    fn test_tiled_gemm_numerical_parity_int4_g64_and_int8() {
        let extra_tokens: [&[u8]; 4] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261)];
        let nn_i4 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(
            320, 1, 5, 1, 64, 320, FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS, 0.0, &extra_tokens, &merges,
        )).unwrap();
        let nn_i8 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(
            130, 1, 2, 1, 64, 130, FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS, 0.0, &extra_tokens, &merges,
        )).unwrap();

        let (mut x16, mut x8, mut x4, mut w_buf) = (
            vec![[0.0f32; 16]; 8 * 512], vec![[0.0f32; 8]; 512], vec![[0.0f32; 4]; 512], vec![0.0f32; 4 * 512],
        );
        for (label, nn, q_mat, tol) in [
            ("Int4G64 w_q", &nn_i4, &nn_i4.layers[0].w_q, 1e-4f32),
            ("Int8 w_o", &nn_i8, &nn_i8.layers[0].w_o, 5e-5f32),
            ("Int8 w_gate", &nn_i8, &nn_i8.layers[0].w_gate, 5e-5f32),
        ] {
            let (rows, cols) = match q_mat {
                QLinear::Int4G64(q4) => (q4.rows, q4.cols),
                QLinear::Int8(q8) => (q8.rows, q8.cols),
            };
            for &m_nodes in &[1usize, 3, 4, 5, 8, 9, 16, 17, 32, 37, 64, 69] {
                let x_batch: Vec<f32> = (0..m_nodes * cols).map(|i| (((i * 17 + 5) % 101) as f32 - 50.0) * 0.03).collect();
                let mut out_batch = vec![0.5f32; m_nodes * rows];
                qlinear_matmul_batch(nn.data.as_slice(), q_mat, &x_batch, m_nodes, &mut out_batch, false, &mut x16, &mut x8, &mut x4, &mut w_buf);
                let mut max_diff = 0.0f32;
                for m in 0..m_nodes {
                    let x_m = &x_batch[m * cols..(m + 1) * cols];
                    for r in 0..rows {
                        max_diff = max_diff.max((out_batch[m * rows + r] - ref_qlinear_row_dot(nn.data.as_slice(), q_mat, r, x_m)).abs());
                    }
                }
                assert!(max_diff < tol, "{label} m_nodes={m_nodes} max_diff={max_diff} >= {tol}");
            }
        }
    }

    #[test]
    fn test_flag_exact_log_z_batched_parity_history_skip_and_max_hist_24() {
        let extra_tokens: [&[u8]; 6] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes(), b"Rust"];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261), (259, 261, 262)];
        let flags_ez = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS | FLAG_EXACT_LOG_Z;
        let mut nn_ez = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 2, 2, 1, 64, 128, flags_ez, 0.0, &extra_tokens, &merges)).unwrap();
        assert!(nn_ez.exact_log_z());
        nn_ez.set_exact_log_z(false);
        assert!(!nn_ez.exact_log_z());
        nn_ez.set_exact_log_z(true);

        let mut scratch = NeuralScratch::new();
        nn_ez.build_base_context("a b c d e f g h i j k l m n o p q r s t u v w x y z", &mut scratch);
        assert_eq!(scratch.base_ctx.len(), MAX_HIST_TOKENS);
        assert_eq!(MAX_HIST_TOKENS, 24);

        let flags_untied = FLAG_BPE_TOKENIZER | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_EXACT_LOG_Z;
        let nn_untied = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 1, 2, 1, 32, 128, flags_untied, 0.0, &extra_tokens, &merges)).unwrap();
        let cands = ["我们写Rust", "我们Rust", "我Rust", "Rust我们", "我们写代码", "abc", "def", "ghi", "jkl", "mno", "pqr", "stu"];

        for (label, nn) in [("tied_no_bias", &nn_ez), ("untied_with_bias", &nn_untied)] {
            let mut sc = NeuralScratch::new();
            let hist = "我们Rust";
            let batch = nn.score_candidates_shared_prefix_exact_z(hist, &cands, true, &mut sc);
            assert!(sc.scored_nids.len() < sc.tree_tokens.len(), "{label}: history nodes not skipped");

            let max_z_diff = sc.scored_nids.iter().fold(0.0f32, |acc, &nid| {
                let ref_z = nn.compute_exact_log_z(&sc.tree_hf[nid * nn.d_model..(nid + 1) * nn.d_model]);
                let got_z = sc.tree_log_z[nid];
                assert!(got_z.is_finite());
                acc.max((got_z - ref_z).abs())
            });
            assert!(max_z_diff < 1e-4, "{label}: max_z_diff={max_z_diff}");

            for (i, &c) in cands.iter().enumerate() {
                let solo = score_one(nn, hist, c, true);
                assert_eq!((batch[i].0.to_bits(), batch[i].1.to_bits()), (solo.0.to_bits(), solo.1.to_bits()));
            }

            let mut warm = NeuralScratch::new();
            for step_cands in [
                &["我", "我们"][..],
                &["我们写", "我们用", "我写"][..],
                &["我们写Rust", "我们写代码", "我们Rust"][..],
                &["我们写", "我Rust"][..],
                &cands[..],
            ] {
                let got_ez = nn.score_candidates_shared_prefix_exact_z(hist, step_cands, true, &mut warm);
                let ref_ez = nn.score_candidates_shared_prefix_exact_z(hist, step_cands, true, &mut NeuralScratch::new());
                for (g, r) in got_ez.iter().zip(ref_ez.iter()) {
                    assert_eq!((g.0.to_bits(), g.1.to_bits()), (r.0.to_bits(), r.1.to_bits()));
                }
            }
        }
    }
}
