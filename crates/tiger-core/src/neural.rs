//! Safe, `mmap`-backed `TGRNN01` (`int8`), `TGRNN02` (BPE + optional `QK-Norm`, `int8` or
//! `Group-64 4-bit affine` embeddings/LM head `e8_l4`/`e4_l4`, `Group-64 4-bit affine` layers),
//! and `TGRNN03` (Unified `272 B` `[4 x 128]` `Tile4x128` multi-arch SIMD + optional folded
//! block-128 Walsh-Hadamard `WHT-128` + 4-regime header + mandatory `Exact-Z`) Causal Transformer
//! Reranker.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Condvar, Mutex, RwLock};
use std::sync::{Arc, OnceLock};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TGRNN01\0";
const MAGIC_V2: &[u8; 8] = b"TGRNN02\0";
const MAGIC_V3: &[u8; 8] = b"TGRNN03\0";
const VERSION: u32 = 1;
const VERSION_V2: u32 = 2;
const VERSION_V3: u32 = 3;
const HEADER_SIZE: usize = 256;
const BMP_TABLE_LEN: usize = 65_536;
const MAX_HIST_TOKENS: usize = 24;
const MAX_WEIGHTS_TRAILING_PAD: usize = 64;
const LOGZ_V_CHUNK: usize = 8;
const TILE_4X128_BYTES: usize = 272;
const TILE_M_BLK: usize = 128;
const ASYNC_SLAB_SPLIT_MIN_DELTA: usize = 24;
const ASYNC_SLAB0_MIN: usize = 16;
const ASYNC_SLAB0_MAX: usize = 28;
#[cfg(not(target_arch = "wasm32"))]
const TEAM_MATMUL_MIN_WORK_GROUPS: usize = 16_384;
#[cfg(not(target_arch = "wasm32"))]
const TEAM_EXACT_Z_MIN_SCORED: usize = 2;
#[cfg(not(target_arch = "wasm32"))]
const TEAM_SPIN_BUDGET: Duration = Duration::from_micros(300);
static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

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
pub const FLAG_EMB_INT4_G64: u32 = 1 << 6;
pub const FLAG_TILE_4X128_S4_F16: u32 = 1 << 7;
pub const FLAG_WHT128_WDOWN: u32 = 1 << 8;
const KNOWN_ARCH_FLAGS_MASK_V2: u32 = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD
    | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS | FLAG_EXACT_LOG_Z | FLAG_EMB_INT4_G64;
const KNOWN_ARCH_FLAGS_MASK_V3: u32 = KNOWN_ARCH_FLAGS_MASK_V2
    | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;

pub const OVERRIDE_ALPHA: u8 = 1 << 0;
pub const OVERRIDE_EOS_W: u8 = 1 << 1;
pub const OVERRIDE_GATE: u8 = 1 << 2;
pub const OVERRIDE_LAMBDA: u8 = 1 << 3;
pub const OVERRIDE_GAMMA: u8 = 1 << 4;
pub const OVERRIDE_BO_GATE: u8 = 1 << 5;
pub const OVERRIDE_EXACT_Z: u8 = 1 << 6;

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

/// Platform-agnostic worker thread initialization hook invoked when resident compute or async
/// worker threads start (e.g., to configure OS QoS / scheduling hints).
#[cfg(not(target_arch = "wasm32"))]
pub type WorkerThreadInit = Arc<dyn Fn() + Send + Sync + 'static>;

#[cfg(not(target_arch = "wasm32"))]
static WORKER_THREAD_INIT: RwLock<Option<WorkerThreadInit>> = RwLock::new(None);

#[cfg(not(target_arch = "wasm32"))]
pub fn set_worker_thread_init(hook: WorkerThreadInit) {
    if let Ok(mut slot) = WORKER_THREAD_INIT.write() {
        *slot = Some(hook);
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_worker_thread_init() {
    let hook = WORKER_THREAD_INIT.read().ok().and_then(|slot| slot.clone());
    if let Some(hook) = hook {
        hook();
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

#[inline]
fn align16(pos: usize) -> Result<usize, String> {
    pos.checked_add(15).map(|v| v & !15).ok_or_else(|| "TGRNN weight cursor 16B alignment overflow".to_string())
}

#[inline]
fn is_cjk_cp(cp: u32) -> bool {
    matches!(cp, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x323AF)
}

#[inline]
fn count_cjk_chars_in_token(raw_bytes: &[u8]) -> u8 {
    let cjk = std::str::from_utf8(raw_bytes)
        .map_or(0, |s| s.chars().filter(|&ch| is_cjk_cp(ch as u32)).count());
    cjk.clamp(1, 255) as u8
}

/// Bounds-checked little-endian floats retained in the model mapping.
#[derive(Debug, Clone, Copy, Default)]
struct FloatTable { off: usize, len: usize }

impl FloatTable {
    #[inline]
    fn get(self, data: &[u8], index: usize) -> f32 {
        debug_assert!(index < self.len);
        rd_f32(data, self.off + index * 4)
    }

    fn iter(self, data: &[u8]) -> impl Iterator<Item = f32> + '_ {
        data[self.off..self.off + self.len * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b))
    }

    #[inline]
    fn le_chunks(self, data: &[u8], start: usize, len: usize) -> &[[u8; 4]] {
        debug_assert!(start + len <= self.len);
        data[self.off + start * 4..self.off + (start + len) * 4].as_chunks::<4>().0
    }

    fn is_empty(self) -> bool { self.len == 0 }
}

fn read_float_table(_d: &[u8], pos: &mut usize, limit: usize, n: usize, label: &str) -> Result<FloatTable, String> {
    let start = align4(*pos)?;
    let end = n.checked_mul(4).and_then(|b| start.checked_add(b)).ok_or_else(|| format!("TGRNN {label} overflow"))?;
    if end > limit { return Err(format!("TGRNN truncated while reading {label}")); }
    *pos = end;
    Ok(FloatTable { off: start, len: n })
}

#[derive(Debug, Clone)]
struct QLinearInt8 { rows: usize, cols: usize, scales: FloatTable, w_off: usize, w_len: usize }

#[derive(Debug, Clone)]
struct QLinearInt4G64 {
    rows: usize, cols: usize, n_groups: usize, scales: FloatTable, mins: FloatTable, w_off: usize, w_len: usize,
}

/// Unified `272 B` `[4 x 128]` hardware-tiled signed 4-bit + `f16` affine matrix (`TGRNN03`).
///
/// Exact binary layout (all little-endian, `16 B`-aligned start offset):
/// - Logical shape `(rows, cols)` with `cols >= 128 && cols % 128 == 0`.
/// - `groups_per_row = cols / 128`, `padded_rows = (rows + 3) & !3`, `row_blocks = padded_rows / 4`.
/// - Padding rows (`r >= rows`) store `scale = 0`, `zero_bias = 0`, `nibbles = 0`.
/// - Total byte size = `row_blocks * groups_per_row * 272` (`16 B`-aligned since `272 = 16 * 17`).
/// - Tile index `tile_idx = rb * groups_per_row + g` (`rb in 0..row_blocks`, `g in 0..groups_per_row`),
///   covering rows `4*rb .. 4*rb + 4` and columns `128*g .. 128*g + 128`.
/// - Inside each `272 B` tile:
///   - `0..8`: `scales: [u16; 4]` (4 IEEE-754 binary16 LE values `[s0, s1, s2, s3]`).
///   - `8..16`: `zero_biases: [u16; 4]` (4 IEEE-754 binary16 LE values `[zb0, zb1, zb2, zb3]`),
///     where `w_dequant[r, j] = scale_r * f32::from(s_w[r, j]) + zero_bias_r`,
///     `s_w[r, j] in [-8, +7]` (`zero_bias_r = min_w + 8.0 * scale_r`).
///   - `16..272` (`256 B`): 4 contiguous `64 B` row blocks:
///     `row 0: 16..80`, `row 1: 80..144`, `row 2: 144..208`, `row 3: 208..272`.
///   - Half-group unit-stride nibble packing within each `64 B` row block `b[0..64]`:
///     - `p in 0..64`: low nibble (`bits 0..3`) is two's-complement 4-bit signed weight `s_w[p]`
///       for column `p` (`((b[p] << 4) as i8) >> 4`); high nibble (`bits 4..7`) is `s_w[p + 64]`
///       for column `p + 64` (`(b[p] as i8) >> 4`).
///     - Packing formula: `b[p] = (((s_w[p + 64] as i8) as u8) << 4) | (((s_w[p] as i8) as u8) & 0x0F)`.
#[derive(Debug, Clone, Copy, Default)]
struct QLinearTile4x128 {
    rows: usize,
    cols: usize,
    row_blocks: usize,
    groups_per_row: usize,
    w_off: usize,
    w_len: usize,
}

#[derive(Debug, Clone)]
enum QLinear { Int8(QLinearInt8), Int4G64(QLinearInt4G64), Tile4x128(QLinearTile4x128) }

fn read_qlinear_int8(d: &[u8], pos: &mut usize, limit: usize, rows: usize, cols: usize, label: &str) -> Result<QLinearInt8, String> {
    let scales = read_float_table(d, pos, limit, rows, label)?;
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
    let scales = read_float_table(d, pos, limit, total_groups, &format!("{label}.scales"))?;
    let mins = read_float_table(d, pos, limit, total_groups, &format!("{label}.mins"))?;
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

fn read_qlinear_tile4x128(
    d: &[u8], pos: &mut usize, limit: usize, rows: usize, cols: usize, label: &str,
) -> Result<QLinearTile4x128, String> {
    if cols < 128 || !cols.is_multiple_of(128) {
        return Err(format!("TGRNN03 {label} Tile4x128 requires cols >= 128 and cols % 128 == 0, got {cols}"));
    }
    if !(*pos).is_multiple_of(16) {
        return Err(format!("TGRNN03 {label} Tile4x128 offset {} is not 16B-aligned", *pos));
    }
    let groups_per_row = cols / 128;
    let padded_rows = rows.checked_add(3).map(|v| v & !3)
        .ok_or_else(|| format!("TGRNN03 {label} padded_rows overflow"))?;
    let row_blocks = padded_rows / 4;
    let total_tiles = row_blocks.checked_mul(groups_per_row)
        .ok_or_else(|| format!("TGRNN03 {label} tile count overflow"))?;
    let w_len = total_tiles.checked_mul(TILE_4X128_BYTES)
        .ok_or_else(|| format!("TGRNN03 {label} Tile4x128 byte size overflow"))?;
    let w_off = *pos;
    let w_end = w_off.checked_add(w_len)
        .ok_or_else(|| format!("TGRNN03 {label} Tile4x128 offset overflow"))?;
    if w_end > limit || w_end > d.len() {
        return Err(format!("TGRNN03 truncated while reading {label} Tile4x128 weights"));
    }
    *pos = w_end;
    Ok(QLinearTile4x128 { rows, cols, row_blocks, groups_per_row, w_off, w_len })
}

fn validate_tile4x128_f16(d: &[u8], q: &QLinearTile4x128) -> bool {
    let tiles = d[q.w_off..q.w_off + q.w_len].as_chunks::<TILE_4X128_BYTES>().0;
    for tile in tiles {
        for i in 0..8 {
            let h = u16::from_le_bytes([tile[i * 2], tile[i * 2 + 1]]);
            if (h & 0x7C00) == 0x7C00 {
                return false;
            }
        }
    }
    true
}

#[derive(Debug, Clone)]
struct TransformerLayer {
    attn_norm_w: FloatTable, w_q: QLinear, w_k: QLinear, w_v: QLinear,
    q_norm_w: Option<FloatTable>, k_norm_w: Option<FloatTable>, w_o: QLinear,
    ffn_norm_w: FloatTable, w_gate: QLinear, w_up: QLinear, w_down: QLinear,
}

const MAX_KV_CACHE_NODES: usize = 256;
const IDLE_BUF_CAP_FLOATS: usize = 49_152;

/// IEEE 754 binary32 -> binary16 round-to-nearest-even conversion in pure safe Rust,
/// saturating finite magnitudes above `f16::MAX` (`65504.0`) to `±65504.0` (`0x7bff`)
/// so finite KV activations never overflow into `±Inf`.
#[inline(always)]
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let abs = b & 0x7fff_ffff;
    if abs >= 0x7f80_0000 {
        return if abs > 0x7f80_0000 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    if abs >= 0x4780_0000 {
        return sign | 0x7bff;
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    if abs < 0x3880_0000 {
        let exp = (abs >> 23) as i32;
        let shift = 126 - exp;
        let mant = (abs & 0x007f_ffff) | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let odd = (mant >> shift) & 1;
        return sign | (((mant + half - 1 + odd) >> shift) as u16);
    }
    let odd = (abs >> 13) & 1;
    let rounded = abs + 0x0000_0fff + odd;
    if rounded >= 0x4780_0000 {
        return sign | 0x7bff;
    }
    let exp = ((rounded >> 23) - 112) << 10;
    let mant = (rounded >> 13) & 0x03ff;
    sign | (exp as u16) | (mant as u16)
}

/// Branchless exact IEEE 754 binary16 -> binary32 conversion in pure safe Rust.
#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    // Exact subnormal/zero reconstruction: 2^-14 + mant * 2^-24 - 2^-14 = mant * 2^-24.
    let sub_mag = f32::from_bits(0x3880_0000 | (mant << 13)) - f32::from_bits(0x3880_0000);
    let sub = f32::from_bits(sign | sub_mag.to_bits());
    // Normal (exp 1..=30 -> exp+112) and Inf/NaN (exp 31 -> 255).
    let f32_exp = exp + 112 + if exp == 31 { 112 } else { 0 };
    let norm = f32::from_bits(sign | (f32_exp << 23) | (mant << 13));
    if exp == 0 { sub } else { norm }
}

/// Normalized orthogonal block-128 Sylvester Walsh-Hadamard transform ($\hat{H}_{128} = H_{128}/\sqrt{128}$).
///
/// Symmetric and involutory ($\hat{H}_{128}^2 = I_{128}$). Requires `slice.len() % 128 == 0`.
pub fn fwht128_in_place(slice: &mut [f32]) {
    debug_assert!(slice.len().is_multiple_of(128));
    const INV_SQRT_128: f32 = std::f32::consts::FRAC_1_SQRT_2 * 0.125;
    for block in slice.as_chunks_mut::<128>().0 {
        // Fused stages h = 1, 2, 4 in registers (1 load + 1 store per 8 floats).
        for x in block.as_chunks_mut::<8>().0 {
            let a0 = x[0] + x[1];
            let a1 = x[0] - x[1];
            let a2 = x[2] + x[3];
            let a3 = x[2] - x[3];
            let a4 = x[4] + x[5];
            let a5 = x[4] - x[5];
            let a6 = x[6] + x[7];
            let a7 = x[6] - x[7];

            let b0 = a0 + a2;
            let b1 = a1 + a3;
            let b2 = a0 - a2;
            let b3 = a1 - a3;
            let b4 = a4 + a6;
            let b5 = a5 + a7;
            let b6 = a4 - a6;
            let b7 = a5 - a7;

            x[0] = b0 + b4;
            x[1] = b1 + b5;
            x[2] = b2 + b6;
            x[3] = b3 + b7;
            x[4] = b0 - b4;
            x[5] = b1 - b5;
            x[6] = b2 - b6;
            x[7] = b3 - b7;
        }
        // Stages h = 8, 16, 32.
        for chunk in block.as_chunks_mut::<16>().0 {
            let (lo, hi) = chunk.split_at_mut(8);
            for i in 0..8 {
                let (a, b) = (lo[i], hi[i]);
                lo[i] = a + b;
                hi[i] = a - b;
            }
        }
        for chunk in block.as_chunks_mut::<32>().0 {
            let (lo, hi) = chunk.split_at_mut(16);
            for i in 0..16 {
                let (a, b) = (lo[i], hi[i]);
                lo[i] = a + b;
                hi[i] = a - b;
            }
        }
        for chunk in block.as_chunks_mut::<64>().0 {
            let (lo, hi) = chunk.split_at_mut(32);
            for i in 0..32 {
                let (a, b) = (lo[i], hi[i]);
                lo[i] = a + b;
                hi[i] = a - b;
            }
        }
        // Stage h = 64 fused with 1 / sqrt(128) normalization.
        let (lo, hi) = block.split_at_mut(64);
        for i in 0..64 {
            let (a, b) = (lo[i], hi[i]);
            lo[i] = (a + b) * INV_SQRT_128;
            hi[i] = (a - b) * INV_SQRT_128;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct KvNode {
    parent: Option<usize>, token: u16, children: u16, used: u64, valid: bool, exact_z: f32,
}

#[derive(Debug, Clone, Default)]
struct NeuralKvTrie {
    nodes: Vec<KvNode>,
    k_arena: Vec<u16>,
    v_arena: Vec<u16>,
    hf_arena: Vec<f32>,
    tick: u64,
}

impl NeuralKvTrie {
    fn find(&self, parent: Option<usize>, token: u16) -> Option<usize> {
        self.nodes.iter().position(|n| n.valid && n.parent == parent && n.token == token)
    }

    fn reserve(&mut self, parent: Option<usize>, token: u16, pinned: &[bool], nn: &TinyTransformerLm) -> Option<usize> {
        let slot = if let Some(free) = (0..self.nodes.len())
            .find(|&i| !pinned[i] && !self.nodes[i].valid && self.nodes[i].children == 0)
        {
            free
        } else if self.nodes.len() < MAX_KV_CACHE_NODES {
            self.nodes.len()
        } else {
            (0..self.nodes.len())
                .filter(|&i| !pinned[i] && self.nodes[i].children == 0)
                .min_by_key(|&i| self.nodes[i].used)?
        };
        if slot < self.nodes.len() {
            if let Some(old_parent) = self.nodes[slot].parent { self.nodes[old_parent].children -= 1; }
        }
        if let Some(parent) = parent { self.nodes[parent].children += 1; }
        let kv_len = nn.n_layers * nn.n_kv_heads * nn.head_dim;
        if slot == self.nodes.len() {
            if self.nodes.capacity() == self.nodes.len() {
                let next_cap = if self.nodes.is_empty() {
                    64
                } else {
                    self.nodes.len().saturating_mul(2)
                }
                .min(MAX_KV_CACHE_NODES);
                let add = next_cap.saturating_sub(self.nodes.len());
                self.nodes.reserve_exact(add);
                self.k_arena.reserve_exact(add * kv_len);
                self.v_arena.reserve_exact(add * kv_len);
                self.hf_arena.reserve_exact(add * nn.d_model);
            }
            self.nodes.push(KvNode {
                parent, token, children: 0, used: self.tick, valid: false, exact_z: f32::NAN,
            });
            let new_count = self.nodes.len();
            self.k_arena.resize(new_count * kv_len, 0);
            self.v_arena.resize(new_count * kv_len, 0);
            self.hf_arena.resize(new_count * nn.d_model, 0.0);
        } else {
            let node = &mut self.nodes[slot];
            node.parent = parent;
            node.token = token;
            node.used = self.tick;
            node.valid = false;
            node.exact_z = f32::NAN;
        }
        Some(slot)
    }

    fn clear_and_shrink(&mut self) {
        self.nodes = Vec::new();
        self.k_arena = Vec::new();
        self.v_arena = Vec::new();
        self.hf_arena = Vec::new();
        self.tick = 0;
    }
}

/// Auto-vectorizable per-128-group `i8` (`[-127, 127]`) quantization using exact ties-away-from-zero
/// `.round()` followed by IEEE-754 magic-addition (`3 * 2^22`) so LLVM avoids saturating
/// `fptosi.sat` lane scalarization while staying 0-ULP bit-exact with scalar quantization.
#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(always)]
fn quantize_group_128_i8(xg: &[f32; 128], dst: &mut [i8; 128]) -> Option<(f32, f32)> {
    const MAGIC: f32 = 12_582_912.0; // 3.0 * 2^22 (0x4B40_0000); low 8 bits hold signed i8
    let mut max_v = [0.0f32; 8];
    for chunk in xg.as_chunks::<8>().0 {
        for j in 0..8 {
            let a = chunk[j].abs();
            if a > max_v[j] {
                max_v[j] = a;
            }
        }
    }
    let mut max_abs = 0.0f32;
    for &m in &max_v {
        if m > max_abs {
            max_abs = m;
        }
    }
    let mut sum = 0.0f32;
    for &v in xg {
        sum += v;
    }
    if !max_abs.is_finite() || !sum.is_finite() {
        return None;
    }
    let (scale, inv) = {
        let s = max_abs / 127.0;
        let r = s.recip();
        if s > 0.0 && r.is_finite() {
            (s, r)
        } else {
            (0.0, 0.0)
        }
    };
    if inv == 0.0 {
        dst.fill(0);
        return Some((0.0, sum));
    }
    for i in 0..128 {
        let r = (xg[i] * inv).round();
        let rc = if r > 127.0 {
            127.0
        } else if r < -127.0 {
            -127.0
        } else {
            r
        };
        dst[i] = (rc + MAGIC).to_bits() as i8;
    }
    Some((scale, sum))
}

/// Auto-vectorizable per-128-group `i16` (`[-16383, 16383]`) quantization using exact ties-away-from-zero
/// `.round()` followed by IEEE-754 magic-addition (`3 * 2^22`) so LLVM emits pure vector
/// `vaddps` + `vpmovdw` with zero saturating `vcvttss2si` scalarization and 0-ULP bit-exact parity.
#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
fn quantize_group_128_i16(xg: &[f32; 128], dst: &mut [i16; 128]) -> Option<(f32, f32)> {
    const MAGIC: f32 = 12_582_912.0; // 3.0 * 2^22 (0x4B40_0000); low 16 bits hold signed i16
    let mut max_v = [0.0f32; 8];
    for chunk in xg.as_chunks::<8>().0 {
        for j in 0..8 {
            let a = chunk[j].abs();
            if a > max_v[j] {
                max_v[j] = a;
            }
        }
    }
    let mut max_abs = 0.0f32;
    for &m in &max_v {
        if m > max_abs {
            max_abs = m;
        }
    }
    let mut sum = 0.0f32;
    for &v in xg {
        sum += v;
    }
    if !max_abs.is_finite() || !sum.is_finite() {
        return None;
    }
    let (scale, inv) = {
        let s = max_abs / 16383.0;
        let r = s.recip();
        if s > 0.0 && r.is_finite() {
            (s, r)
        } else {
            (0.0, 0.0)
        }
    };
    if inv == 0.0 {
        dst.fill(0);
        return Some((0.0, sum));
    }
    for i in 0..128 {
        let r = (xg[i] * inv).round();
        let rc = if r > 16383.0 {
            16383.0
        } else if r < -16383.0 {
            -16383.0
        } else {
            r
        };
        dst[i] = (rc + MAGIC).to_bits() as i16;
    }
    Some((scale, sum))
}

#[derive(Debug, Clone, Default)]
struct QuantizedActivations {
    values: Vec<i16>, values_i8: Vec<i8>, scales: Vec<f32>, sums: Vec<f32>,
}

impl QuantizedActivations {
    #[allow(clippy::too_many_arguments)]
    fn prepare<'a>(&mut self, m: usize, cols: usize, group: usize, qmax: f32, deinterleave: bool, mut row: impl FnMut(usize) -> &'a [f32], cancel: Option<NeuralCancelToken<'_>>) -> Option<()> {
        let groups = cols.div_ceil(group);
        grow(&mut self.values, m * cols, 0);
        grow(&mut self.scales, m * groups, 0.0);
        grow(&mut self.sums, m * groups, 0.0);
        for mi in 0..m {
            if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
            let x = row(mi);
            for g in 0..groups {
                let start = g * group;
                let len = (cols - start).min(group);
                let xg = &x[start..start + len];
                let mut max = 0.0f32;
                for &b in xg {
                    if !b.is_finite() {
                        return None;
                    }
                    max = max.max(b.abs());
                }
                if !max.is_finite() {
                    return None;
                }
                let scale = max / qmax;
                self.scales[mi * groups + g] = scale;
                self.sums[mi * groups + g] = if deinterleave { xg.iter().sum() } else { 0.0 };
                let inv = if scale > 0.0 { scale.recip() } else { 0.0 };
                let dst = &mut self.values[mi * cols + start..mi * cols + start + len];
                if deinterleave {
                    for j in 0..32 {
                        dst[j] = (xg[j * 2] * inv).round().clamp(-qmax, qmax) as i16;
                        dst[32 + j] = (xg[j * 2 + 1] * inv).round().clamp(-qmax, qmax) as i16;
                    }
                } else {
                    for (d, &v) in dst.iter_mut().zip(xg) { *d = (v * inv).round().clamp(-qmax, qmax) as i16; }
                }
            }
        }
        Some(())
    }

    /// Group-major symmetric per-128-group `i8` (`[-127, 127]`) quantization for `Tile4x128`
    /// (`aarch64` `sdot.4s` / `wasm32` `simd128` / fallback). Stored at `[g * m + mi]`.
    #[cfg(any(not(target_arch = "x86_64"), test))]
    fn prepare_tile4x128_i8<'a>(
        &mut self, m: usize, cols: usize, mut row: impl FnMut(usize) -> &'a [f32], cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        debug_assert!(cols.is_multiple_of(128));
        let groups = cols / 128;
        grow(&mut self.values_i8, m * cols, 0);
        grow(&mut self.scales, m * groups, 0.0);
        grow(&mut self.sums, m * groups, 0.0);
        let dst_groups = self.values_i8[..m * cols].as_chunks_mut::<128>().0;
        for mi in 0..m {
            if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
            let x_groups = row(mi)[..cols].as_chunks::<128>().0;
            for (g, xg) in x_groups.iter().enumerate() {
                let idx = g * m + mi;
                let (scale, sum) = quantize_group_128_i8(xg, &mut dst_groups[idx])?;
                self.scales[idx] = scale;
                self.sums[idx] = sum;
            }
        }
        Some(())
    }

    /// Group-major symmetric per-128-group `i16` (`[-16383, 16383]`, 15-bit) quantization for
    /// `Tile4x128` (`x86_64` `vpmaddwd`). Stored at `[g * m + mi]`.
    #[cfg(any(target_arch = "x86_64", test))]
    fn prepare_tile4x128_i16<'a>(
        &mut self, m: usize, cols: usize, mut row: impl FnMut(usize) -> &'a [f32], cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        debug_assert!(cols.is_multiple_of(128));
        let groups = cols / 128;
        grow(&mut self.values, m * cols, 0);
        grow(&mut self.scales, m * groups, 0.0);
        grow(&mut self.sums, m * groups, 0.0);
        let dst_groups = self.values[..m * cols].as_chunks_mut::<128>().0;
        for mi in 0..m {
            if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
            let x_groups = row(mi)[..cols].as_chunks::<128>().0;
            for (g, xg) in x_groups.iter().enumerate() {
                let idx = g * m + mi;
                let (scale, sum) = quantize_group_128_i16(xg, &mut dst_groups[idx])?;
                self.scales[idx] = scale;
                self.sums[idx] = sum;
            }
        }
        Some(())
    }

    #[inline]
    fn prepare_tile4x128_arch<'a>(
        &mut self, m: usize, cols: usize, row: impl FnMut(usize) -> &'a [f32], cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        { self.prepare_tile4x128_i16(m, cols, row, cancel) }
        #[cfg(not(target_arch = "x86_64"))]
        { self.prepare_tile4x128_i8(m, cols, row, cancel) }
    }
}

#[inline(always)]
fn unpack_tile4x128_scales_biases(tile: &[u8; TILE_4X128_BYTES]) -> ([f32; 4], [f32; 4]) {
    let scales = [
        f16_to_f32(u16::from_le_bytes([tile[0], tile[1]])),
        f16_to_f32(u16::from_le_bytes([tile[2], tile[3]])),
        f16_to_f32(u16::from_le_bytes([tile[4], tile[5]])),
        f16_to_f32(u16::from_le_bytes([tile[6], tile[7]])),
    ];
    let zbs = [
        f16_to_f32(u16::from_le_bytes([tile[8], tile[9]])),
        f16_to_f32(u16::from_le_bytes([tile[10], tile[11]])),
        f16_to_f32(u16::from_le_bytes([tile[12], tile[13]])),
        f16_to_f32(u16::from_le_bytes([tile[14], tile[15]])),
    ];
    (scales, zbs)
}

/// Unpack a `272 B` `Tile4x128` into 4 L1-resident `[i8; 128]` rows using pure unit-stride
/// two's-complement sign extension (`((b << 4) as i8) >> 4` and `(b as i8) >> 4`) so LLVM
/// emits `shl.16b` + `sshr.16b` with zero interleave shuffles and avoids the `zext` trap.
#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(always)]
fn unpack_tile4x128_i8(tile: &[u8; TILE_4X128_BYTES]) -> [[i8; 128]; 4] {
    let mut w = [[0i8; 128]; 4];
    for (r, wr) in w.iter_mut().enumerate() {
        let src = &tile[16 + r * 64..16 + (r + 1) * 64];
        let (lo, hi) = wr.split_at_mut(64);
        for p in 0..64 {
            let b = src[p];
            lo[p] = ((b << 4) as i8) >> 4;
            hi[p] = (b as i8) >> 4;
        }
    }
    w
}

/// Unpack a `272 B` `Tile4x128` into 4 L1-resident `[i16; 128]` rows for `x86_64` `vpmaddwd`.
/// Widens `u8 -> i16` before shifting so LLVM emits native `vpmovzxbw` + `vpsllw` + `vpsraw`
/// instead of emulating signed byte arithmetic right shifts.
#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
fn unpack_tile4x128_i16(tile: &[u8; TILE_4X128_BYTES]) -> [[i16; 128]; 4] {
    let mut w = [[0i16; 128]; 4];
    for (r, wr) in w.iter_mut().enumerate() {
        let src = &tile[16 + r * 64..16 + (r + 1) * 64];
        let (lo, hi) = wr.split_at_mut(64);
        for p in 0..64 {
            let b = i16::from(src[p]);
            lo[p] = (b << 12) >> 12;
            hi[p] = (b << 8) >> 12;
        }
    }
    w
}

/// Safe-Rust `4 rows x 4 cols` (`i8 x i8 -> i32`) microkernel for `aarch64` (`sdot.4s`).
#[cfg(any(not(any(target_arch = "x86_64", target_arch = "wasm32")), test))]
#[inline(never)]
fn dot_i8_128_4x4(
    w: &[[i8; 128]; 4], x0: &[i8; 128], x1: &[i8; 128], x2: &[i8; 128], x3: &[i8; 128],
) -> [[i32; 4]; 4] {
    let (w0, w1, w2, w3) = (&w[0], &w[1], &w[2], &w[3]);
    let (mut a00, mut a01, mut a02, mut a03) = (0i32, 0i32, 0i32, 0i32);
    let (mut a10, mut a11, mut a12, mut a13) = (0i32, 0i32, 0i32, 0i32);
    let (mut a20, mut a21, mut a22, mut a23) = (0i32, 0i32, 0i32, 0i32);
    let (mut a30, mut a31, mut a32, mut a33) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..128 {
        let (v0, v1, v2, v3) = (
            i32::from(w0[k]), i32::from(w1[k]), i32::from(w2[k]), i32::from(w3[k]),
        );
        let (u0, u1, u2, u3) = (
            i32::from(x0[k]), i32::from(x1[k]), i32::from(x2[k]), i32::from(x3[k]),
        );
        a00 += v0 * u0; a01 += v0 * u1; a02 += v0 * u2; a03 += v0 * u3;
        a10 += v1 * u0; a11 += v1 * u1; a12 += v1 * u2; a13 += v1 * u3;
        a20 += v2 * u0; a21 += v2 * u1; a22 += v2 * u2; a23 += v2 * u3;
        a30 += v3 * u0; a31 += v3 * u1; a32 += v3 * u2; a33 += v3 * u3;
    }
    [
        [a00, a01, a02, a03],
        [a10, a11, a12, a13],
        [a20, a21, a22, a23],
        [a30, a31, a32, a33],
    ]
}

/// Safe-Rust `4 rows x 1 col` (`i8 x i8 -> i32`) tail microkernel (`sdot.4s` / `simd128`).
#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(never)]
fn dot_i8_128_4x1(w: &[[i8; 128]; 4], x0: &[i8; 128]) -> [i32; 4] {
    let (w0, w1, w2, w3) = (&w[0], &w[1], &w[2], &w[3]);
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..128 {
        let u0 = i32::from(x0[k]);
        a0 += i32::from(w0[k]) * u0;
        a1 += i32::from(w1[k]) * u0;
        a2 += i32::from(w2[k]) * u0;
        a3 += i32::from(w3[k]) * u0;
    }
    [a0, a1, a2, a3]
}

/// Safe-Rust `4 rows x 2 cols` pairwise (`i16 x i16 -> i32`) microkernel for `x86_64` (`x86-64-v3`).
/// Emits textbook zero-spill 256-bit `vpmaddwd` + `vpaddd` (`13/16` YMM registers, `0` `%rsp` spills)
/// when inlined into `tile4x128_eval_group_i16_4x2` (which uses `as_chunks::<2>()` so no bounds
/// checks inhibit LLVM's SLP vectorizer).
#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn dot_i16_128_4x2_pairwise(
    w: &[[i16; 128]; 4], x0: &[i16; 128], x1: &[i16; 128],
) -> [[i32; 2]; 4] {
    let mut acc = [[[0i32; 8]; 2]; 4];
    for blk in 0..8 {
        let base = blk * 16;
        for l in 0..8 {
            let (j0, j1) = (base + 2 * l, base + 2 * l + 1);
            let p00 = i32::from(w[0][j0]) * i32::from(x0[j0]) + i32::from(w[0][j1]) * i32::from(x0[j1]);
            let p01 = i32::from(w[0][j0]) * i32::from(x1[j0]) + i32::from(w[0][j1]) * i32::from(x1[j1]);
            let p10 = i32::from(w[1][j0]) * i32::from(x0[j0]) + i32::from(w[1][j1]) * i32::from(x0[j1]);
            let p11 = i32::from(w[1][j0]) * i32::from(x1[j0]) + i32::from(w[1][j1]) * i32::from(x1[j1]);
            let p20 = i32::from(w[2][j0]) * i32::from(x0[j0]) + i32::from(w[2][j1]) * i32::from(x0[j1]);
            let p21 = i32::from(w[2][j0]) * i32::from(x1[j0]) + i32::from(w[2][j1]) * i32::from(x1[j1]);
            let p30 = i32::from(w[3][j0]) * i32::from(x0[j0]) + i32::from(w[3][j1]) * i32::from(x0[j1]);
            let p31 = i32::from(w[3][j0]) * i32::from(x1[j0]) + i32::from(w[3][j1]) * i32::from(x1[j1]);
            acc[0][0][l] = acc[0][0][l].wrapping_add(p00);
            acc[0][1][l] = acc[0][1][l].wrapping_add(p01);
            acc[1][0][l] = acc[1][0][l].wrapping_add(p10);
            acc[1][1][l] = acc[1][1][l].wrapping_add(p11);
            acc[2][0][l] = acc[2][0][l].wrapping_add(p20);
            acc[2][1][l] = acc[2][1][l].wrapping_add(p21);
            acc[3][0][l] = acc[3][0][l].wrapping_add(p30);
            acc[3][1][l] = acc[3][1][l].wrapping_add(p31);
        }
    }
    let mut out = [[0i32; 2]; 4];
    for r in 0..4 {
        for c in 0..2 {
            let a = acc[r][c];
            out[r][c] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        }
    }
    out
}

/// Safe-Rust `4 rows x 1 col` pairwise (`i16 x i16 -> i32`) tail microkernel for `x86_64`.
/// Fixed 16-element chunks with `8` pairwise lanes emit 70-96 insns, zero `%rsp`, and zero `pinsr/extr`
/// on both AVX-512 VNNI and AVX2 (`x86-64-v3`).
#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
#[allow(clippy::needless_range_loop)]
fn dot_i16_128_4x1_pairwise(w: &[[i16; 128]; 4], x0: &[i16; 128]) -> [i32; 4] {
    let mut acc = [[0i32; 8]; 4];
    for blk in 0..8 {
        let base = blk * 16;
        let xb: &[i16; 16] = x0[base..base + 16].try_into().unwrap();
        for r in 0..4 {
            let wb: &[i16; 16] = w[r][base..base + 16].try_into().unwrap();
            for l in 0..8 {
                let (j0, j1) = (2 * l, 2 * l + 1);
                acc[r][l] = acc[r][l].wrapping_add(
                    i32::from(wb[j0]) * i32::from(xb[j0]) + i32::from(wb[j1]) * i32::from(xb[j1]),
                );
            }
        }
    }
    let mut out = [0i32; 4];
    for r in 0..4 {
        let a = acc[r];
        out[r] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    }
    out
}

/// Safe-Rust flat `4 rows x 2 cols` (`i8 x i8 -> i32`) microkernel for `wasm32` (`+simd128`) and `aarch64` tails.
/// Flat `0..128` iteration emits zero-shuffle `i16x8.extend_*` + `i32x4.extmul_*` + `i32x4.add` / `sdot.4s`.
#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(never)]
fn dot_i8_128_4x2_flat(
    w: &[[i8; 128]; 4], x0: &[i8; 128], x1: &[i8; 128],
) -> [[i32; 2]; 4] {
    let (w0, w1, w2, w3) = (&w[0], &w[1], &w[2], &w[3]);
    let (mut a00, mut a01) = (0i32, 0i32);
    let (mut a10, mut a11) = (0i32, 0i32);
    let (mut a20, mut a21) = (0i32, 0i32);
    let (mut a30, mut a31) = (0i32, 0i32);
    for j in 0..128 {
        let (u0, u1) = (i32::from(x0[j]), i32::from(x1[j]));
        let (v0, v1, v2, v3) = (i32::from(w0[j]), i32::from(w1[j]), i32::from(w2[j]), i32::from(w3[j]));
        a00 += v0 * u0; a01 += v0 * u1;
        a10 += v1 * u0; a11 += v1 * u1;
        a20 += v2 * u0; a21 += v2 * u1;
        a30 += v3 * u0; a31 += v3 * u1;
    }
    [[a00, a01], [a10, a11], [a20, a21], [a30, a31]]
}

#[cfg(any(not(any(target_arch = "x86_64", target_arch = "wasm32")), test))]
#[inline(always)]
fn tile4x128_eval_group_i8_4x4<const IS_FIRST: bool>(
    tile: &[u8; TILE_4X128_BYTES],
    xg: &[[i8; 128]],
    xsg: &[f32],
    xmg: &[f32],
    m_len: usize,
    sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let m_len = m_len.min(xg.len()).min(xsg.len()).min(xmg.len()).min(TILE_M_BLK);
    let (ws, wzb) = unpack_tile4x128_scales_biases(tile);
    let w = unpack_tile4x128_i8(tile);
    let mut c = 0usize;
    while c + 4 <= m_len {
        let dots = dot_i8_128_4x4(&w, &xg[c], &xg[c + 1], &xg[c + 2], &xg[c + 3]);
        for r in 0..4 {
            let (s, zb) = (ws[r], wzb[r]);
            for k in 0..4 {
                let term = fma_f32(dots[r][k] as f32, s * xsg[c + k], zb * xmg[c + k]);
                if IS_FIRST { sums[r][c + k] = term; } else { sums[r][c + k] += term; }
            }
        }
        c += 4;
    }
    if c + 2 <= m_len {
        let dots = dot_i8_128_4x2_flat(&w, &xg[c], &xg[c + 1]);
        for r in 0..4 {
            let (s, zb) = (ws[r], wzb[r]);
            let t0 = fma_f32(dots[r][0] as f32, s * xsg[c], zb * xmg[c]);
            let t1 = fma_f32(dots[r][1] as f32, s * xsg[c + 1], zb * xmg[c + 1]);
            if IS_FIRST {
                sums[r][c] = t0;
                sums[r][c + 1] = t1;
            } else {
                sums[r][c] += t0;
                sums[r][c + 1] += t1;
            }
        }
        c += 2;
    }
    if c < m_len {
        let dots = dot_i8_128_4x1(&w, &xg[c]);
        let (xs, xsum) = (xsg[c], xmg[c]);
        for r in 0..4 {
            let term = fma_f32(dots[r] as f32, ws[r] * xs, wzb[r] * xsum);
            if IS_FIRST { sums[r][c] = term; } else { sums[r][c] += term; }
        }
    }
}

#[cfg(any(not(any(target_arch = "x86_64", target_arch = "wasm32")), test))]
fn tile4x128_eval_block_i8_4x4(
    rb_tiles: &[[u8; TILE_4X128_BYTES]], quant: &QuantizedActivations,
    m_nodes: usize, m_base: usize, m_len: usize, sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let Some((first_tile, rest_tiles)) = rb_tiles.split_first() else {
        return;
    };
    let x_groups = quant.values_i8[..m_nodes * rb_tiles.len() * 128].as_chunks::<128>().0;
    let mut g_off = m_base;
    tile4x128_eval_group_i8_4x4::<true>(
        first_tile,
        &x_groups[g_off..g_off + m_len],
        &quant.scales[g_off..g_off + m_len],
        &quant.sums[g_off..g_off + m_len],
        m_len,
        sums,
    );
    for tile in rest_tiles {
        g_off += m_nodes;
        tile4x128_eval_group_i8_4x4::<false>(
            tile,
            &x_groups[g_off..g_off + m_len],
            &quant.scales[g_off..g_off + m_len],
            &quant.sums[g_off..g_off + m_len],
            m_len,
            sums,
        );
    }
}

/// Register-only fused `4 rows x 1 col` nibble-unpack + pairwise dot (`Tile4x128`, `x86_64`).
/// Unpacks each 16-byte chunk in registers and mirrors `dot_i16_128_4x2_pairwise` so LLVM emits
/// direct `vpdpwssd` / `vpmaddwd` with zero 1 KiB `w_buf` stack roundtrip and zero spills.
#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
#[allow(clippy::needless_range_loop)]
fn dot_tile4x128_i16_4x1(tile: &[u8; TILE_4X128_BYTES], x0: &[i16; 128]) -> [i32; 4] {
    let mut acc = [[0i32; 8]; 4];
    for blk in 0..4 {
        let base = blk * 16;
        let xl: &[i16; 16] = x0[base..base + 16].try_into().unwrap();
        let xh: &[i16; 16] = x0[64 + base..80 + base].try_into().unwrap();
        let mut wl = [[0i16; 16]; 4];
        let mut wh = [[0i16; 16]; 4];
        for r in 0..4 {
            let src: &[u8; 16] = tile[16 + r * 64 + base..32 + r * 64 + base].try_into().unwrap();
            for p in 0..16 {
                let b = i16::from(src[p]);
                wl[r][p] = (b << 12) >> 12;
                wh[r][p] = (b << 8) >> 12;
            }
        }
        for l in 0..8 {
            let (j0, j1) = (2 * l, 2 * l + 1);
            let (ul0, ul1) = (i32::from(xl[j0]), i32::from(xl[j1]));
            let (uh0, uh1) = (i32::from(xh[j0]), i32::from(xh[j1]));
            let pl0 = i32::from(wl[0][j0]) * ul0 + i32::from(wl[0][j1]) * ul1;
            let ph0 = i32::from(wh[0][j0]) * uh0 + i32::from(wh[0][j1]) * uh1;
            let pl1 = i32::from(wl[1][j0]) * ul0 + i32::from(wl[1][j1]) * ul1;
            let ph1 = i32::from(wh[1][j0]) * uh0 + i32::from(wh[1][j1]) * uh1;
            let pl2 = i32::from(wl[2][j0]) * ul0 + i32::from(wl[2][j1]) * ul1;
            let ph2 = i32::from(wh[2][j0]) * uh0 + i32::from(wh[2][j1]) * uh1;
            let pl3 = i32::from(wl[3][j0]) * ul0 + i32::from(wl[3][j1]) * ul1;
            let ph3 = i32::from(wh[3][j0]) * uh0 + i32::from(wh[3][j1]) * uh1;
            acc[0][l] = acc[0][l].wrapping_add(pl0).wrapping_add(ph0);
            acc[1][l] = acc[1][l].wrapping_add(pl1).wrapping_add(ph1);
            acc[2][l] = acc[2][l].wrapping_add(pl2).wrapping_add(ph2);
            acc[3][l] = acc[3][l].wrapping_add(pl3).wrapping_add(ph3);
        }
    }
    let mut out = [0i32; 4];
    for r in 0..4 {
        let a = acc[r];
        out[r] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    }
    out
}

#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
fn tile4x128_eval_group_i16_m1<const IS_FIRST: bool>(
    tile: &[u8; TILE_4X128_BYTES],
    x0: &[i16; 128],
    xs: f32,
    xm: f32,
    s: &mut [f32; 4],
) {
    let (ws, wzb) = unpack_tile4x128_scales_biases(tile);
    let dots = dot_tile4x128_i16_4x1(tile, x0);
    for r in 0..4 {
        let term = fma_f32(dots[r] as f32, ws[r] * xs, wzb[r] * xm);
        if IS_FIRST { s[r] = term; } else { s[r] += term; }
    }
}

/// Register-accumulated `m_len == 1` `Tile4x128` evaluator for `x86_64`.
#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
fn tile4x128_eval_block_i16_m1(
    rb_tiles: &[[u8; TILE_4X128_BYTES]], quant: &QuantizedActivations,
    m_nodes: usize, m_base: usize, sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let Some((first_tile, rest_tiles)) = rb_tiles.split_first() else {
        return;
    };
    let x_groups = quant.values[..m_nodes * rb_tiles.len() * 128].as_chunks::<128>().0;
    let mut s = [0.0f32; 4];
    let mut idx = m_base;
    tile4x128_eval_group_i16_m1::<true>(
        first_tile, &x_groups[idx], quant.scales[idx], quant.sums[idx], &mut s,
    );
    for tile in rest_tiles {
        idx += m_nodes;
        tile4x128_eval_group_i16_m1::<false>(
            tile, &x_groups[idx], quant.scales[idx], quant.sums[idx], &mut s,
        );
    }
    for r in 0..4 {
        sums[r][0] = s[r];
    }
}

#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile4x128_eval_group_i16_m2<const IS_FIRST: bool>(
    tile: &[u8; TILE_4X128_BYTES],
    x0: &[i16; 128],
    x1: &[i16; 128],
    xs0: f32,
    xs1: f32,
    xm0: f32,
    xm1: f32,
    s: &mut [[f32; 2]; 4],
) {
    let (ws, wzb) = unpack_tile4x128_scales_biases(tile);
    let w = unpack_tile4x128_i16(tile);
    let dots = dot_i16_128_4x2_pairwise(&w, x0, x1);
    for r in 0..4 {
        let t0 = fma_f32(dots[r][0] as f32, ws[r] * xs0, wzb[r] * xm0);
        let t1 = fma_f32(dots[r][1] as f32, ws[r] * xs1, wzb[r] * xm1);
        if IS_FIRST {
            s[r][0] = t0;
            s[r][1] = t1;
        } else {
            s[r][0] += t0;
            s[r][1] += t1;
        }
    }
}

/// Register-accumulated `m_len == 2` `Tile4x128` evaluator for `x86_64` using the zero-spill
/// `dot_i16_128_4x2_pairwise` kernel (`vpdpwssd %zmm` / `vpmaddwd %ymm`) while keeping `s` in registers.
#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
fn tile4x128_eval_block_i16_m2(
    rb_tiles: &[[u8; TILE_4X128_BYTES]], quant: &QuantizedActivations,
    m_nodes: usize, m_base: usize, sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let Some((first_tile, rest_tiles)) = rb_tiles.split_first() else {
        return;
    };
    let x_groups = quant.values[..m_nodes * rb_tiles.len() * 128].as_chunks::<128>().0;
    let mut s = [[0.0f32; 2]; 4];
    let mut idx = m_base;
    tile4x128_eval_group_i16_m2::<true>(
        first_tile,
        &x_groups[idx],
        &x_groups[idx + 1],
        quant.scales[idx],
        quant.scales[idx + 1],
        quant.sums[idx],
        quant.sums[idx + 1],
        &mut s,
    );
    for tile in rest_tiles {
        idx += m_nodes;
        tile4x128_eval_group_i16_m2::<false>(
            tile,
            &x_groups[idx],
            &x_groups[idx + 1],
            quant.scales[idx],
            quant.scales[idx + 1],
            quant.sums[idx],
            quant.sums[idx + 1],
            &mut s,
        );
    }
    for r in 0..4 {
        sums[r][0] = s[r][0];
        sums[r][1] = s[r][1];
    }
}

#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn tile4x128_eval_group_i16_4x2<const IS_FIRST: bool>(
    w: &[[i16; 128]; 4],
    ws: &[f32; 4],
    wzb: &[f32; 4],
    xg: &[[i16; 128]],
    xsg: &[f32],
    xmg: &[f32],
    m_len: usize,
    sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let m_len = m_len.min(xg.len()).min(xsg.len()).min(xmg.len()).min(TILE_M_BLK);
    let (xg_pairs, xg_rem) = xg[..m_len].as_chunks::<2>();
    let (xs_pairs, xs_rem) = xsg[..m_len].as_chunks::<2>();
    let (xm_pairs, xm_rem) = xmg[..m_len].as_chunks::<2>();
    for (idx, ((xp, xsp), xmp)) in xg_pairs.iter().zip(xs_pairs).zip(xm_pairs).enumerate() {
        let c = idx * 2;
        let dots = dot_i16_128_4x2_pairwise(w, &xp[0], &xp[1]);
        let (xs0, xs1) = (xsp[0], xsp[1]);
        let (xm0, xm1) = (xmp[0], xmp[1]);
        for r in 0..4 {
            let (s, zb) = (ws[r], wzb[r]);
            let t0 = fma_f32(dots[r][0] as f32, s * xs0, zb * xm0);
            let t1 = fma_f32(dots[r][1] as f32, s * xs1, zb * xm1);
            if IS_FIRST {
                sums[r][c] = t0;
                sums[r][c + 1] = t1;
            } else {
                sums[r][c] += t0;
                sums[r][c + 1] += t1;
            }
        }
    }
    if let (Some(x0), Some(&xs), Some(&xsum)) = (xg_rem.first(), xs_rem.first(), xm_rem.first()) {
        let c = xg_pairs.len() * 2;
        let dots = dot_i16_128_4x1_pairwise(w, x0);
        for r in 0..4 {
            let term = fma_f32(dots[r] as f32, ws[r] * xs, wzb[r] * xsum);
            if IS_FIRST { sums[r][c] = term; } else { sums[r][c] += term; }
        }
    }
}

#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
fn tile4x128_eval_tile_i16_4x2<const IS_FIRST: bool>(
    tile: &[u8; TILE_4X128_BYTES],
    xg: &[[i16; 128]],
    xsg: &[f32],
    xmg: &[f32],
    m_len: usize,
    sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let (ws, wzb) = unpack_tile4x128_scales_biases(tile);
    let w = unpack_tile4x128_i16(tile);
    tile4x128_eval_group_i16_4x2::<IS_FIRST>(&w, &ws, &wzb, xg, xsg, xmg, m_len, sums);
}

#[cfg(any(target_arch = "x86_64", test))]
fn tile4x128_eval_block_i16_4x2(
    rb_tiles: &[[u8; TILE_4X128_BYTES]], quant: &QuantizedActivations,
    m_nodes: usize, m_base: usize, m_len: usize, sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    if m_len == 1 {
        tile4x128_eval_block_i16_m1(rb_tiles, quant, m_nodes, m_base, sums);
        return;
    }
    if m_len == 2 {
        tile4x128_eval_block_i16_m2(rb_tiles, quant, m_nodes, m_base, sums);
        return;
    }
    let Some((first_tile, rest_tiles)) = rb_tiles.split_first() else {
        return;
    };
    let x_groups = quant.values[..m_nodes * rb_tiles.len() * 128].as_chunks::<128>().0;
    let mut g_off = m_base;
    tile4x128_eval_tile_i16_4x2::<true>(
        first_tile,
        &x_groups[g_off..g_off + m_len],
        &quant.scales[g_off..g_off + m_len],
        &quant.sums[g_off..g_off + m_len],
        m_len,
        sums,
    );
    for tile in rest_tiles {
        g_off += m_nodes;
        tile4x128_eval_tile_i16_4x2::<false>(
            tile,
            &x_groups[g_off..g_off + m_len],
            &quant.scales[g_off..g_off + m_len],
            &quant.sums[g_off..g_off + m_len],
            m_len,
            sums,
        );
    }
}

#[cfg(any(target_arch = "wasm32", test))]
#[inline(always)]
fn tile4x128_eval_group_i8_4x2<const IS_FIRST: bool>(
    tile: &[u8; TILE_4X128_BYTES],
    xg: &[[i8; 128]],
    xsg: &[f32],
    xmg: &[f32],
    m_len: usize,
    sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let m_len = m_len.min(xg.len()).min(xsg.len()).min(xmg.len()).min(TILE_M_BLK);
    let (ws, wzb) = unpack_tile4x128_scales_biases(tile);
    let w = unpack_tile4x128_i8(tile);
    let mut c = 0usize;
    while c + 2 <= m_len {
        let dots = dot_i8_128_4x2_flat(&w, &xg[c], &xg[c + 1]);
        for r in 0..4 {
            let (s, zb) = (ws[r], wzb[r]);
            let t0 = fma_f32(dots[r][0] as f32, s * xsg[c], zb * xmg[c]);
            let t1 = fma_f32(dots[r][1] as f32, s * xsg[c + 1], zb * xmg[c + 1]);
            if IS_FIRST {
                sums[r][c] = t0;
                sums[r][c + 1] = t1;
            } else {
                sums[r][c] += t0;
                sums[r][c + 1] += t1;
            }
        }
        c += 2;
    }
    if c < m_len {
        let dots = dot_i8_128_4x1(&w, &xg[c]);
        let (xs, xsum) = (xsg[c], xmg[c]);
        for r in 0..4 {
            let term = fma_f32(dots[r] as f32, ws[r] * xs, wzb[r] * xsum);
            if IS_FIRST { sums[r][c] = term; } else { sums[r][c] += term; }
        }
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn tile4x128_eval_block_i8_4x2(
    rb_tiles: &[[u8; TILE_4X128_BYTES]], quant: &QuantizedActivations,
    m_nodes: usize, m_base: usize, m_len: usize, sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    let Some((first_tile, rest_tiles)) = rb_tiles.split_first() else {
        return;
    };
    let x_groups = quant.values_i8[..m_nodes * rb_tiles.len() * 128].as_chunks::<128>().0;
    let mut g_off = m_base;
    tile4x128_eval_group_i8_4x2::<true>(
        first_tile,
        &x_groups[g_off..g_off + m_len],
        &quant.scales[g_off..g_off + m_len],
        &quant.sums[g_off..g_off + m_len],
        m_len,
        sums,
    );
    for tile in rest_tiles {
        g_off += m_nodes;
        tile4x128_eval_group_i8_4x2::<false>(
            tile,
            &x_groups[g_off..g_off + m_len],
            &quant.scales[g_off..g_off + m_len],
            &quant.sums[g_off..g_off + m_len],
            m_len,
            sums,
        );
    }
}

#[inline]
fn tile4x128_eval_block_arch(
    rb_tiles: &[[u8; TILE_4X128_BYTES]], quant: &QuantizedActivations,
    m_nodes: usize, m_base: usize, m_len: usize, sums: &mut [[f32; TILE_M_BLK]; 4],
) {
    #[cfg(target_arch = "x86_64")]
    { tile4x128_eval_block_i16_4x2(rb_tiles, quant, m_nodes, m_base, m_len, sums); }
    #[cfg(target_arch = "wasm32")]
    { tile4x128_eval_block_i8_4x2(rb_tiles, quant, m_nodes, m_base, m_len, sums); }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "wasm32")))]
    { tile4x128_eval_block_i8_4x4(rb_tiles, quant, m_nodes, m_base, m_len, sums); }
}

/// Hoisted-L1 multi-arch SIMD GEMM for a contiguous row-block range `[rb_start, rb_end)` of `QLinearTile4x128`.
#[allow(clippy::too_many_arguments)]
fn tile4x128_matmul_rb_range(
    data: &[u8],
    q: &QLinearTile4x128,
    quant: &QuantizedActivations,
    m_nodes: usize,
    rb_start: usize,
    rb_end: usize,
    out: &mut [f32],
    out_stride: usize,
    out_r_base: usize,
    accumulate: bool,
    mut is_cancelled: impl FnMut(usize) -> bool,
) -> Option<()> {
    let tiles = data[q.w_off..q.w_off + q.w_len].as_chunks::<TILE_4X128_BYTES>().0;
    let (rows, groups) = (q.rows, q.groups_per_row);
    // Hoisted outside `rb` loop: `tile4x128_eval_block_arch` overwrites `[0..m_len]` on `g == 0`,
    // eliminating the 2 KiB per-row-block `memset`.
    let mut sums = [[0.0f32; TILE_M_BLK]; 4];
    for rb in rb_start..rb_end {
        if is_cancelled(rb) { return None; }
        let r_base = rb * 4;
        let valid_rows = (rows - r_base).min(4);
        let out_r = out_r_base + (rb - rb_start) * 4;
        let rb_tiles = &tiles[rb * groups..(rb + 1) * groups];
        let mut m_base = 0usize;
        while m_base < m_nodes {
            let m_len = (m_nodes - m_base).min(TILE_M_BLK);
            tile4x128_eval_block_arch(rb_tiles, quant, m_nodes, m_base, m_len, &mut sums);
            if valid_rows == 4 {
                store_4rows_slice(
                    &sums[0], &sums[1], &sums[2], &sums[3],
                    out, m_base, m_len, out_stride, out_r, accumulate,
                );
            } else {
                for (i, row_sums) in sums.iter().enumerate().take(valid_rows) {
                    store_1row_slice(row_sums, out, m_base, m_len, out_stride, out_r + i, accumulate);
                }
            }
            m_base += m_len;
        }
    }
    Some(())
}

/// Hoisted-L1 multi-arch SIMD GEMM for `QLinearTile4x128`.
#[allow(clippy::too_many_arguments)]
fn tile4x128_matmul_tiled(
    data: &[u8], q: &QLinearTile4x128, quant: &QuantizedActivations, m_nodes: usize,
    out: &mut [f32], accumulate: bool, cancel: Option<NeuralCancelToken<'_>>,
) -> Option<()> {
    tile4x128_matmul_rb_range(
        data, q, quant, m_nodes, 0, q.row_blocks, out, q.rows, 0, accumulate,
        |_| cancel.is_some_and(|c| c.is_cancelled()),
    )
}

#[allow(clippy::too_many_arguments)]
fn tile4x128_exact_log_z_rb_range(
    data: &[u8],
    qt: &QLinearTile4x128,
    quant: &QuantizedActivations,
    m_scored: usize,
    rb_start: usize,
    rb_end: usize,
    logz_max: &mut [f32],
    logz_sum: &mut [f32],
    mut is_cancelled: impl FnMut(usize) -> bool,
) -> Option<()> {
    let tiles = data[qt.w_off..qt.w_off + qt.w_len].as_chunks::<TILE_4X128_BYTES>().0;
    let (vocab_size, groups) = (qt.rows, qt.groups_per_row);
    let mut sums = [[0.0f32; TILE_M_BLK]; 4];
    for rb in rb_start..rb_end {
        if is_cancelled(rb) { return None; }
        let r_base = rb * 4;
        let valid_rows = (vocab_size - r_base).min(4);
        let rb_tiles = &tiles[rb * groups..(rb + 1) * groups];
        let mut m_base = 0usize;
        while m_base < m_scored {
            let m_len = (m_scored - m_base).min(TILE_M_BLK);
            tile4x128_eval_block_arch(rb_tiles, quant, m_scored, m_base, m_len, &mut sums);
            if valid_rows == 4 {
                update_online_lse_4_slice(
                    &sums[0][..m_len], &sums[1][..m_len], &sums[2][..m_len], &sums[3][..m_len],
                    &mut logz_max[m_base..m_base + m_len],
                    &mut logz_sum[m_base..m_base + m_len],
                );
            } else {
                for row_sums in sums.iter().take(valid_rows) {
                    update_online_lse_1_slice(
                        &row_sums[..m_len],
                        &mut logz_max[m_base..m_base + m_len],
                        &mut logz_sum[m_base..m_base + m_len],
                    );
                }
            }
            m_base += m_len;
        }
    }
    Some(())
}

// A 1024-wide block stays within i32 even for -128 weights and -16383 activations.
#[inline]
fn dot_i8_i16(w: &[u8], x: &[i16]) -> i32 {
    let n = w.len().min(x.len());
    let mut sum = 0i32;
    for (&wb, &xv) in w[..n].iter().zip(&x[..n]) {
        sum += i32::from(wb as i8) * i32::from(xv);
    }
    sum
}

/// Pure-integer `4 rows x 4 nodes` (`i8 x i16 -> i32`) register-tiled microkernel.
/// Scalar `a00..a33` reductions let LLVM vectorize along `k` (`smlal.4s` / `vpmaddwd`)
/// with zero register spills and zero activation repacking.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dot_i8_i16_4x4(
    w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8],
    x0: &[i16], x1: &[i16], x2: &[i16], x3: &[i16],
) -> [[i32; 4]; 4] {
    let k_len = w0.len().min(w1.len()).min(w2.len()).min(w3.len())
        .min(x0.len()).min(x1.len()).min(x2.len()).min(x3.len());
    let (w0, w1, w2, w3) = (&w0[..k_len], &w1[..k_len], &w2[..k_len], &w3[..k_len]);
    let (x0, x1, x2, x3) = (&x0[..k_len], &x1[..k_len], &x2[..k_len], &x3[..k_len]);
    let (mut a00, mut a01, mut a02, mut a03) = (0i32, 0i32, 0i32, 0i32);
    let (mut a10, mut a11, mut a12, mut a13) = (0i32, 0i32, 0i32, 0i32);
    let (mut a20, mut a21, mut a22, mut a23) = (0i32, 0i32, 0i32, 0i32);
    let (mut a30, mut a31, mut a32, mut a33) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..k_len {
        let (v0, v1, v2, v3) = (
            i32::from(w0[k] as i8), i32::from(w1[k] as i8),
            i32::from(w2[k] as i8), i32::from(w3[k] as i8),
        );
        let (u0, u1, u2, u3) = (
            i32::from(x0[k]), i32::from(x1[k]), i32::from(x2[k]), i32::from(x3[k]),
        );
        a00 += v0 * u0; a01 += v0 * u1; a02 += v0 * u2; a03 += v0 * u3;
        a10 += v1 * u0; a11 += v1 * u1; a12 += v1 * u2; a13 += v1 * u3;
        a20 += v2 * u0; a21 += v2 * u1; a22 += v2 * u2; a23 += v2 * u3;
        a30 += v3 * u0; a31 += v3 * u1; a32 += v3 * u2; a33 += v3 * u3;
    }
    [
        [a00, a01, a02, a03],
        [a10, a11, a12, a13],
        [a20, a21, a22, a23],
        [a30, a31, a32, a33],
    ]
}

#[inline(never)]
fn dot_i8_i16_4x1(w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8], x0: &[i16]) -> [i32; 4] {
    let k_len = w0.len().min(w1.len()).min(w2.len()).min(w3.len()).min(x0.len());
    let (w0, w1, w2, w3, x0) = (&w0[..k_len], &w1[..k_len], &w2[..k_len], &w3[..k_len], &x0[..k_len]);
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..k_len {
        let u0 = i32::from(x0[k]);
        a0 += i32::from(w0[k] as i8) * u0;
        a1 += i32::from(w1[k] as i8) * u0;
        a2 += i32::from(w2[k] as i8) * u0;
        a3 += i32::from(w3[k] as i8) * u0;
    }
    [a0, a1, a2, a3]
}

#[inline(never)]
fn dot_i8_i16_1x4(w0: &[u8], x0: &[i16], x1: &[i16], x2: &[i16], x3: &[i16]) -> [i32; 4] {
    let k_len = w0.len().min(x0.len()).min(x1.len()).min(x2.len()).min(x3.len());
    let (w0, x0, x1, x2, x3) = (&w0[..k_len], &x0[..k_len], &x1[..k_len], &x2[..k_len], &x3[..k_len]);
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..k_len {
        let v0 = i32::from(w0[k] as i8);
        a0 += v0 * i32::from(x0[k]);
        a1 += v0 * i32::from(x1[k]);
        a2 += v0 * i32::from(x2[k]);
        a3 += v0 * i32::from(x3[k]);
    }
    [a0, a1, a2, a3]
}

#[inline]
fn dot_u4_i16(w: &[u8], x: &[i16]) -> i32 {
    let w32: &[u8; 32] = w[..32].try_into().unwrap();
    let x64: &[i16; 64] = x[..64].try_into().unwrap();
    let mut sum = 0i32;
    for k in 0..32 {
        let b = w32[k];
        sum += i32::from((b & 15) as i16) * i32::from(x64[k])
            + i32::from((b >> 4) as i16) * i32::from(x64[32 + k]);
    }
    sum
}

/// Pure-integer `4 rows x 4 nodes` (`u4 x i16 -> i32`) register-tiled microkernel.
/// Unpacks each packed byte once across 4 nodes, using `i16` nibble widening so LLVM
/// emits `smlal.4s` / `vpmaddwd` with zero stack spills and zero float unpack buffers.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dot_u4_i16_4x4(
    w0: &[u8; 32], w1: &[u8; 32], w2: &[u8; 32], w3: &[u8; 32],
    x0: &[i16; 64], x1: &[i16; 64], x2: &[i16; 64], x3: &[i16; 64],
) -> [[i32; 4]; 4] {
    let (mut a00, mut a01, mut a02, mut a03) = (0i32, 0i32, 0i32, 0i32);
    let (mut a10, mut a11, mut a12, mut a13) = (0i32, 0i32, 0i32, 0i32);
    let (mut a20, mut a21, mut a22, mut a23) = (0i32, 0i32, 0i32, 0i32);
    let (mut a30, mut a31, mut a32, mut a33) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..32 {
        let (b0, b1, b2, b3) = (w0[k], w1[k], w2[k], w3[k]);
        let (e0, e1, e2, e3) = (
            i32::from((b0 & 15) as i16), i32::from((b1 & 15) as i16),
            i32::from((b2 & 15) as i16), i32::from((b3 & 15) as i16),
        );
        let (u0, u1, u2, u3) = (
            i32::from(x0[k]), i32::from(x1[k]), i32::from(x2[k]), i32::from(x3[k]),
        );
        a00 += e0 * u0; a01 += e0 * u1; a02 += e0 * u2; a03 += e0 * u3;
        a10 += e1 * u0; a11 += e1 * u1; a12 += e1 * u2; a13 += e1 * u3;
        a20 += e2 * u0; a21 += e2 * u1; a22 += e2 * u2; a23 += e2 * u3;
        a30 += e3 * u0; a31 += e3 * u1; a32 += e3 * u2; a33 += e3 * u3;

        let (o0, o1, o2, o3) = (
            i32::from((b0 >> 4) as i16), i32::from((b1 >> 4) as i16),
            i32::from((b2 >> 4) as i16), i32::from((b3 >> 4) as i16),
        );
        let (v0, v1, v2, v3) = (
            i32::from(x0[32 + k]), i32::from(x1[32 + k]),
            i32::from(x2[32 + k]), i32::from(x3[32 + k]),
        );
        a00 += o0 * v0; a01 += o0 * v1; a02 += o0 * v2; a03 += o0 * v3;
        a10 += o1 * v0; a11 += o1 * v1; a12 += o1 * v2; a13 += o1 * v3;
        a20 += o2 * v0; a21 += o2 * v1; a22 += o2 * v2; a23 += o2 * v3;
        a30 += o3 * v0; a31 += o3 * v1; a32 += o3 * v2; a33 += o3 * v3;
    }
    [
        [a00, a01, a02, a03],
        [a10, a11, a12, a13],
        [a20, a21, a22, a23],
        [a30, a31, a32, a33],
    ]
}

#[inline(always)]
fn dot_u4_i16_4x1(
    w0: &[u8; 32], w1: &[u8; 32], w2: &[u8; 32], w3: &[u8; 32], x0: &[i16; 64],
) -> [i32; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..32 {
        let (b0, b1, b2, b3) = (w0[k], w1[k], w2[k], w3[k]);
        let ue = i32::from(x0[k]);
        a0 += i32::from((b0 & 15) as i16) * ue;
        a1 += i32::from((b1 & 15) as i16) * ue;
        a2 += i32::from((b2 & 15) as i16) * ue;
        a3 += i32::from((b3 & 15) as i16) * ue;
        let uo = i32::from(x0[32 + k]);
        a0 += i32::from((b0 >> 4) as i16) * uo;
        a1 += i32::from((b1 >> 4) as i16) * uo;
        a2 += i32::from((b2 >> 4) as i16) * uo;
        a3 += i32::from((b3 >> 4) as i16) * uo;
    }
    [a0, a1, a2, a3]
}

#[inline(always)]
fn dot_u4_i16_1x4(
    w0: &[u8; 32], x0: &[i16; 64], x1: &[i16; 64], x2: &[i16; 64], x3: &[i16; 64],
) -> [i32; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    for k in 0..32 {
        let b0 = w0[k];
        let e0 = i32::from((b0 & 15) as i16);
        a0 += e0 * i32::from(x0[k]);
        a1 += e0 * i32::from(x1[k]);
        a2 += e0 * i32::from(x2[k]);
        a3 += e0 * i32::from(x3[k]);
        let o0 = i32::from((b0 >> 4) as i16);
        a0 += o0 * i32::from(x0[32 + k]);
        a1 += o0 * i32::from(x1[32 + k]);
        a2 += o0 * i32::from(x2[32 + k]);
        a3 += o0 * i32::from(x3[32 + k]);
    }
    [a0, a1, a2, a3]
}

#[inline]
fn quantized_i8_dot(data: &[u8], q: &QLinearInt8, row: usize, mi: usize, x: &QuantizedActivations) -> f32 {
    let groups = q.cols.div_ceil(1024);
    let w = &data[q.w_off + row * q.cols..q.w_off + (row + 1) * q.cols];
    let xv = &x.values[mi * q.cols..(mi + 1) * q.cols];
    let mut sum = 0.0;
    for (g, (wg, xg)) in w.chunks(1024).zip(xv.chunks(1024)).enumerate() {
        sum = fma_f32(dot_i8_i16(wg, xg) as f32, x.scales[mi * groups + g], sum);
    }
    sum * q.scales.get(data, row)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn q4_eval_4x4(
    w4: &[[u8; 32]], ws4: &[[u8; 4]], wm4: &[[u8; 4]],
    x4: &[[i16; 64]], xs4: &[f32], xm4: &[f32],
    n_groups: usize, init: [f32; 4],
) -> [[f32; 4]; 4] {
    let ng4 = n_groups * 4;
    if w4.len() < ng4 || ws4.len() < ng4 || wm4.len() < ng4 || x4.len() < ng4 || xs4.len() < ng4 || xm4.len() < ng4 {
        return [[init[0]; 4], [init[1]; 4], [init[2]; 4], [init[3]; 4]];
    }
    let (w0, r1) = w4[..ng4].split_at(n_groups);
    let (w1, r2) = r1.split_at(n_groups);
    let (w2, w3) = r2.split_at(n_groups);
    let (x0, rx1) = x4[..ng4].split_at(n_groups);
    let (x1, rx2) = rx1.split_at(n_groups);
    let (x2, x3) = rx2.split_at(n_groups);
    let (ws0, rws1) = ws4[..ng4].split_at(n_groups);
    let (ws1, rws2) = rws1.split_at(n_groups);
    let (ws2, ws3) = rws2.split_at(n_groups);
    let (wm0, rwm1) = wm4[..ng4].split_at(n_groups);
    let (wm1, rwm2) = rwm1.split_at(n_groups);
    let (wm2, wm3) = rwm2.split_at(n_groups);
    let (xs0, rxs1) = xs4[..ng4].split_at(n_groups);
    let (xs1, rxs2) = rxs1.split_at(n_groups);
    let (xs2, xs3) = rxs2.split_at(n_groups);
    let (xm0, rxm1) = xm4[..ng4].split_at(n_groups);
    let (xm1, rxm2) = rxm1.split_at(n_groups);
    let (xm2, xm3) = rxm2.split_at(n_groups);

    let mut sums = [[init[0]; 4], [init[1]; 4], [init[2]; 4], [init[3]; 4]];
    for g in 0..n_groups {
        let dots = dot_u4_i16_4x4(&w0[g], &w1[g], &w2[g], &w3[g], &x0[g], &x1[g], &x2[g], &x3[g]);
        let ws = [
            f32::from_le_bytes(ws0[g]), f32::from_le_bytes(ws1[g]),
            f32::from_le_bytes(ws2[g]), f32::from_le_bytes(ws3[g]),
        ];
        let wm = [
            f32::from_le_bytes(wm0[g]), f32::from_le_bytes(wm1[g]),
            f32::from_le_bytes(wm2[g]), f32::from_le_bytes(wm3[g]),
        ];
        let xs = [xs0[g], xs1[g], xs2[g], xs3[g]];
        let xm = [xm0[g], xm1[g], xm2[g], xm3[g]];
        for i in 0..4 {
            let (s, mn) = (ws[i], wm[i]);
            for c in 0..4 {
                sums[i][c] += fma_f32(dots[i][c] as f32, s * xs[c], mn * xm[c]);
            }
        }
    }
    sums
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn q4_eval_4x1(
    w4: &[[u8; 32]], ws4: &[[u8; 4]], wm4: &[[u8; 4]],
    x0: &[[i16; 64]], xs0: &[f32], xm0: &[f32],
    n_groups: usize, init: [f32; 4],
) -> [f32; 4] {
    let ng4 = n_groups * 4;
    if w4.len() < ng4 || ws4.len() < ng4 || wm4.len() < ng4 || x0.len() < n_groups || xs0.len() < n_groups || xm0.len() < n_groups {
        return init;
    }
    let (w0, r1) = w4[..ng4].split_at(n_groups);
    let (w1, r2) = r1.split_at(n_groups);
    let (w2, w3) = r2.split_at(n_groups);
    let (ws0, rws1) = ws4[..ng4].split_at(n_groups);
    let (ws1, rws2) = rws1.split_at(n_groups);
    let (ws2, ws3) = rws2.split_at(n_groups);
    let (wm0, rwm1) = wm4[..ng4].split_at(n_groups);
    let (wm1, rwm2) = rwm1.split_at(n_groups);
    let (wm2, wm3) = rwm2.split_at(n_groups);
    let mut sums = init;
    for g in 0..n_groups {
        let dots = dot_u4_i16_4x1(&w0[g], &w1[g], &w2[g], &w3[g], &x0[g]);
        let (xs, xsum) = (xs0[g], xm0[g]);
        sums[0] += fma_f32(dots[0] as f32, f32::from_le_bytes(ws0[g]) * xs, f32::from_le_bytes(wm0[g]) * xsum);
        sums[1] += fma_f32(dots[1] as f32, f32::from_le_bytes(ws1[g]) * xs, f32::from_le_bytes(wm1[g]) * xsum);
        sums[2] += fma_f32(dots[2] as f32, f32::from_le_bytes(ws2[g]) * xs, f32::from_le_bytes(wm2[g]) * xsum);
        sums[3] += fma_f32(dots[3] as f32, f32::from_le_bytes(ws3[g]) * xs, f32::from_le_bytes(wm3[g]) * xsum);
    }
    sums
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn q4_eval_1x4(
    w0: &[[u8; 32]], ws0: &[[u8; 4]], wm0: &[[u8; 4]],
    x4: &[[i16; 64]], xs4: &[f32], xm4: &[f32],
    n_groups: usize, init: f32,
) -> [f32; 4] {
    let ng4 = n_groups * 4;
    if w0.len() < n_groups || ws0.len() < n_groups || wm0.len() < n_groups || x4.len() < ng4 || xs4.len() < ng4 || xm4.len() < ng4 {
        return [init; 4];
    }
    let (x0, rx1) = x4[..ng4].split_at(n_groups);
    let (x1, rx2) = rx1.split_at(n_groups);
    let (x2, x3) = rx2.split_at(n_groups);
    let (xs0, rxs1) = xs4[..ng4].split_at(n_groups);
    let (xs1, rxs2) = rxs1.split_at(n_groups);
    let (xs2, xs3) = rxs2.split_at(n_groups);
    let (xm0, rxm1) = xm4[..ng4].split_at(n_groups);
    let (xm1, rxm2) = rxm1.split_at(n_groups);
    let (xm2, xm3) = rxm2.split_at(n_groups);
    let mut sums = [init; 4];
    for g in 0..n_groups {
        let dots = dot_u4_i16_1x4(&w0[g], &x0[g], &x1[g], &x2[g], &x3[g]);
        let (ws, wm) = (f32::from_le_bytes(ws0[g]), f32::from_le_bytes(wm0[g]));
        sums[0] += fma_f32(dots[0] as f32, ws * xs0[g], wm * xm0[g]);
        sums[1] += fma_f32(dots[1] as f32, ws * xs1[g], wm * xm1[g]);
        sums[2] += fma_f32(dots[2] as f32, ws * xs2[g], wm * xm2[g]);
        sums[3] += fma_f32(dots[3] as f32, ws * xs3[g], wm * xm3[g]);
    }
    sums
}

#[inline]
fn q4_eval_1x1(
    w0: &[[u8; 32]], ws0: &[[u8; 4]], wm0: &[[u8; 4]],
    x0: &[[i16; 64]], xs0: &[f32], xm0: &[f32],
    init: f32,
) -> f32 {
    let n_groups = w0.len().min(ws0.len()).min(wm0.len())
        .min(x0.len()).min(xs0.len()).min(xm0.len());
    let mut sum = init;
    for g in 0..n_groups {
        let dot = dot_u4_i16(&w0[g], &x0[g]);
        sum += fma_f32(dot as f32, f32::from_le_bytes(ws0[g]) * xs0[g], f32::from_le_bytes(wm0[g]) * xm0[g]);
    }
    sum
}

#[inline]
fn q8_eval_4x4(
    data: &[u8], q: &QLinearInt8, w_all: &[u8], r: usize, m: usize, x: &QuantizedActivations,
    biases: [f32; 4],
) -> [[f32; 4]; 4] {
    let cols = q.cols;
    let groups = cols.div_ceil(1024);
    let mut sums = [[0.0f32; 4]; 4];
    for g in 0..groups {
        let start = g * 1024;
        let end = (start + 1024).min(cols);
        let dots = dot_i8_i16_4x4(
            &w_all[r * cols + start..r * cols + end],
            &w_all[(r + 1) * cols + start..(r + 1) * cols + end],
            &w_all[(r + 2) * cols + start..(r + 2) * cols + end],
            &w_all[(r + 3) * cols + start..(r + 3) * cols + end],
            &x.values[m * cols + start..m * cols + end],
            &x.values[(m + 1) * cols + start..(m + 1) * cols + end],
            &x.values[(m + 2) * cols + start..(m + 2) * cols + end],
            &x.values[(m + 3) * cols + start..(m + 3) * cols + end],
        );
        for c in 0..4 {
            let xs = x.scales[(m + c) * groups + g];
            for i in 0..4 {
                sums[i][c] = fma_f32(dots[i][c] as f32, xs, sums[i][c]);
            }
        }
    }
    for i in 0..4 {
        let ws = q.scales.get(data, r + i);
        let b = biases[i];
        for s in &mut sums[i] {
            *s = fma_f32(*s, ws, b);
        }
    }
    sums
}

#[inline]
fn q8_eval_4x1(
    data: &[u8], q: &QLinearInt8, w_all: &[u8], r: usize, m: usize, x: &QuantizedActivations,
    biases: [f32; 4],
) -> [f32; 4] {
    let cols = q.cols;
    let groups = cols.div_ceil(1024);
    let mut sums = [0.0f32; 4];
    for g in 0..groups {
        let start = g * 1024;
        let end = (start + 1024).min(cols);
        let dots = dot_i8_i16_4x1(
            &w_all[r * cols + start..r * cols + end],
            &w_all[(r + 1) * cols + start..(r + 1) * cols + end],
            &w_all[(r + 2) * cols + start..(r + 2) * cols + end],
            &w_all[(r + 3) * cols + start..(r + 3) * cols + end],
            &x.values[m * cols + start..m * cols + end],
        );
        let xs = x.scales[m * groups + g];
        for i in 0..4 {
            sums[i] = fma_f32(dots[i] as f32, xs, sums[i]);
        }
    }
    for i in 0..4 {
        sums[i] = fma_f32(sums[i], q.scales.get(data, r + i), biases[i]);
    }
    sums
}

#[inline]
fn q8_eval_1x4(
    data: &[u8], q: &QLinearInt8, w_all: &[u8], r: usize, m: usize, x: &QuantizedActivations,
    bias: f32,
) -> [f32; 4] {
    let cols = q.cols;
    let groups = cols.div_ceil(1024);
    let mut sums = [0.0f32; 4];
    for g in 0..groups {
        let start = g * 1024;
        let end = (start + 1024).min(cols);
        let dots = dot_i8_i16_1x4(
            &w_all[r * cols + start..r * cols + end],
            &x.values[m * cols + start..m * cols + end],
            &x.values[(m + 1) * cols + start..(m + 1) * cols + end],
            &x.values[(m + 2) * cols + start..(m + 2) * cols + end],
            &x.values[(m + 3) * cols + start..(m + 3) * cols + end],
        );
        for c in 0..4 {
            sums[c] = fma_f32(dots[c] as f32, x.scales[(m + c) * groups + g], sums[c]);
        }
    }
    let ws = q.scales.get(data, r);
    for s in &mut sums {
        *s = fma_f32(*s, ws, bias);
    }
    sums
}

/// Pure-integer `4 rows x 4 nodes` (`u4 x i16 -> i32`) register-tiled GEMM for `QLinearInt4G64`.
#[allow(clippy::too_many_arguments)]
fn q4_matmul_i32_tiled(
    data: &[u8], q: &QLinearInt4G64, x: &QuantizedActivations, m_nodes: usize,
    out: &mut [f32], accumulate: bool, cancel: Option<NeuralCancelToken<'_>>,
) -> Option<()> {
    let (rows, n_groups) = (q.rows, q.n_groups);
    let ng4 = n_groups * 4;
    let w_chunks = data[q.w_off..q.w_off + q.w_len].as_chunks::<32>().0;
    let x_chunks = x.values[..m_nodes * q.cols].as_chunks::<64>().0;
    let mut r = 0usize;
    while r + 4 <= rows {
        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
        let r0 = r * n_groups;
        let w4 = &w_chunks[r0..r0 + ng4];
        let ws4 = q.scales.le_chunks(data, r0, ng4);
        let wm4 = q.mins.le_chunks(data, r0, ng4);
        let mut m = 0usize;
        while m + 4 <= m_nodes {
            let m0 = m * n_groups;
            let vals = q4_eval_4x4(
                w4, ws4, wm4,
                &x_chunks[m0..m0 + ng4], &x.scales[m0..m0 + ng4], &x.sums[m0..m0 + ng4],
                n_groups, [0.0; 4],
            );
            store_4rows_slice(&vals[0], &vals[1], &vals[2], &vals[3], out, m, 4, rows, r, accumulate);
            m += 4;
        }
        while m < m_nodes {
            let m0 = m * n_groups;
            let vals = q4_eval_4x1(
                w4, ws4, wm4,
                &x_chunks[m0..m0 + n_groups], &x.scales[m0..m0 + n_groups], &x.sums[m0..m0 + n_groups],
                n_groups, [0.0; 4],
            );
            let dst = &mut out[m * rows + r..m * rows + r + 4];
            if accumulate {
                for i in 0..4 { dst[i] += vals[i]; }
            } else {
                dst.copy_from_slice(&vals);
            }
            m += 1;
        }
        r += 4;
    }
    while r < rows {
        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
        let r0 = r * n_groups;
        let (w0, ws0, wm0) = (
            &w_chunks[r0..r0 + n_groups], q.scales.le_chunks(data, r0, n_groups), q.mins.le_chunks(data, r0, n_groups),
        );
        let mut m = 0usize;
        while m + 4 <= m_nodes {
            let m0 = m * n_groups;
            let vals = q4_eval_1x4(
                w0, ws0, wm0,
                &x_chunks[m0..m0 + ng4], &x.scales[m0..m0 + ng4], &x.sums[m0..m0 + ng4],
                n_groups, 0.0,
            );
            store_1row_slice(&vals, out, m, 4, rows, r, accumulate);
            m += 4;
        }
        while m < m_nodes {
            let m0 = m * n_groups;
            let v = q4_eval_1x1(
                w0, ws0, wm0, &x_chunks[m0..m0 + n_groups], &x.scales[m0..m0 + n_groups], &x.sums[m0..m0 + n_groups], 0.0,
            );
            let idx = m * rows + r;
            if accumulate { out[idx] += v; } else { out[idx] = v; }
            m += 1;
        }
        r += 1;
    }
    Some(())
}

/// Pure-integer `4 rows x 4 nodes` (`i8 x i16 -> i32`) register-tiled GEMM for `QLinearInt8` (`cols >= 512`).
#[allow(clippy::too_many_arguments)]
fn q8_matmul_i32_tiled(
    data: &[u8], q: &QLinearInt8, x: &QuantizedActivations, m_nodes: usize,
    out: &mut [f32], accumulate: bool, cancel: Option<NeuralCancelToken<'_>>,
) -> Option<()> {
    let rows = q.rows;
    let w_all = &data[q.w_off..q.w_off + q.w_len];
    let mut r = 0usize;
    while r + 4 <= rows {
        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
        let mut m = 0usize;
        while m + 4 <= m_nodes {
            let vals = q8_eval_4x4(data, q, w_all, r, m, x, [0.0; 4]);
            store_4rows_slice(&vals[0], &vals[1], &vals[2], &vals[3], out, m, 4, rows, r, accumulate);
            m += 4;
        }
        while m < m_nodes {
            let vals = q8_eval_4x1(data, q, w_all, r, m, x, [0.0; 4]);
            let dst = &mut out[m * rows + r..m * rows + r + 4];
            if accumulate {
                for i in 0..4 { dst[i] += vals[i]; }
            } else {
                dst.copy_from_slice(&vals);
            }
            m += 1;
        }
        r += 4;
    }
    while r < rows {
        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
        let mut m = 0usize;
        while m + 4 <= m_nodes {
            let vals = q8_eval_1x4(data, q, w_all, r, m, x, 0.0);
            store_1row_slice(&vals, out, m, 4, rows, r, accumulate);
            m += 4;
        }
        while m < m_nodes {
            let v = quantized_i8_dot(data, q, r, m, x);
            let idx = m * rows + r;
            if accumulate { out[idx] += v; } else { out[idx] = v; }
            m += 1;
        }
        r += 1;
    }
    Some(())
}

#[derive(Debug, Clone, Default)]
struct BpeScratch {
    next: Vec<usize>,
    prev: Vec<usize>,
    heap: BinaryHeap<Reverse<(u32, usize, usize, u16, u16, u16)>>,
}

impl BpeScratch {
    fn trim(&mut self, max_cap: usize) {
        self.next.clear();
        if self.next.capacity() > max_cap {
            self.next = Vec::new();
        }
        self.prev.clear();
        if self.prev.capacity() > max_cap {
            self.prev = Vec::new();
        }
        self.heap.clear();
        if self.heap.capacity() > max_cap * 2 {
            self.heap = BinaryHeap::new();
        }
    }
}

/// Per-character continuation NLL floor (nats) strictly inside confirmed pure-CJK true-OOV
/// personal entities (`confirmations >= 2 && !is_known_phrase`) or explicit `Pin` continuations.
/// Character-conserving so `TGRNN03-10L` (24K) and `TGRNN03-20L` (32K) stay vocab-granularity invariant.
pub const BPE_CONT_NLL_FLOOR_PER_CHAR: f64 = 3.5;

/// Normalized BPE byte interval `[cont_byte_start, byte_end)` of a protected pure-CJK entity
/// continuation (`cont_byte_start = entity_start + first_char.len_utf8()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtectedContRange {
    pub cont_byte_start: usize,
    pub byte_end: usize,
    pub cont_chars: usize,
}

/// Exact fractional UTF-8 character count covered by byte interval `[b0, b1)` inside normalized
/// UTF-8 string `norm_str`, accurately handling mixed 1/2/3/4-byte characters and byte-level BPE
/// splits without altering tokenization or KV-Trie layout.
#[inline]
fn covered_utf8_chars_in_byte_range(norm_str: &str, b0: usize, b1: usize) -> f64 {
    if b1 <= b0 || b0 >= norm_str.len() {
        return 0.0;
    }
    let b1 = b1.min(norm_str.len());
    let bytes = norm_str.as_bytes();
    let mut cur = b0;
    while cur > 0 && (bytes[cur] & 0xC0) == 0x80 {
        cur -= 1;
    }
    let mut covered = 0.0f64;
    for ch in norm_str[cur..].chars() {
        let clen = ch.len_utf8();
        let c0 = cur;
        let c1 = cur + clen;
        cur = c1;
        if c0 >= b1 {
            break;
        }
        let ov = b1.min(c1).saturating_sub(b0.max(c0));
        if ov > 0 {
            covered += (ov as f64) / (clen as f64);
        }
    }
    covered
}

/// Reusable per-session scratch workspace for zero-allocation steady-state neural reranking.
#[derive(Debug, Clone, Default)]
pub struct NeuralScratch {
    scores: Vec<f32>, hist_tokens: Vec<u16>, base_ctx: Vec<u16>, cand_tokens_tmp: Vec<u16>,
    norm_buf: String, bpe_scratch: BpeScratch,
    prep_tokens: Vec<u16>, prep_off: Vec<usize>, prep_len: Vec<usize>, prep_ctx_len: Vec<usize>,
    prep_cand_byte_start: Vec<usize>,
    cand_order: Vec<usize>,
    tree_tokens: Vec<u16>, tree_pos: Vec<usize>, tree_parent: Vec<usize>,
    tree_first_child: Vec<usize>, tree_next_sibling: Vec<usize>,
    seq_node_offsets: Vec<(usize, usize)>, seq_node_ids: Vec<usize>,
    match_order: Vec<usize>, match_remap: Vec<usize>,
    tmp_tree_tokens: Vec<u16>, tmp_tree_pos: Vec<usize>, tmp_tree_parent: Vec<usize>,
    tmp_tree_slots: Vec<Option<usize>>,
    tree_x: Vec<f32>, tree_h: Vec<f32>, tree_k: Vec<f32>, tree_v: Vec<f32>,
    work_a: Vec<f32>, work_b: Vec<f32>, tree_hf: Vec<f32>, tree_log_z: Vec<f32>,
    x_pack_16: Vec<[f32; 16]>, x_pack_8: Vec<[f32; 8]>, x_pack_4: Vec<[f32; 4]>, w_f32_buf: Vec<f32>,
    scored_nids: Vec<usize>, scored_nid_mark: Vec<u8>, logz_max: Vec<f32>, logz_sum: Vec<f32>,
    #[cfg(not(target_arch = "wasm32"))]
    logz_shard_max: Vec<f32>,
    #[cfg(not(target_arch = "wasm32"))]
    logz_shard_sum: Vec<f32>,
    quant: QuantizedActivations,
    kv_model_fp: (u64, usize, usize, usize, usize), kv_trie: NeuralKvTrie, tree_slots: Vec<Option<usize>>,
    last_m_nodes: usize, last_reuse_nodes: usize, last_delta_m: usize,
}

/// RAII guard for a contiguous range `[start, end)` of KV-Trie slot reservations.
/// If dropped without calling `commit()`, rolls back every reserved slot in reverse topological
/// order so `parent.children` never leaks on cancellation or non-finite abort.
struct SlabReservationGuard<'a> {
    scratch: &'a mut NeuralScratch,
    start: usize,
    end: usize,
    committed: bool,
}

impl<'a> SlabReservationGuard<'a> {
    fn reserve_range(
        scratch: &'a mut NeuralScratch,
        start: usize,
        target_end: usize,
        pinned: &mut [bool; MAX_KV_CACHE_NODES],
        nn: &TinyTransformerLm,
        stop_on_full: bool,
    ) -> Self {
        let mut actual_end = start;
        for i in start..target_end {
            let p = scratch.tree_parent[i];
            if p != usize::MAX && scratch.tree_slots[p].is_none() {
                if stop_on_full {
                    break;
                }
                scratch.tree_slots[i] = None;
                actual_end = i + 1;
                continue;
            }
            let parent = if p == usize::MAX { None } else { scratch.tree_slots[p] };
            if let Some(slot) = scratch.kv_trie.reserve(parent, scratch.tree_tokens[i], pinned, nn) {
                scratch.tree_slots[i] = Some(slot);
                pinned[slot] = true;
                actual_end = i + 1;
            } else if stop_on_full {
                break;
            } else {
                scratch.tree_slots[i] = None;
                actual_end = i + 1;
            }
        }
        Self { scratch, start, end: actual_end, committed: false }
    }

    #[inline]
    fn noop(scratch: &'a mut NeuralScratch) -> Self {
        Self { scratch, start: 0, end: 0, committed: true }
    }

    #[inline]
    fn reserved_end(&self) -> usize {
        self.end
    }

    fn commit(mut self) {
        if !self.committed {
            for m in self.start..self.end {
                if let Some(slot) = self.scratch.tree_slots[m] {
                    self.scratch.kv_trie.nodes[slot].valid = true;
                }
            }
            self.committed = true;
        }
    }
}

impl Drop for SlabReservationGuard<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for m in (self.start..self.end).rev() {
            if let Some(slot) = self.scratch.tree_slots[m].take() {
                let old_parent = self.scratch.kv_trie.nodes[slot].parent;
                debug_assert_eq!(self.scratch.kv_trie.nodes[slot].children, 0);
                if let Some(parent_slot) = old_parent {
                    self.scratch.kv_trie.nodes[parent_slot].children -= 1;
                }
                let node = &mut self.scratch.kv_trie.nodes[slot];
                node.parent = None;
                node.token = 0;
                node.valid = false;
                node.exact_z = f32::NAN;
                node.used = 0;
            }
        }
    }
}

#[inline]
fn grow<T: Copy>(v: &mut Vec<T>, min_len: usize, fill: T) {
    if v.len() < min_len {
        if v.capacity() < min_len {
            v.reserve_exact(min_len - v.len());
        }
        v.resize(min_len, fill);
    }
}

impl NeuralScratch {
    pub fn new() -> Self { Self::default() }

    /// Diagnostic counts `(m_nodes, reuse_nodes, delta_m)` from the most recent scoring call.
    #[inline]
    pub fn last_tree_stats(&self) -> (usize, usize, usize) {
        (self.last_m_nodes, self.last_reuse_nodes, self.last_delta_m)
    }

    fn ensure_capacity(&mut self, nn: &TinyTransformerLm) {
        let (d_model, max_seq, kv_dim) = (nn.d_model, nn.max_seq_len, nn.n_kv_heads * nn.head_dim);
        let model_fp = (nn.model_id, nn.data.as_slice().len(), d_model, nn.n_layers, kv_dim);
        if self.kv_model_fp != model_fp {
            self.kv_model_fp = model_fp;
            self.kv_trie = NeuralKvTrie::default();
        }
        grow(&mut self.scores, max_seq, 0.0);

    }

    fn match_cached_tree(&mut self) -> (usize, [bool; MAX_KV_CACHE_NODES]) {
        let n = self.tree_tokens.len();
        self.tree_slots.clear();
        self.tree_slots.resize(n, None);
        self.kv_trie.tick = self.kv_trie.tick.wrapping_add(1);
        let mut pinned = [false; MAX_KV_CACHE_NODES];
        for i in 0..n {
            let p = self.tree_parent[i];
            if p != usize::MAX && self.tree_slots[p].is_none() { continue; }
            let parent = if p == usize::MAX { None } else { self.tree_slots[p] };
            if let Some(slot) = self.kv_trie.find(parent, self.tree_tokens[i]) {
                self.tree_slots[i] = Some(slot);
                pinned[slot] = true;
                self.kv_trie.nodes[slot].used = self.kv_trie.tick;
            }
        }
        self.match_order.clear();
        self.match_order.reserve(n.saturating_sub(self.match_order.capacity()));
        for i in 0..n {
            if self.tree_slots[i].is_some() {
                self.match_order.push(i);
            }
        }
        let reused = self.match_order.len();
        for i in 0..n {
            if self.tree_slots[i].is_none() {
                self.match_order.push(i);
            }
        }
        self.match_remap.clear();
        self.match_remap.resize(n, 0);
        for (new_i, &old_i) in self.match_order.iter().enumerate() {
            self.match_remap[old_i] = new_i;
        }
        self.tmp_tree_tokens.clear();
        self.tmp_tree_pos.clear();
        self.tmp_tree_parent.clear();
        self.tmp_tree_slots.clear();
        self.tmp_tree_tokens.reserve(n.saturating_sub(self.tmp_tree_tokens.capacity()));
        self.tmp_tree_pos.reserve(n.saturating_sub(self.tmp_tree_pos.capacity()));
        self.tmp_tree_parent.reserve(n.saturating_sub(self.tmp_tree_parent.capacity()));
        self.tmp_tree_slots.reserve(n.saturating_sub(self.tmp_tree_slots.capacity()));
        for &old_i in &self.match_order {
            self.tmp_tree_tokens.push(self.tree_tokens[old_i]);
            self.tmp_tree_pos.push(self.tree_pos[old_i]);
            let p = self.tree_parent[old_i];
            self.tmp_tree_parent.push(if p == usize::MAX { p } else { self.match_remap[p] });
            self.tmp_tree_slots.push(self.tree_slots[old_i]);
        }
        std::mem::swap(&mut self.tree_tokens, &mut self.tmp_tree_tokens);
        std::mem::swap(&mut self.tree_pos, &mut self.tmp_tree_pos);
        std::mem::swap(&mut self.tree_parent, &mut self.tmp_tree_parent);
        std::mem::swap(&mut self.tree_slots, &mut self.tmp_tree_slots);
        for nid in &mut self.seq_node_ids {
            *nid = self.match_remap[*nid];
        }
        (reused, pinned)
    }

    fn ensure_tree_capacity(&mut self, nn: &TinyTransformerLm, m_nodes: usize, delta_m: usize) {
        let (d_model, d_ff) = (nn.d_model, nn.d_ff);
        let (q_dim, kv_dim) = (nn.n_heads * nn.head_dim, nn.n_kv_heads * nn.head_dim);
        let max_cols = d_model.max(q_dim).max(d_ff);
        let work_dim = d_ff.max(q_dim);
        grow(&mut self.scores, nn.max_seq_len, 0.0);
        if delta_m > 0 {
            let delta_cap = delta_m.next_multiple_of(32);
            grow(&mut self.tree_x, delta_cap * d_model, 0.0);
            grow(&mut self.tree_h, delta_cap * d_model, 0.0);
            grow(&mut self.work_a, delta_cap * work_dim, 0.0);
            grow(&mut self.work_b, delta_cap * work_dim, 0.0);
            let is_tile4x128 = (nn.arch_flags & FLAG_TILE_4X128_S4_F16) != 0;
            let layers_int4 = (nn.arch_flags & FLAG_LAYER_INT4_G64) != 0 || is_tile4x128;
            let any_int4 = (nn.arch_flags & (FLAG_LAYER_INT4_G64 | FLAG_EMB_INT4_G64)) != 0 || is_tile4x128;
            if any_int4 || max_cols >= 512 {
                let grp = if is_tile4x128 { 128 } else if any_int4 { 64 } else { 1024 };
                let max_groups = max_cols.div_ceil(grp);
                if is_tile4x128 && cfg!(not(target_arch = "x86_64")) {
                    grow(&mut self.quant.values_i8, delta_cap * max_cols, 0);
                } else {
                    grow(&mut self.quant.values, delta_cap * max_cols, 0);
                }
                grow(&mut self.quant.scales, delta_cap * max_groups, 0.0);
                grow(&mut self.quant.sums, delta_cap * max_groups, 0.0);
            }
            // Integer-only models never materialize float weight or activation panels.
            if !layers_int4 && d_model.min(q_dim).min(d_ff) < 512 {
                grow(&mut self.x_pack_16, ((delta_cap / 16) + 1) * max_cols, [0.0; 16]);
                grow(&mut self.x_pack_8, max_cols, [0.0; 8]);
                grow(&mut self.x_pack_4, max_cols, [0.0; 4]);
                grow(&mut self.w_f32_buf, 4 * max_cols, 0.0);
            }
        }
        let m_cap = m_nodes.next_multiple_of(32);
        grow(&mut self.tree_k, m_cap * kv_dim, 0.0);
        grow(&mut self.tree_v, m_cap * kv_dim, 0.0);
        grow(&mut self.tree_hf, m_cap * d_model, 0.0);
        grow(&mut self.tree_log_z, m_cap, f32::NAN);
    }

    /// Release oversized temporary layer buffers on sentence commit while keeping `kv_trie` warm.
    pub fn trim_transient(&mut self) {
        fn trim_vec<T>(v: &mut Vec<T>, max_cap: usize) {
            v.clear();
            if v.capacity() > max_cap {
                *v = Vec::new();
            }
        }
        for buf in [
            &mut self.tree_x, &mut self.tree_h, &mut self.tree_k, &mut self.tree_v,
            &mut self.work_a, &mut self.work_b,
            &mut self.tree_hf, &mut self.tree_log_z, &mut self.w_f32_buf,
            &mut self.logz_max, &mut self.logz_sum,
            &mut self.quant.scales, &mut self.quant.sums,
        ] {
            trim_vec(buf, IDLE_BUF_CAP_FLOATS);
        }
        trim_vec(&mut self.quant.values, IDLE_BUF_CAP_FLOATS * 2);
        trim_vec(&mut self.quant.values_i8, IDLE_BUF_CAP_FLOATS * 4);
        trim_vec(&mut self.x_pack_16, IDLE_BUF_CAP_FLOATS / 16);
        trim_vec(&mut self.x_pack_8, IDLE_BUF_CAP_FLOATS / 8);
        trim_vec(&mut self.x_pack_4, IDLE_BUF_CAP_FLOATS / 4);
        self.bpe_scratch.trim(256);
        trim_vec(&mut self.prep_tokens, 1024);
        trim_vec(&mut self.prep_off, 64);
        trim_vec(&mut self.prep_len, 64);
        trim_vec(&mut self.prep_ctx_len, 64);
        trim_vec(&mut self.cand_order, 64);
        trim_vec(&mut self.tree_tokens, 256);
        trim_vec(&mut self.tree_pos, 256);
        trim_vec(&mut self.tree_parent, 256);
        trim_vec(&mut self.tree_first_child, 256);
        trim_vec(&mut self.tree_next_sibling, 256);
        trim_vec(&mut self.seq_node_offsets, 64);
        trim_vec(&mut self.seq_node_ids, 1024);
        trim_vec(&mut self.match_order, 256);
        trim_vec(&mut self.match_remap, 256);
        trim_vec(&mut self.tmp_tree_tokens, 256);
        trim_vec(&mut self.tmp_tree_pos, 256);
        trim_vec(&mut self.tmp_tree_parent, 256);
        trim_vec(&mut self.tmp_tree_slots, 256);
        trim_vec(&mut self.tree_slots, 256);
        trim_vec(&mut self.scored_nids, 256);
        trim_vec(&mut self.scored_nid_mark, 256);
    }

    /// Release all scratch and KV-trie memory when a session is fully reset.
    pub fn clear_and_shrink(&mut self) {
        self.trim_transient();
        self.kv_trie.clear_and_shrink();
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuralFusionParams {
    pub alpha: f32, pub lambda_s1: f32, pub char_gamma: f32,
    pub eos_w: f32, pub gate_tau: f32, pub backoff_gate_boost: f32,
}

struct CodepointMap {
    bmp: Box<[u16; BMP_TABLE_LEN]>, ext: HashMap<u32, u16>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum TeamJob {
    FusedMatmul {
        mats: [QLinearTile4x128; 3],
        mat_count: usize,
        m_nodes: usize,
    },
    ExactLogZ {
        head: QLinearTile4x128,
        m_scored: usize,
    },
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct WorkerOutput {
    matmul_buf: Vec<f32>,
    lse_max: Vec<f32>,
    lse_sum: Vec<f32>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct TeamDispatch {
    quant: QuantizedActivations,
    job: Option<TeamJob>,
}

#[cfg(not(target_arch = "wasm32"))]
struct WakeState {
    pass_active: bool,
    shutdown: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct TeamShared {
    data: Arc<MmapBytes>,
    n_threads: usize,
    dispatch: RwLock<TeamDispatch>,
    outputs: Vec<Mutex<WorkerOutput>>,
    wake_mu: Mutex<WakeState>,
    wake_cv: Condvar,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    job_epoch: AtomicU64,
    pass_epoch: AtomicU64,
    done_count: AtomicUsize,
    sleeping_workers: AtomicUsize,
    caller_waiting: AtomicBool,
    pass_active_atomic: AtomicBool,
    pass_cancelled: AtomicBool,
    team_poisoned: AtomicBool,
    in_use: AtomicBool,
}

#[cfg(not(target_arch = "wasm32"))]
struct ComputeTeam {
    shared: Arc<TeamShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
struct PassLease<'a> {
    shared: &'a TeamShared,
}

#[cfg(target_arch = "wasm32")]
struct PassLease<'a>(std::marker::PhantomData<&'a ()>);

#[cfg(not(target_arch = "wasm32"))]
struct WorkerAliveGuard<'a> {
    shared: &'a TeamShared,
    clean_exit: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WorkerAliveGuard<'_> {
    fn drop(&mut self) {
        if !self.clean_exit {
            self.shared.team_poisoned.store(true, Ordering::SeqCst);
            self.shared.pass_cancelled.store(true, Ordering::SeqCst);
            let _g = self.shared.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.done_cv.notify_all();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct WorkerDoneGuard<'a> {
    shared: &'a TeamShared,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        let panicking = std::thread::panicking();
        if panicking {
            self.shared.team_poisoned.store(true, Ordering::SeqCst);
            self.shared.pass_cancelled.store(true, Ordering::SeqCst);
        }
        let num_workers = self.shared.n_threads - 1;
        let finished = self.shared.done_count.fetch_add(1, Ordering::SeqCst) + 1;
        if (panicking || finished == num_workers) && self.shared.caller_waiting.load(Ordering::SeqCst) {
            let _g = self.shared.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.done_cv.notify_all();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn rb_shard_range(total_rb: usize, tid: usize, n_threads: usize) -> (usize, usize) {
    let base = total_rb / n_threads;
    let rem = total_rb % n_threads;
    let start = tid * base + tid.min(rem);
    let end = start + base + usize::from(tid < rem);
    (start, end)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn fused_mat_overlaps(
    mats: &[QLinearTile4x128; 3],
    mat_count: usize,
    v_start: usize,
    v_end: usize,
) -> [(usize, usize); 3] {
    let mut out = [(0usize, 0usize); 3];
    let mut base = 0usize;
    for k in 0..mat_count {
        let rb_k = mats[k].row_blocks;
        let lo = v_start.max(base);
        let hi = v_end.min(base + rb_k);
        if lo < hi {
            out[k] = (lo - base, hi - base);
        }
        base += rb_k;
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn execute_worker_job(shared: &TeamShared, tid: usize, w: usize) {
    let _done = WorkerDoneGuard { shared };
    if shared.pass_cancelled.load(Ordering::Relaxed) {
        return;
    }
    let dispatch = shared.dispatch.read().unwrap_or_else(|e| e.into_inner());
    let Some(job) = dispatch.job else {
        return;
    };
    let d = shared.data.as_slice();
    let quant = &dispatch.quant;
    let mut worker_out = shared.outputs[w].lock().unwrap_or_else(|e| e.into_inner());
    match job {
        TeamJob::FusedMatmul { mats, mat_count, m_nodes } => {
            let total_rb: usize = mats[..mat_count].iter().map(|m| m.row_blocks).sum();
            let (v_start, v_end) = rb_shard_range(total_rb, tid, shared.n_threads);
            let overlaps = fused_mat_overlaps(&mats, mat_count, v_start, v_end);
            let mut total_floats = 0usize;
            for k in 0..mat_count {
                let (l_start, l_end) = overlaps[k];
                if l_start < l_end {
                    let r_lo = l_start * 4;
                    let r_hi = (l_end * 4).min(mats[k].rows);
                    total_floats += m_nodes * (r_hi - r_lo);
                }
            }
            grow(&mut worker_out.matmul_buf, total_floats, 0.0);
            let mut buf_off = 0usize;
            for k in 0..mat_count {
                let (l_start, l_end) = overlaps[k];
                if l_start < l_end {
                    let r_lo = l_start * 4;
                    let r_hi = (l_end * 4).min(mats[k].rows);
                    let chunk_rows = r_hi - r_lo;
                    let len = m_nodes * chunk_rows;
                    if tile4x128_matmul_rb_range(
                        d,
                        &mats[k],
                        quant,
                        m_nodes,
                        l_start,
                        l_end,
                        &mut worker_out.matmul_buf[buf_off..buf_off + len],
                        chunk_rows,
                        0,
                        false,
                        |rb| (rb & 3) == 0 && shared.pass_cancelled.load(Ordering::Relaxed),
                    )
                    .is_none()
                    {
                        break;
                    }
                    buf_off += len;
                }
            }
        }
        TeamJob::ExactLogZ { head, m_scored } => {
            let (rb_start, rb_end) = rb_shard_range(head.row_blocks, tid, shared.n_threads);
            grow(&mut worker_out.lse_max, m_scored, -1e30);
            grow(&mut worker_out.lse_sum, m_scored, 0.0);
            worker_out.lse_max[..m_scored].fill(-1e30);
            worker_out.lse_sum[..m_scored].fill(0.0);
            let WorkerOutput { lse_max, lse_sum, .. } = &mut *worker_out;
            let _ = tile4x128_exact_log_z_rb_range(
                d,
                &head,
                quant,
                m_scored,
                rb_start,
                rb_end,
                &mut lse_max[..m_scored],
                &mut lse_sum[..m_scored],
                |rb| (rb & 3) == 0 && shared.pass_cancelled.load(Ordering::Relaxed),
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn compute_team_worker_loop(shared: Arc<TeamShared>, tid: usize) {
    let mut alive = WorkerAliveGuard { shared: &shared, clean_exit: false };
    run_worker_thread_init();
    let w = tid - 1;
    let mut local_job_epoch = 0u64;
    let mut local_pass_epoch = 0u64;
    loop {
        if shared.pass_active_atomic.load(Ordering::Acquire) {
            let mut spins = 0u32;
            let mut spin_start: Option<Instant> = None;
            while shared.job_epoch.load(Ordering::Acquire) == local_job_epoch
                && shared.pass_active_atomic.load(Ordering::Acquire)
            {
                std::hint::spin_loop();
                spins += 1;
                if (spins & 255) == 0 {
                    let start = *spin_start.get_or_insert_with(Instant::now);
                    if start.elapsed() >= TEAM_SPIN_BUDGET {
                        break;
                    }
                }
            }
        }

        let cur_job = shared.job_epoch.load(Ordering::Acquire);
        if cur_job != local_job_epoch {
            local_job_epoch = cur_job;
            execute_worker_job(&shared, tid, w);
            continue;
        }

        let mut state = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
        shared.sleeping_workers.fetch_add(1, Ordering::SeqCst);
        loop {
            if state.shutdown {
                shared.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                alive.clean_exit = true;
                return;
            }
            let j = shared.job_epoch.load(Ordering::SeqCst);
            if j != local_job_epoch {
                local_job_epoch = j;
                shared.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                drop(state);
                execute_worker_job(&shared, tid, w);
                break;
            }
            let p = shared.pass_epoch.load(Ordering::SeqCst);
            if p != local_pass_epoch && state.pass_active {
                local_pass_epoch = p;
                shared.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                drop(state);
                break;
            }
            state = shared.wake_cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ComputeTeam {
    fn spawn(data: Arc<MmapBytes>, n_threads: usize) -> Option<Self> {
        if n_threads <= 1 {
            return None;
        }
        let num_workers = n_threads - 1;
        let outputs = (0..num_workers).map(|_| Mutex::new(WorkerOutput::default())).collect();
        let shared = Arc::new(TeamShared {
            data,
            n_threads,
            dispatch: RwLock::new(TeamDispatch::default()),
            outputs,
            wake_mu: Mutex::new(WakeState { pass_active: false, shutdown: false }),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            job_epoch: AtomicU64::new(0),
            pass_epoch: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            caller_waiting: AtomicBool::new(false),
            pass_active_atomic: AtomicBool::new(false),
            pass_cancelled: AtomicBool::new(false),
            team_poisoned: AtomicBool::new(false),
            in_use: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(num_workers);
        for tid in 1..n_threads {
            let shared_clone = Arc::clone(&shared);
            match std::thread::Builder::new()
                .name(format!("tiger-nn-{tid}"))
                .spawn(move || compute_team_worker_loop(shared_clone, tid))
            {
                Ok(handle) => workers.push(handle),
                Err(_) => {
                    // Cleanly shut down already-spawned workers and fall back to single-threaded.
                    {
                        let mut state = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                        state.shutdown = true;
                        state.pass_active = false;
                        shared.pass_active_atomic.store(false, Ordering::Release);
                        shared.wake_cv.notify_all();
                    }
                    for h in workers {
                        let _ = h.join();
                    }
                    return None;
                }
            }
        }
        Some(Self { shared, workers })
    }

    fn try_acquire_pass(&self) -> Option<PassLease<'_>> {
        if self.shared.team_poisoned.load(Ordering::Acquire) {
            return None;
        }
        if self.shared.in_use.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return None;
        }
        if self.shared.team_poisoned.load(Ordering::Acquire) {
            self.shared.in_use.store(false, Ordering::Release);
            return None;
        }
        self.shared.pass_cancelled.store(false, Ordering::Release);
        self.shared.pass_active_atomic.store(true, Ordering::Release);
        {
            let mut state = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            state.pass_active = true;
            self.shared.pass_epoch.fetch_add(1, Ordering::SeqCst);
            self.shared.wake_cv.notify_all();
        }
        Some(PassLease { shared: &self.shared })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ComputeTeam {
    fn drop(&mut self) {
        self.shared.pass_cancelled.store(true, Ordering::Release);
        self.shared.pass_active_atomic.store(false, Ordering::Release);
        {
            let mut state = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            state.pass_active = false;
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PassLease<'_> {
    fn drop(&mut self) {
        self.shared.pass_active_atomic.store(false, Ordering::Release);
        {
            let mut state = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            state.pass_active = false;
        }
        self.shared.in_use.store(false, Ordering::Release);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl PassLease<'_> {
    #[inline]
    fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    fn publish_job_and_wake(&self) {
        self.shared.done_count.store(0, Ordering::Release);
        self.shared.job_epoch.fetch_add(1, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
    }

    fn wait_for_workers(&self, cancel: Option<NeuralCancelToken<'_>>) -> bool {
        let num_workers = self.shared.n_threads - 1;
        let mut spins = 0u32;
        let mut spin_start: Option<Instant> = None;
        while self.shared.done_count.load(Ordering::Acquire) < num_workers {
            if self.shared.team_poisoned.load(Ordering::Acquire) {
                return false;
            }
            if cancel.is_some_and(|c| c.is_cancelled()) {
                self.shared.pass_cancelled.store(true, Ordering::Relaxed);
            }
            std::hint::spin_loop();
            spins += 1;
            if (spins & 255) == 0 {
                let start = *spin_start.get_or_insert_with(Instant::now);
                if start.elapsed() >= TEAM_SPIN_BUDGET {
                    let mut guard = self.shared.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                    self.shared.caller_waiting.store(true, Ordering::SeqCst);
                    while self.shared.done_count.load(Ordering::SeqCst) < num_workers {
                        if self.shared.team_poisoned.load(Ordering::SeqCst) {
                            self.shared.caller_waiting.store(false, Ordering::SeqCst);
                            return false;
                        }
                        if cancel.is_some_and(|c| c.is_cancelled()) {
                            self.shared.pass_cancelled.store(true, Ordering::Relaxed);
                        }
                        let (g, _) = self.shared.done_cv
                            .wait_timeout(guard, Duration::from_micros(250))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = g;
                    }
                    self.shared.caller_waiting.store(false, Ordering::SeqCst);
                    break;
                }
            }
        }
        !self.shared.team_poisoned.load(Ordering::Acquire)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fused_matmul(
        &self,
        mats: [QLinearTile4x128; 3],
        mat_count: usize,
        x_batch: &[f32],
        m_nodes: usize,
        out0: &mut [f32],
        mut out1: Option<&mut [f32]>,
        mut out2: Option<&mut [f32]>,
        accumulate: bool,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        if self.shared.team_poisoned.load(Ordering::Acquire) {
            return None;
        }
        let cols = mats[0].cols;
        {
            let mut dispatch = self.shared.dispatch.write().unwrap_or_else(|e| e.into_inner());
            if dispatch
                .quant
                .prepare_tile4x128_arch(m_nodes, cols, |m| &x_batch[m * cols..(m + 1) * cols], cancel)
                .is_none()
            {
                self.shared.pass_cancelled.store(true, Ordering::Relaxed);
                return None;
            }
            dispatch.job = Some(TeamJob::FusedMatmul { mats, mat_count, m_nodes });
        }

        self.publish_job_and_wake();

        let total_rb: usize = mats[..mat_count].iter().map(|m| m.row_blocks).sum();
        let d = self.shared.data.as_slice();
        let mut caller_cancelled = false;
        {
            let dispatch = self.shared.dispatch.read().unwrap_or_else(|e| e.into_inner());
            let (v_start, v_end) = rb_shard_range(total_rb, 0, self.shared.n_threads);
            let overlaps = fused_mat_overlaps(&mats, mat_count, v_start, v_end);
            for k in 0..mat_count {
                let (l_start, l_end) = overlaps[k];
                if l_start < l_end {
                    let dst_mat: &mut [f32] = match k {
                        0 => out0,
                        1 => out1.as_deref_mut().unwrap(),
                        _ => out2.as_deref_mut().unwrap(),
                    };
                    if tile4x128_matmul_rb_range(
                        d,
                        &mats[k],
                        &dispatch.quant,
                        m_nodes,
                        l_start,
                        l_end,
                        dst_mat,
                        mats[k].rows,
                        l_start * 4,
                        accumulate,
                        |rb| {
                            if (rb & 3) == 0 && cancel.is_some_and(|c| c.is_cancelled()) {
                                self.shared.pass_cancelled.store(true, Ordering::Relaxed);
                                true
                            } else {
                                false
                            }
                        },
                    )
                    .is_none()
                    {
                        caller_cancelled = true;
                        break;
                    }
                }
            }
        }

        if !self.wait_for_workers(cancel)
            || caller_cancelled
            || self.shared.pass_cancelled.load(Ordering::Relaxed)
            || cancel.is_some_and(|c| c.is_cancelled())
        {
            return None;
        }

        let num_workers = self.shared.n_threads - 1;
        for w in 0..num_workers {
            let tid = w + 1;
            let (v_start, v_end) = rb_shard_range(total_rb, tid, self.shared.n_threads);
            let overlaps = fused_mat_overlaps(&mats, mat_count, v_start, v_end);
            let worker_out = self.shared.outputs[w].lock().unwrap_or_else(|e| e.into_inner());
            let mut buf_off = 0usize;
            for k in 0..mat_count {
                let (l_start, l_end) = overlaps[k];
                if l_start < l_end {
                    let mat_rows = mats[k].rows;
                    let r_lo = l_start * 4;
                    let r_hi = (l_end * 4).min(mat_rows);
                    let chunk_rows = r_hi - r_lo;
                    let len = m_nodes * chunk_rows;
                    let src_all = &worker_out.matmul_buf[buf_off..buf_off + len];
                    let dst_mat: &mut [f32] = match k {
                        0 => out0,
                        1 => out1.as_deref_mut().unwrap(),
                        _ => out2.as_deref_mut().unwrap(),
                    };
                    for m in 0..m_nodes {
                        let src = &src_all[m * chunk_rows..(m + 1) * chunk_rows];
                        let dst = &mut dst_mat[m * mat_rows + r_lo..m * mat_rows + r_hi];
                        if accumulate {
                            for (dst_v, &src_v) in dst.iter_mut().zip(src.iter()) {
                                *dst_v += src_v;
                            }
                        } else {
                            dst.copy_from_slice(src);
                        }
                    }
                    buf_off += len;
                }
            }
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_exact_log_z(
        &self,
        head: QLinearTile4x128,
        m_scored: usize,
        scored_nids: &[usize],
        tree_hf: &[f32],
        cols: usize,
        logz_max: &mut [f32],
        logz_sum: &mut [f32],
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        if self.shared.team_poisoned.load(Ordering::Acquire) {
            return None;
        }
        {
            let mut dispatch = self.shared.dispatch.write().unwrap_or_else(|e| e.into_inner());
            if dispatch
                .quant
                .prepare_tile4x128_arch(
                    m_scored,
                    cols,
                    |m| {
                        let nid = scored_nids[m];
                        &tree_hf[nid * cols..(nid + 1) * cols]
                    },
                    cancel,
                )
                .is_none()
            {
                self.shared.pass_cancelled.store(true, Ordering::Relaxed);
                return None;
            }
            dispatch.job = Some(TeamJob::ExactLogZ { head, m_scored });
        }

        self.publish_job_and_wake();

        let d = self.shared.data.as_slice();
        let (rb_start, rb_end) = rb_shard_range(head.row_blocks, 0, self.shared.n_threads);
        let mut caller_cancelled = false;
        {
            let dispatch = self.shared.dispatch.read().unwrap_or_else(|e| e.into_inner());
            if tile4x128_exact_log_z_rb_range(
                d,
                &head,
                &dispatch.quant,
                m_scored,
                rb_start,
                rb_end,
                logz_max,
                logz_sum,
                |rb| {
                    if (rb & 3) == 0 && cancel.is_some_and(|c| c.is_cancelled()) {
                        self.shared.pass_cancelled.store(true, Ordering::Relaxed);
                        true
                    } else {
                        false
                    }
                },
            )
            .is_none()
            {
                caller_cancelled = true;
            }
        }

        if !self.wait_for_workers(cancel)
            || caller_cancelled
            || self.shared.pass_cancelled.load(Ordering::Relaxed)
            || cancel.is_some_and(|c| c.is_cancelled())
        {
            return None;
        }

        let num_workers = self.shared.n_threads - 1;
        for w in 0..num_workers {
            let worker_out = self.shared.outputs[w].lock().unwrap_or_else(|e| e.into_inner());
            merge_online_lse_slice(
                logz_max,
                logz_sum,
                &worker_out.lse_max[..m_scored],
                &worker_out.lse_sum[..m_scored],
            );
        }
        Some(())
    }
}

pub struct TinyTransformerLm {
    data: Arc<MmapBytes>, model_id: u64, format_version: u8, pub vocab_size: usize, pub d_model: usize, pub n_layers: usize,
    pub n_heads: usize, pub n_kv_heads: usize, pub head_dim: usize, pub d_ff: usize,
    pub max_seq_len: usize, pub rope_theta: f32, pub rms_eps: f32, top_k_rerank: usize,
    regimes: [NeuralFusionParams; 4], arch_flags: u32, bos_id: u16, eos_id: u16,
    bos_first_tok_scale: f32, bos_char_scale_5g: f32, tok_char_counts: Vec<u8>, tok_byte_lens: Vec<u16>,
    byte_to_id: [u16; 256], bpe_merges: OnceLock<Box<[u64]>>, merges_offset: usize, merges_count: usize,
    codepoint_map: OnceLock<CodepointMap>, vocab_offset: usize, vocab_end: usize,
    cos_table: Vec<f32>, sin_table: Vec<f32>, tok_emb: QLinear, layers: Vec<TransformerLayer>,
    final_norm_w: FloatTable, lm_head: Option<QLinear>, lm_bias: FloatTable,
    snlm_w_z: FloatTable, snlm_b_z: f32, exact_log_z: bool, override_mask: u8,
    #[cfg(not(target_arch = "wasm32"))]
    compute_team: OnceLock<Option<ComputeTeam>>,
    #[cfg(all(test, not(target_arch = "wasm32")))]
    test_thread_override: Option<usize>,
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

fn dot_table(table: FloatTable, data: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0.0; 8];
    for (i, (w, &v)) in table.iter(data).zip(x).enumerate() {
        acc[i % 8] = fma_f32(w, v, acc[i % 8]);
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

#[inline(always)]
fn dequant_i8_row_to_f32(src: &[u8], scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &b) in dst.iter_mut().zip(src.iter()) {
        *d = (b as i8 as f32) * scale;
    }
}

#[inline(always)]
fn dequant_i4_g64_row_to_f32(data: &[u8], q: &QLinearInt4G64, row: usize, dst: &mut [f32]) {
    debug_assert_eq!(q.cols, dst.len());
    let row_bytes = &data[q.w_off + row * (q.cols / 2)..q.w_off + (row + 1) * (q.cols / 2)];
    for g in 0..q.n_groups {
        let scale = q.scales.get(data, row * q.n_groups + g);
        let min = q.mins.get(data, row * q.n_groups + g);
        let wg: &[u8; 32] = row_bytes[g * 32..(g + 1) * 32].try_into().unwrap();
        let dst_g: &mut [f32; 64] = (&mut dst[g * 64..(g + 1) * 64]).try_into().unwrap();
        for j in 0..32 {
            let b = wg[j];
            dst_g[2 * j] = fma_f32(scale, f32::from(b & 0x0F), min);
            dst_g[2 * j + 1] = fma_f32(scale, f32::from(b >> 4), min);
        }
    }
}

#[inline]
fn dot_i4_g64_row_f32(data: &[u8], q: &QLinearInt4G64, row: usize, x: &[f32]) -> f32 {
    debug_assert_eq!(q.cols, x.len());
    let row_bytes = &data[q.w_off + row * (q.cols / 2)..q.w_off + (row + 1) * (q.cols / 2)];
    let mut total = 0.0f32;
    for g in 0..q.n_groups {
        let scale = q.scales.get(data, row * q.n_groups + g);
        let min = q.mins.get(data, row * q.n_groups + g);
        let wg: &[u8; 32] = row_bytes[g * 32..(g + 1) * 32].try_into().unwrap();
        let xg: &[f32; 64] = x[g * 64..(g + 1) * 64].try_into().unwrap();
        let mut dot_a = [0.0f32; 4];
        let mut sum_a = [0.0f32; 4];
        for blk in 0..8 {
            let b4 = blk * 4;
            for j in 0..4 {
                let b = wg[b4 + j];
                let xe = xg[2 * (b4 + j)];
                let xo = xg[2 * (b4 + j) + 1];
                dot_a[j] = fma_f32(f32::from(b & 0x0F), xe, fma_f32(f32::from(b >> 4), xo, dot_a[j]));
                sum_a[j] += xe + xo;
            }
        }
        let dot_nib = (dot_a[0] + dot_a[1]) + (dot_a[2] + dot_a[3]);
        let x_sum = (sum_a[0] + sum_a[1]) + (sum_a[2] + sum_a[3]);
        total += fma_f32(dot_nib, scale, min * x_sum);
    }
    total
}

#[inline(always)]
fn dequant_tile4x128_row_to_f32(data: &[u8], q: &QLinearTile4x128, row: usize, dst: &mut [f32]) {
    debug_assert_eq!(q.cols, dst.len());
    debug_assert!(row < q.rows);
    let (rb, lane) = (row / 4, row % 4);
    let tiles = data[q.w_off..q.w_off + q.w_len].as_chunks::<TILE_4X128_BYTES>().0;
    let rb_tiles = &tiles[rb * q.groups_per_row..(rb + 1) * q.groups_per_row];
    for (g, tile) in rb_tiles.iter().enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([tile[lane * 2], tile[lane * 2 + 1]]));
        let zb = f16_to_f32(u16::from_le_bytes([tile[8 + lane * 2], tile[8 + lane * 2 + 1]]));
        let src = &tile[16 + lane * 64..16 + (lane + 1) * 64];
        let (lo, hi) = dst[g * 128..(g + 1) * 128].split_at_mut(64);
        for p in 0..64 {
            let b = src[p];
            lo[p] = fma_f32(scale, f32::from(((b << 4) as i8) >> 4), zb);
            hi[p] = fma_f32(scale, f32::from((b as i8) >> 4), zb);
        }
    }
}

#[cfg(test)]
#[inline]
fn dot_tile4x128_row_f32(data: &[u8], q: &QLinearTile4x128, row: usize, x: &[f32]) -> f32 {
    debug_assert_eq!(q.cols, x.len());
    debug_assert!(row < q.rows);
    let (rb, lane) = (row / 4, row % 4);
    let tiles = data[q.w_off..q.w_off + q.w_len].as_chunks::<TILE_4X128_BYTES>().0;
    let rb_tiles = &tiles[rb * q.groups_per_row..(rb + 1) * q.groups_per_row];
    let mut total = 0.0f32;
    for (g, tile) in rb_tiles.iter().enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([tile[lane * 2], tile[lane * 2 + 1]]));
        let zb = f16_to_f32(u16::from_le_bytes([tile[8 + lane * 2], tile[8 + lane * 2 + 1]]));
        let src = &tile[16 + lane * 64..16 + (lane + 1) * 64];
        let x_lo = &x[g * 128..g * 128 + 64];
        let x_hi = &x[g * 128 + 64..(g + 1) * 128];
        let mut dot_a = [0.0f32; 4];
        let mut sum_a = [0.0f32; 4];
        for blk in 0..16 {
            let base = blk * 4;
            for j in 0..4 {
                let p = base + j;
                let b = src[p];
                let s_lo = f32::from(((b << 4) as i8) >> 4);
                let s_hi = f32::from((b as i8) >> 4);
                let xl = x_lo[p];
                let xh = x_hi[p];
                dot_a[j] = fma_f32(s_lo, xl, fma_f32(s_hi, xh, dot_a[j]));
                sum_a[j] += xl + xh;
            }
        }
        let dot_s = (dot_a[0] + dot_a[1]) + (dot_a[2] + dot_a[3]);
        let x_sum = (sum_a[0] + sum_a[1]) + (sum_a[2] + sum_a[3]);
        total += fma_f32(dot_s, scale, zb * x_sum);
    }
    total
}

/// Vectorizable single-lane `Tile4x128` (`64 B` packed `s4` -> `[i8; 128]`) dot product
/// against quantized `[i8; 128]` activations using 4-way `i32` accumulators over 16-byte chunks
/// so LLVM emits NEON `sdot.4s` cleanly on `aarch64` while staying 100% safe and bit-exact.
#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(always)]
fn dot_tile4x128_lane_i8(src: &[u8; 64], q_tmp: &[i8; 128]) -> i32 {
    let mut w_tmp = [0i8; 128];
    {
        let (w_lo, w_hi) = w_tmp.split_at_mut(64);
        for p in 0..64 {
            let b = src[p];
            w_lo[p] = ((b << 4) as i8) >> 4;
            w_hi[p] = (b as i8) >> 4;
        }
    }
    let mut acc = [0i32; 4];
    for (wc, qc) in w_tmp.as_chunks::<16>().0.iter().zip(q_tmp.as_chunks::<16>().0.iter()) {
        for l in 0..4 {
            let j = l * 4;
            acc[l] = acc[l].wrapping_add(
                i32::from(wc[j]) * i32::from(qc[j])
                    + i32::from(wc[j + 1]) * i32::from(qc[j + 1])
                    + i32::from(wc[j + 2]) * i32::from(qc[j + 2])
                    + i32::from(wc[j + 3]) * i32::from(qc[j + 3]),
            );
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// Evaluate a single `Tile4x128` output row using the exact same per-128-group activation
/// quantization (`i16` on `x86_64`, `i8` on `aarch64`/`wasm32`/other) and `f16` `scale`/`zero_bias`
/// arithmetic as `tile4x128_eval_block_arch` and `compute_batched_exact_log_z`.
#[inline]
fn dot_tile4x128_row_quant_arch(data: &[u8], q: &QLinearTile4x128, row: usize, x: &[f32]) -> f32 {
    debug_assert_eq!(q.cols, x.len());
    debug_assert!(row < q.rows);
    let (rb, lane) = (row / 4, row % 4);
    let tiles = data[q.w_off..q.w_off + q.w_len].as_chunks::<TILE_4X128_BYTES>().0;
    let rb_tiles = &tiles[rb * q.groups_per_row..(rb + 1) * q.groups_per_row];
    let x_groups = x[..q.cols].as_chunks::<128>().0;
    let mut total = 0.0f32;
    for (tile, xg) in rb_tiles.iter().zip(x_groups.iter()) {
        let s_bits = u16::from_le_bytes([tile[lane * 2], tile[lane * 2 + 1]]);
        let zb_bits = u16::from_le_bytes([tile[8 + lane * 2], tile[8 + lane * 2 + 1]]);
        if (s_bits & 0x7C00) == 0x7C00 || (zb_bits & 0x7C00) == 0x7C00 {
            return f32::NAN;
        }
        let ws = f16_to_f32(s_bits);
        let wzb = f16_to_f32(zb_bits);
        let src: &[u8; 64] = tile[16 + lane * 64..16 + (lane + 1) * 64].try_into().unwrap();
        #[cfg(target_arch = "x86_64")]
        let (xs, xsum, dot) = {
            let mut q_tmp = [0i16; 128];
            let Some((xs, xsum)) = quantize_group_128_i16(xg, &mut q_tmp) else {
                return f32::NAN;
            };
            let mut acc_lo = [0i32; 8];
            let mut acc_hi = [0i32; 8];
            for blk in 0..4 {
                let base = blk * 16;
                for l in 0..8 {
                    let (p0, p1) = (base + 2 * l, base + 2 * l + 1);
                    let b0 = i16::from(src[p0]);
                    let b1 = i16::from(src[p1]);
                    acc_lo[l] = acc_lo[l].wrapping_add(
                        i32::from((b0 << 12) >> 12) * i32::from(q_tmp[p0])
                            + i32::from((b1 << 12) >> 12) * i32::from(q_tmp[p1]),
                    );
                    acc_hi[l] = acc_hi[l].wrapping_add(
                        i32::from((b0 << 8) >> 12) * i32::from(q_tmp[64 + p0])
                            + i32::from((b1 << 8) >> 12) * i32::from(q_tmp[64 + p1]),
                    );
                }
            }
            let mut v = [0i32; 8];
            for l in 0..8 {
                v[l] = acc_lo[l].wrapping_add(acc_hi[l]);
            }
            let dot = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
            (xs, xsum, dot)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (xs, xsum, dot) = {
            let mut q_tmp = [0i8; 128];
            let Some((xs, xsum)) = quantize_group_128_i8(xg, &mut q_tmp) else {
                return f32::NAN;
            };
            (xs, xsum, dot_tile4x128_lane_i8(src, &q_tmp))
        };
        total += fma_f32(dot as f32, ws * xs, wzb * xsum);
    }
    total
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

/// Fast branchless auto-vectorizable `exp(x)` for `x <= 0.0` (relative error `< 2e-7`).
/// Uses IEEE-754 magic-addition (`3 * 2^22 = 12_582_912.0`) instead of saturating `as i32`
/// so LLVM emits pure vector FMA + shift instructions with zero lane extraction.
#[inline(always)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const MAGIC: f32 = 12_582_912.0; // 3.0 * 2^22 (0x4B40_0000)
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = if x < -86.0 { -86.0 } else { x };
    let m = fma_f32(xc, INV_LN2, MAGIC);
    let kf = m - MAGIC;
    let r = fma_f32(-kf, LN2_LO, fma_f32(-kf, LN2_HI, xc));
    let mut p = fma_f32(1.3888889e-3f32, r, 8.333334e-3f32);
    p = fma_f32(p, r, 4.1666668e-2f32);
    p = fma_f32(p, r, 1.6666667e-1f32);
    p = fma_f32(p, r, 0.5f32);
    p = fma_f32(p, r, 1.0f32);
    p = fma_f32(p, r, 1.0f32);
    let pow2 = f32::from_bits(m.to_bits().wrapping_sub(0x4B3F_FF81) << 23);
    p * pow2
}

#[inline(always)]
fn fast_max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Auto-vectorizable finiteness check across an `f32` slice (`v - v` is `+0.0` iff finite, `NaN` otherwise).
#[inline]
fn all_finite_f32(xs: &[f32]) -> bool {
    let mut acc = [0.0f32; 8];
    let (chunks, rem) = xs.as_chunks::<8>();
    for c in chunks {
        for i in 0..8 {
            acc[i] += c[i] - c[i];
        }
    }
    let mut chk = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for &v in rem {
        chk += v - v;
    }
    chk.is_finite()
}

#[inline(always)]
fn update_online_lse_4_slice(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], max_dst: &mut [f32], sum_dst: &mut [f32]) {
    let w = max_dst.len().min(sum_dst.len())
        .min(a0.len()).min(a1.len()).min(a2.len()).min(a3.len());
    let (a0c, a0r) = a0[..w].as_chunks::<8>();
    let (a1c, a1r) = a1[..w].as_chunks::<8>();
    let (a2c, a2r) = a2[..w].as_chunks::<8>();
    let (a3c, a3r) = a3[..w].as_chunks::<8>();
    let (mc, mr) = max_dst[..w].as_chunks_mut::<8>();
    let (sc, sr) = sum_dst[..w].as_chunks_mut::<8>();
    for (((((c0, c1), c2), c3), m8), s8) in a0c.iter().zip(a1c).zip(a2c).zip(a3c).zip(mc).zip(sc) {
        for i in 0..8 {
            let (z0, z1, z2, z3, old_m) = (c0[i], c1[i], c2[i], c3[i], m8[i]);
            // Branchless IEEE-754 finiteness guard: `x - x` is +0.0 iff finite, NaN for NaN/±Inf.
            let guard = ((z0 - z0) + (z1 - z1)) + ((z2 - z2) + (z3 - z3)) + (old_m - old_m);
            let new_m = fast_max_f32(old_m, fast_max_f32(fast_max_f32(z0, z1), fast_max_f32(z2, z3)));
            s8[i] = (s8[i] * fast_exp_neg_f32(old_m - new_m)
                + fast_exp_neg_f32(z0 - new_m)
                + fast_exp_neg_f32(z1 - new_m)
                + fast_exp_neg_f32(z2 - new_m)
                + fast_exp_neg_f32(z3 - new_m))
                + guard;
            m8[i] = new_m + guard;
        }
    }
    for i in 0..mr.len() {
        let (z0, z1, z2, z3, old_m) = (a0r[i], a1r[i], a2r[i], a3r[i], mr[i]);
        let guard = ((z0 - z0) + (z1 - z1)) + ((z2 - z2) + (z3 - z3)) + (old_m - old_m);
        let new_m = fast_max_f32(old_m, fast_max_f32(fast_max_f32(z0, z1), fast_max_f32(z2, z3)));
        sr[i] = (sr[i] * fast_exp_neg_f32(old_m - new_m)
            + fast_exp_neg_f32(z0 - new_m)
            + fast_exp_neg_f32(z1 - new_m)
            + fast_exp_neg_f32(z2 - new_m)
            + fast_exp_neg_f32(z3 - new_m))
            + guard;
        mr[i] = new_m + guard;
    }
}

#[inline(always)]
fn update_online_lse_1_slice(acc: &[f32], max_dst: &mut [f32], sum_dst: &mut [f32]) {
    let w = max_dst.len().min(sum_dst.len()).min(acc.len());
    let (ac, ar) = acc[..w].as_chunks::<8>();
    let (mc, mr) = max_dst[..w].as_chunks_mut::<8>();
    let (sc, sr) = sum_dst[..w].as_chunks_mut::<8>();
    for ((c0, m8), s8) in ac.iter().zip(mc).zip(sc) {
        for i in 0..8 {
            let (z, old_m) = (c0[i], m8[i]);
            let guard = (z - z) + (old_m - old_m);
            let new_m = fast_max_f32(old_m, z);
            s8[i] = (s8[i] * fast_exp_neg_f32(old_m - new_m) + fast_exp_neg_f32(z - new_m)) + guard;
            m8[i] = new_m + guard;
        }
    }
    for i in 0..mr.len() {
        let (z, old_m) = (ar[i], mr[i]);
        let guard = (z - z) + (old_m - old_m);
        let new_m = fast_max_f32(old_m, z);
        sr[i] = (sr[i] * fast_exp_neg_f32(old_m - new_m) + fast_exp_neg_f32(z - new_m)) + guard;
        mr[i] = new_m + guard;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn merge_online_lse_slice(dst_max: &mut [f32], dst_sum: &mut [f32], src_max: &[f32], src_sum: &[f32]) {
    let w = dst_max.len().min(dst_sum.len()).min(src_max.len()).min(src_sum.len());
    for i in 0..w {
        let (ma, sa, mb, sb) = (dst_max[i], dst_sum[i], src_max[i], src_sum[i]);
        if !ma.is_finite() || !sa.is_finite() || !mb.is_finite() || !sb.is_finite() {
            dst_max[i] = f32::NAN;
            dst_sum[i] = f32::NAN;
        } else if sb == 0.0 {
            // Empty shard contributes nothing.
        } else if sa == 0.0 {
            dst_max[i] = mb;
            dst_sum[i] = sb;
        } else {
            let new_m = ma.max(mb);
            let new_s = f64::from(sa) * f64::from(ma - new_m).exp()
                + f64::from(sb) * f64::from(mb - new_m).exp();
            dst_max[i] = new_m;
            dst_sum[i] = new_s as f32;
        }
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

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn qlinear_matmul_batch(
    data: &[u8], q: &QLinear, x_batch: &[f32], m_nodes: usize, out_batch: &mut [f32], accumulate: bool,
    x_pack_16: &mut [[f32; 16]], x_pack_8: &mut [[f32; 8]], x_pack_4: &mut [[f32; 4]], w_f32_buf: &mut [f32],
) {
    qlinear_matmul_batch_cancellable(data, q, x_batch, m_nodes, out_batch, accumulate,
        x_pack_16, x_pack_8, x_pack_4, w_f32_buf, &mut QuantizedActivations::default(), None).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn qlinear_matmul_batch_cancellable(
    data: &[u8], q: &QLinear, x_batch: &[f32], m_nodes: usize, out_batch: &mut [f32], accumulate: bool,
    x_pack_16: &mut [[f32; 16]], x_pack_8: &mut [[f32; 8]], x_pack_4: &mut [[f32; 4]], w_f32_buf: &mut [f32], quant: &mut QuantizedActivations, cancel: Option<NeuralCancelToken<'_>>,
) -> Option<()> {
    if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
    if m_nodes == 0 {
        return Some(());
    }
    if let QLinear::Tile4x128(qt) = q {
        quant.prepare_tile4x128_arch(m_nodes, qt.cols, |m| &x_batch[m * qt.cols..(m + 1) * qt.cols], cancel)?;
        return tile4x128_matmul_tiled(data, qt, quant, m_nodes, out_batch, accumulate, cancel);
    }
    let (rows, cols, int4) = match q {
        QLinear::Int8(q) => (q.rows, q.cols, false),
        QLinear::Int4G64(q) => (q.rows, q.cols, true),
        QLinear::Tile4x128(_) => unreachable!(),
    };
    // Small int8 matrices avoid activation packing overhead.
    if int4 || cols >= 512 {
        quant.prepare(m_nodes, cols, if int4 { 64 } else { 1024 }, if int4 { 32767.0 } else { 16383.0 }, int4,
            |m| &x_batch[m * cols..(m + 1) * cols], cancel)?;
        return match q {
            QLinear::Int4G64(q4) => q4_matmul_i32_tiled(data, q4, quant, m_nodes, out_batch, accumulate, cancel),
            QLinear::Int8(q8) => q8_matmul_i32_tiled(data, q8, quant, m_nodes, out_batch, accumulate, cancel),
            QLinear::Tile4x128(_) => unreachable!(),
        };
    }
    let QLinear::Int8(q8) = q else { unreachable!("int4 uses integer GEMM") };
    pack_contiguous_panels(m_nodes, cols, x_pack_16, x_pack_8, x_pack_4, |m| &x_batch[m * cols..(m + 1) * cols]);
    let dequant_row = |row: usize, dst: &mut [f32]| {
        dequant_i8_row_to_f32(&data[q8.w_off + row * cols..q8.w_off + (row + 1) * cols], q8.scales.get(data, row), dst);
    };

    let mut r = 0usize;
    while r + 4 <= rows {
        if r.is_multiple_of(4) && cancel.is_some_and(|c| c.is_cancelled()) { return None; }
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
    Some(())
}

#[inline]
fn rms_norm(x: &[f32], norm_w: &FloatTable, data: &[u8], rms_eps: f32, out: &mut [f32]) {
    let inv_rms = 1.0f32 / ((dot_f32(x, x) / (x.len() as f32)) + rms_eps).sqrt();
    for ((dst, &v), w) in out.iter_mut().zip(x.iter()).zip(norm_w.iter(data)) {
        *dst = v * inv_rms * w;
    }
}

#[inline]
fn rms_norm_in_place(x: &mut [f32], norm_w: &FloatTable, data: &[u8], rms_eps: f32) {
    let inv_rms = 1.0f32 / ((dot_f32(x, x) / (x.len() as f32)) + rms_eps).sqrt();
    for (v, w) in x.iter_mut().zip(norm_w.iter(data)) {
        *v = *v * inv_rms * w;
    }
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
    pub fn format_tag(&self) -> &'static str {
        match self.format_version {
            3 => "TGRNN03",
            2 => "TGRNN02",
            _ => "TGRNN01",
        }
    }
    pub fn is_tgrnn03(&self) -> bool { self.format_version == 3 }
    pub fn has_wht128_wdown(&self) -> bool { (self.arch_flags & FLAG_WHT128_WDOWN) != 0 }
    pub fn top_k_rerank(&self) -> usize { self.top_k_rerank }
    pub fn set_exact_log_z(&mut self, exact: bool) {
        self.exact_log_z = exact || self.format_version == 3;
        self.override_mask |= OVERRIDE_EXACT_Z;
    }
    pub fn exact_log_z(&self) -> bool { self.exact_log_z }
    pub fn override_mask(&self) -> u8 { self.override_mask }
    pub fn is_bpe(&self) -> bool { (self.arch_flags & FLAG_BPE_TOKENIZER) != 0 }
    pub fn bos_id(&self) -> u16 { self.bos_id }
    pub fn eos_id(&self) -> u16 { self.eos_id }
    pub fn bos_first_tok_scale(&self) -> f32 { self.bos_first_tok_scale }
    pub fn bos_char_scale(&self, has_fivegram: bool) -> f32 {
        if has_fivegram { self.bos_char_scale_5g } else { self.bos_first_tok_scale }
    }

    #[inline]
    pub fn active_fusion_params(&self, has_fivegram: bool, is_2code_cruise: bool) -> NeuralFusionParams {
        let idx = match (has_fivegram, is_2code_cruise) {
            (false, false) => 0, // 3g_std
            (false, true) => 1,  // 3g_2code
            (true, false) => 2,  // 5g_std
            (true, true) => 3,   // 5g_2code
        };
        self.regimes[idx]
    }

    pub fn count_candidate_tokens(&self, candidate: &str) -> usize {
        let (mut norm_buf, mut toks) = (String::new(), Vec::new());
        self.tokenize_text_with_buf(candidate, &mut norm_buf, &mut toks);
        toks.len()
    }

    pub fn set_bos_first_tok_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            let clamped = scale.clamp(0.0, 2.0);
            self.bos_first_tok_scale = clamped;
            self.bos_char_scale_5g = clamped;
        }
    }

    pub fn override_params(&mut self, alpha: Option<f32>, eos_w: Option<f32>, gate_tau: Option<f32>) {
        let a = alpha.filter(|v| v.is_finite());
        let e = eos_w.filter(|v| v.is_finite());
        let g = gate_tau.filter(|v| v.is_finite());
        if a.is_some() { self.override_mask |= OVERRIDE_ALPHA; }
        if e.is_some() { self.override_mask |= OVERRIDE_EOS_W; }
        if g.is_some() { self.override_mask |= OVERRIDE_GATE; }
        for r in &mut self.regimes {
            if let Some(a) = a { r.alpha = a; }
            if let Some(e) = e { r.eos_w = e; }
            if let Some(g) = g { r.gate_tau = g; }
        }
    }

    pub fn override_fusion_params(
        &mut self,
        lambda_s1: Option<f32>,
        char_gamma: Option<f32>,
        backoff_gate_boost: Option<f32>,
    ) {
        let l = lambda_s1.filter(|v| v.is_finite());
        let g = char_gamma.filter(|v| v.is_finite());
        let b = backoff_gate_boost.filter(|v| v.is_finite());
        if l.is_some() { self.override_mask |= OVERRIDE_LAMBDA; }
        if g.is_some() { self.override_mask |= OVERRIDE_GAMMA; }
        if b.is_some() { self.override_mask |= OVERRIDE_BO_GATE; }
        for r in &mut self.regimes {
            if let Some(l) = l { r.lambda_s1 = l.clamp(0.0, 1.0); }
            if let Some(g) = g { r.char_gamma = g; }
            if let Some(b) = b { r.backoff_gate_boost = b; }
        }
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < HEADER_SIZE {
            return Err("Invalid TGRNN magic header (file smaller than 256B header)".to_string());
        }
        let version = rd_u32(d, 8);
        let format_version: u8 = match (&d[0..8], version) {
            (m, VERSION) if m == MAGIC => 1,
            (m, VERSION_V2) if m == MAGIC_V2 => 2,
            (m, VERSION_V3) if m == MAGIC_V3 => 3,
            _ => return Err(format!("Invalid TGRNN magic/version: magic={:?}, version={version}", &d[0..8])),
        };
        let is_v3 = format_version == 3;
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
        let max_vocab = if format_version >= 2 { 65_535 } else { 65_536 };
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
        let regimes = if is_v3 {
            let hdr_3g2 = [
                rd_f32(d, 204), rd_f32(d, 208), rd_f32(d, 212),
                rd_f32(d, 216), rd_f32(d, 220), rd_f32(d, 224),
            ];
            if hdr_3g2.iter().any(|v| !v.is_finite()) {
                return Err("Invalid TGRNN03 non-finite 3g_2code fusion parameter".to_string());
            }
            // TGRNN03 enforces `char_gamma = 0.0` identically across all 4 regimes on disk
            // (`override_fusion_params` / `TIGER_NEURAL_GAMMA` can still override at runtime).
            let _ = (m3, m5, m52);
            let r_3g_std = NeuralFusionParams {
                alpha: a3, lambda_s1: l3, char_gamma: 0.0, eos_w: e3, gate_tau: g3, backoff_gate_boost: b3,
            };
            let r_3g_2code = if hdr_3g2.into_iter().all(|v| v == 0.0) {
                r_3g_std
            } else {
                NeuralFusionParams {
                    alpha: hdr_3g2[0], eos_w: hdr_3g2[1], gate_tau: hdr_3g2[2],
                    lambda_s1: hdr_3g2[3], char_gamma: 0.0, backoff_gate_boost: hdr_3g2[5],
                }
            };
            let r_5g_std = NeuralFusionParams {
                alpha: a5, lambda_s1: l5, char_gamma: 0.0, eos_w: e5, gate_tau: g5, backoff_gate_boost: b5,
            };
            let r_5g_2code = if [ra52, re52, rg52, l52, m52, b52].into_iter().all(|v| v == 0.0) {
                r_5g_std
            } else {
                NeuralFusionParams {
                    alpha: ra52, lambda_s1: l52, char_gamma: 0.0, eos_w: re52, gate_tau: rg52, backoff_gate_boost: b52,
                }
            };
            [r_3g_std, r_3g_2code, r_5g_std, r_5g_2code]
        } else {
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
            let r_3g_std = NeuralFusionParams { alpha: a3, lambda_s1: lam3, char_gamma: gam3, eos_w: e3, gate_tau: g3, backoff_gate_boost: bo3 };
            let r_5g_std = NeuralFusionParams { alpha: a5, lambda_s1: lam5, char_gamma: gam5, eos_w: e5, gate_tau: g5, backoff_gate_boost: bo5 };
            let r_5g_2code = NeuralFusionParams { alpha: a52, lambda_s1: lam52, char_gamma: gam52, eos_w: e52, gate_tau: g52, backoff_gate_boost: bo52 };
            [r_3g_std, r_3g_std, r_5g_std, r_5g_2code]
        };

        let (head_dim, arch_flags, merges_offset, merges_bytes, merges_count, bos_id, eos_id, bos_first_tok_scale, bos_char_scale_5g) =
            if format_version >= 2 {
                let exp_hd = rd_u32(d, 168) as usize;
                let hd = if exp_hd > 0 {
                    exp_hd
                } else if d_model % n_heads == 0 {
                    d_model / n_heads
                } else {
                    return Err("Invalid TGRNN d_model % n_heads != 0".to_string());
                };
                let flags = rd_u32(d, 172);
                let allowed_mask = if is_v3 { KNOWN_ARCH_FLAGS_MASK_V3 } else { KNOWN_ARCH_FLAGS_MASK_V2 };
                if hd % 2 != 0 || !(2..=256).contains(&hd) || (flags & !allowed_mask) != 0 {
                    return Err("Invalid TGRNN head_dim or arch_flags".to_string());
                }
                if is_v3 {
                    let required = FLAG_BPE_TOKENIZER | FLAG_TILE_4X128_S4_F16 | FLAG_EXACT_LOG_Z | FLAG_NO_LM_BIAS;
                    let forbidden = FLAG_LAYER_INT4_G64 | FLAG_EMB_INT4_G64;
                    if (flags & required) != required || (flags & forbidden) != 0 {
                        return Err(format!("Invalid TGRNN03 arch_flags: {flags:#x}"));
                    }
                }
                let m_off = usize::try_from(rd_u64(d, 176)).map_err(|_| "Invalid merges_offset".to_string())?;
                let m_bytes = usize::try_from(rd_u64(d, 184)).map_err(|_| "Invalid merges_bytes".to_string())?;
                let m_count = rd_u32(d, 192) as usize;
                let (b_id, e_id, raw_bs) = (rd_u16(d, 196), rd_u16(d, 198), rd_f32(d, 200));
                if usize::from(b_id) >= vocab_size || usize::from(e_id) >= vocab_size || !raw_bs.is_finite() {
                    return Err("Invalid TGRNN bos/eos/bos_scale".to_string());
                }
                let bos_scale_3g = if raw_bs == 0.0 { 1.0 } else { raw_bs.clamp(0.0, 2.0) };
                let bos_scale_5g = if is_v3 {
                    let raw_bs5 = rd_f32(d, 228);
                    if !raw_bs5.is_finite() {
                        return Err("Invalid TGRNN03 non-finite bos_char_scale_5g".to_string());
                    }
                    if raw_bs5 == 0.0 { 1.0 } else { raw_bs5.clamp(0.0, 2.0) }
                } else {
                    bos_scale_3g
                };
                (hd, flags, m_off, m_bytes, m_count, b_id, e_id, bos_scale_3g, bos_scale_5g)
            } else {
                if (rd_u32(d, 172) & (FLAG_EMB_INT4_G64 | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN)) != 0 {
                    return Err("TGRNN01 does not support TGRNN02/03 arch flags".to_string());
                }
                if d_model % n_heads != 0 {
                    return Err("Invalid TGRNN01 d_model % n_heads != 0".to_string());
                }
                let hd = d_model / n_heads;
                if hd == 0 || hd % 2 != 0 || hd > 128 {
                    return Err(format!("Invalid TGRNN01 head_dim: {hd}"));
                }
                (hd, 0u32, 0usize, 0usize, 0usize, BOS_ID, EOS_ID, 1.0f32, 1.0f32)
            };

        let vocab_end = vocab_offset.checked_add(vocab_bytes).ok_or_else(|| "TGRNN vocab overflow".to_string())?;
        let weights_end = weights_offset.checked_add(weights_bytes).ok_or_else(|| "TGRNN weights overflow".to_string())?;
        if vocab_offset < HEADER_SIZE || vocab_end > d.len() || weights_offset < HEADER_SIZE || weights_end > d.len() {
            return Err("Invalid TGRNN vocab/weights bounds".to_string());
        }

        let q_dim = n_heads.checked_mul(head_dim).ok_or_else(|| "TGRNN q_dim overflow".to_string())?;
        let kv_dim = n_kv_heads.checked_mul(head_dim).ok_or_else(|| "TGRNN kv_dim overflow".to_string())?;
        if is_v3 {
            if !d_model.is_multiple_of(128) || !d_ff.is_multiple_of(128)
                || !q_dim.is_multiple_of(128) || kv_dim == 0
            {
                return Err(format!(
                    "TGRNN03 requires d_model%128==0, d_ff%128==0, q_dim%128==0, kv_dim>0 (got d_model={d_model}, d_ff={d_ff}, q_dim={q_dim}, kv_dim={kv_dim})"
                ));
            }
            if !weights_offset.is_multiple_of(16) {
                return Err(format!("TGRNN03 weights_offset ({weights_offset}) must be 16B-aligned"));
            }
        }

        let use_bpe = (arch_flags & FLAG_BPE_TOKENIZER) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let use_int4_g64 = (arch_flags & FLAG_LAYER_INT4_G64) != 0;
        let emb_int4_g64 = (arch_flags & FLAG_EMB_INT4_G64) != 0;
        let no_lm_bias = (arch_flags & FLAG_NO_LM_BIAS) != 0;

        let vb = &d[vocab_offset..vocab_end];
        let mut byte_to_id = [u16::MAX; 256];
        let mut tok_char_counts = if is_v3 { Vec::with_capacity(vocab_size) } else { Vec::new() };
        let mut tok_byte_lens = if use_bpe { Vec::with_capacity(vocab_size) } else { Vec::new() };
        let mut vpos = 0usize;

        for id in 0..vocab_size {
            let len_end = vpos.checked_add(2).filter(|&e| e <= vb.len()).ok_or_else(|| "Truncated TGRNN vocab".to_string())?;
            let len = rd_u16(vb, vpos) as usize;
            let tok_end = len_end.checked_add(len).filter(|&e| e <= vb.len()).ok_or_else(|| "Truncated TGRNN vocab token".to_string())?;
            let raw_bytes = &vb[len_end..tok_end];
            vpos = tok_end;
            let tid = id as u16;

            if is_v3 {
                tok_char_counts.push(count_cjk_chars_in_token(raw_bytes));
            }

            if use_bpe {
                tok_byte_lens.push(len.min(u16::MAX as usize) as u16);
                if len == 1 && tid != bos_id && tid != eos_id && byte_to_id[raw_bytes[0] as usize] == u16::MAX {
                    byte_to_id[raw_bytes[0] as usize] = tid;
                }
            } else {
                let tok_str = std::str::from_utf8(raw_bytes).map_err(|_| "Invalid UTF-8 in TGRNN01 vocab".to_string())?;
                if let Some(&expected) = SPECIAL_TOKENS.get(id) {
                    if tok_str != expected {
                        return Err(format!("TGRNN01 special token mismatch at id {id}"));
                    }
                }
            }
        }

        if use_bpe {
            if byte_to_id.iter().any(|&tid| usize::from(tid) >= vocab_size) {
                return Err("TGRNN BPE vocab missing single-byte token".to_string());
            }
            if merges_count > 0 {
                let expected = merges_count.checked_mul(6).ok_or_else(|| "TGRNN merges overflow".to_string())?;
                let merges_end = merges_offset.checked_add(merges_bytes).ok_or_else(|| "TGRNN merges bounds overflow".to_string())?;
                if merges_bytes != expected || merges_offset < HEADER_SIZE || merges_end > d.len() {
                    return Err("Invalid TGRNN merges table bounds".to_string());
                }
                for rank in 0..merges_count {
                    let off = merges_offset + rank * 6;
                    let (left, right, merged) = (rd_u16(d, off), rd_u16(d, off + 2), rd_u16(d, off + 4));
                    if [left, right, merged].into_iter().any(|t| usize::from(t) >= vocab_size) {
                        return Err("TGRNN merge token ID out of range".to_string());
                    }
                }
            } else if merges_bytes != 0 {
                return Err("TGRNN merges_bytes must be 0 when merges_count=0".to_string());
            }
        }

        let mut wpos = weights_offset;
        let (tok_emb, layers, final_norm_w, lm_head, lm_bias, snlm_w_z, snlm_b_z) = if is_v3 {
            let tok_emb = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, vocab_size, d_model, "tok_emb")?);
            let mut layers = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let attn_norm_w = read_float_table(d, &mut wpos, weights_end, d_model, "attn_norm_w")?;
                let ffn_norm_w = read_float_table(d, &mut wpos, weights_end, d_model, "ffn_norm_w")?;
                let (q_norm_w, k_norm_w) = if has_qk_norm {
                    (Some(read_float_table(d, &mut wpos, weights_end, head_dim, "q_norm_w")?), Some(read_float_table(d, &mut wpos, weights_end, head_dim, "k_norm_w")?))
                } else {
                    (None, None)
                };
                wpos = align16(wpos)?;
                if wpos > weights_end {
                    return Err("TGRNN03 truncated at layer 16B alignment".to_string());
                }
                let w_q = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, q_dim, d_model, "w_q")?);
                let w_k = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, kv_dim, d_model, "w_k")?);
                let w_v = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, kv_dim, d_model, "w_v")?);
                let w_o = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, d_model, q_dim, "w_o")?);
                let w_gate = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, d_ff, d_model, "w_gate")?);
                let w_up = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, d_ff, d_model, "w_up")?);
                let w_down = QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, d_model, d_ff, "w_down")?);
                layers.push(TransformerLayer { attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, ffn_norm_w, w_gate, w_up, w_down });
            }
            let final_norm_w = read_float_table(d, &mut wpos, weights_end, d_model, "final_norm_w")?;
            let lm_head = if tied_lm_head {
                None
            } else {
                wpos = align16(wpos)?;
                if wpos > weights_end {
                    return Err("TGRNN03 truncated at lm_head 16B alignment".to_string());
                }
                Some(QLinear::Tile4x128(read_qlinear_tile4x128(d, &mut wpos, weights_end, vocab_size, d_model, "lm_head")?))
            };
            (tok_emb, layers, final_norm_w, lm_head, FloatTable::default(), FloatTable::default(), 0.0f32)
        } else {
            let tok_emb = read_layer_qlinear(d, &mut wpos, weights_end, vocab_size, d_model, emb_int4_g64, "tok_emb")?;
            let mut layers = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let attn_norm_w = read_float_table(d, &mut wpos, weights_end, d_model, "attn_norm_w")?;
                let w_q = read_layer_qlinear(d, &mut wpos, weights_end, q_dim, d_model, use_int4_g64, "w_q")?;
                let w_k = read_layer_qlinear(d, &mut wpos, weights_end, kv_dim, d_model, use_int4_g64, "w_k")?;
                let w_v = read_layer_qlinear(d, &mut wpos, weights_end, kv_dim, d_model, use_int4_g64, "w_v")?;
                let (q_norm_w, k_norm_w) = if has_qk_norm {
                    (Some(read_float_table(d, &mut wpos, weights_end, head_dim, "q_norm_w")?), Some(read_float_table(d, &mut wpos, weights_end, head_dim, "k_norm_w")?))
                } else {
                    (None, None)
                };
                let w_o = read_layer_qlinear(d, &mut wpos, weights_end, d_model, q_dim, use_int4_g64, "w_o")?;
                let ffn_norm_w = read_float_table(d, &mut wpos, weights_end, d_model, "ffn_norm_w")?;
                let w_gate = read_layer_qlinear(d, &mut wpos, weights_end, d_ff, d_model, use_int4_g64, "w_gate")?;
                let w_up = read_layer_qlinear(d, &mut wpos, weights_end, d_ff, d_model, use_int4_g64, "w_up")?;
                let w_down = read_layer_qlinear(d, &mut wpos, weights_end, d_model, d_ff, use_int4_g64, "w_down")?;
                layers.push(TransformerLayer { attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, ffn_norm_w, w_gate, w_up, w_down });
            }
            let final_norm_w = read_float_table(d, &mut wpos, weights_end, d_model, "final_norm_w")?;
            let lm_head = if tied_lm_head {
                None
            } else {
                Some(read_layer_qlinear(d, &mut wpos, weights_end, vocab_size, d_model, emb_int4_g64, "lm_head")?)
            };
            let lm_bias = if no_lm_bias { FloatTable::default() } else { read_float_table(d, &mut wpos, weights_end, vocab_size, "lm_bias")? };
            let snlm_w_z = read_float_table(d, &mut wpos, weights_end, d_model, "snlm_w_z")?;
            let snlm_b_z = read_float_table(d, &mut wpos, weights_end, 1, "snlm_b_z")?.get(d, 0);
            if !snlm_b_z.is_finite() {
                return Err("TGRNN non-finite f32 in snlm_b_z".into());
            }
            (tok_emb, layers, final_norm_w, lm_head, lm_bias, snlm_w_z, snlm_b_z)
        };

        if wpos > weights_end || weights_end - wpos > MAX_WEIGHTS_TRAILING_PAD {
            return Err("TGRNN weights size mismatch".to_string());
        }

        // Owned inputs (including corruption tests) are fully validated. Mapped models
        // retain demand paging: loading validates structure without reading weight pages.
        if !data.is_mapped() {
            let mut tables = vec![final_norm_w, lm_bias, snlm_w_z];
            let mut tile_mats: Vec<&QLinearTile4x128> = Vec::new();
            fn collect_ql<'a>(q: &'a QLinear, tables: &mut Vec<FloatTable>, tiles: &mut Vec<&'a QLinearTile4x128>) {
                match q {
                    QLinear::Int8(q) => tables.push(q.scales),
                    QLinear::Int4G64(q) => tables.extend([q.scales, q.mins]),
                    QLinear::Tile4x128(qt) => tiles.push(qt),
                }
            }
            collect_ql(&tok_emb, &mut tables, &mut tile_mats);
            if let Some(head) = &lm_head {
                collect_ql(head, &mut tables, &mut tile_mats);
            }
            for layer in &layers {
                tables.extend([layer.attn_norm_w, layer.ffn_norm_w]);
                tables.extend(layer.q_norm_w);
                tables.extend(layer.k_norm_w);
                for q in [&layer.w_q, &layer.w_k, &layer.w_v, &layer.w_o, &layer.w_gate, &layer.w_up, &layer.w_down] {
                    collect_ql(q, &mut tables, &mut tile_mats);
                }
            }
            if tables.iter().any(|t| t.iter(d).any(|v| !v.is_finite())) {
                return Err("TGRNN non-finite weight table".to_string());
            }
            if tile_mats.iter().any(|qt| !validate_tile4x128_f16(d, qt)) {
                return Err("TGRNN03 non-finite f16 in Tile4x128".to_string());
            }
        }

        let half = head_dim / 2;
        let mut cos_table = Vec::with_capacity(max_seq_len * half);
        let mut sin_table = Vec::with_capacity(max_seq_len * half);
        let rope_denoms: Vec<_> = (0..half).map(|i| rope_theta.powf((2 * i) as f32 / head_dim as f32)).collect();
        for pos in 0..max_seq_len {
            for &denom in &rope_denoms {
                let angle = (pos as f32) / denom;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }

        Ok(Self {
            data: Arc::new(data), model_id: NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed), format_version, vocab_size, d_model, n_layers, n_heads, n_kv_heads, head_dim, d_ff, max_seq_len,
            rope_theta, rms_eps, top_k_rerank, regimes, arch_flags, bos_id, eos_id, bos_first_tok_scale, bos_char_scale_5g, tok_char_counts, tok_byte_lens,
            byte_to_id, bpe_merges: OnceLock::new(), merges_offset, merges_count, codepoint_map: OnceLock::new(), vocab_offset, vocab_end, cos_table, sin_table, tok_emb, layers,
            final_norm_w, lm_head, lm_bias, snlm_w_z, snlm_b_z,
            exact_log_z: (arch_flags & FLAG_EXACT_LOG_Z) != 0,
            override_mask: 0,
            #[cfg(not(target_arch = "wasm32"))]
            compute_team: OnceLock::new(),
            #[cfg(all(test, not(target_arch = "wasm32")))]
            test_thread_override: None,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn resolve_team_threads(&self) -> usize {
        #[cfg(test)]
        if let Some(n) = self.test_thread_override {
            return n.max(1);
        }
        if let Ok(raw) = std::env::var("TIGER_NEURAL_THREADS") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n >= 1 {
                    return n.min(64);
                }
            }
        }
        let avail = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
        if self.d_model < 1024 {
            avail.clamp(1, 4)
        } else {
            avail.clamp(1, 6)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_acquire_team_lease(&self) -> Option<PassLease<'_>> {
        let team = self.compute_team.get_or_init(|| {
            let n_threads = self.resolve_team_threads();
            ComputeTeam::spawn(Arc::clone(&self.data), n_threads)
        });
        team.as_ref()?.try_acquire_pass()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn matmul_max_work_groups(&self) -> usize {
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let d_groups = self.d_model / 128;
        let ffn_groups = self.d_ff / 128;
        (q_dim + 2 * kv_dim)
            .saturating_mul(d_groups)
            .max((2 * self.d_ff).saturating_mul(d_groups))
            .max(self.d_model.saturating_mul(ffn_groups))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn matmul_would_use_team(&self, delta_m: usize) -> bool {
        (self.arch_flags & FLAG_TILE_4X128_S4_F16) != 0
            && delta_m > 0
            && delta_m.saturating_mul(self.matmul_max_work_groups()) >= TEAM_MATMUL_MIN_WORK_GROUPS
    }

    #[cfg(target_arch = "wasm32")]
    fn matmul_would_use_team(&self, _delta_m: usize) -> bool {
        false
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_acquire_matmul_lease(&self, delta_m: usize) -> Option<PassLease<'_>> {
        if !self.matmul_would_use_team(delta_m) {
            return None;
        }
        self.try_acquire_team_lease()
    }

    #[cfg(target_arch = "wasm32")]
    fn try_acquire_matmul_lease(&self, _delta_m: usize) -> Option<PassLease<'_>> {
        None
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn exact_z_shard_count(&self, qt: &QLinearTile4x128) -> usize {
        let n_threads = match self.compute_team.get() {
            Some(Some(team)) => team.shared.n_threads,
            Some(None) => 1,
            None => self.resolve_team_threads(),
        };
        if n_threads > 1 && qt.row_blocks >= n_threads * 2 {
            n_threads
        } else {
            1
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn exact_z_would_use_team(&self, m_scored: usize) -> bool {
        if (self.arch_flags & FLAG_TILE_4X128_S4_F16) == 0 || m_scored < TEAM_EXACT_Z_MIN_SCORED {
            return false;
        }
        let QLinear::Tile4x128(qt) = self.lm_head_ref() else {
            return false;
        };
        self.exact_z_shard_count(qt) > 1
    }

    #[cfg(target_arch = "wasm32")]
    fn exact_z_would_use_team(&self, _m_scored: usize) -> bool {
        false
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_acquire_exact_z_lease(&self, m_scored: usize) -> Option<PassLease<'_>> {
        if !self.exact_z_would_use_team(m_scored) {
            return None;
        }
        let QLinear::Tile4x128(qt) = self.lm_head_ref() else {
            return None;
        };
        let team = self.compute_team.get_or_init(|| {
            let n_threads = self.resolve_team_threads();
            ComputeTeam::spawn(Arc::clone(&self.data), n_threads)
        });
        let team = team.as_ref()?;
        if qt.row_blocks < team.shared.n_threads * 2 {
            return None;
        }
        team.try_acquire_pass()
    }

    #[cfg(target_arch = "wasm32")]
    fn try_acquire_exact_z_lease(&self, _m_scored: usize) -> Option<PassLease<'_>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn tile4x128_fused_matmul(
        &self,
        mats: [QLinearTile4x128; 3],
        mat_count: usize,
        x_batch: &[f32],
        m_nodes: usize,
        out0: &mut [f32],
        mut out1: Option<&mut [f32]>,
        mut out2: Option<&mut [f32]>,
        accumulate: bool,
        quant: &mut QuantizedActivations,
        lease: Option<&PassLease<'_>>,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        if m_nodes == 0 {
            return Some(());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(lease) = lease {
            let total_rows: usize = mats[..mat_count].iter().map(|m| m.rows).sum();
            let total_rb: usize = mats[..mat_count].iter().map(|m| m.row_blocks).sum();
            let work_groups = m_nodes
                .saturating_mul(total_rows)
                .saturating_mul(mats[0].groups_per_row);
            if work_groups >= TEAM_MATMUL_MIN_WORK_GROUPS
                && total_rb >= lease.n_threads() * 2
            {
                return lease.run_fused_matmul(
                    mats, mat_count, x_batch, m_nodes, out0, out1, out2, accumulate, cancel,
                );
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = lease;

        let cols = mats[0].cols;
        quant.prepare_tile4x128_arch(m_nodes, cols, |m| &x_batch[m * cols..(m + 1) * cols], cancel)?;
        let d = self.data.as_slice();
        tile4x128_matmul_tiled(d, &mats[0], quant, m_nodes, out0, accumulate, cancel)?;
        if mat_count >= 2 {
            tile4x128_matmul_tiled(d, &mats[1], quant, m_nodes, out1.as_deref_mut().unwrap(), accumulate, cancel)?;
        }
        if mat_count >= 3 {
            tile4x128_matmul_tiled(d, &mats[2], quant, m_nodes, out2.as_deref_mut().unwrap(), accumulate, cancel)?;
        }
        Some(())
    }

    fn codepoint_map(&self) -> &CodepointMap {
        self.codepoint_map.get_or_init(|| {
            let use_bpe = self.is_bpe();
            let unmapped = if use_bpe { u16::MAX } else { UNK_ID };
            let mut bmp: Box<[u16; BMP_TABLE_LEN]> = vec![unmapped; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
            let mut ext = HashMap::new();
            let mut off = self.vocab_offset;
            let data = &self.data.as_slice()[..self.vocab_end];
            for tid in 0..self.vocab_size {
                let len = rd_u16(data, off) as usize;
                off += 2;
                let bytes = &data[off..off + len];
                off += len;
                if len > 4 || (use_bpe && (tid == usize::from(self.bos_id) || tid == usize::from(self.eos_id)))
                    || (!use_bpe && tid < SPECIAL_TOKENS.len()) { continue; }
                if let Ok(text) = std::str::from_utf8(bytes) {
                    let mut chars = text.chars();
                    if let (Some(ch), None) = (chars.next(), chars.next()) {
                        let cp = ch as u32;
                        if cp < BMP_TABLE_LEN as u32 {
                            if !use_bpe || bmp[cp as usize] == unmapped { bmp[cp as usize] = tid as u16; }
                        } else if use_bpe {
                            ext.entry(cp).or_insert(tid as u16);
                        } else {
                            ext.insert(cp, tid as u16);
                        }
                    }
                }
            }
            CodepointMap { bmp, ext }
        })
    }

    #[inline]
    pub fn cp_to_id(&self, cp: u32) -> u16 {
        let unmapped = if self.is_bpe() { u16::MAX } else { UNK_ID };
        let map = self.codepoint_map();
        if cp < BMP_TABLE_LEN as u32 { map.bmp[cp as usize] } else { map.ext.get(&cp).copied().unwrap_or(unmapped) }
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
        let mut bpe_scratch = BpeScratch::default();
        self.tokenize_text_with_scratch(s, norm_buf, &mut bpe_scratch, out);
    }

    fn tokenize_text_with_scratch(
        &self,
        s: &str,
        norm_buf: &mut String,
        bpe_scratch: &mut BpeScratch,
        out: &mut Vec<u16>,
    ) {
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
        if out.len() - start_idx >= 32 && self.merges_count != 0 {
            self.merge_bpe_heap(out, start_idx, bpe_scratch);
            return;
        }
        if self.merges_count != 0 {
            while out.len() - start_idx >= 2 {
                let (mut best_rank, mut best_idx, mut best_merged) = (u32::MAX, usize::MAX, 0u16);
                for i in start_idx..(out.len() - 1) {
                    let key = (u32::from(out[i]) << 16) | u32::from(out[i + 1]);
                    if let Some((rank, merged)) = self.find_merge(key) {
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

    fn merge_bpe_heap(&self, out: &mut Vec<u16>, start: usize, sc: &mut BpeScratch) {
        let end = out.len();
        let span = end - start;
        sc.next.clear();
        sc.prev.clear();
        sc.heap.clear();
        sc.next.reserve(span.saturating_sub(sc.next.capacity()));
        sc.prev.reserve(span.saturating_sub(sc.prev.capacity()));
        for i in start..end {
            sc.next.push(i + 1);
            sc.prev.push(i.wrapping_sub(1));
        }
        let enqueue = |i: usize, j: usize, out: &[u16], heap: &mut BinaryHeap<_>| {
            if j < end {
                let key = (u32::from(out[i]) << 16) | u32::from(out[j]);
                if let Some((rank, merged)) = self.find_merge(key) {
                    heap.push(Reverse((rank, i, j, merged, out[i], out[j])));
                }
            }
        };
        for i in start..end - 1 { enqueue(i, i + 1, out, &mut sc.heap); }
        while let Some(Reverse((_, i, j, merged, left, right))) = sc.heap.pop() {
            if sc.next[i - start] != j || out[i] != left || out[j] != right { continue; }
            out[i] = merged;
            let after = sc.next[j - start];
            sc.next[i - start] = after;
            sc.next[j - start] = end;
            if after < end { sc.prev[after - start] = i; }
            let before = sc.prev[i - start];
            if before >= start && before < i { enqueue(before, i, out, &mut sc.heap); }
            enqueue(i, after, out, &mut sc.heap);
        }
        let (mut read, mut write) = (start, start);
        while read < end {
            out[write] = out[read];
            write += 1;
            read = sc.next[read - start];
        }
        out.truncate(write);
    }

    #[inline]
    fn find_merge(&self, key: u32) -> Option<(u32, u16)> {
        let merges = self.bpe_merges.get_or_init(|| {
            let data = self.data.as_slice();
            let mut entries = Vec::with_capacity(self.merges_count);
            for rank in 0..self.merges_count {
                let off = self.merges_offset + rank * 6;
                let pair = (u32::from(rd_u16(data, off)) << 16) | u32::from(rd_u16(data, off + 2));
                entries.push((u64::from(pair) << 32) | rank as u64);
            }
            entries.sort_unstable();
            entries.dedup_by_key(|entry| *entry >> 32);
            entries.into_boxed_slice()
        });
        let i = merges.binary_search_by_key(&key, |entry| (entry >> 32) as u32).ok()?;
        let rank = merges[i] as u32;
        Some((rank, rd_u16(self.data.as_slice(), self.merges_offset + rank as usize * 6 + 4)))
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
        self.tokenize_text_with_scratch(
            committed_history,
            &mut scratch.norm_buf,
            &mut scratch.bpe_scratch,
            &mut scratch.hist_tokens,
        );
        scratch.base_ctx.clear();
        if scratch.hist_tokens.len() < MAX_HIST_TOKENS {
            scratch.base_ctx.push(self.bos_id);
            scratch.base_ctx.extend_from_slice(&scratch.hist_tokens);
        } else {
            scratch.base_ctx.extend_from_slice(&scratch.hist_tokens[scratch.hist_tokens.len() - MAX_HIST_TOKENS..]);
        }
    }

    /// Append one prepared sequence into flat `out_tokens` (zero per-candidate allocations).
    /// Returns `(seq_len, ctx_len)`.
    #[inline]
    pub fn tok_byte_len(&self, tid: u16) -> usize {
        self.tok_byte_lens.get(usize::from(tid)).map_or(0, |&v| usize::from(v))
    }

    fn append_prepared_sequence(
        &self,
        base_ctx: &[u16],
        cand_tokens: &[u16],
        include_eos: bool,
        out_tokens: &mut Vec<u16>,
    ) -> (usize, usize, usize) {
        let target_len = cand_tokens.len() + usize::from(include_eos);
        let max_seq = self.max_seq_len;
        let (ctx_slice, drop_target_left) = if base_ctx.len() + target_len <= max_seq {
            (base_ctx, 0)
        } else if target_len < max_seq {
            (&base_ctx[base_ctx.len().saturating_sub(max_seq - target_len)..], 0)
        } else {
            (&base_ctx[base_ctx.len().saturating_sub(1)..], target_len - (max_seq - 1))
        };

        let start = out_tokens.len();
        out_tokens.reserve(ctx_slice.len().max(1) + target_len.saturating_sub(drop_target_left));
        if ctx_slice.is_empty() {
            out_tokens.push(self.bos_id);
        } else {
            out_tokens.extend_from_slice(ctx_slice);
        }
        let ctx_len = out_tokens.len() - start;
        if drop_target_left < cand_tokens.len() {
            out_tokens.extend_from_slice(&cand_tokens[drop_target_left..]);
        }
        if include_eos {
            out_tokens.push(self.eos_id);
        }
        (out_tokens.len() - start, ctx_len, drop_target_left.min(cand_tokens.len()))
    }

    #[inline]
    fn apply_rope(&self, buf: &mut [f32], num_heads: usize, pos: usize) {
        let (head_dim, half) = (self.head_dim, self.head_dim / 2);
        let cos = &self.cos_table[pos * half..(pos + 1) * half];
        let sin = &self.sin_table[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let (h_lo, h_hi) = buf[h * head_dim..(h + 1) * head_dim].split_at_mut(half);
            for i in 0..half {
                let (v0, v1, c, s) = (h_lo[i], h_hi[i], cos[i], sin[i]);
                h_lo[i] = v0 * c - v1 * s;
                h_hi[i] = v1 * c + v0 * s;
            }
        }
    }

    #[inline]
    fn lm_head_ref(&self) -> &QLinear { self.lm_head.as_ref().unwrap_or(&self.tok_emb) }

    #[inline]
    fn raw_token_logit(&self, h_final: &[f32], next_token_id: u16) -> f32 {
        let id = (next_token_id as usize).min(self.vocab_size - 1);
        let d = self.data.as_slice();
        let bias = if self.lm_bias.is_empty() { 0.0 } else { self.lm_bias.get(d, id) };
        let dot = match self.lm_head_ref() {
            QLinear::Int8(head) => {
                let row = &d[head.w_off + id * self.d_model..head.w_off + (id + 1) * self.d_model];
                dot_i8_f32(row, h_final) * head.scales.get(d, id)
            }
            QLinear::Int4G64(head) => dot_i4_g64_row_f32(d, head, id, h_final),
            QLinear::Tile4x128(head) => dot_tile4x128_row_quant_arch(d, head, id, h_final),
        };
        dot + bias
    }

    fn compute_exact_log_z(&self, h_final: &[f32]) -> f32 {
        let d = self.data.as_slice();
        let (cols, has_bias) = (self.d_model, !self.lm_bias.is_empty());
        let (mut max_logit, mut sum_exp) = (f32::NEG_INFINITY, 0.0f64);
        let mut push_logit = |z: f32| -> bool {
            if !z.is_finite() {
                return false;
            }
            if z > max_logit {
                if max_logit.is_finite() {
                    sum_exp *= f64::from(max_logit - z).exp();
                }
                max_logit = z;
                sum_exp += 1.0;
            } else {
                sum_exp += f64::from(z - max_logit).exp();
            }
            true
        };
        match self.lm_head_ref() {
            QLinear::Int8(head) => {
                let w_all = &d[head.w_off..head.w_off + head.w_len];
                for (r, scale) in head.scales.iter(d).enumerate() {
                    let z = dot_i8_f32(&w_all[r * cols..(r + 1) * cols], h_final) * scale
                        + if has_bias { self.lm_bias.get(d, r) } else { 0.0 };
                    if !push_logit(z) {
                        return f32::NAN;
                    }
                }
            }
            QLinear::Int4G64(head) => {
                for r in 0..head.rows {
                    let z = dot_i4_g64_row_f32(d, head, r, h_final)
                        + if has_bias { self.lm_bias.get(d, r) } else { 0.0 };
                    if !push_logit(z) {
                        return f32::NAN;
                    }
                }
            }
            QLinear::Tile4x128(head) => {
                let mut qa = QuantizedActivations::default();
                if qa.prepare_tile4x128_arch(1, head.cols, |_| h_final, None).is_none() {
                    return f32::NAN;
                }
                let tiles = d[head.w_off..head.w_off + head.w_len].as_chunks::<TILE_4X128_BYTES>().0;
                let groups = head.groups_per_row;
                let mut sums = [[0.0f32; TILE_M_BLK]; 4];
                for rb in 0..head.row_blocks {
                    let r_base = rb * 4;
                    let valid_rows = (head.rows - r_base).min(4);
                    let rb_tiles = &tiles[rb * groups..(rb + 1) * groups];
                    tile4x128_eval_block_arch(rb_tiles, &qa, 1, 0, 1, &mut sums);
                    for (i, row_sums) in sums.iter().enumerate().take(valid_rows) {
                        let z = row_sums[0] + if has_bias { self.lm_bias.get(d, r_base + i) } else { 0.0 };
                        if !push_logit(z) {
                            return f32::NAN;
                        }
                    }
                }
            }
        }
        if !max_logit.is_finite() || !sum_exp.is_finite() || sum_exp <= 0.0 {
            return f32::NAN;
        }
        max_logit + (sum_exp.ln() as f32)
    }

    #[cfg(test)]
    fn compute_batched_exact_log_z(
        &self,
        scratch: &mut NeuralScratch,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        self.compute_batched_exact_log_z_with_lease(scratch, None, cancel)
    }

    fn compute_batched_exact_log_z_with_lease(
        &self,
        scratch: &mut NeuralScratch,
        lease: Option<&PassLease<'_>>,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        let m_scored = scratch.scored_nids.len();
        if m_scored == 0 {
            return Some(());
        }
        let d = self.data.as_slice();
        let head = self.lm_head_ref();
        let (cols, vocab_size, has_bias) = (self.d_model, self.vocab_size, !self.lm_bias.is_empty());
        if let QLinear::Tile4x128(qt) = head {
            grow(&mut scratch.logz_max, m_scored, -1e30);
            grow(&mut scratch.logz_sum, m_scored, 0.0);
            scratch.logz_max[..m_scored].fill(-1e30);
            scratch.logz_sum[..m_scored].fill(0.0);

            #[cfg(not(target_arch = "wasm32"))]
            let ran_parallel = if let Some(lease) = lease {
                if m_scored >= TEAM_EXACT_Z_MIN_SCORED && qt.row_blocks >= lease.n_threads() * 2 {
                    lease.run_exact_log_z(
                        *qt,
                        m_scored,
                        &scratch.scored_nids,
                        &scratch.tree_hf,
                        cols,
                        &mut scratch.logz_max[..m_scored],
                        &mut scratch.logz_sum[..m_scored],
                        cancel,
                    )?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            #[cfg(target_arch = "wasm32")]
            let ran_parallel = {
                let _ = lease;
                false
            };

            if !ran_parallel {
                scratch.quant.prepare_tile4x128_arch(
                    m_scored,
                    cols,
                    |m| {
                        let nid = scratch.scored_nids[m];
                        &scratch.tree_hf[nid * cols..(nid + 1) * cols]
                    },
                    cancel,
                )?;
                // B8: Match the exact `rb_shard_range` + `merge_online_lse_slice` reduction tree
                // used by `ComputeTeam::run_exact_log_z` even when `m_scored < TEAM_EXACT_Z_MIN_SCORED`
                // (e.g. incremental KV-Trie reuse scoring 1 new node) or when `lease` is unacquired,
                // guaranteeing 0-ULP bit-exact parity between incremental and cold Stage-2 evaluation.
                #[cfg(not(target_arch = "wasm32"))]
                let n_shards = self.exact_z_shard_count(qt);
                #[cfg(target_arch = "wasm32")]
                let n_shards = 1usize;

                if n_shards > 1 {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (rb0_start, rb0_end) = rb_shard_range(qt.row_blocks, 0, n_shards);
                        tile4x128_exact_log_z_rb_range(
                            d,
                            qt,
                            &scratch.quant,
                            m_scored,
                            rb0_start,
                            rb0_end,
                            &mut scratch.logz_max[..m_scored],
                            &mut scratch.logz_sum[..m_scored],
                            |_| cancel.is_some_and(|c| c.is_cancelled()),
                        )?;
                        grow(&mut scratch.logz_shard_max, m_scored, -1e30);
                        grow(&mut scratch.logz_shard_sum, m_scored, 0.0);
                        for tid in 1..n_shards {
                            scratch.logz_shard_max[..m_scored].fill(-1e30);
                            scratch.logz_shard_sum[..m_scored].fill(0.0);
                            let (rb_start, rb_end) = rb_shard_range(qt.row_blocks, tid, n_shards);
                            tile4x128_exact_log_z_rb_range(
                                d,
                                qt,
                                &scratch.quant,
                                m_scored,
                                rb_start,
                                rb_end,
                                &mut scratch.logz_shard_max[..m_scored],
                                &mut scratch.logz_shard_sum[..m_scored],
                                |_| cancel.is_some_and(|c| c.is_cancelled()),
                            )?;
                            merge_online_lse_slice(
                                &mut scratch.logz_max[..m_scored],
                                &mut scratch.logz_sum[..m_scored],
                                &scratch.logz_shard_max[..m_scored],
                                &scratch.logz_shard_sum[..m_scored],
                            );
                        }
                    }
                } else {
                    tile4x128_exact_log_z_rb_range(
                        d,
                        qt,
                        &scratch.quant,
                        m_scored,
                        0,
                        qt.row_blocks,
                        &mut scratch.logz_max[..m_scored],
                        &mut scratch.logz_sum[..m_scored],
                        |_| cancel.is_some_and(|c| c.is_cancelled()),
                    )?;
                }
            }

            for (m, &nid) in scratch.scored_nids.iter().enumerate() {
                let (mv, sv) = (scratch.logz_max[m], scratch.logz_sum[m]);
                if !mv.is_finite() || !sv.is_finite() || sv <= 0.0 {
                    return None;
                }
                let z = mv + sv.ln();
                if !z.is_finite() {
                    return None;
                }
                scratch.tree_log_z[nid] = z;
            }
            return Some(());
        }
        let is_int4 = matches!(head, QLinear::Int4G64(_));

        if is_int4 || cols >= 512 {
            scratch.quant.prepare(
                m_scored,
                cols,
                if is_int4 { 64 } else { 1024 },
                if is_int4 { 32767.0 } else { 16383.0 },
                is_int4,
                |m| {
                    let nid = scratch.scored_nids[m];
                    &scratch.tree_hf[nid * cols..(nid + 1) * cols]
                },
                cancel,
            )?;
            grow(&mut scratch.logz_max, m_scored, -1e30);
            grow(&mut scratch.logz_sum, m_scored, 0.0);
            scratch.logz_max[..m_scored].fill(-1e30);
            scratch.logz_sum[..m_scored].fill(0.0);

            match head {
                QLinear::Int8(q8) => {
                    let w_all = &d[q8.w_off..q8.w_off + q8.w_len];
                    let mut r = 0usize;
                    while r + 4 <= vocab_size {
                        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                        let biases: [f32; 4] = std::array::from_fn(|i| {
                            if has_bias { self.lm_bias.get(d, r + i) } else { 0.0 }
                        });
                        let mut m = 0usize;
                        while m + 4 <= m_scored {
                            let vals = q8_eval_4x4(d, q8, w_all, r, m, &scratch.quant, biases);
                            update_online_lse_4_slice(
                                &vals[0], &vals[1], &vals[2], &vals[3],
                                &mut scratch.logz_max[m..m + 4], &mut scratch.logz_sum[m..m + 4],
                            );
                            m += 4;
                        }
                        while m < m_scored {
                            let vals = q8_eval_4x1(d, q8, w_all, r, m, &scratch.quant, biases);
                            update_online_lse_4_slice(
                                &[vals[0]], &[vals[1]], &[vals[2]], &[vals[3]],
                                &mut scratch.logz_max[m..m + 1], &mut scratch.logz_sum[m..m + 1],
                            );
                            m += 1;
                        }
                        r += 4;
                    }
                    while r < vocab_size {
                        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                        let bias = if has_bias { self.lm_bias.get(d, r) } else { 0.0 };
                        let mut m = 0usize;
                        while m + 4 <= m_scored {
                            let vals = q8_eval_1x4(d, q8, w_all, r, m, &scratch.quant, bias);
                            update_online_lse_1_slice(
                                &vals, &mut scratch.logz_max[m..m + 4], &mut scratch.logz_sum[m..m + 4],
                            );
                            m += 4;
                        }
                        while m < m_scored {
                            let z = quantized_i8_dot(d, q8, r, m, &scratch.quant) + bias;
                            update_online_lse_1_slice(
                                &[z], &mut scratch.logz_max[m..m + 1], &mut scratch.logz_sum[m..m + 1],
                            );
                            m += 1;
                        }
                        r += 1;
                    }
                }
                QLinear::Int4G64(q4) => {
                    let (n_groups, ng4) = (q4.n_groups, q4.n_groups * 4);
                    let w_chunks = d[q4.w_off..q4.w_off + q4.w_len].as_chunks::<32>().0;
                    let x_chunks = scratch.quant.values[..m_scored * cols].as_chunks::<64>().0;
                    let mut r = 0usize;
                    while r + 4 <= vocab_size {
                        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                        let biases: [f32; 4] = std::array::from_fn(|i| {
                            if has_bias { self.lm_bias.get(d, r + i) } else { 0.0 }
                        });
                        let r0 = r * n_groups;
                        let w4 = &w_chunks[r0..r0 + ng4];
                        let ws4 = q4.scales.le_chunks(d, r0, ng4);
                        let wm4 = q4.mins.le_chunks(d, r0, ng4);
                        let mut m = 0usize;
                        while m + 4 <= m_scored {
                            let m0 = m * n_groups;
                            let vals = q4_eval_4x4(
                                w4, ws4, wm4,
                                &x_chunks[m0..m0 + ng4],
                                &scratch.quant.scales[m0..m0 + ng4], &scratch.quant.sums[m0..m0 + ng4],
                                n_groups, biases,
                            );
                            update_online_lse_4_slice(
                                &vals[0], &vals[1], &vals[2], &vals[3],
                                &mut scratch.logz_max[m..m + 4], &mut scratch.logz_sum[m..m + 4],
                            );
                            m += 4;
                        }
                        while m < m_scored {
                            let m0 = m * n_groups;
                            let vals = q4_eval_4x1(
                                w4, ws4, wm4,
                                &x_chunks[m0..m0 + n_groups],
                                &scratch.quant.scales[m0..m0 + n_groups], &scratch.quant.sums[m0..m0 + n_groups],
                                n_groups, biases,
                            );
                            update_online_lse_4_slice(
                                &[vals[0]], &[vals[1]], &[vals[2]], &[vals[3]],
                                &mut scratch.logz_max[m..m + 1], &mut scratch.logz_sum[m..m + 1],
                            );
                            m += 1;
                        }
                        r += 4;
                    }
                    while r < vocab_size {
                        if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                        let bias = if has_bias { self.lm_bias.get(d, r) } else { 0.0 };
                        let r0 = r * n_groups;
                        let (w0, ws0, wm0) = (
                            &w_chunks[r0..r0 + n_groups], q4.scales.le_chunks(d, r0, n_groups), q4.mins.le_chunks(d, r0, n_groups),
                        );
                        let mut m = 0usize;
                        while m + 4 <= m_scored {
                            let m0 = m * n_groups;
                            let vals = q4_eval_1x4(
                                w0, ws0, wm0,
                                &x_chunks[m0..m0 + ng4],
                                &scratch.quant.scales[m0..m0 + ng4], &scratch.quant.sums[m0..m0 + ng4],
                                n_groups, bias,
                            );
                            update_online_lse_1_slice(
                                &vals, &mut scratch.logz_max[m..m + 4], &mut scratch.logz_sum[m..m + 4],
                            );
                            m += 4;
                        }
                        while m < m_scored {
                            let m0 = m * n_groups;
                            let z = q4_eval_1x1(
                                w0, ws0, wm0, &x_chunks[m0..m0 + n_groups],
                                &scratch.quant.scales[m0..m0 + n_groups], &scratch.quant.sums[m0..m0 + n_groups],
                                bias,
                            );
                            update_online_lse_1_slice(
                                &[z], &mut scratch.logz_max[m..m + 1], &mut scratch.logz_sum[m..m + 1],
                            );
                            m += 1;
                        }
                        r += 1;
                    }
                }
                QLinear::Tile4x128(_) => unreachable!(),
            }

            for (m, &nid) in scratch.scored_nids.iter().enumerate() {
                let (mv, sv) = (scratch.logz_max[m], scratch.logz_sum[m]);
                if !mv.is_finite() || !sv.is_finite() || sv <= 0.0 {
                    return None;
                }
                let z = mv + sv.ln();
                if !z.is_finite() {
                    return None;
                }
                scratch.tree_log_z[nid] = z;
            }
            return Some(());
        }

        let QLinear::Int8(head) = head else { unreachable!("Int4G64 uses integer Exact-Z") };
        let w_all = &d[head.w_off..head.w_off + head.w_len];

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
            if (v_base & 3) == 0 && cancel.is_some_and(|c| c.is_cancelled()) {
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
                    dequant_i8_row_to_f32(&w_all[(v0 + i) * cols..(v0 + i + 1) * cols], head.scales.get(self.data.as_slice(), v0 + i), w);
                }
                let [w0, rest] = { let (a, b) = w_buf.split_at(cols); [a, b] };
                let (w1, rest) = rest.split_at(cols);
                let (w2, w3) = rest.split_at(cols);
                let biases = std::array::from_fn(|i| if has_bias { self.lm_bias.get(self.data.as_slice(), v0 + i) } else { 0.0 });
                eval_4rows_on_panels(w0, w1, w2, w3, x16, x8, x4, cols, m_scored, biases, |a0, a1, a2, a3, m, _, w| {
                    update_online_lse_4_slice(a0, a1, a2, a3, &mut max_all[m..m + w], &mut sum_all[m..m + w]);
                });
                vr += 4;
            }
            while vr < v_len {
                let v0 = v_base + vr;
                let w0 = &mut w_buf[..cols];
                dequant_i8_row_to_f32(&w_all[v0 * cols..(v0 + 1) * cols], head.scales.get(self.data.as_slice(), v0), w0);
                let b0 = if has_bias { self.lm_bias.get(self.data.as_slice(), v0) } else { 0.0 };
                eval_1row_on_panels(w0, x16, x8, x4, cols, m_scored, b0, |acc, m, _, w| {
                    update_online_lse_1_slice(acc, &mut max_all[m..m + w], &mut sum_all[m..m + w]);
                });
                vr += 1;
            }
            v_base += v_len;
        }

        for (mi, &nid) in scratch.scored_nids.iter().enumerate() {
            let (mv, sv) = (scratch.logz_max[mi], scratch.logz_sum[mi]);
            if !mv.is_finite() || !sv.is_finite() || sv <= 0.0 {
                return None;
            }
            let z = mv + sv.ln();
            if !z.is_finite() {
                return None;
            }
            scratch.tree_log_z[nid] = z;
        }
        Some(())
    }

    #[inline]
    fn step_ln_prob_with_cached_z(&self, h_final: &[f32], next_token_id: u16, cached_log_z: &mut f32, use_exact_log_z: bool) -> f64 {
        let raw_logit = self.raw_token_logit(h_final, next_token_id);
        let log_z = if cached_log_z.is_finite() {
            *cached_log_z
        } else {
            let effective_exact = use_exact_log_z || self.snlm_w_z.is_empty();
            let z = if effective_exact { self.compute_exact_log_z(h_final) } else { dot_table(self.snlm_w_z, self.data.as_slice(), h_final) + self.snlm_b_z };
            if z.is_finite() {
                *cached_log_z = z;
            }
            z
        };
        f64::from(raw_logit - log_z)
    }

    #[cfg(test)]
    fn forward_prefix_tree(
        &self, m_nodes: usize, reuse_nodes: usize, save_len: usize, scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        self.forward_prefix_tree_with_lease(m_nodes, reuse_nodes, save_len, scratch, None, cancel)
    }

    fn forward_prefix_tree_with_lease(
        &self,
        m_nodes: usize,
        reuse_nodes: usize,
        _save_len: usize,
        scratch: &mut NeuralScratch,
        lease: Option<&PassLease<'_>>,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<()> {
        if m_nodes == 0 {
            return Some(());
        }
        let delta_m = m_nodes - reuse_nodes;
        scratch.ensure_tree_capacity(self, m_nodes, delta_m);

        let d = self.data.as_slice();
        let (d_model, d_ff, head_dim) = (self.d_model, self.d_ff, self.head_dim);
        let (n_heads, n_kv_heads) = (self.n_heads, self.n_kv_heads);
        let (q_dim, kv_dim, kv_group) = (n_heads * head_dim, n_kv_heads * head_dim, n_heads / n_kv_heads);
        let node_kv_stride = self.n_layers * kv_dim;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        if delta_m > 0 {
            for dm in 0..delta_m {
                if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                let m = reuse_nodes + dm;
                let tid = (scratch.tree_tokens[m] as usize).min(self.vocab_size - 1);
                let dst = &mut scratch.tree_x[dm * d_model..(dm + 1) * d_model];
                match &self.tok_emb {
                    QLinear::Int8(q8) => {
                        let emb_row = &d[q8.w_off + tid * d_model..q8.w_off + (tid + 1) * d_model];
                        dequant_i8_row_to_f32(emb_row, q8.scales.get(d, tid), dst);
                    }
                    QLinear::Int4G64(q4) => dequant_i4_g64_row_to_f32(d, q4, tid, dst),
                    QLinear::Tile4x128(qt) => dequant_tile4x128_row_to_f32(d, qt, tid, dst),
                }
            }

            let mut anc_buf = [0usize; 512];
            for (l, layer) in self.layers.iter().enumerate() {
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    return None;
                }
                let l_kv_base = l * kv_dim;
                for m in 0..reuse_nodes {
                    let slot = scratch.tree_slots[m].unwrap();
                    let base = slot * node_kv_stride + l_kv_base;
                    for (dst, &h) in scratch.tree_k[m * kv_dim..(m + 1) * kv_dim].iter_mut().zip(&scratch.kv_trie.k_arena[base..base + kv_dim]) {
                        *dst = f16_to_f32(h);
                    }
                    for (dst, &h) in scratch.tree_v[m * kv_dim..(m + 1) * kv_dim].iter_mut().zip(&scratch.kv_trie.v_arena[base..base + kv_dim]) {
                        *dst = f16_to_f32(h);
                    }
                }

                for dm in 0..delta_m {
                    if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                    rms_norm(
                        &scratch.tree_x[dm * d_model..(dm + 1) * d_model],
                        &layer.attn_norm_w, d,
                        self.rms_eps,
                        &mut scratch.tree_h[dm * d_model..(dm + 1) * d_model],
                    );
                    if scratch.tree_h[dm * d_model..(dm + 1) * d_model].iter().any(|v| !v.is_finite()) {
                        return None;
                    }
                }

                let h_new = &scratch.tree_h[..delta_m * d_model];
                if let (QLinear::Tile4x128(wq), QLinear::Tile4x128(wk), QLinear::Tile4x128(wv)) =
                    (&layer.w_q, &layer.w_k, &layer.w_v)
                {
                    self.tile4x128_fused_matmul(
                        [*wq, *wk, *wv],
                        3,
                        h_new,
                        delta_m,
                        &mut scratch.work_a[..delta_m * q_dim],
                        Some(&mut scratch.tree_k[reuse_nodes * kv_dim..m_nodes * kv_dim]),
                        Some(&mut scratch.tree_v[reuse_nodes * kv_dim..m_nodes * kv_dim]),
                        false,
                        &mut scratch.quant,
                        lease,
                        cancel,
                    )?;
                } else {
                    qlinear_matmul_batch_cancellable(d, &layer.w_q, h_new, delta_m, &mut scratch.work_a[..delta_m * q_dim], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                    qlinear_matmul_batch_cancellable(d, &layer.w_k, h_new, delta_m, &mut scratch.tree_k[reuse_nodes * kv_dim..m_nodes * kv_dim], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                    qlinear_matmul_batch_cancellable(d, &layer.w_v, h_new, delta_m, &mut scratch.tree_v[reuse_nodes * kv_dim..m_nodes * kv_dim], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                }

                for dm in 0..delta_m {
                    if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                    let m = reuse_nodes + dm;
                    let pos = scratch.tree_pos[m];
                    let q_m = &mut scratch.work_a[dm * q_dim..(dm + 1) * q_dim];
                    if let Some(qnw) = layer.q_norm_w.as_ref() {
                        for h in 0..n_heads {
                            rms_norm_in_place(&mut q_m[h * head_dim..(h + 1) * head_dim], qnw, d, self.rms_eps);
                        }
                    }
                    self.apply_rope(q_m, n_heads, pos);

                    let k_m = &mut scratch.tree_k[m * kv_dim..(m + 1) * kv_dim];
                    if let Some(knw) = layer.k_norm_w.as_ref() {
                        for h in 0..n_kv_heads {
                            rms_norm_in_place(&mut k_m[h * head_dim..(h + 1) * head_dim], knw, d, self.rms_eps);
                        }
                    }
                    self.apply_rope(k_m, n_kv_heads, pos);
                }

                for dm in 0..delta_m {
                    if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                    let m = reuse_nodes + dm;
                    let slot = scratch.tree_slots.get(m).copied().flatten();
                    let q_slice = &scratch.work_a[dm * q_dim..(dm + 1) * q_dim];
                    let k_slice = &mut scratch.tree_k[m * kv_dim..(m + 1) * kv_dim];
                    let v_slice = &mut scratch.tree_v[m * kv_dim..(m + 1) * kv_dim];
                    if !all_finite_f32(q_slice) || !all_finite_f32(k_slice) || !all_finite_f32(v_slice) {
                        return None;
                    }
                    if let Some(slot) = slot {
                        let base = slot * node_kv_stride + l_kv_base;
                        for (dst, val) in scratch.kv_trie.k_arena[base..base + kv_dim].iter_mut().zip(k_slice.iter_mut()) {
                            let h = f32_to_f16(*val);
                            *dst = h;
                            *val = f16_to_f32(h);
                        }
                        for (dst, val) in scratch.kv_trie.v_arena[base..base + kv_dim].iter_mut().zip(v_slice.iter_mut()) {
                            let h = f32_to_f16(*val);
                            *dst = h;
                            *val = f16_to_f32(h);
                        }
                    } else {
                        for val in k_slice.iter_mut() { *val = f16_to_f32(f32_to_f16(*val)); }
                        for val in v_slice.iter_mut() { *val = f16_to_f32(f32_to_f16(*val)); }
                    }
                }

                for dm in 0..delta_m {
                    if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                    let m = reuse_nodes + dm;
                    let pos = scratch.tree_pos[m];
                    let mut cur = m;
                    for t in (0..=pos).rev() {
                        anc_buf[t] = cur;
                        cur = scratch.tree_parent[cur];
                    }
                    let ancs = &anc_buf[..=pos];
                    let q_m = &scratch.work_a[dm * q_dim..(dm + 1) * q_dim];
                    let attn_m = &mut scratch.work_b[dm * q_dim..(dm + 1) * q_dim];
                    let scores = &mut scratch.scores[..=pos];

                    for qh in 0..n_heads {
                        let kvh_off = (qh / kv_group) * head_dim;
                        let q_head = &q_m[qh * head_dim..(qh + 1) * head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for (s_slot, &anc_id) in scores.iter_mut().zip(ancs.iter()) {
                            let k_base = anc_id * kv_dim + kvh_off;
                            let s = dot_f32(q_head, &scratch.tree_k[k_base..k_base + head_dim]) * attn_scale;
                            if !s.is_finite() {
                                return None;
                            }
                            *s_slot = s;
                            max_s = max_s.max(s);
                        }
                        let mut sum_exp = 0.0f32;
                        for s_slot in scores.iter_mut() {
                            let e = fast_exp_neg_f32(*s_slot - max_s);
                            *s_slot = e;
                            sum_exp += e;
                        }
                        if !sum_exp.is_finite() || sum_exp <= 0.0 {
                            return None;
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

                if let QLinear::Tile4x128(wo) = &layer.w_o {
                    self.tile4x128_fused_matmul(
                        [*wo, QLinearTile4x128::default(), QLinearTile4x128::default()],
                        1,
                        &scratch.work_b[..delta_m * q_dim],
                        delta_m,
                        &mut scratch.tree_x[..delta_m * d_model],
                        None,
                        None,
                        true,
                        &mut scratch.quant,
                        lease,
                        cancel,
                    )?;
                } else {
                    qlinear_matmul_batch_cancellable(d, &layer.w_o, &scratch.work_b[..delta_m * q_dim], delta_m, &mut scratch.tree_x[..delta_m * d_model], true, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                }

                for dm in 0..delta_m {
                    if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
                    rms_norm(
                        &scratch.tree_x[dm * d_model..(dm + 1) * d_model],
                        &layer.ffn_norm_w, d,
                        self.rms_eps,
                        &mut scratch.tree_h[dm * d_model..(dm + 1) * d_model],
                    );
                    if scratch.tree_h[dm * d_model..(dm + 1) * d_model].iter().any(|v| !v.is_finite()) {
                        return None;
                    }
                }

                let h_ffn = &scratch.tree_h[..delta_m * d_model];
                if let (QLinear::Tile4x128(wg), QLinear::Tile4x128(wu)) = (&layer.w_gate, &layer.w_up) {
                    self.tile4x128_fused_matmul(
                        [*wg, *wu, QLinearTile4x128::default()],
                        2,
                        h_ffn,
                        delta_m,
                        &mut scratch.work_a[..delta_m * d_ff],
                        Some(&mut scratch.work_b[..delta_m * d_ff]),
                        None,
                        false,
                        &mut scratch.quant,
                        lease,
                        cancel,
                    )?;
                } else {
                    qlinear_matmul_batch_cancellable(d, &layer.w_gate, h_ffn, delta_m, &mut scratch.work_a[..delta_m * d_ff], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                    qlinear_matmul_batch_cancellable(d, &layer.w_up, h_ffn, delta_m, &mut scratch.work_b[..delta_m * d_ff], false, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                }
                swiglu_in_place(&mut scratch.work_a[..delta_m * d_ff], &scratch.work_b[..delta_m * d_ff]);
                if (self.arch_flags & FLAG_WHT128_WDOWN) != 0 {
                    fwht128_in_place(&mut scratch.work_a[..delta_m * d_ff]);
                }
                if let QLinear::Tile4x128(wd) = &layer.w_down {
                    self.tile4x128_fused_matmul(
                        [*wd, QLinearTile4x128::default(), QLinearTile4x128::default()],
                        1,
                        &scratch.work_a[..delta_m * d_ff],
                        delta_m,
                        &mut scratch.tree_x[..delta_m * d_model],
                        None,
                        None,
                        true,
                        &mut scratch.quant,
                        lease,
                        cancel,
                    )?;
                } else {
                    qlinear_matmul_batch_cancellable(d, &layer.w_down, &scratch.work_a[..delta_m * d_ff], delta_m, &mut scratch.tree_x[..delta_m * d_model], true, &mut scratch.x_pack_16, &mut scratch.x_pack_8, &mut scratch.x_pack_4, &mut scratch.w_f32_buf, &mut scratch.quant, cancel)?;
                }
            }
        }

        for m in 0..reuse_nodes {
            let slot = scratch.tree_slots[m].unwrap();
            scratch.tree_hf[m * d_model..(m + 1) * d_model]
                .copy_from_slice(&scratch.kv_trie.hf_arena[slot * d_model..(slot + 1) * d_model]);
        }
        for dm in 0..delta_m {
            if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
            let m = reuse_nodes + dm;
            rms_norm(
                &scratch.tree_x[dm * d_model..(dm + 1) * d_model],
                &self.final_norm_w, d,
                self.rms_eps,
                &mut scratch.tree_hf[m * d_model..(m + 1) * d_model],
            );
            if scratch.tree_hf[m * d_model..(m + 1) * d_model].iter().any(|v| !v.is_finite()) {
                return None;
            }
        }
        scratch.tree_log_z[..m_nodes].fill(f32::NAN);
        for m in reuse_nodes..m_nodes {
            if cancel.is_some_and(|c| c.is_cancelled()) { return None; }
            if let Some(slot) = scratch.tree_slots.get(m).copied().flatten() {
                scratch.kv_trie.hf_arena[slot * d_model..(slot + 1) * d_model]
                    .copy_from_slice(&scratch.tree_hf[m * d_model..(m + 1) * d_model]);
            }
        }
        Some(())
    }

    pub fn score_candidates_shared_prefix_cancellable<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S], include_eos: bool, scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        self.score_candidates_shared_prefix_with_mode(committed_history, candidates, None, include_eos, self.exact_log_z, false, scratch, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates_shared_prefix_for_regime_cancellable<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S], include_eos: bool, use_exact_z: bool,
        has_fivegram: bool, scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        self.score_candidates_shared_prefix_with_mode(committed_history, candidates, None, include_eos, use_exact_z, has_fivegram, scratch, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates_shared_prefix_for_regime_with_protected_cancellable<S: AsRef<str>>(
        &self,
        committed_history: &str,
        candidates: &[S],
        protected_ranges: Option<&[Vec<ProtectedContRange>]>,
        include_eos: bool,
        use_exact_z: bool,
        has_fivegram: bool,
        scratch: &mut NeuralScratch,
        cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        self.score_candidates_shared_prefix_with_mode(
            committed_history,
            candidates,
            protected_ranges,
            include_eos,
            use_exact_z,
            has_fivegram,
            scratch,
            cancel,
        )
    }

    pub fn score_candidates_shared_prefix_exact_z<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S], include_eos: bool, scratch: &mut NeuralScratch,
    ) -> Vec<(f64, f64)> {
        self.score_candidates_shared_prefix_with_mode(committed_history, candidates, None, include_eos, true, false, scratch, None)
            .unwrap_or_else(|| vec![(f64::NAN, f64::NAN); candidates.len()])
    }

    #[allow(clippy::too_many_arguments)]
    fn score_candidates_shared_prefix_with_mode<S: AsRef<str>>(
        &self, committed_history: &str, candidates: &[S],
        protected_ranges: Option<&[Vec<ProtectedContRange>]>,
        include_eos: bool, use_exact_z: bool,
        has_fivegram: bool, scratch: &mut NeuralScratch, cancel: Option<NeuralCancelToken<'_>>,
    ) -> Option<Vec<(f64, f64)>> {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        let use_exact_z = use_exact_z || self.snlm_w_z.is_empty();
        let n = candidates.len();
        let mut results = vec![(0.0f64, 0.0f64); n];
        if n == 0 {
            scratch.last_m_nodes = 0;
            scratch.last_reuse_nodes = 0;
            scratch.last_delta_m = 0;
            return Some(results);
        }

        scratch.ensure_capacity(self);
        self.build_base_context(committed_history, scratch);

        scratch.prep_tokens.clear();
        scratch.prep_off.clear();
        scratch.prep_len.clear();
        scratch.prep_ctx_len.clear();
        scratch.prep_cand_byte_start.clear();
        scratch.cand_order.clear();
        scratch.prep_off.reserve(n.saturating_sub(scratch.prep_off.capacity()));
        scratch.prep_len.reserve(n.saturating_sub(scratch.prep_len.capacity()));
        scratch.prep_ctx_len.reserve(n.saturating_sub(scratch.prep_ctx_len.capacity()));
        scratch.prep_cand_byte_start.reserve(n.saturating_sub(scratch.prep_cand_byte_start.capacity()));
        scratch.cand_order.reserve(n.saturating_sub(scratch.cand_order.capacity()));
        for (i, cand) in candidates.iter().enumerate() {
            scratch.cand_tokens_tmp.clear();
            self.tokenize_text_with_scratch(
                cand.as_ref(),
                &mut scratch.norm_buf,
                &mut scratch.bpe_scratch,
                &mut scratch.cand_tokens_tmp,
            );
            let off = scratch.prep_tokens.len();
            scratch.prep_off.push(off);
            if scratch.cand_tokens_tmp.is_empty() {
                scratch.prep_len.push(0);
                scratch.prep_ctx_len.push(0);
                scratch.prep_cand_byte_start.push(0);
            } else {
                let (seq_len, ctx_len, drop_left) = self.append_prepared_sequence(
                    &scratch.base_ctx,
                    &scratch.cand_tokens_tmp,
                    include_eos,
                    &mut scratch.prep_tokens,
                );
                let init_byte_off = if self.is_bpe() && drop_left > 0 {
                    scratch.cand_tokens_tmp[..drop_left]
                        .iter()
                        .map(|&t| self.tok_byte_len(t))
                        .sum()
                } else {
                    0
                };
                scratch.prep_len.push(seq_len);
                scratch.prep_ctx_len.push(ctx_len);
                scratch.prep_cand_byte_start.push(init_byte_off);
                scratch.cand_order.push(i);
            }
        }
        if scratch.cand_order.is_empty() {
            scratch.last_m_nodes = 0;
            scratch.last_reuse_nodes = 0;
            scratch.last_delta_m = 0;
            return Some(results);
        }

        let active_bos_scale = self.bos_char_scale(has_fivegram);
        let scale_bos_first = scratch.hist_tokens.is_empty() && (active_bos_scale - 1.0).abs() > 1e-6;
        let bos_scale = f64::from(active_bos_scale);

        // Insert candidates into the prefix Trie in Stage-1 rank order (`0..n`), keeping `<bos>` +
        // Top-1 spine + Top-2/3 branches at the front while preserving topological `parent < child`.
        scratch.tree_tokens.clear();
        scratch.tree_pos.clear();
        scratch.tree_parent.clear();
        scratch.tree_first_child.clear();
        scratch.tree_next_sibling.clear();
        scratch.seq_node_ids.clear();
        scratch.seq_node_offsets.clear();
        scratch.seq_node_offsets.resize(n, (0, 0));

        let mut root_head = usize::MAX;
        let order_len = scratch.cand_order.len();
        for oi in 0..order_len {
            let idx = scratch.cand_order[oi];
            let poff = scratch.prep_off[idx];
            let needed_states = scratch.prep_len[idx] - 1;
            let off = scratch.seq_node_ids.len();
            let mut parent = usize::MAX;
            for p in 0..needed_states {
                let tok = scratch.prep_tokens[poff + p];
                let mut child = if parent == usize::MAX { root_head } else { scratch.tree_first_child[parent] };
                let mut found = usize::MAX;
                while child != usize::MAX {
                    if scratch.tree_tokens[child] == tok {
                        found = child;
                        break;
                    }
                    child = scratch.tree_next_sibling[child];
                }
                let nid = if found != usize::MAX {
                    found
                } else {
                    let nid = scratch.tree_tokens.len();
                    scratch.tree_tokens.push(tok);
                    scratch.tree_pos.push(p);
                    scratch.tree_parent.push(parent);
                    scratch.tree_first_child.push(usize::MAX);
                    let old_head = if parent == usize::MAX {
                        let h = root_head;
                        root_head = nid;
                        h
                    } else {
                        let h = scratch.tree_first_child[parent];
                        scratch.tree_first_child[parent] = nid;
                        h
                    };
                    scratch.tree_next_sibling.push(old_head);
                    nid
                };
                scratch.seq_node_ids.push(nid);
                parent = nid;
            }
            scratch.seq_node_offsets[idx] = (off, needed_states);
        }

        let m_nodes = scratch.tree_tokens.len();
        let (reuse_nodes, mut pinned) = scratch.match_cached_tree();
        let delta_m = m_nodes - reuse_nodes;
        scratch.last_m_nodes = m_nodes;
        scratch.last_reuse_nodes = reuse_nodes;
        scratch.last_delta_m = delta_m;

        let mut lease = self.try_acquire_matmul_lease(delta_m);

        let two_stage_async = cancel.is_some() && delta_m > ASYNC_SLAB_SPLIT_MIN_DELTA;
        let single_guard = if two_stage_async {
            // Slab 0: Top-1 + Top-2 uncached prefix clamped to [16, 28], stopping before the
            // first node that cannot reserve a KV slot so `0..slab0_end` all hold `Some(slot)`.
            let top12_uncached = scratch.cand_order.iter().take(2).fold(0usize, |acc, &idx| {
                let (off, len) = scratch.seq_node_offsets[idx];
                let max_nid = scratch.seq_node_ids[off..off + len]
                    .iter()
                    .copied()
                    .filter(|&nid| nid >= reuse_nodes)
                    .max();
                match max_nid {
                    Some(m) => acc.max(m + 1 - reuse_nodes),
                    None => acc,
                }
            });
            let slab0_target = top12_uncached
                .clamp(ASYNC_SLAB0_MIN, ASYNC_SLAB0_MAX)
                .min(delta_m);
            let slab0_end = {
                let guard0 = SlabReservationGuard::reserve_range(
                    scratch,
                    reuse_nodes,
                    reuse_nodes + slab0_target,
                    &mut pinned,
                    self,
                    true,
                );
                let end = guard0.reserved_end();
                if end > reuse_nodes {
                    self.forward_prefix_tree_with_lease(end, reuse_nodes, 0, guard0.scratch, lease.as_ref(), cancel)?;
                }
                guard0.commit();
                end
            };
            if slab0_end < m_nodes {
                let slab1_m = m_nodes - slab0_end;
                if !self.matmul_would_use_team(slab1_m) {
                    lease = None;
                }
                let guard1 = SlabReservationGuard::reserve_range(
                    scratch,
                    slab0_end,
                    m_nodes,
                    &mut pinned,
                    self,
                    false,
                );
                self.forward_prefix_tree_with_lease(m_nodes, slab0_end, 0, guard1.scratch, lease.as_ref(), cancel)?;
                guard1.commit();
            }
            SlabReservationGuard::noop(scratch)
        } else {
            let guard = SlabReservationGuard::reserve_range(
                scratch,
                reuse_nodes,
                m_nodes,
                &mut pinned,
                self,
                false,
            );
            self.forward_prefix_tree_with_lease(m_nodes, reuse_nodes, 0, guard.scratch, lease.as_ref(), cancel)?;
            guard
        };

        if use_exact_z {
            single_guard.scratch.scored_nids.clear();
            grow(&mut single_guard.scratch.scored_nid_mark, m_nodes, 0);
            single_guard.scratch.scored_nid_mark[..m_nodes].fill(0);
            for oi in 0..order_len {
                let idx = single_guard.scratch.cand_order[oi];
                let score_start = single_guard.scratch.prep_ctx_len[idx] - 1;
                let (node_off, needed_states) = single_guard.scratch.seq_node_offsets[idx];
                for p in score_start..needed_states {
                    let nid = single_guard.scratch.seq_node_ids[node_off + p];
                    let cached_z = single_guard.scratch.tree_slots[nid]
                        .map_or(f32::NAN, |slot| single_guard.scratch.kv_trie.nodes[slot].exact_z);
                    if cached_z.is_finite() {
                        single_guard.scratch.tree_log_z[nid] = cached_z;
                        single_guard.scratch.scored_nid_mark[nid] = 1;
                    } else if single_guard.scratch.scored_nid_mark[nid] == 0 {
                        single_guard.scratch.scored_nid_mark[nid] = 1;
                        single_guard.scratch.scored_nids.push(nid);
                    }
                }
            }
            let m_scored = single_guard.scratch.scored_nids.len();
            if !self.exact_z_would_use_team(m_scored) {
                lease = None;
            } else if lease.is_none() {
                lease = self.try_acquire_exact_z_lease(m_scored);
            }
            self.compute_batched_exact_log_z_with_lease(single_guard.scratch, lease.as_ref(), cancel)?;
            drop(lease);
            for &nid in &single_guard.scratch.scored_nids {
                if !single_guard.scratch.tree_log_z[nid].is_finite() {
                    return None;
                }
            }
        } else {
            drop(lease);
        }

        let d_model = self.d_model;
        for oi in 0..order_len {
            if cancel.is_some_and(|c| c.is_cancelled()) {
                return None;
            }
            let idx = single_guard.scratch.cand_order[oi];
            let poff = single_guard.scratch.prep_off[idx];
            let score_start = single_guard.scratch.prep_ctx_len[idx] - 1;
            let (node_off, needed_states) = single_guard.scratch.seq_node_offsets[idx];
            let (mut cand_ll, mut eos_lp) = (0.0f64, 0.0f64);
            let cand_prot: &[ProtectedContRange] = if self.is_bpe() {
                protected_ranges
                    .and_then(|all| all.get(idx))
                    .map_or(&[], Vec::as_slice)
            } else {
                &[]
            };
            if cand_prot.is_empty() {
                for p in score_start..needed_states {
                    let nid = single_guard.scratch.seq_node_ids[node_off + p];
                    let next_tok = single_guard.scratch.prep_tokens[poff + p + 1];
                    let h_final = &single_guard.scratch.tree_hf[nid * d_model..(nid + 1) * d_model];
                    let lp = self.step_ln_prob_with_cached_z(
                        h_final,
                        next_tok,
                        &mut single_guard.scratch.tree_log_z[nid],
                        use_exact_z,
                    );
                    if !lp.is_finite() {
                        return None;
                    }
                    let is_eos_step = include_eos && p + 1 == needed_states;
                    cand_ll += if scale_bos_first && p == score_start && !is_eos_step {
                        let eff_scale = if self.format_version == 3 {
                            let first_tok = usize::from(next_tok);
                            let first_chars = f64::from(self.tok_char_counts.get(first_tok).copied().unwrap_or(1).max(1));
                            1.0 - (1.0 - bos_scale) / first_chars
                        } else {
                            bos_scale
                        };
                        lp * eff_scale
                    } else {
                        lp
                    };
                    if is_eos_step {
                        eos_lp = lp;
                    }
                }
            } else {
                normalize_bpe_text(candidates[idx].as_ref(), &mut single_guard.scratch.norm_buf);
                let mut byte_pos = single_guard.scratch.prep_cand_byte_start[idx];
                let mut r_idx = 0usize;
                let mut r_active = false;
                let mut r_sum_lp = 0.0f64;
                let mut r_covered_chars = 0.0f64;
                let flush_range = |r_active: &mut bool,
                                   r_sum_lp: &mut f64,
                                   r_covered_chars: &mut f64,
                                   cand_ll: &mut f64| {
                    if *r_active && *r_covered_chars > 0.0 {
                        let floor = -BPE_CONT_NLL_FLOOR_PER_CHAR * (*r_covered_chars);
                        *cand_ll += (*r_sum_lp).max(floor);
                    }
                    *r_active = false;
                    *r_sum_lp = 0.0;
                    *r_covered_chars = 0.0;
                };
                for p in score_start..needed_states {
                    let nid = single_guard.scratch.seq_node_ids[node_off + p];
                    let next_tok = single_guard.scratch.prep_tokens[poff + p + 1];
                    let h_final = &single_guard.scratch.tree_hf[nid * d_model..(nid + 1) * d_model];
                    let lp = self.step_ln_prob_with_cached_z(
                        h_final,
                        next_tok,
                        &mut single_guard.scratch.tree_log_z[nid],
                        use_exact_z,
                    );
                    if !lp.is_finite() {
                        return None;
                    }
                    let is_eos_step = include_eos && p + 1 == needed_states;
                    if is_eos_step {
                        if r_active && r_idx < cand_prot.len() {
                            flush_range(
                                &mut r_active,
                                &mut r_sum_lp,
                                &mut r_covered_chars,
                                &mut cand_ll,
                            );
                        }
                        cand_ll += lp;
                        eos_lp = lp;
                        continue;
                    }
                    let tok_len = self.tok_byte_len(next_tok);
                    let tok_b0 = byte_pos;
                    let tok_b1 = byte_pos + tok_len;
                    byte_pos = tok_b1;
                    while r_idx < cand_prot.len() && cand_prot[r_idx].byte_end <= tok_b0 {
                        if r_active {
                            flush_range(
                                &mut r_active,
                                &mut r_sum_lp,
                                &mut r_covered_chars,
                                &mut cand_ll,
                            );
                        }
                        r_idx += 1;
                    }
                    // Strictly inside `[cont_byte_start, byte_end]`: tokens crossing left OR right
                    // boundary are NEVER floored.
                    let strictly_inside = r_idx < cand_prot.len()
                        && tok_len > 0
                        && tok_b0 >= cand_prot[r_idx].cont_byte_start
                        && tok_b1 <= cand_prot[r_idx].byte_end;
                    if strictly_inside {
                        r_active = true;
                        r_sum_lp += lp;
                        r_covered_chars += covered_utf8_chars_in_byte_range(
                            &single_guard.scratch.norm_buf,
                            tok_b0,
                            tok_b1,
                        );
                    } else {
                        if r_active && r_idx < cand_prot.len() {
                            flush_range(
                                &mut r_active,
                                &mut r_sum_lp,
                                &mut r_covered_chars,
                                &mut cand_ll,
                            );
                            while r_idx < cand_prot.len() && cand_prot[r_idx].byte_end <= tok_b1 {
                                r_idx += 1;
                            }
                        }
                        cand_ll += if scale_bos_first && p == score_start {
                            let eff_scale = if self.format_version == 3 {
                                let first_tok = usize::from(next_tok);
                                let first_chars = f64::from(
                                    self.tok_char_counts.get(first_tok).copied().unwrap_or(1).max(1),
                                );
                                1.0 - (1.0 - bos_scale) / first_chars
                            } else {
                                bos_scale
                            };
                            lp * eff_scale
                        } else {
                            lp
                        };
                    }
                }
                if r_active && r_idx < cand_prot.len() {
                    flush_range(
                        &mut r_active,
                        &mut r_sum_lp,
                        &mut r_covered_chars,
                        &mut cand_ll,
                    );
                }
            }
            results[idx] = (cand_ll, eos_lp);
        }
        // Commit newly computed KV-trie nodes (single-batch path) and exact_z caches only after
        // all layers, Exact-Z denominators, and candidate logits are confirmed finite.
        single_guard.commit();
        if use_exact_z {
            for &nid in &scratch.scored_nids {
                if let Some(slot) = scratch.tree_slots[nid] {
                    scratch.kv_trie.nodes[slot].exact_z = scratch.tree_log_z[nid];
                }
            }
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

    pub(super) fn push_align16(buf: &mut Vec<u8>) {
        while !buf.len().is_multiple_of(16) {
            buf.push(0);
        }
    }

    /// Quantize a row-major f32 matrix `(rows, cols)` (`cols % 128 == 0`) into `TGRNN03`
    /// `Tile4x128` binary layout (`272 B` tiles, half-group unit-stride two's-complement `s4`).
    pub(super) fn push_tile4x128_from_f32(buf: &mut Vec<u8>, mat: &[f32], rows: usize, cols: usize) {
        assert!(cols >= 128 && cols.is_multiple_of(128));
        assert_eq!(mat.len(), rows * cols);
        push_align16(buf);
        let groups_per_row = cols / 128;
        let row_blocks = ((rows + 3) & !3) / 4;
        for rb in 0..row_blocks {
            for g in 0..groups_per_row {
                let mut tile = [0u8; TILE_4X128_BYTES];
                for lane in 0..4 {
                    let r = rb * 4 + lane;
                    if r >= rows {
                        continue;
                    }
                    let src = &mat[r * cols + g * 128..r * cols + (g + 1) * 128];
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    for &v in src {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                    let scale = if max_v > min_v { (max_v - min_v) / 15.0 } else { 0.0 };
                    let zb = min_v + 8.0 * scale;
                    let s_h = f32_to_f16(scale);
                    let zb_h = f32_to_f16(zb);
                    let s_f = f16_to_f32(s_h);
                    let zb_f = f16_to_f32(zb_h);
                    tile[lane * 2..lane * 2 + 2].copy_from_slice(&s_h.to_le_bytes());
                    tile[8 + lane * 2..8 + lane * 2 + 2].copy_from_slice(&zb_h.to_le_bytes());
                    let inv = if s_f > 0.0 { s_f.recip() } else { 0.0 };
                    let dst = &mut tile[16 + lane * 64..16 + (lane + 1) * 64];
                    for p in 0..64 {
                        let q_lo = ((src[p] - zb_f) * inv).round().clamp(-8.0, 7.0) as i8;
                        let q_hi = ((src[p + 64] - zb_f) * inv).round().clamp(-8.0, 7.0) as i8;
                        dst[p] = (((q_hi as u8) & 0x0F) << 4) | ((q_lo as u8) & 0x0F);
                    }
                }
                buf.extend_from_slice(&tile);
            }
        }
    }

    /// Build a deterministic untied `TGRNN03` (`1L`, `d=128`, `Exact-Z`, `WHT-128`) whose layer weights
    /// are zero (so `h_final = [1.0; 128]`), giving exact controlled logits `128.0 * row_val` per token.
    pub(crate) fn build_deterministic_tgrnn03(
        regimes: [NeuralFusionParams; 4],
        bos_char_scale_3g: f32,
        bos_char_scale_5g: f32,
        extra_tokens: &[&[u8]],
        merges: &[(u16, u16, u16)],
        lm_head_row_vals: &[(usize, f32)],
    ) -> Vec<u8> {
        let (d_model, n_layers, n_heads, n_kv_heads, head_dim, d_ff) = (128usize, 1usize, 2usize, 1usize, 64usize, 128usize);
        let (bos_id, eos_id, vocab_size) = (256u16, 257u16, 258 + extra_tokens.len());
        let mut buf = vec![0u8; HEADER_SIZE];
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

        let (merges_offset, merges_bytes, merges_count) = if merges.is_empty() {
            (0u64, 0u64, 0u32)
        } else {
            push_align4(&mut buf);
            let off = buf.len() as u64;
            for &(l, r, m) in merges {
                buf.extend_from_slice(&l.to_le_bytes());
                buf.extend_from_slice(&r.to_le_bytes());
                buf.extend_from_slice(&m.to_le_bytes());
            }
            (off, (buf.len() as u64) - off, merges.len() as u32)
        };

        let push_const_rows_tile4x128 = |b: &mut Vec<u8>, rows: usize, cols: usize, row_vals: &[f32]| {
            push_align16(b);
            let groups = cols / 128;
            let rblocks = rows.div_ceil(4);
            for rb in 0..rblocks {
                for _ in 0..groups {
                    let mut tile = [0u8; TILE_4X128_BYTES];
                    for lane in 0..4 {
                        let r = rb * 4 + lane;
                        let val = row_vals.get(r).copied().unwrap_or(0.0);
                        tile[8 + lane * 2..8 + lane * 2 + 2].copy_from_slice(&f32_to_f16(val).to_le_bytes());
                    }
                    b.extend_from_slice(&tile);
                }
            }
        };

        push_align16(&mut buf);
        let weights_offset = buf.len() as u64;
        push_const_rows_tile4x128(&mut buf, vocab_size, d_model, &vec![0.5f32; vocab_size]);
        for _ in 0..n_layers {
            push_f32_vec(&mut buf, &vec![1.0; d_model]);
            push_f32_vec(&mut buf, &vec![1.0; d_model]);
            push_f32_vec(&mut buf, &vec![1.0; head_dim]);
            push_f32_vec(&mut buf, &vec![1.0; head_dim]);
            let (q_dim, kv_dim) = (n_heads * head_dim, n_kv_heads * head_dim);
            for (r, c) in [
                (q_dim, d_model), (kv_dim, d_model), (kv_dim, d_model), (d_model, q_dim),
                (d_ff, d_model), (d_ff, d_model), (d_model, d_ff),
            ] {
                push_const_rows_tile4x128(&mut buf, r, c, &[]);
            }
        }
        push_f32_vec(&mut buf, &vec![1.0; d_model]);
        let mut head_vals = vec![0.0f32; vocab_size];
        for &(row, val) in lm_head_row_vals {
            if row < vocab_size { head_vals[row] = val; }
        }
        push_const_rows_tile4x128(&mut buf, vocab_size, d_model, &head_vals);
        let weights_bytes = (buf.len() as u64) - weights_offset;

        let [r3s, r32, r5s, r52] = regimes;
        let arch_flags = FLAG_BPE_TOKENIZER | FLAG_QK_NORM | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;
        let cfg = SyntheticConfig {
            d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len: 64, top_k_rerank: 12,
            alpha_3g: r3s.alpha, eos_w_3g: r3s.eos_w, gate_tau_3g: r3s.gate_tau,
            alpha_5g: r5s.alpha, eos_w_5g: r5s.eos_w, gate_tau_5g: r5s.gate_tau,
            alpha_5g_2code: r52.alpha, eos_w_5g_2code: r52.eos_w, gate_tau_5g_2code: r52.gate_tau,
        };
        fill_common_header(
            &mut buf, MAGIC_V3, VERSION_V3, vocab_size, &cfg, 1_000_000.0, 1e-6,
            vocab_offset, vocab_bytes, weights_offset, weights_bytes,
        );
        for (off, val) in [
            (132, r3s.lambda_s1), (136, r3s.char_gamma), (140, r3s.backoff_gate_boost),
            (144, r5s.lambda_s1), (148, r5s.char_gamma), (152, r5s.backoff_gate_boost),
            (156, r52.lambda_s1), (160, r52.char_gamma), (164, r52.backoff_gate_boost),
            (200, bos_char_scale_3g),
            (204, r32.alpha), (208, r32.eos_w), (212, r32.gate_tau),
            (216, r32.lambda_s1), (220, r32.char_gamma), (224, r32.backoff_gate_boost),
            (228, bos_char_scale_5g),
        ] {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        buf[168..172].copy_from_slice(&(head_dim as u32).to_le_bytes());
        buf[172..176].copy_from_slice(&arch_flags.to_le_bytes());
        buf[176..184].copy_from_slice(&merges_offset.to_le_bytes());
        buf[184..192].copy_from_slice(&merges_bytes.to_le_bytes());
        buf[192..196].copy_from_slice(&merges_count.to_le_bytes());
        buf[196..198].copy_from_slice(&bos_id.to_le_bytes());
        buf[198..200].copy_from_slice(&eos_id.to_le_bytes());
        buf
    }

    pub(super) fn gen_f32_mat(seed: &mut u64, rows: usize, cols: usize, mag: f32) -> Vec<f32> {
        (0..rows * cols)
            .map(|_| ((((next_lcg(seed) >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0) * mag)
            .collect()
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
        let emb_int4 = (arch_flags & FLAG_EMB_INT4_G64) != 0;
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let no_lm_bias = (arch_flags & FLAG_NO_LM_BIAS) != 0;

        if emb_int4 {
            push_i4_mat(buf, &mut seed, vocab_size, d_model, 0.02);
        } else {
            push_i8_mat(buf, &mut seed, vocab_size, d_model, 0.02, zero_body);
        }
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
            if emb_int4 {
                push_i4_mat(buf, &mut seed, vocab_size, d_model, 0.02);
            } else {
                push_i8_mat(buf, &mut seed, vocab_size, d_model, 0.02, zero_body);
            }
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
                w.iter().zip(x.iter()).map(|(&b, &xv)| (b as i8 as f32) * q8.scales.get(data, r) * xv).sum()
            }
            QLinear::Int4G64(q4) => {
                let w_all = &data[q4.w_off..q4.w_off + q4.w_len];
                let row_bytes = q4.cols / 2;
                let mut sum = 0.0f32;
                for g in 0..q4.n_groups {
                    let (s, m) = (q4.scales.get(data, r * q4.n_groups + g), q4.mins.get(data, r * q4.n_groups + g));
                    for j in 0..32 {
                        let b = w_all[r * row_bytes + g * 32 + j];
                        sum += (m + s * ((b & 0x0F) as f32)) * x[g * 64 + 2 * j]
                            + (m + s * ((b >> 4) as f32)) * x[g * 64 + 2 * j + 1];
                    }
                }
                sum
            }
            QLinear::Tile4x128(qt) => {
                let mut row_f32 = vec![0.0f32; qt.cols];
                dequant_tile4x128_row_to_f32(data, qt, r, &mut row_f32);
                row_f32.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum()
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
        let v0 = f16_to_f32(f32_to_f16(-inv_rms0));
        let x1 = [1.0 + 0.5 * v0, 0.0, -1.0 + 0.5 * v0, 0.0];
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
        bad_flags[172..176].copy_from_slice(&(all_flags | (1u32 << 7)).to_le_bytes());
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
                QLinear::Tile4x128(qt) => (qt.rows, qt.cols),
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
    #[test]
    fn test_multibranch_kv_trie_eviction_modes_and_model_identity() {
        let cfg = SyntheticConfig { d_model: 64, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 128, ..SyntheticConfig::default() };
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg, &['我', '们', '在', '上', '写', '个'], &[], false)).unwrap();
        let mut warm = NeuralScratch::new();
        for exact in [true, false, true] {
            for candidates in [vec!["我们在", "我在上", "个上"], vec!["个上写", "我们在写", "我在上写"], vec!["我在", "个上", "我们在"]] {
                let got = nn.score_candidates_shared_prefix_with_mode("", &candidates, None, true, exact, false, &mut warm, None).unwrap();
                let fresh = nn.score_candidates_shared_prefix_with_mode("", &candidates, None, true, exact, false, &mut NeuralScratch::new(), None).unwrap();
                for (a, b) in got.iter().zip(fresh) {
                    assert!((a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4);
                }
                if exact {
                    nn.score_candidates_shared_prefix_exact_z("", &candidates, true, &mut warm);
                    assert!(warm.scored_nids.is_empty(), "all branches must retain Exact-Z");
                }
            }
        }
        for i in 0..100 {
            let history: String = (0..7).map(|bit| if i & (1 << bit) == 0 { '我' } else { '个' }).collect();
            let candidates = ["们在上写", "个上在写"];
            let got = nn.score_candidates_shared_prefix_exact_z(&history, &candidates, true, &mut warm);
            let fresh = nn.score_candidates_shared_prefix_exact_z(&history, &candidates, true, &mut NeuralScratch::new());
            for (a, b) in got.iter().zip(fresh) {
                assert!((a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4);
            }
        }
        assert_eq!(warm.kv_trie.nodes.len(), MAX_KV_CACHE_NODES);
        let other = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg, &['我', '们', '在', '上', '写', '个'], &[(6, 1.0)], false)).unwrap();
        let cands = ["我在上写", "个上"];
        let got = other.score_candidates_shared_prefix_exact_z("", &cands, true, &mut warm);
        let fresh = other.score_candidates_shared_prefix_exact_z("", &cands, true, &mut NeuralScratch::new());
        assert_eq!(got, fresh);
        assert_eq!(warm.kv_model_fp.0, other.model_id);
    }

    #[test]
    fn test_integer_gemm_error_bound_and_overflow_extremes() {
        assert_eq!(dot_i8_i16(&[128; 1024], &[-16383; 1024]), 128 * 16383 * 1024);
        assert_eq!(dot_u4_i16(&[255; 32], &[32767; 64]), 15 * 32767 * 64);
        let cfg = SyntheticConfig { d_model: 512, n_layers: 1, n_heads: 8, n_kv_heads: 4, d_ff: 1536, ..SyntheticConfig::default() };
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg, &['我'], &[], false)).unwrap();
        for matrix in [&nn.layers[0].w_q, &nn.layers[0].w_down] {
            let QLinear::Int8(q) = matrix else { unreachable!() };
            let x: Vec<_> = (0..q.cols).map(|i| (i as f32 * 0.31).sin()).collect();
            let mut quant = QuantizedActivations::default();
            quant.prepare(1, q.cols, 1024, 16383.0, false, |_| &x, None).unwrap();
            for r in 0..q.rows {
                let got = quantized_i8_dot(nn.data.as_slice(), q, r, 0, &quant);
                let reference = ref_qlinear_row_dot(nn.data.as_slice(), matrix, r, &x);
                let w = &nn.data.as_slice()[q.w_off + r * q.cols..q.w_off + (r + 1) * q.cols];
                let bound: f32 = w.chunks(1024).enumerate().map(|(g, w)| {
                    w.iter().map(|&w| f32::from(w as i8).abs()).sum::<f32>() * quant.scales[g] * 0.501 * q.scales.get(nn.data.as_slice(), r)
                }).sum();
                assert!((got - reference).abs() <= bound + 1e-5);
            }
        }
        let candidates = ["我我我", "我我", "我我我我"];
        let mut warm = NeuralScratch::new();
        for _ in 0..3 {
            let got = nn.score_candidates_shared_prefix_exact_z("", &candidates, true, &mut warm);
            let fresh = nn.score_candidates_shared_prefix_exact_z("", &candidates, true, &mut NeuralScratch::new());
            for (a, b) in got.iter().zip(fresh) {
                assert!((a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn test_integer_and_integral_fma_panels_bit_exact() {
        let flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS;
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 1, 2, 1, 32, 128, flags, 0.0, &[], &[])).unwrap();
        let q = &nn.layers[0].w_down;
        let QLinear::Int4G64(q4) = q else { unreachable!() };
        for accumulate in [false, true] {
            let m = 17;
            let x: Vec<_> = (0..m * q4.cols).map(|i| ((i * 17 % 53) as f32 - 26.0) * 0.19).collect();
            let mut batch = vec![0.5; m * q4.rows];
            let (mut p16, mut p8, mut p4, mut w) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            qlinear_matmul_batch(nn.data.as_slice(), q, &x, m, &mut batch, accumulate, &mut p16, &mut p8, &mut p4, &mut w);
            for mi in 0..m {
                let mut single = vec![0.5; q4.rows];
                qlinear_matmul_batch(nn.data.as_slice(), q, &x[mi * q4.cols..(mi + 1) * q4.cols], 1, &mut single, accumulate, &mut p16, &mut p8, &mut p4, &mut w);
                for (a, b) in batch[mi * q4.rows..(mi + 1) * q4.rows].iter().zip(single) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn test_bpe_heap_matches_rank_index_scan() {
        let extras: [&[u8]; 5] = [b"aa", b"aaa", b"ab", b"aab", b"ba"];
        let merges = [(97, 97, 258), (258, 97, 259), (97, 98, 260), (258, 98, 261), (98, 97, 262)];
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64,
            FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS, 0.0, &extras, &merges)).unwrap();
        for i in 0..80 {
            let text: String = (0..32 + i).map(|j| if (j * 13 + i) % 7 < 4 { 'a' } else { 'b' }).collect();
            let mut got = vec![7];
            nn.tokenize_text(&text, &mut got);
            let mut expected = vec![7];
            expected.extend(text.bytes().map(u16::from));
            loop {
                let best = (1..expected.len() - 1).filter_map(|i| {
                    nn.find_merge((u32::from(expected[i]) << 16) | u32::from(expected[i + 1])).map(|(r, m)| (r, i, m))
                }).min();
                let Some((_, i, m)) = best else { break };
                expected[i] = m;
                expected.remove(i + 1);
            }
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn test_f32_to_f16_finite_saturation_and_special_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f16_to_f32(f32_to_f16(0.0)).to_bits(), 0.0f32.to_bits());
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(f32_to_f16(-0.0)).to_bits(), (-0.0f32).to_bits());

        // Subnormals and underflow boundary
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
        assert_eq!(f16_to_f32(0x0001), min_sub);
        assert_eq!(f32_to_f16(-min_sub), 0x8001);
        assert_eq!(f16_to_f32(0x8001), -min_sub);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000); // half-way tie rounds to even (0)
        let mid_sub = 2.0f32.powi(-15);
        assert_eq!(f32_to_f16(mid_sub), 0x0200);
        assert_eq!(f16_to_f32(0x0200), mid_sub);

        // Exact f16::MAX (65504.0) and finite overflow saturation (never ±Inf!)
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f32_to_f16(-65504.0), 0xfbff);
        assert_eq!(f16_to_f32(0xfbff), -65504.0);

        for &big in &[65520.0f32, 65536.0, 1e6, f32::MAX] {
            let pos_h = f32_to_f16(big);
            let neg_h = f32_to_f16(-big);
            assert_eq!(pos_h, 0x7bff, "expected +65504 saturation for {big}, got {pos_h:#06x}");
            assert_eq!(neg_h, 0xfbff, "expected -65504 saturation for -{big}, got {neg_h:#06x}");
            assert_eq!(f16_to_f32(pos_h), 65504.0);
            assert_eq!(f16_to_f32(neg_h), -65504.0);
        }

        // True ±Inf and NaN preserve IEEE 754 semantics
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        let nan_h = f32_to_f16(f32::NAN);
        assert_eq!(nan_h & 0x7fff, 0x7e00);
        assert!(f16_to_f32(nan_h).is_nan());
    }

    #[test]
    fn test_mapped_snlm_b_z_and_non_finite_scale_guards() {
        let base = build_synthetic_tgrnn02(
            512, 1, 8, 4, 64, 512,
            FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_LAYER_INT4_G64 | FLAG_NO_LM_BIAS,
            0.0, &["我".as_bytes()], &[],
        );
        let pid = std::process::id();
        let bad_bz_path = std::env::temp_dir().join(format!("tiger_test_bad_bz_{pid}.tgrnn"));
        let mut bad_bz = base.clone();
        let bz_off = (rd_u64(&bad_bz, 104) + rd_u64(&bad_bz, 112) - 4) as usize;
        bad_bz[bz_off..bz_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&bad_bz_path, &bad_bz).unwrap();
        let res = TinyTransformerLm::load(&bad_bz_path);
        let _ = std::fs::remove_file(&bad_bz_path);
        assert!(res.is_err(), "mapped load must reject non-finite snlm_b_z");

        let bad_scale_path = std::env::temp_dir().join(format!("tiger_test_bad_scale_{pid}.tgrnn"));
        let mut bad_scale = base;
        let weights_off = rd_u64(&bad_scale, 104) as usize;
        // Corrupt all tok_emb row scales in the mapped file so demand-paged activations go non-finite.
        let vocab_size = rd_u32(&bad_scale, 24) as usize;
        for r in 0..vocab_size {
            let off = weights_off + r * 4;
            bad_scale[off..off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        std::fs::write(&bad_scale_path, &bad_scale).unwrap();
        let nn = TinyTransformerLm::load(&bad_scale_path).unwrap();
        assert!(nn.is_mmap());
        let mut sc = NeuralScratch::new();
        assert!(nn.score_candidates_shared_prefix_cancellable("", &["我"], true, &mut sc, None).is_none());
        assert!(sc.kv_trie.nodes.iter().all(|n| !n.valid));
        drop(nn);
        let _ = std::fs::remove_file(&bad_scale_path);
    }

    #[test]
    fn test_owned_weight_table_nan_rejected() {
        let mut data = build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我'], &[], false);
        let weights = rd_u64(&data, 104) as usize;
        data[weights..weights + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(data).is_err());
    }

    #[test]
    fn test_ieee_f16_roundtrip_and_scratch_trim() {
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1f;
            let mant = bits & 0x03ff;
            let f = f16_to_f32(bits);
            if exp == 31 && mant != 0 {
                assert!(f.is_nan());
                assert_eq!(f32_to_f16(f) & 0x7c00, 0x7c00);
                assert_ne!(f32_to_f16(f) & 0x03ff, 0);
            } else {
                assert_eq!(f32_to_f16(f), bits, "failed exact f16 roundtrip for {bits:#06x} ({f})");
            }
        }
        let cfg = SyntheticConfig { d_model: 64, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 128, ..SyntheticConfig::default() };
        let nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg, &['我', '们', '今', '天'], &[], false)).unwrap();
        let mut sc = NeuralScratch::new();
        let _ = nn.score_candidates_shared_prefix_exact_z("", &["我们今天", "我们今"], true, &mut sc);
        assert!(!sc.kv_trie.nodes.is_empty());
        sc.trim_transient();
        assert!(!sc.kv_trie.nodes.is_empty());
        sc.clear_and_shrink();
        assert_eq!(sc.kv_trie.nodes.capacity(), 0);
        assert_eq!(sc.kv_trie.k_arena.capacity(), 0);
    }

    #[test]
    fn test_4x4_i32_tiled_gemm_parity_non_mult4_rows_and_accumulate() {
        let mut buf = Vec::new();
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut mats: Vec<(&str, QLinear, usize, usize)> = Vec::new();
        for &(rows, cols) in &[(6usize, 64usize), (10, 128), (6, 512), (10, 1536)] {
            test_helpers::push_align4(&mut buf);
            let start = buf.len();
            test_helpers::push_i4_mat(&mut buf, &mut seed, rows, cols, 0.015);
            let mut pos = start;
            let q4 = read_qlinear_int4_g64(&buf, &mut pos, buf.len(), rows, cols, "test_i4").unwrap();
            mats.push(("Int4G64", QLinear::Int4G64(q4), rows, cols));
        }
        for &(rows, cols) in &[(6usize, 512usize), (10, 1024), (6, 1536)] {
            test_helpers::push_align4(&mut buf);
            let start = buf.len();
            test_helpers::push_i8_mat(&mut buf, &mut seed, rows, cols, 0.001, false);
            let mut pos = start;
            let q8 = read_qlinear_int8(&buf, &mut pos, buf.len(), rows, cols, "test_i8").unwrap();
            mats.push(("Int8", QLinear::Int8(q8), rows, cols));
        }

        let (mut p16, mut p8, mut p4, mut w_buf) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (label, q_mat, rows, cols) in &mats {
            let (rows, cols) = (*rows, *cols);
            for &m_nodes in &[1usize, 2, 3, 4, 5, 7, 15, 16, 19, 33] {
                let x_batch: Vec<f32> = (0..m_nodes * cols)
                    .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.015)
                    .collect();
                for accumulate in [false, true] {
                    let init_val = if accumulate { 1.25f32 } else { -99.0f32 };
                    let mut out_batch = vec![init_val; m_nodes * rows];
                    qlinear_matmul_batch(
                        &buf, q_mat, &x_batch, m_nodes, &mut out_batch, accumulate,
                        &mut p16, &mut p8, &mut p4, &mut w_buf,
                    );
                    let mut max_ref_diff = 0.0f32;
                    for m in 0..m_nodes {
                        let x_m = &x_batch[m * cols..(m + 1) * cols];
                        let mut single = vec![init_val; rows];
                        qlinear_matmul_batch(
                            &buf, q_mat, x_m, 1, &mut single, accumulate,
                            &mut p16, &mut p8, &mut p4, &mut w_buf,
                        );
                        for r in 0..rows {
                            let got = out_batch[m * rows + r];
                            assert_eq!(
                                got.to_bits(), single[r].to_bits(),
                                "{label} ({rows}x{cols}) m_nodes={m_nodes} acc={accumulate} (m={m}, r={r}) batch!=single"
                            );
                            let expected = ref_qlinear_row_dot(&buf, q_mat, r, x_m)
                                + if accumulate { init_val } else { 0.0 };
                            max_ref_diff = max_ref_diff.max((got - expected).abs());
                        }
                    }
                    assert!(
                        max_ref_diff < 1e-4,
                        "{label} ({rows}x{cols}) m_nodes={m_nodes} acc={accumulate} max_ref_diff={max_ref_diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_flag_emb_int4_g64_roundtrip_tied_untied_exact_z_and_corruption() {
        let extra_tokens: [&[u8]; 5] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261), (259, 261, 262)];
        // vocab_size = 258 + 5 = 263 (non-multiple-of-4 vocab rows to exercise tail loops!)
        let base_flags = FLAG_BPE_TOKENIZER | FLAG_QK_NORM | FLAG_LAYER_INT4_G64 | FLAG_EMB_INT4_G64;
        let cases = [
            ("tied_snlm_d64", 64usize, 2, 1, 32, 128, base_flags | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS),
            ("tied_exactz_d64", 64, 2, 1, 32, 128, base_flags | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS | FLAG_EXACT_LOG_Z),
            ("untied_snlm_d64", 64, 2, 1, 32, 128, base_flags),
            ("untied_exactz_d64", 64, 2, 1, 32, 128, base_flags | FLAG_EXACT_LOG_Z),
            ("tied_exactz_d512", 512, 8, 4, 64, 512, base_flags | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS | FLAG_EXACT_LOG_Z),
        ];

        let cands = ["我们", "我", "我们abc", "我abc", "abc我们", "xyz", "123", "我们123", "我123"];
        for (label, d_model, n_heads, n_kv_heads, hd, d_ff, flags) in cases {
            let bytes = build_synthetic_tgrnn02(d_model, 1, n_heads, n_kv_heads, hd, d_ff, flags, 0.0, &extra_tokens, &merges);
            let nn = TinyTransformerLm::from_bytes(bytes.clone()).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(matches!(nn.tok_emb, QLinear::Int4G64(_)), "{label}: tok_emb must be Int4G64");
            if (flags & FLAG_TIED_LM_HEAD) != 0 {
                assert!(nn.lm_head.is_none(), "{label}: tied lm_head must be None");
            } else {
                assert!(matches!(nn.lm_head, Some(QLinear::Int4G64(_))), "{label}: untied lm_head must be Int4G64");
            }
            assert_eq!(nn.exact_log_z(), (flags & FLAG_EXACT_LOG_Z) != 0);

            // Verify exact nibble dequantization convention (`min + scale * nibble`, even=lo, odd=hi) on tok_emb.
            if let QLinear::Int4G64(ref emb) = nn.tok_emb {
                let d = nn.data.as_slice();
                let mut got_row = vec![0.0f32; d_model];
                dequant_i4_g64_row_to_f32(d, emb, 262, &mut got_row);
                let row_off = emb.w_off + 262 * (d_model / 2);
                for g in 0..emb.n_groups {
                    let s = emb.scales.get(d, 262 * emb.n_groups + g);
                    let m = emb.mins.get(d, 262 * emb.n_groups + g);
                    for j in 0..32 {
                        let b = d[row_off + g * 32 + j];
                        let exp_even = m + s * f32::from(b & 0x0F);
                        let exp_odd = m + s * f32::from(b >> 4);
                        assert!((got_row[g * 64 + 2 * j] - exp_even).abs() < 1e-6);
                        assert!((got_row[g * 64 + 2 * j + 1] - exp_odd).abs() < 1e-6);
                    }
                }
            }

            // Verify raw_token_logit matches ref_qlinear_row_dot + lm_bias.
            let h0 = single_node_h_final(&nn, nn.bos_id());
            for tid in [0u16, 1, 65, 256, 257, 262] {
                let got_logit = nn.raw_token_logit(&h0, tid);
                let bias = if nn.lm_bias.is_empty() { 0.0 } else { nn.lm_bias.get(nn.data.as_slice(), usize::from(tid)) };
                let exp_logit = ref_qlinear_row_dot(nn.data.as_slice(), nn.lm_head_ref(), usize::from(tid), &h0) + bias;
                assert!((got_logit - exp_logit).abs() < 1e-4, "{label} tid={tid}: got={got_logit}, exp={exp_logit}");
            }

            // Verify Exact-Z probability normalization & batched Exact-Z parity against scalar compute_exact_log_z.
            let mut z_slot = f32::NAN;
            let prob_sum: f64 = (0..(nn.vocab_size as u16))
                .map(|tok| nn.step_ln_prob_with_cached_z(&h0, tok, &mut z_slot, true).exp())
                .sum();
            assert!((prob_sum - 1.0).abs() < 1e-4, "{label}: prob_sum={prob_sum}");

            let mut sc = NeuralScratch::new();
            let batch = nn.score_candidates_shared_prefix_cancellable("我们", &cands, true, &mut sc, None).unwrap();
            if nn.exact_log_z() {
                let max_z_diff = sc.scored_nids.iter().fold(0.0f32, |acc, &nid| {
                    let ref_z = nn.compute_exact_log_z(&sc.tree_hf[nid * d_model..(nid + 1) * d_model]);
                    acc.max((sc.tree_log_z[nid] - ref_z).abs())
                });
                let z_tol = if d_model >= 512 { 5e-4 } else { 1e-4 };
                assert!(max_z_diff < z_tol, "{label}: max_z_diff={max_z_diff} >= {z_tol}");
            }
            for (i, &cand) in cands.iter().enumerate() {
                let solo = score_one(&nn, "我们", cand, true);
                assert!(solo.0.is_finite() && solo.1.is_finite());
                assert!((batch[i].0 - solo.0).abs() < 1e-5 && (batch[i].1 - solo.1).abs() < 1e-5, "{label} cand={cand}");
            }

            // Verify truncated file rejected.
            let mut trunc = bytes;
            trunc.pop();
            assert!(TinyTransformerLm::from_bytes(trunc).is_err(), "{label}: truncated must fail");
        }

        // Corruption checks: NaN in tok_emb.scales, tok_emb.mins, and untied lm_head.scales / lm_head.mins.
        let untied_bytes = build_synthetic_tgrnn02(64, 1, 2, 1, 32, 128, base_flags, 0.0, &extra_tokens, &merges);
        let nn_ref = TinyTransformerLm::from_bytes(untied_bytes.clone()).unwrap();
        let (emb_scales_off, emb_mins_off) = match &nn_ref.tok_emb {
            QLinear::Int4G64(q) => (q.scales.off, q.mins.off),
            _ => unreachable!(),
        };
        let (head_scales_off, head_mins_off) = match nn_ref.lm_head.as_ref().unwrap() {
            QLinear::Int4G64(q) => (q.scales.off, q.mins.off),
            _ => unreachable!(),
        };
        for (tag, off) in [
            ("tok_emb.scales", emb_scales_off),
            ("tok_emb.mins", emb_mins_off),
            ("lm_head.scales", head_scales_off),
            ("lm_head.mins", head_mins_off),
        ] {
            let mut bad = untied_bytes.clone();
            bad[off..off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(bad).is_err(), "NaN in {tag} must be rejected");
        }

        // Non-multiple-of-64 d_model rejected under FLAG_EMB_INT4_G64.
        let mut bad_dim = untied_bytes;
        bad_dim[28..32].copy_from_slice(&80u32.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(bad_dim).is_err(), "d_model=80 must fail FLAG_EMB_INT4_G64");

        // TGRNN01 (v1) must reject FLAG_EMB_INT4_G64 in header offset 172.
        let mut v1_with_flag = build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我', '们'], &[], false);
        v1_with_flag[172..176].copy_from_slice(&FLAG_EMB_INT4_G64.to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(v1_with_flag).is_err(), "v1 must reject FLAG_EMB_INT4_G64");
    }

    #[test]
    fn test_fwht128_orthogonality_self_inverse_and_outlier_flattening() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let x: Vec<f32> = (0..384)
            .map(|_| ((((test_helpers::next_lcg(&mut seed) >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0) * 3.0)
            .collect();
        let mut y = x.clone();
        fwht128_in_place(&mut y);
        // L2 norm preserved on every 128-element block.
        for (xb, yb) in x.as_chunks::<128>().0.iter().zip(y.as_chunks::<128>().0) {
            let nx: f32 = xb.iter().map(|v| v * v).sum();
            let ny: f32 = yb.iter().map(|v| v * v).sum();
            assert!((nx - ny).abs() < 1e-3, "norm mismatch: {nx} vs {ny}");
        }
        // Involutory: fwht128(fwht128(x)) == x.
        fwht128_in_place(&mut y);
        let max_inv_err = x.iter().zip(y.iter()).fold(0.0f32, |a, (&u, &v)| a.max((u - v).abs()));
        assert!(max_inv_err < 1e-5, "self-inverse error {max_inv_err} >= 1e-5");

        // Matrix-vector invariance: (W @ H) @ (H @ x) == W @ x.
        let (rows, cols) = (17usize, 256usize);
        let w = test_helpers::gen_f32_mat(&mut seed, rows, cols, 0.5);
        let x2 = test_helpers::gen_f32_mat(&mut seed, 1, cols, 1.5);
        let mut w_rot = w.clone();
        for row in w_rot.chunks_exact_mut(cols) {
            fwht128_in_place(row);
        }
        let mut x2_rot = x2.clone();
        fwht128_in_place(&mut x2_rot);
        let mut max_mv_err = 0.0f32;
        for r in 0..rows {
            let ref_dot: f32 = w[r * cols..(r + 1) * cols].iter().zip(&x2).map(|(&a, &b)| a * b).sum();
            let rot_dot: f32 = w_rot[r * cols..(r + 1) * cols].iter().zip(&x2_rot).map(|(&a, &b)| a * b).sum();
            max_mv_err = max_mv_err.max((ref_dot - rot_dot).abs());
        }
        assert!(max_mv_err < 1e-4, "(W@H)@(H@x) != W@x: max_mv_err={max_mv_err}");

        // Outlier crest-factor flattening on a sparse 50x spike vector.
        let mut spike = vec![0.1f32; 128];
        spike[17] = 50.0;
        let crest = |v: &[f32]| -> f32 {
            let max_abs = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let rms = (v.iter().map(|&x| x * x).sum::<f32>() / (v.len() as f32)).sqrt();
            max_abs / rms
        };
        let before = crest(&spike);
        fwht128_in_place(&mut spike);
        let after = crest(&spike);
        assert!(before > 10.0 && after < 2.0, "expected spike crest flattening: before={before}, after={after}");
    }

    #[test]
    fn test_tile4x128_cross_kernel_gemm_parity_and_non_mult4_shapes() {
        let mut seed = 0x243F_6A88_85A3_08D3u64;
        for &(rows, cols) in &[(5usize, 128usize), (7, 256), (13, 384)] {
            let mat = test_helpers::gen_f32_mat(&mut seed, rows, cols, 0.25);
            let mut buf = Vec::new();
            test_helpers::push_tile4x128_from_f32(&mut buf, &mat, rows, cols);
            let mut pos = 0usize;
            let qt = read_qlinear_tile4x128(&buf, &mut pos, buf.len(), rows, cols, "parity").unwrap();
            assert_eq!(pos, buf.len());
            assert!(validate_tile4x128_f16(&buf, &qt));
            let q = QLinear::Tile4x128(qt.clone());
            let tiles = buf[qt.w_off..qt.w_off + qt.w_len].as_chunks::<TILE_4X128_BYTES>().0;

            for &m_nodes in &[1usize, 2, 3, 4, 5, 7, 16, 65, 128, 129] {
                let x_batch: Vec<f32> = (0..m_nodes * cols)
                    .map(|i| (((i * 37 + 13) % 103) as f32 - 51.0) * 0.025)
                    .collect();

                // Prepare both i8 and i16 quantized activations so we test all 3 arch kernels on every host.
                let mut q_i8 = QuantizedActivations::default();
                q_i8.prepare_tile4x128_i8(m_nodes, cols, |m| &x_batch[m * cols..(m + 1) * cols], None).unwrap();
                let mut q_i16 = QuantizedActivations::default();
                q_i16.prepare_tile4x128_i16(m_nodes, cols, |m| &x_batch[m * cols..(m + 1) * cols], None).unwrap();

                let run_kernel = |mode: u8| -> Vec<f32> {
                    let mut out = vec![0.0f32; m_nodes * rows];
                    for rb in 0..qt.row_blocks {
                        let r_base = rb * 4;
                        let valid_rows = (rows - r_base).min(4);
                        let rb_tiles = &tiles[rb * qt.groups_per_row..(rb + 1) * qt.groups_per_row];
                        let mut m_base = 0usize;
                        while m_base < m_nodes {
                            let m_len = (m_nodes - m_base).min(TILE_M_BLK);
                            let mut sums = [[0.0f32; TILE_M_BLK]; 4];
                            match mode {
                                0 => tile4x128_eval_block_i8_4x4(rb_tiles, &q_i8, m_nodes, m_base, m_len, &mut sums),
                                1 => tile4x128_eval_block_i16_4x2(rb_tiles, &q_i16, m_nodes, m_base, m_len, &mut sums),
                                _ => tile4x128_eval_block_i8_4x2(rb_tiles, &q_i8, m_nodes, m_base, m_len, &mut sums),
                            }
                            for c in 0..m_len {
                                for r in 0..valid_rows {
                                    out[(m_base + c) * rows + r_base + r] = sums[r][c];
                                }
                            }
                            m_base += m_len;
                        }
                    }
                    out
                };

                let out_arm = run_kernel(0);
                let out_x86 = run_kernel(1);
                let out_wasm = run_kernel(2);

                // Also verify qlinear_matmul_batch_cancellable (active host arch) for accumulate=false/true
                // and bit-exact batch vs single parity.
                let mut out_host = vec![1.25f32; m_nodes * rows];
                qlinear_matmul_batch_cancellable(
                    &buf, &q, &x_batch, m_nodes, &mut out_host, true,
                    &mut [], &mut [], &mut [], &mut [], &mut QuantizedActivations::default(), None,
                ).unwrap();

                let (mut max_arm_err, mut max_x86_err) = (0.0f32, 0.0f32);
                for m in 0..m_nodes {
                    let x_m = &x_batch[m * cols..(m + 1) * cols];
                    let mut single = vec![1.25f32; rows];
                    qlinear_matmul_batch_cancellable(
                        &buf, &q, x_m, 1, &mut single, true,
                        &mut [], &mut [], &mut [], &mut [], &mut QuantizedActivations::default(), None,
                    ).unwrap();
                    for (r, &single_r) in single.iter().enumerate().take(rows) {
                        let idx = m * rows + r;
                        assert_eq!(out_arm[idx].to_bits(), out_wasm[idx].to_bits(), "i8 4x4 vs i8 4x2 must be bit-exact");
                        assert_eq!(out_host[idx].to_bits(), single_r.to_bits(), "batch vs single must be bit-exact");
                        let ref_val = ref_qlinear_row_dot(&buf, &q, r, x_m);
                        let scalar_dot = dot_tile4x128_row_f32(&buf, &qt, r, x_m);
                        assert!((scalar_dot - ref_val).abs() < 1e-4, "dot_tile4x128_row_f32 mismatch");
                        max_arm_err = max_arm_err.max((out_arm[idx] - ref_val).abs());
                        max_x86_err = max_x86_err.max((out_x86[idx] - ref_val).abs());
                    }
                }
                assert!(max_arm_err < 3e-2, "({rows}x{cols}) m={m_nodes} i8 max_err={max_arm_err}");
                assert!(max_x86_err < 5e-4, "({rows}x{cols}) m={m_nodes} i16 max_err={max_x86_err}");
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_synthetic_tgrnn03(
        d_model: usize, n_layers: usize, n_heads: usize, n_kv_heads: usize, explicit_head_dim: usize,
        d_ff: usize, arch_flags: u32,
        regimes: [NeuralFusionParams; 4],
        bos_char_scale_3g: f32, bos_char_scale_5g: f32,
        extra_tokens: &[&[u8]], merges: &[(u16, u16, u16)],
        seed_init: u64,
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

        test_helpers::push_align16(&mut buf);
        let weights_offset = buf.len() as u64;
        let head_dim = if explicit_head_dim > 0 { explicit_head_dim } else { d_model / n_heads };
        let (q_dim, kv_dim) = (n_heads * head_dim, n_kv_heads * head_dim);
        let has_qk_norm = (arch_flags & FLAG_QK_NORM) != 0;
        let tied_lm_head = (arch_flags & FLAG_TIED_LM_HEAD) != 0;
        let use_wht = (arch_flags & FLAG_WHT128_WDOWN) != 0;

        let mut seed = seed_init;
        let emb_f32 = test_helpers::gen_f32_mat(&mut seed, vocab_size, d_model, 0.08);
        test_helpers::push_tile4x128_from_f32(&mut buf, &emb_f32, vocab_size, d_model);

        for _ in 0..n_layers {
            push_f32_vec(&mut buf, &vec![1.0; d_model]);
            push_f32_vec(&mut buf, &vec![1.0; d_model]);
            if has_qk_norm {
                let qnw: Vec<f32> = (0..head_dim).map(|i| 0.85 + 0.004 * (i as f32)).collect();
                let knw: Vec<f32> = (0..head_dim).map(|i| 1.05 - 0.003 * (i as f32)).collect();
                push_f32_vec(&mut buf, &qnw);
                push_f32_vec(&mut buf, &knw);
            }
            test_helpers::push_align16(&mut buf);
            for (r, c, fold_wht) in [
                (q_dim, d_model, false),
                (kv_dim, d_model, false),
                (kv_dim, d_model, false),
                (d_model, q_dim, false),
                (d_ff, d_model, false),
                (d_ff, d_model, false),
                (d_model, d_ff, use_wht),
            ] {
                let mut m = test_helpers::gen_f32_mat(&mut seed, r, c, 0.015);
                if fold_wht {
                    for row in m.chunks_exact_mut(c) {
                        fwht128_in_place(row);
                    }
                }
                test_helpers::push_tile4x128_from_f32(&mut buf, &m, r, c);
            }
        }
        push_f32_vec(&mut buf, &vec![1.0; d_model]);
        if !tied_lm_head {
            let head_f32 = test_helpers::gen_f32_mat(&mut seed, vocab_size, d_model, 0.08);
            test_helpers::push_tile4x128_from_f32(&mut buf, &head_f32, vocab_size, d_model);
        }
        let weights_bytes = (buf.len() as u64) - weights_offset;

        let [r3s, r32, r5s, r52] = regimes;
        let cfg = SyntheticConfig {
            d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len: 64, top_k_rerank: 12,
            alpha_3g: r3s.alpha, eos_w_3g: r3s.eos_w, gate_tau_3g: r3s.gate_tau,
            alpha_5g: r5s.alpha, eos_w_5g: r5s.eos_w, gate_tau_5g: r5s.gate_tau,
            alpha_5g_2code: r52.alpha, eos_w_5g_2code: r52.eos_w, gate_tau_5g_2code: r52.gate_tau,
        };
        fill_common_header(
            &mut buf, MAGIC_V3, VERSION_V3, vocab_size, &cfg, 1_000_000.0, 1e-6,
            vocab_offset, vocab_bytes, weights_offset, weights_bytes,
        );
        for (off, val) in [
            (132, r3s.lambda_s1), (136, r3s.char_gamma), (140, r3s.backoff_gate_boost),
            (144, r5s.lambda_s1), (148, r5s.char_gamma), (152, r5s.backoff_gate_boost),
            (156, r52.lambda_s1), (160, r52.char_gamma), (164, r52.backoff_gate_boost),
            (200, bos_char_scale_3g),
            (204, r32.alpha), (208, r32.eos_w), (212, r32.gate_tau),
            (216, r32.lambda_s1), (220, r32.char_gamma), (224, r32.backoff_gate_boost),
            (228, bos_char_scale_5g),
        ] {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        buf[168..172].copy_from_slice(&(explicit_head_dim as u32).to_le_bytes());
        buf[172..176].copy_from_slice(&arch_flags.to_le_bytes());
        buf[176..184].copy_from_slice(&merges_offset.to_le_bytes());
        buf[184..192].copy_from_slice(&merges_bytes.to_le_bytes());
        buf[192..196].copy_from_slice(&merges_count.to_le_bytes());
        buf[196..198].copy_from_slice(&bos_id.to_le_bytes());
        buf[198..200].copy_from_slice(&eos_id.to_le_bytes());
        buf
    }

    #[test]
    fn test_tgrnn03_roundtrip_wht128_exact_z_kv_cache_4regime_and_bos_scaling() {
        let extra_tokens: [&[u8]; 5] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261), (259, 261, 262)];
        // Non-multiple-of-4 vocab_size = 258 + 5 = 263!
        let r_3g_std = NeuralFusionParams { alpha: 0.45, lambda_s1: 0.15, char_gamma: 0.0, eos_w: 0.12, gate_tau: 3.5, backoff_gate_boost: 0.40 };
        let r_3g_2c = NeuralFusionParams { alpha: 0.72, lambda_s1: 0.28, char_gamma: 0.0, eos_w: 0.18, gate_tau: 6.5, backoff_gate_boost: 0.90 };
        let r_5g_std = NeuralFusionParams { alpha: 0.35, lambda_s1: 0.10, char_gamma: 0.0, eos_w: 0.09, gate_tau: 2.5, backoff_gate_boost: 1.10 };
        let r_5g_2c = NeuralFusionParams { alpha: 0.62, lambda_s1: 0.22, char_gamma: 0.0, eos_w: 0.14, gate_tau: 5.0, backoff_gate_boost: 1.35 };
        let regimes = [r_3g_std, r_3g_2c, r_5g_std, r_5g_2c];

        let flags_wht = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;
        let flags_plain = flags_wht & !FLAG_WHT128_WDOWN;
        let flags_untied = flags_wht & !FLAG_TIED_LM_HEAD;

        let bytes_wht = build_synthetic_tgrnn03(128, 2, 2, 1, 64, 256, flags_wht, regimes, 0.75, 1.0, &extra_tokens, &merges, 0xA1B2_C3D4_E5F6_0718);
        let bytes_plain = build_synthetic_tgrnn03(128, 2, 2, 1, 64, 256, flags_plain, regimes, 0.75, 1.0, &extra_tokens, &merges, 0xA1B2_C3D4_E5F6_0718);
        let bytes_untied = build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags_untied, regimes, 0.75, 1.0, &extra_tokens, &merges, 0xA1B2_C3D4_E5F6_0718);

        let nn_v1 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我'], &[], true)).unwrap();
        let nn_v2 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS, 0.0, &extra_tokens, &merges)).unwrap();
        let nn_wht = TinyTransformerLm::from_bytes(bytes_wht.clone()).unwrap();
        let nn_plain = TinyTransformerLm::from_bytes(bytes_plain).unwrap();
        let nn_untied = TinyTransformerLm::from_bytes(bytes_untied).unwrap();

        assert_eq!(nn_v1.format_tag(), "TGRNN01");
        assert_eq!(nn_v2.format_tag(), "TGRNN02");
        assert_eq!(nn_wht.format_tag(), "TGRNN03");
        assert!(nn_wht.is_tgrnn03() && nn_wht.has_wht128_wdown() && nn_wht.exact_log_z());
        assert!(nn_plain.is_tgrnn03() && !nn_plain.has_wht128_wdown());
        assert!(matches!(nn_untied.lm_head, Some(QLinear::Tile4x128(_))));

        // 1. Exact probability normalization (quantized numerator == quantized denominator):
        // Verify BOTH scalar `compute_exact_log_z` AND batched `compute_batched_exact_log_z`
        // yield sum_v exp(step_ln_prob(h, v)) == 1.0 +- 1e-6 and every step_ln_prob <= 1e-6!
        let extra_7: [&[u8]; 7] = [
            &[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes(),
            b"hi", b"ok",
        ];
        let bytes_v265 = build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags_wht, regimes, 0.75, 1.0, &extra_7, &merges, 0xCAFE_BABE_1234_5678);
        let nn_v265 = TinyTransformerLm::from_bytes(bytes_v265).unwrap();
        assert_eq!(nn_v265.vocab_size, 265);
        for (label, nn) in [("tied_wht", &nn_wht), ("untied_wht", &nn_untied), ("tied_v265", &nn_v265)] {
            let h0 = single_node_h_final(nn, nn.bos_id());
            // Scalar Exact-Z path
            let mut z_scalar = f32::NAN;
            let mut prob_sum_scalar = 0.0f64;
            for tok in 0..(nn.vocab_size as u16) {
                let lp = nn.step_ln_prob_with_cached_z(&h0, tok, &mut z_scalar, true);
                assert!(lp <= 1e-6, "{label} scalar tok={tok}: lp={lp} > 1e-6");
                prob_sum_scalar += lp.exp();
            }
            assert!((prob_sum_scalar - 1.0).abs() < 1e-6, "{label}: scalar prob_sum={prob_sum_scalar}");

            // Batched Exact-Z path (mirrors production `score_candidates_shared_prefix_with_mode`)
            let mut sc = NeuralScratch::new();
            sc.ensure_tree_capacity(nn, 1, 1);
            sc.tree_hf[..nn.d_model].copy_from_slice(&h0);
            sc.scored_nids.clear();
            sc.scored_nids.push(0);
            nn.compute_batched_exact_log_z(&mut sc, None).unwrap();
            let mut z_batched = sc.tree_log_z[0];
            assert!((z_batched - z_scalar).abs() < 1e-6, "{label}: z_batched={z_batched} vs z_scalar={z_scalar}");
            let mut prob_sum_batched = 0.0f64;
            for tok in 0..(nn.vocab_size as u16) {
                let lp = nn.step_ln_prob_with_cached_z(&h0, tok, &mut z_batched, true);
                assert!(lp <= 1e-6, "{label} batched tok={tok}: lp={lp} > 1e-6");
                prob_sum_batched += lp.exp();
            }
            assert!((prob_sum_batched - 1.0).abs() < 1e-6, "{label}: batched prob_sum={prob_sum_batched}");
        }

        // 1b. Non-multiple-of-4 `kv_dim` (`n_heads=64, n_kv_heads=1, head_dim=6` -> `q_dim=384, kv_dim=6`)
        // uses `Tile4x128` `% 4` row padding cleanly without rejection.
        {
            let bytes_kv6 = build_synthetic_tgrnn03(128, 1, 64, 1, 6, 256, flags_wht, regimes, 0.75, 1.0, &extra_tokens, &merges, 0x9876_5432);
            let nn_kv6 = TinyTransformerLm::from_bytes(bytes_kv6).unwrap();
            assert_eq!(nn_kv6.n_kv_heads * nn_kv6.head_dim, 6);
            let sc_kv6 = nn_kv6.score_candidates_shared_prefix_cancellable("", &["我", "我们"], true, &mut NeuralScratch::new(), None).unwrap();
            assert!(sc_kv6.iter().all(|&(a, b)| a.is_finite() && b.is_finite()));
            let h0 = single_node_h_final(&nn_kv6, nn_kv6.bos_id());
            let mut z = f32::NAN;
            let psum: f64 = (0..(nn_kv6.vocab_size as u16)).map(|t| nn_kv6.step_ln_prob_with_cached_z(&h0, t, &mut z, true).exp()).sum();
            assert!((psum - 1.0).abs() < 1e-6, "kv_dim=6 prob_sum={psum}");
        }

        // 1c. TGRNN03 forces header `char_gamma = 0.0` across all 4 regimes on load while still
        // honoring explicit runtime `override_fusion_params`.
        {
            let r_nz = NeuralFusionParams { char_gamma: 0.42, ..r_3g_std };
            let bytes_nz = build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags_wht, [r_nz; 4], 0.75, 1.0, &extra_tokens, &merges, 7);
            let mut nn_nz = TinyTransformerLm::from_bytes(bytes_nz).unwrap();
            for has_fg in [false, true] {
                for is_2c in [false, true] {
                    assert_eq!(nn_nz.active_fusion_params(has_fg, is_2c).char_gamma, 0.0);
                }
            }
            nn_nz.override_fusion_params(None, Some(0.35), None);
            assert!((nn_nz.active_fusion_params(false, false).char_gamma - 0.35).abs() < 1e-6);
        }

        // 2. WHT-128 folded w_down matches unfolded reference closely (< 1e-2 nats with s4 quant),
        // while clearing FLAG_WHT128_WDOWN on folded weights diverges cleanly (proving runtime WHT runs).
        let cands = ["我们", "我", "我们abc", "我abc", "abc我们", "我们123"];
        let sc_wht = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("我们", &cands, true, true, true, &mut NeuralScratch::new(), None).unwrap();
        let sc_plain = nn_plain.score_candidates_shared_prefix_for_regime_cancellable("我们", &cands, true, true, true, &mut NeuralScratch::new(), None).unwrap();
        for (i, (&(lw, ew), &(lp, ep))) in sc_wht.iter().zip(sc_plain.iter()).enumerate() {
            assert!((lw - lp).abs() < 2e-2 && (ew - ep).abs() < 1e-2, "WHT mismatch on cand {}: wht=({lw},{ew}) plain=({lp},{ep})", cands[i]);
        }
        let mut bytes_wrong_flag = bytes_wht.clone();
        bytes_wrong_flag[172..176].copy_from_slice(&flags_plain.to_le_bytes());
        let nn_wrong = TinyTransformerLm::from_bytes(bytes_wrong_flag).unwrap();
        let sc_wrong = nn_wrong.score_candidates_shared_prefix_for_regime_cancellable("我们", &cands, true, true, true, &mut NeuralScratch::new(), None).unwrap();
        let max_wrong_diff = sc_wrong.iter().zip(sc_plain.iter()).fold(0.0f64, |acc, (a, b)| acc.max((a.0 - b.0).abs()));
        assert!(max_wrong_diff > 1e-2, "expected missing runtime WHT to diverge from plain ref, got max_diff={max_wrong_diff}");

        // 3. NeuralKvTrie incremental keystroke cache parity vs fresh scratch (< 1e-5 nats).
        let mut warm = NeuralScratch::new();
        for step_cands in [
            &["我", "我们"][..],
            &["我们a", "我们ab", "我ab"][..],
            &cands[..],
            &["我", "abc我们"][..],
        ] {
            let got = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("我们", step_cands, true, true, true, &mut warm, None).unwrap();
            let fresh = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("我们", step_cands, true, true, true, &mut NeuralScratch::new(), None).unwrap();
            for (g, f) in got.iter().zip(fresh.iter()) {
                assert!((g.0 - f.0).abs() < 1e-5 && (g.1 - f.1).abs() < 1e-5, "kv cache drift: got={g:?} fresh={f:?}");
            }
        }

        // 4. 4-regime header parsing & zero-init 3g_2code fallback to 3g_std.
        assert_eq!(nn_wht.active_fusion_params(false, false), r_3g_std);
        assert_eq!(nn_wht.active_fusion_params(false, true), r_3g_2c);
        assert_eq!(nn_wht.active_fusion_params(true, false), r_5g_std);
        assert_eq!(nn_wht.active_fusion_params(true, true), r_5g_2c);
        assert!((nn_wht.bos_char_scale(false) - 0.75).abs() < 1e-6);
        assert!((nn_wht.bos_char_scale(true) - 1.0).abs() < 1e-6);

        let zero_reg = NeuralFusionParams { alpha: 0.0, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.0, gate_tau: 0.0, backoff_gate_boost: 0.0 };
        let bytes_fallback = build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags_wht, [r_3g_std, zero_reg, r_5g_std, zero_reg], 0.0, 0.0, &extra_tokens, &merges, 1);
        let mut nn_fb = TinyTransformerLm::from_bytes(bytes_fallback).unwrap();
        assert_eq!(nn_fb.active_fusion_params(false, true), r_3g_std);
        assert_eq!(nn_fb.active_fusion_params(true, true), r_5g_std);
        assert_eq!(nn_fb.bos_char_scale(false), 1.0);
        assert_eq!(nn_fb.bos_char_scale(true), 1.0);
        nn_fb.set_bos_first_tok_scale(0.80);
        assert!((nn_fb.bos_char_scale(false) - 0.80).abs() < 1e-6);
        assert!((nn_fb.bos_char_scale(true) - 0.80).abs() < 1e-6);

        // 5. Character-normalized BOS scaling invariance:
        // "我" is 1 CJK char (tid 259, eff_scale = 0.75); "我们" is 1 merged 2-CJK-char token (tid 262, eff_scale = 1 - 0.25/2 = 0.875).
        // Compare 3g (bos_char_scale_3g = 0.75) vs 5g (bos_char_scale_5g = 1.0, unscaled).
        let base_5g = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("", &["我", "我们"], false, true, true, &mut NeuralScratch::new(), None).unwrap();
        let scaled_3g = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("", &["我", "我们"], false, true, false, &mut NeuralScratch::new(), None).unwrap();
        assert!((scaled_3g[0].0 - 0.75 * base_5g[0].0).abs() < 1e-6, "1-char token must scale by 0.75");
        assert!((scaled_3g[1].0 - 0.875 * base_5g[1].0).abs() < 1e-6, "2-char merged BPE token must scale by 1 - (1-0.75)/2 = 0.875");
        // With non-empty committed history, neither regime applies BOS scaling.
        let h_5g = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("我", &["我们"], false, true, true, &mut NeuralScratch::new(), None).unwrap();
        let h_3g = nn_wht.score_candidates_shared_prefix_for_regime_cancellable("我", &["我们"], false, true, false, &mut NeuralScratch::new(), None).unwrap();
        assert_eq!(h_5g[0].0.to_bits(), h_3g[0].0.to_bits());
    }

    #[test]
    fn test_tgrnn03_corruption_and_flag_rejection() {
        let extra_tokens: [&[u8]; 4] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261)];
        let r = NeuralFusionParams { alpha: 0.4, lambda_s1: 0.1, char_gamma: 0.0, eos_w: 0.1, gate_tau: 3.0, backoff_gate_boost: 0.5 };
        let flags_untied = FLAG_BPE_TOKENIZER | FLAG_QK_NORM | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;
        let valid = build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags_untied, [r, r, r, r], 0.75, 1.0, &extra_tokens, &merges, 42);
        let nn_ref = TinyTransformerLm::from_bytes(valid.clone()).unwrap();

        // Truncated Tile4x128 rejected.
        let mut trunc = valid.clone();
        trunc.pop();
        assert!(TinyTransformerLm::from_bytes(trunc).is_err());

        // Misaligned weights_offset (not % 16 == 0) rejected.
        let mut misaligned = valid.clone();
        let woff = rd_u64(&misaligned, 104);
        misaligned[104..112].copy_from_slice(&(woff + 4).to_le_bytes());
        assert!(TinyTransformerLm::from_bytes(misaligned).is_err());

        // Invalid dimensions: d_model % 128 != 0, d_ff % 128 != 0, q_dim % 128 != 0, odd head_dim.
        for &(off, bad_val, label) in &[
            (28usize, 64u32, "d_model=64"),
            (44, 192, "d_ff=192"),
            (36, 1, "q_dim=64"),
            (168, 3, "head_dim=3 (odd)"),
        ] {
            let mut bad = valid.clone();
            bad[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(bad).is_err(), "{label} must fail");
        }

        // Non-finite f16 scale/zero_bias (NaN and +Inf) rejected in tok_emb, w_q, and untied lm_head.
        let emb_off = match &nn_ref.tok_emb { QLinear::Tile4x128(q) => q.w_off, _ => unreachable!() };
        let wq_off = match &nn_ref.layers[0].w_q { QLinear::Tile4x128(q) => q.w_off, _ => unreachable!() };
        let head_off = match nn_ref.lm_head.as_ref().unwrap() { QLinear::Tile4x128(q) => q.w_off, _ => unreachable!() };
        for (label, off, bits) in [
            ("tok_emb scale NaN", emb_off, 0x7E00u16),
            ("tok_emb zb Inf", emb_off + 8, 0x7C00u16),
            ("w_q scale -Inf", wq_off + 2, 0xFC00u16),
            ("lm_head zb NaN", head_off + 10, 0x7E01u16),
        ] {
            let mut bad = valid.clone();
            bad[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(bad).is_err(), "{label} must fail");
        }

        // Non-finite 3g_2code / bos_char_scale_5g header floats rejected.
        for off in [204usize, 216, 224, 228] {
            let mut bad = valid.clone();
            bad[off..off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(bad).is_err(), "NaN at header {off} must fail");
        }

        // Invalid TGRNN03 arch_flags rejected.
        for bad_flags in [
            flags_untied & !FLAG_TILE_4X128_S4_F16,
            flags_untied & !FLAG_EXACT_LOG_Z,
            flags_untied & !FLAG_NO_LM_BIAS,
            flags_untied & !FLAG_BPE_TOKENIZER,
            flags_untied | FLAG_LAYER_INT4_G64,
            flags_untied | FLAG_EMB_INT4_G64,
            flags_untied | (1u32 << 9),
        ] {
            let mut bad = valid.clone();
            bad[172..176].copy_from_slice(&bad_flags.to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(bad).is_err(), "bad TGRNN03 flags {bad_flags:#x} must fail");
        }

        // TGRNN01 and TGRNN02 must reject FLAG_TILE_4X128_S4_F16 and FLAG_WHT128_WDOWN.
        for flag in [FLAG_TILE_4X128_S4_F16, FLAG_WHT128_WDOWN] {
            let mut v1 = build_synthetic_tgrnn01(&SyntheticConfig::default(), &['我'], &[], true);
            v1[172..176].copy_from_slice(&flag.to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(v1).is_err(), "v1 must reject {flag:#x}");

            let mut v2 = build_synthetic_tgrnn02(64, 1, 2, 1, 32, 64, FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_NO_LM_BIAS, 0.0, &extra_tokens, &merges);
            let old = rd_u32(&v2, 172);
            v2[172..176].copy_from_slice(&(old | flag).to_le_bytes());
            assert!(TinyTransformerLm::from_bytes(v2).is_err(), "v2 must reject {flag:#x}");
        }

        // Demand-paged mapped TGRNN03 loads without touching weight pages, and fails closed
        // (returns None without poisoning KV trie `valid` or `exact_z`) across ALL runtime corruption paths:
        // (a) queried `tok_emb` NaN, (b) `w_q` Tile4x128 f16 NaN (previously laundered via fast_exp_neg_f32),
        // (c) unqueried tied `tok_emb` row=200 f16 NaN (0x7E00) and -Inf (0xFC00), and
        // (d) unqueried untied `lm_head` row=200 f16 NaN (0x7E00) and -Inf (0xFC00).
        let pid = std::process::id();
        let assert_mmap_fails_closed = |label: &str, bytes: &[u8]| {
            let path = std::env::temp_dir().join(format!("tiger_test_tgrnn03_mmap_{label}_{pid}.tgrnn"));
            std::fs::write(&path, bytes).unwrap();
            let nn_mmap = TinyTransformerLm::load(&path).unwrap();
            assert!(nn_mmap.is_mmap(), "{label}: expected mmap");
            let mut sc = NeuralScratch::new();
            assert!(
                nn_mmap.score_candidates_shared_prefix_cancellable("", &["我"], true, &mut sc, None).is_none(),
                "{label}: expected None on corrupt mmap weights"
            );
            assert!(
                sc.kv_trie.nodes.iter().all(|n| !n.valid && !n.exact_z.is_finite()),
                "{label}: NeuralKvTrie must have zero poisoned valid/exact_z entries"
            );
            drop(nn_mmap);
            let _ = std::fs::remove_file(&path);
        };

        // (a) w_q Tile4x128 scale -> 0x7E00 (NaN)
        {
            let mut bad_wq = valid.clone();
            bad_wq[wq_off..wq_off + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
            assert_mmap_fails_closed("wq_nan", &bad_wq);
        }

        // (b) Untied lm_head unqueried row = 200 (rb = 50, lane = 0) -> NaN (0x7E00) and -Inf (0xFC00)
        {
            let row200_off = head_off + (200 / 4) * TILE_4X128_BYTES;
            for (tag, bits) in [("lm_head_r200_nan", 0x7E00u16), ("lm_head_r200_neginf", 0xFC00u16)] {
                let mut bad_head = valid.clone();
                bad_head[row200_off..row200_off + 2].copy_from_slice(&bits.to_le_bytes());
                assert_mmap_fails_closed(tag, &bad_head);
            }
        }

        // (c) Tied tok_emb unqueried row = 200 (not BOS=256 and not candidate "我"=259) -> NaN (0x7E00) and -Inf (0xFC00)
        {
            let flags_tied = flags_untied | FLAG_TIED_LM_HEAD;
            let valid_tied = build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags_tied, [r, r, r, r], 0.75, 1.0, &extra_tokens, &merges, 42);
            let nn_tied_ref = TinyTransformerLm::from_bytes(valid_tied.clone()).unwrap();
            let tied_emb_off = match &nn_tied_ref.tok_emb { QLinear::Tile4x128(q) => q.w_off, _ => unreachable!() };
            let row200_off = tied_emb_off + (200 / 4) * TILE_4X128_BYTES;
            for (tag, bits) in [("tied_emb_r200_nan", 0x7E00u16), ("tied_emb_r200_neginf", 0xFC00u16)] {
                let mut bad_tied = valid_tied.clone();
                bad_tied[row200_off..row200_off + 2].copy_from_slice(&bits.to_le_bytes());
                assert_mmap_fails_closed(tag, &bad_tied);
            }
        }

        // (d) All tok_emb scales -> NaN
        {
            let mut mapped_bad = valid;
            for rb in 0..nn_ref.vocab_size.div_ceil(4) {
                let tile_off = emb_off + rb * TILE_4X128_BYTES;
                for lane in 0..4 {
                    mapped_bad[tile_off + lane * 2..tile_off + lane * 2 + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
                }
            }
            assert_mmap_fails_closed("all_emb_nan", &mapped_bad);
        }
    }

    #[test]
    fn test_tgrnn03_python_rust_cross_language_parity() {
        use std::process::Command;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let tools_dir = repo_root.join("tools");
        if !tools_dir.join("tgrnn02_common.py").is_file() {
            return;
        }

        let probe_cmd = |bin: &str, prefix: &[&str]| -> bool {
            Command::new(bin)
                .args(prefix)
                .args(["-c", "import numpy"])
                .output()
                .is_ok_and(|o| o.status.success())
        };
        let (py_bin, py_prefix): (&str, &[&str]) = if probe_cmd("python3", &[]) {
            ("python3", &[])
        } else if probe_cmd("/opt/homebrew/bin/uv", &["run", "--with", "numpy", "python3"]) {
            ("/opt/homebrew/bin/uv", &["run", "--with", "numpy", "python3"])
        } else if probe_cmd("uv", &["run", "--with", "numpy", "python3"]) {
            ("uv", &["run", "--with", "numpy", "python3"])
        } else {
            eprintln!("skipping test_tgrnn03_python_rust_cross_language_parity: neither python3+numpy nor uv available");
            return;
        };

        let qmode = if cfg!(target_arch = "x86_64") { "i16" } else { "i8" };
        let pid = std::process::id();
        let tied_path = std::env::temp_dir().join(format!("tiger_xlang_tgrnn03_tied_{pid}.tgrnn"));
        let untied_path = std::env::temp_dir().join(format!("tiger_xlang_tgrnn03_untied_{pid}.tgrnn"));

        let py_script = r#"
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import tgrnn02_common as tc

tied_path = Path(sys.argv[2])
untied_path = Path(sys.argv[3])
qmode = sys.argv[4]

vocab_bytes = [b"<pad>", b"<bos>", b"<eos>"] + [bytes([b]) for b in range(256)]
merges = []
def add_m(l_id, r_id):
    nid = len(vocab_bytes)
    vocab_bytes.append(vocab_bytes[l_id] + vocab_bytes[r_id])
    merges.append((l_id, r_id, nid))
    return nid
b2id = lambda b: 3 + b
wo_id = add_m(add_m(b2id(0xE6), b2id(0x88)), b2id(0x91))
men_id = add_m(add_m(b2id(0xE4), b2id(0xBB)), b2id(0xAC))
add_m(wo_id, men_id)
add_m(b2id(ord("a")), b2id(ord("b")))
assert len(vocab_bytes) == 265

def make_weights(cfg, seed):
    rng = np.random.default_rng(seed)
    w = {"tok_emb": rng.normal(0.0, 0.08, (cfg.vocab_size, cfg.d_model)).astype(np.float32)}
    q_dim, kv_dim = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
    for l in range(cfg.n_layers):
        w[f"layers.{l}.attn_norm_w"] = np.ones(cfg.d_model, dtype=np.float32)
        w[f"layers.{l}.ffn_norm_w"] = np.ones(cfg.d_model, dtype=np.float32)
        w[f"layers.{l}.q_norm_w"] = (0.9 + 0.002 * np.arange(cfg.head_dim)).astype(np.float32)
        w[f"layers.{l}.k_norm_w"] = (1.05 - 0.002 * np.arange(cfg.head_dim)).astype(np.float32)
        for name, shape in [
            ("w_q", (q_dim, cfg.d_model)), ("w_k", (kv_dim, cfg.d_model)), ("w_v", (kv_dim, cfg.d_model)),
            ("w_o", (cfg.d_model, q_dim)), ("w_gate", (cfg.d_ff, cfg.d_model)),
            ("w_up", (cfg.d_ff, cfg.d_model)), ("w_down", (cfg.d_model, cfg.d_ff)),
        ]:
            w[f"layers.{l}.{name}"] = rng.normal(0.0, 0.02, shape).astype(np.float32)
    w["final_norm_w"] = np.ones(cfg.d_model, dtype=np.float32)
    if not (cfg.arch_flags & tc.FLAG_TIED_LM_HEAD):
        w["lm_head"] = rng.normal(0.0, 0.08, (cfg.vocab_size, cfg.d_model)).astype(np.float32)
    return w

cases = [
    ("", "我", True, False),
    ("", "我们", True, False),
    ("", "我们", True, True),
    ("", "我们abc", True, True),
    ("我们", "我", True, False),
    ("我们", "我们ab", True, True),
]
results = {}
for label, out_path, flags in [
    ("tied", tied_path, tc.ARCH_FLAGS_TGRNN03),
    ("untied", untied_path, tc.ARCH_FLAGS_TGRNN03 & ~tc.FLAG_TIED_LM_HEAD),
]:
    cfg = tc.Tgrnn03Config(
        vocab_size=len(vocab_bytes), d_model=128, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64,
        d_ff=256, max_seq_len=32, bos_first_tok_scale=0.75, bos_char_scale_3g=0.75, bos_char_scale_5g=1.0,
        alpha_3g=0.30, eos_w_3g=0.10, gate_tau_3g=3.2, lambda_3g=0.15, gamma_3g=0.0, bo_gate_3g=0.0,
        alpha_3g_2code=0.58, eos_w_3g_2code=0.15, gate_tau_3g_2code=5.5, lambda_3g_2code=0.22, gamma_3g_2code=0.0, bo_gate_3g_2code=0.0,
        alpha_5g=0.25, eos_w_5g=0.08, gate_tau_5g=2.4, lambda_5g=0.10, gamma_5g=0.0, bo_gate_5g=1.10,
        alpha_5g_2code=0.50, eos_w_5g_2code=0.12, gate_tau_5g_2code=4.2, lambda_5g_2code=0.18, gamma_5g_2code=0.0, bo_gate_5g_2code=1.40,
        arch_flags=flags,
    )
    tc.write_tgrnn03_binary(out_path, cfg, vocab_bytes, merges, make_weights(cfg, seed=42))
    reader = tc.NumpyTgrnn03ExactZReader(out_path)
    results[label] = [list(reader.score_candidate(h, c, include_eos=eos, has_fivegram=fg, quant_mode=qmode)) for (h, c, eos, fg) in cases]
print("JSON_OUT:" + json.dumps({"cases": cases, "results": results}))
"#;

        let output = Command::new(py_bin)
            .args(py_prefix)
            .args([
                "-c",
                py_script,
                tools_dir.to_str().unwrap(),
                tied_path.to_str().unwrap(),
                untied_path.to_str().unwrap(),
                qmode,
            ])
            .output()
            .expect("failed running Python TGRNN03 parity script");
        assert!(
            output.status.success(),
            "Python TGRNN03 parity script failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );

        let stdout_str = String::from_utf8_lossy(&output.stdout);
        let json_line = stdout_str
            .lines()
            .find_map(|l| l.strip_prefix("JSON_OUT:"))
            .unwrap_or_else(|| panic!("missing JSON_OUT line in Python stdout:\n{stdout_str}"));
        let payload: serde_json::Value = serde_json::from_str(json_line).expect("valid JSON from Python");
        let cases = payload["cases"].as_array().unwrap();

        for (label, path) in [("tied", &tied_path), ("untied", &untied_path)] {
            let nn = TinyTransformerLm::load(path).expect("Rust TinyTransformerLm::load must accept Python-built TGRNN03");
            assert!(nn.is_tgrnn03() && nn.exact_log_z() && nn.is_mmap());
            assert_eq!(nn.vocab_size, 265);
            let py_scores = payload["results"][label].as_array().unwrap();
            let mut sc = NeuralScratch::new();
            for (i, (case, py_pair)) in cases.iter().zip(py_scores.iter()).enumerate() {
                let hist = case[0].as_str().unwrap();
                let cand = case[1].as_str().unwrap();
                let include_eos = case[2].as_bool().unwrap();
                let has_fg = case[3].as_bool().unwrap();
                let py_ll = py_pair[0].as_f64().unwrap();
                let py_eos = py_pair[1].as_f64().unwrap();
                let rs = nn
                    .score_candidates_shared_prefix_for_regime_cancellable(hist, &[cand], include_eos, true, has_fg, &mut sc, None)
                    .unwrap();
                let (rs_ll, rs_eos) = rs[0];
                assert!(
                    (rs_ll - py_ll).abs() < 1e-4 && (rs_eos - py_eos).abs() < 1e-4,
                    "TGRNN03 {label} Python<->Rust mismatch #{i} ({hist:?}, {cand:?}, fg={has_fg}, qmode={qmode}): rust=({rs_ll}, {rs_eos}) py=({py_ll}, {py_eos})"
                );
            }
            drop(nn);
            let _ = std::fs::remove_file(path);
        }
    }

    fn assert_kv_trie_invariants(trie: &NeuralKvTrie) {
        let n = trie.nodes.len();
        let mut expected_children = vec![0u16; n];
        for (i, node) in trie.nodes.iter().enumerate() {
            if let Some(p) = node.parent {
                assert!(p < n, "node {i} has out-of-bounds parent {p}");
                assert!(node.valid, "invalid node {i} must not hold a parent link");
                expected_children[p] += 1;
            }
            if !node.valid {
                assert_eq!(node.parent, None, "invalid node {i} must have parent=None");
                assert_eq!(node.children, 0, "invalid node {i} must have children=0");
                assert!(!node.exact_z.is_finite(), "invalid node {i} must have non-finite exact_z");
            }
        }
        for (i, (&exp, node)) in expected_children.iter().zip(trie.nodes.iter()).enumerate() {
            assert_eq!(
                node.children, exp,
                "kv_trie children refcount mismatch at slot {i}: stored={} expected={exp}",
                node.children
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_compute_team_tile4x128_single_vs_multi_parity_and_concurrent_fallback() {
        let extra_tokens: [&[u8]; 5] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes(), "我们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261), (259, 261, 262)];
        let r = NeuralFusionParams { alpha: 0.4, lambda_s1: 0.1, char_gamma: 0.0, eos_w: 0.1, gate_tau: 3.0, backoff_gate_boost: 0.5 };
        let flags_wht = FLAG_BPE_TOKENIZER | FLAG_QK_NORM | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;
        // d_model=512, n_heads=8, n_kv_heads=4, head_dim=64, d_ff=1024, vocab=263 (non-mult-4!).
        // With delta_m >= 65, ALL FIVE ops (QKV, w_o, Gate+Up, w_down, Exact-Z) exceed parallel thresholds.
        let bytes = build_synthetic_tgrnn03(512, 2, 8, 4, 64, 1024, flags_wht, [r; 4], 0.8, 1.0, &extra_tokens, &merges, 0x5EED_C0DE_1234_5678);

        let mut nn_1t = TinyTransformerLm::from_bytes(bytes.clone()).unwrap();
        nn_1t.test_thread_override = Some(1);

        // 12 candidates yielding >70 unique Trie nodes (> 64 so w_o/w_down also go parallel).
        let cands: Vec<String> = (0..12)
            .map(|i| format!("我们{:02}abcdef{}", i, (b'g' + (i as u8)) as char))
            .collect();

        let mut sc_1t = NeuralScratch::new();
        let res_1t = nn_1t
            .score_candidates_shared_prefix_for_regime_cancellable("我们", &cands, true, true, true, &mut sc_1t, None)
            .unwrap();
        let (m_nodes, reuse_nodes, delta_m) = sc_1t.last_tree_stats();
        assert_eq!(reuse_nodes, 0);
        assert_eq!(delta_m, m_nodes);
        assert!(delta_m >= 65, "expected delta_m >= 65 to trigger all 5 parallel ops, got {delta_m}");

        for threads in [3usize, 4usize] {
            let mut nn_mt = TinyTransformerLm::from_bytes(bytes.clone()).unwrap();
            nn_mt.test_thread_override = Some(threads);
            let mut sc_mt = NeuralScratch::new();
            let res_mt = nn_mt
                .score_candidates_shared_prefix_for_regime_cancellable("我们", &cands, true, true, true, &mut sc_mt, None)
                .unwrap();
            assert!(nn_mt.compute_team.get().is_some(), "ComputeTeam must lazily initialize for threads={threads}");

            // Transformer layers (Fused QKV, w_o, Fused Gate+Up, w_down) must be 0-ULP bit-exact!
            for idx in 0..m_nodes * nn_1t.d_model {
                assert_eq!(
                    sc_mt.tree_hf[idx].to_bits(),
                    sc_1t.tree_hf[idx].to_bits(),
                    "threads={threads} tree_hf[{idx}] drifted from single-thread: mt={} st={}",
                    sc_mt.tree_hf[idx],
                    sc_1t.tree_hf[idx]
                );
            }
            // Exact-Z reduction across disjoint vocab shards must match within < 1e-5.
            for &nid in &sc_1t.scored_nids {
                let diff = (sc_mt.tree_log_z[nid] - sc_1t.tree_log_z[nid]).abs();
                assert!(diff < 1e-5, "threads={threads} nid={nid} log_z diff={diff}");
            }
            for (i, (&(ll_mt, eos_mt), &(ll_st, eos_st))) in res_mt.iter().zip(res_1t.iter()).enumerate() {
                assert!(
                    (ll_mt - ll_st).abs() < 1e-5 && (eos_mt - eos_st).abs() < 1e-5,
                    "threads={threads} cand[{i}] mismatch: mt=({ll_mt},{eos_mt}) st=({ll_st},{eos_st})"
                );
            }
        }

        // Concurrent caller fallback: two threads calling the same Arc<TinyTransformerLm>
        // simultaneously must never block/deadlock and both must match single-thread results.
        let mut nn_shared = TinyTransformerLm::from_bytes(bytes).unwrap();
        nn_shared.test_thread_override = Some(4);
        let nn_arc = Arc::new(nn_shared);
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let model = Arc::clone(&nn_arc);
                let c = cands.clone();
                std::thread::spawn(move || {
                    let mut sc = NeuralScratch::new();
                    for _ in 0..3 {
                        let got = model
                            .score_candidates_shared_prefix_for_regime_cancellable("我们", &c, true, true, true, &mut sc, None)
                            .unwrap();
                        assert_eq!(got.len(), c.len());
                    }
                    model
                        .score_candidates_shared_prefix_for_regime_cancellable("我们", &c, true, true, true, &mut NeuralScratch::new(), None)
                        .unwrap()
                })
            })
            .collect();
        for h in handles {
            let got = h.join().unwrap();
            for (&(ll_g, eos_g), &(ll_st, eos_st)) in got.iter().zip(res_1t.iter()) {
                assert!((ll_g - ll_st).abs() < 1e-5 && (eos_g - eos_st).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_rank_ordered_trie_parity_top1_retention_and_tree_stats() {
        let extra_tokens: [&[u8]; 4] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261)];
        let r = NeuralFusionParams { alpha: 0.4, lambda_s1: 0.1, char_gamma: 0.0, eos_w: 0.1, gate_tau: 3.0, backoff_gate_boost: 0.5 };
        let flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;
        let nn = TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn03(128, 1, 2, 1, 64, 256, flags, [r; 4], 1.0, 1.0, &extra_tokens, &merges, 0x1122_3344),
        )
        .unwrap();

        // 1. Rank-ordered vs lexicographically-sorted candidates produce identical scores and
        // preserve topological ordering `parent < child`.
        let cands_rank = ["zzz_top1", "aaa_second", "zzz_branch", "mmm_mid", "aaa_branch"];
        let mut cands_lex = cands_rank.to_vec();
        cands_lex.sort();
        let mut sc_rank = NeuralScratch::new();
        let mut sc_lex = NeuralScratch::new();
        let res_rank = nn.score_candidates_shared_prefix_cancellable("", &cands_rank, true, &mut sc_rank, None).unwrap();
        let res_lex = nn.score_candidates_shared_prefix_cancellable("", &cands_lex, true, &mut sc_lex, None).unwrap();
        assert_eq!(sc_rank.tree_tokens.len(), sc_lex.tree_tokens.len());
        for i in 0..sc_rank.tree_tokens.len() {
            let p = sc_rank.tree_parent[i];
            assert!(p == usize::MAX || p < i, "topological invariant broken at nid={i}, parent={p}");
        }
        // Top-1 ("zzz_top1") must occupy the earliest node IDs `0..top1_len`.
        let (off0, len0) = sc_rank.seq_node_offsets[0];
        for (pos, &nid) in sc_rank.seq_node_ids[off0..off0 + len0].iter().enumerate() {
            assert_eq!(nid, pos, "Top-1 path must be placed at node IDs 0..len0");
        }
        for (i, &cand) in cands_rank.iter().enumerate() {
            let lex_idx = cands_lex.iter().position(|&c| c == cand).unwrap();
            assert!((res_rank[i].0 - res_lex[lex_idx].0).abs() < 1e-6);
            assert!((res_rank[i].1 - res_lex[lex_idx].1).abs() < 1e-6);
        }

        // Verify `last_tree_stats()` on cold vs warm calls.
        let (m1, r1, d1) = sc_rank.last_tree_stats();
        assert!(m1 > 0 && r1 == 0 && d1 == m1);
        let _ = nn.score_candidates_shared_prefix_cancellable("", &cands_rank, true, &mut sc_rank, None).unwrap();
        let (m2, r2, d2) = sc_rank.last_tree_stats();
        assert_eq!((m2, r2, d2), (m1, m1, 0));

        // 2. Under MAX_KV_CACHE_NODES (256) pressure where Top-1 has lexicographically large bytes
        // ('z') and 35 lower-ranked candidates have smaller bytes ('a'..) exceeding 256 total nodes,
        // Top-1 must retain 100% KV-Trie slots and hit cache on the follow-up call!
        let mut pressure_cands = Vec::with_capacity(36);
        pressure_cands.push("zzzzzzzzzz".to_string()); // Top-1 (10 bytes)
        for i in 0..35u8 {
            let ch = (b'a' + (i % 20)) as char;
            pressure_cands.push(format!("{ch}{i:02}0123456789"));
        }
        let mut sc_press = NeuralScratch::new();
        let _ = nn.score_candidates_shared_prefix_cancellable("", &pressure_cands, true, &mut sc_press, None).unwrap();
        let (mp, _, _) = sc_press.last_tree_stats();
        assert!(mp > MAX_KV_CACHE_NODES, "expected pressure batch > {MAX_KV_CACHE_NODES} nodes, got {mp}");
        assert_kv_trie_invariants(&sc_press.kv_trie);
        // Every node of Top-1 ("zzzzzzzzzz") must have received a valid KV slot!
        let (top1_off, top1_len) = sc_press.seq_node_offsets[0];
        for &nid in &sc_press.seq_node_ids[top1_off..top1_off + top1_len] {
            let slot = sc_press.tree_slots[nid].expect("Top-1 node must not be dropped under KV pressure");
            assert!(sc_press.kv_trie.nodes[slot].valid);
        }
        // Re-scoring Top-1 alone must be a 100% cache hit (`delta_m == 0`).
        let _ = nn.score_candidates_shared_prefix_cancellable("", &["zzzzzzzzzz"], true, &mut sc_press, None).unwrap();
        let (mt, rt, dt) = sc_press.last_tree_stats();
        assert_eq!((rt, dt), (mt, 0), "Top-1 must be 100% cached after pressure batch");
    }

    #[test]
    fn test_two_stage_async_slab_parity_and_raii_rollback_zero_leak() {
        let extra_tokens: [&[u8]; 4] = [&[0xE6, 0x88], "我".as_bytes(), &[0xE4, 0xBB], "们".as_bytes()];
        let merges = [(0xE6, 0x88, 258), (258, 0x91, 259), (0xE4, 0xBB, 260), (260, 0xAC, 261)];
        let r = NeuralFusionParams { alpha: 0.4, lambda_s1: 0.1, char_gamma: 0.0, eos_w: 0.1, gate_tau: 3.0, backoff_gate_boost: 0.5 };
        let flags = FLAG_BPE_TOKENIZER | FLAG_TIED_LM_HEAD | FLAG_QK_NORM | FLAG_NO_LM_BIAS
            | FLAG_EXACT_LOG_Z | FLAG_TILE_4X128_S4_F16 | FLAG_WHT128_WDOWN;
        let nn = TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn03(128, 2, 2, 1, 64, 256, flags, [r; 4], 1.0, 1.0, &extra_tokens, &merges, 0x7788_99AA),
        )
        .unwrap();

        // Build candidates with delta_m > 40 (> ASYNC_SLAB_SPLIT_MIN_DELTA=24) so cancel=Some triggers 2 Slabs.
        let cands: Vec<String> = (0..8)
            .map(|i| format!("我们{:02}xyz{}", i, (b'a' + (i as u8)) as char))
            .collect();

        // 1. Single-batch (cancel=None) vs two-stage Slab (cancel=Some(active)) bit-exact parity.
        let mut sc_sync = NeuralScratch::new();
        let res_sync = nn.score_candidates_shared_prefix_cancellable("", &cands, true, &mut sc_sync, None).unwrap();
        let (m_nodes, _, delta_m) = sc_sync.last_tree_stats();
        assert!(delta_m > ASYNC_SLAB_SPLIT_MIN_DELTA, "expected delta_m > 24, got {delta_m}");
        assert_kv_trie_invariants(&sc_sync.kv_trie);

        let seq = AtomicU64::new(42);
        let tok = NeuralCancelToken::new(&seq, 42);
        let mut sc_async = NeuralScratch::new();
        let res_async = nn.score_candidates_shared_prefix_cancellable("", &cands, true, &mut sc_async, Some(tok)).unwrap();
        assert_kv_trie_invariants(&sc_async.kv_trie);

        for i in 0..m_nodes * nn.d_model {
            assert_eq!(sc_async.tree_hf[i].to_bits(), sc_sync.tree_hf[i].to_bits(), "2-slab tree_hf[{i}] mismatch");
        }
        for (i, (&(la, ea), &(ls, es))) in res_async.iter().zip(res_sync.iter()).enumerate() {
            assert_eq!((la.to_bits(), ea.to_bits()), (ls.to_bits(), es.to_bits()), "2-slab cand[{i}] mismatch");
        }

        // 2. Direct RAII SlabReservationGuard rollback test: both on fresh growth AND at full
        // MAX_KV_CACHE_NODES eviction capacity, dropping without commit() leaves ZERO refcount leaks!
        {
            let mut sc = NeuralScratch::new();
            // Fill cache to MAX_KV_CACHE_NODES first so reserve() exercises eviction too.
            for batch_i in 0..40u8 {
                let hist = format!("h{batch_i:02}");
                let _ = nn.score_candidates_shared_prefix_cancellable(&hist, &["abcdefg", "hijklmn"], true, &mut sc, None).unwrap();
            }
            assert_eq!(sc.kv_trie.nodes.len(), MAX_KV_CACHE_NODES);
            assert_kv_trie_invariants(&sc.kv_trie);

            // Prepare a new tree with uncached nodes, reserve a slab, and drop the guard uncommitted.
            let _ = nn.score_candidates_shared_prefix_cancellable("h00", &["abcdefg"], true, &mut sc, None).unwrap();
            let valid_before: Vec<bool> = sc.kv_trie.nodes.iter().map(|n| n.valid).collect();
            let (reused, mut pinned) = sc.match_cached_tree();
            assert_eq!(reused, sc.tree_tokens.len());
            // Append 5 synthetic uncached child nodes under node 0 and reserve them with a guard that drops.
            let base_len = sc.tree_tokens.len();
            let mut p = 0usize;
            for k in 0..5u16 {
                sc.tree_tokens.push(200 + k);
                sc.tree_pos.push(k as usize + 1);
                sc.tree_parent.push(p);
                sc.tree_slots.push(None);
                p = base_len + k as usize;
            }
            {
                let guard = SlabReservationGuard::reserve_range(&mut sc, base_len, base_len + 5, &mut pinned, &nn, true);
                assert!(guard.reserved_end() > base_len);
                // Drop guard without commit()!
            }
            assert_kv_trie_invariants(&sc.kv_trie);
            // Node 0's children count must be completely restored (zero leak).
            let _ = valid_before;
            // Re-scoring original batch must still succeed and match fresh scratch.
            let after = nn.score_candidates_shared_prefix_cancellable("", &cands, true, &mut sc, None).unwrap();
            assert_kv_trie_invariants(&sc.kv_trie);
            for (a, b) in after.iter().zip(res_sync.iter()) {
                assert!((a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5);
            }
        }

        // 3. Simulated Slab 0 commit + Slab 1 cancellation: verify Slab 0 nodes remain valid with
        // `exact_z = NaN`, Slab 1 rolls back cleanly with zero children leaks, and the next sync
        // call reuses Slab 0 and computes exact scores matching fresh scratch!
        {
            let mut sc = NeuralScratch::new();
            // Run once to get tree layout in sc, then reset kv_trie and manually execute Slab 0 commit + Slab 1 drop.
            let _ = nn.score_candidates_shared_prefix_cancellable("", &cands, true, &mut sc, None).unwrap();
            sc.kv_trie.clear_and_shrink();
            let (reuse_nodes, mut pinned) = sc.match_cached_tree();
            assert_eq!(reuse_nodes, 0);
            let total_m = sc.tree_tokens.len();
            let slab0_end = 20usize.min(total_m);
            {
                let g0 = SlabReservationGuard::reserve_range(&mut sc, 0, slab0_end, &mut pinned, &nn, true);
                assert_eq!(g0.reserved_end(), slab0_end);
                nn.forward_prefix_tree(slab0_end, 0, 0, g0.scratch, None).unwrap();
                g0.commit();
            }
            {
                let _g1 = SlabReservationGuard::reserve_range(&mut sc, slab0_end, total_m, &mut pinned, &nn, false);
                // Simulate cancellation mid-Slab-1: drop `_g1` without commit!
            }
            assert_kv_trie_invariants(&sc.kv_trie);
            let valid_count = sc.kv_trie.nodes.iter().filter(|n| n.valid).count();
            assert_eq!(valid_count, slab0_end, "Slab 0 must remain committed while Slab 1 rolled back");
            assert!(sc.kv_trie.nodes.iter().all(|n| !n.exact_z.is_finite()), "Slab 0 must keep exact_z=NaN");

            // Follow-up sync commit call must reuse all `slab0_end` nodes and produce bit-exact scores!
            let follow_up = nn.score_candidates_shared_prefix_cancellable("", &cands, true, &mut sc, None).unwrap();
            let (_, reused_after, _) = sc.last_tree_stats();
            assert_eq!(reused_after, slab0_end, "follow-up call must reuse committed Slab 0");
            assert_kv_trie_invariants(&sc.kv_trie);
            for (&(lf, ef), &(ls, es)) in follow_up.iter().zip(res_sync.iter()) {
                assert_eq!((lf.to_bits(), ef.to_bits()), (ls.to_bits(), es.to_bits()));
            }
        }
    }

    #[test]
    fn test_update_online_lse_nan_inf_propagation() {
        for &w in &[1usize, 7, 8, 9, 15, 16, 17] {
            let base_a0: Vec<f32> = (0..w).map(|i| -1.5 + 0.2 * (i as f32)).collect();
            let base_a1: Vec<f32> = (0..w).map(|i| 0.3 - 0.1 * (i as f32)).collect();
            let base_a2: Vec<f32> = (0..w).map(|i| 1.1 + 0.05 * (i as f32)).collect();
            let base_a3: Vec<f32> = (0..w).map(|i| -0.7 + 0.15 * (i as f32)).collect();

            // Reference finite result.
            let mut ref_m = vec![-1e30f32; w];
            let mut ref_s = vec![0.0f32; w];
            update_online_lse_4_slice(&base_a0, &base_a1, &base_a2, &base_a3, &mut ref_m, &mut ref_s);
            for i in 0..w {
                assert!(ref_m[i].is_finite() && ref_s[i].is_finite() && ref_s[i] > 0.0);
                let exact_lse = [base_a0[i], base_a1[i], base_a2[i], base_a3[i]]
                    .into_iter()
                    .map(|v| f64::from(v).exp())
                    .sum::<f64>()
                    .ln();
                let got_lse = f64::from(ref_m[i] + ref_s[i].ln());
                assert!((got_lse - exact_lse).abs() < 1e-5, "w={w} lane={i}: got={got_lse} exact={exact_lse}");
            }

            // Inject NaN, +Inf, -Inf into each of the 5 inputs (a0, a1, a2, a3, old_m) at every lane.
            for &bad_val in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for src_idx in 0..5 {
                    for lane in 0..w {
                        let (mut a0, mut a1, mut a2, mut a3) = (base_a0.clone(), base_a1.clone(), base_a2.clone(), base_a3.clone());
                        let mut m = vec![-1e30f32; w];
                        let mut s = vec![0.0f32; w];
                        match src_idx {
                            0 => a0[lane] = bad_val,
                            1 => a1[lane] = bad_val,
                            2 => a2[lane] = bad_val,
                            3 => a3[lane] = bad_val,
                            _ => m[lane] = bad_val,
                        }
                        update_online_lse_4_slice(&a0, &a1, &a2, &a3, &mut m, &mut s);
                        assert!(
                            m[lane].is_nan() && s[lane].is_nan(),
                            "4-slice w={w} src={src_idx} lane={lane} bad={bad_val}: must propagate NaN, got m={} s={}",
                            m[lane],
                            s[lane]
                        );
                        // Subsequent finite update must NEVER launder NaN back to finite!
                        update_online_lse_4_slice(&base_a0, &base_a1, &base_a2, &base_a3, &mut m, &mut s);
                        assert!(m[lane].is_nan() && s[lane].is_nan(), "NaN was laundered by subsequent update!");
                        // Unpoisoned lanes must remain finite.
                        for other in 0..w {
                            if other != lane {
                                assert!(m[other].is_finite() && s[other].is_finite());
                            }
                        }
                    }
                }

                // Also verify update_online_lse_1_slice across all lanes.
                for src_idx in 0..2 {
                    for lane in 0..w {
                        let mut a0 = base_a0.clone();
                        let mut m = vec![-1e30f32; w];
                        let mut s = vec![0.0f32; w];
                        if src_idx == 0 { a0[lane] = bad_val; } else { m[lane] = bad_val; }
                        update_online_lse_1_slice(&a0, &mut m, &mut s);
                        assert!(m[lane].is_nan() && s[lane].is_nan(), "1-slice w={w} src={src_idx} lane={lane} bad={bad_val}");
                        update_online_lse_1_slice(&base_a0, &mut m, &mut s);
                        assert!(m[lane].is_nan() && s[lane].is_nan(), "1-slice NaN laundered!");
                    }
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_worker_thread_init_hook_invoked_on_compute_team_spawn() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        set_worker_thread_init(Arc::new(move || {
            hits_clone.fetch_add(1, Ordering::SeqCst);
        }));
        let dummy = Arc::new(MmapBytes::from_vec(vec![0u8; 64]));
        let team = ComputeTeam::spawn(dummy, 3).expect("spawn 3-thread team (2 workers)");
        // Wait briefly for both worker threads to execute run_worker_thread_init().
        let deadline = Instant::now() + Duration::from_secs(2);
        while hits.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(hits.load(Ordering::SeqCst) >= 2, "expected >=2 worker init hook invocations");
        drop(team);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_p1_1_compute_team_poisoned_worker_falls_back_without_hanging() {
        let dummy = Arc::new(MmapBytes::from_vec(vec![0u8; 64]));
        let team = ComputeTeam::spawn(dummy, 3).expect("spawn 3-thread team (2 workers)");
        // Simulate an unexpected worker exit (panic unwind) via WorkerAliveGuard.
        {
            let _unclean = WorkerAliveGuard { shared: &team.shared, clean_exit: false };
        }
        assert!(team.shared.team_poisoned.load(Ordering::SeqCst));
        assert!(
            team.try_acquire_pass().is_none(),
            "poisoned team must refuse new passes and fall back to single-threaded execution"
        );
        // Also verify wait_for_workers breaks out immediately when team_poisoned fires mid-wait.
        let dummy2 = Arc::new(MmapBytes::from_vec(vec![0u8; 64]));
        let team2 = ComputeTeam::spawn(dummy2, 3).expect("spawn second 3-thread team");
        let lease = team2.try_acquire_pass().expect("healthy lease");
        team2.shared.done_count.store(0, Ordering::SeqCst);
        let shared_bg = Arc::clone(&team2.shared);
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            let _unclean = WorkerAliveGuard { shared: &shared_bg, clean_exit: false };
        });
        assert!(!lease.wait_for_workers(None), "wait_for_workers must return false instead of hanging");
        killer.join().unwrap();
        drop(lease);
        drop(team2);
        drop(team);
    }

    #[test]
    fn test_p1_1_quantize_group_128_subnormal_no_nan() {
        for &tiny in &[0.0f32, 1e-36, 1e-38, f32::MIN_POSITIVE, f32::from_bits(1)] {
            let mut xg = [0.0f32; 128];
            xg[0] = tiny;
            xg[17] = -tiny;
            xg[63] = tiny * 0.5;
            xg[127] = 0.0;

            let mut dst_i8 = [42i8; 128];
            let (s8, sum8) = quantize_group_128_i8(&xg, &mut dst_i8).expect("finite i8 quantization");
            assert!(s8.is_finite() && sum8.is_finite(), "i8 non-finite for tiny={tiny:e}: s={s8}, sum={sum8}");
            if !(tiny / 127.0).recip().is_finite() {
                assert_eq!(s8, 0.0, "i8 scale must zero when recip overflows for tiny={tiny:e}");
                assert_eq!(dst_i8, [0i8; 128], "i8 dst must be zeroed for tiny={tiny:e}");
            }

            let mut dst_i16 = [42i16; 128];
            let (s16, sum16) = quantize_group_128_i16(&xg, &mut dst_i16).expect("finite i16 quantization");
            assert!(s16.is_finite() && sum16.is_finite(), "i16 non-finite for tiny={tiny:e}: s={s16}, sum={sum16}");
            if !(tiny / 16383.0).recip().is_finite() {
                assert_eq!(s16, 0.0, "i16 scale must zero when recip overflows for tiny={tiny:e}");
                assert_eq!(dst_i16, [0i16; 128], "i16 dst must be zeroed for tiny={tiny:e}");
            }
        }
    }

    #[test]
    fn test_p2_6_dot_tile4x128_lane_i8_matches_scalar() {
        let mut src = [0u8; 64];
        let mut q_tmp = [0i8; 128];
        for p in 0..64 {
            src[p] = ((p as u8).wrapping_mul(37).wrapping_add(13)) ^ 0xA5;
        }
        for i in 0..128 {
            q_tmp[i] = ((i as i32 * 19 - 97) % 127) as i8;
        }
        let mut expected = 0i32;
        for p in 0..64 {
            let b = src[p];
            let w_lo = i32::from(((b << 4) as i8) >> 4);
            let w_hi = i32::from((b as i8) >> 4);
            expected += w_lo * i32::from(q_tmp[p]) + w_hi * i32::from(q_tmp[p + 64]);
        }
        assert_eq!(dot_tile4x128_lane_i8(&src, &q_tmp), expected);
    }

    #[test]
    #[ignore = "requires TIGER_TEST_NEURAL_BIN pointing to a real model"]
    fn test_real_model_mapped_load_and_branch_cache_parity() {
        let path = std::env::var("TIGER_TEST_NEURAL_BIN").unwrap();
        let start = std::time::Instant::now();
        let nn = TinyTransformerLm::load(Path::new(&path)).unwrap();
        eprintln!("neural_load_us={:.3}", start.elapsed().as_secs_f64() * 1e6);
        assert!(nn.is_mmap());
        let mut warm = NeuralScratch::new();
        for exact in [false, true, true] {
            for cands in [
                ["我们在开发", "我们正在开发", "我们在开设"],
                ["我们正在开发输入法", "我们在开设账号", "我们在开发工具"],
                ["我们在开发工具", "我们正在开发输入法", "我们在开设账号"],
            ] {
                let got = nn.score_candidates_shared_prefix_with_mode("", &cands, None, true, exact, false, &mut warm, None).unwrap();
                let fresh = nn.score_candidates_shared_prefix_with_mode("", &cands, None, true, exact, false, &mut NeuralScratch::new(), None).unwrap();
                for (a, b) in got.iter().zip(fresh) {
                    assert!((a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4, "cached={a:?}, fresh={b:?}");
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_b8_exact_log_z_bit_exact_between_m_scored_1_and_parallel_team() {
        let r = NeuralFusionParams {
            alpha: 1.0,
            lambda_s1: 0.0,
            char_gamma: 0.0,
            eos_w: 0.0,
            gate_tau: 50.0,
            backoff_gate_boost: 0.0,
        };
        let extra: [&[u8]; 6] = [
            "甲".as_bytes(),
            "乙".as_bytes(),
            "丙".as_bytes(),
            "丁".as_bytes(),
            "戊".as_bytes(),
            "己".as_bytes(),
        ];
        let bytes = test_helpers::build_deterministic_tgrnn03(
            [r; 4],
            1.0,
            1.0,
            &extra,
            &[],
            &[(259, 0.03), (260, -0.02), (261, 0.04), (262, 0.01)],
        );
        let mut nn = TinyTransformerLm::from_bytes(bytes).unwrap();
        nn.test_thread_override = Some(4);

        let mut warm = NeuralScratch::new();
        let _ = nn
            .score_candidates_shared_prefix_for_regime_cancellable("", &["ab", "ac"], true, true, true, &mut warm, None)
            .unwrap();
        let inc_scores = nn
            .score_candidates_shared_prefix_for_regime_cancellable("", &["ab", "ac", "abd"], true, true, true, &mut warm, None)
            .unwrap();
        assert_eq!(warm.scored_nids.len(), 1, "expected single newly scored node (m_scored == 1)");

        let mut cold = NeuralScratch::new();
        let cold_scores = nn
            .score_candidates_shared_prefix_for_regime_cancellable("", &["ab", "ac", "abd"], true, true, true, &mut cold, None)
            .unwrap();
        assert!(cold.scored_nids.len() >= TEAM_EXACT_Z_MIN_SCORED, "expected parallel exact_log_z path on cold decode");

        for (idx, (a, b)) in inc_scores.iter().zip(&cold_scores).enumerate() {
            assert_eq!(
                a.0.to_bits(),
                b.0.to_bits(),
                "B8 cand #{idx} ll must be 0-ULP bit-exact: inc={:.12} cold={:.12} diff={:.3e}",
                a.0, b.0, (a.0 - b.0).abs()
            );
            assert_eq!(
                a.1.to_bits(),
                b.1.to_bits(),
                "B8 cand #{idx} eos must be 0-ULP bit-exact: inc={:.12} cold={:.12} diff={:.3e}",
                a.1, b.1, (a.1 - b.1).abs()
            );
        }
    }

    #[test]
    fn test_p1_4b_bpe_cont_nll_floor_right_boundary_guard_and_kv_parity() {
        let r = NeuralFusionParams {
            alpha: 1.0,
            lambda_s1: 0.45,
            eos_w: 0.0,
            char_gamma: 0.0,
            gate_tau: 50.0,
            backoff_gate_boost: 0.0,
        };
        // UTF-8 bytes:
        // '甲' = E7 94 B2, '乙' = E4 B9 99, '丙' = E4 B8 99, '丁' = E4 B8 81, '戊' = E6 88 8A
        let extra: [&[u8]; 9] = [
            &[0xE7, 0x94],       // 258
            "甲".as_bytes(),     // 259
            &[0xE4, 0xB9],       // 260
            "乙".as_bytes(),     // 261
            &[0xE4, 0xB8],       // 262
            "丙".as_bytes(),     // 263
            "丁".as_bytes(),     // 264
            "丙丁".as_bytes(),   // 265 (crosses right boundary of "甲乙丙" when followed by "丁")
            "戊".as_bytes(),     // 266 (high-logit distractor so non-distractor log-prob << -3.5)
        ];
        let merges: [(u16, u16, u16); 7] = [
            (0xE7, 0x94, 258),
            (258, 0xB2, 259),
            (0xE4, 0xB9, 260),
            (260, 0x99, 261),
            (0xE4, 0xB8, 262),
            (262, 0x99, 263),
            (262, 0x81, 264),
        ];
        let mut merges_with_cross = merges.to_vec();
        merges_with_cross.push((263, 264, 265)); // "丙" + "丁" -> "丙丁"
        let bytes = test_helpers::build_deterministic_tgrnn03(
            [r; 4],
            1.0,
            1.0,
            &extra,
            &merges_with_cross,
            &[(266, 0.25)],
        );
        let nn = TinyTransformerLm::from_bytes(bytes).unwrap();
        assert_eq!(nn.tok_byte_lens[259], 3);
        assert_eq!(nn.tok_byte_lens[261], 3);
        assert_eq!(nn.tok_byte_lens[263], 3);
        assert_eq!(nn.tok_byte_lens[265], 6);

        // Verify tokenization shapes: "甲乙丙" -> [甲, 乙, 丙], "甲乙丙丁" -> [甲, 乙, 丙丁].
        let mut t1 = Vec::new();
        nn.tokenize_text("甲乙丙", &mut t1);
        assert_eq!(t1, vec![259, 261, 263]);
        let mut t2 = Vec::new();
        nn.tokenize_text("甲乙丙丁", &mut t2);
        assert_eq!(t2, vec![259, 261, 265]);

        // Unprotected raw Exact-Z log-probs (each non-distractor token is << -3.5 nats).
        let cands = ["甲乙丙", "甲乙丙丁"];
        let mut sc_base = NeuralScratch::new();
        let base = nn
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &cands, None, false, true, true, &mut sc_base, None,
            )
            .unwrap();
        // Raw per-token log-prob is identical across non-distractor tokens:
        // base[0] = 3 * lp_tok, base[1] = 3 * lp_tok (since "丙丁" is 1 token).
        let lp_tok = base[0].0 / 3.0;
        assert!(lp_tok < -10.0, "expected strongly negative raw token log-prob, got {lp_tok}");

        // Protect continuation "乙丙" ([3..9), 2 chars) inside entity "甲乙丙":
        // - cand 0 ("甲乙丙"): "甲"[0..3) untouched, "乙"[3..6) + "丙"[6..9) strictly inside -> floored to -3.5 * 2 = -7.0.
        // - cand 1 ("甲乙丙丁"): "甲"[0..3) untouched, "乙"[3..6) strictly inside -> floored to -3.5 * 1 = -3.5,
        //   "丙丁"[6..12) crosses right boundary 9 -> NEVER floored!
        let prot = vec![
            vec![ProtectedContRange { cont_byte_start: 3, byte_end: 9, cont_chars: 2 }],
            vec![ProtectedContRange { cont_byte_start: 3, byte_end: 9, cont_chars: 2 }],
        ];
        let mut sc_warm = NeuralScratch::new();
        let guarded = nn
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &cands, Some(&prot), false, true, true, &mut sc_warm, None,
            )
            .unwrap();
        let expected_c0 = lp_tok + (-BPE_CONT_NLL_FLOOR_PER_CHAR * 2.0);
        let expected_c1 = lp_tok + (-BPE_CONT_NLL_FLOOR_PER_CHAR * 1.0) + lp_tok;
        assert!(
            (guarded[0].0 - expected_c0).abs() < 1e-4,
            "cand0 char-conserving floor mismatch: got={}, expected={}",
            guarded[0].0, expected_c0
        );
        assert!(
            (guarded[1].0 - expected_c1).abs() < 1e-4,
            "cand1 right-boundary crossing token '丙丁' must NOT be floored: got={}, expected={}",
            guarded[1].0, expected_c1
        );

        // Left-boundary guard: a range starting inside token "丙丁" ([6..12)) at byte 9..12 must NOT floor "丙丁".
        let prot_left_cross = vec![
            vec![],
            vec![ProtectedContRange { cont_byte_start: 9, byte_end: 12, cont_chars: 1 }],
        ];
        let left_guarded = nn
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &cands, Some(&prot_left_cross), false, true, true, &mut sc_warm, None,
            )
            .unwrap();
        assert_eq!(left_guarded[0].0.to_bits(), base[0].0.to_bits());
        assert_eq!(
            left_guarded[1].0.to_bits(),
            base[1].0.to_bits(),
            "token crossing left boundary must NEVER be floored"
        );

        // Zero KV-Trie corruption: re-running unprotected on the SAME warm scratch is bit-exact with fresh scratch.
        let after_warm = nn
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &cands, None, false, true, true, &mut sc_warm, None,
            )
            .unwrap();
        assert_eq!(after_warm[0].0.to_bits(), base[0].0.to_bits());
        assert_eq!(after_warm[1].0.to_bits(), base[1].0.to_bits());
    }

    #[test]
    fn test_p1_4b_mixed_utf8_extb_and_split_char_nll_floor() {
        let r = NeuralFusionParams {
            alpha: 1.0,
            lambda_s1: 0.45,
            eos_w: 0.0,
            char_gamma: 0.0,
            gate_tau: 50.0,
            backoff_gate_boost: 0.0,
        };
        // '甲' = E7 94 B2 (3B), '𠀀' (U+20000 Ext-B) = F0 A0 80 80 (4B),
        // '丙' = E4 B8 99 (3B), '丁' = E4 B8 81 (3B), '戊' = E6 88 8A (3B).
        // Case A: full merged 4-byte token '𠀀' + boundary-crossing '丙丁' (6B).
        let extra_a: [&[u8]; 11] = [
            &[0xE7, 0x94],         // 258
            "甲".as_bytes(),       // 259 (3B)
            &[0xF0, 0xA0],         // 260 (2B, first half of '𠀀')
            &[0x80, 0x80],         // 261 (2B, second half of '𠀀')
            "𠀀".as_bytes(),       // 262 (4B)
            &[0xE4, 0xB8],         // 263
            "丙".as_bytes(),       // 264 (3B)
            "丁".as_bytes(),       // 265 (3B)
            "丙丁".as_bytes(),     // 266 (6B, crosses right boundary of "甲𠀀丙")
            "戊".as_bytes(),       // 267 (high-logit distractor)
            &[0xF0, 0xA0, 0x80],   // 268 (unused padding)
        ];
        let merges_a: [(u16, u16, u16); 9] = [
            (0xE7, 0x94, 258),
            (258, 0xB2, 259),
            (0xF0, 0xA0, 260),
            (0x80, 0x80, 261),
            (260, 261, 262),
            (0xE4, 0xB8, 263),
            (263, 0x99, 264),
            (263, 0x81, 265),
            (264, 265, 266),
        ];
        let nn_a = TinyTransformerLm::from_bytes(test_helpers::build_deterministic_tgrnn03(
            [r; 4], 1.0, 1.0, &extra_a, &merges_a, &[(267, 0.25)],
        )).unwrap();
        let cand_extb = "甲𠀀丙丁"; // bytes: 甲[0..3), 𠀀[3..7), 丙[7..10), 丁[10..13)
        let mut toks_a = Vec::new();
        nn_a.tokenize_text(cand_extb, &mut toks_a);
        assert_eq!(toks_a, vec![259, 262, 266]);

        let mut sc = NeuralScratch::new();
        let base_a = nn_a
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &[cand_extb], None, false, true, true, &mut sc, None,
            )
            .unwrap();
        let lp_tok_a = base_a[0].0 / 3.0;
        assert!(lp_tok_a < -10.0);

        // Protected continuation [3, 10) covers '𠀀'(4B) + '丙'(3B) = 2 chars (7B total).
        // Token '丙丁'[7..13) crosses right boundary 10 -> excluded.
        // Only '𠀀'[3..7) is covered = EXACTLY 1.0 char -> floor = -3.5 nats (NOT -4.0 nats!).
        let prot_a = vec![vec![ProtectedContRange { cont_byte_start: 3, byte_end: 10, cont_chars: 2 }]];
        let guarded_a = nn_a
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &[cand_extb], Some(&prot_a), false, true, true, &mut sc, None,
            )
            .unwrap();
        let expected_a = lp_tok_a + (-BPE_CONT_NLL_FLOOR_PER_CHAR * 1.0) + lp_tok_a;
        assert!(
            (guarded_a[0].0 - expected_a).abs() < 1e-4,
            "mixed-width UTF-8 continuation floor must be -3.5 for 1 covered Ext-B char (not -4.0): got={}, expected={}",
            guarded_a[0].0, expected_a
        );

        // Case B: byte-level BPE splits 4-byte '𠀀' into two 2-byte tokens [3..5) and [5..7):
        // fractional coverage 0.5 + 0.5 = 1.0 char -> still EXACTLY -3.5 nats!
        let merges_b: [(u16, u16, u16); 8] = [
            (0xE7, 0x94, 258),
            (258, 0xB2, 259),
            (0xF0, 0xA0, 260),
            (0x80, 0x80, 261),
            (0xE4, 0xB8, 263),
            (263, 0x99, 264),
            (263, 0x81, 265),
            (264, 265, 266),
        ];
        let nn_b = TinyTransformerLm::from_bytes(test_helpers::build_deterministic_tgrnn03(
            [r; 4], 1.0, 1.0, &extra_a, &merges_b, &[(267, 0.25)],
        )).unwrap();
        let mut toks_b = Vec::new();
        nn_b.tokenize_text(cand_extb, &mut toks_b);
        assert_eq!(toks_b, vec![259, 260, 261, 266]);
        let mut sc_b = NeuralScratch::new();
        let base_b = nn_b
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &[cand_extb], None, false, true, true, &mut sc_b, None,
            )
            .unwrap();
        let lp_tok_b = base_b[0].0 / 4.0;
        let guarded_b = nn_b
            .score_candidates_shared_prefix_for_regime_with_protected_cancellable(
                "", &[cand_extb], Some(&prot_a), false, true, true, &mut sc_b, None,
            )
            .unwrap();
        let expected_b = lp_tok_b + (-BPE_CONT_NLL_FLOOR_PER_CHAR * 1.0) + lp_tok_b;
        assert!(
            (guarded_b[0].0 - expected_b).abs() < 1e-4,
            "split Ext-B UTF-8 char (2B + 2B) must sum to 1.0 char (-3.5 floor): got={}, expected={}",
            guarded_b[0].0, expected_b
        );
    }

}
