//! Safe, zero-copy `mmap`-backed 5-gram binary reader (`#![forbid(unsafe_code)]`)
//! supporting `TCSKNM03` (v1/v2), `TGRLM04`, and `TGRLM05` Succinct Reverse-History Context Trie formats.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TCSKNM03";
const HEADER_SIZE: usize = 256;
const MAGIC_TGRLM04: &[u8; 8] = b"TGRLM04\0";
const HEADER_SIZE_TGRLM04: usize = 384;
const MAGIC_TGRLM05: &[u8; 8] = b"TGRLM05\0";
const HEADER_SIZE_TGRLM05: usize = 1664;
const TGRLM05_CODEBOOKS_OFF: usize = 168;
const TGRLM05_LEVEL_DESC_OFF: usize = 1192;
const TGRLM05_LEVEL_DESC_BYTES: usize = 112;
const UNK_LOG10_FLOOR: f64 = -9.8;
const BUCKET_META: usize = 40;
const INDEX_ENTRY: usize = 16;
const BMP_TABLE_LEN: usize = 65_536;
const FX_K: u64 = 0x517cc1b727220a95;
const DEFAULT_PROB_CACHE_SLOTS: usize = 4096;
const EMPTY_HIST_LEN: u8 = 0xFF;

pub const BOS_CP: u32 = 0x02;
pub const EOS_CP: u32 = 0x03;

#[derive(Debug, Clone, Copy)]
struct ProbCacheEntry { hist: [u32; 4], next_cp: u32, hist_len: u8, matched_order: u8, val: f64 }

impl ProbCacheEntry {
    const EMPTY: Self = Self { hist: [0; 4], next_cp: 0, hist_len: EMPTY_HIST_LEN, matched_order: 0, val: 0.0 };
}

/// Direct-mapped per-decode probability cache keyed by `([u32; 4], hist_len, next_cp)`.
#[derive(Debug, Clone)]
pub struct FivegramProbCache { entries: Vec<ProbCacheEntry>, mask: usize }

impl Default for FivegramProbCache {
    fn default() -> Self { Self::new() }
}

impl FivegramProbCache {
    pub fn new() -> Self { Self::with_capacity(DEFAULT_PROB_CACHE_SLOTS) }
    pub fn clear(&mut self) { self.entries.fill(ProbCacheEntry::EMPTY); }
    pub fn capacity(&self) -> usize { self.entries.len() }

    pub fn with_capacity(min_slots: usize) -> Self {
        let cap = min_slots.max(16).next_power_of_two();
        Self { entries: vec![ProbCacheEntry::EMPTY; cap], mask: cap - 1 }
    }

    #[inline]
    fn slot_index(&self, hist: [u32; 4], hist_len: u8, next_cp: u32) -> usize {
        let w0 = (u64::from(hist[0]) << 32) | u64::from(hist[1]);
        let w1 = (u64::from(hist[2]) << 32) | u64::from(hist[3]);
        let w2 = (u64::from(next_cp) << 8) | u64::from(hist_len);
        let step = |h: u64, w: u64| (h.rotate_left(5) ^ w).wrapping_mul(FX_K);
        let h = step(step(step(0, w0), w1), w2);
        ((h ^ (h >> 32)) as usize) & self.mask
    }
}

#[inline]
fn pack_history(history: &[u32]) -> ([u32; 4], u8) {
    let n = history.len().min(4);
    let mut hist = [0u32; 4];
    hist[..n].copy_from_slice(&history[history.len() - n..]);
    (hist, n as u8)
}

#[derive(Clone, Copy, Default)]
struct Quant { pmin: f64, pstep: f64, bmin: f64, bstep: f64 }

#[derive(Clone, Copy)]
struct Bucket { index_offset: u64, index_count: u32, block_count: u32 }

#[derive(Clone, Copy, Default)]
struct TrieLevel {
    ctx_count: usize, succ_count: usize, ext_tok_off: usize, bow_off: usize,
    succ_starts_off: usize, child_starts_off: usize, succ_data_off: usize,
}

#[derive(Clone, Copy, Default)]
struct SuccinctCsr {
    ctx_count: usize, total_items: usize, ckpt_off: usize, deg_off: usize, ovf_off: usize, ovf_count: usize,
}

#[derive(Clone, Copy, Default)]
struct SuccinctTrieLevel {
    ctx_count: usize, ext_tok_off: usize,
    bow_rank_off: usize, bow_data_off: usize, bow_count: usize,
    succ_csr: SuccinctCsr, child_csr: SuccinctCsr,
    succ_targets_off: usize, succ_probs_off: usize,
}

enum FivegramBackend {
    Tcsknm03 { qbytes: usize, dirs: [Vec<Bucket>; 4] },
    Tgrlm04 { levels: [TrieLevel; 4] },
    Tgrlm05 {
        levels: Box<[SuccinctTrieLevel; 4]>,
        prob_codebooks: Box<[[f32; 64]; 4]>,
        lvl0_succ_starts: Box<[u32]>,
        lvl0_child_starts: Box<[u32]>,
    },
}

struct ParsedVocab {
    bmp_cp2id: Box<[u16; BMP_TABLE_LEN]>, ext_cp2id: HashMap<u32, u16>,
    bmp_freq_rank: Box<[u16; BMP_TABLE_LEN]>, ext_freq_rank: HashMap<u32, u32>, unigram_log10: Vec<f64>,
}

#[inline]
fn rd_u16(d: &[u8], off: usize) -> u16 { u16::from_le_bytes([d[off], d[off + 1]]) }
#[inline]
fn rd_u32(d: &[u8], off: usize) -> u32 { u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]) }
#[inline]
fn rd_f32(d: &[u8], off: usize) -> f32 { f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]) }
#[inline]
fn rd_u64(d: &[u8], off: usize) -> u64 { u64::from_le_bytes(d[off..off + 8].try_into().unwrap()) }
#[inline]
fn rd_off(d: &[u8], off: usize, msg: &str) -> Result<usize, String> {
    usize::try_from(rd_u64(d, off)).map_err(|_| msg.to_string())
}

#[inline]
fn check_bounds(off: usize, count: usize, elem: usize, min_off: usize, max_len: usize, msg: &str) -> Result<usize, String> {
    let end = count.checked_mul(elem).and_then(|b| off.checked_add(b)).ok_or_else(|| msg.to_string())?;
    if off < min_off || end > max_len { return Err(msg.to_string()); }
    Ok(end)
}

#[inline]
fn read_q(d: &[u8], off: usize, qbytes: usize) -> u32 {
    if qbytes == 1 { u32::from(d[off]) } else { u32::from(rd_u16(d, off)) }
}

#[inline]
fn decode_prob(d: &[u8], off: usize, qbytes: usize, q: Quant) -> f64 {
    q.pmin + f64::from(read_q(d, off, qbytes)) * q.pstep
}

#[inline]
fn decode_backoff(qv: u32, q: Quant) -> f64 {
    if qv == 0 { 0.0 } else { q.bmin + f64::from(qv - 1) * q.bstep }
}

fn check_common_header(d: &[u8], magic: &[u8; 8], hdr_size: usize, max_ver: u32, label: &str) -> Result<u32, String> {
    if d.len() < hdr_size || &d[0..8] != magic {
        return Err(format!("Invalid {label} magic header"));
    }
    let ver = rd_u32(d, 8);
    if ver == 0 || ver > max_ver {
        return Err(format!("Unsupported {label} version: {ver}"));
    }
    if rd_u32(d, 12) as usize != hdr_size
        || rd_off(d, 16, "Invalid 5-gram file size")? != d.len()
        || rd_u32(d, 24) != 5
    {
        return Err(format!("Invalid {label} header layout"));
    }
    Ok(ver)
}

fn parse_quant_table(d: &[u8], base: usize, step_div: f64) -> [Quant; 5] {
    std::array::from_fn(|i| {
        let p = base + i * 16;
        Quant {
            pmin: f64::from(rd_u32(d, p) as i32) / 1e7,
            pstep: f64::from(rd_u32(d, p + 4)) / step_div,
            bmin: f64::from(rd_u32(d, p + 8) as i32) / 1e7,
            bstep: f64::from(rd_u32(d, p + 12)) / step_div,
        }
    })
}

fn parse_vocab_section(vb: &[u8], vocab_count: usize, qbytes: usize, unknown_id: u16, quant0: Quant, label: &str) -> Result<ParsedVocab, String> {
    let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> =
        vec![unknown_id; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
    let mut ext_cp2id = HashMap::new();
    let mut id2cp: Vec<Option<u32>> = Vec::with_capacity(vocab_count);
    let mut unigram_log10 = Vec::with_capacity(vocab_count);
    let mut pos = 0usize;
    let tok_err = format!("Truncated {label} vocab entry");

    for id in 0..vocab_count {
        let len_end = check_bounds(pos, 2, 1, 0, vb.len(), &tok_err)?;
        let token_end = check_bounds(len_end, rd_u16(vb, pos) as usize, 1, 0, vb.len(), &tok_err)?;
        let entry_end = check_bounds(token_end, qbytes, 2, 0, vb.len(), &tok_err)?;
        unigram_log10.push(decode_prob(vb, token_end, qbytes, quant0));
        let one = std::str::from_utf8(&vb[len_end..token_end]).ok().and_then(|s| {
            let mut it = s.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => Some(c as u32),
                _ => None,
            }
        });
        if let Some(cp) = one {
            if cp < BMP_TABLE_LEN as u32 {
                bmp_cp2id[cp as usize] = id as u16;
            } else {
                ext_cp2id.insert(cp, id as u16);
            }
        }
        id2cp.push(one);
        pos = entry_end;
    }

    let mut order: Vec<usize> = (0..vocab_count).collect();
    order.sort_by(|&a, &b| unigram_log10[b].total_cmp(&unigram_log10[a]));
    let mut bmp_freq_rank: Box<[u16; BMP_TABLE_LEN]> = vec![u16::MAX; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
    let mut ext_freq_rank = HashMap::new();
    for (rank, &id) in order.iter().enumerate() {
        if let Some(cp) = id2cp[id] {
            if cp < BMP_TABLE_LEN as u32 {
                bmp_freq_rank[cp as usize] = u16::try_from(rank + 1).unwrap_or(u16::MAX);
                // The largest supported vocabulary can place a BMP token at the
                // sentinel rank (or one above it). Preserve those two ranks too.
                if rank + 1 >= u16::MAX as usize { ext_freq_rank.insert(cp, (rank + 1) as u32); }
            } else {
                ext_freq_rank.insert(cp, (rank + 1) as u32);
            }
        }
    }
    Ok(ParsedVocab { bmp_cp2id, ext_cp2id, bmp_freq_rank, ext_freq_rank, unigram_log10 })
}

#[inline]
fn bsearch_u16_strided(d: &[u8], base: usize, mut lo: usize, mut hi: usize, stride: usize, target: u16) -> Option<usize> {
    let end = hi;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if rd_u16(d, base + mid * stride) < target { lo = mid + 1 } else { hi = mid }
    }
    (lo < end && rd_u16(d, base + lo * stride) == target).then_some(lo)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn csr_bsearch_u16(d: &[u8], ctx_count: usize, starts_off: usize, node_idx: usize, data_off: usize, max_len: usize, stride: usize, target: u16) -> Option<usize> {
    if node_idx >= ctx_count || max_len == 0 {
        return None;
    }
    let lo = rd_u32(d, starts_off + node_idx * 4) as usize;
    let hi = rd_u32(d, starts_off + (node_idx + 1) * 4) as usize;
    if lo >= hi || hi > max_len {
        return None;
    }
    bsearch_u16_strided(d, data_off, lo, hi, stride, target)
}

#[inline]
fn lower_bound_csr_overflow(d: &[u8], ovf_off: usize, ovf_count: usize, target_node: u32) -> usize {
    let (mut lo, mut hi) = (0usize, ovf_count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if rd_u32(d, ovf_off + mid * 8) < target_node {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn expand_succinct_csr_starts(d: &[u8], csr: &SuccinctCsr) -> Result<Box<[u32]>, String> {
    let mut starts = vec![0u32; csr.ctx_count + 1];
    let mut cum = 0usize;
    let mut ovf_cursor = 0usize;
    for node in 0..csr.ctx_count {
        let b = d[csr.deg_off + node];
        let deg = if b < 255 {
            usize::from(b)
        } else {
            if ovf_cursor >= csr.ovf_count || rd_u32(d, csr.ovf_off + ovf_cursor * 8) as usize != node {
                return Err("Invalid TGRLM05 lvl0 CSR overflow alignment".to_string());
            }
            let exact = rd_u32(d, csr.ovf_off + ovf_cursor * 8 + 4) as usize;
            ovf_cursor += 1;
            exact
        };
        cum = cum.checked_add(deg).ok_or_else(|| "TGRLM05 lvl0 CSR sum overflow".to_string())?;
        if cum > csr.total_items {
            return Err("Invalid TGRLM05 lvl0 CSR total exceeded".to_string());
        }
        starts[node + 1] = cum as u32;
    }
    if cum != csr.total_items || ovf_cursor != csr.ovf_count {
        return Err("Invalid TGRLM05 lvl0 CSR total mismatch".to_string());
    }
    Ok(starts.into_boxed_slice())
}

#[inline]
fn succinct_csr_range(d: &[u8], csr: &SuccinctCsr, node_idx: usize) -> Option<(usize, usize)> {
    if node_idx >= csr.ctx_count || csr.total_items == 0 {
        return None;
    }
    let last_b = d[csr.deg_off + node_idx];
    if last_b == 0 {
        return None;
    }
    let blk = node_idx >> 5;
    let base_node = blk << 5;
    let blk_start = rd_u32(d, csr.ckpt_off + blk * 4) as usize;
    let blk_end = rd_u32(d, csr.ckpt_off + (blk + 1) * 4) as usize;
    let blk_span = blk_end.checked_sub(blk_start)?;
    if blk_span == 0 {
        return None;
    }
    let local_idx = node_idx - base_node;
    let (lo, hi) = if blk_span < 255 {
        let deg = usize::from(last_b);
        let blk_end_node = (base_node + 32).min(csr.ctx_count);
        if local_idx < 16 {
            let mut lo = blk_start;
            for &b in &d[csr.deg_off + base_node..csr.deg_off + node_idx] {
                lo += usize::from(b);
            }
            (lo, lo + deg)
        } else {
            let mut tail = 0usize;
            for &b in &d[csr.deg_off + node_idx + 1..csr.deg_off + blk_end_node] {
                tail += usize::from(b);
            }
            let hi = blk_end.checked_sub(tail)?;
            (hi.checked_sub(deg)?, hi)
        }
    } else {
        let mut lo = blk_start;
        let mut ovf_cursor: Option<usize> = None;
        let mut resolve_ovf = |n: u32| -> Option<usize> {
            let pos = match ovf_cursor {
                Some(c) => c,
                None => lower_bound_csr_overflow(d, csr.ovf_off, csr.ovf_count, n),
            };
            if pos >= csr.ovf_count || rd_u32(d, csr.ovf_off + pos * 8) != n {
                return None;
            }
            ovf_cursor = Some(pos + 1);
            Some(rd_u32(d, csr.ovf_off + pos * 8 + 4) as usize)
        };
        for (i, &b) in d[csr.deg_off + base_node..csr.deg_off + node_idx].iter().enumerate() {
            let step = if b < 255 { usize::from(b) } else { resolve_ovf((base_node + i) as u32)? };
            lo = lo.checked_add(step)?;
        }
        let deg = if last_b < 255 { usize::from(last_b) } else { resolve_ovf(node_idx as u32)? };
        (lo, lo.checked_add(deg)?)
    };
    (lo < hi && hi <= csr.total_items).then_some((lo, hi))
}

#[inline]
fn read_u6_packed(d: &[u8], base: usize, idx: usize) -> usize {
    let bit_pos = idx * 6;
    let off = base + (bit_pos >> 3);
    let shift = bit_pos & 7;
    if shift <= 2 {
        usize::from((d[off] >> shift) & 0x3F)
    } else {
        let word = u16::from_le_bytes([d[off], d[off + 1]]);
        usize::from((word >> shift) & 0x3F)
    }
}

#[inline]
fn decode_tgrlm05_bow(d: &[u8], lm: &SuccinctTrieLevel, node_idx: usize, q: Quant) -> f64 {
    if lm.bow_data_off == 0 || lm.bow_count == 0 {
        return 0.0;
    }
    if lm.bow_rank_off == 0 {
        return decode_backoff(u32::from(d[lm.bow_data_off + node_idx]), q);
    }
    let blk = node_idx >> 5;
    let bit = node_idx & 31;
    let bm = rd_u32(d, lm.bow_rank_off + blk * 8);
    if (bm & (1u32 << bit)) == 0 {
        return 0.0;
    }
    let cum = rd_u32(d, lm.bow_rank_off + blk * 8 + 4) as usize;
    let local = (bm & ((1u32 << bit) - 1)).count_ones() as usize;
    let idx = cum + local;
    if idx >= lm.bow_count {
        return 0.0;
    }
    decode_backoff(u32::from(d[lm.bow_data_off + idx]), q)
}

#[allow(clippy::too_many_arguments)]
fn validate_succinct_csr(
    d: &[u8], ctx_count: usize, total_items: usize, ckpt_off: usize, deg_off: usize,
    ovf_off: usize, ovf_count: usize, label: &str,
) -> Result<SuccinctCsr, String> {
    if ctx_count == 0 {
        if total_items != 0 || ckpt_off != 0 || deg_off != 0 || ovf_off != 0 || ovf_count != 0 {
            return Err(format!("Invalid TGRLM05 empty {label} CSR metadata"));
        }
        return Ok(SuccinctCsr::default());
    }
    let num_blocks = ctx_count.div_ceil(32);
    let ckpt_len = num_blocks.checked_add(1).ok_or_else(|| format!("TGRLM05 {label} CSR overflow"))?;
    check_bounds(ckpt_off, ckpt_len, 4, HEADER_SIZE_TGRLM05, d.len(), &format!("Invalid TGRLM05 {label} checkpoint bounds"))?;
    check_bounds(deg_off, ctx_count, 1, HEADER_SIZE_TGRLM05, d.len(), &format!("Invalid TGRLM05 {label} degree bounds"))?;
    if ovf_count > 0 {
        check_bounds(ovf_off, ovf_count, 8, HEADER_SIZE_TGRLM05, d.len(), &format!("Invalid TGRLM05 {label} overflow bounds"))?;
    } else if ovf_off != 0 {
        return Err(format!("Invalid TGRLM05 {label} non-zero overflow offset with zero count"));
    }
    if rd_u32(d, ckpt_off) != 0 || (rd_u32(d, ckpt_off + num_blocks * 4) as usize) != total_items {
        return Err(format!("Invalid TGRLM05 {label} CSR checkpoint endpoints"));
    }
    let mut prev = 0u32;
    for b in 1..=num_blocks {
        let cur = rd_u32(d, ckpt_off + b * 4);
        if cur < prev {
            return Err(format!("Invalid TGRLM05 {label} CSR non-monotonic checkpoints"));
        }
        prev = cur;
    }
    let mut prev_node: Option<u32> = None;
    for i in 0..ovf_count {
        let node = rd_u32(d, ovf_off + i * 8);
        let exact_deg = rd_u32(d, ovf_off + i * 8 + 4);
        if (node as usize) >= ctx_count
            || exact_deg < 255
            || (exact_deg as usize) > total_items
            || d[deg_off + node as usize] != 255
            || prev_node.is_some_and(|p| node <= p)
        {
            return Err(format!("Invalid TGRLM05 {label} CSR overflow entry"));
        }
        prev_node = Some(node);
    }
    Ok(SuccinctCsr { ctx_count, total_items, ckpt_off, deg_off, ovf_off, ovf_count })
}

#[inline]
fn cmp_u16_prefix(d: &[u8], off: usize, ids: &[u16], len: usize) -> Ordering {
    for (i, &b) in ids.iter().enumerate().take(len) {
        let ord = rd_u16(d, off + i * 2).cmp(&b);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

pub struct FivegramLm {
    data: MmapBytes, pub vocab_count: usize, unknown_id: u16, bos_id: u16, eos_id: u16,
    backend: FivegramBackend, quant: [Quant; 5], vocab: ParsedVocab,
}

impl std::fmt::Debug for FivegramLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_struct("FivegramLm").field("vocab_count", &self.vocab_count).finish() }
}

impl FivegramLm {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = MmapBytes::open_mmap(path).or_else(|e1| {
            fs::read(path).map(MmapBytes::from_vec).map_err(|e2| format!("Failed reading 5-gram file {} (mmap: {e1}; read: {e2})", path.display()))
        })?;
        Self::from_mmap_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> { Self::from_mmap_bytes(MmapBytes::from_vec(data)) }
    pub fn is_mmap(&self) -> bool { self.data.is_mapped() }
    pub fn format_tag(&self) -> &'static str {
        match self.backend {
            FivegramBackend::Tcsknm03 { .. } => "TCSKNM03",
            FivegramBackend::Tgrlm04 { .. } => "TGRLM04",
            FivegramBackend::Tgrlm05 { .. } => "TGRLM05",
        }
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() >= 8 && &d[0..8] == MAGIC {
            Self::from_tcsknm03(data)
        } else if d.len() >= 8 && &d[0..8] == MAGIC_TGRLM04 {
            Self::from_tgrlm04(data)
        } else if d.len() >= 8 && &d[0..8] == MAGIC_TGRLM05 {
            Self::from_tgrlm05(data)
        } else {
            Err("Invalid 5-gram magic header (expected TCSKNM03, TGRLM04, or TGRLM05)".to_string())
        }
    }

    fn from_tcsknm03(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        let version = check_common_header(d, MAGIC, HEADER_SIZE, 2, "TCSKNM03")?;
        if rd_u32(d, 32) != 256 || rd_u32(d, 36) as usize != INDEX_ENTRY {
            return Err("Invalid TCSKNM03 header layout".to_string());
        }
        let (qbytes, step_div) = if version == 2 { (1, 1e9) } else { (2, 1e12) };
        let vocab_count = rd_u32(d, 28) as usize;
        let (vocab_offset, vocab_bytes) = (rd_off(d, 40, "Invalid TCSKNM03 vocab offset")?, rd_off(d, 48, "Invalid TCSKNM03 vocab size")?);
        let (unknown_id, bos_id, eos_id) = (rd_u16(d, 56), rd_u16(d, 58), rd_u16(d, 60));
        let vocab_end = check_bounds(vocab_offset, vocab_bytes, 1, HEADER_SIZE, d.len(), "Invalid TCSKNM03 vocab bounds")?;
        if vocab_count == 0
            || vocab_count > vocab_bytes / (2 + qbytes * 2)
            || vocab_count > usize::from(u16::MAX) + 1
            || [unknown_id, bos_id, eos_id].into_iter().any(|id| usize::from(id) >= vocab_count)
        {
            return Err("Invalid TCSKNM03 vocab count or special token IDs".to_string());
        }

        let mut dirs: [Vec<Bucket>; 4] = Default::default();
        for (o, dir_slot) in dirs.iter_mut().enumerate() {
            let dir_off = rd_off(d, 64 + o * 24, "Invalid TCSKNM03 directory offset")?;
            check_bounds(dir_off, 256, BUCKET_META, HEADER_SIZE, d.len(), "Invalid TCSKNM03 directory bounds")?;
            let min_block_bytes = (o + 1) * 2 + qbytes + 2;
            let mut v = Vec::with_capacity(256);
            for b in 0..256 {
                let p = dir_off + b * BUCKET_META;
                let (index_offset, index_count, block_count) = (rd_u64(d, p + 16), rd_u32(d, p + 24), rd_u32(d, p + 28));
                let index_off = usize::try_from(index_offset).map_err(|_| "Invalid TCSKNM03 bucket index offset".to_string())?;
                let min_idx_off = if index_count > 0 || index_off != 0 { HEADER_SIZE } else { 0 };
                check_bounds(index_off, index_count as usize, INDEX_ENTRY, min_idx_off, d.len(), "Invalid TCSKNM03 bucket index bounds")?;
                let min_blocks_bytes = (block_count as usize).checked_mul(min_block_bytes).ok_or_else(|| "Invalid TCSKNM03 block overflow".to_string())?;
                if min_blocks_bytes > d.len().saturating_sub(HEADER_SIZE)
                    || (index_count > 0 && HEADER_SIZE + min_blocks_bytes > index_off)
                {
                    return Err("Invalid TCSKNM03 bucket block bounds".to_string());
                }
                v.push(Bucket { index_offset, index_count, block_count });
            }
            *dir_slot = v;
        }

        let quant = parse_quant_table(d, 160, step_div);
        let vocab = parse_vocab_section(&d[vocab_offset..vocab_end], vocab_count, qbytes, unknown_id, quant[0], "TCSKNM03")?;
        Ok(Self { data, vocab_count, unknown_id, bos_id, eos_id, backend: FivegramBackend::Tcsknm03 { qbytes, dirs }, quant, vocab })
    }

    fn from_tgrlm04(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        check_common_header(d, MAGIC_TGRLM04, HEADER_SIZE_TGRLM04, 1, "TGRLM04")?;
        let vocab_count = rd_u32(d, 28) as usize;
        let (unknown_id, bos_id, eos_id, flags) = (rd_u16(d, 32), rd_u16(d, 34), rd_u16(d, 36), rd_u16(d, 38));
        if !(3..=65_535).contains(&vocab_count)
            || [unknown_id, bos_id, eos_id].into_iter().any(|id| usize::from(id) >= vocab_count)
            || flags != 0
        {
            return Err("Invalid TGRLM04 vocab/special/flags metadata".to_string());
        }
        let (vocab_offset, vocab_bytes) = (rd_off(d, 40, "Invalid TGRLM04 vocab offset")?, rd_off(d, 48, "Invalid TGRLM04 vocab size")?);
        let vocab_end = check_bounds(vocab_offset, vocab_bytes, 1, HEADER_SIZE_TGRLM04, d.len(), "Invalid TGRLM04 vocab bounds")?;
        if vocab_count > vocab_bytes / 4 {
            return Err("Invalid TGRLM04 vocab count vs vocab_bytes".to_string());
        }

        let ctx_counts: [usize; 4] = std::array::from_fn(|i| rd_u32(d, 56 + i * 4) as usize);
        let succ_counts: [usize; 4] = std::array::from_fn(|i| rd_u32(d, 72 + i * 4) as usize);
        if ctx_counts[0] != vocab_count {
            return Err("Invalid TGRLM04 ctx_counts[0] != vocab_count".to_string());
        }

        let check_csr = |off: usize, ctx_c: usize, max_last: usize| -> Result<(), String> {
            if ctx_c > 0 || off != 0 {
                let n = ctx_c.checked_add(1).ok_or_else(|| "TGRLM04 CSR overflow".to_string())?;
                check_bounds(off, n, 4, HEADER_SIZE_TGRLM04, d.len(), "Invalid TGRLM04 CSR bounds")?;
                if (rd_u32(d, off + ctx_c * 4) as usize) > max_last {
                    return Err("Invalid TGRLM04 CSR sentinel".to_string());
                }
            }
            Ok(())
        };

        let quant = parse_quant_table(d, 88, 1e9);
        let mut levels = [TrieLevel::default(); 4];
        for lvl in 0..4 {
            let base = 168 + lvl * 40;
            let (ctx_c, succ_c) = (ctx_counts[lvl], succ_counts[lvl]);
            let ext_tok_off = rd_off(d, base, "Invalid TGRLM04 ext_tok_offset")?;
            let bow_off = rd_off(d, base + 8, "Invalid TGRLM04 bow_offset")?;
            let succ_starts_off = rd_off(d, base + 16, "Invalid TGRLM04 succ_starts_offset")?;
            let child_starts_off = rd_off(d, base + 24, "Invalid TGRLM04 child_starts_offset")?;
            let succ_data_off = rd_off(d, base + 32, "Invalid TGRLM04 succ_data_offset")?;

            if lvl == 0 && ext_tok_off != 0 {
                return Err("Invalid TGRLM04 level 0 ext_tok_offset".to_string());
            } else if lvl > 0 && ctx_c > 0 {
                check_bounds(ext_tok_off, ctx_c, 2, HEADER_SIZE_TGRLM04, d.len(), "Invalid TGRLM04 ext_tok bounds")?;
            }
            if ctx_c > 0 {
                check_bounds(bow_off, ctx_c, 1, HEADER_SIZE_TGRLM04, d.len(), "Invalid TGRLM04 bow bounds")?;
            }
            check_csr(succ_starts_off, ctx_c, succ_c)?;
            if lvl == 3 && child_starts_off != 0 {
                return Err("Invalid TGRLM04 level 3 child_starts_offset".to_string());
            } else if lvl < 3 {
                check_csr(child_starts_off, ctx_c, ctx_counts[lvl + 1])?;
            }
            if succ_c > 0 {
                check_bounds(succ_data_off, succ_c, 3, HEADER_SIZE_TGRLM04, d.len(), "Invalid TGRLM04 succ_data bounds")?;
            }
            levels[lvl] = TrieLevel { ctx_count: ctx_c, succ_count: succ_c, ext_tok_off, bow_off, succ_starts_off, child_starts_off, succ_data_off };
        }

        let vocab = parse_vocab_section(&d[vocab_offset..vocab_end], vocab_count, 1, unknown_id, quant[0], "TGRLM04")?;
        Ok(Self { data, vocab_count, unknown_id, bos_id, eos_id, backend: FivegramBackend::Tgrlm04 { levels }, quant, vocab })
    }

    fn from_tgrlm05(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        check_common_header(d, MAGIC_TGRLM05, HEADER_SIZE_TGRLM05, 1, "TGRLM05")?;
        let vocab_count = rd_u32(d, 28) as usize;
        let (unknown_id, bos_id, eos_id, flags) = (rd_u16(d, 32), rd_u16(d, 34), rd_u16(d, 36), rd_u16(d, 38));
        if !(3..=65_535).contains(&vocab_count)
            || [unknown_id, bos_id, eos_id].into_iter().any(|id| usize::from(id) >= vocab_count)
            || flags != 0
        {
            return Err("Invalid TGRLM05 vocab/special/flags metadata".to_string());
        }
        let (vocab_offset, vocab_bytes) = (rd_off(d, 40, "Invalid TGRLM05 vocab offset")?, rd_off(d, 48, "Invalid TGRLM05 vocab size")?);
        let vocab_end = check_bounds(vocab_offset, vocab_bytes, 1, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 vocab bounds")?;
        if vocab_count > vocab_bytes / 4 {
            return Err("Invalid TGRLM05 vocab count vs vocab_bytes".to_string());
        }

        let ctx_counts: [usize; 4] = std::array::from_fn(|i| rd_u32(d, 56 + i * 4) as usize);
        let succ_counts: [usize; 4] = std::array::from_fn(|i| rd_u32(d, 72 + i * 4) as usize);
        if ctx_counts[0] != vocab_count {
            return Err("Invalid TGRLM05 ctx_counts[0] != vocab_count".to_string());
        }

        let quant = parse_quant_table(d, 88, 1e9);
        let mut prob_codebooks = Box::new([[0.0_f32; 64]; 4]);
        for (lvl, cb) in prob_codebooks.iter_mut().enumerate() {
            for (k, slot) in cb.iter_mut().enumerate() {
                let v = rd_f32(d, TGRLM05_CODEBOOKS_OFF + (lvl * 64 + k) * 4);
                if !v.is_finite() {
                    return Err("Invalid TGRLM05 non-finite probability codebook entry".to_string());
                }
                *slot = v;
            }
        }

        let mut levels = [SuccinctTrieLevel::default(); 4];
        for lvl in 0..4 {
            let base = TGRLM05_LEVEL_DESC_OFF + lvl * TGRLM05_LEVEL_DESC_BYTES;
            let (ctx_c, succ_c) = (ctx_counts[lvl], succ_counts[lvl]);
            let ext_tok_off = rd_off(d, base, "Invalid TGRLM05 ext_tok_offset")?;
            let bow_rank_off = rd_off(d, base + 8, "Invalid TGRLM05 bow_rank_offset")?;
            let bow_data_off = rd_off(d, base + 16, "Invalid TGRLM05 bow_data_offset")?;
            let succ_ckpt_off = rd_off(d, base + 24, "Invalid TGRLM05 succ_ckpt_offset")?;
            let succ_deg_off = rd_off(d, base + 32, "Invalid TGRLM05 succ_deg_offset")?;
            let succ_ovf_off = rd_off(d, base + 40, "Invalid TGRLM05 succ_ovf_offset")?;
            let child_ckpt_off = rd_off(d, base + 48, "Invalid TGRLM05 child_ckpt_offset")?;
            let child_deg_off = rd_off(d, base + 56, "Invalid TGRLM05 child_deg_offset")?;
            let child_ovf_off = rd_off(d, base + 64, "Invalid TGRLM05 child_ovf_offset")?;
            let succ_targets_off = rd_off(d, base + 72, "Invalid TGRLM05 succ_targets_offset")?;
            let succ_probs_off = rd_off(d, base + 80, "Invalid TGRLM05 succ_probs_offset")?;
            let bow_count = rd_u32(d, base + 88) as usize;
            let succ_ovf_count = rd_u32(d, base + 92) as usize;
            let child_ovf_count = rd_u32(d, base + 96) as usize;

            if lvl == 0 {
                if ext_tok_off != 0 {
                    return Err("Invalid TGRLM05 level 0 ext_tok_offset".to_string());
                }
            } else if ctx_c > 0 {
                check_bounds(ext_tok_off, ctx_c, 2, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 ext_tok bounds")?;
            } else if ext_tok_off != 0 {
                return Err("Invalid TGRLM05 empty level ext_tok_offset".to_string());
            }

            if bow_data_off == 0 {
                if bow_rank_off != 0 || bow_count != 0 {
                    return Err("Invalid TGRLM05 empty bow metadata".to_string());
                }
            } else if bow_rank_off != 0 {
                if ctx_c == 0 || bow_count == 0 || bow_count > ctx_c {
                    return Err("Invalid TGRLM05 sparse bow count".to_string());
                }
                let num_blocks = ctx_c.div_ceil(32);
                check_bounds(bow_rank_off, num_blocks, 8, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 bow_rank bounds")?;
                check_bounds(bow_data_off, bow_count, 1, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 bow_data bounds")?;
                let mut expected_cum = 0u64;
                for blk in 0..num_blocks {
                    let bm = rd_u32(d, bow_rank_off + blk * 8);
                    let cum = u64::from(rd_u32(d, bow_rank_off + blk * 8 + 4));
                    if cum != expected_cum {
                        return Err("Invalid TGRLM05 bow_rank cumulative offset".to_string());
                    }
                    if blk + 1 == num_blocks {
                        let rem = ctx_c & 31;
                        if rem != 0 && (bm & !((1u32 << rem) - 1)) != 0 {
                            return Err("Invalid TGRLM05 bow_rank trailing bits".to_string());
                        }
                    }
                    expected_cum += u64::from(bm.count_ones());
                }
                if expected_cum != bow_count as u64 {
                    return Err("Invalid TGRLM05 bow_rank total count mismatch".to_string());
                }
            } else {
                if ctx_c == 0 || bow_count != ctx_c {
                    return Err("Invalid TGRLM05 dense bow count".to_string());
                }
                check_bounds(bow_data_off, ctx_c, 1, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 dense bow bounds")?;
            }

            let succ_csr = validate_succinct_csr(d, ctx_c, succ_c, succ_ckpt_off, succ_deg_off, succ_ovf_off, succ_ovf_count, "succ")?;
            let child_csr = if lvl == 3 {
                if child_ckpt_off != 0 || child_deg_off != 0 || child_ovf_off != 0 || child_ovf_count != 0 {
                    return Err("Invalid TGRLM05 level 3 child CSR metadata".to_string());
                }
                SuccinctCsr::default()
            } else {
                validate_succinct_csr(d, ctx_c, ctx_counts[lvl + 1], child_ckpt_off, child_deg_off, child_ovf_off, child_ovf_count, "child")?
            };

            if succ_c > 0 {
                check_bounds(succ_targets_off, succ_c, 2, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 succ_targets bounds")?;
                let probs_bytes = succ_c.checked_mul(6).ok_or_else(|| "TGRLM05 succ_probs size overflow".to_string())?.div_ceil(8);
                check_bounds(succ_probs_off, probs_bytes, 1, HEADER_SIZE_TGRLM05, d.len(), "Invalid TGRLM05 succ_probs bounds")?;
            } else if succ_targets_off != 0 || succ_probs_off != 0 {
                return Err("Invalid TGRLM05 empty succ_targets/succ_probs offset".to_string());
            }

            levels[lvl] = SuccinctTrieLevel {
                ctx_count: ctx_c, ext_tok_off,
                bow_rank_off, bow_data_off, bow_count,
                succ_csr, child_csr, succ_targets_off, succ_probs_off,
            };
        }

        let lvl0_succ_starts = expand_succinct_csr_starts(d, &levels[0].succ_csr)?;
        let lvl0_child_starts = expand_succinct_csr_starts(d, &levels[0].child_csr)?;
        let vocab = parse_vocab_section(&d[vocab_offset..vocab_end], vocab_count, 1, unknown_id, quant[0], "TGRLM05")?;
        Ok(Self {
            data, vocab_count, unknown_id, bos_id, eos_id,
            backend: FivegramBackend::Tgrlm05 {
                levels: Box::new(levels), prob_codebooks, lvl0_succ_starts, lvl0_child_starts,
            },
            quant, vocab,
        })
    }

    #[inline]
    pub fn freq_rank(&self, cp: u32) -> usize { if cp < BMP_TABLE_LEN as u32 {
        let rank = self.vocab.bmp_freq_rank[cp as usize];
        if rank == u16::MAX { self.vocab.ext_freq_rank.get(&cp).map_or(usize::MAX, |&r| r as usize) } else { rank as usize }
    } else { self.vocab.ext_freq_rank.get(&cp).map_or(usize::MAX, |&r| r as usize) } }

    #[inline]
    pub fn cp_to_id(&self, cp: u32) -> u16 {
        if cp < BMP_TABLE_LEN as u32 { self.vocab.bmp_cp2id[cp as usize] } else { self.vocab.ext_cp2id.get(&cp).copied().unwrap_or(self.unknown_id) }
    }

    #[inline]
    pub fn is_known_cp(&self, cp: u32) -> bool { self.cp_to_id(cp) != self.unknown_id }

    #[inline]
    pub fn id_of(&self, cp: u32) -> u16 {
        match cp { BOS_CP => self.bos_id, EOS_CP => self.eos_id, _ => self.cp_to_id(cp) }
    }

    #[inline]
    fn unigram_log10_for(&self, target: u16) -> f64 {
        let raw = self.vocab.unigram_log10.get(target as usize).copied().unwrap_or(-8.0);
        if target == self.unknown_id { raw.min(UNK_LOG10_FLOOR) } else { raw }
    }

    #[inline]
    pub fn step_ln_prob(&self, h: &[u32], cp: u32) -> f64 { self.step_ln_prob_with_order(h, cp).0 }

    #[inline]
    pub fn step_ln_prob_with_order(&self, h: &[u32], cp: u32) -> (f64, u8) {
        let target = self.id_of(cp);
        let uni_order: u8 = if target == self.unknown_id { 0 } else { 1 };
        let n = h.len().min(4);
        let mut ids_full = [0u16; 4];
        for i in 0..n {
            ids_full[i] = self.id_of(h[h.len() - n + i]);
        }

        match &self.backend {
            FivegramBackend::Tcsknm03 { qbytes, dirs } => {
                let mut total_log10 = 0.0_f64;
                for ctx_len in (1..=n).rev() {
                    if let Some((p, bow, observed)) =
                        self.lookup_tcsknm03(*qbytes, dirs, ctx_len + 1, &ids_full[(n - ctx_len)..n], target)
                    {
                        if observed {
                            return ((total_log10 + p) * std::f64::consts::LN_10, (ctx_len + 1) as u8);
                        }
                        total_log10 += bow;
                    }
                }
                ((total_log10 + self.unigram_log10_for(target)) * std::f64::consts::LN_10, uni_order)
            }
            FivegramBackend::Tgrlm04 { levels } => {
                let mut best_log10 = self.unigram_log10_for(target);
                let mut matched_order = uni_order;
                if n == 0 {
                    return (best_log10 * std::f64::consts::LN_10, matched_order);
                }
                let d = self.data.as_slice();
                let mut node_idx = ids_full[n - 1] as usize;
                for lvl in 0..n {
                    let lm = &levels[lvl];
                    if node_idx >= lm.ctx_count {
                        break;
                    }
                    if let Some(hit) = csr_bsearch_u16(d, lm.ctx_count, lm.succ_starts_off, node_idx, lm.succ_data_off, lm.succ_count, 3, target) {
                        let q = self.quant[lvl + 1];
                        best_log10 = q.pmin + f64::from(d[lm.succ_data_off + hit * 3 + 2]) * q.pstep;
                        matched_order = (lvl + 2) as u8;
                    } else {
                        best_log10 += decode_backoff(u32::from(d[lm.bow_off + node_idx]), self.quant[lvl]);
                    }
                    if lvl + 1 == n || lvl == 3 {
                        break;
                    }
                    let nl = &levels[lvl + 1];
                    let Some(child) = csr_bsearch_u16(d, lm.ctx_count, lm.child_starts_off, node_idx, nl.ext_tok_off, nl.ctx_count, 2, ids_full[n - 2 - lvl]) else {
                        break;
                    };
                    node_idx = child;
                }
                (best_log10 * std::f64::consts::LN_10, matched_order)
            }
            FivegramBackend::Tgrlm05 { levels, prob_codebooks, lvl0_succ_starts, lvl0_child_starts } => {
                let mut best_log10 = self.unigram_log10_for(target);
                let mut matched_order = uni_order;
                if n == 0 {
                    return (best_log10 * std::f64::consts::LN_10, matched_order);
                }
                let d = self.data.as_slice();
                let mut node_idx = ids_full[n - 1] as usize;
                for lvl in 0..n {
                    let lm = &levels[lvl];
                    if node_idx >= lm.ctx_count {
                        break;
                    }
                    let succ_rng = if lvl == 0 {
                        let lo = lvl0_succ_starts[node_idx] as usize;
                        let hi = lvl0_succ_starts[node_idx + 1] as usize;
                        (lo < hi).then_some((lo, hi))
                    } else {
                        succinct_csr_range(d, &lm.succ_csr, node_idx)
                    };
                    if let Some(hit) = succ_rng
                        .and_then(|(lo, hi)| bsearch_u16_strided(d, lm.succ_targets_off, lo, hi, 2, target))
                    {
                        let q6 = read_u6_packed(d, lm.succ_probs_off, hit);
                        best_log10 = f64::from(prob_codebooks[lvl][q6]);
                        matched_order = (lvl + 2) as u8;
                    } else {
                        best_log10 += decode_tgrlm05_bow(d, lm, node_idx, self.quant[lvl]);
                    }
                    if lvl + 1 == n || lvl == 3 {
                        break;
                    }
                    let child_rng = if lvl == 0 {
                        let lo = lvl0_child_starts[node_idx] as usize;
                        let hi = lvl0_child_starts[node_idx + 1] as usize;
                        (lo < hi).then_some((lo, hi))
                    } else {
                        succinct_csr_range(d, &lm.child_csr, node_idx)
                    };
                    let nl = &levels[lvl + 1];
                    let Some(child) = child_rng
                        .and_then(|(lo, hi)| bsearch_u16_strided(d, nl.ext_tok_off, lo, hi, 2, ids_full[n - 2 - lvl]))
                    else {
                        break;
                    };
                    node_idx = child;
                }
                (best_log10 * std::f64::consts::LN_10, matched_order)
            }
        }
    }

    #[inline]
    pub fn step_ln_prob_cached(&self, history: &[u32], next_cp: u32, cache: &mut FivegramProbCache) -> f64 {
        self.step_ln_prob_cached_with_order(history, next_cp, cache).0
    }

    #[inline]
    pub fn step_ln_prob_cached_with_order(&self, history: &[u32], next_cp: u32, cache: &mut FivegramProbCache) -> (f64, u8) {
        let (hist, hist_len) = pack_history(history);
        let idx = cache.slot_index(hist, hist_len, next_cp);
        let entry = &cache.entries[idx];
        if entry.hist_len == hist_len && entry.hist == hist && entry.next_cp == next_cp {
            return (entry.val, entry.matched_order);
        }
        let (val, matched_order) = self.step_ln_prob_with_order(history, next_cp);
        cache.entries[idx] = ProbCacheEntry { hist, next_cp, hist_len, matched_order, val };
        (val, matched_order)
    }

    #[inline]
    pub fn has_bigram(&self, left_cp: u32, right_cp: u32) -> bool {
        let (l, r) = (self.id_of(left_cp), self.id_of(right_cp));
        if l == self.unknown_id || r == self.unknown_id {
            return false;
        }
        match &self.backend {
            FivegramBackend::Tcsknm03 { qbytes, dirs } => {
                matches!(self.lookup_tcsknm03(*qbytes, dirs, 2, &[l], r), Some((_, _, true)))
            }
            FivegramBackend::Tgrlm04 { levels } => {
                let lm = &levels[0];
                csr_bsearch_u16(self.data.as_slice(), lm.ctx_count, lm.succ_starts_off, l as usize, lm.succ_data_off, lm.succ_count, 3, r).is_some()
            }
            FivegramBackend::Tgrlm05 { levels, lvl0_succ_starts, .. } => {
                let idx = l as usize;
                if idx >= levels[0].ctx_count {
                    return false;
                }
                let lo = lvl0_succ_starts[idx] as usize;
                let hi = lvl0_succ_starts[idx + 1] as usize;
                lo < hi && bsearch_u16_strided(self.data.as_slice(), levels[0].succ_targets_off, lo, hi, 2, r).is_some()
            }
        }
    }

    fn lookup_tcsknm03(&self, qbytes: usize, dirs: &[Vec<Bucket>; 4], order: usize, ids: &[u16], target: u16) -> Option<(f64, f64, bool)> {
        let meta = &dirs[order - 2][(ids[0] as usize) % 256];
        if meta.block_count == 0 || meta.index_count == 0 {
            return None;
        }
        let (d, idx, ctx_len) = (self.data.as_slice(), meta.index_offset as usize, order - 1);
        let (mut lo, mut hi) = (0usize, meta.index_count as usize);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if cmp_u16_prefix(d, idx + mid * INDEX_ENTRY, ids, ctx_len) != Ordering::Greater { lo = mid + 1 } else { hi = mid }
        }
        if lo == 0 {
            return None;
        }
        let (entry, ip) = (lo - 1, idx + (lo - 1) * INDEX_ENTRY);
        let offset = usize::try_from(rd_u64(d, ip + 8)).ok()?;
        let finish = if entry + 1 < meta.index_count as usize { usize::try_from(rd_u64(d, ip + INDEX_ENTRY + 8)).ok()? } else { idx };
        if offset > finish || finish > d.len() {
            return None;
        }

        let (succ_bytes, block_hdr) = (2 + qbytes, ctx_len * 2 + qbytes + 2);
        let mut pos = offset;
        while pos + block_hdr <= finish {
            let cmp = cmp_u16_prefix(d, pos, ids, ctx_len);
            let bow_q = read_q(d, pos + ctx_len * 2, qbytes);
            let count = rd_u16(d, pos + ctx_len * 2 + qbytes) as usize;
            let succ = pos + block_hdr;
            let succ_end = count.checked_mul(succ_bytes).and_then(|n| succ.checked_add(n))?;
            if succ_end > finish {
                return None;
            }
            match cmp {
                Ordering::Equal => {
                    let bow = decode_backoff(bow_q, self.quant[order - 2]);
                    return Some(match bsearch_u16_strided(d, succ, 0, count, succ_bytes, target) {
                        Some(hit) => (decode_prob(d, succ + hit * succ_bytes + 2, qbytes, self.quant[order - 1]), bow, true),
                        None => (0.0, bow, false),
                    });
                }
                Ordering::Greater => return None,
                Ordering::Less => pos = succ_end,
            }
        }
        None
    }
}

#[cfg(test)]
pub(crate) type TestNgramBlock<'a> = (&'a [u16], u8, &'a [(u16, u8)]);

#[cfg(test)]
fn write_test_vocab(buf: &mut Vec<u8>, vocab: &[(&str, u8)]) -> (u64, u64) {
    let off = buf.len() as u64;
    for &(tok, qp) in vocab {
        buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
        buf.extend_from_slice(tok.as_bytes());
        buf.extend_from_slice(&[qp, 0]);
    }
    (off, (buf.len() as u64) - off)
}

#[cfg(test)]
fn write_test_quant(buf: &mut [u8], base: usize, quant_raw: &[(i32, u32, i32, u32); 5]) {
    for (i, &(pmin, pstep, bmin, bstep)) in quant_raw.iter().enumerate() {
        let p = base + i * 16;
        for (k, v) in [pmin as u32, pstep, bmin as u32, bstep].into_iter().enumerate() {
            buf[p + k * 4..p + (k + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

#[cfg(test)]
pub(crate) fn build_test_tcsknm03(vocab_entries: &[(&str, u8)], all_orders: [&[TestNgramBlock<'_>]; 4]) -> Vec<u8> {
    build_test_tcsknm03_with_quant(vocab_entries, all_orders, &[(-60_000_000, 20_000_000, -20_000_000, 10_000_000); 5])
}

#[cfg(test)]
pub(crate) fn build_test_tcsknm03_with_quant(vocab_entries: &[(&str, u8)], all_orders: [&[TestNgramBlock<'_>]; 4], quant_raw: &[(i32, u32, i32, u32); 5]) -> Vec<u8> {
    let mut tcs = vec![0u8; HEADER_SIZE];
    let (vocab_off, vocab_bytes) = write_test_vocab(&mut tcs, vocab_entries);
    let mut bucket_entries: [Vec<(usize, u64, u32, u32)>; 4] = Default::default();
    for (o, blocks) in all_orders.iter().enumerate() {
        let mut by_bucket: HashMap<usize, Vec<TestNgramBlock<'_>>> = HashMap::new();
        for &blk in *blocks {
            by_bucket.entry((blk.0[0] as usize) % 256).or_default().push(blk);
        }
        for (b, mut blks) in by_bucket {
            blks.sort_by(|a, c| a.0.cmp(c.0));
            let mut idx_entries: Vec<(&[u16], u64)> = Vec::with_capacity(blks.len());
            for &(ctx, bow_q, succs) in &blks {
                idx_entries.push((ctx, tcs.len() as u64));
                for &id in ctx {
                    tcs.extend_from_slice(&id.to_le_bytes());
                }
                tcs.push(bow_q);
                tcs.extend_from_slice(&(succs.len() as u16).to_le_bytes());
                for &(tid, pq) in succs {
                    tcs.extend_from_slice(&tid.to_le_bytes());
                    tcs.push(pq);
                }
            }
            let idx_off = tcs.len() as u64;
            for (ctx, off) in &idx_entries {
                for &id in *ctx {
                    tcs.extend_from_slice(&id.to_le_bytes());
                }
                tcs.resize(tcs.len() + (8 - ctx.len() * 2), 0);
                tcs.extend_from_slice(&off.to_le_bytes());
            }
            bucket_entries[o].push((b, idx_off, idx_entries.len() as u32, blks.len() as u32));
        }
    }

    let mut dir_offsets = [0u64; 4];
    for o in 0..4 {
        dir_offsets[o] = tcs.len() as u64;
        let start = tcs.len();
        tcs.resize(start + 256 * BUCKET_META, 0);
        for &(b, idx_off, idx_cnt, blk_cnt) in &bucket_entries[o] {
            let p = start + b * BUCKET_META;
            tcs[p + 16..p + 24].copy_from_slice(&idx_off.to_le_bytes());
            tcs[p + 24..p + 28].copy_from_slice(&idx_cnt.to_le_bytes());
            tcs[p + 28..p + 32].copy_from_slice(&blk_cnt.to_le_bytes());
        }
    }

    let total = tcs.len() as u64;
    tcs[0..8].copy_from_slice(MAGIC);
    for (off, v) in [(8, 2u32), (12, HEADER_SIZE as u32), (24, 5), (28, vocab_entries.len() as u32), (32, 256), (36, 16)] {
        tcs[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (off, v) in [(16, total), (40, vocab_off), (48, vocab_bytes)] {
        tcs[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    for (off, v) in [(56, 0u16), (58, 1), (60, 2)] {
        tcs[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    for (o, &doff) in dir_offsets.iter().enumerate() {
        tcs[64 + o * 24..72 + o * 24].copy_from_slice(&doff.to_le_bytes());
    }
    write_test_quant(&mut tcs, 160, quant_raw);
    tcs
}

#[cfg(test)]
mod tests {
    #[test]
    fn bmp_frequency_ranks_preserve_sentinel_boundary() {
        let mut vocab = Vec::new();
        for id in 0..65_536 {
            let token = match id { 65_534 => "甲", 65_535 => "乙", _ => "xx" };
            vocab.extend_from_slice(&(token.len() as u16).to_le_bytes());
            vocab.extend_from_slice(token.as_bytes());
            vocab.extend_from_slice(&[0; 4]);
        }
        let parsed = parse_vocab_section(&vocab, 65_536, 2, 0, Quant::default(), "test").unwrap();
        assert_eq!(parsed.bmp_freq_rank['甲' as usize], u16::MAX);
        assert_eq!(parsed.ext_freq_rank.get(&('甲' as u32)), Some(&65_535));
        assert_eq!(parsed.ext_freq_rank.get(&('乙' as u32)), Some(&65_536));
        assert!(!parsed.ext_freq_rank.contains_key(&('丙' as u32)));
    }

    use super::*;

    fn sample_v2_bytes() -> Vec<u8> {
        build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("我", 200), ("们", 180), ("\u{20000}", 120), ("的", 240)],
            [&[(&[3], 50, &[(4, 220), (5, 150)])], &[(&[1, 3], 40, &[(4, 240)])], &[], &[]],
        )
    }

    #[test]
    fn test_bmp_and_supplementary_cp_to_id_parity() {
        let lm = FivegramLm::from_bytes(sample_v2_bytes()).expect("synthetic fivegram should load");
        for (cp, exp) in [('我' as u32, 3), ('们' as u32, 4), ('的' as u32, 6), ('好' as u32, 0), (0, 0), (0xFFFF, 0), (0x20000, 5), (0x20001, 0), (0x10FFFF, 0)] {
            assert_eq!(lm.cp_to_id(cp), exp);
        }
        assert_eq!((lm.id_of(0x20000), lm.id_of(BOS_CP), lm.id_of(EOS_CP)), (5, 1, 2));
        assert!(lm.has_bigram('我' as u32, '们' as u32) && lm.has_bigram('我' as u32, 0x20000));
        assert!(!lm.has_bigram('我' as u32, '的' as u32));
    }

    #[test]
    fn test_prob_cache_bit_identical_to_uncached() {
        let lm = FivegramLm::from_bytes(sample_v2_bytes()).expect("synthetic fivegram should load");
        let mut cache = FivegramProbCache::with_capacity(16);
        assert_eq!(cache.capacity(), 16);

        let (wo, men, de, ext, unk) = ('我' as u32, '们' as u32, '的' as u32, 0x20000u32, '好' as u32);
        let queries: &[(&[u32], u32)] = &[
            (&[], wo), (&[0], wo), (&[wo], men), (&[wo], ext), (&[wo], de),
            (&[BOS_CP, wo], men), (&[BOS_CP, wo], de), (&[BOS_CP, wo, men, de], EOS_CP),
            (&[unk, BOS_CP, wo, men, de], EOS_CP), (&[ext, wo, men, de, unk], men),
        ];
        for pass in 0..3 {
            if pass == 2 { cache.clear(); }
            for &(hist, next_cp) in queries {
                assert_eq!(lm.step_ln_prob_cached(hist, next_cp, &mut cache).to_bits(), lm.step_ln_prob(hist, next_cp).to_bits());
            }
        }
    }

    #[test]
    fn test_corrupted_headers_return_err_without_panic_or_oom() {
        assert!(FivegramLm::from_bytes(b"TCSKNM03".to_vec()).is_err());
        assert!(FivegramLm::from_bytes(vec![0u8; HEADER_SIZE - 1]).is_err());

        let base = sample_v2_bytes();
        let (vocab_bytes, dir0, voff) = (rd_u64(&base, 48) as u32, rd_u64(&base, 64) as usize, rd_u64(&base, 40) as usize);
        for &(off, patch) in &[
            (28, u32::MAX.to_le_bytes().as_slice()), (28, &(vocab_bytes / 4 + 1).to_le_bytes()),
            (36, &8u32.to_le_bytes()), (56, &99u16.to_le_bytes()), (40, &16u64.to_le_bytes()),
            (40, &(base.len() as u64).to_le_bytes()), (40, &u64::MAX.to_le_bytes()),
            (64, &16u64.to_le_bytes()), (64, &u64::MAX.to_le_bytes()), (dir0 + 24, &u32::MAX.to_le_bytes()),
            (dir0 + 28, &u32::MAX.to_le_bytes()), (voff, &u16::MAX.to_le_bytes()),
        ] {
            let mut corrupt = base.clone();
            corrupt[off..off + patch.len()].copy_from_slice(patch);
            assert!(FivegramLm::from_bytes(corrupt).is_err());
        }
    }

    fn build_matched_tcsknm03_and_tgrlm04() -> (Vec<u8>, Vec<u8>) {
        let vocab_entries: &[(&str, u8)] = &[
            ("<unk>", 10), ("<s>", 20), ("</s>", 20), ("我", 200), ("们", 180), ("\u{20000}", 120), ("的", 240), ("家", 160),
        ];
        let quant_raw: [(i32, u32, i32, u32); 5] = [
            (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
            (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
            (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
            (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
            (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
        ];
        let o2: &[TestNgramBlock<'_>] = &[
            (&[1], 15, &[(3, 215)]), (&[3], 50, &[(4, 220), (5, 150)]), (&[4], 35, &[(6, 210)]),
            (&[6], 60, &[(7, 230)]), (&[7], 25, &[(2, 200)]),
        ];
        let o3: &[TestNgramBlock<'_>] = &[
            (&[1, 3], 40, &[(4, 240)]), (&[3, 4], 45, &[(6, 225)]), (&[4, 6], 55, &[(7, 235)]), (&[6, 7], 30, &[(2, 210)]),
        ];
        let o4: &[TestNgramBlock<'_>] = &[(&[1, 3, 4], 70, &[(6, 238)]), (&[3, 4, 6], 65, &[(7, 242)])];
        let o5: &[TestNgramBlock<'_>] = &[(&[1, 3, 4, 6], 80, &[(7, 250)])];
        let all_orders = [o2, o3, o4, o5];
        let tcs = build_test_tcsknm03_with_quant(vocab_entries, all_orders, &quant_raw);

        let vocab_count = vocab_entries.len();
        type Node = (Vec<u16>, u16, u8, Vec<(u16, u8)>);
        let mut level_nodes: [Vec<Node>; 4] = Default::default();
        let mut o2_map: HashMap<u16, (u8, Vec<(u16, u8)>)> =
            o2.iter().map(|&(ctx, bow, succs)| (ctx[0], (bow, succs.to_vec()))).collect();
        for id in 0..vocab_count {
            let (bow_q, succs) = o2_map.remove(&(id as u16)).unwrap_or((0, Vec::new()));
            level_nodes[0].push((vec![id as u16], 0, bow_q, succs));
        }

        let mut child_starts: [Vec<u32>; 3] = Default::default();
        for lvl in 1..4 {
            let mut by_parent: HashMap<usize, Vec<Node>> = HashMap::new();
            for &(ctx, bow_q, succs) in all_orders[lvl] {
                let p_idx = level_nodes[lvl - 1].iter().position(|n| n.0.as_slice() == &ctx[1..]).unwrap();
                by_parent.entry(p_idx).or_default().push((ctx.to_vec(), ctx[0], bow_q, succs.to_vec()));
            }
            child_starts[lvl - 1].push(0);
            for p_idx in 0..level_nodes[lvl - 1].len() {
                if let Some(mut children) = by_parent.remove(&p_idx) {
                    children.sort_by_key(|c| c.1);
                    level_nodes[lvl].extend(children);
                }
                child_starts[lvl - 1].push(level_nodes[lvl].len() as u32);
            }
        }

        let mut tgr = vec![0u8; HEADER_SIZE_TGRLM04];
        let (tgr_vocab_off, tgr_vocab_bytes) = write_test_vocab(&mut tgr, vocab_entries);
        let (mut ctx_counts, mut succ_counts, mut lvl_hdrs) = ([0u32; 4], [0u32; 4], [[0u64; 5]; 4]);
        for lvl in 0..4 {
            ctx_counts[lvl] = level_nodes[lvl].len() as u32;
            let ext_off = if lvl == 0 {
                0
            } else {
                let off = tgr.len() as u64;
                for n in &level_nodes[lvl] { tgr.extend_from_slice(&n.1.to_le_bytes()); }
                off
            };
            let bow_off = tgr.len() as u64;
            tgr.extend(level_nodes[lvl].iter().map(|n| n.2));
            let succ_starts_off = tgr.len() as u64;
            let mut cursor = 0u32;
            tgr.extend_from_slice(&cursor.to_le_bytes());
            for n in &level_nodes[lvl] {
                cursor += n.3.len() as u32;
                tgr.extend_from_slice(&cursor.to_le_bytes());
            }
            succ_counts[lvl] = cursor;
            let child_starts_off = if lvl == 3 {
                0
            } else {
                let off = tgr.len() as u64;
                for &v in &child_starts[lvl] { tgr.extend_from_slice(&v.to_le_bytes()); }
                off
            };
            let succ_data_off = tgr.len() as u64;
            for n in &level_nodes[lvl] {
                for &(tid, pq) in &n.3 {
                    tgr.extend_from_slice(&tid.to_le_bytes());
                    tgr.push(pq);
                }
            }
            lvl_hdrs[lvl] = [ext_off, bow_off, succ_starts_off, child_starts_off, succ_data_off];
        }

        let tgr_total = tgr.len() as u64;
        tgr[0..8].copy_from_slice(MAGIC_TGRLM04);
        for (off, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM04 as u32), (24, 5), (28, vocab_count as u32)] {
            tgr[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(16, tgr_total), (40, tgr_vocab_off), (48, tgr_vocab_bytes)] {
            tgr[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
            tgr[off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..4 {
            tgr[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            tgr[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        write_test_quant(&mut tgr, 88, &quant_raw);
        for (lvl, hdrs) in lvl_hdrs.iter().enumerate() {
            let base = 168 + lvl * 40;
            for (k, &v) in hdrs.iter().enumerate() {
                tgr[base + k * 8..base + (k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        (tcs, tgr)
    }

    #[test]
    fn test_tgrlm04_parity_with_tcsknm03_and_unk_floor() {
        let (tcs_bytes, tgr_bytes) = build_matched_tcsknm03_and_tgrlm04();
        let lm_tcs = FivegramLm::from_bytes(tcs_bytes).expect("TCSKNM03 should load");
        let lm_tgr = FivegramLm::from_bytes(tgr_bytes.clone()).expect("TGRLM04 should load");

        let (wo, men, ext, de, jia) = ('我' as u32, '们' as u32, 0x20000u32, '的' as u32, '家' as u32);
        let (unk_bmp, unk_ext) = ('好' as u32, 0x20B76u32);

        for &cp in &[wo, men, ext, de, jia, unk_bmp, unk_ext] {
            assert_eq!(lm_tgr.is_known_cp(cp), lm_tcs.is_known_cp(cp));
            assert_eq!(lm_tgr.freq_rank(cp), lm_tcs.freq_rank(cp));
        }
        assert!(lm_tgr.is_known_cp(wo) && lm_tgr.is_known_cp(ext));
        assert!(!lm_tgr.is_known_cp(unk_bmp) && !lm_tgr.is_known_cp(unk_ext));

        let expected_unk_ln = -9.8 * std::f64::consts::LN_10;
        for &u in &[unk_bmp, unk_ext] {
            assert!((lm_tcs.step_ln_prob(&[], u) - expected_unk_ln).abs() < 1e-12);
            assert!((lm_tgr.step_ln_prob(&[], u) - expected_unk_ln).abs() < 1e-12);
        }

        let all_cps = [BOS_CP, EOS_CP, wo, men, ext, de, jia, unk_bmp, unk_ext];
        for &l in &all_cps {
            for &r in &all_cps {
                assert_eq!(lm_tgr.has_bigram(l, r), lm_tcs.has_bigram(l, r));
            }
        }
        assert!(lm_tgr.has_bigram(wo, men) && lm_tgr.has_bigram(wo, ext));
        assert!(!lm_tgr.has_bigram(wo, de) && !lm_tgr.has_bigram(wo, unk_ext));

        let queries: &[(&[u32], u32)] = &[
            (&[], wo), (&[], ext), (&[], unk_ext),
            (&[wo], men), (&[wo], ext), (&[wo], de), (&[wo], unk_ext), (&[ext], wo),
            (&[BOS_CP, wo], men), (&[BOS_CP, wo], ext), (&[BOS_CP, wo], de), (&[BOS_CP, wo], unk_bmp),
            (&[jia, wo], men), (&[jia, wo], de),
            (&[BOS_CP, wo, men], de), (&[wo, men, de], jia), (&[BOS_CP, wo, men], jia), (&[jia, wo, men], de),
            (&[BOS_CP, wo, men, de], jia), (&[BOS_CP, wo, men, de], EOS_CP), (&[BOS_CP, wo, men, de], unk_ext),
            (&[jia, BOS_CP, wo, men, de], jia), (&[ext, jia, wo, men, de], jia), (&[men, de, jia], EOS_CP),
        ];

        let mut cache = FivegramProbCache::with_capacity(16);
        for _pass in 0..2 {
            for &(hist, target) in queries {
                let (p_tcs, ord_tcs) = lm_tcs.step_ln_prob_with_order(hist, target);
                let (p_tgr, ord_tgr) = lm_tgr.step_ln_prob_with_order(hist, target);
                assert_eq!(ord_tgr, ord_tcs);
                assert!((p_tgr - p_tcs).abs() < 1e-6);
                let (p_cached, ord_cached) = lm_tgr.step_ln_prob_cached_with_order(hist, target, &mut cache);
                assert_eq!((p_cached.to_bits(), ord_cached), (p_tgr.to_bits(), ord_tgr));
            }
        }

        assert!(FivegramLm::from_bytes(b"TGRLM04\0".to_vec()).is_err());
        let (ss0, vocab_c) = (rd_u64(&tgr_bytes, 168 + 16) as usize, rd_u32(&tgr_bytes, 28) as usize);
        for &(off, patch) in &[
            (8, 2u32.to_le_bytes().as_slice()), (56, &99u32.to_le_bytes()),
            (168 + 8, &u64::MAX.to_le_bytes()), (ss0 + vocab_c * 4, &9999u32.to_le_bytes()),
        ] {
            let mut corrupt = tgr_bytes.clone();
            corrupt[off..off + patch.len()].copy_from_slice(patch);
            assert!(FivegramLm::from_bytes(corrupt).is_err());
        }
    }

    #[allow(clippy::type_complexity)]
    fn build_matched_tgrlm04_and_tgrlm05_with_overflow() -> (Vec<u8>, Vec<u8>, Vec<String>) {
        // Build a vocab of 340 tokens (>= 300 successors on a single node to trigger CSR overflow,
        // spanning > 10 32-node blocks for both CSR and popcount-ranked bow).
        let mut vocab_strings: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into(), "我".into(), "们".into(), "\u{20000}".into(), "的".into(), "家".into()];
        for i in 0..332u32 {
            vocab_strings.push(char::from_u32(0x5000 + i).unwrap().to_string());
        }
        let vocab_entries: Vec<(&str, u8)> = vocab_strings.iter().enumerate().map(|(i, s)| {
            let qp = match i { 0 => 10, 1 => 20, 2 => 20, 3 => 200, 4 => 180, 5 => 120, 6 => 240, 7 => 160, _ => (30 + (i % 150)) as u8 };
            (s.as_str(), qp)
        }).collect();
        let quant_raw: [(i32, u32, i32, u32); 5] = [
            (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
            (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
            (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
            (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
            (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
        ];

        // Quantized prob values chosen from a 64-entry subset so TGRLM04 and TGRLM05 codebooks match bit-exactly (within f32).
        let mk_codebook = |lvl: usize| -> [f32; 64] {
            let (pmin_i, pstep_u, _, _) = quant_raw[lvl + 1];
            let (pmin, pstep) = (f64::from(pmin_i) / 1e7, f64::from(pstep_u) / 1e9);
            std::array::from_fn(|k| (pmin + f64::from((k * 4) as u32) * pstep) as f32)
        };
        let codebooks: [[f32; 64]; 4] = std::array::from_fn(mk_codebook);

        // Node 3 ("我") has 310 successors (triggers overflow >= 255 in block 0!).
        // Node 4 ("们") and Node 6 ("的") sit AFTER node 3 in block 0; Node 35 sits in block 1!
        let mut succ_wo: Vec<(u16, u8)> = Vec::new();
        for tid in 4u16..314u16 {
            let q6 = ((tid as usize * 7) % 64) as u8;
            succ_wo.push((tid, q6 * 4));
        }
        let succ_bos: Vec<(u16, u8)> = vec![(3, 40 * 4), (35, 30 * 4)];
        let succ_men: Vec<(u16, u8)> = vec![(6, 52 * 4)];
        let succ_de: Vec<(u16, u8)> = vec![(7, 56 * 4)];
        let succ_jia: Vec<(u16, u8)> = vec![(2, 48 * 4)];
        let succ_35: Vec<(u16, u8)> = vec![(36, 44 * 4)];
        // Node 5 ("\u{20000}") has 0 successors and bow == 0 (childless & bow == 0!).

        let o2_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1], 15, succ_bos),
            (vec![3], 50, succ_wo),
            (vec![4], 35, succ_men),
            (vec![6], 60, succ_de),
            (vec![7], 25, succ_jia),
            (vec![35], 20, succ_35),
        ];
        // Note: on lvl 1, only 4 contexts exist, one with bow == 0 (childless bow == 0).
        let o3_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1, 3], 40, vec![(4, 60 * 4)]),
            (vec![3, 4], 45, vec![(6, 55 * 4)]),
            (vec![4, 6], 55, vec![(7, 58 * 4)]),
            (vec![6, 7], 0, vec![(2, 50 * 4)]),
        ];
        let o4_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1, 3, 4], 70, vec![(6, 59 * 4)]),
            (vec![3, 4, 6], 65, vec![(7, 61 * 4)]),
        ];
        let o5_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1, 3, 4, 6], 80, vec![(7, 62 * 4)]),
        ];
        let all_orders = [&o2_blocks, &o3_blocks, &o4_blocks, &o5_blocks];

        let vocab_count = vocab_entries.len();
        type Node = (Vec<u16>, u16, u8, Vec<(u16, u8)>);
        let mut level_nodes: [Vec<Node>; 4] = Default::default();
        let mut o2_map: HashMap<u16, (u8, Vec<(u16, u8)>)> =
            o2_blocks.iter().map(|(ctx, bow, succs)| (ctx[0], (*bow, succs.clone()))).collect();
        for id in 0..vocab_count {
            let (bow_q, succs) = o2_map.remove(&(id as u16)).unwrap_or((0, Vec::new()));
            level_nodes[0].push((vec![id as u16], 0, bow_q, succs));
        }
        let mut child_starts: [Vec<u32>; 3] = Default::default();
        for lvl in 1..4 {
            let mut by_parent: HashMap<usize, Vec<Node>> = HashMap::new();
            for (ctx, bow_q, succs) in all_orders[lvl] {
                let p_idx = level_nodes[lvl - 1].iter().position(|n| n.0.as_slice() == &ctx[1..]).unwrap();
                by_parent.entry(p_idx).or_default().push((ctx.clone(), ctx[0], *bow_q, succs.clone()));
            }
            child_starts[lvl - 1].push(0);
            for p_idx in 0..level_nodes[lvl - 1].len() {
                if let Some(mut children) = by_parent.remove(&p_idx) {
                    children.sort_by_key(|c| c.1);
                    level_nodes[lvl].extend(children);
                }
                child_starts[lvl - 1].push(level_nodes[lvl].len() as u32);
            }
        }

        // 1. Serialize TGRLM04
        let mut tgr4 = vec![0u8; HEADER_SIZE_TGRLM04];
        let (v4_off, v4_bytes) = write_test_vocab(&mut tgr4, &vocab_entries);
        let (mut ctx_counts, mut succ_counts, mut lvl4_hdrs) = ([0u32; 4], [0u32; 4], [[0u64; 5]; 4]);
        for lvl in 0..4 {
            ctx_counts[lvl] = level_nodes[lvl].len() as u32;
            let ext_off = if lvl == 0 { 0 } else {
                let off = tgr4.len() as u64;
                for n in &level_nodes[lvl] { tgr4.extend_from_slice(&n.1.to_le_bytes()); }
                off
            };
            let bow_off = tgr4.len() as u64;
            tgr4.extend(level_nodes[lvl].iter().map(|n| n.2));
            let succ_starts_off = tgr4.len() as u64;
            let mut cursor = 0u32;
            tgr4.extend_from_slice(&cursor.to_le_bytes());
            for n in &level_nodes[lvl] {
                cursor += n.3.len() as u32;
                tgr4.extend_from_slice(&cursor.to_le_bytes());
            }
            succ_counts[lvl] = cursor;
            let child_starts_off = if lvl == 3 { 0 } else {
                let off = tgr4.len() as u64;
                for &v in &child_starts[lvl] { tgr4.extend_from_slice(&v.to_le_bytes()); }
                off
            };
            let succ_data_off = tgr4.len() as u64;
            for n in &level_nodes[lvl] {
                for &(tid, pq) in &n.3 {
                    tgr4.extend_from_slice(&tid.to_le_bytes());
                    tgr4.push(pq);
                }
            }
            lvl4_hdrs[lvl] = [ext_off, bow_off, succ_starts_off, child_starts_off, succ_data_off];
        }
        let tgr4_total = tgr4.len() as u64;
        tgr4[0..8].copy_from_slice(MAGIC_TGRLM04);
        for (off, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM04 as u32), (24, 5), (28, vocab_count as u32)] {
            tgr4[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(16, tgr4_total), (40, v4_off), (48, v4_bytes)] {
            tgr4[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
            tgr4[off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..4 {
            tgr4[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            tgr4[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        write_test_quant(&mut tgr4, 88, &quant_raw);
        for (lvl, hdrs) in lvl4_hdrs.iter().enumerate() {
            let base = 168 + lvl * 40;
            for (k, &v) in hdrs.iter().enumerate() {
                tgr4[base + k * 8..base + (k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
        }

        // 2. Serialize TGRLM05
        let align4 = |buf: &mut Vec<u8>| {
            while !buf.len().is_multiple_of(4) { buf.push(0); }
        };
        let write_succinct_csr = |buf: &mut Vec<u8>, degs: &[u32]| -> (u64, u64, u64, u32) {
            if degs.is_empty() { return (0, 0, 0, 0); }
            let n_blks = degs.len().div_ceil(32);
            align4(buf);
            let ckpt_off = buf.len() as u64;
            let mut cum = 0u32;
            buf.extend_from_slice(&cum.to_le_bytes());
            for blk in 0..n_blks {
                let s = blk * 32;
                let e = (s + 32).min(degs.len());
                for &dg in &degs[s..e] { cum += dg; }
                buf.extend_from_slice(&cum.to_le_bytes());
            }
            align4(buf);
            let deg_off = buf.len() as u64;
            let mut ovfs: Vec<(u32, u32)> = Vec::new();
            for (i, &dg) in degs.iter().enumerate() {
                if dg < 255 {
                    buf.push(dg as u8);
                } else {
                    buf.push(255);
                    ovfs.push((i as u32, dg));
                }
            }
            let ovf_off = if ovfs.is_empty() { 0 } else {
                align4(buf);
                let off = buf.len() as u64;
                for (n, dg) in &ovfs {
                    buf.extend_from_slice(&n.to_le_bytes());
                    buf.extend_from_slice(&dg.to_le_bytes());
                }
                off
            };
            (ckpt_off, deg_off, ovf_off, ovfs.len() as u32)
        };

        let mut tgr5 = vec![0u8; HEADER_SIZE_TGRLM05];
        let (v5_off, v5_bytes) = write_test_vocab(&mut tgr5, &vocab_entries);
        let mut lvl5_descs = [[0u8; TGRLM05_LEVEL_DESC_BYTES]; 4];
        for lvl in 0..4 {
            let ctx_c = level_nodes[lvl].len();
            let ext_off = if lvl == 0 || ctx_c == 0 { 0 } else {
                align4(&mut tgr5);
                let off = tgr5.len() as u64;
                for n in &level_nodes[lvl] { tgr5.extend_from_slice(&n.1.to_le_bytes()); }
                off
            };

            // Use sparse popcount-ranked bow on lvl 0 & 1 (testing both multi-block and partial-block!),
            // dense bow on lvl 2 & 3.
            let bows: Vec<u8> = level_nodes[lvl].iter().map(|n| n.2).collect();
            let nz_count = bows.iter().filter(|&&b| b != 0).count();
            let (bow_rank_off, bow_data_off, bow_count) = if nz_count == 0 {
                (0u64, 0u64, 0u32)
            } else if lvl <= 1 {
                let n_blks = ctx_c.div_ceil(32);
                align4(&mut tgr5);
                let r_off = tgr5.len() as u64;
                let mut cum = 0u32;
                let mut dense_nz = Vec::with_capacity(nz_count);
                for blk in 0..n_blks {
                    let mut bm = 0u32;
                    for bit in 0..32 {
                        let idx = blk * 32 + bit;
                        if idx < ctx_c && bows[idx] != 0 {
                            bm |= 1u32 << bit;
                            dense_nz.push(bows[idx]);
                        }
                    }
                    tgr5.extend_from_slice(&bm.to_le_bytes());
                    tgr5.extend_from_slice(&cum.to_le_bytes());
                    cum += bm.count_ones();
                }
                align4(&mut tgr5);
                let d_off = tgr5.len() as u64;
                tgr5.extend_from_slice(&dense_nz);
                (r_off, d_off, dense_nz.len() as u32)
            } else {
                align4(&mut tgr5);
                let d_off = tgr5.len() as u64;
                tgr5.extend_from_slice(&bows);
                (0u64, d_off, ctx_c as u32)
            };

            let succ_degs: Vec<u32> = level_nodes[lvl].iter().map(|n| n.3.len() as u32).collect();
            let (sc_off, sd_off, so_off, so_cnt) = write_succinct_csr(&mut tgr5, &succ_degs);
            let (cc_off, cd_off, co_off, co_cnt) = if lvl == 3 {
                (0, 0, 0, 0)
            } else {
                let c_degs: Vec<u32> = child_starts[lvl].windows(2).map(|w| w[1] - w[0]).collect();
                write_succinct_csr(&mut tgr5, &c_degs)
            };

            let mut all_tids: Vec<u16> = Vec::new();
            let mut all_q6: Vec<u8> = Vec::new();
            for n in &level_nodes[lvl] {
                for &(tid, pq) in &n.3 {
                    all_tids.push(tid);
                    all_q6.push(pq / 4);
                }
            }
            let (st_off, sp_off) = if all_tids.is_empty() { (0, 0) } else {
                align4(&mut tgr5);
                let t_off = tgr5.len() as u64;
                for &tid in &all_tids { tgr5.extend_from_slice(&tid.to_le_bytes()); }
                align4(&mut tgr5);
                let p_off = tgr5.len() as u64;
                let n_bytes = (all_q6.len() * 6).div_ceil(8);
                let mut packed = vec![0u8; n_bytes];
                for (idx, &q6) in all_q6.iter().enumerate() {
                    let bit_pos = idx * 6;
                    let byte_off = bit_pos >> 3;
                    let shift = bit_pos & 7;
                    packed[byte_off] |= (q6 & 0x3F) << shift;
                    if shift > 2 {
                        packed[byte_off + 1] |= (q6 & 0x3F) >> (8 - shift);
                    }
                }
                tgr5.extend_from_slice(&packed);
                (t_off, p_off)
            };

            let desc = &mut lvl5_descs[lvl];
            for (k, v) in [ext_off, bow_rank_off, bow_data_off, sc_off, sd_off, so_off, cc_off, cd_off, co_off, st_off, sp_off].into_iter().enumerate() {
                desc[k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            for (k, v) in [bow_count, so_cnt, co_cnt].into_iter().enumerate() {
                desc[88 + k * 4..92 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let tgr5_total = tgr5.len() as u64;
        tgr5[0..8].copy_from_slice(MAGIC_TGRLM05);
        for (off, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM05 as u32), (24, 5), (28, vocab_count as u32)] {
            tgr5[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(16, tgr5_total), (40, v5_off), (48, v5_bytes)] {
            tgr5[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
            tgr5[off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..4 {
            tgr5[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            tgr5[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        write_test_quant(&mut tgr5, 88, &quant_raw);
        for (lvl, cb) in codebooks.iter().enumerate() {
            for (k, &v) in cb.iter().enumerate() {
                let off = TGRLM05_CODEBOOKS_OFF + (lvl * 64 + k) * 4;
                tgr5[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        for (lvl, desc) in lvl5_descs.iter().enumerate() {
            let off = TGRLM05_LEVEL_DESC_OFF + lvl * TGRLM05_LEVEL_DESC_BYTES;
            tgr5[off..off + TGRLM05_LEVEL_DESC_BYTES].copy_from_slice(desc);
        }
        (tgr4, tgr5, vocab_strings)
    }

    #[test]
    fn test_tgrlm05_parity_with_tgrlm04_overflow_sparse_bow_and_corruption() {
        let (tgr4_bytes, tgr5_bytes, vocab_strings) = build_matched_tgrlm04_and_tgrlm05_with_overflow();
        let lm4 = FivegramLm::from_bytes(tgr4_bytes).expect("TGRLM04 should load");
        let lm5 = FivegramLm::from_bytes(tgr5_bytes.clone()).expect("TGRLM05 should load");
        assert_eq!(lm5.format_tag(), "TGRLM05");
        if let FivegramBackend::Tgrlm05 { levels, lvl0_succ_starts, .. } = &lm5.backend {
            let d = lm5.data.as_slice();
            for node in 0..levels[0].ctx_count {
                let lo = lvl0_succ_starts[node] as usize;
                let hi = lvl0_succ_starts[node + 1] as usize;
                let expected = (lo < hi).then_some((lo, hi));
                assert_eq!(succinct_csr_range(d, &levels[0].succ_csr, node), expected, "succinct_csr_range mismatch at node {node}");
            }
        }

        let (wo, men, ext, de, jia) = ('我' as u32, '们' as u32, 0x20000u32, '的' as u32, '家' as u32);
        let c35 = vocab_strings[35].chars().next().unwrap() as u32;
        let c36 = vocab_strings[36].chars().next().unwrap() as u32;
        let c310 = vocab_strings[310].chars().next().unwrap() as u32;
        let c330 = vocab_strings[330].chars().next().unwrap() as u32;
        let (unk_bmp, unk_ext) = ('好' as u32, 0x20B76u32);

        for &cp in &[wo, men, ext, de, jia, c35, c36, c310, c330, unk_bmp, unk_ext] {
            assert_eq!(lm5.is_known_cp(cp), lm4.is_known_cp(cp));
            assert_eq!(lm5.freq_rank(cp), lm4.freq_rank(cp));
        }
        assert!(lm5.is_known_cp(ext) && !lm5.is_known_cp(unk_ext));

        // Verify has_bigram across overflow node ("我"), post-overflow sibling ("们"), childless node ("\u{20000}"), and block-1 node (c35).
        let check_cps = [BOS_CP, EOS_CP, wo, men, ext, de, jia, c35, c36, c310, c330, unk_bmp, unk_ext];
        for &l in &check_cps {
            for &r in &check_cps {
                assert_eq!(lm5.has_bigram(l, r), lm4.has_bigram(l, r), "has_bigram mismatch for ({l:#x}, {r:#x})");
            }
        }
        assert!(lm5.has_bigram(wo, c310) && !lm5.has_bigram(wo, c330) && !lm5.has_bigram(ext, wo));
        assert!(lm5.has_bigram(men, de) && lm5.has_bigram(c35, c36));

        let queries: &[(&[u32], u32)] = &[
            (&[], wo), (&[], ext), (&[], unk_ext),
            (&[wo], men), (&[wo], ext), (&[wo], c310), (&[wo], c330), (&[wo], unk_ext),
            (&[men], de), (&[men], c35), (&[ext], wo), (&[c35], c36), (&[c35], wo),
            (&[BOS_CP, wo], men), (&[BOS_CP, wo], c310), (&[BOS_CP, wo], de),
            (&[de, jia], EOS_CP), (&[de, jia], wo), // childless bow == 0 at lvl 1
            (&[BOS_CP, wo, men], de), (&[wo, men, de], jia), (&[BOS_CP, wo, men], jia),
            (&[BOS_CP, wo, men, de], jia), (&[BOS_CP, wo, men, de], EOS_CP), (&[BOS_CP, wo, men, de], unk_ext),
            (&[jia, BOS_CP, wo, men, de], jia), (&[ext, jia, wo, men, de], jia),
        ];

        let mut cache = FivegramProbCache::with_capacity(32);
        for _pass in 0..2 {
            for &(hist, target) in queries {
                let (p4, o4) = lm4.step_ln_prob_with_order(hist, target);
                let (p5, o5) = lm5.step_ln_prob_with_order(hist, target);
                assert_eq!(o5, o4, "order mismatch on hist={hist:?} target={target:#x}");
                assert!((p5 - p4).abs() < 1e-5, "prob mismatch: p5={p5} p4={p4} on hist={hist:?} target={target:#x}");
                let (pc, oc) = lm5.step_ln_prob_cached_with_order(hist, target, &mut cache);
                assert_eq!((pc.to_bits(), oc), (p5.to_bits(), o5));
            }
        }

        // Corruption / fuzz checks: must return Err without panic or OOM.
        assert!(FivegramLm::from_bytes(b"TGRLM05\0".to_vec()).is_err());
        assert!(FivegramLm::from_bytes(vec![0u8; HEADER_SIZE_TGRLM05 - 1]).is_err());

        let lvl0 = TGRLM05_LEVEL_DESC_OFF;
        let lvl3 = TGRLM05_LEVEL_DESC_OFF + 3 * TGRLM05_LEVEL_DESC_BYTES;
        let bow_rank0 = rd_u64(&tgr5_bytes, lvl0 + 8) as usize;
        let succ_ckpt0 = rd_u64(&tgr5_bytes, lvl0 + 24) as usize;
        let succ_ovf0 = rd_u64(&tgr5_bytes, lvl0 + 40) as usize;
        let n_blks0 = vocab_strings.len().div_ceil(32);

        let patches: &[(usize, &[u8])] = &[
            (8, &2u32.to_le_bytes()),                           // bad version
            (12, &384u32.to_le_bytes()),                        // bad header size
            (38, &1u16.to_le_bytes()),                          // non-zero flags
            (56, &99u32.to_le_bytes()),                         // ctx_counts[0] != vocab_count
            (TGRLM05_CODEBOOKS_OFF, &f32::NAN.to_le_bytes()),   // NaN codebook
            (TGRLM05_CODEBOOKS_OFF + 4, &f32::INFINITY.to_le_bytes()),
            (lvl0, &1664u64.to_le_bytes()),                     // lvl 0 ext_tok != 0
            (lvl0 + 8, &u64::MAX.to_le_bytes()),                // bad bow_rank_off
            (lvl0 + 16, &u64::MAX.to_le_bytes()),               // bad bow_data_off
            (lvl0 + 88, &9999u32.to_le_bytes()),                // bad bow_count
            (bow_rank0 + 4, &1u32.to_le_bytes()),               // bad bow_rank cum_0 != 0
            (bow_rank0 + (n_blks0 - 1) * 8, &u32::MAX.to_le_bytes()), // bad trailing bits
            (succ_ckpt0, &1u32.to_le_bytes()),                  // ckpt[0] != 0
            (succ_ckpt0 + n_blks0 * 4, &9999u32.to_le_bytes()), // ckpt sentinel mismatch
            (succ_ovf0 + 4, &100u32.to_le_bytes()),             // overflow exact_deg < 255
            (succ_ovf0, &9999u32.to_le_bytes()),                // overflow node_idx >= ctx_count
            (lvl3 + 48, &1664u64.to_le_bytes()),                // lvl 3 non-zero child_ckpt_off
            (lvl0 + 72, &u64::MAX.to_le_bytes()),               // bad succ_targets_off
            (lvl0 + 80, &u64::MAX.to_le_bytes()),               // bad succ_probs_off
        ];
        for &(off, patch) in patches {
            let mut corrupt = tgr5_bytes.clone();
            corrupt[off..off + patch.len()].copy_from_slice(patch);
            assert!(FivegramLm::from_bytes(corrupt).is_err(), "expected Err for corruption at offset {off}");
        }
    }
}
