//! Safe, zero-copy `mmap`-backed 5-gram binary reader (`#![forbid(unsafe_code)]`)
//! supporting `TCSKNM03` (v1/v2), `TGRLM04`, `TGRLM05`, and `TGRLM06` Succinct Reverse-History Context Trie formats.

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
const MAGIC_TGRLM06: &[u8; 8] = b"TGRLM06\0";
const HEADER_SIZE_TGRLM06: usize = 1664;
const TGRLM05_CODEBOOKS_OFF: usize = 168;
const TGRLM05_LEVEL_DESC_OFF: usize = 1192;
const TGRLM05_LEVEL_DESC_BYTES: usize = 112;
const TGRLM06_EXT_PAL_OFFS_OFF: usize = 1640;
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

/// Pre-resolved reverse-history context handle for amortized 5-gram scoring across
/// sibling candidate transitions from the same beam node.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResolvedFgCtx {
    bows: [f64; 4],
    total_bow: f64,
    succ_bit_base: [usize; 3],
    succ_lo: [u32; 4],
    succ_hi: [u32; 4],
    hist: [u32; 4],
    root_w_bits: u8,
    depth: u8,
    hist_len: u8,
}

impl ResolvedFgCtx {
    /// Number of matched reverse-history trie levels (`0..=4`).
    #[inline]
    pub fn depth(&self) -> u8 {
        self.depth
    }

    /// Number of packed history codepoints (`0..=4`).
    #[inline]
    pub fn hist_len(&self) -> u8 {
        self.hist_len
    }

    /// Most recent codepoint in the packed history, if non-empty.
    #[inline]
    pub fn last_hist_cp(&self) -> Option<u32> {
        (self.hist_len > 0).then(|| self.hist[self.hist_len as usize - 1])
    }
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
    Tgrlm06 {
        levels: Box<[SuccinctTrieLevel; 4]>,
        prob_codebooks: Box<[[f32; 64]; 4]>,
        lvl0_succ_starts: Box<[u32]>,
        lvl0_child_starts: Box<[u32]>,
        lvl0_rank_bits: Box<[u8]>,
        root_bit_delta: [Box<[i64]>; 3],
        ext_bits: [u8; 3],
        ext_to_pal: [Option<Box<[u16]>>; 3],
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

#[inline]
fn decode_single_utf8_cp(tok: &[u8]) -> Option<u32> {
    match tok.len() {
        3 => {
            let (b0, b1, b2) = (tok[0], tok[1], tok[2]);
            if (b0 & 0xF0) == 0xE0 && (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
                let cp = (u32::from(b0 & 0x0F) << 12)
                    | (u32::from(b1 & 0x3F) << 6)
                    | u32::from(b2 & 0x3F);
                (cp >= 0x800 && !(0xD800..=0xDFFF).contains(&cp)).then_some(cp)
            } else {
                None
            }
        }
        1 => (tok[0] < 0x80).then_some(u32::from(tok[0])),
        2 => {
            let (b0, b1) = (tok[0], tok[1]);
            ((0xC2..=0xDF).contains(&b0) && (b1 & 0xC0) == 0x80)
                .then_some((u32::from(b0 & 0x1F) << 6) | u32::from(b1 & 0x3F))
        }
        4 => {
            let (b0, b1, b2, b3) = (tok[0], tok[1], tok[2], tok[3]);
            if (0xF0..=0xF4).contains(&b0)
                && (b1 & 0xC0) == 0x80
                && (b2 & 0xC0) == 0x80
                && (b3 & 0xC0) == 0x80
            {
                let cp = (u32::from(b0 & 0x07) << 18)
                    | (u32::from(b1 & 0x3F) << 12)
                    | (u32::from(b2 & 0x3F) << 6)
                    | u32::from(b3 & 0x3F);
                (0x10000..=0x10FFFF).contains(&cp).then_some(cp)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn record_freq_rank(
    cp: u32,
    r1: usize,
    bmp_freq_rank: &mut [u16; BMP_TABLE_LEN],
    ext_freq_rank: &mut HashMap<u32, u32>,
) {
    if cp < BMP_TABLE_LEN as u32 {
        bmp_freq_rank[cp as usize] = u16::try_from(r1).unwrap_or(u16::MAX);
        // The largest supported vocabulary can place a BMP token at the
        // sentinel rank (or one above it). Preserve those two ranks too.
        if r1 >= u16::MAX as usize {
            ext_freq_rank.insert(cp, r1 as u32);
        }
    } else {
        ext_freq_rank.insert(cp, r1 as u32);
    }
}

fn parse_vocab_section(vb: &[u8], vocab_count: usize, qbytes: usize, unknown_id: u16, quant0: Quant, label: &str) -> Result<ParsedVocab, String> {
    let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> =
        vec![unknown_id; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
    let mut ext_cp2id = HashMap::new();
    let mut id2cp: Vec<u32> = Vec::with_capacity(vocab_count);
    let mut unigram_log10 = Vec::with_capacity(vocab_count);
    let mut id_qp: Vec<u8> = if qbytes == 1 { Vec::with_capacity(vocab_count) } else { Vec::new() };
    let mut qp_counts = [0u32; 256];
    let vblen = vb.len();
    let trailing = qbytes * 2;
    let mut pos = 0usize;

    for id in 0..vocab_count {
        if vblen.saturating_sub(pos) < 2 {
            return Err(format!("Truncated {label} vocab entry"));
        }
        let tok_len = rd_u16(vb, pos) as usize;
        let len_end = pos + 2;
        if tok_len > vblen - len_end || vblen - len_end - tok_len < trailing {
            return Err(format!("Truncated {label} vocab entry"));
        }
        let token_end = len_end + tok_len;
        if qbytes == 1 {
            let qp_b = vb[token_end];
            unigram_log10.push(quant0.pmin + f64::from(qp_b) * quant0.pstep);
            id_qp.push(qp_b);
            qp_counts[usize::from(qp_b)] += 1;
        } else {
            unigram_log10.push(decode_prob(vb, token_end, qbytes, quant0));
        }
        if let Some(cp) = decode_single_utf8_cp(&vb[len_end..token_end]) {
            if cp < BMP_TABLE_LEN as u32 {
                bmp_cp2id[cp as usize] = id as u16;
            } else {
                ext_cp2id.insert(cp, id as u16);
            }
            id2cp.push(cp);
        } else {
            id2cp.push(u32::MAX);
        }
        pos = token_end + trailing;
    }

    let mut bmp_freq_rank: Box<[u16; BMP_TABLE_LEN]> = vec![u16::MAX; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
    let mut ext_freq_rank = HashMap::new();
    let strictly_monotonic_u8 = qbytes == 1
        && quant0.pmin.is_finite()
        && quant0.pstep.is_finite()
        && quant0.pstep > 0.0
        && quant0.pstep > quant0.pmin.abs().max((quant0.pmin + 255.0 * quant0.pstep).abs()) * f64::EPSILON;

    if strictly_monotonic_u8 {
        // O(V) 256-bucket stable descending rank assignment by `qp_b: u8`, bit-exact with
        // stable descending `unigram_log10` sort whenever `pstep` resolves every step cleanly.
        let mut bucket_rank = [0u32; 256];
        let mut cur = 1u32;
        for q in (0..256).rev() {
            bucket_rank[q] = cur;
            cur += qp_counts[q];
        }
        for (id, &q) in id_qp.iter().enumerate() {
            let slot = usize::from(q);
            let r1 = bucket_rank[slot] as usize;
            bucket_rank[slot] += 1;
            let cp = id2cp[id];
            if cp != u32::MAX {
                record_freq_rank(cp, r1, &mut bmp_freq_rank, &mut ext_freq_rank);
            }
        }
    } else if quant0.pmin.is_finite() && quant0.pstep == 0.0 {
        for (id, &cp) in id2cp.iter().enumerate() {
            if cp != u32::MAX {
                record_freq_rank(cp, id + 1, &mut bmp_freq_rank, &mut ext_freq_rank);
            }
        }
    } else {
        let mut order: Vec<usize> = (0..vocab_count).collect();
        order.sort_by(|&a, &b| unigram_log10[b].total_cmp(&unigram_log10[a]));
        for (rank, &id) in order.iter().enumerate() {
            let cp = id2cp[id];
            if cp != u32::MAX {
                record_freq_rank(cp, rank + 1, &mut bmp_freq_rank, &mut ext_freq_rank);
            }
        }
    }
    Ok(ParsedVocab { bmp_cp2id, ext_cp2id, bmp_freq_rank, ext_freq_rank, unigram_log10 })
}

#[inline]
fn bsearch_u16_stride2(d: &[u8], base: usize, lo: usize, hi: usize, target: u16) -> Option<usize> {
    if lo >= hi {
        return None;
    }
    let byte_lo = base.checked_add(lo.checked_mul(2)?)?;
    let byte_hi = base.checked_add(hi.checked_mul(2)?)?;
    let chunks = d.get(byte_lo..byte_hi)?.as_chunks::<2>().0;
    let idx = chunks.partition_point(|&b| u16::from_le_bytes(b) < target);
    (idx < chunks.len() && u16::from_le_bytes(chunks[idx]) == target).then_some(lo + idx)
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
    let degs = &d[csr.deg_off..csr.deg_off + csr.ctx_count];
    let ovfs = if csr.ovf_count > 0 {
        &d[csr.ovf_off..csr.ovf_off + csr.ovf_count * 8]
    } else {
        &[]
    };
    let mut cum = 0usize;
    let mut ovf_cursor = 0usize;
    for (node, &b) in degs.iter().enumerate() {
        let deg = if b < 255 {
            usize::from(b)
        } else {
            if ovf_cursor >= csr.ovf_count || rd_u32(ovfs, ovf_cursor * 8) as usize != node {
                return Err("Invalid TGRLM05 lvl0 CSR overflow alignment".to_string());
            }
            let exact = rd_u32(ovfs, ovf_cursor * 8 + 4) as usize;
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
    if blk_end > csr.total_items {
        return None;
    }
    let blk_span = blk_end.checked_sub(blk_start)?;
    if blk_span == 0 {
        return None;
    }
    let local_idx = node_idx - base_node;
    let blk_end_node = (base_node + 32).min(csr.ctx_count);
    let degs = d.get(csr.deg_off + base_node..csr.deg_off + blk_end_node)?;
    let (lo, hi) = if blk_span < 255 {
        if last_b == 255 {
            return None;
        }
        let deg = usize::from(last_b);
        if local_idx < 16 {
            let mut sum = 0usize;
            let mut has_ovf = false;
            for &b in &degs[..local_idx] {
                has_ovf |= b == 255;
                sum += usize::from(b);
            }
            if has_ovf {
                return None;
            }
            let lo = blk_start.checked_add(sum)?;
            (lo, lo.checked_add(deg)?)
        } else {
            let mut tail = 0usize;
            let mut has_ovf = false;
            for &b in &degs[local_idx + 1..] {
                has_ovf |= b == 255;
                tail += usize::from(b);
            }
            if has_ovf {
                return None;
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
        for (i, &b) in degs[..local_idx].iter().enumerate() {
            let step = if b < 255 { usize::from(b) } else { resolve_ovf((base_node + i) as u32)? };
            lo = lo.checked_add(step)?;
        }
        let deg = if last_b < 255 { usize::from(last_b) } else { resolve_ovf(node_idx as u32)? };
        (lo, lo.checked_add(deg)?)
    };
    (blk_start <= lo && lo < hi && hi <= blk_end && blk_end <= csr.total_items).then_some((lo, hi))
}

#[inline]
fn root_rank_bits(deg0: usize) -> u8 {
    match deg0 {
        0 => 0,
        1..=256 => 8,
        257..=1024 => 10,
        1025..=2048 => 11,
        2049..=4096 => 12,
        4097..=8192 => 13,
        8193..=16384 => 14,
        _ => 16,
    }
}

#[inline]
fn search_bits_u16(d: &[u8], base: usize, bit_base: usize, len: usize, width: u8, target: u16) -> Option<usize> {
    if len == 0 || width == 0 || width > 16 {
        return None;
    }
    let w = usize::from(width);
    let last_bp = (len - 1).checked_mul(w).and_then(|span| bit_base.checked_add(span))?;
    let last_byte = base.checked_add(last_bp >> 3)?;
    let end_byte = last_byte.checked_add(8)?;
    let sub = d.get(base..end_byte)?;
    let mask = u64::from((1u32 << width) - 1);
    if len <= 8 {
        let mut bp = bit_base;
        for i in 0..len {
            let byte_off = bp >> 3;
            let word = u64::from_le_bytes(sub[byte_off..byte_off + 8].try_into().unwrap());
            let v = ((word >> (bp & 7)) & mask) as u16;
            if v >= target {
                return (v == target).then_some(i);
            }
            bp += w;
        }
        None
    } else {
        let (mut lo, mut hi) = (0usize, len);
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let bp = bit_base + mid * w;
            let byte_off = bp >> 3;
            let word = u64::from_le_bytes(sub[byte_off..byte_off + 8].try_into().unwrap());
            let v = ((word >> (bp & 7)) & mask) as u16;
            if v < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < len {
            let bp = bit_base + lo * w;
            let byte_off = bp >> 3;
            let word = u64::from_le_bytes(sub[byte_off..byte_off + 8].try_into().unwrap());
            let v = ((word >> (bp & 7)) & mask) as u16;
            (v == target).then_some(lo)
        } else {
            None
        }
    }
}

#[inline]
fn validate_bitpacked_lt(sub: &[u8], bit_start: usize, cnt: usize, w: u8, limit: usize) -> bool {
    if cnt == 0 {
        return true;
    }
    if w == 8 && (bit_start & 7) == 0 {
        let s = bit_start >> 3;
        let lim = limit as u8;
        return sub[s..s + cnt].iter().all(|&b| b < lim);
    }
    if w == 16 && (bit_start & 7) == 0 {
        let s = bit_start >> 3;
        let lim = limit as u16;
        return sub[s..s + cnt * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&b| u16::from_le_bytes(b) < lim);
    }
    let w_usize = usize::from(w);
    let mask = u64::from((1u32 << w) - 1);
    let lim = limit as u64;
    let mut bp = bit_start;
    let mut rem = cnt;
    if w <= 14 {
        // 4 * w + 7 <= 63 < 64, so 4 consecutive w-bit entries always fit inside one u64 load.
        let w2 = w_usize * 2;
        let w3 = w_usize * 3;
        let w4 = w_usize * 4;
        while rem >= 4 {
            let byte_off = bp >> 3;
            let word = u64::from_le_bytes(sub[byte_off..byte_off + 8].try_into().unwrap()) >> (bp & 7);
            if (word & mask) >= lim
                || ((word >> w_usize) & mask) >= lim
                || ((word >> w2) & mask) >= lim
                || ((word >> w3) & mask) >= lim
            {
                return false;
            }
            bp += w4;
            rem -= 4;
        }
    }
    for _ in 0..rem {
        let byte_off = bp >> 3;
        let word = u64::from_le_bytes(sub[byte_off..byte_off + 8].try_into().unwrap());
        if ((word >> (bp & 7)) & mask) >= lim {
            return false;
        }
        bp += w_usize;
    }
    true
}

#[inline]
fn succinct_csr_prefix_sum(d: &[u8], csr: &SuccinctCsr, node_idx: usize) -> Result<usize, String> {
    if node_idx > csr.ctx_count {
        return Err("TGRLM06 CSR prefix-sum index out of bounds".to_string());
    }
    if csr.ctx_count == 0 || csr.total_items == 0 {
        return Ok(0);
    }
    if node_idx == csr.ctx_count {
        return Ok(csr.total_items);
    }
    let blk = node_idx >> 5;
    let base_node = blk << 5;
    let blk_start = rd_u32(d, csr.ckpt_off + blk * 4) as usize;
    let blk_end = rd_u32(d, csr.ckpt_off + (blk + 1) * 4) as usize;
    let blk_span = blk_end.checked_sub(blk_start).ok_or_else(|| "TGRLM06 non-monotonic CSR block".to_string())?;
    if blk_span == 0 || node_idx == base_node {
        return Ok(blk_start);
    }
    let local_idx = node_idx - base_node;
    let lo = if blk_span < 255 {
        let blk_end_node = (base_node + 32).min(csr.ctx_count);
        let degs = &d[csr.deg_off + base_node..csr.deg_off + blk_end_node];
        if local_idx < 16 {
            let mut sum = 0usize;
            let mut has_ovf = false;
            for &b in &degs[..local_idx] {
                has_ovf |= b == 255;
                sum += usize::from(b);
            }
            if has_ovf {
                return Err("TGRLM06 unexpected CSR overflow byte in small block".to_string());
            }
            blk_start + sum
        } else {
            let mut tail = 0usize;
            let mut has_ovf = false;
            for &b in &degs[local_idx..] {
                has_ovf |= b == 255;
                tail += usize::from(b);
            }
            if has_ovf {
                return Err("TGRLM06 unexpected CSR overflow byte in small block".to_string());
            }
            blk_end.checked_sub(tail).ok_or_else(|| "TGRLM06 CSR prefix-sum underflow".to_string())?
        }
    } else {
        let mut lo = blk_start;
        let mut ovf_cursor: Option<usize> = None;
        for (i, &b) in d[csr.deg_off + base_node..csr.deg_off + node_idx].iter().enumerate() {
            let step = if b < 255 {
                usize::from(b)
            } else {
                let n = (base_node + i) as u32;
                let pos = match ovf_cursor {
                    Some(c) => c,
                    None => lower_bound_csr_overflow(d, csr.ovf_off, csr.ovf_count, n),
                };
                if pos >= csr.ovf_count || rd_u32(d, csr.ovf_off + pos * 8) != n {
                    return Err("TGRLM06 missing CSR overflow entry".to_string());
                }
                ovf_cursor = Some(pos + 1);
                rd_u32(d, csr.ovf_off + pos * 8 + 4) as usize
            };
            lo = lo.checked_add(step).ok_or_else(|| "TGRLM06 CSR prefix-sum overflow".to_string())?;
        }
        lo
    };
    if lo > blk_end || lo > csr.total_items {
        return Err("TGRLM06 CSR prefix-sum exceeded block checkpoint".to_string());
    }
    Ok(lo)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn find_tgrlm06_child(
    d: &[u8],
    levels: &[SuccinctTrieLevel; 4],
    lvl0_child_starts: &[u32],
    ext_bits: &[u8; 3],
    ext_to_pal: &[Option<Box<[u16]>>; 3],
    parent_lvl: usize,
    parent_node: usize,
    ext_tok: u16,
) -> Option<usize> {
    let key = match &ext_to_pal[parent_lvl] {
        Some(lut) => {
            let p = *lut.get(ext_tok as usize)?;
            if p == u16::MAX {
                return None;
            }
            p
        }
        None => ext_tok,
    };
    let (lo, hi) = if parent_lvl == 0 {
        let lo = lvl0_child_starts[parent_node] as usize;
        let hi = lvl0_child_starts[parent_node + 1] as usize;
        if lo >= hi {
            return None;
        }
        (lo, hi)
    } else {
        succinct_csr_range(d, &levels[parent_lvl].child_csr, parent_node)?
    };
    let w = ext_bits[parent_lvl];
    let nl = &levels[parent_lvl + 1];
    let bit_base = lo.checked_mul(usize::from(w))?;
    let local = search_bits_u16(d, nl.ext_tok_off, bit_base, hi - lo, w, key)?;
    Some(lo + local)
}

#[allow(clippy::too_many_arguments)]
fn validate_tgrlm_bow(
    d: &[u8], ctx_c: usize, bow_rank_off: usize, bow_data_off: usize, bow_count: usize,
    hdr_size: usize, fmt: &str,
) -> Result<(), String> {
    if bow_data_off == 0 {
        if bow_rank_off != 0 || bow_count != 0 {
            return Err(format!("Invalid {fmt} empty bow metadata"));
        }
    } else if bow_rank_off != 0 {
        if ctx_c == 0 || bow_count == 0 || bow_count > ctx_c {
            return Err(format!("Invalid {fmt} sparse bow count"));
        }
        let num_blocks = ctx_c.div_ceil(32);
        let rank_end = check_bounds(bow_rank_off, num_blocks, 8, hdr_size, d.len(), &format!("Invalid {fmt} bow_rank bounds"))?;
        check_bounds(bow_data_off, bow_count, 1, hdr_size, d.len(), &format!("Invalid {fmt} bow_data bounds"))?;
        let rank_sub = &d[bow_rank_off..rank_end];
        let mut expected_cum = 0u64;
        for (blk, chunk) in rank_sub.as_chunks::<8>().0.iter().enumerate() {
            let bm = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let cum = u64::from(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
            if cum != expected_cum {
                return Err(format!("Invalid {fmt} bow_rank cumulative offset"));
            }
            if blk + 1 == num_blocks {
                let rem = ctx_c & 31;
                if rem != 0 && (bm & !((1u32 << rem) - 1)) != 0 {
                    return Err(format!("Invalid {fmt} bow_rank trailing bits"));
                }
            }
            expected_cum += u64::from(bm.count_ones());
        }
        if expected_cum != bow_count as u64 {
            return Err(format!("Invalid {fmt} bow_rank total count mismatch"));
        }
    } else {
        if ctx_c == 0 || bow_count != ctx_c {
            return Err(format!("Invalid {fmt} dense bow count"));
        }
        check_bounds(bow_data_off, ctx_c, 1, hdr_size, d.len(), &format!("Invalid {fmt} dense bow bounds"))?;
    }
    Ok(())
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
    let ckpt_end = check_bounds(ckpt_off, ckpt_len, 4, HEADER_SIZE_TGRLM05, d.len(), &format!("Invalid TGRLM05 {label} checkpoint bounds"))?;
    let deg_end = check_bounds(deg_off, ctx_count, 1, HEADER_SIZE_TGRLM05, d.len(), &format!("Invalid TGRLM05 {label} degree bounds"))?;
    let ovf_end = if ovf_count > 0 {
        check_bounds(ovf_off, ovf_count, 8, HEADER_SIZE_TGRLM05, d.len(), &format!("Invalid TGRLM05 {label} overflow bounds"))?
    } else if ovf_off != 0 {
        return Err(format!("Invalid TGRLM05 {label} non-zero overflow offset with zero count"));
    } else {
        0
    };
    let ckpts = d[ckpt_off..ckpt_end].as_chunks::<4>().0;
    let degs = &d[deg_off..deg_end];
    let ovfs = if ovf_count > 0 { &d[ovf_off..ovf_end] } else { &[] };
    if u32::from_le_bytes(ckpts[0]) != 0 || (u32::from_le_bytes(ckpts[num_blocks]) as usize) != total_items {
        return Err(format!("Invalid TGRLM05 {label} CSR checkpoint endpoints"));
    }
    let mut ovf_idx = 0usize;
    let mut blk_start = 0usize;
    for blk in 0..num_blocks {
        let blk_end = u32::from_le_bytes(ckpts[blk + 1]) as usize;
        let blk_span = blk_end
            .checked_sub(blk_start)
            .ok_or_else(|| format!("Invalid TGRLM05 {label} CSR non-monotonic checkpoints"))?;
        let base_node = blk << 5;
        let end_node = (base_node + 32).min(ctx_count);
        if blk_span < 255 {
            // Any byte == 255 forces sum >= 255 > blk_span, guaranteeing rejection without per-byte branching.
            let sum: usize = degs[base_node..end_node].iter().map(|&b| usize::from(b)).sum();
            if sum != blk_span {
                return Err(format!("Invalid TGRLM05 {label} CSR block degree sum mismatch"));
            }
        } else {
            let mut sum = 0usize;
            for (offset, &b) in degs[base_node..end_node].iter().enumerate() {
                let node = base_node + offset;
                let deg = if b < 255 {
                    usize::from(b)
                } else {
                    if ovf_idx >= ovf_count {
                        return Err(format!("Invalid TGRLM05 {label} CSR missing overflow entry"));
                    }
                    let ovf_node = rd_u32(ovfs, ovf_idx * 8) as usize;
                    let exact_deg = rd_u32(ovfs, ovf_idx * 8 + 4) as usize;
                    if ovf_node != node || exact_deg < 255 || exact_deg > blk_span {
                        return Err(format!("Invalid TGRLM05 {label} CSR overflow entry"));
                    }
                    ovf_idx += 1;
                    exact_deg
                };
                sum = sum
                    .checked_add(deg)
                    .ok_or_else(|| format!("Invalid TGRLM05 {label} CSR degree sum overflow"))?;
            }
            if sum != blk_span {
                return Err(format!("Invalid TGRLM05 {label} CSR block degree sum mismatch"));
            }
        }
        blk_start = blk_end;
    }
    if ovf_idx != ovf_count {
        return Err(format!("Invalid TGRLM05 {label} CSR overflow entry"));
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
            FivegramBackend::Tgrlm06 { .. } => "TGRLM06",
        }
    }

    /// Returns `true` iff this 5-gram backend enforces 100% `G_2` bigram closure
    /// (every higher-order n-gram `(..., w_{i-1}, w_i)` implies `(w_{i-1}, w_i)` exists
    /// at level 0). Strictly `true` only for `TGRLM06`.
    #[inline]
    pub fn has_full_g2_closure(&self) -> bool {
        matches!(self.backend, FivegramBackend::Tgrlm06 { .. })
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() >= 8 && &d[0..8] == MAGIC {
            Self::from_tcsknm03(data)
        } else if d.len() >= 8 && &d[0..8] == MAGIC_TGRLM04 {
            Self::from_tgrlm04(data)
        } else if d.len() >= 8 && &d[0..8] == MAGIC_TGRLM05 {
            Self::from_tgrlm05(data)
        } else if d.len() >= 8 && &d[0..8] == MAGIC_TGRLM06 {
            Self::from_tgrlm06(data)
        } else {
            Err("Invalid 5-gram magic header (expected TCSKNM03, TGRLM04, TGRLM05, or TGRLM06)".to_string())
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

            validate_tgrlm_bow(d, ctx_c, bow_rank_off, bow_data_off, bow_count, HEADER_SIZE_TGRLM05, "TGRLM05")?;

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

    fn from_tgrlm06(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        check_common_header(d, MAGIC_TGRLM06, HEADER_SIZE_TGRLM06, 1, "TGRLM06")?;
        let vocab_count = rd_u32(d, 28) as usize;
        let (unknown_id, bos_id, eos_id, flags) = (rd_u16(d, 32), rd_u16(d, 34), rd_u16(d, 36), rd_u16(d, 38));
        if !(3..=65_535).contains(&vocab_count)
            || [unknown_id, bos_id, eos_id].into_iter().any(|id| usize::from(id) >= vocab_count)
            || flags != 0
        {
            return Err("Invalid TGRLM06 vocab/special/flags metadata".to_string());
        }
        let (vocab_offset, vocab_bytes) = (rd_off(d, 40, "Invalid TGRLM06 vocab offset")?, rd_off(d, 48, "Invalid TGRLM06 vocab size")?);
        let vocab_end = check_bounds(vocab_offset, vocab_bytes, 1, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 vocab bounds")?;
        if vocab_count > vocab_bytes / 4 {
            return Err("Invalid TGRLM06 vocab count vs vocab_bytes".to_string());
        }

        let ctx_counts: [usize; 4] = std::array::from_fn(|i| rd_u32(d, 56 + i * 4) as usize);
        let succ_counts: [usize; 4] = std::array::from_fn(|i| rd_u32(d, 72 + i * 4) as usize);
        if ctx_counts[0] != vocab_count {
            return Err("Invalid TGRLM06 ctx_counts[0] != vocab_count".to_string());
        }

        let quant = parse_quant_table(d, 88, 1e9);
        let mut prob_codebooks = Box::new([[0.0_f32; 64]; 4]);
        for (lvl, cb) in prob_codebooks.iter_mut().enumerate() {
            for (k, slot) in cb.iter_mut().enumerate() {
                let v = rd_f32(d, TGRLM05_CODEBOOKS_OFF + (lvl * 64 + k) * 4);
                if !v.is_finite() {
                    return Err("Invalid TGRLM06 non-finite probability codebook entry".to_string());
                }
                *slot = v;
            }
        }

        let mut levels = [SuccinctTrieLevel::default(); 4];
        let mut ext_bits = [0u8; 3];
        let mut ext_to_pal: [Option<Box<[u16]>>; 3] = [None, None, None];
        let mut succ_targets_bytes = [0usize; 4];

        for lvl in 0..4 {
            let base = TGRLM05_LEVEL_DESC_OFF + lvl * TGRLM05_LEVEL_DESC_BYTES;
            let (ctx_c, succ_c) = (ctx_counts[lvl], succ_counts[lvl]);
            let ext_tok_off = rd_off(d, base, "Invalid TGRLM06 ext_tok_offset")?;
            let bow_rank_off = rd_off(d, base + 8, "Invalid TGRLM06 bow_rank_offset")?;
            let bow_data_off = rd_off(d, base + 16, "Invalid TGRLM06 bow_data_offset")?;
            let succ_ckpt_off = rd_off(d, base + 24, "Invalid TGRLM06 succ_ckpt_offset")?;
            let succ_deg_off = rd_off(d, base + 32, "Invalid TGRLM06 succ_deg_offset")?;
            let succ_ovf_off = rd_off(d, base + 40, "Invalid TGRLM06 succ_ovf_offset")?;
            let child_ckpt_off = rd_off(d, base + 48, "Invalid TGRLM06 child_ckpt_offset")?;
            let child_deg_off = rd_off(d, base + 56, "Invalid TGRLM06 child_deg_offset")?;
            let child_ovf_off = rd_off(d, base + 64, "Invalid TGRLM06 child_ovf_offset")?;
            let succ_targets_off = rd_off(d, base + 72, "Invalid TGRLM06 succ_targets_offset")?;
            let succ_probs_off = rd_off(d, base + 80, "Invalid TGRLM06 succ_probs_offset")?;
            let bow_count = rd_u32(d, base + 88) as usize;
            let succ_ovf_count = rd_u32(d, base + 92) as usize;
            let child_ovf_count = rd_u32(d, base + 96) as usize;
            let ext_pal_count = rd_u32(d, base + 100) as usize;
            let ext_bits_raw = rd_u16(d, base + 104);
            let reserved_u16 = rd_u16(d, base + 106);
            let st_bytes = rd_u32(d, base + 108) as usize;

            if reserved_u16 != 0 {
                return Err("Invalid TGRLM06 non-zero level descriptor reserved field".to_string());
            }

            if lvl == 0 {
                if ext_tok_off != 0 || ext_pal_count != 0 || ext_bits_raw != 0 {
                    return Err("Invalid TGRLM06 level 0 ext_tok metadata".to_string());
                }
            } else {
                let ext_pal_off = rd_off(d, TGRLM06_EXT_PAL_OFFS_OFF + (lvl - 1) * 8, "Invalid TGRLM06 ext_pal_offset")?;
                if ctx_c == 0 {
                    if ext_tok_off != 0 || ext_pal_off != 0 || ext_pal_count != 0 || ext_bits_raw != 0 {
                        return Err("Invalid TGRLM06 empty level ext_tok metadata".to_string());
                    }
                } else {
                    if !(1..=16).contains(&ext_bits_raw) {
                        return Err(format!("Invalid TGRLM06 ext_bits {ext_bits_raw} at lvl {lvl}"));
                    }
                    let w_ext = ext_bits_raw as u8;
                    let ext_payload_bytes = ctx_c
                        .checked_mul(usize::from(w_ext))
                        .ok_or_else(|| "TGRLM06 ext_tok bit size overflow".to_string())?
                        .div_ceil(8);
                    let ext_total_bytes = ext_payload_bytes
                        .checked_add(8)
                        .ok_or_else(|| "TGRLM06 ext_tok guard overflow".to_string())?;
                    let ext_end = check_bounds(ext_tok_off, ext_total_bytes, 1, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 ext_tok bounds")?;

                    let ext_limit = if ext_pal_count > 0 {
                        if ext_pal_count > vocab_count || ext_pal_count > (1usize << w_ext) {
                            return Err("Invalid TGRLM06 ext_pal_count".to_string());
                        }
                        let ep_end = check_bounds(ext_pal_off, ext_pal_count, 2, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 ext_pal bounds")?;
                        let ep_sub = &d[ext_pal_off..ep_end];
                        let mut lut = vec![u16::MAX; vocab_count].into_boxed_slice();
                        let mut prev_tok: Option<u16> = None;
                        for (idx, chunk) in ep_sub.as_chunks::<2>().0.iter().enumerate() {
                            let tok = u16::from_le_bytes(*chunk);
                            if usize::from(tok) >= vocab_count || prev_tok.is_some_and(|p| tok <= p) {
                                return Err("Invalid TGRLM06 ext_pal ordering or token ID".to_string());
                            }
                            lut[usize::from(tok)] = idx as u16;
                            prev_tok = Some(tok);
                        }
                        ext_to_pal[lvl - 1] = Some(lut);
                        ext_pal_count
                    } else {
                        if ext_pal_off != 0 {
                            return Err("Invalid TGRLM06 non-zero ext_pal_off with zero count".to_string());
                        }
                        vocab_count
                    };
                    if ext_limit < (1usize << w_ext)
                        && !validate_bitpacked_lt(&d[ext_tok_off..ext_end], 0, ctx_c, w_ext, ext_limit)
                    {
                        return Err("Invalid TGRLM06 ext_tok value out of range".to_string());
                    }
                    ext_bits[lvl - 1] = w_ext;
                }
            }

            validate_tgrlm_bow(d, ctx_c, bow_rank_off, bow_data_off, bow_count, HEADER_SIZE_TGRLM06, "TGRLM06")?;

            let succ_csr = validate_succinct_csr(d, ctx_c, succ_c, succ_ckpt_off, succ_deg_off, succ_ovf_off, succ_ovf_count, "succ")?;
            let child_csr = if lvl == 3 {
                if child_ckpt_off != 0 || child_deg_off != 0 || child_ovf_off != 0 || child_ovf_count != 0 {
                    return Err("Invalid TGRLM06 level 3 child CSR metadata".to_string());
                }
                SuccinctCsr::default()
            } else {
                validate_succinct_csr(d, ctx_c, ctx_counts[lvl + 1], child_ckpt_off, child_deg_off, child_ovf_off, child_ovf_count, "child")?
            };

            if succ_c > 0 {
                let probs_bytes = succ_c.checked_mul(6).ok_or_else(|| "TGRLM06 succ_probs size overflow".to_string())?.div_ceil(8);
                check_bounds(succ_probs_off, probs_bytes, 1, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 succ_probs bounds")?;
                if lvl == 0 {
                    let expected_st = succ_c.checked_mul(2).ok_or_else(|| "TGRLM06 lvl0 succ_targets overflow".to_string())?;
                    if st_bytes != expected_st {
                        return Err("Invalid TGRLM06 lvl0 succ_targets_bytes".to_string());
                    }
                    check_bounds(succ_targets_off, succ_c, 2, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 lvl0 succ_targets bounds")?;
                } else {
                    if st_bytes == 0 {
                        return Err("Invalid TGRLM06 zero succ_targets_bytes with non-empty succs".to_string());
                    }
                    let st_with_guard = st_bytes.checked_add(8).ok_or_else(|| "TGRLM06 succ_targets guard overflow".to_string())?;
                    check_bounds(succ_targets_off, st_with_guard, 1, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 bitpacked succ_targets bounds")?;
                }
            } else if succ_targets_off != 0 || succ_probs_off != 0 || st_bytes != 0 {
                return Err("Invalid TGRLM06 empty succ_targets/succ_probs metadata".to_string());
            }

            succ_targets_bytes[lvl] = st_bytes;
            levels[lvl] = SuccinctTrieLevel {
                ctx_count: ctx_c, ext_tok_off,
                bow_rank_off, bow_data_off, bow_count,
                succ_csr, child_csr, succ_targets_off, succ_probs_off,
            };
        }

        let lvl0_succ_starts = expand_succinct_csr_starts(d, &levels[0].succ_csr)?;
        let lvl0_child_starts = expand_succinct_csr_starts(d, &levels[0].child_csr)?;

        let mut lvl0_rank_bits = vec![0u8; vocab_count].into_boxed_slice();
        let mut root_bit_delta: [Box<[i64]>; 3] = [
            vec![0i64; vocab_count].into_boxed_slice(),
            vec![0i64; vocab_count].into_boxed_slice(),
            vec![0i64; vocab_count].into_boxed_slice(),
        ];

        let st_subs: [&[u8]; 3] = std::array::from_fn(|lvl_idx| {
            let lvl = lvl_idx + 1;
            if succ_targets_bytes[lvl] > 0 {
                let base = levels[lvl].succ_targets_off;
                &d[base..base + succ_targets_bytes[lvl] + 8]
            } else {
                &[]
            }
        });

        let mut node_lo = [0usize; 3];
        let mut item_lo = [0usize; 3];
        let mut bit_cursor = [0i64; 3];

        for n0 in 0..vocab_count {
            let deg0 = (lvl0_succ_starts[n0 + 1] - lvl0_succ_starts[n0]) as usize;
            if deg0 > 65_536 {
                return Err("Invalid TGRLM06 lvl0 root degree > 65536".to_string());
            }
            let w = root_rank_bits(deg0);
            lvl0_rank_bits[n0] = w;

            let n1_hi = lvl0_child_starts[n0 + 1] as usize;
            if n1_hi < node_lo[0] || n1_hi > levels[1].ctx_count {
                return Err("Invalid TGRLM06 lvl1 node range".to_string());
            }
            let n2_hi = if n1_hi == node_lo[0] {
                node_lo[1]
            } else if levels[1].ctx_count > 0 {
                succinct_csr_prefix_sum(d, &levels[1].child_csr, n1_hi)?
            } else {
                0
            };
            if n2_hi < node_lo[1] || n2_hi > levels[2].ctx_count {
                return Err("Invalid TGRLM06 lvl2 node range".to_string());
            }
            let n3_hi = if n2_hi == node_lo[1] {
                node_lo[2]
            } else if levels[2].ctx_count > 0 {
                succinct_csr_prefix_sum(d, &levels[2].child_csr, n2_hi)?
            } else {
                0
            };
            if n3_hi < node_lo[2] || n3_hi > levels[3].ctx_count {
                return Err("Invalid TGRLM06 lvl3 node range".to_string());
            }
            let node_hi = [n1_hi, n2_hi, n3_hi];

            for lvl_idx in 0..3 {
                let lvl = lvl_idx + 1;
                let it_hi = if node_hi[lvl_idx] == node_lo[lvl_idx] {
                    item_lo[lvl_idx]
                } else if levels[lvl].ctx_count > 0 {
                    succinct_csr_prefix_sum(d, &levels[lvl].succ_csr, node_hi[lvl_idx])?
                } else {
                    0
                };
                if it_hi < item_lo[lvl_idx] || it_hi > levels[lvl].succ_csr.total_items {
                    return Err("Invalid TGRLM06 succ item range".to_string());
                }
                let cnt = it_hi - item_lo[lvl_idx];
                if cnt > 0 && w == 0 {
                    return Err("Invalid TGRLM06 G_2 closure violation: root with deg_0 == 0 has higher-order successors".to_string());
                }
                let bit_start = bit_cursor[lvl_idx];
                root_bit_delta[lvl_idx][n0] = bit_start - (item_lo[lvl_idx] as i64) * i64::from(w);
                let bit_span = (cnt as i64) * i64::from(w);
                let bit_end = bit_start.checked_add(bit_span).ok_or_else(|| "TGRLM06 bit offset overflow".to_string())?;
                if cnt > 0 {
                    let max_bits = (succ_targets_bytes[lvl] as i64) * 8;
                    if bit_end > max_bits {
                        return Err("Invalid TGRLM06 bitpacked succ_targets bit-length exceeded".to_string());
                    }
                    if deg0 < (1usize << w)
                        && !validate_bitpacked_lt(st_subs[lvl_idx], bit_start as usize, cnt, w, deg0)
                    {
                        return Err("Invalid TGRLM06 succ_target rank >= deg_0".to_string());
                    }
                }
                bit_cursor[lvl_idx] = bit_end;
                item_lo[lvl_idx] = it_hi;
            }
            node_lo = node_hi;
        }

        for lvl_idx in 0..3 {
            let lvl = lvl_idx + 1;
            if node_lo[lvl_idx] != levels[lvl].ctx_count || item_lo[lvl_idx] != levels[lvl].succ_csr.total_items {
                return Err("Invalid TGRLM06 root span total mismatch".to_string());
            }
            let expected_bytes = (bit_cursor[lvl_idx] as usize).div_ceil(8);
            if expected_bytes != succ_targets_bytes[lvl] {
                return Err("Invalid TGRLM06 bitpacked succ_targets byte length mismatch".to_string());
            }
        }

        let vocab = parse_vocab_section(&d[vocab_offset..vocab_end], vocab_count, 1, unknown_id, quant[0], "TGRLM06")?;
        Ok(Self {
            data, vocab_count, unknown_id, bos_id, eos_id,
            backend: FivegramBackend::Tgrlm06 {
                levels: Box::new(levels),
                prob_codebooks,
                lvl0_succ_starts,
                lvl0_child_starts,
                lvl0_rank_bits,
                root_bit_delta,
                ext_bits,
                ext_to_pal,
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
    pub fn is_known_id(&self, cp: u32) -> bool { self.id_of(cp) != self.unknown_id }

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
                        .and_then(|(lo, hi)| bsearch_u16_stride2(d, lm.succ_targets_off, lo, hi, target))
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
                        .and_then(|(lo, hi)| bsearch_u16_stride2(d, nl.ext_tok_off, lo, hi, ids_full[n - 2 - lvl]))
                    else {
                        break;
                    };
                    node_idx = child;
                }
                (best_log10 * std::f64::consts::LN_10, matched_order)
            }
            FivegramBackend::Tgrlm06 {
                levels,
                prob_codebooks,
                lvl0_succ_starts,
                lvl0_child_starts,
                lvl0_rank_bits,
                root_bit_delta,
                ext_bits,
                ext_to_pal,
            } => {
                let mut best_log10 = self.unigram_log10_for(target);
                let mut matched_order = uni_order;
                if n == 0 {
                    return (best_log10 * std::f64::consts::LN_10, matched_order);
                }
                let d = self.data.as_slice();
                let n0 = ids_full[n - 1] as usize;
                if n0 >= levels[0].ctx_count {
                    return (best_log10 * std::f64::consts::LN_10, matched_order);
                }
                let lo0 = lvl0_succ_starts[n0] as usize;
                let hi0 = lvl0_succ_starts[n0 + 1] as usize;
                let hit0 = if lo0 < hi0 {
                    bsearch_u16_stride2(d, levels[0].succ_targets_off, lo0, hi0, target)
                } else {
                    None
                };

                let mut node_idx = n0;
                if let Some(h0) = hit0 {
                    let r0 = (h0 - lo0) as u16;
                    let w_bits = lvl0_rank_bits[n0];
                    best_log10 = f64::from(prob_codebooks[0][read_u6_packed(d, levels[0].succ_probs_off, h0)]);
                    matched_order = 2;
                    for lvl in 1..n {
                        let Some(child) = find_tgrlm06_child(
                            d, levels, lvl0_child_starts, ext_bits, ext_to_pal,
                            lvl - 1, node_idx, ids_full[n - 1 - lvl],
                        ) else {
                            break;
                        };
                        node_idx = child;
                        let lm = &levels[lvl];
                        if let Some((lo, hi)) = succinct_csr_range(d, &lm.succ_csr, node_idx) {
                            let bit_base_opt = (lo as i64)
                                .checked_mul(i64::from(w_bits))
                                .and_then(|off| root_bit_delta[lvl - 1][n0].checked_add(off))
                                .and_then(|b| usize::try_from(b).ok());
                            if let Some(bit_base) = bit_base_opt {
                                if let Some(local) = search_bits_u16(d, lm.succ_targets_off, bit_base, hi - lo, w_bits, r0) {
                                    let q6 = read_u6_packed(d, lm.succ_probs_off, lo + local);
                                    best_log10 = f64::from(prob_codebooks[lvl][q6]);
                                    matched_order = (lvl + 2) as u8;
                                    continue;
                                }
                            }
                        }
                        best_log10 += decode_tgrlm05_bow(d, lm, node_idx, self.quant[lvl]);
                    }
                } else {
                    // 100% G_2 closure: target cannot exist at lvl 1..=3; walk child chain only to sum bow.
                    best_log10 += decode_tgrlm05_bow(d, &levels[0], n0, self.quant[0]);
                    for lvl in 1..n {
                        let Some(child) = find_tgrlm06_child(
                            d, levels, lvl0_child_starts, ext_bits, ext_to_pal,
                            lvl - 1, node_idx, ids_full[n - 1 - lvl],
                        ) else {
                            break;
                        };
                        node_idx = child;
                        best_log10 += decode_tgrlm05_bow(d, &levels[lvl], node_idx, self.quant[lvl]);
                    }
                }
                (best_log10 * std::f64::consts::LN_10, matched_order)
            }
        }
    }

    /// Pre-resolve the active reverse-history context chain once per beam node so
    /// sibling candidate transitions amortize `child` walks, CSR range decoding, and `bow` sums.
    #[inline]
    pub fn resolve_ctx(&self, history: &[u32]) -> ResolvedFgCtx {
        let (hist, hist_len) = pack_history(history);
        let n = hist_len as usize;
        let mut ctx = ResolvedFgCtx { hist, hist_len, ..ResolvedFgCtx::default() };
        if n == 0 {
            return ctx;
        }
        let mut ids_full = [0u16; 4];
        for i in 0..n {
            ids_full[i] = self.id_of(hist[i]);
        }

        match &self.backend {
            FivegramBackend::Tcsknm03 { .. } => ctx,
            FivegramBackend::Tgrlm04 { levels } => {
                let d = self.data.as_slice();
                let mut node_idx = ids_full[n - 1] as usize;
                for lvl in 0..n {
                    let lm = &levels[lvl];
                    if node_idx >= lm.ctx_count {
                        break;
                    }
                    if lm.succ_count > 0 {
                        let lo = rd_u32(d, lm.succ_starts_off + node_idx * 4);
                        let hi = rd_u32(d, lm.succ_starts_off + (node_idx + 1) * 4);
                        if lo < hi && (hi as usize) <= lm.succ_count {
                            ctx.succ_lo[lvl] = lo;
                            ctx.succ_hi[lvl] = hi;
                        }
                    }
                    let bow = decode_backoff(u32::from(d[lm.bow_off + node_idx]), self.quant[lvl]);
                    ctx.bows[lvl] = bow;
                    ctx.total_bow += bow;
                    ctx.depth = (lvl + 1) as u8;
                    if lvl + 1 == n || lvl == 3 {
                        break;
                    }
                    let nl = &levels[lvl + 1];
                    let Some(child) = csr_bsearch_u16(
                        d, lm.ctx_count, lm.child_starts_off, node_idx,
                        nl.ext_tok_off, nl.ctx_count, 2, ids_full[n - 2 - lvl],
                    ) else {
                        break;
                    };
                    node_idx = child;
                }
                ctx
            }
            FivegramBackend::Tgrlm05 { levels, lvl0_succ_starts, lvl0_child_starts, .. } => {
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
                    if let Some((lo, hi)) = succ_rng {
                        ctx.succ_lo[lvl] = lo as u32;
                        ctx.succ_hi[lvl] = hi as u32;
                    }
                    let bow = decode_tgrlm05_bow(d, lm, node_idx, self.quant[lvl]);
                    ctx.bows[lvl] = bow;
                    ctx.total_bow += bow;
                    ctx.depth = (lvl + 1) as u8;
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
                        .and_then(|(lo, hi)| bsearch_u16_stride2(d, nl.ext_tok_off, lo, hi, ids_full[n - 2 - lvl]))
                    else {
                        break;
                    };
                    node_idx = child;
                }
                ctx
            }
            FivegramBackend::Tgrlm06 {
                levels,
                lvl0_succ_starts,
                lvl0_child_starts,
                lvl0_rank_bits,
                root_bit_delta,
                ext_bits,
                ext_to_pal,
                ..
            } => {
                let d = self.data.as_slice();
                let n0 = ids_full[n - 1] as usize;
                if n0 >= levels[0].ctx_count {
                    return ctx;
                }
                let w_bits = lvl0_rank_bits[n0];
                ctx.root_w_bits = w_bits;
                let lo0 = lvl0_succ_starts[n0];
                let hi0 = lvl0_succ_starts[n0 + 1];
                if lo0 < hi0 {
                    ctx.succ_lo[0] = lo0;
                    ctx.succ_hi[0] = hi0;
                }
                let bow0 = decode_tgrlm05_bow(d, &levels[0], n0, self.quant[0]);
                ctx.bows[0] = bow0;
                ctx.total_bow = bow0;
                ctx.depth = 1;

                let mut node_idx = n0;
                for lvl in 1..n {
                    let Some(child) = find_tgrlm06_child(
                        d, levels, lvl0_child_starts, ext_bits, ext_to_pal,
                        lvl - 1, node_idx, ids_full[n - 1 - lvl],
                    ) else {
                        break;
                    };
                    node_idx = child;
                    let lm = &levels[lvl];
                    if let Some((lo, hi)) = succinct_csr_range(d, &lm.succ_csr, node_idx) {
                        let bit_base_opt = (lo as i64)
                            .checked_mul(i64::from(w_bits))
                            .and_then(|off| root_bit_delta[lvl - 1][n0].checked_add(off))
                            .and_then(|b| usize::try_from(b).ok());
                        if let Some(bit_base) = bit_base_opt {
                            ctx.succ_lo[lvl] = lo as u32;
                            ctx.succ_hi[lvl] = hi as u32;
                            ctx.succ_bit_base[lvl - 1] = bit_base;
                        }
                    }
                    let bow = decode_tgrlm05_bow(d, lm, node_idx, self.quant[lvl]);
                    ctx.bows[lvl] = bow;
                    ctx.total_bow += bow;
                    ctx.depth = (lvl + 1) as u8;
                }
                ctx
            }
        }
    }

    /// Score `next_cp` against a pre-resolved context handle (`< 1e-12` parity with `step_ln_prob_with_order`).
    #[inline]
    pub fn step_ln_prob_with_resolved_ctx(&self, ctx: &ResolvedFgCtx, next_cp: u32) -> (f64, u8) {
        match &self.backend {
            FivegramBackend::Tcsknm03 { .. } => {
                self.step_ln_prob_with_order(&ctx.hist[..ctx.hist_len as usize], next_cp)
            }
            FivegramBackend::Tgrlm04 { levels } => {
                let target = self.id_of(next_cp);
                let uni_order: u8 = if target == self.unknown_id { 0 } else { 1 };
                let depth = ctx.depth as usize;
                if depth == 0 {
                    return (self.unigram_log10_for(target) * std::f64::consts::LN_10, uni_order);
                }
                let d = self.data.as_slice();
                let mut acc_bow = 0.0_f64;
                for lvl in (0..depth).rev() {
                    let lo = ctx.succ_lo[lvl] as usize;
                    let hi = ctx.succ_hi[lvl] as usize;
                    if lo < hi {
                        let lm = &levels[lvl];
                        if let Some(hit) = bsearch_u16_strided(d, lm.succ_data_off, lo, hi, 3, target) {
                            let q = self.quant[lvl + 1];
                            let p = q.pmin + f64::from(d[lm.succ_data_off + hit * 3 + 2]) * q.pstep;
                            return ((acc_bow + p) * std::f64::consts::LN_10, (lvl + 2) as u8);
                        }
                    }
                    acc_bow += ctx.bows[lvl];
                }
                ((acc_bow + self.unigram_log10_for(target)) * std::f64::consts::LN_10, uni_order)
            }
            FivegramBackend::Tgrlm05 { levels, prob_codebooks, .. } => {
                let target = self.id_of(next_cp);
                let uni_order: u8 = if target == self.unknown_id { 0 } else { 1 };
                let depth = ctx.depth as usize;
                if depth == 0 {
                    return (self.unigram_log10_for(target) * std::f64::consts::LN_10, uni_order);
                }
                let d = self.data.as_slice();
                let mut acc_bow = 0.0_f64;
                for lvl in (0..depth).rev() {
                    let lo = ctx.succ_lo[lvl] as usize;
                    let hi = ctx.succ_hi[lvl] as usize;
                    if lo < hi {
                        let lm = &levels[lvl];
                        if let Some(hit) = bsearch_u16_stride2(d, lm.succ_targets_off, lo, hi, target) {
                            let q6 = read_u6_packed(d, lm.succ_probs_off, hit);
                            let p = f64::from(prob_codebooks[lvl][q6]);
                            return ((acc_bow + p) * std::f64::consts::LN_10, (lvl + 2) as u8);
                        }
                    }
                    acc_bow += ctx.bows[lvl];
                }
                ((acc_bow + self.unigram_log10_for(target)) * std::f64::consts::LN_10, uni_order)
            }
            FivegramBackend::Tgrlm06 { levels, prob_codebooks, .. } => {
                let target = self.id_of(next_cp);
                let uni_order: u8 = if target == self.unknown_id { 0 } else { 1 };
                let depth = ctx.depth as usize;
                if depth == 0 {
                    return (self.unigram_log10_for(target) * std::f64::consts::LN_10, uni_order);
                }
                let d = self.data.as_slice();
                let lo0 = ctx.succ_lo[0] as usize;
                let hi0 = ctx.succ_hi[0] as usize;
                let Some(hit0) = (lo0 < hi0)
                    .then(|| bsearch_u16_stride2(d, levels[0].succ_targets_off, lo0, hi0, target))
                    .flatten()
                else {
                    // O(1) lvl-0 bigram-miss early exit under 100% G_2 closure with exact Stolcke backoff.
                    return ((self.unigram_log10_for(target) + ctx.total_bow) * std::f64::consts::LN_10, uni_order);
                };

                let r0 = (hit0 - lo0) as u16;
                let w = ctx.root_w_bits;
                let mut acc_bow = 0.0_f64;
                for lvl in (1..depth).rev() {
                    let lo = ctx.succ_lo[lvl] as usize;
                    let hi = ctx.succ_hi[lvl] as usize;
                    if lo < hi {
                        let lm = &levels[lvl];
                        if let Some(local) = search_bits_u16(d, lm.succ_targets_off, ctx.succ_bit_base[lvl - 1], hi - lo, w, r0) {
                            let q6 = read_u6_packed(d, lm.succ_probs_off, lo + local);
                            let p = f64::from(prob_codebooks[lvl][q6]);
                            return ((acc_bow + p) * std::f64::consts::LN_10, (lvl + 2) as u8);
                        }
                    }
                    acc_bow += ctx.bows[lvl];
                }
                let q6 = read_u6_packed(d, levels[0].succ_probs_off, hit0);
                let p0 = f64::from(prob_codebooks[0][q6]);
                ((acc_bow + p0) * std::f64::consts::LN_10, 2)
            }
        }
    }

    /// Cached scoring entry point backed by a pre-resolved `ResolvedFgCtx`.
    #[inline]
    pub fn step_ln_prob_cached_with_resolved_ctx(
        &self,
        ctx: &ResolvedFgCtx,
        next_cp: u32,
        cache: &mut FivegramProbCache,
    ) -> (f64, u8) {
        let (hist, hist_len) = (ctx.hist, ctx.hist_len);
        let idx = cache.slot_index(hist, hist_len, next_cp);
        let entry = &cache.entries[idx];
        if entry.hist_len == hist_len && entry.hist == hist && entry.next_cp == next_cp {
            return (entry.val, entry.matched_order);
        }
        let (val, matched_order) = self.step_ln_prob_with_resolved_ctx(ctx, next_cp);
        cache.entries[idx] = ProbCacheEntry { hist, next_cp, hist_len, matched_order, val };
        (val, matched_order)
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
            FivegramBackend::Tgrlm05 { levels, lvl0_succ_starts, .. }
            | FivegramBackend::Tgrlm06 { levels, lvl0_succ_starts, .. } => {
                let idx = l as usize;
                if idx >= levels[0].ctx_count {
                    return false;
                }
                let lo = lvl0_succ_starts[idx] as usize;
                let hi = lvl0_succ_starts[idx + 1] as usize;
                lo < hi && bsearch_u16_stride2(self.data.as_slice(), levels[0].succ_targets_off, lo, hi, r).is_some()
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
pub(crate) use tests::build_matched_fivegram_backends;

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

    fn write_test_bits_lsb(vals: &[(u16, u8)]) -> (Vec<u8>, usize) {
        let total_bits: usize = vals.iter().map(|&(_, w)| usize::from(w)).sum();
        let payload_bytes = total_bits.div_ceil(8);
        let mut out = vec![0u8; payload_bytes + 8];
        let mut bp = 0usize;
        for &(val, w) in vals {
            let byte_off = bp >> 3;
            let shift = bp & 7;
            let mut cur = u64::from_le_bytes(out[byte_off..byte_off + 8].try_into().unwrap());
            cur |= u64::from(val) << shift;
            out[byte_off..byte_off + 8].copy_from_slice(&cur.to_le_bytes());
            bp += usize::from(w);
        }
        (out, payload_bytes)
    }

    #[allow(clippy::type_complexity)]
    fn build_matched_tgrlm05_and_tgrlm06() -> (Vec<u8>, Vec<u8>, Vec<String>) {
        // Vocab of 1120 tokens to exercise w_bits = 8 (deg <= 256), w_bits = 10 (deg = 310),
        // and w_bits = 11 (deg = 1040), plus both deg <= 8 and deg > 8 at lvl 1..3.
        let mut vocab_strings: Vec<String> = vec![
            "<unk>".into(), "<s>".into(), "</s>".into(), "我".into(), "们".into(),
            "\u{20000}".into(), "的".into(), "家".into(), "国".into(),
        ];
        for i in 0..1111u32 {
            vocab_strings.push(char::from_u32(0x5000 + i).unwrap().to_string());
        }
        let vocab_count = vocab_strings.len();
        let vocab_entries: Vec<(&str, u8)> = vocab_strings.iter().enumerate().map(|(i, s)| {
            let qp = match i { 0 => 10, 1 => 20, 2 => 20, 3 => 200, 4 => 180, 5 => 120, 6 => 240, 7 => 160, 8 => 190, _ => (30 + (i % 150)) as u8 };
            (s.as_str(), qp)
        }).collect();
        let quant_raw: [(i32, u32, i32, u32); 5] = [
            (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
            (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
            (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
            (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
            (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
        ];
        let codebooks: [[f32; 64]; 4] = std::array::from_fn(|lvl| {
            let (pmin_i, pstep_u, _, _) = quant_raw[lvl + 1];
            let (pmin, pstep) = (f64::from(pmin_i) / 1e7, f64::from(pstep_u) / 1e9);
            std::array::from_fn(|k| (pmin + f64::from((k * 4) as u32) * pstep) as f32)
        });

        // Root 3 ("我"): 310 bigrams (w_bits = 10, CSR overflow!)
        let succ_wo: Vec<(u16, u8)> = (4u16..314u16).map(|tid| (tid, ((tid as usize * 7) % 64) as u8)).collect();
        // Root 8 ("国"): 1040 bigrams (w_bits = 11, spans > 1024!)
        let succ_guo: Vec<(u16, u8)> = (2u16..1042u16).map(|tid| (tid, ((tid as usize * 11 + 3) % 64) as u8)).collect();
        // Root 4 ("们"): 3 bigrams (w_bits = 8)
        let succ_men: Vec<(u16, u8)> = vec![(2, 20), (6, 52), (8, 41)];
        // Root 6 ("的"): 2 bigrams (w_bits = 8)
        let succ_de: Vec<(u16, u8)> = vec![(7, 56), (8, 33)];
        // Root 7 ("家"): 2 bigrams (w_bits = 8)
        let succ_jia: Vec<(u16, u8)> = vec![(2, 48), (8, 29)];
        let succ_bos: Vec<(u16, u8)> = vec![(3, 40), (8, 35), (35, 30)];
        let succ_35: Vec<(u16, u8)> = vec![(36, 44)];
        // Root 5 ("\u{20000}") has deg_0 == 0 and bow == 0.

        let o2_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1], 15, succ_bos),
            (vec![3], 50, succ_wo),
            (vec![4], 35, succ_men),
            (vec![6], 60, succ_de),
            (vec![7], 25, succ_jia),
            (vec![8], 42, succ_guo),
            (vec![35], 20, succ_35),
        ];

        // lvl 1 (3-grams): ALL targets exist in G_2(ctx[last]) -> 100% G_2 closure!
        // Context [1, 3] has 12 successors (> 8 => binary search at w_bits = 10!).
        let succ_bos_wo: Vec<(u16, u8)> = [4u16, 5, 6, 7, 8, 10, 20, 50, 100, 200, 260, 313]
            .into_iter()
            .enumerate()
            .map(|(i, tid)| (tid, (20 + i * 3) as u8))
            .collect();
        // Context [6, 8] has 14 successors (> 8 => binary search at w_bits = 11, covering ranks 0..1039!).
        let succ_de_guo: Vec<(u16, u8)> = [2u16, 3, 4, 7, 10, 50, 128, 257, 258, 512, 777, 1025, 1026, 1041]
            .into_iter()
            .enumerate()
            .map(|(i, tid)| (tid, (15 + i * 3) as u8))
            .collect();
        let o3_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1, 3], 40, succ_bos_wo),
            (vec![3, 4], 45, vec![(6, 55), (8, 42)]),
            (vec![4, 6], 55, vec![(7, 58), (8, 37)]),
            (vec![6, 7], 0, vec![(2, 50)]),
            (vec![6, 8], 38, succ_de_guo),
            (vec![7, 8], 22, vec![(2, 46), (1041, 61)]),
        ];
        // lvl 2 (4-grams): includes both deg <= 8 and deg > 8 (12 succs under [4, 6, 8] at w_bits = 11!)
        let succ_4_6_8: Vec<(u16, u8)> = [2u16, 4, 7, 25, 100, 257, 300, 500, 800, 1025, 1030, 1041]
            .into_iter()
            .enumerate()
            .map(|(i, tid)| (tid, (12 + i * 4) as u8))
            .collect();
        let o4_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1, 3, 4], 70, vec![(6, 59)]),
            (vec![3, 4, 6], 65, vec![(7, 61), (8, 49)]),
            (vec![4, 6, 8], 31, succ_4_6_8),
        ];
        // lvl 3 (5-grams)
        let o5_blocks: Vec<(Vec<u16>, u8, Vec<(u16, u8)>)> = vec![
            (vec![1, 3, 4, 6], 80, vec![(7, 62), (8, 53)]),
            (vec![3, 4, 6, 8], 44, vec![(2, 57), (257, 48), (1041, 63)]),
        ];
        let all_orders = [&o2_blocks, &o3_blocks, &o4_blocks, &o5_blocks];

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
        let pack_q6 = |all_q6: &[u8]| -> Vec<u8> {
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
            packed
        };

        // Precompute lvl 0 target -> local rank map per root
        let mut lvl0_rank_maps: Vec<HashMap<u16, u16>> = Vec::with_capacity(vocab_count);
        for n in &level_nodes[0] {
            let mut m = HashMap::new();
            for (r, &(tid, _)) in n.3.iter().enumerate() {
                m.insert(tid, r as u16);
            }
            lvl0_rank_maps.push(m);
        }

        let ctx_counts: [u32; 4] = std::array::from_fn(|l| level_nodes[l].len() as u32);
        let succ_counts: [u32; 4] = std::array::from_fn(|l| level_nodes[l].iter().map(|n| n.3.len() as u32).sum());

        let serialize_succinct = |is_v6: bool| -> Vec<u8> {
            let mut buf = vec![0u8; HEADER_SIZE_TGRLM06];
            let (v_off, v_bytes) = write_test_vocab(&mut buf, &vocab_entries);
            let mut descs = [[0u8; TGRLM05_LEVEL_DESC_BYTES]; 4];
            let mut ext_pal_offs = [0u64; 3];

            for lvl in 0..4 {
                let ctx_c = level_nodes[lvl].len();
                let (ext_off, ext_pal_cnt, ext_w): (u64, u32, u16) = if lvl == 0 || ctx_c == 0 {
                    (0, 0, 0)
                } else if !is_v6 {
                    align4(&mut buf);
                    let off = buf.len() as u64;
                    for n in &level_nodes[lvl] { buf.extend_from_slice(&n.1.to_le_bytes()); }
                    (off, 0, 0)
                } else {
                    // Use palette on lvl 1 and 3, direct bitpacked on lvl 2 so both paths are tested!
                    let ext_vals: Vec<u16> = level_nodes[lvl].iter().map(|n| n.1).collect();
                    if lvl == 1 || lvl == 3 {
                        let mut pal = ext_vals.clone();
                        pal.sort_unstable();
                        pal.dedup();
                        let w = if pal.len() <= 1 { 1u8 } else { (u16::BITS - ((pal.len() - 1) as u16).leading_zeros()) as u8 };
                        align4(&mut buf);
                        ext_pal_offs[lvl - 1] = buf.len() as u64;
                        for &t in &pal { buf.extend_from_slice(&t.to_le_bytes()); }
                        let pairs: Vec<(u16, u8)> = ext_vals.iter().map(|t| (pal.binary_search(t).unwrap() as u16, w)).collect();
                        let (blob, _) = write_test_bits_lsb(&pairs);
                        align4(&mut buf);
                        let off = buf.len() as u64;
                        buf.extend_from_slice(&blob);
                        (off, pal.len() as u32, u16::from(w))
                    } else {
                        let max_v = ext_vals.iter().copied().max().unwrap_or(0);
                        let w = (u16::BITS - max_v.leading_zeros()).max(1) as u8;
                        let pairs: Vec<(u16, u8)> = ext_vals.iter().map(|&t| (t, w)).collect();
                        let (blob, _) = write_test_bits_lsb(&pairs);
                        align4(&mut buf);
                        let off = buf.len() as u64;
                        buf.extend_from_slice(&blob);
                        (off, 0, u16::from(w))
                    }
                };

                let bows: Vec<u8> = level_nodes[lvl].iter().map(|n| n.2).collect();
                let nz_count = bows.iter().filter(|&&b| b != 0).count();
                let (bow_rank_off, bow_data_off, bow_count) = if nz_count == 0 {
                    (0u64, 0u64, 0u32)
                } else if lvl <= 1 {
                    let n_blks = ctx_c.div_ceil(32);
                    align4(&mut buf);
                    let r_off = buf.len() as u64;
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
                        buf.extend_from_slice(&bm.to_le_bytes());
                        buf.extend_from_slice(&cum.to_le_bytes());
                        cum += bm.count_ones();
                    }
                    align4(&mut buf);
                    let d_off = buf.len() as u64;
                    buf.extend_from_slice(&dense_nz);
                    (r_off, d_off, dense_nz.len() as u32)
                } else {
                    align4(&mut buf);
                    let d_off = buf.len() as u64;
                    buf.extend_from_slice(&bows);
                    (0u64, d_off, ctx_c as u32)
                };

                let succ_degs: Vec<u32> = level_nodes[lvl].iter().map(|n| n.3.len() as u32).collect();
                let (sc_off, sd_off, so_off, so_cnt) = write_succinct_csr(&mut buf, &succ_degs);
                let (cc_off, cd_off, co_off, co_cnt) = if lvl == 3 {
                    (0, 0, 0, 0)
                } else {
                    let c_degs: Vec<u32> = child_starts[lvl].windows(2).map(|w| w[1] - w[0]).collect();
                    write_succinct_csr(&mut buf, &c_degs)
                };

                let mut all_q6: Vec<u8> = Vec::new();
                let (st_off, sp_off, st_bytes): (u64, u64, u32) = if succ_counts[lvl] == 0 {
                    (0, 0, 0)
                } else if !is_v6 || lvl == 0 {
                    align4(&mut buf);
                    let t_off = buf.len() as u64;
                    let mut cnt = 0usize;
                    for n in &level_nodes[lvl] {
                        for &(tid, q6) in &n.3 {
                            buf.extend_from_slice(&tid.to_le_bytes());
                            all_q6.push(q6);
                            cnt += 1;
                        }
                    }
                    align4(&mut buf);
                    let p_off = buf.len() as u64;
                    buf.extend_from_slice(&pack_q6(&all_q6));
                    (t_off, p_off, if is_v6 { (cnt * 2) as u32 } else { 0 })
                } else {
                    let mut pairs: Vec<(u16, u8)> = Vec::new();
                    for n in &level_nodes[lvl] {
                        let root_n0 = *n.0.last().unwrap() as usize;
                        let deg0 = level_nodes[0][root_n0].3.len();
                        let w = root_rank_bits(deg0);
                        for &(tid, q6) in &n.3 {
                            let r0 = *lvl0_rank_maps[root_n0].get(&tid).expect("test G_2 closure");
                            pairs.push((r0, w));
                            all_q6.push(q6);
                        }
                    }
                    let (blob, payload_bytes) = write_test_bits_lsb(&pairs);
                    align4(&mut buf);
                    let t_off = buf.len() as u64;
                    buf.extend_from_slice(&blob);
                    align4(&mut buf);
                    let p_off = buf.len() as u64;
                    buf.extend_from_slice(&pack_q6(&all_q6));
                    (t_off, p_off, payload_bytes as u32)
                };

                let desc = &mut descs[lvl];
                for (k, v) in [ext_off, bow_rank_off, bow_data_off, sc_off, sd_off, so_off, cc_off, cd_off, co_off, st_off, sp_off].into_iter().enumerate() {
                    desc[k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                for (k, v) in [bow_count, so_cnt, co_cnt].into_iter().enumerate() {
                    desc[88 + k * 4..92 + k * 4].copy_from_slice(&v.to_le_bytes());
                }
                if is_v6 {
                    desc[100..104].copy_from_slice(&ext_pal_cnt.to_le_bytes());
                    desc[104..106].copy_from_slice(&ext_w.to_le_bytes());
                    desc[108..112].copy_from_slice(&st_bytes.to_le_bytes());
                }
            }

            let total = buf.len() as u64;
            buf[0..8].copy_from_slice(if is_v6 { MAGIC_TGRLM06 } else { MAGIC_TGRLM05 });
            for (off, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM06 as u32), (24, 5), (28, vocab_count as u32)] {
                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (off, v) in [(16, total), (40, v_off), (48, v_bytes)] {
                buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
            }
            for (off, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
                buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
            }
            for i in 0..4 {
                buf[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
                buf[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
            }
            write_test_quant(&mut buf, 88, &quant_raw);
            for (lvl, cb) in codebooks.iter().enumerate() {
                for (k, &v) in cb.iter().enumerate() {
                    let off = TGRLM05_CODEBOOKS_OFF + (lvl * 64 + k) * 4;
                    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            for (lvl, desc) in descs.iter().enumerate() {
                let off = TGRLM05_LEVEL_DESC_OFF + lvl * TGRLM05_LEVEL_DESC_BYTES;
                buf[off..off + TGRLM05_LEVEL_DESC_BYTES].copy_from_slice(desc);
            }
            if is_v6 {
                for (i, &poff) in ext_pal_offs.iter().enumerate() {
                    let off = TGRLM06_EXT_PAL_OFFS_OFF + i * 8;
                    buf[off..off + 8].copy_from_slice(&poff.to_le_bytes());
                }
            }
            buf
        };

        (serialize_succinct(false), serialize_succinct(true), vocab_strings)
    }

    #[test]
    fn test_tgrlm06_parity_with_tgrlm05_multi_width_and_resolve_ctx() {
        let (tgr5_bytes, tgr6_bytes, vocab_strings) = build_matched_tgrlm05_and_tgrlm06();
        let lm5 = FivegramLm::from_bytes(tgr5_bytes).expect("TGRLM05 should load");
        let lm6 = FivegramLm::from_bytes(tgr6_bytes).expect("TGRLM06 should load");
        assert_eq!(lm5.format_tag(), "TGRLM05");
        assert_eq!(lm6.format_tag(), "TGRLM06");

        let (wo, men, ext, de, jia, guo) = ('我' as u32, '们' as u32, 0x20000u32, '的' as u32, '家' as u32, '国' as u32);
        let tok = |id: usize| vocab_strings[id].chars().next().unwrap() as u32;
        let (c35, c36, c257, c260, c313, c1025, c1041, c1100) = (tok(35), tok(36), tok(257), tok(260), tok(313), tok(1025), tok(1041), tok(1100));
        let (unk_bmp, unk_ext) = ('好' as u32, 0x20B76u32);

        let check_cps = [BOS_CP, EOS_CP, wo, men, ext, de, jia, guo, c35, c36, c257, c260, c313, c1025, c1041, c1100, unk_bmp, unk_ext];
        for &cp in &check_cps {
            assert_eq!(lm6.is_known_cp(cp), lm5.is_known_cp(cp));
            assert_eq!(lm6.freq_rank(cp), lm5.freq_rank(cp));
        }
        for &l in &check_cps {
            for &r in &check_cps {
                assert_eq!(lm6.has_bigram(l, r), lm5.has_bigram(l, r), "has_bigram mismatch for ({l:#x}, {r:#x})");
            }
        }
        assert!(lm6.has_bigram(guo, c1041) && !lm6.has_bigram(guo, c1100));
        assert!(lm6.has_bigram(wo, c313) && !lm6.has_bigram(ext, wo));

        let queries: &[(&[u32], u32)] = &[
            (&[], wo), (&[], ext), (&[], unk_ext), (&[], EOS_CP),
            // lvl 0 hits & misses across w_bits = 0, 8, 10, 11
            (&[ext], wo), (&[wo], men), (&[wo], c260), (&[wo], c313), (&[wo], c1100),
            (&[guo], EOS_CP), (&[guo], c257), (&[guo], c1025), (&[guo], c1041), (&[guo], c1100),
            (&[c35], c36), (&[c35], wo),
            // lvl 1: deg > 8 binary search at w_bits = 10 ([BOS, wo]) & w_bits = 11 ([de, guo]), plus deg <= 8 at w_bits = 8
            (&[BOS_CP, wo], men), (&[BOS_CP, wo], ext), (&[BOS_CP, wo], c260), (&[BOS_CP, wo], c313), (&[BOS_CP, wo], c1100), (&[BOS_CP, wo], unk_ext),
            (&[de, guo], EOS_CP), (&[de, guo], c257), (&[de, guo], c1025), (&[de, guo], c1041), (&[de, guo], c313), (&[de, guo], c1100),
            (&[de, jia], EOS_CP), (&[de, jia], wo),
            (&[jia, guo], EOS_CP), (&[jia, guo], c1041), (&[jia, guo], c1100),
            // lvl 2: deg <= 8 and deg > 8 ([men, de, guo] at w_bits = 11) + lvl 0 miss backoff accumulation
            (&[BOS_CP, wo, men], de), (&[BOS_CP, wo, men], guo), (&[BOS_CP, wo, men], c1100),
            (&[wo, men, de], jia), (&[wo, men, de], guo), (&[wo, men, de], unk_bmp),
            (&[men, de, guo], EOS_CP), (&[men, de, guo], c257), (&[men, de, guo], c1025), (&[men, de, guo], c1041), (&[men, de, guo], c313), (&[men, de, guo], c1100),
            // lvl 3 (order 5) + history lengths 5 and 6
            (&[BOS_CP, wo, men, de], jia), (&[BOS_CP, wo, men, de], guo), (&[BOS_CP, wo, men, de], EOS_CP), (&[BOS_CP, wo, men, de], unk_ext),
            (&[wo, men, de, guo], EOS_CP), (&[wo, men, de, guo], c257), (&[wo, men, de, guo], c1041), (&[wo, men, de, guo], c1025), (&[wo, men, de, guo], c1100),
            (&[jia, BOS_CP, wo, men, de], jia), (&[ext, jia, wo, men, de, guo], c1041), (&[unk_ext, ext, wo, men, de, guo], c1100),
        ];

        let mut cache6 = FivegramProbCache::with_capacity(32);
        for pass in 0..3 {
            if pass == 2 { cache6.clear(); }
            for &(hist, target) in queries {
                let (p5, o5) = lm5.step_ln_prob_with_order(hist, target);
                let (p6, o6) = lm6.step_ln_prob_with_order(hist, target);
                assert_eq!(o6, o5, "order mismatch TGRLM06 vs TGRLM05 on hist={hist:?} target={target:#x}");
                assert!((p6 - p5).abs() < 1e-12, "score mismatch TGRLM06={p6} vs TGRLM05={p5} on hist={hist:?} target={target:#x}");

                let ctx6 = lm6.resolve_ctx(hist);
                let (pr, or) = lm6.step_ln_prob_with_resolved_ctx(&ctx6, target);
                assert_eq!(or, o6, "resolved order mismatch on hist={hist:?} target={target:#x}");
                assert!((pr - p6).abs() < 1e-12, "resolved score mismatch pr={pr} vs p6={p6} on hist={hist:?} target={target:#x}");

                let (pc, oc) = lm6.step_ln_prob_cached_with_resolved_ctx(&ctx6, target, &mut cache6);
                assert_eq!((pc.to_bits(), oc), (pr.to_bits(), or));
            }
        }
    }

    #[test]
    fn test_resolve_ctx_parity_across_all_backends() {
        let (tcs_bytes, tgr4_bytes) = build_matched_tcsknm03_and_tgrlm04();
        let (tgr5_bytes, tgr6_bytes, _) = build_matched_tgrlm05_and_tgrlm06();
        let backends = [
            FivegramLm::from_bytes(tcs_bytes).unwrap(),
            FivegramLm::from_bytes(tgr4_bytes).unwrap(),
            FivegramLm::from_bytes(tgr5_bytes).unwrap(),
            FivegramLm::from_bytes(tgr6_bytes).unwrap(),
        ];

        let (wo, men, ext, de, jia, unk_bmp, unk_ext) = ('我' as u32, '们' as u32, 0x20000u32, '的' as u32, '家' as u32, '好' as u32, 0x20B76u32);
        let histories: &[&[u32]] = &[
            &[],
            &[BOS_CP],
            &[wo],
            &[ext],
            &[unk_ext],
            &[BOS_CP, wo],
            &[wo, men],
            &[de, jia],
            &[BOS_CP, wo, men],
            &[wo, men, de],
            &[BOS_CP, wo, men, de],
            &[jia, BOS_CP, wo, men, de],
            &[unk_bmp, ext, BOS_CP, wo, men, de],
        ];
        let targets = [BOS_CP, EOS_CP, wo, men, ext, de, jia, unk_bmp, unk_ext];

        for lm in &backends {
            let mut cache = FivegramProbCache::with_capacity(32);
            for &hist in histories {
                let ctx = lm.resolve_ctx(hist);
                for &tgt in &targets {
                    let (p_direct, o_direct) = lm.step_ln_prob_with_order(hist, tgt);
                    let (p_res, o_res) = lm.step_ln_prob_with_resolved_ctx(&ctx, tgt);
                    assert_eq!(o_res, o_direct, "{} order mismatch hist={hist:?} tgt={tgt:#x}", lm.format_tag());
                    assert!((p_res - p_direct).abs() < 1e-12, "{} score mismatch p_res={p_res} p_direct={p_direct}", lm.format_tag());
                    let (p_cached, o_cached) = lm.step_ln_prob_cached_with_resolved_ctx(&ctx, tgt, &mut cache);
                    assert_eq!((p_cached.to_bits(), o_cached), (p_res.to_bits(), o_res));
                }
            }
        }
    }

    #[test]
    fn test_tgrlm06_corruption_returns_err_without_panic() {
        let (_, tgr6_bytes, vocab_strings) = build_matched_tgrlm05_and_tgrlm06();
        assert!(FivegramLm::from_bytes(tgr6_bytes.clone()).is_ok());

        // Truncated files & bad magic
        assert!(FivegramLm::from_bytes(b"TGRLM06\0".to_vec()).is_err());
        assert!(FivegramLm::from_bytes(vec![0u8; HEADER_SIZE_TGRLM06 - 1]).is_err());
        assert!(FivegramLm::from_bytes(tgr6_bytes[..tgr6_bytes.len() - 1].to_vec()).is_err());
        assert!(FivegramLm::from_bytes(tgr6_bytes[..tgr6_bytes.len() - 8].to_vec()).is_err());

        let lvl0 = TGRLM05_LEVEL_DESC_OFF;
        let lvl1 = TGRLM05_LEVEL_DESC_OFF + TGRLM05_LEVEL_DESC_BYTES;
        let lvl3 = TGRLM05_LEVEL_DESC_OFF + 3 * TGRLM05_LEVEL_DESC_BYTES;
        let succ_ckpt0 = rd_u64(&tgr6_bytes, lvl0 + 24) as usize;
        let succ_ckpt1 = rd_u64(&tgr6_bytes, lvl1 + 24) as usize;
        let ext_pal1 = rd_u64(&tgr6_bytes, TGRLM06_EXT_PAL_OFFS_OFF) as usize;
        let st1_off = rd_u64(&tgr6_bytes, lvl1 + 72) as usize;
        let st1_bytes = rd_u32(&tgr6_bytes, lvl1 + 108) as usize;
        let ext1_off = rd_u64(&tgr6_bytes, lvl1) as usize;
        let n_blks0 = vocab_strings.len().div_ceil(32);

        let patches: &[(usize, &[u8])] = &[
            (0, b"TGRLM07\0"),                                   // bad magic
            (8, &0u32.to_le_bytes()),                            // version 0
            (8, &2u32.to_le_bytes()),                            // version 2
            (12, &384u32.to_le_bytes()),                         // wrong header size
            (28, &2u32.to_le_bytes()),                           // vocab_count < 3
            (28, &70_000u32.to_le_bytes()),                      // vocab_count > 65535
            (38, &1u16.to_le_bytes()),                           // non-zero flags
            (56, &99u32.to_le_bytes()),                          // ctx_counts[0] != vocab_count
            (TGRLM05_CODEBOOKS_OFF, &f32::NAN.to_le_bytes()),    // NaN codebook
            (lvl0 + 106, &1u16.to_le_bytes()),                   // non-zero reserved_u16
            (lvl0 + 104, &8u16.to_le_bytes()),                   // non-zero lvl0 ext_bits
            (lvl1 + 104, &0u16.to_le_bytes()),                   // lvl1 ext_bits == 0
            (lvl1 + 104, &17u16.to_le_bytes()),                  // lvl1 ext_bits > 16
            (lvl1 + 100, &9999u32.to_le_bytes()),                // ext_pal_count > vocab / 2^w
            (TGRLM06_EXT_PAL_OFFS_OFF + 8, &1664u64.to_le_bytes()), // non-zero ext_pal_off with 0 count
            (ext_pal1, &9999u16.to_le_bytes()),                  // unsorted / out-of-range palette entry
            (lvl1, &((tgr6_bytes.len() - 4) as u64).to_le_bytes()), // truncated ext_tok (missing guard bytes)
            (lvl1 + 72, &((tgr6_bytes.len() - 4) as u64).to_le_bytes()), // truncated succ_targets (missing guard)
            (lvl1 + 108, &((st1_bytes + 1) as u32).to_le_bytes()), // mismatched succ_targets_bytes
            (lvl0 + 108, &1u32.to_le_bytes()),                   // bad lvl0 succ_targets_bytes
            (succ_ckpt0, &1u32.to_le_bytes()),                   // ckpt[0] != 0
            (succ_ckpt0 + 4, &9999u32.to_le_bytes()),            // non-monotonic CSR checkpoints
            (succ_ckpt0 + n_blks0 * 4, &9999u32.to_le_bytes()),  // ckpt sentinel mismatch
            (succ_ckpt1, &1u32.to_le_bytes()),                   // lvl1 ckpt[0] != 0
            (lvl3 + 48, &1664u64.to_le_bytes()),                 // lvl3 non-zero child CSR
            (ext1_off, &[0xFF, 0xFF]),                           // out-of-range ext_tok palette index
        ];
        for (idx, &(off, patch)) in patches.iter().enumerate() {
            let mut corrupt = tgr6_bytes.clone();
            corrupt[off..off + patch.len()].copy_from_slice(patch);
            assert!(FivegramLm::from_bytes(corrupt).is_err(), "expected Err for TGRLM06 corruption case #{idx} at offset {off}");
        }

        // Out-of-range r_0 >= deg_0 corruption test!
        // Under root 3 ("我", deg_0 = 310, w_bits = 10), item 0 of lvl 1 starts at bit 0 of st1_off.
        // Patching the first 10 bits to 1023 (>= 310) MUST be rejected with Err.
        {
            let mut corrupt = tgr6_bytes.clone();
            let orig = u16::from_le_bytes([corrupt[st1_off], corrupt[st1_off + 1]]);
            let patched = (orig & !0x03FF) | 0x03FF; // r_0 = 1023 >= deg_0 = 310
            corrupt[st1_off..st1_off + 2].copy_from_slice(&patched.to_le_bytes());
            assert!(FivegramLm::from_bytes(corrupt).is_err(), "expected Err for out-of-range r_0 >= deg_0");
        }
    }

    /// Build a custom `TGRLM06` binary from explicit vocab and `(o2, o3, o4, o5)` blocks.
    #[allow(clippy::type_complexity)]
    pub(super) fn build_custom_tgrlm06(
        vocab: &[(&str, u8)],
        all_orders: [&[(Vec<u16>, u8, Vec<(u16, u8)>)]; 4],
    ) -> Vec<u8> {
        let vocab_count = vocab.len();
        let quant_raw: [(i32, u32, i32, u32); 5] = [
            (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
            (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
            (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
            (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
            (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
        ];
        let codebooks: [[f32; 64]; 4] = std::array::from_fn(|lvl| {
            let (pmin_i, pstep_u, _, _) = quant_raw[lvl + 1];
            let (pmin, pstep) = (f64::from(pmin_i) / 1e7, f64::from(pstep_u) / 1e9);
            std::array::from_fn(|k| (pmin + f64::from((k * 4) as u32) * pstep) as f32)
        });

        type Node = (Vec<u16>, u16, u8, Vec<(u16, u8)>);
        let mut level_nodes: [Vec<Node>; 4] = Default::default();
        let mut o2_map: HashMap<u16, (u8, Vec<(u16, u8)>)> =
            all_orders[0].iter().map(|(c, b, s)| (c[0], (*b, s.clone()))).collect();
        for id in 0..vocab_count {
            let (b, s) = o2_map.remove(&(id as u16)).unwrap_or((0, Vec::new()));
            level_nodes[0].push((vec![id as u16], 0, b, s));
        }
        let mut child_starts: [Vec<u32>; 3] = Default::default();
        for lvl in 1..4 {
            let mut by_parent: HashMap<usize, Vec<Node>> = HashMap::new();
            for (ctx, bow, succs) in all_orders[lvl] {
                let p_idx = level_nodes[lvl - 1].iter().position(|n| n.0.as_slice() == &ctx[1..]).unwrap();
                by_parent.entry(p_idx).or_default().push((ctx.clone(), ctx[0], *bow, succs.clone()));
            }
            child_starts[lvl - 1].push(0);
            for p_idx in 0..level_nodes[lvl - 1].len() {
                if let Some(mut chs) = by_parent.remove(&p_idx) {
                    chs.sort_by_key(|c| c.1);
                    level_nodes[lvl].extend(chs);
                }
                child_starts[lvl - 1].push(level_nodes[lvl].len() as u32);
            }
        }
        let align4 = |buf: &mut Vec<u8>| while !buf.len().is_multiple_of(4) { buf.push(0); };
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
        let pack_q6 = |all_q6: &[u8]| -> Vec<u8> {
            let mut packed = vec![0u8; (all_q6.len() * 6).div_ceil(8)];
            for (idx, &q6) in all_q6.iter().enumerate() {
                let bp = idx * 6;
                packed[bp >> 3] |= (q6 & 0x3F) << (bp & 7);
                if (bp & 7) > 2 { packed[(bp >> 3) + 1] |= (q6 & 0x3F) >> (8 - (bp & 7)); }
            }
            packed
        };
        let lvl0_rank_maps: Vec<HashMap<u16, u16>> = level_nodes[0]
            .iter()
            .map(|n| n.3.iter().enumerate().map(|(r, &(tid, _))| (tid, r as u16)).collect())
            .collect();
        let ctx_counts: [u32; 4] = std::array::from_fn(|l| level_nodes[l].len() as u32);
        let succ_counts: [u32; 4] = std::array::from_fn(|l| level_nodes[l].iter().map(|n| n.3.len() as u32).sum());

        let mut buf = vec![0u8; HEADER_SIZE_TGRLM06];
        let (v_off, v_bytes) = write_test_vocab(&mut buf, vocab);
        let mut descs = [[0u8; TGRLM05_LEVEL_DESC_BYTES]; 4];
        for lvl in 0..4 {
            let ctx_c = level_nodes[lvl].len();
            let (ext_off, ext_w): (u64, u16) = if lvl == 0 || ctx_c == 0 {
                (0, 0)
            } else {
                let max_v = level_nodes[lvl].iter().map(|n| n.1).max().unwrap_or(0);
                let w = (u16::BITS - max_v.leading_zeros()).max(1) as u8;
                let pairs: Vec<(u16, u8)> = level_nodes[lvl].iter().map(|n| (n.1, w)).collect();
                let (blob, _) = write_test_bits_lsb(&pairs);
                align4(&mut buf);
                let off = buf.len() as u64;
                buf.extend_from_slice(&blob);
                (off, u16::from(w))
            };
            let (bow_data_off, bow_cnt) = if ctx_c == 0 {
                (0u64, 0u32)
            } else {
                align4(&mut buf);
                let off = buf.len() as u64;
                for n in &level_nodes[lvl] { buf.push(n.2); }
                (off, ctx_c as u32)
            };
            let succ_degs: Vec<u32> = level_nodes[lvl].iter().map(|n| n.3.len() as u32).collect();
            let (sc_off, sd_off, so_off, so_cnt) = write_succinct_csr(&mut buf, &succ_degs);
            let (cc_off, cd_off, co_off, co_cnt) = if lvl == 3 {
                (0, 0, 0, 0)
            } else {
                let c_degs: Vec<u32> = child_starts[lvl].windows(2).map(|w| w[1] - w[0]).collect();
                write_succinct_csr(&mut buf, &c_degs)
            };
            let mut all_q6 = Vec::new();
            let (st_off, sp_off, st_bytes): (u64, u64, u32) = if succ_counts[lvl] == 0 {
                (0, 0, 0)
            } else if lvl == 0 {
                align4(&mut buf);
                let t_off = buf.len() as u64;
                let mut cnt = 0usize;
                for n in &level_nodes[lvl] {
                    for &(tid, q6) in &n.3 {
                        buf.extend_from_slice(&tid.to_le_bytes());
                        all_q6.push(q6);
                        cnt += 1;
                    }
                }
                align4(&mut buf);
                let p_off = buf.len() as u64;
                buf.extend_from_slice(&pack_q6(&all_q6));
                (t_off, p_off, (cnt * 2) as u32)
            } else {
                let mut pairs = Vec::new();
                for n in &level_nodes[lvl] {
                    let root_n0 = *n.0.last().unwrap() as usize;
                    let w = root_rank_bits(level_nodes[0][root_n0].3.len());
                    for &(tid, q6) in &n.3 {
                        pairs.push((*lvl0_rank_maps[root_n0].get(&tid).unwrap(), w));
                        all_q6.push(q6);
                    }
                }
                let (blob, payload_bytes) = write_test_bits_lsb(&pairs);
                align4(&mut buf);
                let t_off = buf.len() as u64;
                buf.extend_from_slice(&blob);
                align4(&mut buf);
                let p_off = buf.len() as u64;
                buf.extend_from_slice(&pack_q6(&all_q6));
                (t_off, p_off, payload_bytes as u32)
            };
            let desc = &mut descs[lvl];
            for (k, v) in [ext_off, 0u64, bow_data_off, sc_off, sd_off, so_off, cc_off, cd_off, co_off, st_off, sp_off].into_iter().enumerate() {
                desc[k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            for (k, v) in [bow_cnt, so_cnt, co_cnt].into_iter().enumerate() {
                desc[88 + k * 4..92 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
            desc[104..106].copy_from_slice(&ext_w.to_le_bytes());
            desc[108..112].copy_from_slice(&st_bytes.to_le_bytes());
        }
        let total = buf.len() as u64;
        buf[0..8].copy_from_slice(MAGIC_TGRLM06);
        for (o, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM06 as u32), (24, 5), (28, vocab_count as u32)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(16, total), (40, v_off), (48, v_bytes)] {
            buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
            buf[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..4 {
            buf[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            buf[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        write_test_quant(&mut buf, 88, &quant_raw);
        for (lvl, cb) in codebooks.iter().enumerate() {
            for (k, &v) in cb.iter().enumerate() {
                let off = TGRLM05_CODEBOOKS_OFF + (lvl * 64 + k) * 4;
                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        for (lvl, desc) in descs.iter().enumerate() {
            let off = TGRLM05_LEVEL_DESC_OFF + lvl * TGRLM05_LEVEL_DESC_BYTES;
            buf[off..off + TGRLM05_LEVEL_DESC_BYTES].copy_from_slice(desc);
        }
        buf
    }

    /// Reproduce both Carbon Round-1 P0 `TGRLM06` CSR exploit vectors (negative `root_bit_delta`
    /// wraparound on shared blocks + past-EOF leading degree overrun on block 0) across both
    /// load-time `from_bytes` validation and post-open live `mmap` file mutation, plus `deg0 > 65536`.
    #[test]
    fn test_tgrlm06_csr_degree_sum_and_live_mmap_hardening() {
        use std::io::{Seek, SeekFrom, Write};

        // Vocab of 16,390 tokens so root 0 ("<unk>") can have w = 8 (deg0 = 2) and root 1 ("<s>")
        // can have w = 16 (deg0 = 16,385), producing root_bit_delta[0][1] = 72 - 9 * 16 = -72 < 0!
        let mut vocab_owned: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        for i in 0..16_387u32 {
            vocab_owned.push(char::from_u32(0x4E00 + i).unwrap().to_string());
        }
        let vocab: Vec<(&str, u8)> = vocab_owned.iter().map(|s| (s.as_str(), 120u8)).collect();
        let tok_cp = |id: usize| vocab_owned[id].chars().next().unwrap() as u32;

        let succ_root0: Vec<(u16, u8)> = vec![(3, 40), (4, 35)]; // deg0 = 2 -> w = 8
        let succ_root1: Vec<(u16, u8)> = (3u16..16_388u16).map(|t| (t, 30)).collect(); // deg0 = 16,385 -> w = 16

        // Vector 1: shared block 0 (32 lvl-1 nodes: 9 under n0=0 with w=8, 23 under n0=1 with w=16).
        // root_bit_delta[0][1] = 9*8 - 9*16 = -72 < 0. Inflating trailing degree byte deg[31] (local_idx >= 16)
        // shifts `lo` for node_idx = 16 below item_lo (9) to 0, making root_bit_delta + lo * 16 = -72 < 0!
        {
            let o2 = vec![(vec![0u16], 10u8, succ_root0.clone()), (vec![1u16], 12u8, succ_root1.clone())];
            let mut o3 = Vec::new();
            for i in 0..9u16 {
                o3.push((vec![10 + i, 0], 5, vec![(3, 42)]));
            }
            for i in 0..23u16 {
                o3.push((vec![20 + i, 1], 6, vec![(3, 45)]));
            }
            let valid = build_custom_tgrlm06(&vocab, [&o2, &o3, &[], &[]]);
            let lvl1 = TGRLM05_LEVEL_DESC_OFF + TGRLM05_LEVEL_DESC_BYTES;
            let succ_deg1 = rd_u64(&valid, lvl1 + 32) as usize;

            // (a) from_bytes rejects corrupted trailing degree byte in shared block 0.
            let mut corrupt = valid.clone();
            corrupt[succ_deg1 + 31] = 17;
            assert!(FivegramLm::from_bytes(corrupt).is_err(), "vector 1: from_bytes must reject inflated trailing CSR degree");

            // Also reject stray 255 byte in small block (< 255 span).
            let mut stray255 = valid.clone();
            stray255[succ_deg1 + 5] = 255;
            assert!(FivegramLm::from_bytes(stray255).is_err(), "from_bytes must reject stray 255 in small CSR block");

            // (b) Live mmap post-open mutation must NEVER panic at query time!
            let path = std::env::temp_dir().join(format!("tiger_test_tgrlm06_p0_vec1_{}.bin", std::process::id()));
            fs::write(&path, &valid).unwrap();
            let lm = FivegramLm::load(&path).unwrap();
            assert!(lm.is_mmap());
            {
                let mut f = fs::OpenOptions::new().write(true).open(&path).unwrap();
                f.seek(SeekFrom::Start((succ_deg1 + 31) as u64)).unwrap();
                f.write_all(&[17u8]).unwrap();
                f.sync_all().unwrap();
            }
            // Query node_idx = 16 (n0 = 1, ext = 20 + 7 = 27, local_idx = 16 >= 16)
            let hist = [tok_cp(27), BOS_CP];
            let target = tok_cp(3);
            let (p_direct, _) = lm.step_ln_prob_with_order(&hist, target);
            let ctx = lm.resolve_ctx(&hist);
            let (p_res, _) = lm.step_ln_prob_with_resolved_ctx(&ctx, target);
            assert!(p_direct.is_finite() && p_res.is_finite());
            drop(lm);
            let _ = fs::remove_file(&path);
        }

        // Vector 2: block 0 (32 lvl-1 nodes under n0=1 with w=16, n1_hi == 32) + block 1 (32 nodes under n0=0 with w=8).
        // Inflating leading degree byte deg[0] = 60 makes node_idx = 1 (local_idx < 16) compute lo = 60, hi = 61 <= total_items (64),
        // which would overrun succ_targets_bytes (32*16 + 32*8 = 768 bits = 96 bytes < 60*16/8 = 120 bytes) past EOF!
        {
            let o2 = vec![(vec![0u16], 10u8, succ_root1.clone()), (vec![1u16], 12u8, succ_root0.clone())];
            let mut o3 = Vec::new();
            for i in 0..32u16 {
                o3.push((vec![10 + i, 0], 5, vec![(3, 42)]));
            }
            for i in 0..32u16 {
                o3.push((vec![50 + i, 1], 6, vec![(3, 45)]));
            }
            let valid = build_custom_tgrlm06(&vocab, [&o2, &o3, &[], &[]]);
            let lvl1 = TGRLM05_LEVEL_DESC_OFF + TGRLM05_LEVEL_DESC_BYTES;
            let succ_deg1 = rd_u64(&valid, lvl1 + 32) as usize;

            // (a) from_bytes rejects inflated leading degree byte in block 0.
            let mut corrupt = valid.clone();
            corrupt[succ_deg1] = 60;
            assert!(FivegramLm::from_bytes(corrupt).is_err(), "vector 2: from_bytes must reject inflated leading CSR degree");

            // (b) Live mmap post-open mutation must NEVER panic at query time!
            let path = std::env::temp_dir().join(format!("tiger_test_tgrlm06_p0_vec2_{}.bin", std::process::id()));
            fs::write(&path, &valid).unwrap();
            let lm = FivegramLm::load(&path).unwrap();
            assert!(lm.is_mmap());
            {
                let mut f = fs::OpenOptions::new().write(true).open(&path).unwrap();
                f.seek(SeekFrom::Start(succ_deg1 as u64)).unwrap();
                f.write_all(&[60u8]).unwrap();
                f.sync_all().unwrap();
            }
            // Query node_idx = 1 (n0 = 0, ext = 11, local_idx = 1 < 16)
            let hist = [tok_cp(11), 0x20B76u32]; // unknown_id = 0
            let target = tok_cp(3);
            let (p_direct, _) = lm.step_ln_prob_with_order(&hist, target);
            let ctx = lm.resolve_ctx(&hist);
            let (p_res, _) = lm.step_ln_prob_with_resolved_ctx(&ctx, target);
            assert!(p_direct.is_finite() && p_res.is_finite());
            drop(lm);
            let _ = fs::remove_file(&path);
        }

        // Reject deg0 > 65_536 so `r0 = (h0 - lo0) as u16` can never truncate.
        {
            let big_succ: Vec<(u16, u8)> = (0..65_537usize).map(|i| ((i % 10) as u16, 20u8)).collect();
            let o2 = vec![(vec![3u16], 10u8, big_succ)];
            let small_vocab: Vec<(&str, u8)> = vocab[..16].to_vec();
            let bad = build_custom_tgrlm06(&small_vocab, [&o2, &[], &[], &[]]);
            let err = FivegramLm::from_bytes(bad).expect_err("deg0 = 65537 must be rejected");
            assert!(err.contains("65536"), "unexpected error: {err}");
        }
    }

    #[test]
    fn test_tgrlm06_python_rust_cross_language_parity() {
        use std::process::Command;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let tools_dir = repo_root.join("tools");
        if !tools_dir.join("colab_build_fivegram.py").is_file() {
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
            eprintln!("skipping test_tgrlm06_python_rust_cross_language_parity: neither python3+numpy nor uv available");
            return;
        };

        let out_bin = std::env::temp_dir().join(format!("tiger_xlang_tgrlm06_{}.bin", std::process::id()));
        let py_script = r#"
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import colab_build_fivegram as cbf

out_bin = Path(sys.argv[2])
arpa_path = out_bin.with_suffix(".arpa")
chars = ["我", "们", "的", "朋", "友", "家", "国"] + [chr(0x5200 + i) for i in range(290)]
l1 = ["-1.2000\t</s>", "-99.0000\t<s>\t-0.1200", "-4.5000\t<unk>"] + [
    f"{-1.6 - i * 0.006:.4f}\t{ch}\t-0.0900" for i, ch in enumerate(chars)
]
# Root "我" gets 270 bigrams (w_bits = 10 + CSR overflow >= 255); other roots get <= 256 (w_bits = 8).
l2 = [f"{-0.45 - (i % 30) * 0.05:.4f}\t我 {chars[i + 1]}\t-0.0800" for i in range(270)]
l2 += [
    "-0.3500\t<s> 我\t-0.1100",
    "-0.4200\t们 的\t-0.1000",
    "-0.4800\t的 朋\t-0.0900",
    "-0.4400\t的 家\t-0.0800",
    "-0.3800\t朋 友\t-0.0700",
    "-0.4000\t友 </s>",
    "-0.4100\t家 国\t-0.0600",
    "-0.3900\t国 </s>",
]
l3 = [
    "-0.2500\t<s> 我 们\t-0.0600",
    "-0.3000\t<s> 我 的\t-0.0500",
    "-0.2800\t我 们 的\t-0.0700",
    "-0.2900\t们 的 朋\t-0.0600",
    "-0.3100\t们 的 家\t-0.0500",
    "-0.2400\t的 朋 友\t-0.0400",
    "-0.2600\t的 家 国",
]
l4 = [
    "-0.2000\t<s> 我 们 的\t-0.0500",
    "-0.2200\t我 们 的 朋\t-0.0400",
    "-0.2100\t们 的 朋 友\t-0.0300",
]
l5 = [
    "-0.1500\t<s> 我 们 的 朋",
    "-0.1600\t我 们 的 朋 友",
    "-0.1800\t们 的 朋 友 </s>",
]
arpa_path.write_text(
    f"\\data\\\nngram 1={len(l1)}\nngram 2={len(l2)}\nngram 3={len(l3)}\nngram 4={len(l4)}\nngram 5={len(l5)}\n\n"
    "\\1-grams:\n" + "\n".join(l1) + "\n\n\\2-grams:\n" + "\n".join(l2)
    + "\n\n\\3-grams:\n" + "\n".join(l3) + "\n\n\\4-grams:\n" + "\n".join(l4)
    + "\n\n\\5-grams:\n" + "\n".join(l5) + "\n\n\\end\\\n",
    encoding="utf-8",
)
model = cbf.parse_arpa_to_numpy(arpa_path, allowed_chars=None, max_vocab=1000)
pruned = cbf.prune_and_renormalize(model, {}, target_mb=2.0, fmt="tgrlm06")
cbf.write_tgrlm06(pruned, out_bin, force_sparse_bow=True)
arpa_path.unlink(missing_ok=True)

BOS, EOS = cbf.BOS_CP, cbf.EOS_CP
wo, men, de, peng, you, jia, guo = [ord(c) for c in "我们的朋友家国"]
c260, oov = ord(chars[260]), ord("饕")
queries = [
    ([], wo), ([], oov), ([], EOS),
    ([BOS], wo), ([wo], men), ([wo], c260), ([wo], oov), ([men], de), ([de], jia),
    ([BOS, wo], men), ([BOS, wo], de), ([BOS, wo], c260), ([BOS, wo], oov),
    ([wo, men], de), ([men, de], peng), ([men, de], jia), ([de, peng], you), ([de, jia], guo),
    ([BOS, wo, men], de), ([wo, men, de], peng), ([wo, men, de], jia), ([men, de, peng], you),
    ([BOS, wo, men, de], peng), ([BOS, wo, men, de], oov),
    ([wo, men, de, peng], you), ([men, de, peng, you], EOS),
    ([jia, wo, men, de, peng], you),
]
reader = cbf.TGRLM06Reader(out_bin)
try:
    out = [{"hist": h, "tgt": t, "lp": reader.step_ln_prob(h, t)} for h, t in queries]
finally:
    reader.close()
print("JSON_OUT:" + json.dumps(out))
"#;
        let output = Command::new(py_bin)
            .args(py_prefix)
            .args(["-c", py_script, tools_dir.to_str().unwrap(), out_bin.to_str().unwrap()])
            .output()
            .expect("failed running Python TGRLM06 parity script");
        assert!(
            output.status.success(),
            "Python TGRLM06 parity script failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );

        let lm = FivegramLm::load(&out_bin).expect("Rust FivegramLm::load must accept Python-built TGRLM06");
        assert_eq!(lm.format_tag(), "TGRLM06");
        assert!(lm.is_mmap());

        let stdout_str = String::from_utf8_lossy(&output.stdout);
        let json_line = stdout_str
            .lines()
            .find_map(|l| l.strip_prefix("JSON_OUT:"))
            .unwrap_or_else(|| panic!("missing JSON_OUT line in Python stdout:\n{stdout_str}"));
        let rows: Vec<serde_json::Value> = serde_json::from_str(json_line).expect("valid JSON from Python");
        assert!(rows.len() >= 25);
        for (idx, row) in rows.iter().enumerate() {
            let hist: Vec<u32> = row["hist"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let tgt = row["tgt"].as_u64().unwrap() as u32;
            let py_lp = row["lp"].as_f64().unwrap();
            let (rs_lp, _) = lm.step_ln_prob_with_order(&hist, tgt);
            let ctx = lm.resolve_ctx(&hist);
            let (rs_res, _) = lm.step_ln_prob_with_resolved_ctx(&ctx, tgt);
            assert!(
                (rs_lp - py_lp).abs() < 1e-6,
                "TGRLM06 Python<->Rust mismatch #{idx} hist={hist:?} tgt={tgt:#x}: rust={rs_lp} py={py_lp}"
            );
            assert!((rs_res - rs_lp).abs() < 1e-12, "resolved ctx drift #{idx}");
        }
        drop(lm);
        let _ = fs::remove_file(&out_bin);
    }

    /// Build matched `TCSKNM03`, `TGRLM04`, `TGRLM05`, and `TGRLM06` binaries over a CJK test vocab
    /// (`我`, `们`, `的`, `朋`, `友`, `家`, `国`) with 100% `G_2` closure and orders 1..=5.
    pub(crate) fn build_matched_fivegram_backends() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let vocab: &[(&str, u8)] = &[
        ("<unk>", 10), ("<s>", 20), ("</s>", 20),
        ("我", 200), ("们", 185), ("的", 230), ("朋", 150), ("友", 160), ("家", 170), ("国", 175),
    ];
    let quant_raw: [(i32, u32, i32, u32); 5] = [
        (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
        (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
        (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
        (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
        (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
    ];
    let codebooks: [[f32; 64]; 4] = std::array::from_fn(|lvl| {
        let (pmin_i, pstep_u, _, _) = quant_raw[lvl + 1];
        let (pmin, pstep) = (f64::from(pmin_i) / 1e7, f64::from(pstep_u) / 1e9);
        std::array::from_fn(|k| (pmin + f64::from((k * 4) as u32) * pstep) as f32)
    });

    type OwnedBlock = (Vec<u16>, u8, Vec<(u16, u8)>);
    type SliceBlock<'a> = (&'a [u16], u8, &'a [(u16, u8)]);

    let o2: Vec<OwnedBlock> = vec![
        (vec![1], 20, vec![(3, 50), (8, 30), (9, 34)]),
        (vec![3], 45, vec![(4, 54), (5, 42), (8, 28)]),
        (vec![4], 35, vec![(2, 22), (5, 56), (6, 36)]),
        (vec![5], 50, vec![(6, 52), (7, 30), (8, 44), (9, 40)]),
        (vec![6], 30, vec![(7, 58), (8, 24)]),
        (vec![7], 25, vec![(2, 48), (8, 32), (9, 38)]),
        (vec![8], 28, vec![(2, 44), (9, 50)]),
        (vec![9], 26, vec![(2, 46), (8, 42)]),
    ];
    let o3: Vec<OwnedBlock> = vec![
        (vec![1, 3], 40, vec![(4, 58), (5, 44)]),
        (vec![3, 4], 42, vec![(5, 60), (6, 40)]),
        (vec![4, 5], 48, vec![(6, 56), (8, 46), (9, 42)]),
        (vec![5, 6], 34, vec![(7, 61)]),
        (vec![6, 7], 20, vec![(2, 52), (8, 36)]),
        (vec![5, 8], 22, vec![(9, 54)]),
    ];
    let o4: Vec<OwnedBlock> = vec![
        (vec![1, 3, 4], 55, vec![(5, 61)]),
        (vec![3, 4, 5], 60, vec![(6, 59), (8, 48)]),
        (vec![4, 5, 6], 40, vec![(7, 62)]),
        (vec![5, 6, 7], 18, vec![(2, 55), (8, 40)]),
    ];
    let o5: Vec<OwnedBlock> = vec![
        (vec![1, 3, 4, 5], 65, vec![(6, 62), (8, 49)]),
        (vec![3, 4, 5, 6], 35, vec![(7, 63)]),
        (vec![4, 5, 6, 7], 15, vec![(2, 58), (8, 44)]),
    ];
    let all_orders = [&o2, &o3, &o4, &o5];

    let to_tcs_blocks = |ord: &[OwnedBlock]| -> Vec<OwnedBlock> {
        ord.iter().map(|(c, b, s)| (c.clone(), *b, s.iter().map(|&(t, q6)| (t, q6 * 4)).collect())).collect()
    };
    let (t2, t3, t4, t5) = (to_tcs_blocks(&o2), to_tcs_blocks(&o3), to_tcs_blocks(&o4), to_tcs_blocks(&o5));
    fn as_tcs_slices(v: &[OwnedBlock]) -> Vec<SliceBlock<'_>> {
        v.iter().map(|(c, b, s)| (c.as_slice(), *b, s.as_slice())).collect()
    }
    let (s2, s3, s4, s5) = (as_tcs_slices(&t2), as_tcs_slices(&t3), as_tcs_slices(&t4), as_tcs_slices(&t5));
    let tcs_bytes = build_test_tcsknm03_with_quant(vocab, [&s2, &s3, &s4, &s5], &quant_raw);

    type Node = (Vec<u16>, u16, u8, Vec<(u16, u8)>);
    let vocab_count = vocab.len();
    let mut level_nodes: [Vec<Node>; 4] = Default::default();
    let mut o2_map: HashMap<u16, (u8, Vec<(u16, u8)>)> =
        o2.iter().map(|(c, b, s)| (c[0], (*b, s.clone()))).collect();
    for id in 0..vocab_count {
        let (b, s) = o2_map.remove(&(id as u16)).unwrap_or((0, Vec::new()));
        level_nodes[0].push((vec![id as u16], 0, b, s));
    }
    let mut child_starts: [Vec<u32>; 3] = Default::default();
    for lvl in 1..4 {
        let mut by_parent: HashMap<usize, Vec<Node>> = HashMap::new();
        for (ctx, bow, succs) in all_orders[lvl] {
            let p_idx = level_nodes[lvl - 1].iter().position(|n| n.0.as_slice() == &ctx[1..]).unwrap();
            by_parent.entry(p_idx).or_default().push((ctx.clone(), ctx[0], *bow, succs.clone()));
        }
        child_starts[lvl - 1].push(0);
        for p_idx in 0..level_nodes[lvl - 1].len() {
            if let Some(mut chs) = by_parent.remove(&p_idx) {
                chs.sort_by_key(|c| c.1);
                level_nodes[lvl].extend(chs);
            }
            child_starts[lvl - 1].push(level_nodes[lvl].len() as u32);
        }
    }
    let align4 = |buf: &mut Vec<u8>| while !buf.len().is_multiple_of(4) { buf.push(0); };
    let ctx_counts: [u32; 4] = std::array::from_fn(|l| level_nodes[l].len() as u32);
    let succ_counts: [u32; 4] = std::array::from_fn(|l| level_nodes[l].iter().map(|n| n.3.len() as u32).sum());

    let tgr4_bytes = {
        let mut buf = vec![0u8; HEADER_SIZE_TGRLM04];
        let (v_off, v_bytes) = write_test_vocab(&mut buf, vocab);
        let mut descs = [[0u8; 40]; 4];
        for lvl in 0..4 {
            let ext_off = if lvl == 0 { 0 } else {
                align4(&mut buf);
                let off = buf.len() as u64;
                for n in &level_nodes[lvl] { buf.extend_from_slice(&n.1.to_le_bytes()); }
                off
            };
            align4(&mut buf);
            let bow_off = buf.len() as u64;
            for n in &level_nodes[lvl] { buf.push(n.2); }
            align4(&mut buf);
            let ss_off = buf.len() as u64;
            let mut cum = 0u32;
            buf.extend_from_slice(&cum.to_le_bytes());
            for n in &level_nodes[lvl] {
                cum += n.3.len() as u32;
                buf.extend_from_slice(&cum.to_le_bytes());
            }
            let cs_off = if lvl == 3 { 0 } else {
                align4(&mut buf);
                let off = buf.len() as u64;
                for &v in &child_starts[lvl] { buf.extend_from_slice(&v.to_le_bytes()); }
                off
            };
            align4(&mut buf);
            let sd_off = buf.len() as u64;
            for n in &level_nodes[lvl] {
                for &(tid, q6) in &n.3 {
                    buf.extend_from_slice(&tid.to_le_bytes());
                    buf.push(q6 * 4);
                }
            }
            for (k, v) in [ext_off, bow_off, ss_off, cs_off, sd_off].into_iter().enumerate() {
                descs[lvl][k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        let total = buf.len() as u64;
        buf[0..8].copy_from_slice(MAGIC_TGRLM04);
        for (o, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM04 as u32), (24, 5), (28, vocab_count as u32)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(16, total), (40, v_off), (48, v_bytes)] {
            buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
            buf[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..4 {
            buf[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            buf[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        write_test_quant(&mut buf, 88, &quant_raw);
        for (l, d) in descs.iter().enumerate() { buf[168 + l * 40..208 + l * 40].copy_from_slice(d); }
        buf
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
        for &dg in degs { buf.push(dg as u8); }
        (ckpt_off, deg_off, 0, 0)
    };
    let pack_q6 = |all_q6: &[u8]| -> Vec<u8> {
        let mut packed = vec![0u8; (all_q6.len() * 6).div_ceil(8)];
        for (idx, &q6) in all_q6.iter().enumerate() {
            let bp = idx * 6;
            packed[bp >> 3] |= (q6 & 0x3F) << (bp & 7);
            if (bp & 7) > 2 { packed[(bp >> 3) + 1] |= (q6 & 0x3F) >> (8 - (bp & 7)); }
        }
        packed
    };

    let tgr5_bytes = {
        let mut buf = vec![0u8; HEADER_SIZE_TGRLM05];
        let (v_off, v_bytes) = write_test_vocab(&mut buf, vocab);
        let mut descs = [[0u8; TGRLM05_LEVEL_DESC_BYTES]; 4];
        for lvl in 0..4 {
            let ctx_c = level_nodes[lvl].len();
            let ext_off: u64 = if lvl == 0 || ctx_c == 0 {
                0
            } else {
                align4(&mut buf);
                let off = buf.len() as u64;
                for n in &level_nodes[lvl] { buf.extend_from_slice(&n.1.to_le_bytes()); }
                off
            };
            align4(&mut buf);
            let bow_data_off = buf.len() as u64;
            for n in &level_nodes[lvl] { buf.push(n.2); }
            let succ_degs: Vec<u32> = level_nodes[lvl].iter().map(|n| n.3.len() as u32).collect();
            let (sc_off, sd_off, so_off, so_cnt) = write_succinct_csr(&mut buf, &succ_degs);
            let (cc_off, cd_off, co_off, co_cnt) = if lvl == 3 {
                (0, 0, 0, 0)
            } else {
                let c_degs: Vec<u32> = child_starts[lvl].windows(2).map(|w| w[1] - w[0]).collect();
                write_succinct_csr(&mut buf, &c_degs)
            };
            let mut all_q6 = Vec::new();
            align4(&mut buf);
            let st_off = buf.len() as u64;
            for n in &level_nodes[lvl] {
                for &(tid, q6) in &n.3 {
                    buf.extend_from_slice(&tid.to_le_bytes());
                    all_q6.push(q6);
                }
            }
            align4(&mut buf);
            let sp_off = buf.len() as u64;
            buf.extend_from_slice(&pack_q6(&all_q6));
            let desc = &mut descs[lvl];
            for (k, v) in [ext_off, 0u64, bow_data_off, sc_off, sd_off, so_off, cc_off, cd_off, co_off, st_off, sp_off].into_iter().enumerate() {
                desc[k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            for (k, v) in [ctx_c as u32, so_cnt, co_cnt].into_iter().enumerate() {
                desc[88 + k * 4..92 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let total = buf.len() as u64;
        buf[0..8].copy_from_slice(MAGIC_TGRLM05);
        for (o, v) in [(8, 1u32), (12, HEADER_SIZE_TGRLM05 as u32), (24, 5), (28, vocab_count as u32)] {
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(16, total), (40, v_off), (48, v_bytes)] {
            buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (o, v) in [(32, 0u16), (34, 1), (36, 2), (38, 0)] {
            buf[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..4 {
            buf[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            buf[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        write_test_quant(&mut buf, 88, &quant_raw);
        for (lvl, cb) in codebooks.iter().enumerate() {
            for (k, &v) in cb.iter().enumerate() {
                let off = TGRLM05_CODEBOOKS_OFF + (lvl * 64 + k) * 4;
                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        for (lvl, d) in descs.iter().enumerate() {
            buf[TGRLM05_LEVEL_DESC_OFF + lvl * TGRLM05_LEVEL_DESC_BYTES..TGRLM05_LEVEL_DESC_OFF + (lvl + 1) * TGRLM05_LEVEL_DESC_BYTES].copy_from_slice(d);
        }
        buf
    };

    let tgr6_bytes = build_custom_tgrlm06(vocab, [&o2, &o3, &o4, &o5]);
    (tcs_bytes, tgr4_bytes, tgr5_bytes, tgr6_bytes)
}

    #[test]
    fn test_has_full_g2_closure_only_for_tgrlm06() {
        let (tcs, tgr4, tgr5, tgr6) = build_matched_fivegram_backends();
        assert!(!FivegramLm::from_bytes(tcs).unwrap().has_full_g2_closure());
        assert!(!FivegramLm::from_bytes(tgr4).unwrap().has_full_g2_closure());
        assert!(!FivegramLm::from_bytes(tgr5).unwrap().has_full_g2_closure());
        assert!(FivegramLm::from_bytes(tgr6).unwrap().has_full_g2_closure());
    }

    #[test]
    fn test_decode_single_utf8_cp_matches_std() {
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"\x7F",
            b"\x80",
            b"\xC0\xAF",       // overlong 2-byte
            b"\xC2\xA9",       // '©'
            b"\xE0\x80\x80",   // overlong 3-byte
            b"\xE0\xA0\x80",   // U+0800
            b"\xED\xA0\x80",   // surrogate U+D800
            b"\xED\xBF\xBF",   // surrogate U+DFFF
            "我".as_bytes(),
            "我们".as_bytes(),
            "\u{20000}".as_bytes(),
            b"\xF0\x80\x80\x80", // overlong 4-byte
            b"\xF4\x90\x80\x80", // > U+10FFFF
            "<unk>".as_bytes(),
        ];
        for &s in samples {
            let expected = std::str::from_utf8(s).ok().and_then(|st| {
                let mut it = st.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => Some(c as u32),
                    _ => None,
                }
            });
            assert_eq!(decode_single_utf8_cp(s), expected, "mismatch on {s:?}");
        }
    }

    #[test]
    fn test_tgrlm06_counting_rank_exact_parity_with_sort_by() {
        let verify_blob = |d: &[u8]| {
            let fg = FivegramLm::from_bytes(d.to_vec()).expect("valid TGRLM06");
            let vocab_count = rd_u32(d, 28) as usize;
            let vocab_offset = rd_u64(d, 40) as usize;
            let vocab_bytes = rd_u64(d, 48) as usize;
            let quant0 = parse_quant_table(d, 88, 1e9)[0];
            let vb = &d[vocab_offset..vocab_offset + vocab_bytes];

            let mut id2cp: Vec<Option<u32>> = Vec::with_capacity(vocab_count);
            let mut unigram_log10: Vec<f64> = Vec::with_capacity(vocab_count);
            let mut pos = 0usize;
            for _ in 0..vocab_count {
                let tok_len = rd_u16(vb, pos) as usize;
                let tok = &vb[pos + 2..pos + 2 + tok_len];
                let q = vb[pos + 2 + tok_len];
                unigram_log10.push(quant0.pmin + f64::from(q) * quant0.pstep);
                let one = std::str::from_utf8(tok).ok().and_then(|s| {
                    let mut it = s.chars();
                    match (it.next(), it.next()) {
                        (Some(c), None) => Some(c as u32),
                        _ => None,
                    }
                });
                id2cp.push(one);
                pos += 2 + tok_len + 2;
            }

            let mut order: Vec<usize> = (0..vocab_count).collect();
            order.sort_by(|&a, &b| unigram_log10[b].total_cmp(&unigram_log10[a]));
            let mut ref_rank: HashMap<u32, usize> = HashMap::with_capacity(vocab_count);
            for (rank, &id) in order.iter().enumerate() {
                if let Some(cp) = id2cp[id] {
                    ref_rank.insert(cp, rank + 1);
                }
            }
            for (&cp, &expected) in &ref_rank {
                assert_eq!(
                    fg.freq_rank(cp),
                    expected,
                    "freq_rank mismatch for U+{cp:04X}: got {} vs sort_by {expected}",
                    fg.freq_rank(cp)
                );
            }
            assert_eq!(fg.freq_rank(0x10FFFE), usize::MAX);
        };

        // 1. Synthetic multi-width TGRLM06 (1120 vocab entries with many tie buckets).
        let (_, synth_tgr6, _) = build_matched_tgrlm05_and_tgrlm06();
        verify_blob(&synth_tgr6);

        // 2. Real production TGRLM06-Max (19,500 vocab entries) when present on disk.
        let real_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/tiger-fivegram-tgrlm06-max.bin");
        if real_path.is_file() {
            let raw = fs::read(&real_path).expect("read real TGRLM06-Max");
            verify_blob(&raw);
        }
    }
}
