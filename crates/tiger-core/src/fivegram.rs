//! Safe, zero-copy `mmap`-backed `TGRLM06` Succinct Reverse-History Context Trie 5-gram reader (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;

const MAGIC_TGRLM06: &[u8; 8] = b"TGRLM06\0";
const HEADER_SIZE_TGRLM06: usize = 1664;
const TGRLM06_CODEBOOKS_OFF: usize = 168;
const TGRLM06_LEVEL_DESC_OFF: usize = 1192;
const TGRLM06_LEVEL_DESC_BYTES: usize = 112;
const TGRLM06_EXT_PAL_OFFS_OFF: usize = 1640;
const UNK_LOG10_FLOOR: f64 = -9.8;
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
fn decode_backoff(qv: u32, q: Quant) -> f64 {
    if qv == 0 { 0.0 } else { q.bmin + f64::from(qv - 1) * q.bstep }
}

fn parse_quant_table(d: &[u8], base: usize) -> [Quant; 5] {
    std::array::from_fn(|i| {
        let p = base + i * 16;
        Quant {
            pmin: f64::from(rd_u32(d, p) as i32) / 1e7,
            pstep: f64::from(rd_u32(d, p + 4)) / 1e9,
            bmin: f64::from(rd_u32(d, p + 8) as i32) / 1e7,
            bstep: f64::from(rd_u32(d, p + 12)) / 1e9,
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

fn parse_vocab_section(vb: &[u8], vocab_count: usize, unknown_id: u16, quant0: Quant) -> Result<ParsedVocab, String> {
    let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> =
        vec![unknown_id; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
    let mut ext_cp2id = HashMap::new();
    let mut id2cp: Vec<u32> = Vec::with_capacity(vocab_count);
    let mut unigram_log10 = Vec::with_capacity(vocab_count);
    let mut id_qp: Vec<u8> = Vec::with_capacity(vocab_count);
    let mut qp_counts = [0u32; 256];
    let vblen = vb.len();
    let mut pos = 0usize;

    for id in 0..vocab_count {
        if vblen.saturating_sub(pos) < 2 {
            return Err("Truncated TGRLM06 vocab entry".to_string());
        }
        let tok_len = rd_u16(vb, pos) as usize;
        let len_end = pos + 2;
        if tok_len > vblen - len_end || vblen - len_end - tok_len < 2 {
            return Err("Truncated TGRLM06 vocab entry".to_string());
        }
        let token_end = len_end + tok_len;
        let qp_b = vb[token_end];
        unigram_log10.push(quant0.pmin + f64::from(qp_b) * quant0.pstep);
        id_qp.push(qp_b);
        qp_counts[usize::from(qp_b)] += 1;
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
        pos = token_end + 2;
    }

    let mut bmp_freq_rank: Box<[u16; BMP_TABLE_LEN]> = vec![u16::MAX; BMP_TABLE_LEN].into_boxed_slice().try_into().unwrap();
    let mut ext_freq_rank = HashMap::new();
    let strictly_monotonic_u8 = quant0.pmin.is_finite()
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
                return Err("Invalid TGRLM06 lvl0 CSR overflow alignment".to_string());
            }
            let exact = rd_u32(ovfs, ovf_cursor * 8 + 4) as usize;
            ovf_cursor += 1;
            exact
        };
        cum = cum.checked_add(deg).ok_or_else(|| "TGRLM06 lvl0 CSR sum overflow".to_string())?;
        if cum > csr.total_items {
            return Err("Invalid TGRLM06 lvl0 CSR total exceeded".to_string());
        }
        starts[node + 1] = cum as u32;
    }
    if cum != csr.total_items || ovf_cursor != csr.ovf_count {
        return Err("Invalid TGRLM06 lvl0 CSR total mismatch".to_string());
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

fn validate_tgrlm06_bow(
    d: &[u8], ctx_c: usize, bow_rank_off: usize, bow_data_off: usize, bow_count: usize,
) -> Result<(), String> {
    if bow_data_off == 0 {
        if bow_rank_off != 0 || bow_count != 0 {
            return Err("Invalid TGRLM06 empty bow metadata".to_string());
        }
    } else if bow_rank_off != 0 {
        if ctx_c == 0 || bow_count == 0 || bow_count > ctx_c {
            return Err("Invalid TGRLM06 sparse bow count".to_string());
        }
        let num_blocks = ctx_c.div_ceil(32);
        let rank_end = check_bounds(bow_rank_off, num_blocks, 8, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 bow_rank bounds")?;
        check_bounds(bow_data_off, bow_count, 1, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 bow_data bounds")?;
        let rank_sub = &d[bow_rank_off..rank_end];
        let mut expected_cum = 0u64;
        for (blk, chunk) in rank_sub.as_chunks::<8>().0.iter().enumerate() {
            let bm = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let cum = u64::from(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
            if cum != expected_cum {
                return Err("Invalid TGRLM06 bow_rank cumulative offset".to_string());
            }
            if blk + 1 == num_blocks {
                let rem = ctx_c & 31;
                if rem != 0 && (bm & !((1u32 << rem) - 1)) != 0 {
                    return Err("Invalid TGRLM06 bow_rank trailing bits".to_string());
                }
            }
            expected_cum += u64::from(bm.count_ones());
        }
        if expected_cum != bow_count as u64 {
            return Err("Invalid TGRLM06 bow_rank total count mismatch".to_string());
        }
    } else {
        if ctx_c == 0 || bow_count != ctx_c {
            return Err("Invalid TGRLM06 dense bow count".to_string());
        }
        check_bounds(bow_data_off, ctx_c, 1, HEADER_SIZE_TGRLM06, d.len(), "Invalid TGRLM06 dense bow bounds")?;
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
fn decode_tgrlm06_bow(d: &[u8], lm: &SuccinctTrieLevel, node_idx: usize, q: Quant) -> f64 {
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
            return Err(format!("Invalid TGRLM06 empty {label} CSR metadata"));
        }
        return Ok(SuccinctCsr::default());
    }
    let num_blocks = ctx_count.div_ceil(32);
    let ckpt_len = num_blocks.checked_add(1).ok_or_else(|| format!("TGRLM06 {label} CSR overflow"))?;
    let ckpt_end = check_bounds(ckpt_off, ckpt_len, 4, HEADER_SIZE_TGRLM06, d.len(), &format!("Invalid TGRLM06 {label} checkpoint bounds"))?;
    let deg_end = check_bounds(deg_off, ctx_count, 1, HEADER_SIZE_TGRLM06, d.len(), &format!("Invalid TGRLM06 {label} degree bounds"))?;
    let ovf_end = if ovf_count > 0 {
        check_bounds(ovf_off, ovf_count, 8, HEADER_SIZE_TGRLM06, d.len(), &format!("Invalid TGRLM06 {label} overflow bounds"))?
    } else if ovf_off != 0 {
        return Err(format!("Invalid TGRLM06 {label} non-zero overflow offset with zero count"));
    } else {
        0
    };
    let ckpts = d[ckpt_off..ckpt_end].as_chunks::<4>().0;
    let degs = &d[deg_off..deg_end];
    let ovfs = if ovf_count > 0 { &d[ovf_off..ovf_end] } else { &[] };
    if u32::from_le_bytes(ckpts[0]) != 0 || (u32::from_le_bytes(ckpts[num_blocks]) as usize) != total_items {
        return Err(format!("Invalid TGRLM06 {label} CSR checkpoint endpoints"));
    }
    let mut ovf_idx = 0usize;
    let mut blk_start = 0usize;
    for blk in 0..num_blocks {
        let blk_end = u32::from_le_bytes(ckpts[blk + 1]) as usize;
        let blk_span = blk_end
            .checked_sub(blk_start)
            .ok_or_else(|| format!("Invalid TGRLM06 {label} CSR non-monotonic checkpoints"))?;
        let base_node = blk << 5;
        let end_node = (base_node + 32).min(ctx_count);
        if blk_span < 255 {
            // Any byte == 255 forces sum >= 255 > blk_span, guaranteeing rejection without per-byte branching.
            let sum: usize = degs[base_node..end_node].iter().map(|&b| usize::from(b)).sum();
            if sum != blk_span {
                return Err(format!("Invalid TGRLM06 {label} CSR block degree sum mismatch"));
            }
        } else {
            let mut sum = 0usize;
            for (offset, &b) in degs[base_node..end_node].iter().enumerate() {
                let node = base_node + offset;
                let deg = if b < 255 {
                    usize::from(b)
                } else {
                    if ovf_idx >= ovf_count {
                        return Err(format!("Invalid TGRLM06 {label} CSR missing overflow entry"));
                    }
                    let ovf_node = rd_u32(ovfs, ovf_idx * 8) as usize;
                    let exact_deg = rd_u32(ovfs, ovf_idx * 8 + 4) as usize;
                    if ovf_node != node || exact_deg < 255 || exact_deg > blk_span {
                        return Err(format!("Invalid TGRLM06 {label} CSR overflow entry"));
                    }
                    ovf_idx += 1;
                    exact_deg
                };
                sum = sum
                    .checked_add(deg)
                    .ok_or_else(|| format!("Invalid TGRLM06 {label} CSR degree sum overflow"))?;
            }
            if sum != blk_span {
                return Err(format!("Invalid TGRLM06 {label} CSR block degree sum mismatch"));
            }
        }
        blk_start = blk_end;
    }
    if ovf_idx != ovf_count {
        return Err(format!("Invalid TGRLM06 {label} CSR overflow entry"));
    }
    Ok(SuccinctCsr { ctx_count, total_items, ckpt_off, deg_off, ovf_off, ovf_count })
}

pub struct FivegramLm {
    data: MmapBytes,
    pub vocab_count: usize,
    unknown_id: u16,
    bos_id: u16,
    eos_id: u16,
    levels: Box<[SuccinctTrieLevel; 4]>,
    prob_codebooks: Box<[[f32; 64]; 4]>,
    lvl0_succ_starts: Box<[u32]>,
    lvl0_child_starts: Box<[u32]>,
    lvl0_rank_bits: Box<[u8]>,
    root_bit_delta: [Box<[i64]>; 3],
    ext_bits: [u8; 3],
    ext_to_pal: [Option<Box<[u16]>>; 3],
    quant: [Quant; 5],
    vocab: ParsedVocab,
}

impl std::fmt::Debug for FivegramLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FivegramLm").field("vocab_count", &self.vocab_count).finish()
    }
}

impl FivegramLm {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = MmapBytes::open_mmap(path).or_else(|e1| {
            fs::read(path)
                .map(MmapBytes::from_vec)
                .map_err(|e2| format!("Failed reading 5-gram file {} (mmap: {e1}; read: {e2})", path.display()))
        })?;
        Self::from_mmap_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> { Self::from_mmap_bytes(MmapBytes::from_vec(data)) }
    pub fn is_mmap(&self) -> bool { self.data.is_mapped() }
    pub fn format_tag(&self) -> &'static str { "TGRLM06" }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < HEADER_SIZE_TGRLM06 || &d[0..8] != MAGIC_TGRLM06 {
            return Err("Invalid 5-gram magic header (expected TGRLM06)".to_string());
        }
        let ver = rd_u32(d, 8);
        if ver != 1 {
            return Err(format!("Unsupported TGRLM06 version: {ver}"));
        }
        if rd_u32(d, 12) as usize != HEADER_SIZE_TGRLM06
            || rd_off(d, 16, "Invalid 5-gram file size")? != d.len()
            || rd_u32(d, 24) != 5
        {
            return Err("Invalid TGRLM06 header layout".to_string());
        }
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

        let quant = parse_quant_table(d, 88);
        let mut prob_codebooks = Box::new([[0.0_f32; 64]; 4]);
        for (lvl, cb) in prob_codebooks.iter_mut().enumerate() {
            for (k, slot) in cb.iter_mut().enumerate() {
                let v = rd_f32(d, TGRLM06_CODEBOOKS_OFF + (lvl * 64 + k) * 4);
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
            let base = TGRLM06_LEVEL_DESC_OFF + lvl * TGRLM06_LEVEL_DESC_BYTES;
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

            validate_tgrlm06_bow(d, ctx_c, bow_rank_off, bow_data_off, bow_count)?;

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

        let vocab = parse_vocab_section(&d[vocab_offset..vocab_end], vocab_count, unknown_id, quant[0])?;
        Ok(Self {
            data,
            vocab_count,
            unknown_id,
            bos_id,
            eos_id,
            levels: Box::new(levels),
            prob_codebooks,
            lvl0_succ_starts,
            lvl0_child_starts,
            lvl0_rank_bits,
            root_bit_delta,
            ext_bits,
            ext_to_pal,
            quant,
            vocab,
        })
    }

    #[inline]
    pub fn freq_rank(&self, cp: u32) -> usize {
        if cp < BMP_TABLE_LEN as u32 {
            let rank = self.vocab.bmp_freq_rank[cp as usize];
            if rank == u16::MAX { self.vocab.ext_freq_rank.get(&cp).map_or(usize::MAX, |&r| r as usize) } else { rank as usize }
        } else {
            self.vocab.ext_freq_rank.get(&cp).map_or(usize::MAX, |&r| r as usize)
        }
    }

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
        self.step_ln_prob_with_resolved_ctx(&self.resolve_ctx(h), cp)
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

        let d = self.data.as_slice();
        let n0 = ids_full[n - 1] as usize;
        if n0 >= self.levels[0].ctx_count {
            return ctx;
        }
        let w_bits = self.lvl0_rank_bits[n0];
        ctx.root_w_bits = w_bits;
        let lo0 = self.lvl0_succ_starts[n0];
        let hi0 = self.lvl0_succ_starts[n0 + 1];
        if lo0 < hi0 {
            ctx.succ_lo[0] = lo0;
            ctx.succ_hi[0] = hi0;
        }
        let bow0 = decode_tgrlm06_bow(d, &self.levels[0], n0, self.quant[0]);
        ctx.bows[0] = bow0;
        ctx.total_bow = bow0;
        ctx.depth = 1;

        let mut node_idx = n0;
        for lvl in 1..n {
            let Some(child) = find_tgrlm06_child(
                d, &self.levels, &self.lvl0_child_starts, &self.ext_bits, &self.ext_to_pal,
                lvl - 1, node_idx, ids_full[n - 1 - lvl],
            ) else {
                break;
            };
            node_idx = child;
            let lm = &self.levels[lvl];
            if let Some((lo, hi)) = succinct_csr_range(d, &lm.succ_csr, node_idx) {
                let bit_base_opt = (lo as i64)
                    .checked_mul(i64::from(w_bits))
                    .and_then(|off| self.root_bit_delta[lvl - 1][n0].checked_add(off))
                    .and_then(|b| usize::try_from(b).ok());
                if let Some(bit_base) = bit_base_opt {
                    ctx.succ_lo[lvl] = lo as u32;
                    ctx.succ_hi[lvl] = hi as u32;
                    ctx.succ_bit_base[lvl - 1] = bit_base;
                }
            }
            let bow = decode_tgrlm06_bow(d, lm, node_idx, self.quant[lvl]);
            ctx.bows[lvl] = bow;
            ctx.total_bow += bow;
            ctx.depth = (lvl + 1) as u8;
        }
        ctx
    }

    /// Score `next_cp` against a pre-resolved context handle (`O(1)` lvl-0 bigram-miss early exit under 100% `G_2` closure).
    #[inline]
    pub fn step_ln_prob_with_resolved_ctx(&self, ctx: &ResolvedFgCtx, next_cp: u32) -> (f64, u8) {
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
            .then(|| bsearch_u16_stride2(d, self.levels[0].succ_targets_off, lo0, hi0, target))
            .flatten()
        else {
            return ((self.unigram_log10_for(target) + ctx.total_bow) * std::f64::consts::LN_10, uni_order);
        };

        let r0 = (hit0 - lo0) as u16;
        let w = ctx.root_w_bits;
        let mut acc_bow = 0.0_f64;
        for lvl in (1..depth).rev() {
            let lo = ctx.succ_lo[lvl] as usize;
            let hi = ctx.succ_hi[lvl] as usize;
            if lo < hi {
                let lm = &self.levels[lvl];
                if let Some(local) = search_bits_u16(d, lm.succ_targets_off, ctx.succ_bit_base[lvl - 1], hi - lo, w, r0) {
                    let q6 = read_u6_packed(d, lm.succ_probs_off, lo + local);
                    let p = f64::from(self.prob_codebooks[lvl][q6]);
                    return ((acc_bow + p) * std::f64::consts::LN_10, (lvl + 2) as u8);
                }
            }
            acc_bow += ctx.bows[lvl];
        }
        let q6 = read_u6_packed(d, self.levels[0].succ_probs_off, hit0);
        let p0 = f64::from(self.prob_codebooks[0][q6]);
        ((acc_bow + p0) * std::f64::consts::LN_10, 2)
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
        let idx = l as usize;
        if idx >= self.levels[0].ctx_count {
            return false;
        }
        let lo = self.lvl0_succ_starts[idx] as usize;
        let hi = self.lvl0_succ_starts[idx + 1] as usize;
        lo < hi && bsearch_u16_stride2(self.data.as_slice(), self.levels[0].succ_targets_off, lo, hi, r).is_some()
    }
}

#[cfg(test)]
pub(crate) type TestNgramBlock<'a> = (&'a [u16], u8, &'a [(u16, u8)]);

#[cfg(test)]
const TEST_QUANT_RAW: [(i32, u32, i32, u32); 5] = [
    (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
    (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
    (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
    (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
    (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
];

#[cfg(test)]
fn test_codebooks(quant_raw: &[(i32, u32, i32, u32); 5]) -> [[f32; 64]; 4] {
    std::array::from_fn(|lvl| {
        let (pmin_i, pstep_u, _, _) = quant_raw[lvl + 1];
        let (pmin, pstep) = (f64::from(pmin_i) / 1e7, f64::from(pstep_u) / 1e9);
        std::array::from_fn(|k| (pmin + f64::from((k * 4) as u32) * pstep) as f32)
    })
}

#[cfg(test)]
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

#[cfg(test)]
fn build_tgrlm06_impl(
    vocab: &[(&str, u8)],
    all_orders: [&[TestNgramBlock<'_>]; 4],
    sparse_bow_lvl01: bool,
    palette_lvl13: bool,
) -> Vec<u8> {
    let vocab_count = vocab.len();
    let codebooks = test_codebooks(&TEST_QUANT_RAW);

    type Node = (Vec<u16>, u16, u8, Vec<(u16, u8)>);
    let mut level_nodes: [Vec<Node>; 4] = Default::default();
    let mut o2_map: HashMap<u16, (u8, Vec<(u16, u8)>)> =
        all_orders[0].iter().map(|&(c, b, s)| (c[0], (b, s.to_vec()))).collect();
    for id in 0..vocab_count {
        let (b, s) = o2_map.remove(&(id as u16)).unwrap_or((0, Vec::new()));
        level_nodes[0].push((vec![id as u16], 0, b, s));
    }
    let mut child_starts: [Vec<u32>; 3] = Default::default();
    for lvl in 1..4 {
        let mut by_parent: HashMap<usize, Vec<Node>> = HashMap::new();
        for &(ctx, bow, succs) in all_orders[lvl] {
            let p_idx = level_nodes[lvl - 1]
                .iter()
                .position(|n| n.0.as_slice() == &ctx[1..])
                .unwrap_or_else(|| panic!("TGRLM06 test missing parent context {:?} for {:?}", &ctx[1..], ctx));
            by_parent.entry(p_idx).or_default().push((ctx.to_vec(), ctx[0], bow, succs.to_vec()));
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
    let v_off = buf.len() as u64;
    for &(tok, qp) in vocab {
        buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
        buf.extend_from_slice(tok.as_bytes());
        buf.extend_from_slice(&[qp, 0]);
    }
    let v_bytes = (buf.len() as u64) - v_off;
    let mut descs = [[0u8; TGRLM06_LEVEL_DESC_BYTES]; 4];
    let mut ext_pal_offs = [0u64; 3];

    for lvl in 0..4 {
        let ctx_c = level_nodes[lvl].len();
        let (ext_off, ext_pal_cnt, ext_w): (u64, u32, u16) = if lvl == 0 || ctx_c == 0 {
            (0, 0, 0)
        } else {
            let ext_vals: Vec<u16> = level_nodes[lvl].iter().map(|n| n.1).collect();
            if palette_lvl13 && (lvl == 1 || lvl == 3) {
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
        let (bow_rank_off, bow_data_off, bow_cnt) = if ctx_c == 0 || (sparse_bow_lvl01 && nz_count == 0) {
            (0u64, 0u64, 0u32)
        } else if sparse_bow_lvl01 && lvl <= 1 {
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
                    let r0 = *lvl0_rank_maps[root_n0]
                        .get(&tid)
                        .unwrap_or_else(|| panic!("TGRLM06 test G_2 closure violation: ({root_n0}, {tid}) missing from o2"));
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
        for (k, v) in [bow_cnt, so_cnt, co_cnt, ext_pal_cnt].into_iter().enumerate() {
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
    for (i, &(pmin, pstep, bmin, bstep)) in TEST_QUANT_RAW.iter().enumerate() {
        let p = 88 + i * 16;
        for (k, v) in [pmin as u32, pstep, bmin as u32, bstep].into_iter().enumerate() {
            buf[p + k * 4..p + (k + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    for (lvl, cb) in codebooks.iter().enumerate() {
        for (k, &v) in cb.iter().enumerate() {
            let off = TGRLM06_CODEBOOKS_OFF + (lvl * 64 + k) * 4;
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    for (lvl, desc) in descs.iter().enumerate() {
        let off = TGRLM06_LEVEL_DESC_OFF + lvl * TGRLM06_LEVEL_DESC_BYTES;
        buf[off..off + TGRLM06_LEVEL_DESC_BYTES].copy_from_slice(desc);
    }
    for (i, &poff) in ext_pal_offs.iter().enumerate() {
        let off = TGRLM06_EXT_PAL_OFFS_OFF + i * 8;
        buf[off..off + 8].copy_from_slice(&poff.to_le_bytes());
    }
    buf
}

/// Build a custom `TGRLM06` binary from explicit vocab `(tok, unigram_q8)` and `(o2, o3, o4, o5)` blocks
/// (each successor prob is a 6-bit codebook index `0..=63`, respecting `G_2` closure and suffix-parent inclusion).
#[cfg(test)]
pub(crate) fn build_custom_tgrlm06(
    vocab: &[(&str, u8)],
    all_orders: [&[TestNgramBlock<'_>]; 4],
) -> Vec<u8> {
    build_tgrlm06_impl(vocab, all_orders, false, false)
}

/// Build a standard CJK `TGRLM06` test model (`我`, `们`, `的`, `朋`, `友`, `家`, `国`) with orders 1..=5.
#[cfg(test)]
pub(crate) fn build_sample_tgrlm06() -> Vec<u8> {
    let vocab: &[(&str, u8)] = &[
        ("<unk>", 10), ("<s>", 20), ("</s>", 20),
        ("我", 200), ("们", 185), ("的", 230), ("朋", 150), ("友", 160), ("家", 170), ("国", 175),
    ];
    let o2: &[TestNgramBlock<'_>] = &[
        (&[1], 20, &[(3, 50), (8, 30), (9, 34)]),
        (&[3], 45, &[(4, 54), (5, 42), (8, 28)]),
        (&[4], 35, &[(2, 22), (5, 56), (6, 36)]),
        (&[5], 50, &[(6, 52), (7, 30), (8, 44), (9, 40)]),
        (&[6], 30, &[(7, 58), (8, 24)]),
        (&[7], 25, &[(2, 48), (8, 32), (9, 38)]),
        (&[8], 28, &[(2, 44), (9, 50)]),
        (&[9], 26, &[(2, 46), (8, 42)]),
    ];
    let o3: &[TestNgramBlock<'_>] = &[
        (&[1, 3], 40, &[(4, 58), (5, 44)]),
        (&[3, 4], 42, &[(5, 60), (6, 40)]),
        (&[4, 5], 48, &[(6, 56), (8, 46), (9, 42)]),
        (&[5, 6], 34, &[(7, 61)]),
        (&[6, 7], 20, &[(2, 52), (8, 36)]),
        (&[5, 8], 22, &[(9, 54)]),
    ];
    let o4: &[TestNgramBlock<'_>] = &[
        (&[1, 3, 4], 55, &[(5, 61)]),
        (&[3, 4, 5], 60, &[(6, 59), (8, 48)]),
        (&[4, 5, 6], 40, &[(7, 62)]),
        (&[5, 6, 7], 18, &[(2, 55), (8, 40)]),
    ];
    let o5: &[TestNgramBlock<'_>] = &[
        (&[1, 3, 4, 5], 65, &[(6, 62), (8, 49)]),
        (&[3, 4, 5, 6], 35, &[(7, 63)]),
        (&[4, 5, 6, 7], 15, &[(2, 58), (8, 44)]),
    ];
    build_custom_tgrlm06(vocab, [o2, o3, o4, o5])
}

#[cfg(test)]
mod tests {
    use super::*;

    type OwnedBlock = (Vec<u16>, u8, Vec<(u16, u8)>);

    fn as_blocks(v: &[OwnedBlock]) -> Vec<TestNgramBlock<'_>> {
        v.iter().map(|(c, b, s)| (c.as_slice(), *b, s.as_slice())).collect()
    }

    /// Reference ARPA/Stolcke backoff evaluator directly over test vocab + n-gram tables.
    fn ref_step_ln_prob(
        vocab: &[(&str, u8)],
        all_orders: [&[TestNgramBlock<'_>]; 4],
        hist_ids: &[u16],
        target: u16,
    ) -> (f64, u8) {
        let quants: [Quant; 5] = std::array::from_fn(|i| {
            let (pmin, pstep, bmin, bstep) = TEST_QUANT_RAW[i];
            Quant {
                pmin: f64::from(pmin) / 1e7,
                pstep: f64::from(pstep) / 1e9,
                bmin: f64::from(bmin) / 1e7,
                bstep: f64::from(bstep) / 1e9,
            }
        });
        let codebooks = test_codebooks(&TEST_QUANT_RAW);
        let n = hist_ids.len().min(4);
        let tail = &hist_ids[hist_ids.len() - n..];
        let mut total_bow = 0.0_f64;
        for ctx_len in (1..=n).rev() {
            let sub = &tail[n - ctx_len..];
            if let Some(&(_, bow_q, succs)) = all_orders[ctx_len - 1].iter().find(|&&(c, _, _)| c == sub) {
                if let Some(&(_, q6)) = succs.iter().find(|&&(tid, _)| tid == target) {
                    let p = f64::from(codebooks[ctx_len - 1][usize::from(q6)]);
                    return ((total_bow + p) * std::f64::consts::LN_10, (ctx_len + 1) as u8);
                }
                total_bow += decode_backoff(u32::from(bow_q), quants[ctx_len - 1]);
            }
        }
        let raw_uni = quants[0].pmin + f64::from(vocab[usize::from(target)].1) * quants[0].pstep;
        let uni = if target == 0 { raw_uni.min(UNK_LOG10_FLOOR) } else { raw_uni };
        let ord = if target == 0 { 0 } else { 1 };
        ((total_bow + uni) * std::f64::consts::LN_10, ord)
    }

    #[test]
    fn bmp_frequency_ranks_preserve_sentinel_boundary() {
        let mut vocab = Vec::new();
        for id in 0..65_536 {
            let token = match id { 65_534 => "甲", 65_535 => "乙", _ => "xx" };
            vocab.extend_from_slice(&(token.len() as u16).to_le_bytes());
            vocab.extend_from_slice(token.as_bytes());
            vocab.extend_from_slice(&[0, 0]);
        }
        let parsed = parse_vocab_section(&vocab, 65_536, 0, Quant::default()).unwrap();
        assert_eq!(parsed.bmp_freq_rank['甲' as usize], u16::MAX);
        assert_eq!(parsed.ext_freq_rank.get(&('甲' as u32)), Some(&65_535));
        assert_eq!(parsed.ext_freq_rank.get(&('乙' as u32)), Some(&65_536));
        assert!(!parsed.ext_freq_rank.contains_key(&('丙' as u32)));
    }

    #[test]
    fn test_bmp_supplementary_unk_floor_and_prob_cache_parity() {
        let bytes = build_custom_tgrlm06(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("我", 200), ("们", 180), ("\u{20000}", 120), ("的", 240)],
            [&[(&[3], 50, &[(4, 55), (5, 37)])], &[(&[1, 3], 40, &[(4, 60)])], &[], &[]],
        );
        let lm = FivegramLm::from_bytes(bytes).expect("synthetic TGRLM06 should load");
        assert_eq!(lm.format_tag(), "TGRLM06");
        for (cp, exp) in [('我' as u32, 3), ('们' as u32, 4), ('的' as u32, 6), ('好' as u32, 0), (0, 0), (0xFFFF, 0), (0x20000, 5), (0x20001, 0), (0x10FFFF, 0)] {
            assert_eq!(lm.cp_to_id(cp), exp);
        }
        assert_eq!((lm.id_of(0x20000), lm.id_of(BOS_CP), lm.id_of(EOS_CP)), (5, 1, 2));
        assert!(lm.is_known_cp('我' as u32) && lm.is_known_cp(0x20000));
        assert!(!lm.is_known_cp('好' as u32) && !lm.is_known_cp(0x20B76));
        assert!(lm.has_bigram('我' as u32, '们' as u32) && lm.has_bigram('我' as u32, 0x20000));
        assert!(!lm.has_bigram('我' as u32, '的' as u32));

        let expected_unk_ln = UNK_LOG10_FLOOR * std::f64::consts::LN_10;
        for &u in &['好' as u32, 0x20B76u32] {
            assert!((lm.step_ln_prob(&[], u) - expected_unk_ln).abs() < 1e-12);
        }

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

    #[allow(clippy::type_complexity)]
    fn build_rich_tgrlm06_fixture() -> (Vec<u8>, Vec<String>, Vec<u8>, [Vec<OwnedBlock>; 4]) {
        let mut vocab_strings: Vec<String> = vec![
            "<unk>".into(), "<s>".into(), "</s>".into(), "我".into(), "们".into(),
            "\u{20000}".into(), "的".into(), "家".into(), "国".into(),
        ];
        for i in 0..1111u32 {
            vocab_strings.push(char::from_u32(0x5000 + i).unwrap().to_string());
        }
        let vocab_qps: Vec<u8> = (0..vocab_strings.len()).map(|i| match i {
            0 => 10, 1 => 20, 2 => 20, 3 => 200, 4 => 180, 5 => 120, 6 => 240, 7 => 160, 8 => 190,
            _ => (30 + (i % 150)) as u8,
        }).collect();
        let vocab_entries: Vec<(&str, u8)> = vocab_strings.iter().zip(&vocab_qps).map(|(s, &q)| (s.as_str(), q)).collect();

        // Root 3 ("我"): 310 bigrams (w_bits = 10, CSR overflow >= 255!)
        // Root 8 ("国"): 1040 bigrams (w_bits = 11, > 1024!)
        // Root 5 ("\u{20000}"): deg_0 == 0, bow == 0.
        let succ_wo: Vec<(u16, u8)> = (4u16..314u16).map(|tid| (tid, ((tid as usize * 7) % 64) as u8)).collect();
        let succ_guo: Vec<(u16, u8)> = (2u16..1042u16).map(|tid| (tid, ((tid as usize * 11 + 3) % 64) as u8)).collect();
        let o2: Vec<OwnedBlock> = vec![
            (vec![1], 15, vec![(3, 40), (8, 35), (35, 30)]),
            (vec![3], 50, succ_wo),
            (vec![4], 35, vec![(2, 20), (6, 52), (8, 41)]),
            (vec![6], 60, vec![(7, 56), (8, 33)]),
            (vec![7], 25, vec![(2, 48), (8, 29)]),
            (vec![8], 42, succ_guo),
            (vec![35], 20, vec![(36, 44)]),
        ];
        let succ_bos_wo: Vec<(u16, u8)> = [4u16, 5, 6, 7, 8, 10, 20, 50, 100, 200, 260, 313]
            .into_iter().enumerate().map(|(i, tid)| (tid, (20 + i * 3) as u8)).collect();
        let succ_de_guo: Vec<(u16, u8)> = [2u16, 3, 4, 7, 10, 50, 128, 257, 258, 512, 777, 1025, 1026, 1041]
            .into_iter().enumerate().map(|(i, tid)| (tid, (15 + i * 3) as u8)).collect();
        let o3: Vec<OwnedBlock> = vec![
            (vec![1, 3], 40, succ_bos_wo),
            (vec![3, 4], 45, vec![(6, 55), (8, 42)]),
            (vec![4, 6], 55, vec![(7, 58), (8, 37)]),
            (vec![6, 7], 0, vec![(2, 50)]),
            (vec![6, 8], 38, succ_de_guo),
            (vec![7, 8], 22, vec![(2, 46), (1041, 61)]),
        ];
        let succ_4_6_8: Vec<(u16, u8)> = [2u16, 4, 7, 25, 100, 257, 300, 500, 800, 1025, 1030, 1041]
            .into_iter().enumerate().map(|(i, tid)| (tid, (12 + i * 4) as u8)).collect();
        let o4: Vec<OwnedBlock> = vec![
            (vec![1, 3, 4], 70, vec![(6, 59)]),
            (vec![3, 4, 6], 65, vec![(7, 61), (8, 49)]),
            (vec![4, 6, 8], 31, succ_4_6_8),
        ];
        let o5: Vec<OwnedBlock> = vec![
            (vec![1, 3, 4, 6], 80, vec![(7, 62), (8, 53)]),
            (vec![3, 4, 6, 8], 44, vec![(2, 57), (257, 48), (1041, 63)]),
        ];
        let (b2, b3, b4, b5) = (as_blocks(&o2), as_blocks(&o3), as_blocks(&o4), as_blocks(&o5));
        let tgr6_bytes = build_tgrlm06_impl(&vocab_entries, [&b2, &b3, &b4, &b5], true, true);
        (tgr6_bytes, vocab_strings, vocab_qps, [o2, o3, o4, o5])
    }

    #[test]
    fn test_tgrlm06_multi_width_overflow_sparse_bow_and_resolve_ctx() {
        let (tgr6_bytes, vocab_strings, vocab_qps, orders) = build_rich_tgrlm06_fixture();
        let lm6 = FivegramLm::from_bytes(tgr6_bytes).expect("TGRLM06 should load");
        assert_eq!(lm6.format_tag(), "TGRLM06");

        // Verify succinct_csr_range matches lvl0_succ_starts across every node including overflow & block boundaries.
        let d = lm6.data.as_slice();
        for node in 0..lm6.levels[0].ctx_count {
            let lo = lm6.lvl0_succ_starts[node] as usize;
            let hi = lm6.lvl0_succ_starts[node + 1] as usize;
            let expected = (lo < hi).then_some((lo, hi));
            assert_eq!(succinct_csr_range(d, &lm6.levels[0].succ_csr, node), expected, "succinct_csr_range mismatch at node {node}");
        }

        let (wo, men, ext, de, jia, guo) = ('我' as u32, '们' as u32, 0x20000u32, '的' as u32, '家' as u32, '国' as u32);
        let tok = |id: usize| vocab_strings[id].chars().next().unwrap() as u32;
        let (c35, c36, c257, c260, c313, c1025, c1041, c1100) = (tok(35), tok(36), tok(257), tok(260), tok(313), tok(1025), tok(1041), tok(1100));
        let (unk_bmp, unk_ext) = ('好' as u32, 0x20B76u32);

        assert!(lm6.has_bigram(guo, c1041) && !lm6.has_bigram(guo, c1100));
        assert!(lm6.has_bigram(wo, c313) && !lm6.has_bigram(ext, wo));
        assert!(lm6.has_bigram(men, de) && lm6.has_bigram(c35, c36));

        let vocab_entries: Vec<(&str, u8)> = vocab_strings.iter().zip(&vocab_qps).map(|(s, &q)| (s.as_str(), q)).collect();
        let (b2, b3, b4, b5) = (as_blocks(&orders[0]), as_blocks(&orders[1]), as_blocks(&orders[2]), as_blocks(&orders[3]));

        let queries: &[(&[u32], u32)] = &[
            (&[], wo), (&[], ext), (&[], unk_ext), (&[], EOS_CP),
            (&[ext], wo), (&[wo], men), (&[wo], c260), (&[wo], c313), (&[wo], c1100),
            (&[guo], EOS_CP), (&[guo], c257), (&[guo], c1025), (&[guo], c1041), (&[guo], c1100),
            (&[c35], c36), (&[c35], wo),
            (&[BOS_CP, wo], men), (&[BOS_CP, wo], ext), (&[BOS_CP, wo], c260), (&[BOS_CP, wo], c313), (&[BOS_CP, wo], c1100), (&[BOS_CP, wo], unk_ext),
            (&[de, guo], EOS_CP), (&[de, guo], c257), (&[de, guo], c1025), (&[de, guo], c1041), (&[de, guo], c313), (&[de, guo], c1100),
            (&[de, jia], EOS_CP), (&[de, jia], wo),
            (&[jia, guo], EOS_CP), (&[jia, guo], c1041), (&[jia, guo], c1100),
            (&[BOS_CP, wo, men], de), (&[BOS_CP, wo, men], guo), (&[BOS_CP, wo, men], c1100),
            (&[wo, men, de], jia), (&[wo, men, de], guo), (&[wo, men, de], unk_bmp),
            (&[men, de, guo], EOS_CP), (&[men, de, guo], c257), (&[men, de, guo], c1025), (&[men, de, guo], c1041), (&[men, de, guo], c313), (&[men, de, guo], c1100),
            (&[BOS_CP, wo, men, de], jia), (&[BOS_CP, wo, men, de], guo), (&[BOS_CP, wo, men, de], EOS_CP), (&[BOS_CP, wo, men, de], unk_ext),
            (&[wo, men, de, guo], EOS_CP), (&[wo, men, de, guo], c257), (&[wo, men, de, guo], c1041), (&[wo, men, de, guo], c1025), (&[wo, men, de, guo], c1100),
            (&[jia, BOS_CP, wo, men, de], jia), (&[ext, jia, wo, men, de, guo], c1041), (&[unk_ext, ext, wo, men, de, guo], c1100),
        ];

        let mut cache6 = FivegramProbCache::with_capacity(32);
        for pass in 0..3 {
            if pass == 2 { cache6.clear(); }
            for &(hist, target) in queries {
                let hist_ids: Vec<u16> = hist.iter().map(|&cp| lm6.id_of(cp)).collect();
                let (p_ref, o_ref) = ref_step_ln_prob(&vocab_entries, [&b2, &b3, &b4, &b5], &hist_ids, lm6.id_of(target));
                let (p6, o6) = lm6.step_ln_prob_with_order(hist, target);
                assert_eq!(o6, o_ref, "order mismatch on hist={hist:?} target={target:#x}");
                assert!((p6 - p_ref).abs() < 1e-12, "score mismatch TGRLM06={p6} vs ref={p_ref}");

                let ctx6 = lm6.resolve_ctx(hist);
                let (pr, or) = lm6.step_ln_prob_with_resolved_ctx(&ctx6, target);
                assert_eq!((pr.to_bits(), or), (p6.to_bits(), o6));

                let (pc, oc) = lm6.step_ln_prob_cached_with_resolved_ctx(&ctx6, target, &mut cache6);
                assert_eq!((pc.to_bits(), oc), (pr.to_bits(), or));
            }
        }
    }

    #[test]
    fn test_tgrlm06_corruption_and_retired_magic_rejection() {
        let (tgr6_bytes, vocab_strings, _, _) = build_rich_tgrlm06_fixture();
        assert!(FivegramLm::from_bytes(tgr6_bytes.clone()).is_ok());

        // Truncated files & retired magic headers
        assert!(FivegramLm::from_bytes(b"TGRLM06\0".to_vec()).is_err());
        assert!(FivegramLm::from_bytes(vec![0u8; HEADER_SIZE_TGRLM06 - 1]).is_err());
        assert!(FivegramLm::from_bytes(tgr6_bytes[..tgr6_bytes.len() - 1].to_vec()).is_err());
        assert!(FivegramLm::from_bytes(tgr6_bytes[..tgr6_bytes.len() - 8].to_vec()).is_err());

        let lvl0 = TGRLM06_LEVEL_DESC_OFF;
        let lvl1 = TGRLM06_LEVEL_DESC_OFF + TGRLM06_LEVEL_DESC_BYTES;
        let lvl3 = TGRLM06_LEVEL_DESC_OFF + 3 * TGRLM06_LEVEL_DESC_BYTES;
        let bow_rank0 = rd_u64(&tgr6_bytes, lvl0 + 8) as usize;
        let succ_ckpt0 = rd_u64(&tgr6_bytes, lvl0 + 24) as usize;
        let succ_ovf0 = rd_u64(&tgr6_bytes, lvl0 + 40) as usize;
        let succ_ckpt1 = rd_u64(&tgr6_bytes, lvl1 + 24) as usize;
        let ext_pal1 = rd_u64(&tgr6_bytes, TGRLM06_EXT_PAL_OFFS_OFF) as usize;
        let st1_off = rd_u64(&tgr6_bytes, lvl1 + 72) as usize;
        let st1_bytes = rd_u32(&tgr6_bytes, lvl1 + 108) as usize;
        let ext1_off = rd_u64(&tgr6_bytes, lvl1) as usize;
        let n_blks0 = vocab_strings.len().div_ceil(32);

        let patches: &[(usize, &[u8])] = &[
            (0, b"TCSKNM03"),                                    // retired TCSKNM03 magic
            (0, b"TGRLM04\0"),                                   // retired TGRLM04 magic
            (0, b"TGRLM05\0"),                                   // retired TGRLM05 magic
            (0, b"TGRLM07\0"),                                   // unknown magic
            (8, &0u32.to_le_bytes()),                            // version 0
            (8, &2u32.to_le_bytes()),                            // version 2
            (12, &384u32.to_le_bytes()),                         // wrong header size
            (28, &2u32.to_le_bytes()),                           // vocab_count < 3
            (28, &70_000u32.to_le_bytes()),                      // vocab_count > 65535
            (38, &1u16.to_le_bytes()),                           // non-zero flags
            (56, &99u32.to_le_bytes()),                          // ctx_counts[0] != vocab_count
            (TGRLM06_CODEBOOKS_OFF, &f32::NAN.to_le_bytes()),    // NaN codebook
            (TGRLM06_CODEBOOKS_OFF + 4, &f32::INFINITY.to_le_bytes()),
            (lvl0 + 106, &1u16.to_le_bytes()),                   // non-zero reserved_u16
            (lvl0 + 104, &8u16.to_le_bytes()),                   // non-zero lvl0 ext_bits
            (lvl1 + 104, &0u16.to_le_bytes()),                   // lvl1 ext_bits == 0
            (lvl1 + 104, &17u16.to_le_bytes()),                  // lvl1 ext_bits > 16
            (lvl1 + 100, &9999u32.to_le_bytes()),                // ext_pal_count > vocab / 2^w
            (TGRLM06_EXT_PAL_OFFS_OFF + 8, &1664u64.to_le_bytes()), // non-zero ext_pal_off with 0 count
            (ext_pal1, &9999u16.to_le_bytes()),                  // unsorted / out-of-range palette entry
            (bow_rank0 + 4, &1u32.to_le_bytes()),                // bad bow_rank cum_0 != 0
            (bow_rank0 + (n_blks0 - 1) * 8, &u32::MAX.to_le_bytes()), // bad trailing bits
            (succ_ovf0 + 4, &100u32.to_le_bytes()),              // overflow exact_deg < 255
            (succ_ovf0, &9999u32.to_le_bytes()),                 // overflow node_idx >= ctx_count
            (lvl1, &((tgr6_bytes.len() - 4) as u64).to_le_bytes()), // truncated ext_tok
            (lvl1 + 72, &((tgr6_bytes.len() - 4) as u64).to_le_bytes()), // truncated succ_targets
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

        // Out-of-range r_0 >= deg_0 rejection.
        let mut corrupt = tgr6_bytes;
        let orig = u16::from_le_bytes([corrupt[st1_off], corrupt[st1_off + 1]]);
        let patched = (orig & !0x03FF) | 0x03FF; // r_0 = 1023 >= deg_0 = 310
        corrupt[st1_off..st1_off + 2].copy_from_slice(&patched.to_le_bytes());
        assert!(FivegramLm::from_bytes(corrupt).is_err(), "expected Err for out-of-range r_0 >= deg_0");
    }

    /// Reproduce both P0 `TGRLM06` CSR exploit vectors (negative `root_bit_delta` wraparound on
    /// shared blocks + past-EOF leading degree overrun on block 0) across `from_bytes` validation
    /// and post-open live `mmap` file mutation, plus `deg0 > 65536` rejection.
    #[test]
    fn test_tgrlm06_csr_degree_sum_and_live_mmap_hardening() {
        use std::io::{Seek, SeekFrom, Write};

        let mut vocab_owned: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        for i in 0..16_387u32 {
            vocab_owned.push(char::from_u32(0x4E00 + i).unwrap().to_string());
        }
        let vocab: Vec<(&str, u8)> = vocab_owned.iter().map(|s| (s.as_str(), 120u8)).collect();
        let tok_cp = |id: usize| vocab_owned[id].chars().next().unwrap() as u32;

        let succ_root0: Vec<(u16, u8)> = vec![(3, 40), (4, 35)]; // deg0 = 2 -> w = 8
        let succ_root1: Vec<(u16, u8)> = (3u16..16_388u16).map(|t| (t, 30)).collect(); // deg0 = 16,385 -> w = 16

        // Vector 1: shared block 0 with negative root_bit_delta + inflated trailing degree byte.
        {
            let o2: Vec<OwnedBlock> = vec![(vec![0u16], 10u8, succ_root0.clone()), (vec![1u16], 12u8, succ_root1.clone())];
            let mut o3: Vec<OwnedBlock> = Vec::new();
            for i in 0..9u16 { o3.push((vec![10 + i, 0], 5, vec![(3, 42)])); }
            for i in 0..23u16 { o3.push((vec![20 + i, 1], 6, vec![(3, 45)])); }
            let (b2, b3) = (as_blocks(&o2), as_blocks(&o3));
            let valid = build_custom_tgrlm06(&vocab, [&b2, &b3, &[], &[]]);
            let lvl1 = TGRLM06_LEVEL_DESC_OFF + TGRLM06_LEVEL_DESC_BYTES;
            let succ_deg1 = rd_u64(&valid, lvl1 + 32) as usize;

            let mut corrupt = valid.clone();
            corrupt[succ_deg1 + 31] = 17;
            assert!(FivegramLm::from_bytes(corrupt).is_err());

            let mut stray255 = valid.clone();
            stray255[succ_deg1 + 5] = 255;
            assert!(FivegramLm::from_bytes(stray255).is_err());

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
            let hist = [tok_cp(27), BOS_CP];
            let target = tok_cp(3);
            let (p_direct, _) = lm.step_ln_prob_with_order(&hist, target);
            let ctx = lm.resolve_ctx(&hist);
            let (p_res, _) = lm.step_ln_prob_with_resolved_ctx(&ctx, target);
            assert!(p_direct.is_finite() && p_res.is_finite());
            drop(lm);
            let _ = fs::remove_file(&path);
        }

        // Vector 2: inflated leading degree byte in block 0 past EOF.
        {
            let o2: Vec<OwnedBlock> = vec![(vec![0u16], 10u8, succ_root1), (vec![1u16], 12u8, succ_root0)];
            let mut o3: Vec<OwnedBlock> = Vec::new();
            for i in 0..32u16 { o3.push((vec![10 + i, 0], 5, vec![(3, 42)])); }
            for i in 0..32u16 { o3.push((vec![50 + i, 1], 6, vec![(3, 45)])); }
            let (b2, b3) = (as_blocks(&o2), as_blocks(&o3));
            let valid = build_custom_tgrlm06(&vocab, [&b2, &b3, &[], &[]]);
            let lvl1 = TGRLM06_LEVEL_DESC_OFF + TGRLM06_LEVEL_DESC_BYTES;
            let succ_deg1 = rd_u64(&valid, lvl1 + 32) as usize;

            let mut corrupt = valid.clone();
            corrupt[succ_deg1] = 60;
            assert!(FivegramLm::from_bytes(corrupt).is_err());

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
            let hist = [tok_cp(11), 0x20B76u32];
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
            let o2: Vec<OwnedBlock> = vec![(vec![3u16], 10u8, big_succ)];
            let b2 = as_blocks(&o2);
            let bad = build_custom_tgrlm06(&vocab[..16], [&b2, &[], &[], &[]]);
            let err = FivegramLm::from_bytes(bad).expect_err("deg0 = 65537 must be rejected");
            assert!(err.contains("65536"), "unexpected error: {err}");
        }
    }

    #[test]
    fn test_decode_single_utf8_cp_matches_std() {
        let samples: &[&[u8]] = &[
            b"", b"a", b"ab", b"\x7F", b"\x80",
            b"\xC0\xAF", b"\xC2\xA9", b"\xE0\x80\x80", b"\xE0\xA0\x80",
            b"\xED\xA0\x80", b"\xED\xBF\xBF", "我".as_bytes(), "我们".as_bytes(),
            "\u{20000}".as_bytes(), b"\xF0\x80\x80\x80", b"\xF4\x90\x80\x80", "<unk>".as_bytes(),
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
            let quant0 = parse_quant_table(d, 88)[0];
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
                assert_eq!(fg.freq_rank(cp), expected, "freq_rank mismatch for U+{cp:04X}");
            }
            assert_eq!(fg.freq_rank(0x10FFFE), usize::MAX);
        };

        let (synth_tgr6, _, _, _) = build_rich_tgrlm06_fixture();
        verify_blob(&synth_tgr6);

        let real_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/tiger-fivegram-tgrlm06-max.bin");
        if real_path.is_file() {
            let raw = fs::read(&real_path).expect("read real TGRLM06-Max");
            verify_blob(&raw);
        }
    }
}
