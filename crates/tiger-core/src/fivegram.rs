//! Safe, zero-copy `mmap`-backed 5-gram binary reader (`#![forbid(unsafe_code)]`)
//! supporting both `TCSKNM03` (v1/v2) and `TGRLM04` Reverse-History Context Trie formats.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TCSKNM03";
const HEADER_SIZE: usize = 256;
const MAGIC_TGRLM04: &[u8; 8] = b"TGRLM04\0";
const HEADER_SIZE_TGRLM04: usize = 384;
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

enum FivegramBackend {
    Tcsknm03 { qbytes: usize, dirs: [Vec<Bucket>; 4] },
    Tgrlm04 { levels: [TrieLevel; 4] },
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
        if matches!(self.backend, FivegramBackend::Tgrlm04 { .. }) { "TGRLM04" } else { "TCSKNM03" }
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() >= 8 && &d[0..8] == MAGIC {
            Self::from_tcsknm03(data)
        } else if d.len() >= 8 && &d[0..8] == MAGIC_TGRLM04 {
            Self::from_tgrlm04(data)
        } else {
            Err("Invalid 5-gram magic header (expected TCSKNM03 or TGRLM04)".to_string())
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
}
