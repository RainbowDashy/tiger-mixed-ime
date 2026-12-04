//! Safe, zero-copy `mmap`-backed `TCSKNM03` 5-gram binary reader (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TCSKNM03";
const HEADER_SIZE: usize = 256;
const BUCKET_META: usize = 40;
const INDEX_ENTRY: usize = 16;
const BMP_TABLE_LEN: usize = 65_536;
const FX_K: u64 = 0x517cc1b727220a95;
const DEFAULT_PROB_CACHE_SLOTS: usize = 4096;
const EMPTY_HIST_LEN: u8 = 0xFF;

pub const BOS_CP: u32 = 0x02;
pub const EOS_CP: u32 = 0x03;

#[derive(Debug, Clone, Copy)]
struct ProbCacheEntry {
    hist: [u32; 4],
    next_cp: u32,
    hist_len: u8, // 0..=4 for valid entries; EMPTY_HIST_LEN (0xFF) for empty slot
    val: f64,
}

impl ProbCacheEntry {
    const EMPTY: Self = Self {
        hist: [0; 4],
        next_cp: 0,
        hist_len: EMPTY_HIST_LEN,
        val: 0.0,
    };
}

/// Zero-dependency, fixed-size direct-mapped per-decode probability cache keyed by `([u32; 4], u32)`
/// (with effective history length `0..=4`) using multiply-shift FxHash.
#[derive(Debug, Clone)]
pub struct FivegramProbCache {
    entries: Vec<ProbCacheEntry>,
    mask: usize,
}

impl Default for FivegramProbCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FivegramProbCache {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_PROB_CACHE_SLOTS)
    }

    pub fn with_capacity(min_slots: usize) -> Self {
        let cap = min_slots.max(16).next_power_of_two();
        Self {
            entries: vec![ProbCacheEntry::EMPTY; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.fill(ProbCacheEntry::EMPTY);
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn slot_index(&self, hist: [u32; 4], hist_len: u8, next_cp: u32) -> usize {
        (fx_hash_5g_key(hist, hist_len, next_cp) as usize) & self.mask
    }
}

#[inline]
fn fx_hash_word(hash: u64, word: u64) -> u64 {
    (hash.rotate_left(5) ^ word).wrapping_mul(FX_K)
}

#[inline]
fn fx_hash_5g_key(hist: [u32; 4], hist_len: u8, next_cp: u32) -> u64 {
    let w0 = (u64::from(hist[0]) << 32) | u64::from(hist[1]);
    let w1 = (u64::from(hist[2]) << 32) | u64::from(hist[3]);
    let w2 = (u64::from(next_cp) << 8) | u64::from(hist_len);
    let mut h = fx_hash_word(0, w0);
    h = fx_hash_word(h, w1);
    h = fx_hash_word(h, w2);
    h ^ (h >> 32)
}

#[inline]
fn pack_history(history: &[u32]) -> ([u32; 4], u8) {
    let n = history.len().min(4);
    let base = history.len() - n;
    let mut hist = [0u32; 4];
    hist[..n].copy_from_slice(&history[base..]);
    (hist, n as u8)
}

#[derive(Clone, Copy)]
struct Quant {
    pmin: f64,
    pstep: f64,
    bmin: f64,
    bstep: f64,
}

#[derive(Clone, Copy)]
struct Bucket {
    index_offset: u64,
    index_count: u32,
    block_count: u32,
}

pub struct FivegramLm {
    data: MmapBytes,
    pub vocab_count: usize,
    unknown_id: u16,
    bos_id: u16,
    eos_id: u16,
    qbytes: usize,
    dirs: [Vec<Bucket>; 4],
    quant: [Quant; 5],
    bmp_cp2id: Box<[u16; BMP_TABLE_LEN]>,
    ext_cp2id: HashMap<u32, u16>,
    freq_rank: HashMap<u32, usize>,
    unigram_log10: Vec<f64>,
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
fn read_q(d: &[u8], off: usize, qbytes: usize) -> u32 {
    if qbytes == 1 {
        u32::from(d[off])
    } else {
        u32::from(rd_u16(d, off))
    }
}

#[inline]
fn decode_prob(d: &[u8], off: usize, qbytes: usize, q: Quant) -> f64 {
    q.pmin + f64::from(read_q(d, off, qbytes)) * q.pstep
}

#[inline]
fn decode_backoff(qv: u32, q: Quant) -> f64 {
    if qv == 0 {
        0.0
    } else {
        q.bmin + f64::from(qv - 1) * q.bstep
    }
}

impl FivegramLm {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = match MmapBytes::open_mmap(path) {
            Ok(mapped) => mapped,
            Err(mmap_err) => {
                let bytes = fs::read(path).map_err(|read_err| {
                    format!(
                        "Failed reading 5-gram file {} (mmap: {mmap_err}; read: {read_err})",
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

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < HEADER_SIZE || &d[0..8] != MAGIC {
            return Err("Invalid TCSKNM03 magic header".to_string());
        }
        let version = rd_u32(d, 8);
        if version != 1 && version != 2 {
            return Err(format!("Unsupported TCSKNM03 version: {version}"));
        }
        let declared_file_len = usize::try_from(rd_u64(d, 16))
            .map_err(|_| "Invalid TCSKNM03 file size".to_string())?;
        if rd_u32(d, 12) as usize != HEADER_SIZE
            || declared_file_len != d.len()
            || rd_u32(d, 24) != 5
            || rd_u32(d, 32) != 256
        {
            return Err("Invalid TCSKNM03 header layout".to_string());
        }

        let qbytes = if version == 2 { 1 } else { 2 };
        let step_div = if version == 2 { 1e9 } else { 1e12 };
        let vocab_count = rd_u32(d, 28) as usize;
        let index_stride = rd_u32(d, 36) as usize;
        let vocab_offset = usize::try_from(rd_u64(d, 40))
            .map_err(|_| "Invalid TCSKNM03 vocab offset".to_string())?;
        let vocab_bytes = usize::try_from(rd_u64(d, 48))
            .map_err(|_| "Invalid TCSKNM03 vocab size".to_string())?;
        let unknown_id = rd_u16(d, 56);
        let bos_id = rd_u16(d, 58);
        let eos_id = rd_u16(d, 60);

        let vocab_end = vocab_offset
            .checked_add(vocab_bytes)
            .ok_or_else(|| "Invalid TCSKNM03 vocab bounds overflow".to_string())?;
        if index_stride == 0 || vocab_end > d.len() {
            return Err("Invalid TCSKNM03 vocab bounds".to_string());
        }

        // Minimum per-entry byte size in the vocab table: 2-byte length + 2 * qbytes quantized floats.
        let min_vocab_entry_bytes = 2usize + qbytes * 2;
        let max_vocab_entries = vocab_bytes / min_vocab_entry_bytes;
        if vocab_count > max_vocab_entries || vocab_count > usize::from(u16::MAX) + 1 {
            return Err("Invalid TCSKNM03 vocab count".to_string());
        }

        let mut dirs: [Vec<Bucket>; 4] = Default::default();
        let mut quant = [Quant {
            pmin: 0.0,
            pstep: 0.0,
            bmin: 0.0,
            bstep: 0.0,
        }; 5];

        let dir_bytes = 256usize
            .checked_mul(BUCKET_META)
            .ok_or_else(|| "Invalid TCSKNM03 directory size".to_string())?;
        for (o, dir_slot) in dirs.iter_mut().enumerate() {
            let dir_off = usize::try_from(rd_u64(d, 64 + o * 24))
                .map_err(|_| "Invalid TCSKNM03 directory offset".to_string())?;
            let dir_end = dir_off
                .checked_add(dir_bytes)
                .ok_or_else(|| "Invalid TCSKNM03 directory bounds overflow".to_string())?;
            if dir_end > d.len() {
                return Err("Invalid TCSKNM03 directory bounds".to_string());
            }
            let min_block_bytes = (o + 1) * 2 + qbytes + 2;
            let mut v = Vec::with_capacity(256);
            for b in 0..256 {
                let p = dir_off + b * BUCKET_META;
                let index_offset = rd_u64(d, p + 16);
                let index_count = rd_u32(d, p + 24);
                let block_count = rd_u32(d, p + 28);

                let index_off = usize::try_from(index_offset)
                    .map_err(|_| "Invalid TCSKNM03 bucket index offset".to_string())?;
                let index_bytes = (index_count as usize)
                    .checked_mul(INDEX_ENTRY)
                    .ok_or_else(|| "Invalid TCSKNM03 bucket index size overflow".to_string())?;
                let index_end = index_off
                    .checked_add(index_bytes)
                    .ok_or_else(|| "Invalid TCSKNM03 bucket index bounds overflow".to_string())?;
                if index_end > d.len() {
                    return Err("Invalid TCSKNM03 bucket index bounds".to_string());
                }

                let min_blocks_bytes = (block_count as usize)
                    .checked_mul(min_block_bytes)
                    .ok_or_else(|| "Invalid TCSKNM03 bucket block count overflow".to_string())?;
                if min_blocks_bytes > d.len() || (index_count > 0 && min_blocks_bytes > index_off) {
                    return Err("Invalid TCSKNM03 bucket block bounds".to_string());
                }

                v.push(Bucket {
                    index_offset,
                    index_count,
                    block_count,
                });
            }
            *dir_slot = v;
        }

        for (i, q_slot) in quant.iter_mut().enumerate() {
            let p = 160 + i * 16;
            let sgn = |x: i32| f64::from(x) / 1e7;
            *q_slot = Quant {
                pmin: sgn(rd_u32(d, p) as i32),
                pstep: f64::from(rd_u32(d, p + 4)) / step_div,
                bmin: sgn(rd_u32(d, p + 8) as i32),
                bstep: f64::from(rd_u32(d, p + 12)) / step_div,
            };
        }

        let vb = &d[vocab_offset..vocab_end];
        let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> = vec![unknown_id; BMP_TABLE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("65536-element BMP lookup table");
        let mut ext_cp2id = HashMap::new();
        let mut id2cp: Vec<Option<u32>> = Vec::with_capacity(vocab_count);
        let mut unigram_log10 = Vec::with_capacity(vocab_count);
        let mut pos = 0usize;

        for id in 0..vocab_count {
            let len_end = pos
                .checked_add(2)
                .ok_or_else(|| "Truncated TCSKNM03 vocab".to_string())?;
            if len_end > vb.len() {
                return Err("Truncated TCSKNM03 vocab".to_string());
            }
            let len = rd_u16(vb, pos) as usize;
            pos = len_end;
            let token_end = pos
                .checked_add(len)
                .ok_or_else(|| "Truncated TCSKNM03 vocab entry".to_string())?;
            let entry_end = token_end
                .checked_add(qbytes * 2)
                .ok_or_else(|| "Truncated TCSKNM03 vocab entry".to_string())?;
            if entry_end > vb.len() {
                return Err("Truncated TCSKNM03 vocab entry".to_string());
            }
            let token = &vb[pos..token_end];
            pos = token_end;
            let p = decode_prob(vb, pos, qbytes, quant[0]);
            pos = entry_end;
            unigram_log10.push(p);

            let mut one = None;
            if let Ok(s) = std::str::from_utf8(token) {
                let mut it = s.chars();
                if let (Some(c), None) = (it.next(), it.next()) {
                    one = Some(c as u32);
                }
            }
            if let Some(cp) = one {
                if cp < BMP_TABLE_LEN as u32 {
                    bmp_cp2id[cp as usize] = id as u16;
                } else {
                    ext_cp2id.insert(cp, id as u16);
                }
            }
            id2cp.push(one);
        }

        let mut order: Vec<usize> = (0..vocab_count).collect();
        order.sort_by(|&a, &b| unigram_log10[b].total_cmp(&unigram_log10[a]));
        let mut freq_rank = HashMap::with_capacity(vocab_count);
        for (rank, &id) in order.iter().enumerate() {
            if let Some(cp) = id2cp[id] {
                freq_rank.insert(cp, rank + 1);
            }
        }

        Ok(Self {
            data,
            vocab_count,
            unknown_id,
            bos_id,
            eos_id,
            qbytes,
            dirs,
            quant,
            bmp_cp2id,
            ext_cp2id,
            freq_rank,
            unigram_log10,
        })
    }

    #[inline]
    pub fn freq_rank(&self, cp: u32) -> usize {
        self.freq_rank.get(&cp).copied().unwrap_or(usize::MAX)
    }

    #[inline]
    pub fn cp_to_id(&self, cp: u32) -> u16 {
        if cp < BMP_TABLE_LEN as u32 {
            self.bmp_cp2id[cp as usize]
        } else {
            self.ext_cp2id.get(&cp).copied().unwrap_or(self.unknown_id)
        }
    }

    #[inline]
    pub fn id_of(&self, cp: u32) -> u16 {
        match cp {
            BOS_CP => self.bos_id,
            EOS_CP => self.eos_id,
            _ => self.cp_to_id(cp),
        }
    }

    /// Zero-allocation natural-log conditional probability `ln P(cp | h)`!
    #[inline]
    pub fn step_ln_prob(&self, h: &[u32], cp: u32) -> f64 {
        let target = self.id_of(cp);
        let n = h.len().min(4);
        let mut ids_full = [0u16; 4];
        let base = h.len() - n;
        for i in 0..n {
            ids_full[i] = self.id_of(h[base + i]);
        }

        let mut total_log10 = 0.0_f64;
        for ctx_len in (1..=n).rev() {
            let slice = &ids_full[(n - ctx_len)..n];
            if let Some((p, bow, observed)) = self.lookup(ctx_len + 1, slice, target) {
                if observed {
                    return (total_log10 + p) * std::f64::consts::LN_10;
                }
                total_log10 += bow;
            }
        }
        let uni = self
            .unigram_log10
            .get(target as usize)
            .copied()
            .unwrap_or(-8.0);
        (total_log10 + uni) * std::f64::consts::LN_10
    }

    /// Cached natural-log conditional probability `ln P(next_cp | history)` using a per-decode
    /// direct-mapped `FivegramProbCache`. Returns bit-identical results to `step_ln_prob`.
    #[inline]
    pub fn step_ln_prob_cached(
        &self,
        history: &[u32],
        next_cp: u32,
        cache: &mut FivegramProbCache,
    ) -> f64 {
        let (hist, hist_len) = pack_history(history);
        let idx = cache.slot_index(hist, hist_len, next_cp);
        let entry = &cache.entries[idx];
        if entry.hist_len == hist_len && entry.hist == hist && entry.next_cp == next_cp {
            return entry.val;
        }
        let val = self.step_ln_prob(history, next_cp);
        cache.entries[idx] = ProbCacheEntry {
            hist,
            next_cp,
            hist_len,
            val,
        };
        val
    }

    #[inline]
    pub fn has_bigram(&self, left_cp: u32, right_cp: u32) -> bool {
        let l = self.id_of(left_cp);
        let r = self.id_of(right_cp);
        if l == self.unknown_id || r == self.unknown_id {
            return false;
        }
        matches!(self.lookup(2, &[l], r), Some((_, _, true)))
    }

    fn lookup(&self, order: usize, ids: &[u16], target: u16) -> Option<(f64, f64, bool)> {
        let o = order - 2;
        let first = ids[0] as usize;
        let meta = &self.dirs[o][first % 256];
        if meta.block_count == 0 || meta.index_count == 0 {
            return None;
        }
        let d = self.data.as_slice();
        let idx = meta.index_offset as usize;
        let ctx_len = order - 1;

        let mut lo = 0usize;
        let mut hi = meta.index_count as usize;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let p = idx + mid * INDEX_ENTRY;
            let mut cmp = std::cmp::Ordering::Equal;
            for (i, &b) in ids.iter().enumerate().take(ctx_len) {
                let a = rd_u16(d, p + i * 2);
                if a < b {
                    cmp = std::cmp::Ordering::Less;
                    break;
                } else if a > b {
                    cmp = std::cmp::Ordering::Greater;
                    break;
                }
            }
            if cmp != std::cmp::Ordering::Greater {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let entry = lo - 1;
        let ip = idx + entry * INDEX_ENTRY;
        let offset = usize::try_from(rd_u64(d, ip + 8)).ok()?;
        let finish = if entry + 1 < meta.index_count as usize {
            usize::try_from(rd_u64(d, ip + INDEX_ENTRY + 8)).ok()?
        } else {
            meta.index_offset as usize
        };
        if offset > finish || finish > d.len() {
            return None;
        }

        let qbytes = self.qbytes;
        let succ_bytes = 2 + qbytes;
        let mut pos = offset;
        let block_hdr = ctx_len * 2 + qbytes + 2;

        while pos + block_hdr <= finish {
            let mut cmp = std::cmp::Ordering::Equal;
            for (i, &b) in ids.iter().enumerate().take(ctx_len) {
                let a = rd_u16(d, pos + i * 2);
                if a < b {
                    cmp = std::cmp::Ordering::Less;
                    break;
                } else if a > b {
                    cmp = std::cmp::Ordering::Greater;
                    break;
                }
            }
            let bow_q = read_q(d, pos + ctx_len * 2, qbytes);
            let count = rd_u16(d, pos + ctx_len * 2 + qbytes) as usize;
            let succ = pos + block_hdr;
            let succ_end = count
                .checked_mul(succ_bytes)
                .and_then(|n| succ.checked_add(n))?;
            if succ_end > finish {
                return None;
            }
            if cmp == std::cmp::Ordering::Equal {
                let (mut slo, mut shi) = (0usize, count);
                while slo < shi {
                    let mid = (slo + shi) / 2;
                    let v = rd_u16(d, succ + mid * succ_bytes);
                    if v < target {
                        slo = mid + 1;
                    } else {
                        shi = mid;
                    }
                }
                let bow = decode_backoff(bow_q, self.quant[order - 2]);
                if slo < count && rd_u16(d, succ + slo * succ_bytes) == target {
                    let p = decode_prob(d, succ + slo * succ_bytes + 2, qbytes, self.quant[order - 1]);
                    return Some((p, bow, true));
                }
                return Some((0.0, bow, false));
            } else if cmp == std::cmp::Ordering::Greater {
                return None;
            }
            pos = succ_end;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid `TCSKNM03` v2 (`qbytes == 1`) binary in memory for testing.
    ///
    /// Vocab entries:
    /// - id 0: `<unk>` (unigram q=10)
    /// - id 1: `<s>`   (BOS, unigram q=20)
    /// - id 2: `</s>`  (EOS, unigram q=20)
    /// - id 3: `我` (U+6211, BMP, unigram q=200)
    /// - id 4: `们` (U+4EEC, BMP, unigram q=180)
    /// - id 5: `𠀀` (U+20000, supplementary plane, unigram q=120)
    /// - id 6: `的` (U+7684, BMP, unigram q=240)
    ///
    /// Includes an observed bigram `(id 3 -> id 4)` with backoff,
    /// an observed bigram `(id 3 -> id 5)` for supplementary char,
    /// and an observed trigram `(id 1, id 3 -> id 4)`.
    fn build_synthetic_fivegram_v2() -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_SIZE];

        // 1. Write vocab table immediately after header
        let vocab_offset = buf.len() as u64;
        let vocab_entries: &[(&str, u8)] = &[
            ("<unk>", 10),
            ("<s>", 20),
            ("</s>", 20),
            ("我", 200),
            ("们", 180),
            ("\u{20000}", 120),
            ("的", 240),
        ];
        for &(tok, q_prob) in vocab_entries {
            let bytes = tok.as_bytes();
            buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(bytes);
            buf.push(q_prob); // unigram prob q (qbytes=1)
            buf.push(0); // unigram bow q (qbytes=1)
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;

        // 2. Build 2-gram bucket for first_id = 3 (`我`, bucket 3):
        //    block: ctx=[3], bow_q=50, count=2, succ=[(4, q=220), (5, q=150)]
        let bi_block_off = buf.len() as u64;
        buf.extend_from_slice(&3u16.to_le_bytes()); // ctx[0] = 3
        buf.push(50u8); // bow_q = 50
        buf.extend_from_slice(&2u16.to_le_bytes()); // count = 2
        buf.extend_from_slice(&4u16.to_le_bytes()); // target 4 (`们`)
        buf.push(220u8);
        buf.extend_from_slice(&5u16.to_le_bytes()); // target 5 (`𠀀`)
        buf.push(150u8);

        let bi_idx_off = buf.len() as u64;
        // Single index entry (16 bytes): key[0]=3, pad 6 bytes, block offset (8 bytes)
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&[0u8; 6]);
        buf.extend_from_slice(&bi_block_off.to_le_bytes());

        // 3. Build 3-gram bucket for first_id = 1 (`<s>`, bucket 1):
        //    block: ctx=[1, 3], bow_q=40, count=1, succ=[(4, q=240)]
        let tri_block_off = buf.len() as u64;
        buf.extend_from_slice(&1u16.to_le_bytes()); // ctx[0] = 1
        buf.extend_from_slice(&3u16.to_le_bytes()); // ctx[1] = 3
        buf.push(40u8); // bow_q = 40
        buf.extend_from_slice(&1u16.to_le_bytes()); // count = 1
        buf.extend_from_slice(&4u16.to_le_bytes()); // target 4 (`们`)
        buf.push(240u8);

        let tri_idx_off = buf.len() as u64;
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&[0u8; 4]);
        buf.extend_from_slice(&tri_block_off.to_le_bytes());

        // 4. Write 4 bucket directories (orders 2..=5), each 256 * 40 bytes
        let mut dir_offsets = [0u64; 4];
        for o in 0..4 {
            dir_offsets[o] = buf.len() as u64;
            let start = buf.len();
            buf.resize(start + 256 * BUCKET_META, 0);
            if o == 0 {
                // order 2, bucket 3
                let p = start + 3 * BUCKET_META;
                buf[p + 16..p + 24].copy_from_slice(&bi_idx_off.to_le_bytes());
                buf[p + 24..p + 28].copy_from_slice(&1u32.to_le_bytes());
                buf[p + 28..p + 32].copy_from_slice(&1u32.to_le_bytes());
            } else if o == 1 {
                // order 3, bucket 1
                let p = start + 1 * BUCKET_META;
                buf[p + 16..p + 24].copy_from_slice(&tri_idx_off.to_le_bytes());
                buf[p + 24..p + 28].copy_from_slice(&1u32.to_le_bytes());
                buf[p + 28..p + 32].copy_from_slice(&1u32.to_le_bytes());
            }
        }

        // 5. Fill 256-byte header
        let total_len = buf.len() as u64;
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&2u32.to_le_bytes()); // version 2 (qbytes=1)
        buf[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_len.to_le_bytes());
        buf[24..28].copy_from_slice(&5u32.to_le_bytes()); // max_order = 5
        buf[28..32].copy_from_slice(&(vocab_entries.len() as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&256u32.to_le_bytes()); // num_buckets = 256
        buf[36..40].copy_from_slice(&16u32.to_le_bytes()); // index_stride = 16
        buf[40..48].copy_from_slice(&vocab_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[56..58].copy_from_slice(&0u16.to_le_bytes()); // unknown_id = 0
        buf[58..60].copy_from_slice(&1u16.to_le_bytes()); // bos_id = 1
        buf[60..62].copy_from_slice(&2u16.to_le_bytes()); // eos_id = 2

        for o in 0..4 {
            let p = 64 + o * 24;
            buf[p..p + 8].copy_from_slice(&dir_offsets[o].to_le_bytes());
        }

        // Quantization params for orders 1..=5
        for i in 0..5 {
            let p = 160 + i * 16;
            let pmin: i32 = -60_000_000; // -6.0
            let pstep: u32 = 20_000_000; // 0.02 (div 1e9)
            let bmin: i32 = -20_000_000; // -2.0
            let bstep: u32 = 10_000_000; // 0.01 (div 1e9)
            buf[p..p + 4].copy_from_slice(&(pmin as u32).to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&pstep.to_le_bytes());
            buf[p + 8..p + 12].copy_from_slice(&(bmin as u32).to_le_bytes());
            buf[p + 12..p + 16].copy_from_slice(&bstep.to_le_bytes());
        }

        buf
    }

    #[test]
    fn test_bmp_and_supplementary_cp_to_id_parity() {
        let lm = FivegramLm::from_bytes(build_synthetic_fivegram_v2())
            .expect("synthetic fivegram should load");

        // BMP characters map directly through bmp_cp2id
        assert_eq!(lm.cp_to_id('我' as u32), 3);
        assert_eq!(lm.cp_to_id('们' as u32), 4);
        assert_eq!(lm.cp_to_id('的' as u32), 6);
        // Unseen BMP character returns unknown_id (0)
        assert_eq!(lm.cp_to_id('好' as u32), 0);
        assert_eq!(lm.cp_to_id(0), 0);
        assert_eq!(lm.cp_to_id(0xFFFF), 0);

        // Supplementary plane CJK character (cp >= 65536) maps through ext_cp2id
        assert_eq!(lm.cp_to_id(0x20000), 5);
        assert_eq!(lm.id_of(0x20000), 5);
        // Unseen supplementary character returns unknown_id (0)
        assert_eq!(lm.cp_to_id(0x20001), 0);
        assert_eq!(lm.cp_to_id(0x10FFFF), 0);

        // BOS / EOS special codepoints
        assert_eq!(lm.id_of(BOS_CP), 1);
        assert_eq!(lm.id_of(EOS_CP), 2);
        assert!(lm.has_bigram('我' as u32, '们' as u32));
        assert!(lm.has_bigram('我' as u32, 0x20000));
        assert!(!lm.has_bigram('我' as u32, '的' as u32));
    }

    #[test]
    fn test_prob_cache_bit_identical_to_uncached() {
        let lm = FivegramLm::from_bytes(build_synthetic_fivegram_v2())
            .expect("synthetic fivegram should load");
        // Use a small cache (16 slots) to exercise both hits and collision evictions!
        let mut cache = FivegramProbCache::with_capacity(16);
        assert_eq!(cache.capacity(), 16);

        let wo = '我' as u32;
        let men = '们' as u32;
        let de = '的' as u32;
        let ext = 0x20000u32;
        let unk = '好' as u32;

        let queries: &[(&[u32], u32)] = &[
            (&[], wo),
            (&[0], wo), // distinct from &[] even though padded zeros match
            (&[wo], men),
            (&[wo], ext),
            (&[wo], de), // triggers bigram backoff path
            (&[BOS_CP, wo], men), // triggers observed trigram
            (&[BOS_CP, wo], de), // triggers trigram + bigram backoff
            (&[BOS_CP, wo, men, de], EOS_CP),
            (&[unk, BOS_CP, wo, men, de], EOS_CP), // len > 4 shares last 4 with above
            (&[ext, wo, men, de, unk], men),
        ];

        // First pass: cache misses populate entries
        for &(hist, next_cp) in queries {
            let expected = lm.step_ln_prob(hist, next_cp);
            let actual = lm.step_ln_prob_cached(hist, next_cp, &mut cache);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "cache miss mismatch for hist={hist:?}, next_cp={next_cp:#x}"
            );
        }

        // Second pass: cache hits (and re-populated evictions) must remain bit-identical
        for &(hist, next_cp) in queries {
            let expected = lm.step_ln_prob(hist, next_cp);
            let actual = lm.step_ln_prob_cached(hist, next_cp, &mut cache);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "cache hit mismatch for hist={hist:?}, next_cp={next_cp:#x}"
            );
        }

        // Clearing cache and re-querying still matches bit-for-bit
        cache.clear();
        for &(hist, next_cp) in queries {
            let expected = lm.step_ln_prob(hist, next_cp);
            let actual = lm.step_ln_prob_cached(hist, next_cp, &mut cache);
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn test_corrupted_headers_return_err_without_panic_or_oom() {
        // 1. Truncated buffer (< HEADER_SIZE)
        assert!(FivegramLm::from_bytes(b"TCSKNM03".to_vec()).is_err());
        assert!(FivegramLm::from_bytes(vec![0u8; HEADER_SIZE - 1]).is_err());

        // 2. Giant vocab_count = u32::MAX (must fail before Vec::with_capacity -> no OOM!)
        let mut giant_vocab = build_synthetic_fivegram_v2();
        giant_vocab[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(giant_vocab).is_err());

        // 3. vocab_count slightly above vocab_bytes / min_vocab_entry_bytes
        let mut excess_vocab = build_synthetic_fivegram_v2();
        let vocab_bytes = rd_u64(&excess_vocab, 48) as u32;
        excess_vocab[28..32].copy_from_slice(&(vocab_bytes / 4 + 1).to_le_bytes());
        assert!(FivegramLm::from_bytes(excess_vocab).is_err());

        // 4. Out-of-bounds vocab_offset (and u64::MAX overflow)
        let mut oob_vocab = build_synthetic_fivegram_v2();
        let oob_len = oob_vocab.len() as u64;
        oob_vocab[40..48].copy_from_slice(&oob_len.to_le_bytes());
        assert!(FivegramLm::from_bytes(oob_vocab).is_err());

        let mut overflow_vocab = build_synthetic_fivegram_v2();
        overflow_vocab[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(overflow_vocab).is_err());

        // 5. Out-of-bounds directory offset & overflow
        let mut oob_dir = build_synthetic_fivegram_v2();
        oob_dir[64..72].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(oob_dir).is_err());

        // 6. Corrupted bucket index_count / block_count overflow
        let mut bad_bucket = build_synthetic_fivegram_v2();
        let dir0 = rd_u64(&bad_bucket, 64) as usize;
        bad_bucket[dir0 + 24..dir0 + 28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(bad_bucket).is_err());

        let mut bad_blocks = build_synthetic_fivegram_v2();
        let dir0 = rd_u64(&bad_blocks, 64) as usize;
        bad_blocks[dir0 + 28..dir0 + 32].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(bad_blocks).is_err());

        // 7. Truncated vocab entry (token length exceeds vocab_bytes)
        let mut trunc_vocab = build_synthetic_fivegram_v2();
        let voff = rd_u64(&trunc_vocab, 40) as usize;
        trunc_vocab[voff..voff + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(trunc_vocab).is_err());
    }
}
