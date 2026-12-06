//! Safe, zero-copy `mmap`-backed 5-gram binary reader (`#![forbid(unsafe_code)]`)
//! supporting both `TCSKNM03` (v1/v2) and `TGRLM04` Reverse-History Context Trie formats.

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
struct ProbCacheEntry {
    hist: [u32; 4],
    next_cp: u32,
    hist_len: u8, // 0..=4 for valid entries; EMPTY_HIST_LEN (0xFF) for empty slot
    matched_order: u8,
    val: f64,
}

impl ProbCacheEntry {
    const EMPTY: Self = Self {
        hist: [0; 4],
        next_cp: 0,
        hist_len: EMPTY_HIST_LEN,
        matched_order: 0,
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

#[derive(Clone, Copy)]
struct TrieLevel {
    ctx_count: usize,
    succ_count: usize,
    ext_tok_off: usize,
    bow_off: usize,
    succ_starts_off: usize,
    child_starts_off: usize,
    succ_data_off: usize,
}

enum FivegramBackend {
    Tcsknm03 {
        qbytes: usize,
        dirs: [Vec<Bucket>; 4],
    },
    Tgrlm04 {
        levels: [TrieLevel; 4],
    },
}

struct ParsedVocab {
    bmp_cp2id: Box<[u16; BMP_TABLE_LEN]>,
    ext_cp2id: HashMap<u32, u16>,
    freq_rank: HashMap<u32, usize>,
    unigram_log10: Vec<f64>,
}

fn parse_vocab_section(
    vb: &[u8],
    vocab_count: usize,
    qbytes: usize,
    unknown_id: u16,
    quant0: Quant,
    label: &str,
) -> Result<ParsedVocab, String> {
    let mut bmp_cp2id: Box<[u16; BMP_TABLE_LEN]> = vec![unknown_id; BMP_TABLE_LEN]
        .into_boxed_slice()
        .try_into()
        .expect("65536-element BMP lookup table");
    let mut ext_cp2id = HashMap::new();
    let mut id2cp: Vec<Option<u32>> = Vec::with_capacity(vocab_count);
    let mut unigram_log10 = Vec::with_capacity(vocab_count);
    let mut pos = 0usize;

    for _id in 0..vocab_count {
        let id = id2cp.len();
        let len_end = pos
            .checked_add(2)
            .ok_or_else(|| format!("Truncated {label} vocab"))?;
        if len_end > vb.len() {
            return Err(format!("Truncated {label} vocab"));
        }
        let len = rd_u16(vb, pos) as usize;
        pos = len_end;
        let token_end = pos
            .checked_add(len)
            .ok_or_else(|| format!("Truncated {label} vocab entry"))?;
        let entry_end = token_end
            .checked_add(qbytes * 2)
            .ok_or_else(|| format!("Truncated {label} vocab entry"))?;
        if entry_end > vb.len() {
            return Err(format!("Truncated {label} vocab entry"));
        }
        let token = &vb[pos..token_end];
        pos = token_end;
        let p = decode_prob(vb, pos, qbytes, quant0);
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

    Ok(ParsedVocab {
        bmp_cp2id,
        ext_cp2id,
        freq_rank,
        unigram_log10,
    })
}

pub struct FivegramLm {
    data: MmapBytes,
    pub vocab_count: usize,
    unknown_id: u16,
    bos_id: u16,
    eos_id: u16,
    backend: FivegramBackend,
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

    pub fn format_tag(&self) -> &'static str {
        match self.backend {
            FivegramBackend::Tgrlm04 { .. } => "TGRLM04",
            FivegramBackend::Tcsknm03 { .. } => "TCSKNM03",
        }
    }

    fn from_mmap_bytes(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < 8 {
            return Err("Invalid 5-gram file: truncated magic header".to_string());
        }
        if &d[0..8] == MAGIC {
            Self::from_tcsknm03(data)
        } else if &d[0..8] == MAGIC_TGRLM04 {
            Self::from_tgrlm04(data)
        } else {
            Err("Invalid 5-gram magic header (expected TCSKNM03 or TGRLM04)".to_string())
        }
    }

    fn from_tcsknm03(data: MmapBytes) -> Result<Self, String> {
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

        let vocab = parse_vocab_section(
            &d[vocab_offset..vocab_end],
            vocab_count,
            qbytes,
            unknown_id,
            quant[0],
            "TCSKNM03",
        )?;

        Ok(Self {
            data,
            vocab_count,
            unknown_id,
            bos_id,
            eos_id,
            backend: FivegramBackend::Tcsknm03 { qbytes, dirs },
            quant,
            bmp_cp2id: vocab.bmp_cp2id,
            ext_cp2id: vocab.ext_cp2id,
            freq_rank: vocab.freq_rank,
            unigram_log10: vocab.unigram_log10,
        })
    }

    fn from_tgrlm04(data: MmapBytes) -> Result<Self, String> {
        let d = data.as_slice();
        if d.len() < HEADER_SIZE_TGRLM04 || &d[0..8] != MAGIC_TGRLM04 {
            return Err("Invalid TGRLM04 magic header".to_string());
        }
        let version = rd_u32(d, 8);
        if version != 1 {
            return Err(format!("Unsupported TGRLM04 version: {version}"));
        }
        let header_size = rd_u32(d, 12) as usize;
        let declared_file_len = usize::try_from(rd_u64(d, 16))
            .map_err(|_| "Invalid TGRLM04 file size".to_string())?;
        let max_order = rd_u32(d, 24);
        if header_size != HEADER_SIZE_TGRLM04 || declared_file_len != d.len() || max_order != 5 {
            return Err("Invalid TGRLM04 header layout".to_string());
        }

        let vocab_count = rd_u32(d, 28) as usize;
        if !(3..=65_535).contains(&vocab_count) {
            return Err(format!("Invalid TGRLM04 vocab count: {vocab_count}"));
        }
        let unknown_id = rd_u16(d, 32);
        let bos_id = rd_u16(d, 34);
        let eos_id = rd_u16(d, 36);
        let flags = rd_u16(d, 38);
        if usize::from(unknown_id) >= vocab_count
            || usize::from(bos_id) >= vocab_count
            || usize::from(eos_id) >= vocab_count
        {
            return Err("Invalid TGRLM04 special token IDs".to_string());
        }
        if flags != 0 {
            return Err(format!("Unsupported TGRLM04 flags: {flags}"));
        }

        let vocab_offset = usize::try_from(rd_u64(d, 40))
            .map_err(|_| "Invalid TGRLM04 vocab offset".to_string())?;
        let vocab_bytes = usize::try_from(rd_u64(d, 48))
            .map_err(|_| "Invalid TGRLM04 vocab size".to_string())?;
        let vocab_end = vocab_offset
            .checked_add(vocab_bytes)
            .ok_or_else(|| "Invalid TGRLM04 vocab bounds overflow".to_string())?;
        if vocab_offset < HEADER_SIZE_TGRLM04 || vocab_end > d.len() {
            return Err("Invalid TGRLM04 vocab bounds".to_string());
        }
        if vocab_count > vocab_bytes / 4 {
            return Err("Invalid TGRLM04 vocab count vs vocab_bytes".to_string());
        }

        let mut ctx_counts = [0usize; 4];
        let mut succ_counts = [0usize; 4];
        for i in 0..4 {
            ctx_counts[i] = rd_u32(d, 56 + i * 4) as usize;
            succ_counts[i] = rd_u32(d, 72 + i * 4) as usize;
        }
        if ctx_counts[0] != vocab_count {
            return Err(format!(
                "Invalid TGRLM04 ctx_counts[0] ({}) != vocab_count ({vocab_count})",
                ctx_counts[0]
            ));
        }

        let mut quant = [Quant {
            pmin: 0.0,
            pstep: 0.0,
            bmin: 0.0,
            bstep: 0.0,
        }; 5];
        for (i, q_slot) in quant.iter_mut().enumerate() {
            let p = 88 + i * 16;
            *q_slot = Quant {
                pmin: f64::from(rd_u32(d, p) as i32) / 1e7,
                pstep: f64::from(rd_u32(d, p + 4)) / 1e9,
                bmin: f64::from(rd_u32(d, p + 8) as i32) / 1e7,
                bstep: f64::from(rd_u32(d, p + 12)) / 1e9,
            };
        }

        let mut levels = [TrieLevel {
            ctx_count: 0,
            succ_count: 0,
            ext_tok_off: 0,
            bow_off: 0,
            succ_starts_off: 0,
            child_starts_off: 0,
            succ_data_off: 0,
        }; 4];

        for lvl in 0..4 {
            let base = 168 + lvl * 40;
            let ctx_c = ctx_counts[lvl];
            let succ_c = succ_counts[lvl];

            let ext_tok_off = usize::try_from(rd_u64(d, base))
                .map_err(|_| format!("Invalid TGRLM04 level {lvl} ext_tok_offset"))?;
            let bow_off = usize::try_from(rd_u64(d, base + 8))
                .map_err(|_| format!("Invalid TGRLM04 level {lvl} bow_offset"))?;
            let succ_starts_off = usize::try_from(rd_u64(d, base + 16))
                .map_err(|_| format!("Invalid TGRLM04 level {lvl} succ_starts_offset"))?;
            let child_starts_off = usize::try_from(rd_u64(d, base + 24))
                .map_err(|_| format!("Invalid TGRLM04 level {lvl} child_starts_offset"))?;
            let succ_data_off = usize::try_from(rd_u64(d, base + 32))
                .map_err(|_| format!("Invalid TGRLM04 level {lvl} succ_data_offset"))?;

            // ext_tok bounds: 0 when lvl == 0, else ctx_c * 2 bytes.
            if lvl == 0 {
                if ext_tok_off != 0 {
                    return Err("Invalid TGRLM04 level 0 ext_tok_offset (must be 0)".to_string());
                }
            } else if ctx_c > 0 {
                let ext_bytes = ctx_c
                    .checked_mul(2)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} ext_tok size overflow"))?;
                let ext_end = ext_tok_off
                    .checked_add(ext_bytes)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} ext_tok offset overflow"))?;
                if ext_tok_off < HEADER_SIZE_TGRLM04 || ext_end > d.len() {
                    return Err(format!("Invalid TGRLM04 level {lvl} ext_tok bounds"));
                }
            }

            // bow bounds: ctx_c bytes.
            if ctx_c > 0 {
                let bow_end = bow_off
                    .checked_add(ctx_c)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} bow offset overflow"))?;
                if bow_off < HEADER_SIZE_TGRLM04 || bow_end > d.len() {
                    return Err(format!("Invalid TGRLM04 level {lvl} bow bounds"));
                }
            }

            // succ_starts bounds: (ctx_c + 1) * 4 bytes, last entry <= succ_c.
            if ctx_c > 0 || succ_starts_off != 0 {
                let ss_entries = ctx_c
                    .checked_add(1)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} succ_starts count overflow"))?;
                let ss_bytes = ss_entries
                    .checked_mul(4)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} succ_starts size overflow"))?;
                let ss_end = succ_starts_off
                    .checked_add(ss_bytes)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} succ_starts offset overflow"))?;
                if succ_starts_off < HEADER_SIZE_TGRLM04 || ss_end > d.len() {
                    return Err(format!("Invalid TGRLM04 level {lvl} succ_starts bounds"));
                }
                let last_s = rd_u32(d, succ_starts_off + ctx_c * 4) as usize;
                if last_s > succ_c {
                    return Err(format!(
                        "Invalid TGRLM04 level {lvl} succ_starts sentinel ({last_s} > {succ_c})"
                    ));
                }
            }

            // child_starts bounds: 0 when lvl == 3, else (ctx_c + 1) * 4 bytes ending <= ctx_counts[lvl + 1].
            if lvl == 3 {
                if child_starts_off != 0 {
                    return Err(
                        "Invalid TGRLM04 level 3 child_starts_offset (must be 0)".to_string()
                    );
                }
            } else if ctx_c > 0 || child_starts_off != 0 {
                let cs_entries = ctx_c
                    .checked_add(1)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} child_starts count overflow"))?;
                let cs_bytes = cs_entries
                    .checked_mul(4)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} child_starts size overflow"))?;
                let cs_end = child_starts_off
                    .checked_add(cs_bytes)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} child_starts offset overflow"))?;
                if child_starts_off < HEADER_SIZE_TGRLM04 || cs_end > d.len() {
                    return Err(format!("Invalid TGRLM04 level {lvl} child_starts bounds"));
                }
                let last_c = rd_u32(d, child_starts_off + ctx_c * 4) as usize;
                if last_c > ctx_counts[lvl + 1] {
                    return Err(format!(
                        "Invalid TGRLM04 level {lvl} child_starts sentinel ({last_c} > {})",
                        ctx_counts[lvl + 1]
                    ));
                }
            }

            // succ_data bounds: succ_c * 3 bytes.
            if succ_c > 0 {
                let sd_bytes = succ_c
                    .checked_mul(3)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} succ_data size overflow"))?;
                let sd_end = succ_data_off
                    .checked_add(sd_bytes)
                    .ok_or_else(|| format!("TGRLM04 level {lvl} succ_data offset overflow"))?;
                if succ_data_off < HEADER_SIZE_TGRLM04 || sd_end > d.len() {
                    return Err(format!("Invalid TGRLM04 level {lvl} succ_data bounds"));
                }
            }

            levels[lvl] = TrieLevel {
                ctx_count: ctx_c,
                succ_count: succ_c,
                ext_tok_off,
                bow_off,
                succ_starts_off,
                child_starts_off,
                succ_data_off,
            };
        }

        let vocab = parse_vocab_section(
            &d[vocab_offset..vocab_end],
            vocab_count,
            1,
            unknown_id,
            quant[0],
            "TGRLM04",
        )?;

        Ok(Self {
            data,
            vocab_count,
            unknown_id,
            bos_id,
            eos_id,
            backend: FivegramBackend::Tgrlm04 { levels },
            quant,
            bmp_cp2id: vocab.bmp_cp2id,
            ext_cp2id: vocab.ext_cp2id,
            freq_rank: vocab.freq_rank,
            unigram_log10: vocab.unigram_log10,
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
    pub fn is_known_cp(&self, cp: u32) -> bool {
        self.cp_to_id(cp) != self.unknown_id
    }

    #[inline]
    pub fn id_of(&self, cp: u32) -> u16 {
        match cp {
            BOS_CP => self.bos_id,
            EOS_CP => self.eos_id,
            _ => self.cp_to_id(cp),
        }
    }

    #[inline]
    fn unigram_log10_for(&self, target: u16) -> f64 {
        let raw_uni = self
            .unigram_log10
            .get(target as usize)
            .copied()
            .unwrap_or(-8.0);
        if target == self.unknown_id {
            raw_uni.min(UNK_LOG10_FLOOR)
        } else {
            raw_uni
        }
    }

    /// Zero-allocation natural-log conditional probability `ln P(cp | h)`!
    #[inline]
    pub fn step_ln_prob(&self, h: &[u32], cp: u32) -> f64 {
        self.step_ln_prob_with_order(h, cp).0
    }

    /// Zero-allocation natural-log conditional probability `ln P(cp | h)` paired with
    /// the highest observed n-gram order (`2..=5`, `1` for in-vocab unigram, `0` for `<unk>`).
    #[inline]
    pub fn step_ln_prob_with_order(&self, h: &[u32], cp: u32) -> (f64, u8) {
        let target = self.id_of(cp);
        let uni_order: u8 = if target == self.unknown_id { 0 } else { 1 };
        let n = h.len().min(4);
        let mut ids_full = [0u16; 4];
        let base = h.len() - n;
        for i in 0..n {
            ids_full[i] = self.id_of(h[base + i]);
        }

        match &self.backend {
            FivegramBackend::Tcsknm03 { qbytes, dirs } => {
                let mut total_log10 = 0.0_f64;
                for ctx_len in (1..=n).rev() {
                    let slice = &ids_full[(n - ctx_len)..n];
                    if let Some((p, bow, observed)) =
                        self.lookup_tcsknm03(*qbytes, dirs, ctx_len + 1, slice, target)
                    {
                        if observed {
                            return (
                                (total_log10 + p) * std::f64::consts::LN_10,
                                (ctx_len + 1) as u8,
                            );
                        }
                        total_log10 += bow;
                    }
                }
                let uni = self.unigram_log10_for(target);
                ((total_log10 + uni) * std::f64::consts::LN_10, uni_order)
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
                    let lvl_meta = &levels[lvl];
                    if node_idx >= lvl_meta.ctx_count {
                        break;
                    }
                    if let Some(prob_q) = self.tgrlm04_find_succ(lvl_meta, node_idx, target) {
                        let q = self.quant[lvl + 1];
                        best_log10 = q.pmin + f64::from(prob_q) * q.pstep;
                        matched_order = (lvl + 2) as u8;
                    } else {
                        let bow_q = u32::from(d[lvl_meta.bow_off + node_idx]);
                        best_log10 += decode_backoff(bow_q, self.quant[lvl]);
                    }
                    if lvl + 1 == n || lvl == 3 {
                        break;
                    }
                    let prev_id = ids_full[n - 2 - lvl];
                    if let Some(child_idx) =
                        self.tgrlm04_find_child(lvl_meta, &levels[lvl + 1], node_idx, prev_id)
                    {
                        node_idx = child_idx;
                    } else {
                        break;
                    }
                }
                (best_log10 * std::f64::consts::LN_10, matched_order)
            }
        }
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
        self.step_ln_prob_cached_with_order(history, next_cp, cache).0
    }

    /// Cached `(ln_prob, matched_order)` pair using `FivegramProbCache`.
    #[inline]
    pub fn step_ln_prob_cached_with_order(
        &self,
        history: &[u32],
        next_cp: u32,
        cache: &mut FivegramProbCache,
    ) -> (f64, u8) {
        let (hist, hist_len) = pack_history(history);
        let idx = cache.slot_index(hist, hist_len, next_cp);
        let entry = &cache.entries[idx];
        if entry.hist_len == hist_len && entry.hist == hist && entry.next_cp == next_cp {
            return (entry.val, entry.matched_order);
        }
        let (val, matched_order) = self.step_ln_prob_with_order(history, next_cp);
        cache.entries[idx] = ProbCacheEntry {
            hist,
            next_cp,
            hist_len,
            matched_order,
            val,
        };
        (val, matched_order)
    }

    #[inline]
    pub fn has_bigram(&self, left_cp: u32, right_cp: u32) -> bool {
        let l = self.id_of(left_cp);
        let r = self.id_of(right_cp);
        if l == self.unknown_id || r == self.unknown_id {
            return false;
        }
        match &self.backend {
            FivegramBackend::Tcsknm03 { qbytes, dirs } => {
                matches!(
                    self.lookup_tcsknm03(*qbytes, dirs, 2, &[l], r),
                    Some((_, _, true))
                )
            }
            FivegramBackend::Tgrlm04 { levels } => {
                self.tgrlm04_find_succ(&levels[0], l as usize, r).is_some()
            }
        }
    }

    #[inline]
    fn tgrlm04_find_succ(&self, lvl: &TrieLevel, node_idx: usize, target: u16) -> Option<u8> {
        if node_idx >= lvl.ctx_count {
            return None;
        }
        let d = self.data.as_slice();
        let s_lo = rd_u32(d, lvl.succ_starts_off + node_idx * 4) as usize;
        let s_hi = rd_u32(d, lvl.succ_starts_off + (node_idx + 1) * 4) as usize;
        if s_lo >= s_hi || s_hi > lvl.succ_count {
            return None;
        }
        let base = lvl.succ_data_off;
        let mut lo = s_lo;
        let mut hi = s_hi;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let v = rd_u16(d, base + mid * 3);
            if v < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < s_hi && rd_u16(d, base + lo * 3) == target {
            Some(d[base + lo * 3 + 2])
        } else {
            None
        }
    }

    #[inline]
    fn tgrlm04_find_child(
        &self,
        lvl: &TrieLevel,
        next_lvl: &TrieLevel,
        node_idx: usize,
        prev_id: u16,
    ) -> Option<usize> {
        if node_idx >= lvl.ctx_count || next_lvl.ctx_count == 0 {
            return None;
        }
        let d = self.data.as_slice();
        let c_lo = rd_u32(d, lvl.child_starts_off + node_idx * 4) as usize;
        let c_hi = rd_u32(d, lvl.child_starts_off + (node_idx + 1) * 4) as usize;
        if c_lo >= c_hi || c_hi > next_lvl.ctx_count {
            return None;
        }
        let base = next_lvl.ext_tok_off;
        let mut lo = c_lo;
        let mut hi = c_hi;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let v = rd_u16(d, base + mid * 2);
            if v < prev_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < c_hi && rd_u16(d, base + lo * 2) == prev_id {
            Some(lo)
        } else {
            None
        }
    }

    fn lookup_tcsknm03(
        &self,
        qbytes: usize,
        dirs: &[Vec<Bucket>; 4],
        order: usize,
        ids: &[u16],
        target: u16,
    ) -> Option<(f64, f64, bool)> {
        let o = order - 2;
        let first = ids[0] as usize;
        let meta = &dirs[o][first % 256];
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

    /// Build a matched pair of `(TCSKNM03 v2, TGRLM04)` binaries containing identical
    /// 1/2/3/4/5-grams, per-order quant scales, and suffix-closed contexts.
    fn build_matched_tcsknm03_and_tgrlm04() -> (Vec<u8>, Vec<u8>) {
        // Vocab:
        // 0: <unk> (q=10 -> raw -5.80, triggers <= -9.8 clamp)
        // 1: <s>   (q=20)
        // 2: </s>  (q=20)
        // 3: 我    (q=200)
        // 4: 们    (q=180)
        // 5: 𠀀    (U+20000, q=120)
        // 6: 的    (q=240)
        // 7: 家    (q=160)
        let vocab_entries: &[(&str, u8)] = &[
            ("<unk>", 10),
            ("<s>", 20),
            ("</s>", 20),
            ("我", 200),
            ("们", 180),
            ("\u{20000}", 120),
            ("的", 240),
            ("家", 160),
        ];
        // Distinct quant params per order 0..5 to catch any quant-index mismatch.
        let quant_raw: [(i32, u32, i32, u32); 5] = [
            (-60_000_000, 20_000_000, -20_000_000, 10_000_000),
            (-55_000_000, 19_000_000, -18_000_000, 9_000_000),
            (-50_000_000, 18_000_000, -16_000_000, 8_000_000),
            (-45_000_000, 17_000_000, -14_000_000, 7_000_000),
            (-40_000_000, 16_000_000, -12_000_000, 6_000_000),
        ];

        // Suffix-closed contexts & successors per order (ctx in forward order [oldest..newest]):
        // Order 2 (len 1):
        let o2: &[(&[u16], u8, &[(u16, u8)])] = &[
            (&[1], 15, &[(3, 215)]),
            (&[3], 50, &[(4, 220), (5, 150)]),
            (&[4], 35, &[(6, 210)]),
            (&[6], 60, &[(7, 230)]),
            (&[7], 25, &[(2, 200)]),
        ];
        // Order 3 (len 2):
        let o3: &[(&[u16], u8, &[(u16, u8)])] = &[
            (&[1, 3], 40, &[(4, 240)]),
            (&[3, 4], 45, &[(6, 225)]),
            (&[4, 6], 55, &[(7, 235)]),
            (&[6, 7], 30, &[(2, 210)]),
        ];
        // Order 4 (len 3):
        let o4: &[(&[u16], u8, &[(u16, u8)])] = &[
            (&[1, 3, 4], 70, &[(6, 238)]),
            (&[3, 4, 6], 65, &[(7, 242)]),
        ];
        // Order 5 (len 4):
        let o5: &[(&[u16], u8, &[(u16, u8)])] = &[(&[1, 3, 4, 6], 80, &[(7, 250)])];

        // --- 1. Build TCSKNM03 v2 ---
        let mut tcs = vec![0u8; HEADER_SIZE];
        let tcs_vocab_off = tcs.len() as u64;
        for &(tok, q_prob) in vocab_entries {
            let bytes = tok.as_bytes();
            tcs.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            tcs.extend_from_slice(bytes);
            tcs.push(q_prob);
            tcs.push(0);
        }
        let tcs_vocab_bytes = (tcs.len() as u64) - tcs_vocab_off;

        let all_orders = [o2, o3, o4, o5];
        let mut bucket_entries: Vec<Vec<(usize, u64, u32, u32)>> = vec![Vec::new(); 4];
        for (o, blocks) in all_orders.iter().enumerate() {
            let mut by_bucket: HashMap<usize, Vec<(&[u16], u8, &[(u16, u8)])>> = HashMap::new();
            for &blk in *blocks {
                let b = (blk.0[0] as usize) % 256;
                by_bucket.entry(b).or_default().push(blk);
            }
            for (b, mut blks) in by_bucket {
                blks.sort_by(|a, c| a.0.cmp(c.0));
                let mut idx_entries: Vec<(&[u16], u64)> = Vec::new();
                for &(ctx, bow_q, succs) in &blks {
                    let block_off = tcs.len() as u64;
                    idx_entries.push((ctx, block_off));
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
                    let pad = 8 - ctx.len() * 2;
                    tcs.resize(tcs.len() + pad, 0);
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
        let tcs_total = tcs.len() as u64;
        tcs[0..8].copy_from_slice(MAGIC);
        tcs[8..12].copy_from_slice(&2u32.to_le_bytes());
        tcs[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        tcs[16..24].copy_from_slice(&tcs_total.to_le_bytes());
        tcs[24..28].copy_from_slice(&5u32.to_le_bytes());
        tcs[28..32].copy_from_slice(&(vocab_entries.len() as u32).to_le_bytes());
        tcs[32..36].copy_from_slice(&256u32.to_le_bytes());
        tcs[36..40].copy_from_slice(&16u32.to_le_bytes());
        tcs[40..48].copy_from_slice(&tcs_vocab_off.to_le_bytes());
        tcs[48..56].copy_from_slice(&tcs_vocab_bytes.to_le_bytes());
        tcs[56..58].copy_from_slice(&0u16.to_le_bytes());
        tcs[58..60].copy_from_slice(&1u16.to_le_bytes());
        tcs[60..62].copy_from_slice(&2u16.to_le_bytes());
        for o in 0..4 {
            let p = 64 + o * 24;
            tcs[p..p + 8].copy_from_slice(&dir_offsets[o].to_le_bytes());
        }
        for (i, &(pmin, pstep, bmin, bstep)) in quant_raw.iter().enumerate() {
            let p = 160 + i * 16;
            tcs[p..p + 4].copy_from_slice(&(pmin as u32).to_le_bytes());
            tcs[p + 4..p + 8].copy_from_slice(&pstep.to_le_bytes());
            tcs[p + 8..p + 12].copy_from_slice(&(bmin as u32).to_le_bytes());
            tcs[p + 12..p + 16].copy_from_slice(&bstep.to_le_bytes());
        }

        // --- 2. Build equivalent TGRLM04 Reverse-History Context Trie ---
        let vocab_count = vocab_entries.len();
        // Build reverse-history trie nodes per level:
        // lvl 0: direct-indexed 0..vocab_count (ctx = [id])
        // lvl 1..3: ordered by (parent_node_idx, ext_tok)
        struct NodeSpec {
            ctx: Vec<u16>,
            ext_tok: u16,
            bow_q: u8,
            succs: Vec<(u16, u8)>,
        }
        let mut level_nodes: [Vec<NodeSpec>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut o2_map: HashMap<u16, (u8, Vec<(u16, u8)>)> = HashMap::new();
        for &(ctx, bow_q, succs) in o2 {
            o2_map.insert(ctx[0], (bow_q, succs.to_vec()));
        }
        for id in 0..vocab_count {
            let (bow_q, succs) = o2_map.remove(&(id as u16)).unwrap_or((0, Vec::new()));
            level_nodes[0].push(NodeSpec {
                ctx: vec![id as u16],
                ext_tok: 0,
                bow_q,
                succs,
            });
        }

        let mut child_starts: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for lvl in 1..4 {
            let raw_blocks = all_orders[lvl];
            let mut by_parent: HashMap<usize, Vec<(u16, Vec<u16>, u8, Vec<(u16, u8)>)>> =
                HashMap::new();
            for &(ctx, bow_q, succs) in raw_blocks {
                let parent_suffix = &ctx[1..];
                let parent_idx = level_nodes[lvl - 1]
                    .iter()
                    .position(|n| n.ctx.as_slice() == parent_suffix)
                    .expect("suffix-closed parent must exist");
                by_parent
                    .entry(parent_idx)
                    .or_default()
                    .push((ctx[0], ctx.to_vec(), bow_q, succs.to_vec()));
            }
            let parent_cnt = level_nodes[lvl - 1].len();
            child_starts[lvl - 1].push(0);
            for p_idx in 0..parent_cnt {
                if let Some(mut children) = by_parent.remove(&p_idx) {
                    children.sort_by_key(|c| c.0);
                    for (ext_tok, ctx, bow_q, succs) in children {
                        level_nodes[lvl].push(NodeSpec {
                            ctx,
                            ext_tok,
                            bow_q,
                            succs,
                        });
                    }
                }
                child_starts[lvl - 1].push(level_nodes[lvl].len() as u32);
            }
        }

        let mut tgr = vec![0u8; HEADER_SIZE_TGRLM04];
        let tgr_vocab_off = tgr.len() as u64;
        for &(tok, q_prob) in vocab_entries {
            let bytes = tok.as_bytes();
            tgr.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            tgr.extend_from_slice(bytes);
            tgr.push(q_prob);
            tgr.push(0);
        }
        let tgr_vocab_bytes = (tgr.len() as u64) - tgr_vocab_off;

        let mut ctx_counts = [0u32; 4];
        let mut succ_counts = [0u32; 4];
        let mut lvl_hdrs = [(0u64, 0u64, 0u64, 0u64, 0u64); 4];

        for lvl in 0..4 {
            ctx_counts[lvl] = level_nodes[lvl].len() as u32;
            let ext_off = if lvl == 0 {
                0u64
            } else {
                let off = tgr.len() as u64;
                for n in &level_nodes[lvl] {
                    tgr.extend_from_slice(&n.ext_tok.to_le_bytes());
                }
                off
            };
            let bow_off = tgr.len() as u64;
            for n in &level_nodes[lvl] {
                tgr.push(n.bow_q);
            }
            let succ_starts_off = tgr.len() as u64;
            let mut cursor = 0u32;
            tgr.extend_from_slice(&cursor.to_le_bytes());
            for n in &level_nodes[lvl] {
                cursor += n.succs.len() as u32;
                tgr.extend_from_slice(&cursor.to_le_bytes());
            }
            succ_counts[lvl] = cursor;

            let child_starts_off = if lvl == 3 {
                0u64
            } else {
                let off = tgr.len() as u64;
                for &v in &child_starts[lvl] {
                    tgr.extend_from_slice(&v.to_le_bytes());
                }
                off
            };

            let succ_data_off = tgr.len() as u64;
            for n in &level_nodes[lvl] {
                for &(tid, pq) in &n.succs {
                    tgr.extend_from_slice(&tid.to_le_bytes());
                    tgr.push(pq);
                }
            }
            lvl_hdrs[lvl] = (
                ext_off,
                bow_off,
                succ_starts_off,
                child_starts_off,
                succ_data_off,
            );
        }

        let tgr_total = tgr.len() as u64;
        tgr[0..8].copy_from_slice(MAGIC_TGRLM04);
        tgr[8..12].copy_from_slice(&1u32.to_le_bytes());
        tgr[12..16].copy_from_slice(&(HEADER_SIZE_TGRLM04 as u32).to_le_bytes());
        tgr[16..24].copy_from_slice(&tgr_total.to_le_bytes());
        tgr[24..28].copy_from_slice(&5u32.to_le_bytes());
        tgr[28..32].copy_from_slice(&(vocab_count as u32).to_le_bytes());
        tgr[32..34].copy_from_slice(&0u16.to_le_bytes()); // unknown_id
        tgr[34..36].copy_from_slice(&1u16.to_le_bytes()); // bos_id
        tgr[36..38].copy_from_slice(&2u16.to_le_bytes()); // eos_id
        tgr[38..40].copy_from_slice(&0u16.to_le_bytes()); // flags
        tgr[40..48].copy_from_slice(&tgr_vocab_off.to_le_bytes());
        tgr[48..56].copy_from_slice(&tgr_vocab_bytes.to_le_bytes());
        for i in 0..4 {
            tgr[56 + i * 4..60 + i * 4].copy_from_slice(&ctx_counts[i].to_le_bytes());
            tgr[72 + i * 4..76 + i * 4].copy_from_slice(&succ_counts[i].to_le_bytes());
        }
        for (i, &(pmin, pstep, bmin, bstep)) in quant_raw.iter().enumerate() {
            let p = 88 + i * 16;
            tgr[p..p + 4].copy_from_slice(&(pmin as u32).to_le_bytes());
            tgr[p + 4..p + 8].copy_from_slice(&pstep.to_le_bytes());
            tgr[p + 8..p + 12].copy_from_slice(&(bmin as u32).to_le_bytes());
            tgr[p + 12..p + 16].copy_from_slice(&bstep.to_le_bytes());
        }
        for (lvl, &(ext_off, bow_off, ss_off, cs_off, sd_off)) in lvl_hdrs.iter().enumerate() {
            let base = 168 + lvl * 40;
            tgr[base..base + 8].copy_from_slice(&ext_off.to_le_bytes());
            tgr[base + 8..base + 16].copy_from_slice(&bow_off.to_le_bytes());
            tgr[base + 16..base + 24].copy_from_slice(&ss_off.to_le_bytes());
            tgr[base + 24..base + 32].copy_from_slice(&cs_off.to_le_bytes());
            tgr[base + 32..base + 40].copy_from_slice(&sd_off.to_le_bytes());
        }

        (tcs, tgr)
    }

    #[test]
    fn test_tgrlm04_parity_with_tcsknm03_and_unk_floor() {
        let (tcs_bytes, tgr_bytes) = build_matched_tcsknm03_and_tgrlm04();
        let lm_tcs = FivegramLm::from_bytes(tcs_bytes).expect("TCSKNM03 should load");
        let lm_tgr = FivegramLm::from_bytes(tgr_bytes.clone()).expect("TGRLM04 should load");

        let wo = '我' as u32;
        let men = '们' as u32;
        let ext = 0x20000u32;
        let de = '的' as u32;
        let jia = '家' as u32;
        let unk_bmp = '好' as u32;
        let unk_ext = 0x20B76u32;

        // 1. `is_known_cp` & `freq_rank` parity
        for &cp in &[wo, men, ext, de, jia, unk_bmp, unk_ext] {
            assert_eq!(lm_tgr.is_known_cp(cp), lm_tcs.is_known_cp(cp));
            assert_eq!(lm_tgr.freq_rank(cp), lm_tcs.freq_rank(cp));
        }
        assert!(lm_tgr.is_known_cp(wo));
        assert!(lm_tgr.is_known_cp(ext));
        assert!(!lm_tgr.is_known_cp(unk_bmp));
        assert!(!lm_tgr.is_known_cp(unk_ext));

        // 2. `<unk>` unigram floor <= -9.8 log10 (raw was -5.80) on BOTH TCSKNM03 and TGRLM04
        let expected_unk_ln = -9.8 * std::f64::consts::LN_10;
        assert!((lm_tcs.step_ln_prob(&[], unk_bmp) - expected_unk_ln).abs() < 1e-12);
        assert!((lm_tgr.step_ln_prob(&[], unk_bmp) - expected_unk_ln).abs() < 1e-12);
        assert!((lm_tcs.step_ln_prob(&[], unk_ext) - expected_unk_ln).abs() < 1e-12);
        assert!((lm_tgr.step_ln_prob(&[], unk_ext) - expected_unk_ln).abs() < 1e-12);

        // 3. `has_bigram` parity across all pairs
        let all_cps = [BOS_CP, EOS_CP, wo, men, ext, de, jia, unk_bmp, unk_ext];
        for &l in &all_cps {
            for &r in &all_cps {
                assert_eq!(
                    lm_tgr.has_bigram(l, r),
                    lm_tcs.has_bigram(l, r),
                    "has_bigram mismatch for ({l:#x}, {r:#x})"
                );
            }
        }
        assert!(lm_tgr.has_bigram(wo, men));
        assert!(lm_tgr.has_bigram(wo, ext));
        assert!(!lm_tgr.has_bigram(wo, de));
        assert!(!lm_tgr.has_bigram(wo, unk_ext));

        // 4. Observed 1/2/3/4/5-grams, multi-step backoffs, suffix-closure early exits, and >4 hist
        let queries: &[(&[u32], u32)] = &[
            // 1-gram
            (&[], wo),
            (&[], ext),
            (&[], unk_ext),
            // 2-gram observed & backoff
            (&[wo], men),
            (&[wo], ext),
            (&[wo], de),
            (&[wo], unk_ext),
            (&[ext], wo), // lvl-0 node with 0 succs and bow_q=0
            // 3-gram observed, partial backoff to 2-gram, full backoff to 1-gram, early exit
            (&[BOS_CP, wo], men),
            (&[BOS_CP, wo], ext), // misses 3g, hits 2g [wo -> ext] + bow(1,3)
            (&[BOS_CP, wo], de),  // misses 3g + 2g -> bow(1,3) + bow(3) + uni(de)
            (&[BOS_CP, wo], unk_bmp),
            (&[jia, wo], men), // suffix-closure early exit: [jia, wo] missing, hits 2g [wo -> men]
            (&[jia, wo], de),  // suffix-closure early exit: misses 2g -> bow(3) + uni(de)
            // 4-gram observed & multi-step backoffs
            (&[BOS_CP, wo, men], de),
            (&[wo, men, de], jia),
            (&[BOS_CP, wo, men], jia), // misses 4g, misses 3g [wo,men], misses 2g [men]
            (&[jia, wo, men], de),     // early exit at lvl 1 -> hits 3g [wo, men -> de]
            // 5-gram observed, multi-step backoffs, and >4-token history truncation
            (&[BOS_CP, wo, men, de], jia),
            (&[BOS_CP, wo, men, de], EOS_CP),
            (&[BOS_CP, wo, men, de], unk_ext),
            (&[jia, BOS_CP, wo, men, de], jia),
            (&[ext, jia, wo, men, de], jia), // hits 4g [wo, men, de -> jia] after early exit
            (&[men, de, jia], EOS_CP),       // hits 3g [de, jia -> EOS]
        ];

        let mut cache = FivegramProbCache::with_capacity(16);
        for &(hist, target) in queries {
            let (p_tcs, ord_tcs) = lm_tcs.step_ln_prob_with_order(hist, target);
            let (p_tgr, ord_tgr) = lm_tgr.step_ln_prob_with_order(hist, target);
            assert_eq!(
                ord_tgr, ord_tcs,
                "matched_order mismatch for hist={hist:?}, target={target:#x}"
            );
            assert!(
                (p_tgr - p_tcs).abs() < 1e-6,
                "TGRLM04 vs TCSKNM03 mismatch for hist={hist:?}, target={target:#x}: tgr={p_tgr}, tcs={p_tcs}"
            );
            let (p_cached, ord_cached) =
                lm_tgr.step_ln_prob_cached_with_order(hist, target, &mut cache);
            assert_eq!(p_cached.to_bits(), p_tgr.to_bits());
            assert_eq!(ord_cached, ord_tgr);
        }
        // Second pass exercises cache hits & evictions
        for &(hist, target) in queries {
            let (p_tgr, ord_tgr) = lm_tgr.step_ln_prob_with_order(hist, target);
            let (p_cached, ord_cached) =
                lm_tgr.step_ln_prob_cached_with_order(hist, target, &mut cache);
            assert_eq!(p_cached.to_bits(), p_tgr.to_bits());
            assert_eq!(ord_cached, ord_tgr);
        }

        // 5. Corrupt TGRLM04 rejection without panic or OOM
        assert!(FivegramLm::from_bytes(b"TGRLM04\0".to_vec()).is_err());

        let mut bad_ver = tgr_bytes.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(FivegramLm::from_bytes(bad_ver).is_err());

        let mut bad_ctx0 = tgr_bytes.clone();
        bad_ctx0[56..60].copy_from_slice(&99u32.to_le_bytes());
        assert!(FivegramLm::from_bytes(bad_ctx0).is_err());

        let mut bad_off = tgr_bytes.clone();
        bad_off[168 + 8..168 + 16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(FivegramLm::from_bytes(bad_off).is_err());

        let mut bad_sentinel = tgr_bytes;
        let ss0 = rd_u64(&bad_sentinel, 168 + 16) as usize;
        let vocab_c = rd_u32(&bad_sentinel, 28) as usize;
        bad_sentinel[ss0 + vocab_c * 4..ss0 + vocab_c * 4 + 4]
            .copy_from_slice(&9999u32.to_le_bytes());
        assert!(FivegramLm::from_bytes(bad_sentinel).is_err());
    }
}
