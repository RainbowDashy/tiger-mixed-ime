//! Safe, zero-copy `mmap`-backed `TCSKNM03` 5-gram binary reader (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;

const MAGIC: &[u8; 8] = b"TCSKNM03";
const HEADER_SIZE: usize = 256;
const BUCKET_META: usize = 40;
const INDEX_ENTRY: usize = 16;

pub const BOS_CP: u32 = 0x02;
pub const EOS_CP: u32 = 0x03;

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
    cp2id: HashMap<u32, u16>,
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
        if rd_u32(d, 12) as usize != HEADER_SIZE
            || rd_u64(d, 16) as usize != d.len()
            || rd_u32(d, 24) != 5
            || rd_u32(d, 32) != 256
        {
            return Err("Invalid TCSKNM03 header layout".to_string());
        }

        let qbytes = if version == 2 { 1 } else { 2 };
        let step_div = if version == 2 { 1e9 } else { 1e12 };
        let vocab_count = rd_u32(d, 28) as usize;
        let index_stride = rd_u32(d, 36) as usize;
        let vocab_offset = rd_u64(d, 40) as usize;
        let vocab_bytes = rd_u64(d, 48) as usize;
        let unknown_id = rd_u16(d, 56);
        let bos_id = rd_u16(d, 58);
        let eos_id = rd_u16(d, 60);

        if index_stride == 0 || vocab_offset + vocab_bytes > d.len() {
            return Err("Invalid TCSKNM03 vocab bounds".to_string());
        }

        let mut dirs: [Vec<Bucket>; 4] = Default::default();
        let mut quant = [Quant {
            pmin: 0.0,
            pstep: 0.0,
            bmin: 0.0,
            bstep: 0.0,
        }; 5];

        for (o, dir_slot) in dirs.iter_mut().enumerate() {
            let dir_off = rd_u64(d, 64 + o * 24) as usize;
            if dir_off + 256 * BUCKET_META > d.len() {
                return Err("Invalid TCSKNM03 directory bounds".to_string());
            }
            let mut v = Vec::with_capacity(256);
            for b in 0..256 {
                let p = dir_off + b * BUCKET_META;
                v.push(Bucket {
                    index_offset: rd_u64(d, p + 16),
                    index_count: rd_u32(d, p + 24),
                    block_count: rd_u32(d, p + 28),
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

        let vb = &d[vocab_offset..vocab_offset + vocab_bytes];
        let mut cp2id = HashMap::with_capacity(vocab_count);
        let mut id2cp: Vec<Option<u32>> = Vec::with_capacity(vocab_count);
        let mut unigram_log10 = Vec::with_capacity(vocab_count);
        let mut pos = 0usize;

        for id in 0..vocab_count {
            if pos + 2 > vb.len() {
                return Err("Truncated TCSKNM03 vocab".to_string());
            }
            let len = rd_u16(vb, pos) as usize;
            pos += 2;
            if pos + len + qbytes * 2 > vb.len() {
                return Err("Truncated TCSKNM03 vocab entry".to_string());
            }
            let token = &vb[pos..pos + len];
            pos += len;
            let p = decode_prob(vb, pos, qbytes, quant[0]);
            pos += qbytes * 2;
            unigram_log10.push(p);

            let mut one = None;
            if let Ok(s) = std::str::from_utf8(token) {
                let mut it = s.chars();
                if let (Some(c), None) = (it.next(), it.next()) {
                    one = Some(c as u32);
                }
            }
            if let Some(cp) = one {
                cp2id.insert(cp, id as u16);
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
            cp2id,
            freq_rank,
            unigram_log10,
        })
    }

    #[inline]
    pub fn freq_rank(&self, cp: u32) -> usize {
        self.freq_rank.get(&cp).copied().unwrap_or(usize::MAX)
    }

    #[inline]
    pub fn id_of(&self, cp: u32) -> u16 {
        match cp {
            BOS_CP => self.bos_id,
            EOS_CP => self.eos_id,
            _ => self.cp2id.get(&cp).copied().unwrap_or(self.unknown_id),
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
        let offset = rd_u64(d, ip + 8) as usize;
        let finish = if entry + 1 < meta.index_count as usize {
            rd_u64(d, ip + INDEX_ENTRY + 8) as usize
        } else {
            meta.index_offset as usize
        };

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
            pos = succ + count * succ_bytes;
        }
        None
    }
}
