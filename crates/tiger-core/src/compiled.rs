//! Version 5 core assets: compact quantized fixed-width zero-copy tables + embedded
//! zero-copy `TGRCMP01` companion tables (`roots`, `pinyin_lookup`, `quick_symbols`) in read-only mmap.
//! Only APIs returning Rust references materialize their referenced records, on demand.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::hash::Hash;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use tiger_mmap::MmapBytes;
use tiger_store::{CompanionAssets, SharedBytes};
use tiger_types::SpanKind;
use crate::dict::{DictEntry, TigerDict};
use crate::lexicon::EnglishLexicon;
use crate::lm::{CharLmMeta, Compound2Entry, ZhLm};

pub const MAGIC: &[u8; 8] = b"TGRDCT01";
pub const VERSION: u32 = 5;
const TABLE_COUNT: usize = 25;
pub(crate) const QUANT_COUNT: usize = 13;
const QUANT_OFFSET: usize = 128 + TABLE_COUNT * 16;
const HEADER_SIZE: usize = QUANT_OFFSET + QUANT_COUNT * 16;
const MAX_LM_VOCAB: usize = 65_534;
const CHAR_META_SENTINEL_Q_MAX: u16 = 65_534;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledStats {
    pub file_bytes: usize, pub tiger_chars: usize, pub en_words: usize,
    pub zh_bigrams: usize, pub zh_trigrams: usize, pub zh_phrases: usize,
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// All decoding uses checked slices and explicit little-endian conversion, never casts.
pub(crate) trait Fixed: Sized {
    const SIZE: usize;
    fn read(bytes: &[u8]) -> Option<Self>;
    fn write(&self, out: &mut Vec<u8>);
}

#[inline]
pub(crate) fn read_le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
pub(crate) fn read_le_u24(b: &[u8]) -> u32 {
    u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16)
}

#[inline]
pub(crate) fn write_le_u24(v: u32, out: &mut Vec<u8>) {
    out.extend_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8]);
}

#[inline]
pub(crate) fn read_le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Read the 4-way big-endian-comparable `u16` tuple `(id1, id2, id3, id4)` from a 10-byte `words35` row
/// with a single 64-bit little-endian load and register swizzle.
#[inline]
fn read_w35_key(row: &[u8]) -> u64 {
    let raw = u64::from_le_bytes([row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]]);
    ((raw & 0xFFFF) << 48)
        | ((raw & 0xFFFF_0000) << 16)
        | ((raw >> 16) & 0xFFFF_0000)
        | (raw >> 48)
}

/// 3-byte little-endian Unicode scalar value (`0..=0x10FFFF`), lossless for every Rust `char`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct Cp24(pub(crate) char);

impl Fixed for Cp24 {
    const SIZE: usize = 3;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        if b.len() < 3 { return None; }
        char::from_u32(read_le_u24(b)).map(Cp24)
    }
    #[inline]
    fn write(&self, out: &mut Vec<u8>) {
        write_le_u24(self.0 as u32, out);
    }
}

pub(crate) trait FixedKey: Fixed + Ord {
    fn first_u32(&self) -> Option<u32> { None }
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering>;
}

macro_rules! number {
    ($t:ty, $n:expr) => {
        impl Fixed for $t {
            const SIZE: usize = $n;
            #[inline]
            fn read(b: &[u8]) -> Option<Self> { Some(Self::from_le_bytes(b.get(..$n)?.try_into().ok()?)) }
            #[inline]
            fn write(&self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()); }
        }
    };
}
number!(u16, 2); number!(u32, 4); number!(u64, 8); number!(f32, 4); number!(f64, 8);

impl FixedKey for u32 {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(*self) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        (row.len() >= 4).then(|| read_le_u32(row).cmp(key))
    }
}

impl FixedKey for Cp24 {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(self.0 as u32) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        (row.len() >= 3).then(|| read_le_u24(row).cmp(&(key.0 as u32)))
    }
}

impl<A: Fixed, B: Fixed> Fixed for (A, B) {
    const SIZE: usize = A::SIZE + B::SIZE;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> { Some((A::read(b)?, B::read(b.get(A::SIZE..)?)?)) }
    fn write(&self, out: &mut Vec<u8>) { self.0.write(out); self.1.write(out); }
}

impl<A: Fixed, B: Fixed, C: Fixed> Fixed for (A, B, C) {
    const SIZE: usize = A::SIZE + B::SIZE + C::SIZE;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> { Some((A::read(b)?, B::read(b.get(A::SIZE..)?)?, C::read(b.get(A::SIZE + B::SIZE..)?)?)) }
    fn write(&self, out: &mut Vec<u8>) { self.0.write(out); self.1.write(out); self.2.write(out); }
}

/// Per-table affine `u16` quantization parameters stored in the v5 header.
/// When `min == max`, `step == 0.0` and `q = 0` decodes back to `min` exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QuantScale {
    pub min: f64,
    pub step: f64,
}

impl QuantScale {
    pub const ZERO: Self = Self { min: 0.0, step: 0.0 };

    pub fn fit(values: impl Iterator<Item = f64>, max_q: u16) -> Result<Self, String> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut any = false;
        for v in values {
            if !v.is_finite() {
                return Err("Non-finite float in compiled LM table".into());
            }
            if v < min { min = v; }
            if v > max { max = v; }
            any = true;
        }
        if !any {
            return Ok(Self::ZERO);
        }
        let span = max - min;
        let step = if span == 0.0 { 0.0 } else { span / f64::from(max_q) };
        Ok(Self { min, step })
    }

    #[inline]
    pub fn encode(&self, v: f64, max_q: u16) -> u16 {
        if self.step == 0.0 {
            return 0;
        }
        ((v - self.min) / self.step).round().clamp(0.0, f64::from(max_q)) as u16
    }

    #[inline]
    pub fn decode(&self, q: u16) -> f64 {
        self.min + f64::from(q) * self.step
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.is_finite() && self.step.is_finite() && self.step >= 0.0
    }
}

impl Fixed for QuantScale {
    const SIZE: usize = 16;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        Some(Self { min: f64::read(b)?, step: f64::read(b.get(8..)?)? })
    }
    #[inline]
    fn write(&self, out: &mut Vec<u8>) {
        self.min.write(out);
        self.step.write(out);
    }
}

pub(crate) trait QuantFloat: Copy + std::fmt::Debug {
    fn from_f64(v: f64) -> Self;
}
impl QuantFloat for f64 {
    #[inline] fn from_f64(v: f64) -> Self { v }
}
impl QuantFloat for f32 {
    #[inline] fn from_f64(v: f64) -> Self { v as f32 }
}

fn kind_byte(k: SpanKind) -> u8 {
    match k {
        SpanKind::Single1 => 0, SpanKind::Primary2 => 1, SpanKind::Stem2 => 2, SpanKind::Primary3 => 3,
        SpanKind::Primary4 => 4, SpanKind::Redundant3 => 5, SpanKind::Redundant4 => 6,
        SpanKind::EngAuto => 7, SpanKind::EngCap => 9, SpanKind::EngVerbatim => 10,
        SpanKind::PinyinLookup => 11, SpanKind::QuickSymbol => 12, SpanKind::CustomPhrase => 13, SpanKind::IncompleteTail => 14, SpanKind::FastPhrase => 15,
    }
}

#[inline]
fn read_kind(b: u8) -> Option<SpanKind> {
    Some(match b {
        0 => SpanKind::Single1, 1 => SpanKind::Primary2, 2 => SpanKind::Stem2, 3 => SpanKind::Primary3,
        4 => SpanKind::Primary4, 5 => SpanKind::Redundant3, 6 => SpanKind::Redundant4,
        7 => SpanKind::EngAuto, 9 => SpanKind::EngCap, 10 => SpanKind::EngVerbatim,
        11 => SpanKind::PinyinLookup, 12 => SpanKind::QuickSymbol, 13 => SpanKind::CustomPhrase, 14 => SpanKind::IncompleteTail, 15 => SpanKind::FastPhrase, _ => return None,
    })
}

#[inline]
pub(crate) fn pack_entry_flags(kind: SpanKind, is_explicit_short: bool, cruise_only_prefix: bool) -> u8 {
    kind_byte(kind) | (u8::from(is_explicit_short) << 4) | (u8::from(cruise_only_prefix) << 5)
}

#[inline]
pub(crate) fn unpack_entry_flags(packed: u8) -> Option<(SpanKind, bool, bool)> {
    if packed & 0xC0 != 0 {
        return None;
    }
    Some((
        read_kind(packed & 0x0F)?,
        packed & 0x10 != 0,
        packed & 0x20 != 0,
    ))
}

impl Fixed for DictEntry {
    const SIZE: usize = 4;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        if b.len() < 4 { return None; }
        let (kind, is_explicit_short, cruise_only_prefix) = unpack_entry_flags(b[3])?;
        Some(Self {
            ch: Cp24::read(b)?.0,
            kind,
            is_explicit_short,
            cruise_only_prefix,
            weight: 0,
            file_order: 0,
        })
    }
    fn write(&self, out: &mut Vec<u8>) {
        Cp24(self.ch).write(out);
        out.push(pack_entry_flags(self.kind, self.is_explicit_short, self.cruise_only_prefix));
    }
}

impl Fixed for Compound2Entry {
    const SIZE: usize = 14;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        if b.len() < 14 || b[7] > 1 || b[11] > 1 { return None; }
        Some(Self {
            c1: Cp24::read(b)?.0,
            c2: Cp24::read(&b[3..])?.0,
            kind1: read_kind(b[6])?,
            cruise_only1: b[7] != 0,
            dict_rank1: read_le_u16(&b[8..]),
            kind2: read_kind(b[10])?,
            cruise_only2: b[11] != 0,
            dict_rank2: read_le_u16(&b[12..]),
        })
    }
    fn write(&self, out: &mut Vec<u8>) {
        Cp24(self.c1).write(out);
        Cp24(self.c2).write(out);
        out.push(kind_byte(self.kind1));
        out.push(u8::from(self.cruise_only1));
        self.dict_rank1.write(out);
        out.push(kind_byte(self.kind2));
        out.push(u8::from(self.cruise_only2));
        self.dict_rank2.write(out);
    }
}

/// Lossless 24-bit base-27 encoding for 1..=4 lowercase ASCII Tiger codes (preserves lex order).
#[inline]
pub(crate) fn pack_code24(s: &str) -> u32 {
    let mut d = [0u32; 4];
    for (i, &b) in s.as_bytes().iter().take(4).enumerate() {
        if b.is_ascii_lowercase() {
            d[i] = u32::from(b - b'a' + 1);
        }
    }
    ((d[0] * 27 + d[1]) * 27 + d[2]) * 27 + d[3]
}

#[inline]
pub(crate) fn unpack_code24(mut v: u32) -> Option<String> {
    if v == 0 || v >= 27 * 27 * 27 * 27 {
        return None;
    }
    let d3 = (v % 27) as u8; v /= 27;
    let d2 = (v % 27) as u8; v /= 27;
    let d1 = (v % 27) as u8; v /= 27;
    let d0 = v as u8;
    let mut out = String::with_capacity(4);
    let mut seen_zero = false;
    for d in [d0, d1, d2, d3] {
        if d == 0 {
            seen_zero = true;
        } else if seen_zero {
            return None;
        } else {
            out.push((b'a' + d - 1) as char);
        }
    }
    (!out.is_empty()).then_some(out)
}

#[derive(Debug)]
struct CoarseIndex {
    step: usize,
    samples: Box<[u32]>,
}

#[derive(Debug, Clone)]
pub(crate) struct Table {
    pub bytes: Arc<MmapBytes>,
    pub offset: usize,
    pub count: usize,
    pub stride: usize,
    key_bytes: u8,
    coarse: Option<Arc<OnceLock<CoarseIndex>>>,
}

impl Table {
    #[inline]
    pub fn data(&self) -> Option<&[u8]> {
        let len = self.count.checked_mul(self.stride)?;
        self.bytes.get(self.offset..self.offset.checked_add(len)?)
    }
    #[inline]
    pub fn row(&self, i: usize) -> Option<&[u8]> {
        if i >= self.count { return None; }
        let start = self.offset.checked_add(i.checked_mul(self.stride)?)?;
        self.bytes.get(start..start.checked_add(self.stride)?)
    }
    #[inline]
    pub fn read<T: Fixed>(&self, i: usize) -> Option<T> { T::read(self.row(i)?) }
    #[inline]
    pub fn read_u24(&self, i: usize) -> Option<u32> {
        let r = self.row(i)?;
        (r.len() >= 3).then(|| read_le_u24(r))
    }
    #[inline]
    pub fn read_u32(&self, i: usize) -> Option<u32> {
        let r = self.row(i)?;
        (r.len() >= 4).then(|| read_le_u32(r))
    }
    #[inline]
    fn read_key(&self, row: &[u8]) -> u32 {
        if self.key_bytes == 3 { read_le_u24(row) } else { read_le_u32(row) }
    }
    fn build_coarse(&self) -> CoarseIndex {
        let target_buckets = if self.count >= 65_536 { 1024 }
            else if self.count >= 8_192 { 512 }
            else { 256 };
        let step = self.count.div_ceil(target_buckets).max(1);
        let m = self.count.div_ceil(step);
        let data = &self.bytes[self.offset..self.offset + self.count * self.stride];
        let mut samples = Vec::with_capacity(m);
        for b in 0..m {
            let pos = b * step * self.stride;
            samples.push(self.read_key(&data[pos..]));
        }
        CoarseIndex { step, samples: samples.into_boxed_slice() }
    }
    #[inline]
    pub fn find_in_range<K: FixedKey>(&self, key: &K, mut lo: usize, hi: usize) -> Option<usize> {
        let mut hi = hi.min(self.count);
        if lo >= hi || self.stride < K::SIZE { return None; }
        let data = self.data()?;
        let stride = self.stride;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match K::cmp_row(&data[mid * stride..], key)? {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(mid),
            }
        }
        None
    }
    #[inline]
    pub fn find_u24_in_range<const STRIDE: usize>(&self, key: u32, lo: usize, hi: usize) -> Option<usize> {
        let hi = hi.min(self.count);
        if lo >= hi || self.stride != STRIDE || STRIDE < 3 {
            return None;
        }
        let rows = self.data()?.as_chunks::<STRIDE>().0.get(lo..hi)?;
        let idx = rows.partition_point(|r| read_le_u24(r) < key);
        (idx < rows.len() && read_le_u24(&rows[idx]) == key).then_some(lo + idx)
    }
    #[inline]
    pub fn find<K: FixedKey>(&self, key: &K) -> Option<usize> {
        if self.count == 0 || self.stride < K::SIZE { return None; }
        if let (Some(coarse_lock), Some(k0)) = (&self.coarse, key.first_u32()) {
            let idx = coarse_lock.get_or_init(|| self.build_coarse());
            let samples = &idx.samples;
            let b_lo = samples.partition_point(|&v| v < k0);
            if K::SIZE == usize::from(self.key_bytes) && b_lo < samples.len() && samples[b_lo] == k0 {
                return Some(b_lo * idx.step);
            }
            let b_hi = if b_lo < samples.len() && samples[b_lo] == k0 {
                b_lo + 1 + samples[b_lo + 1..].partition_point(|&v| v <= k0)
            } else {
                b_lo
            };
            let lo = if b_lo == 0 { 0 } else { (b_lo - 1) * idx.step + 1 };
            let hi = if b_hi < samples.len() { b_hi * idx.step } else { self.count };
            return self.find_in_range(key, lo, hi);
        }
        self.find_in_range(key, 0, self.count)
    }
}

#[derive(Debug)]
struct VocabBmpIndex {
    bmp: Box<[u16; 65_536]>,
    non_bmp_start: usize,
}

/// Dense `char <-> u16` vocabulary shared by all v4 `ZhLm` mapped tables (`<= 65,534` chars).
#[derive(Debug)]
pub(crate) struct LmVocab {
    table: Table,
    index: OnceLock<VocabBmpIndex>,
}

impl LmVocab {
    pub fn new(table: Table) -> Self {
        Self { table, index: OnceLock::new() }
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.table.count
    }
    fn build_index(&self) -> VocabBmpIndex {
        let mut bmp: Box<[u16; 65_536]> = vec![u16::MAX; 65_536].into_boxed_slice().try_into().unwrap();
        let mut non_bmp_start = self.table.count;
        if let Some(data) = self.table.data() {
            for (i, row) in data.as_chunks::<3>().0.iter().enumerate() {
                let cp = read_le_u24(row);
                if cp < 65_536 {
                    bmp[cp as usize] = i as u16;
                } else {
                    non_bmp_start = i;
                    break;
                }
            }
        }
        VocabBmpIndex { bmp, non_bmp_start }
    }
    #[inline]
    pub fn id(&self, ch: char) -> Option<u16> {
        if self.table.count == 0 {
            return None;
        }
        let cp = ch as u32;
        let idx = self.index.get_or_init(|| self.build_index());
        if cp < 65_536 {
            let v = idx.bmp[cp as usize];
            return (v != u16::MAX).then_some(v);
        }
        let rows = self.table.data()?.as_chunks::<3>().0.get(idx.non_bmp_start..)?;
        let pos = rows.partition_point(|r| read_le_u24(r) < cp);
        (pos < rows.len() && read_le_u24(&rows[pos]) == cp).then_some((idx.non_bmp_start + pos) as u16)
    }
    #[inline]
    pub fn char_at(&self, id: u16) -> Option<char> {
        self.table.read::<Cp24>(usize::from(id)).map(|c| c.0)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.table.count > MAX_LM_VOCAB {
            return Err("Compiled LM vocab exceeds 65534 entries".into());
        }
        let mut prev: Option<char> = None;
        for i in 0..self.table.count {
            let ch = self.table.read::<Cp24>(i).ok_or("Invalid compiled LM vocab char")?.0;
            if prev.is_some_and(|p| p >= ch) {
                return Err("Unsorted compiled LM vocab".into());
            }
            prev = Some(ch);
        }
        Ok(())
    }
}

#[inline]
fn csr_bounds(csr: &Table, c0_id: u16, max_count: usize) -> Option<(usize, usize)> {
    let idx = usize::from(c0_id);
    if idx + 1 >= csr.count { return None; }
    let base = csr.offset.checked_add(idx.checked_mul(4)?)?;
    let pair = csr.bytes.get(base..base + 8)?;
    let lo = read_le_u32(pair) as usize;
    let hi = read_le_u32(&pair[4..]) as usize;
    (lo < hi && hi <= max_count).then_some((lo, hi))
}

pub(crate) trait MappedStore<K, V> {
    fn get(&self, key: &K) -> Option<V>;
    fn len(&self) -> usize;
    fn items(&self) -> Vec<(K, V)>;
    fn validate(&self) -> Result<(), String>;
}

/// Dense `c0_id`-indexed `char_meta` (`5 × u16 = 10 B/row`, `u16::MAX` sentinel in slot 0 = absent).
#[derive(Debug)]
pub(crate) struct MappedCharMeta {
    vocab: Arc<LmVocab>,
    table: Table,
    scales: [QuantScale; 5],
    present_count: usize,
}

impl MappedCharMeta {
    pub fn new(vocab: Arc<LmVocab>, table: Table, scales: [QuantScale; 5], present_count: usize) -> Self {
        Self { vocab, table, scales, present_count }
    }
    #[inline]
    pub fn get_by_id(&self, id: u16) -> Option<CharLmMeta> {
        if self.table.count == 0 {
            return None;
        }
        self.decode_row(self.table.row(usize::from(id))?)
    }
    #[inline]
    fn decode_row(&self, row: &[u8]) -> Option<CharLmMeta> {
        let q0 = read_le_u16(row);
        if q0 == u16::MAX {
            return None;
        }
        Some(CharLmMeta {
            ln_true_u: self.scales[0].decode(q0),
            ln_kn_u: self.scales[1].decode(read_le_u16(&row[2..])),
            ln_bow1: self.scales[2].decode(read_le_u16(&row[4..])),
            ln_bos_bi: self.scales[3].decode(read_le_u16(&row[6..])),
            ln_eos: self.scales[4].decode(read_le_u16(&row[8..])),
        })
    }
}

impl MappedStore<char, CharLmMeta> for MappedCharMeta {
    #[inline]
    fn get(&self, &ch: &char) -> Option<CharLmMeta> {
        if self.table.count == 0 { return None; }
        let id = self.vocab.id(ch)? as usize;
        self.decode_row(self.table.row(id)?)
    }
    fn len(&self) -> usize { self.present_count }
    fn items(&self) -> Vec<(char, CharLmMeta)> {
        let Some(data) = self.table.data() else { return Vec::new(); };
        let mut out = Vec::with_capacity(self.present_count);
        for id in 0..self.table.count {
            if let Some(meta) = self.decode_row(&data[id * 10..]) {
                if let Some(ch) = self.vocab.char_at(id as u16) {
                    out.push((ch, meta));
                }
            }
        }
        out
    }
    fn validate(&self) -> Result<(), String> {
        if self.table.count == 0 {
            return if self.present_count == 0 { Ok(()) } else { Err("Invalid char_meta present count".into()) };
        }
        if self.table.count != self.vocab.len() {
            return Err("Invalid compiled char_meta row count".into());
        }
        let data = self.table.data().ok_or("Truncated char_meta table")?;
        let mut seen = 0usize;
        for id in 0..self.table.count {
            if read_le_u16(&data[id * 10..]) != u16::MAX {
                seen += 1;
            }
        }
        if seen != self.present_count {
            return Err("Compiled char_meta present count mismatch".into());
        }
        Ok(())
    }
}

/// Sorted `(ch_id: u16, val_q: u16)` (`4 B/row`) for `x_left`, `x_right`, `max_pair_cohesion_first`.
#[derive(Debug)]
pub(crate) struct MappedIdVal<V> {
    vocab: Arc<LmVocab>,
    table: Table,
    scale: QuantScale,
    _marker: PhantomData<V>,
}

impl<V> MappedIdVal<V> {
    pub fn new(vocab: Arc<LmVocab>, table: Table, scale: QuantScale) -> Self {
        Self { vocab, table, scale, _marker: PhantomData }
    }
}

impl<V: QuantFloat> MappedStore<char, V> for MappedIdVal<V> {
    #[inline]
    fn get(&self, &ch: &char) -> Option<V> {
        if self.table.count == 0 { return None; }
        let target = self.vocab.id(ch)?;
        let rows = self.table.data()?.as_chunks::<4>().0;
        let idx = rows.partition_point(|r| u16::from_le_bytes([r[0], r[1]]) < target);
        rows.get(idx)
            .filter(|r| u16::from_le_bytes([r[0], r[1]]) == target)
            .map(|r| V::from_f64(self.scale.decode(u16::from_le_bytes([r[2], r[3]]))))
    }
    fn len(&self) -> usize { self.table.count }
    fn items(&self) -> Vec<(char, V)> {
        let Some(data) = self.table.data() else { return Vec::new(); };
        let mut out = Vec::with_capacity(self.table.count);
        for i in 0..self.table.count {
            let row = &data[i * 4..];
            if let Some(ch) = self.vocab.char_at(read_le_u16(row)) {
                out.push((ch, V::from_f64(self.scale.decode(read_le_u16(&row[2..])))));
            }
        }
        out
    }
    fn validate(&self) -> Result<(), String> {
        let data = self.table.data().ok_or("Truncated id-val table")?;
        let vocab_len = self.vocab.len();
        let mut prev: Option<u16> = None;
        for i in 0..self.table.count {
            let id = read_le_u16(&data[i * 4..]);
            if usize::from(id) >= vocab_len {
                return Err("Compiled id-val character id out of bounds".into());
            }
            if prev.is_some_and(|p| p >= id) {
                return Err("Unsorted compiled id-val keys".into());
            }
            prev = Some(id);
        }
        Ok(())
    }
}

/// CSR-partitioned `(c1_id: u16, val_q: u16)` (`4 B/row`) for `bigrams`, `words2`, `pair_cohesion`.
#[derive(Debug)]
pub(crate) struct MappedPairCsr<V> {
    vocab: Arc<LmVocab>,
    table: Table,
    csr: Table,
    scale: QuantScale,
    _marker: PhantomData<V>,
}

impl<V> MappedPairCsr<V> {
    pub fn new(vocab: Arc<LmVocab>, table: Table, csr: Table, scale: QuantScale) -> Self {
        Self { vocab, table, csr, scale, _marker: PhantomData }
    }
    #[inline]
    pub fn csr_range_by_id(&self, id0: u16) -> Option<(u32, u32)> {
        if self.table.count == 0 {
            return None;
        }
        csr_bounds(&self.csr, id0, self.table.count).map(|(lo, hi)| (lo as u32, hi as u32))
    }
}

impl<V: QuantFloat> MappedPairCsr<V> {
    #[inline]
    pub fn lookup_in_range(&self, lo: usize, hi: usize, id1: u16) -> Option<V> {
        let rows = self.table.data()?.as_chunks::<4>().0.get(lo..hi)?;
        let idx = rows.partition_point(|r| u16::from_le_bytes([r[0], r[1]]) < id1);
        rows.get(idx)
            .filter(|r| u16::from_le_bytes([r[0], r[1]]) == id1)
            .map(|r| V::from_f64(self.scale.decode(u16::from_le_bytes([r[2], r[3]]))))
    }
    #[inline]
    pub fn get_by_ids(&self, id0: u16, id1: u16) -> Option<V> {
        if self.table.count == 0 {
            return None;
        }
        let (lo, hi) = csr_bounds(&self.csr, id0, self.table.count)?;
        self.lookup_in_range(lo, hi, id1)
    }

    pub fn for_each_pair(&self, mut f: impl FnMut(char, char, V)) {
        let Some(data) = self.table.data() else { return; };
        for id0 in 0..self.vocab.len() {
            let Some((lo, hi)) = csr_bounds(&self.csr, id0 as u16, self.table.count) else { continue; };
            let Some(c0) = self.vocab.char_at(id0 as u16) else { continue; };
            for i in lo..hi {
                let row = &data[i * 4..];
                if let Some(c1) = self.vocab.char_at(read_le_u16(row)) {
                    f(c0, c1, V::from_f64(self.scale.decode(read_le_u16(&row[2..]))));
                }
            }
        }
    }
}

impl<V: QuantFloat> MappedStore<(char, char), V> for MappedPairCsr<V> {
    #[inline]
    fn get(&self, &(c0, c1): &(char, char)) -> Option<V> {
        if self.table.count == 0 { return None; }
        let id0 = self.vocab.id(c0)?;
        let id1 = self.vocab.id(c1)?;
        self.get_by_ids(id0, id1)
    }
    fn len(&self) -> usize { self.table.count }
    fn items(&self) -> Vec<((char, char), V)> {
        let Some(data) = self.table.data() else { return Vec::new(); };
        let mut out = Vec::with_capacity(self.table.count);
        for id0 in 0..self.vocab.len() {
            let Some((lo, hi)) = csr_bounds(&self.csr, id0 as u16, self.table.count) else { continue; };
            let Some(c0) = self.vocab.char_at(id0 as u16) else { continue; };
            for i in lo..hi {
                let row = &data[i * 4..];
                if let Some(c1) = self.vocab.char_at(read_le_u16(row)) {
                    out.push(((c0, c1), V::from_f64(self.scale.decode(read_le_u16(&row[2..])))));
                }
            }
        }
        out
    }
    fn validate(&self) -> Result<(), String> {
        let data = self.table.data().ok_or("Truncated pair CSR table")?;
        let vocab_len = self.vocab.len();
        for id0 in 0..vocab_len {
            let Some((lo, hi)) = csr_bounds(&self.csr, id0 as u16, self.table.count) else { continue; };
            let mut prev: Option<u16> = None;
            for i in lo..hi {
                let id1 = read_le_u16(&data[i * 4..]);
                if usize::from(id1) >= vocab_len {
                    return Err("Compiled pair CSR c1_id out of bounds".into());
                }
                if prev.is_some_and(|p| p >= id1) {
                    return Err("Unsorted compiled pair CSR bucket".into());
                }
                prev = Some(id1);
            }
        }
        Ok(())
    }
}

/// CSR-partitioned `(c1_id: u16, c2_id: u16, prob_q: u16)` (`6 B/row`) for `trigrams`.
#[derive(Debug)]
pub(crate) struct MappedTrigramCsr {
    vocab: Arc<LmVocab>,
    table: Table,
    csr: Table,
    scale: QuantScale,
}

impl MappedTrigramCsr {
    pub fn new(vocab: Arc<LmVocab>, table: Table, csr: Table, scale: QuantScale) -> Self {
        Self { vocab, table, csr, scale }
    }
    #[inline]
    pub fn prefix_range_by_ids(&self, id0: u16, id1: u16) -> (u32, u32) {
        if self.table.count == 0 {
            return (0, 0);
        }
        let Some((row_lo, row_hi)) = csr_bounds(&self.csr, id0, self.table.count) else {
            return (0, 0);
        };
        let Some(rows) = self.table.data().and_then(|d| d.as_chunks::<6>().0.get(row_lo..row_hi)) else {
            return (0, 0);
        };
        let lo_rel = rows.partition_point(|r| u16::from_le_bytes([r[0], r[1]]) < id1);
        if lo_rel >= rows.len() || u16::from_le_bytes([rows[lo_rel][0], rows[lo_rel][1]]) != id1 {
            return (0, 0);
        }
        let next = lo_rel + 1;
        if next >= rows.len() || u16::from_le_bytes([rows[next][0], rows[next][1]]) != id1 {
            return ((row_lo + lo_rel) as u32, (row_lo + next) as u32);
        }
        let hi_rel = next + 1 + rows[next + 1..].partition_point(|r| u16::from_le_bytes([r[0], r[1]]) == id1);
        ((row_lo + lo_rel) as u32, (row_lo + hi_rel) as u32)
    }
    #[inline]
    pub fn lookup_in_range(&self, lo: usize, hi: usize, id2: u16) -> Option<f64> {
        let rows = self.table.data()?.as_chunks::<6>().0.get(lo..hi)?;
        let idx = rows.partition_point(|r| u16::from_le_bytes([r[2], r[3]]) < id2);
        rows.get(idx)
            .filter(|r| u16::from_le_bytes([r[2], r[3]]) == id2)
            .map(|r| self.scale.decode(u16::from_le_bytes([r[4], r[5]])))
    }
    #[inline]
    pub fn get_by_ids(&self, id0: u16, id1: u16, id2: u16) -> Option<f64> {
        if self.table.count == 0 {
            return None;
        }
        let target = (u32::from(id1) << 16) | u32::from(id2);
        let (lo, hi) = csr_bounds(&self.csr, id0, self.table.count)?;
        let rows = self.table.data()?.as_chunks::<6>().0.get(lo..hi)?;
        let idx = rows.partition_point(|r| {
            let rk = (u32::from(u16::from_le_bytes([r[0], r[1]])) << 16)
                | u32::from(u16::from_le_bytes([r[2], r[3]]));
            rk < target
        });
        rows.get(idx)
            .filter(|r| {
                ((u32::from(u16::from_le_bytes([r[0], r[1]])) << 16)
                    | u32::from(u16::from_le_bytes([r[2], r[3]])))
                    == target
            })
            .map(|r| self.scale.decode(u16::from_le_bytes([r[4], r[5]])))
    }
}

impl MappedStore<(char, char, char), f64> for MappedTrigramCsr {
    #[inline]
    fn get(&self, &(c0, c1, c2): &(char, char, char)) -> Option<f64> {
        if self.table.count == 0 { return None; }
        let id0 = self.vocab.id(c0)?;
        let id1 = self.vocab.id(c1)?;
        let id2 = self.vocab.id(c2)?;
        self.get_by_ids(id0, id1, id2)
    }
    fn len(&self) -> usize { self.table.count }
    fn items(&self) -> Vec<((char, char, char), f64)> {
        let Some(data) = self.table.data() else { return Vec::new(); };
        let mut out = Vec::with_capacity(self.table.count);
        for id0 in 0..self.vocab.len() {
            let Some((lo, hi)) = csr_bounds(&self.csr, id0 as u16, self.table.count) else { continue; };
            let Some(c0) = self.vocab.char_at(id0 as u16) else { continue; };
            for i in lo..hi {
                let row = &data[i * 6..];
                if let (Some(c1), Some(c2)) = (self.vocab.char_at(read_le_u16(row)), self.vocab.char_at(read_le_u16(&row[2..]))) {
                    out.push(((c0, c1, c2), self.scale.decode(read_le_u16(&row[4..]))));
                }
            }
        }
        out
    }
    fn validate(&self) -> Result<(), String> {
        let data = self.table.data().ok_or("Truncated trigram CSR table")?;
        let vocab_len = self.vocab.len();
        for id0 in 0..vocab_len {
            let Some((lo, hi)) = csr_bounds(&self.csr, id0 as u16, self.table.count) else { continue; };
            let mut prev: Option<u32> = None;
            for i in lo..hi {
                let row = &data[i * 6..];
                let id1 = read_le_u16(row);
                let id2 = read_le_u16(&row[2..]);
                if usize::from(id1) >= vocab_len || usize::from(id2) >= vocab_len {
                    return Err("Compiled trigram CSR id out of bounds".into());
                }
                let k = (u32::from(id1) << 16) | u32::from(id2);
                if prev.is_some_and(|p| p >= k) {
                    return Err("Unsorted compiled trigram CSR bucket".into());
                }
                prev = Some(k);
            }
        }
        Ok(())
    }
}

/// Split mapped `words_short`: 2-char phrases in `4 B/row` (`words2`) and 3..=5-char phrases in `10 B/row` (`words35`).
#[derive(Debug)]
pub(crate) struct MappedWordsShort {
    vocab: Arc<LmVocab>,
    words2: MappedPairCsr<f64>,
    words35: Table,
    csr35: Table,
    scale35: QuantScale,
}

impl MappedWordsShort {
    pub fn new(
        vocab: Arc<LmVocab>,
        words2: MappedPairCsr<f64>,
        words35: Table,
        csr35: Table,
        scale35: QuantScale,
    ) -> Self {
        Self { vocab, words2, words35, csr35, scale35 }
    }

    #[inline]
    pub fn vocab(&self) -> &LmVocab {
        &self.vocab
    }

    #[inline]
    pub fn has_words35(&self) -> bool {
        self.words35.count > 0
    }

    #[inline]
    pub fn words2_range_by_id(&self, id0: u16) -> (u32, u32) {
        self.words2.csr_range_by_id(id0).unwrap_or((0, 0))
    }

    #[inline]
    pub fn lookup_w2_in_range(&self, lo: usize, hi: usize, id1: u16) -> Option<f64> {
        self.words2.lookup_in_range(lo, hi, id1)
    }

    pub fn for_each_words2(&self, f: impl FnMut(char, char, f64)) {
        self.words2.for_each_pair(f);
    }

    #[inline]
    pub fn words35_prefix_range(&self, id0: u16, prefix_lo: u64, prefix_hi: u64) -> (u32, u32) {
        if self.words35.count == 0 {
            return (0, 0);
        }
        let Some((row_lo, row_hi)) = csr_bounds(&self.csr35, id0, self.words35.count) else {
            return (0, 0);
        };
        let Some(rows) = self.words35.data().and_then(|d| d.as_chunks::<10>().0.get(row_lo..row_hi)) else {
            return (0, 0);
        };
        let lo_rel = rows.partition_point(|r| read_w35_key(r) < prefix_lo);
        if lo_rel >= rows.len() || read_w35_key(&rows[lo_rel]) > prefix_hi {
            return (0, 0);
        }
        let next = lo_rel + 1;
        if next >= rows.len() || read_w35_key(&rows[next]) > prefix_hi {
            return ((row_lo + lo_rel) as u32, (row_lo + next) as u32);
        }
        let hi_rel = next + 1 + rows[next + 1..].partition_point(|r| read_w35_key(r) <= prefix_hi);
        ((row_lo + lo_rel) as u32, (row_lo + hi_rel) as u32)
    }

    #[inline]
    pub fn lookup_w35_in_range(&self, lo: usize, hi: usize, target: u64) -> Option<f64> {
        let rows = self.words35.data()?.as_chunks::<10>().0.get(lo..hi)?;
        let idx = rows.partition_point(|r| read_w35_key(r) < target);
        rows.get(idx)
            .filter(|r| read_w35_key(*r) == target)
            .map(|r| self.scale35.decode(u16::from_le_bytes([r[8], r[9]])))
    }

    /// Direct suffix word-cohesion lookup across lengths `2..=5` resolving each vocab ID at most once.
    #[inline]
    pub fn best_suffix_cohesion(&self, zh_tail: &[char], tlen: usize, ch: char) -> (f64, u8) {
        if tlen == 0 || self.vocab.len() == 0 {
            return (0.0, 0);
        }
        let Some(cp_id) = self.vocab.id(ch) else {
            return (0.0, 0);
        };
        let Some(v0) = self.vocab.id(zh_tail[tlen - 1]) else {
            return (0.0, 0);
        };
        let mut best_w = 0.0_f64;
        let mut best_w_len = 0_u8;
        if let Some(b) = self.words2.get_by_ids(v0, cp_id) {
            if b > best_w || (b == best_w && 2 > best_w_len) {
                best_w = b;
                best_w_len = 2;
            }
        }
        if tlen < 2 || self.words35.count == 0 {
            return (best_w, best_w_len);
        }
        let Some(v1) = self.vocab.id(zh_tail[tlen - 2]) else {
            return (best_w, best_w_len);
        };
        if let Some((lo, hi)) = csr_bounds(&self.csr35, v1, self.words35.count) {
            let t3 = (u64::from(v0) << 48) | (u64::from(cp_id) << 32) | 0x0000_0000_FFFF_FFFF;
            if let Some(b) = self.lookup_w35_in_range(lo, hi, t3) {
                if b > best_w || (b == best_w && 3 > best_w_len) {
                    best_w = b;
                    best_w_len = 3;
                }
            }
        }
        if tlen < 3 {
            return (best_w, best_w_len);
        }
        let Some(v2) = self.vocab.id(zh_tail[tlen - 3]) else {
            return (best_w, best_w_len);
        };
        if let Some((lo, hi)) = csr_bounds(&self.csr35, v2, self.words35.count) {
            let t4 = (u64::from(v1) << 48)
                | (u64::from(v0) << 32)
                | (u64::from(cp_id) << 16)
                | 0x0000_0000_0000_FFFF;
            if let Some(b) = self.lookup_w35_in_range(lo, hi, t4) {
                if b > best_w || (b == best_w && 4 > best_w_len) {
                    best_w = b;
                    best_w_len = 4;
                }
            }
        }
        if tlen < 4 {
            return (best_w, best_w_len);
        }
        let Some(v3) = self.vocab.id(zh_tail[tlen - 4]) else {
            return (best_w, best_w_len);
        };
        if let Some((lo, hi)) = csr_bounds(&self.csr35, v3, self.words35.count) {
            let t5 = (u64::from(v2) << 48)
                | (u64::from(v1) << 32)
                | (u64::from(v0) << 16)
                | u64::from(cp_id);
            if let Some(b) = self.lookup_w35_in_range(lo, hi, t5) {
                if b > best_w || (b == best_w && 5 > best_w_len) {
                    best_w = b;
                    best_w_len = 5;
                }
            }
        }
        (best_w, best_w_len)
    }

    /// Direct 3-gram suffix word bonus `(best_word_bonus, raw_best_w_matched)` resolving each vocab ID at most once.
    #[inline]
    pub fn best_suffix_word_bonus_3g(
        &self,
        zh_tail: &[char],
        tlen: usize,
        ch: char,
        matched_order: u8,
    ) -> (f64, f64) {
        if tlen == 0 || self.vocab.len() == 0 {
            return (0.0, 0.0);
        }
        let Some(cp_id) = self.vocab.id(ch) else {
            return (0.0, 0.0);
        };
        let Some(v0) = self.vocab.id(zh_tail[tlen - 1]) else {
            return (0.0, 0.0);
        };
        let (mut best_word_bonus, mut raw_best_w_matched) = (0.0_f64, 0.0_f64);
        if let Some(raw_bonus) = self.words2.get_by_ids(v0, cp_id) {
            let bonus = if matched_order >= 2 && raw_bonus < 1.6 {
                raw_bonus * 0.75
            } else {
                raw_bonus
            };
            if bonus > best_word_bonus {
                best_word_bonus = bonus;
                raw_best_w_matched = raw_bonus;
            }
        }
        if tlen < 2 || self.words35.count == 0 {
            return (best_word_bonus, raw_best_w_matched);
        }
        let Some(v1) = self.vocab.id(zh_tail[tlen - 2]) else {
            return (best_word_bonus, raw_best_w_matched);
        };
        if let Some((lo, hi)) = csr_bounds(&self.csr35, v1, self.words35.count) {
            let t3 = (u64::from(v0) << 48) | (u64::from(cp_id) << 32) | 0x0000_0000_FFFF_FFFF;
            if let Some(raw_bonus) = self.lookup_w35_in_range(lo, hi, t3) {
                if raw_bonus > best_word_bonus {
                    best_word_bonus = raw_bonus;
                    raw_best_w_matched = raw_bonus;
                }
            }
        }
        if tlen < 3 {
            return (best_word_bonus, raw_best_w_matched);
        }
        let Some(v2) = self.vocab.id(zh_tail[tlen - 3]) else {
            return (best_word_bonus, raw_best_w_matched);
        };
        if let Some((lo, hi)) = csr_bounds(&self.csr35, v2, self.words35.count) {
            let t4 = (u64::from(v1) << 48)
                | (u64::from(v0) << 32)
                | (u64::from(cp_id) << 16)
                | 0x0000_0000_0000_FFFF;
            if let Some(raw_bonus) = self.lookup_w35_in_range(lo, hi, t4) {
                if raw_bonus > best_word_bonus {
                    best_word_bonus = raw_bonus;
                    raw_best_w_matched = raw_bonus;
                }
            }
        }
        if tlen < 4 {
            return (best_word_bonus, raw_best_w_matched);
        }
        let Some(v3) = self.vocab.id(zh_tail[tlen - 4]) else {
            return (best_word_bonus, raw_best_w_matched);
        };
        if let Some((lo, hi)) = csr_bounds(&self.csr35, v3, self.words35.count) {
            let t5 = (u64::from(v2) << 48)
                | (u64::from(v1) << 32)
                | (u64::from(v0) << 16)
                | u64::from(cp_id);
            if let Some(raw_bonus) = self.lookup_w35_in_range(lo, hi, t5) {
                if raw_bonus > best_word_bonus {
                    best_word_bonus = raw_bonus;
                    raw_best_w_matched = raw_bonus;
                }
            }
        }
        (best_word_bonus, raw_best_w_matched)
    }
}

impl MappedStore<[char; 5], f64> for MappedWordsShort {
    #[inline]
    fn get(&self, key: &[char; 5]) -> Option<f64> {
        if key[0] == '\0' || key[1] == '\0' {
            return None;
        }
        if key[2] == '\0' {
            if key[3] != '\0' || key[4] != '\0' {
                return None;
            }
            return self.words2.get(&(key[0], key[1]));
        }
        if self.words35.count == 0 {
            return None;
        }
        let id0 = self.vocab.id(key[0])?;
        let id1 = self.vocab.id(key[1])?;
        let id2 = self.vocab.id(key[2])?;
        let id3 = if key[3] == '\0' {
            if key[4] != '\0' { return None; }
            u16::MAX
        } else {
            self.vocab.id(key[3])?
        };
        let id4 = if key[4] == '\0' { u16::MAX } else { self.vocab.id(key[4])? };
        let target = (u64::from(id1) << 48)
            | (u64::from(id2) << 32)
            | (u64::from(id3) << 16)
            | u64::from(id4);
        let (lo, hi) = csr_bounds(&self.csr35, id0, self.words35.count)?;
        self.lookup_w35_in_range(lo, hi, target)
    }
    fn len(&self) -> usize { self.words2.len() + self.words35.count }
    fn items(&self) -> Vec<([char; 5], f64)> {
        let mut out = Vec::with_capacity(self.len());
        for ((c0, c1), w) in self.words2.items() {
            out.push(([c0, c1, '\0', '\0', '\0'], w));
        }
        let Some(data) = self.words35.data() else { return out; };
        for id0 in 0..self.vocab.len() {
            let Some((lo, hi)) = csr_bounds(&self.csr35, id0 as u16, self.words35.count) else { continue; };
            let Some(c0) = self.vocab.char_at(id0 as u16) else { continue; };
            for i in lo..hi {
                let row = &data[i * 10..];
                let (id1, id2, id3, id4) = (
                    read_le_u16(row),
                    read_le_u16(&row[2..]),
                    read_le_u16(&row[4..]),
                    read_le_u16(&row[6..]),
                );
                let Some(c1) = self.vocab.char_at(id1) else { continue; };
                let Some(c2) = self.vocab.char_at(id2) else { continue; };
                let c3 = if id3 == u16::MAX { '\0' } else { let Some(c) = self.vocab.char_at(id3) else { continue; }; c };
                let c4 = if id4 == u16::MAX { '\0' } else { let Some(c) = self.vocab.char_at(id4) else { continue; }; c };
                out.push(([c0, c1, c2, c3, c4], self.scale35.decode(read_le_u16(&row[8..]))));
            }
        }
        out
    }
    fn validate(&self) -> Result<(), String> {
        self.words2.validate()?;
        let data = self.words35.data().ok_or("Truncated words35 CSR table")?;
        let vocab_len = self.vocab.len();
        for id0 in 0..vocab_len {
            let Some((lo, hi)) = csr_bounds(&self.csr35, id0 as u16, self.words35.count) else { continue; };
            let mut prev: Option<u64> = None;
            for i in lo..hi {
                let row = &data[i * 10..];
                let (id1, id2, id3, id4) = (
                    read_le_u16(row),
                    read_le_u16(&row[2..]),
                    read_le_u16(&row[4..]),
                    read_le_u16(&row[6..]),
                );
                if usize::from(id1) >= vocab_len
                    || usize::from(id2) >= vocab_len
                    || (id3 != u16::MAX && usize::from(id3) >= vocab_len)
                    || (id4 != u16::MAX && (id3 == u16::MAX || usize::from(id4) >= vocab_len))
                {
                    return Err("Compiled words35 CSR id out of bounds".into());
                }
                let k = (u64::from(id1) << 48)
                    | (u64::from(id2) << 32)
                    | (u64::from(id3) << 16)
                    | u64::from(id4);
                if prev.is_some_and(|p| p >= k) {
                    return Err("Unsorted compiled words35 CSR bucket".into());
                }
                prev = Some(k);
            }
        }
        Ok(())
    }
}

/// Mutable constructors retain their hash maps; mapped lookups decode a single value.
/// Legacy map-reference accessors materialize only when explicitly requested.
#[derive(Debug)]
pub(crate) struct FrozenMap<K, V, M> {
    pub(crate) owned: OnceLock<HashMap<K, V>>,
    mapped: Option<M>,
}

impl<K: Eq + Hash, V: Copy, M: MappedStore<K, V>> FrozenMap<K, V, M> {
    pub fn mapped(store: M) -> Self { Self { owned: OnceLock::new(), mapped: Some(store) } }
    #[inline]
    pub fn mapped_ref(&self) -> Option<&M> {
        if self.owned.get().is_some() {
            None
        } else {
            self.mapped.as_ref()
        }
    }
    #[inline]
    pub fn lookup(&self, key: &K) -> Option<V> {
        if let Some(m) = self.owned.get() { return m.get(key).copied(); }
        self.mapped.as_ref()?.get(key)
    }
    pub fn validate(&self) -> Result<(), String> {
        self.mapped.as_ref().map_or(Ok(()), M::validate)
    }
    pub fn len(&self) -> usize {
        self.owned.get().map_or_else(|| self.mapped.as_ref().map_or(0, M::len), HashMap::len)
    }
    #[inline]
    pub fn contains_key(&self, key: &K) -> bool { self.lookup(key).is_some() }
    pub fn items(&self) -> Vec<(K, V)> where K: Clone {
        if let Some(m) = self.owned.get() { return m.iter().map(|(k, v)| (k.clone(), *v)).collect(); }
        self.mapped.as_ref().map_or_else(Vec::new, M::items)
    }
}

impl<K, V, M> From<HashMap<K, V>> for FrozenMap<K, V, M> {
    fn from(m: HashMap<K, V>) -> Self { Self { owned: OnceLock::from(m), mapped: None } }
}

impl<K: Eq + Hash, V: Copy, M: MappedStore<K, V>> Deref for FrozenMap<K, V, M> {
    type Target = HashMap<K, V>;
    fn deref(&self) -> &Self::Target {
        self.owned.get_or_init(|| {
            self.mapped.as_ref().map_or_else(HashMap::new, |m| m.items().into_iter().collect())
        })
    }
}

impl<K: Eq + Hash, V: Copy, M: MappedStore<K, V>> DerefMut for FrozenMap<K, V, M> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        let _ = <Self as Deref>::deref(self);
        self.mapped = None;
        self.owned.get_mut().unwrap()
    }
}

impl<'a, K: Eq + Hash, V: Copy, M: MappedStore<K, V>> IntoIterator for &'a FrozenMap<K, V, M> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::collections::hash_map::Iter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter { self.deref().iter() }
}

struct Writer { data: Vec<u8>, sections: Vec<(usize, usize, usize)> }
impl Writer {
    fn table<T: Fixed>(&mut self, items: impl IntoIterator<Item = T>) {
        let start = self.data.len();
        for v in items { v.write(&mut self.data); }
        self.sections.push((start, (self.data.len() - start) / T::SIZE, T::SIZE));
    }
}

fn build_csr(vocab_len: usize, sorted_c0: &[u16]) -> Vec<u32> {
    let mut starts = Vec::with_capacity(vocab_len + 1);
    let mut row = 0usize;
    for id in 0..=vocab_len {
        while row < sorted_c0.len() && usize::from(sorted_c0[row]) < id {
            row += 1;
        }
        starts.push(row as u32);
    }
    starts
}

const CORE_SOURCE_FILES: [&str; 4] = ["", "en_lexicon.tsv", "zh_lm.tsv", "tigress_ci.dict.yaml"];
const COMPANION_FILES: [&str; 3] = ["tiger_roots.tsv", "pinyin_lookup.tsv", "quick_symbols.tsv"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheCompanionStatus {
    UseEmbedded,
    DiskOverride,
}

fn active_core_files(data_dir: &Path) -> [&'static str; 4] {
    let active_dict = if data_dir.join("tigress.dict.yaml").is_file() { "tigress.dict.yaml" } else { "tiger.dict.yaml" };
    [active_dict, CORE_SOURCE_FILES[1], CORE_SOURCE_FILES[2], CORE_SOURCE_FILES[3]]
}

fn hash_file_sizes(data_dir: &Path, names: &[&str]) -> u64 {
    let mut bytes = Vec::with_capacity(128);
    for &name in names {
        bytes.extend_from_slice(name.as_bytes());
        if let Ok(meta) = fs::metadata(data_dir.join(name)) {
            bytes.push(1);
            meta.len().write(&mut bytes);
        } else {
            bytes.push(0);
        }
    }
    fnv1a64(&bytes)
}

pub fn source_fingerprint(data_dir: &Path) -> u64 {
    let files = active_core_files(data_dir);
    hash_file_sizes(data_dir, &files)
}

fn companion_file_hashes(data_dir: &Path) -> [u64; 3] {
    [
        CompanionAssets::file_content_hash(&data_dir.join(COMPANION_FILES[0])).unwrap_or(0),
        CompanionAssets::file_content_hash(&data_dir.join(COMPANION_FILES[1])).unwrap_or(0),
        CompanionAssets::file_content_hash(&data_dir.join(COMPANION_FILES[2])).unwrap_or(0),
    ]
}

fn companion_fingerprint_from_hashes(hashes: [u64; 3]) -> u64 {
    let mut bytes = Vec::with_capacity(64);
    for (&name, h) in COMPANION_FILES.iter().zip(hashes) {
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(u8::from(h != 0));
        h.write(&mut bytes);
    }
    fnv1a64(&bytes).max(1)
}

fn companion_fingerprint(data_dir: &Path) -> u64 {
    companion_fingerprint_from_hashes(companion_file_hashes(data_dir))
}

fn files_not_newer_than(data_dir: &Path, names: &[&str], compiled_path: &Path) -> bool {
    let Ok(compiled_mtime) = fs::metadata(compiled_path).and_then(|m| m.modified()) else {
        return false;
    };
    for &name in names {
        if let Ok(src_mtime) = fs::metadata(data_dir.join(name)).and_then(|m| m.modified()) {
            if src_mtime > compiled_mtime {
                return false;
            }
        }
    }
    true
}

pub(crate) fn is_compiled_cache_fresh(data_dir: &Path, compiled_path: &Path) -> bool {
    let files = active_core_files(data_dir);
    files_not_newer_than(data_dir, &files, compiled_path)
}

pub fn write_compiled(path: &Path, dict: &TigerDict, lexicon: &EnglishLexicon, lm: &ZhLm) -> Result<CompiledStats, String> {
    write_compiled_for_dir(path, dict, lexicon, lm, path.parent().unwrap_or(Path::new(".")))
}

pub(crate) fn write_compiled_for_dir(path: &Path, dict: &TigerDict, lexicon: &EnglishLexicon, lm: &ZhLm, source_dir: &Path) -> Result<CompiledStats, String> {
    write_compiled_for_dir_with_companion(path, dict, lexicon, lm, source_dir, None)
}

pub(crate) fn write_compiled_for_dir_with_companion(
    path: &Path,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    source_dir: &Path,
    passthrough_companion: Option<&CompanionAssets>,
) -> Result<CompiledStats, String> {
    let mut w = Writer { data: vec![0; HEADER_SIZE], sections: Vec::new() };
    dict.encode_tables(&mut w.data, &mut w.sections)?;
    lexicon.encode_tables(&mut w.data, &mut w.sections)?;

    // Gather ZhLm rows via `.items()` so mapped tables do not materialize `owned` HashMaps.
    let char_meta_items = lm.char_meta.items();
    let bigram_items = lm.bigrams.items();
    let trigram_items = lm.trigrams.items();
    let words_items = lm.words_short.items();
    let x_left_items = lm.x_left.items();
    let x_right_items = lm.x_right.items();
    let pair_items = lm.pair_cohesion.items();
    let max_pair_items = lm.max_pair_cohesion_first.items();

    let mut vocab: Vec<char> = Vec::with_capacity(char_meta_items.len() + 64);
    for &(c, _) in &char_meta_items { vocab.push(c); }
    for &((c0, c1), _) in &bigram_items { vocab.push(c0); vocab.push(c1); }
    for &((c0, c1, c2), _) in &trigram_items { vocab.push(c0); vocab.push(c1); vocab.push(c2); }
    for &(key, _) in &words_items {
        for c in key {
            if c != '\0' { vocab.push(c); }
        }
    }
    for &(c, _) in &x_left_items { vocab.push(c); }
    for &(c, _) in &x_right_items { vocab.push(c); }
    for &((c0, c1), _) in &pair_items { vocab.push(c0); vocab.push(c1); }
    for &(c, _) in &max_pair_items { vocab.push(c); }
    vocab.sort_unstable();
    vocab.dedup();
    if vocab.len() > MAX_LM_VOCAB {
        return Err(format!("ZhLm unique character count {} exceeds v4 u16 vocab limit ({MAX_LM_VOCAB})", vocab.len()));
    }
    let char_to_id: HashMap<char, u16> = vocab.iter().enumerate().map(|(i, &c)| (c, i as u16)).collect();

    // Section 7: lm.vocab (stride 3)
    w.table(vocab.iter().copied().map(Cp24));

    // Fit per-table affine u16 quantization scales.
    let scale_cm_true = QuantScale::fit(char_meta_items.iter().map(|(_, m)| m.ln_true_u), CHAR_META_SENTINEL_Q_MAX)?;
    let scale_cm_kn = QuantScale::fit(char_meta_items.iter().map(|(_, m)| m.ln_kn_u), u16::MAX)?;
    let scale_cm_bow1 = QuantScale::fit(char_meta_items.iter().map(|(_, m)| m.ln_bow1), u16::MAX)?;
    let scale_cm_bos = QuantScale::fit(char_meta_items.iter().map(|(_, m)| m.ln_bos_bi), u16::MAX)?;
    let scale_cm_eos = QuantScale::fit(char_meta_items.iter().map(|(_, m)| m.ln_eos), u16::MAX)?;
    let scale_bi = QuantScale::fit(bigram_items.iter().map(|&(_, v)| v), u16::MAX)?;
    let scale_tri = QuantScale::fit(trigram_items.iter().map(|&(_, v)| v), u16::MAX)?;

    let mut words2_rows: Vec<(u16, u16, f64)> = Vec::new();
    let mut words35_rows: Vec<(u16, [u16; 4], f64)> = Vec::new();
    for (key, w_val) in words_items {
        if key[0] == '\0' || key[1] == '\0' { continue; }
        let id0 = char_to_id[&key[0]];
        let id1 = char_to_id[&key[1]];
        if key[2] == '\0' {
            words2_rows.push((id0, id1, w_val));
        } else {
            let id2 = char_to_id[&key[2]];
            let id3 = if key[3] == '\0' { u16::MAX } else { char_to_id[&key[3]] };
            let id4 = if key[4] == '\0' { u16::MAX } else { char_to_id[&key[4]] };
            words35_rows.push((id0, [id1, id2, id3, id4], w_val));
        }
    }
    let scale_w2 = QuantScale::fit(words2_rows.iter().map(|&(_, _, v)| v), u16::MAX)?;
    let scale_w35 = QuantScale::fit(words35_rows.iter().map(|&(_, _, v)| v), u16::MAX)?;
    let scale_xl = QuantScale::fit(x_left_items.iter().map(|&(_, v)| v), u16::MAX)?;
    let scale_xr = QuantScale::fit(x_right_items.iter().map(|&(_, v)| v), u16::MAX)?;
    let scale_pc = QuantScale::fit(pair_items.iter().map(|&(_, v)| f64::from(v)), u16::MAX)?;
    let scale_mpc = QuantScale::fit(max_pair_items.iter().map(|&(_, v)| f64::from(v)), u16::MAX)?;

    let scales: [QuantScale; QUANT_COUNT] = [
        scale_cm_true, scale_cm_kn, scale_cm_bow1, scale_cm_bos, scale_cm_eos,
        scale_bi, scale_tri, scale_w2, scale_w35, scale_xl, scale_xr, scale_pc, scale_mpc,
    ];

    // Section 8: lm.char_meta (dense vocab-indexed, stride 10; 0 rows if empty)
    let char_meta_present = char_meta_items.len();
    if char_meta_present == 0 {
        w.sections.push((w.data.len(), 0, 10));
    } else {
        let mut dense = vec![[u16::MAX, 0, 0, 0, 0]; vocab.len()];
        for (ch, m) in char_meta_items {
            let id = usize::from(char_to_id[&ch]);
            dense[id] = [
                scale_cm_true.encode(m.ln_true_u, CHAR_META_SENTINEL_Q_MAX),
                scale_cm_kn.encode(m.ln_kn_u, u16::MAX),
                scale_cm_bow1.encode(m.ln_bow1, u16::MAX),
                scale_cm_bos.encode(m.ln_bos_bi, u16::MAX),
                scale_cm_eos.encode(m.ln_eos, u16::MAX),
            ];
        }
        let start = w.data.len();
        for row in dense {
            for q in row { q.write(&mut w.data); }
        }
        w.sections.push((start, vocab.len(), 10));
    }

    // Section 9: lm.bigrams (CSR-partitioned, stride 4)
    let mut bi_rows: Vec<(u16, u16, u16)> = bigram_items
        .into_iter()
        .map(|((c0, c1), v)| (char_to_id[&c0], char_to_id[&c1], scale_bi.encode(v, u16::MAX)))
        .collect();
    bi_rows.sort_unstable_by_key(|&(id0, id1, _)| (id0, id1));
    let csr_bi = build_csr(vocab.len(), &bi_rows.iter().map(|&(id0, _, _)| id0).collect::<Vec<_>>());
    w.table(bi_rows.into_iter().map(|(_, id1, q)| (id1, q)));

    // Section 10: lm.trigrams (CSR-partitioned, stride 6)
    let mut tri_rows: Vec<(u16, u16, u16, u16)> = trigram_items
        .into_iter()
        .map(|((c0, c1, c2), v)| (char_to_id[&c0], char_to_id[&c1], char_to_id[&c2], scale_tri.encode(v, u16::MAX)))
        .collect();
    tri_rows.sort_unstable_by_key(|&(id0, id1, id2, _)| (id0, id1, id2));
    let csr_tri = build_csr(vocab.len(), &tri_rows.iter().map(|&(id0, _, _, _)| id0).collect::<Vec<_>>());
    w.table(tri_rows.into_iter().map(|(_, id1, id2, q)| (id1, id2, q)));

    // Section 11: lm.words2 (CSR-partitioned, stride 4)
    words2_rows.sort_unstable_by_key(|&(id0, id1, _)| (id0, id1));
    let csr_w2 = build_csr(vocab.len(), &words2_rows.iter().map(|&(id0, _, _)| id0).collect::<Vec<_>>());
    w.table(words2_rows.into_iter().map(|(_, id1, v)| (id1, scale_w2.encode(v, u16::MAX))));

    // Section 12: lm.words35 (CSR-partitioned, stride 10)
    words35_rows.sort_unstable_by_key(|&(id0, rest, _)| (id0, rest));
    let csr_w35 = build_csr(vocab.len(), &words35_rows.iter().map(|&(id0, _, _)| id0).collect::<Vec<_>>());
    let w35_start = w.data.len();
    for &(_, rest, v) in &words35_rows {
        for id in rest { id.write(&mut w.data); }
        scale_w35.encode(v, u16::MAX).write(&mut w.data);
    }
    w.sections.push((w35_start, words35_rows.len(), 10));

    // Section 13: lm.x_left (stride 4)
    let mut xl_rows: Vec<(u16, u16)> = x_left_items
        .into_iter()
        .map(|(c, v)| (char_to_id[&c], scale_xl.encode(v, u16::MAX)))
        .collect();
    xl_rows.sort_unstable_by_key(|&(id, _)| id);
    w.table(xl_rows);

    // Section 14: lm.x_right (stride 4)
    let mut xr_rows: Vec<(u16, u16)> = x_right_items
        .into_iter()
        .map(|(c, v)| (char_to_id[&c], scale_xr.encode(v, u16::MAX)))
        .collect();
    xr_rows.sort_unstable_by_key(|&(id, _)| id);
    w.table(xr_rows);

    // Section 15: lm.pair_cohesion (CSR-partitioned, stride 4)
    let mut pc_rows: Vec<(u16, u16, u16)> = pair_items
        .into_iter()
        .map(|((c0, c1), v)| (char_to_id[&c0], char_to_id[&c1], scale_pc.encode(f64::from(v), u16::MAX)))
        .collect();
    pc_rows.sort_unstable_by_key(|&(id0, id1, _)| (id0, id1));
    let csr_pc = build_csr(vocab.len(), &pc_rows.iter().map(|&(id0, _, _)| id0).collect::<Vec<_>>());
    w.table(pc_rows.into_iter().map(|(_, id1, q)| (id1, q)));

    // Section 16: lm.max_pair_cohesion_first (stride 4)
    let mut mpc_rows: Vec<(u16, u16)> = max_pair_items
        .into_iter()
        .map(|(c, v)| (char_to_id[&c], scale_mpc.encode(f64::from(v), u16::MAX)))
        .collect();
    mpc_rows.sort_unstable_by_key(|&(id, _)| id);
    w.table(mpc_rows);

    // Sections 17..18: lm.compound2.dir (stride 12) + entries (stride 14)
    let (directory, entries) = lm.compound2_tables(dict);
    w.table(directory);
    w.table(entries);

    // Sections 19..23: 5 dense vocab CSR directories (length vocab.len() + 1, stride 4)
    w.table(csr_bi);
    w.table(csr_tri);
    w.table(csr_w2);
    w.table(csr_w35);
    w.table(csr_pc);

    // Section 24: embedded zero-copy TGRCMP01 companion tables (roots, pinyin_lookup, quick_symbols)
    let has_any_comp = COMPANION_FILES.iter().any(|name| source_dir.join(name).is_file());
    let (comp_blob, pinyin_count, quick_symbol_count, comp_fp) = if has_any_comp {
        let read_file = |name: &str| -> (String, u64) {
            let p = source_dir.join(name);
            match fs::read(&p) {
                Ok(raw) => {
                    let h = CompanionAssets::content_hash(&raw);
                    let text = String::from_utf8(raw)
                        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                    (text, h)
                }
                Err(_) => (String::new(), 0),
            }
        };
        let (roots_tsv, h_roots) = read_file("tiger_roots.tsv");
        let (pinyin_tsv, h_pinyin) = read_file("pinyin_lookup.tsv");
        let (symbols_tsv, h_symbols) = read_file("quick_symbols.tsv");
        let source_hashes = [h_roots, h_pinyin, h_symbols];
        let (blob, py_cnt, sym_cnt) = CompanionAssets::encode_from_strs_with_hashes(
            &roots_tsv,
            &symbols_tsv,
            &pinyin_tsv,
            source_hashes,
        )?;
        (blob, py_cnt, sym_cnt, companion_fingerprint_from_hashes(source_hashes))
    } else if let Some((bytes, comp)) = passthrough_companion.and_then(|c| c.compiled_bytes().map(|b| (b, c))) {
        let source_hashes = comp.embedded_source_hashes().unwrap_or([0; 3]);
        (
            bytes.to_vec(),
            comp.pinyin_entry_count(),
            comp.quick_symbol_count(),
            companion_fingerprint_from_hashes(source_hashes),
        )
    } else {
        (
            Vec::new(),
            0usize,
            CompanionAssets::empty().quick_symbol_count(),
            companion_fingerprint_from_hashes([0; 3]),
        )
    };
    let comp_start = w.data.len();
    w.data.extend_from_slice(&comp_blob);
    w.sections.push((comp_start, comp_blob.len(), 1));

    assert_eq!(w.sections.len(), TABLE_COUNT);
    w.data[..8].copy_from_slice(MAGIC); put(&mut w.data, 8, VERSION);
    let payload_len = (w.data.len() - HEADER_SIZE) as u64;
    let checksum = fnv1a64(&w.data[HEADER_SIZE..]);
    put(&mut w.data, 12, payload_len); put(&mut w.data, 20, checksum);
    put(&mut w.data, 28, source_fingerprint(source_dir)); put(&mut w.data, 36, dict.total_char_weight);
    put(&mut w.data, 44, dict.char_count as u64); put(&mut w.data, 52, dict.code_entries as u64);
    put(&mut w.data, 60, lm.phrase_count as u64); w.data[68] = u8::from(lm.has_kn_meta());
    put(&mut w.data, 72, pinyin_count as u64); put(&mut w.data, 80, quick_symbol_count as u64);
    put(&mut w.data, 88, comp_fp);
    put(&mut w.data, 96, char_meta_present as u32);
    for (i, &(offset, count, stride)) in w.sections.iter().enumerate() {
        let pos = 128 + i * 16;
        put(&mut w.data, pos, offset as u64); put(&mut w.data, pos + 8, count as u32); put(&mut w.data, pos + 12, stride as u32);
    }
    for (i, &scale) in scales.iter().enumerate() {
        put(&mut w.data, QUANT_OFFSET + i * 16, scale);
    }
    if let Some(parent) = path.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
    // Open exclusively before arming cleanup so an AlreadyExists error never unlinks another writer's temp file.
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = path.with_extension(format!(
        "tigerdict.{}.{stamp}.{}.tmp",
        std::process::id(),
        NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    ));
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(|e| e.to_string())?;
    let result = (|| {
        use std::io::Write;
        file.write_all(&w.data).map_err(|e| e.to_string())?;
        file.sync_data().map_err(|e| e.to_string())?;
        drop(file);
        fs::rename(&tmp, path).map_err(|e| e.to_string())
    })();
    if result.is_err() { let _ = fs::remove_file(&tmp); }
    result?;
    Ok(CompiledStats { file_bytes: w.data.len(), tiger_chars: dict.char_count, en_words: lexicon.word_count(), zh_bigrams: lm.bigram_count, zh_trigrams: lm.trigram_count, zh_phrases: lm.phrase_count })
}

static NEXT_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn put<T: Fixed>(out: &mut [u8], offset: usize, value: T) {
    let mut b = Vec::with_capacity(T::SIZE); value.write(&mut b); out[offset..offset + T::SIZE].copy_from_slice(&b);
}

fn header(bytes: &[u8], checksum: bool) -> Result<(), String> {
    if bytes.len() < HEADER_SIZE { return Err("Truncated TGRDCT01 header".into()); }
    if bytes.get(..8) != Some(MAGIC.as_slice()) { return Err("Invalid TGRDCT01 magic header".into()); }
    if u32::read(&bytes[8..]) != Some(VERSION) { return Err("Unsupported TGRDCT01 version".into()); }
    if u64::read(&bytes[12..]).and_then(|n| usize::try_from(n).ok()).and_then(|n| n.checked_add(HEADER_SIZE)) != Some(bytes.len()) { return Err("TGRDCT01 length mismatch".into()); }
    if checksum && u64::read(&bytes[20..]) != Some(fnv1a64(&bytes[HEADER_SIZE..])) { return Err("TGRDCT01 FNV-1a checksum mismatch".into()); }
    Ok(())
}

pub fn verify_compiled_checksum(path: &Path) -> Result<(), String> { header(MmapBytes::open_mmap(path)?.as_slice(), true) }

#[cfg(test)]
pub(crate) fn cache_metadata(path: &Path, fingerprint: u64) -> Option<(usize, usize)> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut h = [0; HEADER_SIZE]; file.read_exact(&mut h).ok()?;
    if &h[..8] != MAGIC || u32::read(&h[8..])? != VERSION || u64::read(&h[28..])? != fingerprint { return None; }
    Some((usize::try_from(u64::read(&h[72..])?).ok()?, usize::try_from(u64::read(&h[80..])?).ok()?))
}

pub(crate) fn inspect_compiled_cache(path: &Path, data_dir: &Path, has_yaml_sources: bool) -> Option<CacheCompanionStatus> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut h = [0; HEADER_SIZE]; file.read_exact(&mut h).ok()?;
    if &h[..8] != MAGIC || u32::read(&h[8..])? != VERSION { return None; }
    if has_yaml_sources
        && (u64::read(&h[28..])? != source_fingerprint(data_dir) || !is_compiled_cache_fresh(data_dir, path))
    {
        return None;
    }
    let any_disk_tsv = COMPANION_FILES.iter().any(|name| data_dir.join(name).is_file());
    if !any_disk_tsv {
        return Some(CacheCompanionStatus::UseEmbedded);
    }
    let pinyin = usize::try_from(u64::read(&h[72..])?).ok()?;
    let stored_comp_fp = u64::read(&h[88..])?;
    let companion_matches = stored_comp_fp != 0
        && stored_comp_fp == companion_fingerprint(data_dir)
        && !(pinyin == 0 && data_dir.join("pinyin_lookup.tsv").is_file());
    Some(if companion_matches {
        CacheCompanionStatus::UseEmbedded
    } else {
        CacheCompanionStatus::DiskOverride
    })
}

pub fn load_compiled(path: &Path) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    let (dict, lexicon, lm, _) = load_backing(Arc::new(MmapBytes::open_mmap(path)?), false)?;
    Ok((dict, lexicon, lm))
}

pub(crate) fn load_compiled_with_companion(
    path: &Path,
) -> Result<(TigerDict, EnglishLexicon, ZhLm, Option<CompanionAssets>), String> {
    load_backing(Arc::new(MmapBytes::open_mmap(path)?), false)
}

pub fn load_compiled_from_bytes(bytes: &[u8]) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    let (dict, lexicon, lm, _) = load_compiled_from_bytes_with_companion(bytes)?;
    Ok((dict, lexicon, lm))
}

pub(crate) fn load_compiled_from_bytes_with_companion(
    bytes: &[u8],
) -> Result<(TigerDict, EnglishLexicon, ZhLm, Option<CompanionAssets>), String> {
    header(bytes, true)?;
    load_backing(Arc::new(MmapBytes::from_vec(bytes.to_vec())), true)
}

fn load_backing(
    bytes: Arc<MmapBytes>,
    validate: bool,
) -> Result<(TigerDict, EnglishLexicon, ZhLm, Option<CompanionAssets>), String> {
    header(&bytes, false)?;
    let strides: [usize; TABLE_COUNT] = [
        12, 6, 4, 4, 10,             // 0..5: dict (meta, codes, entries, chars, prefixes)
        15, 1,                       // 5..7: lexicon (entries, strings)
        3, 10, 4, 6, 4, 10,          // 7..13: lm (vocab, char_meta, bigrams, trigrams, words2, words35)
        4, 4, 4, 4,                  // 13..17: lm (x_left, x_right, pair_cohesion, max_pair_cohesion_first)
        12, 14,                      // 17..19: lm (compound2.dir, compound2.entries)
        4, 4, 4, 4, 4,               // 19..24: csr (bigrams, trigrams, words2, words35, pair_cohesion)
        1,                           // 24: embedded zero-copy TGRCMP01 companion blob
    ];
    let mut tables = Vec::with_capacity(TABLE_COUNT);
    let mut end = HEADER_SIZE;
    for (i, expected_stride) in strides.into_iter().enumerate() {
        let pos = 128 + i * 16;
        let offset = usize::try_from(u64::read(&bytes[pos..]).unwrap()).map_err(|e| e.to_string())?;
        let count = u32::read(&bytes[pos + 8..]).unwrap() as usize;
        let stride = u32::read(&bytes[pos + 12..]).unwrap() as usize;
        let next = count.checked_mul(stride).and_then(|n| offset.checked_add(n)).ok_or("TGRDCT01 table overflow")?;
        if stride != expected_stride || offset != end || next > bytes.len() {
            return Err("TGRDCT01 table exceeds remaining payload".into());
        }
        let key_bytes: u8 = match i {
            0 | 1 | 4 | 7 => 3,
            17 => 4,
            _ => 0,
        };
        // Only table 17 (compound2.dir) uses Table::find; dict.meta uses O(1) BMP index,
        // and dict.codes / dict.prefixes use 677-entry 2-letter prefix tables.
        let coarse = (count >= 1024 && i == 17).then(|| Arc::new(OnceLock::new()));
        tables.push(Table { bytes: Arc::clone(&bytes), offset, count, stride, key_bytes, coarse });
        end = next;
    }
    if end != bytes.len() { return Err("Unexpected trailing bytes in TGRDCT01".into()); }

    let mut scales = [QuantScale::ZERO; QUANT_COUNT];
    for (i, slot) in scales.iter_mut().enumerate() {
        let s = QuantScale::read(&bytes[QUANT_OFFSET + i * 16..]).ok_or("Invalid TGRDCT01 quant scale")?;
        if !s.is_valid() {
            return Err("Non-finite or negative TGRDCT01 quant scale".into());
        }
        *slot = s;
    }

    let vocab_count = tables[7].count;
    if vocab_count > MAX_LM_VOCAB {
        return Err("Compiled LM vocab exceeds 65534 entries".into());
    }
    for (csr_idx, src_section) in [9usize, 10, 11, 12, 15].into_iter().enumerate() {
        let csr = &tables[19 + csr_idx];
        let src = &tables[src_section];
        if csr.count != vocab_count + 1 {
            return Err("Invalid compiled LM CSR row directory".into());
        }
        if validate {
            let mut prev = 0u32;
            for r in 0..=vocab_count {
                let v = csr.read_u32(r).ok_or("Invalid compiled LM CSR entry")?;
                if (r == 0 && v != 0) || v < prev || (v as usize) > src.count {
                    return Err("Invalid compiled LM CSR monotonicity".into());
                }
                prev = v;
            }
            if prev as usize != src.count {
                return Err("Compiled LM CSR sentinel does not match table count".into());
            }
        }
    }

    let comp_table = tables.pop().unwrap();
    let embedded_companion = if comp_table.count > 0 {
        let shared: SharedBytes = bytes.clone();
        Some(CompanionAssets::from_compiled_slice(
            shared,
            comp_table.offset,
            comp_table.count,
            validate,
        )?)
    } else {
        None
    };

    let csrs = tables.split_off(19);
    let mut t = tables.into_iter();
    let dict = TigerDict::from_mapped(
        t.by_ref().take(5).collect(),
        f64::read(&bytes[36..]).unwrap(),
        u64::read(&bytes[44..]).unwrap() as usize,
        u64::read(&bytes[52..]).unwrap() as usize,
        validate,
    )?;
    let lexicon = EnglishLexicon::from_mapped(t.next().unwrap(), t.next().unwrap(), validate)?;
    let char_meta_present = u32::read(&bytes[96..]).unwrap() as usize;
    let lm = ZhLm::from_mapped(
        t.collect(),
        csrs,
        scales,
        char_meta_present,
        bytes[68] != 0,
        u64::read(&bytes[60..]).unwrap() as usize,
        validate,
    )?;
    Ok((dict, lexicon, lm, embedded_companion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::ContextToken;

    const SAMPLE_DICT_YAML: &str = concat!(
        "name: tigress\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
        "的\t10359470\tu\tun\n的\t256\tuni\n的\t256\tunid\n不\t3217018\tc\tcb\n不\t256\tcb\n",
        "层\t61523\tcb\n写\t109315\twf\n写\t256\twfa\n写\t256\twfaf\n代\t249263\tjp\n码\t19839\tmn\n",
    );
    const SAMPLE_EN_TSV: &str = "rust\trust\t-7.6\t1\ngithub\tGitHub\t-7.2\t1\nreview\treview\t-6.9\t1\n";
    const SAMPLE_LM_TSV: &str = concat!(
        "U\t的\t-3.2\nU\t写\t-7.3\nU\t代\t-6.8\nU\t码\t-7.8\nB\t代码\t-0.9\nT\t写代码\t-1.4\n",
        "W\t代码\t2.0\nW\t超级长词测试六字\t1.5\nX\tL\t写\t0.9\nX\tR\t的\t1.0\n",
    );
    const SAMPLE_LM_KN_TSV: &str = concat!(
        "U\t的\t-3.2\t-4.1\t-0.85\t-5.5\t-2.1\nU\t写\t-7.3\t-8.0\t-1.15\t-6.2\t-3.8\n",
        "U\t代\t-6.8\t-7.6\t-0.95\t-6.9\t-4.2\nU\t码\t-7.8\t-8.4\t-1.25\t-8.1\t-2.9\n",
        "B\t代码\t-0.9\nT\t写代码\t-1.4\nW\t代码\t2.0\nW\t超级长词测试六字\t1.5\nX\tL\t写\t0.9\nX\tR\t的\t1.0\n",
    );

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("tiger_compiled_{name}_{}.tigerdict", std::process::id()))
    }

    #[test]
    fn test_compiled_roundtrip_via_mmap() {
        let dict = TigerDict::from_yaml(SAMPLE_DICT_YAML).unwrap();
        let lexicon = EnglishLexicon::from_tsv(SAMPLE_EN_TSV);
        let lm = ZhLm::from_tsv(SAMPLE_LM_TSV);

        let path = temp_path("roundtrip");
        let stats = write_compiled(&path, &dict, &lexicon, &lm).unwrap();
        assert!(stats.file_bytes > HEADER_SIZE);
        assert_eq!(
            (stats.tiger_chars, stats.en_words, stats.zh_bigrams, stats.zh_trigrams, stats.zh_phrases),
            (dict.char_count, lexicon.word_count(), lm.bigram_count, lm.trigram_count, lm.phrase_count)
        );
        let (d2, l2, lm2) = load_compiled(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!((d2.char_count, d2.code_entries), (dict.char_count, dict.code_entries));
        assert_eq!(d2.lookup_char_info('的', true).unwrap().codes.len(), dict.lookup_char_info('的', true).unwrap().codes.len());
        assert_eq!(d2.optimal_sentence_code('不', false), dict.optimal_sentence_code('不', false));
        assert_eq!(d2.best_prefix_completion("w").map(|c| (c.ch, c.weight)), dict.best_prefix_completion("w").map(|c| (c.ch, c.weight)));
        assert!((d2.fallback_unigram_ln_prob('写') - dict.fallback_unigram_ln_prob('写')).abs() < 1e-12);

        assert_eq!(l2.word_count(), lexicon.word_count());
        assert_eq!(l2.exact("github").map(|e| e.surface.as_str()), Some("GitHub"));
        assert_eq!(l2.exact("rust").map(|e| e.surface.as_str()), Some("rust"));
        assert!(l2.has_prefix("gith"));

        assert!(!lm.has_kn_meta() && !lm2.has_kn_meta() && !lm2.has_fivegram());
        assert_eq!((lm2.bigram_count, lm2.trigram_count, lm2.phrase_count), (lm.bigram_count, lm.trigram_count, lm.phrase_count));
        let tail2 = ['写', '代', '\0', '\0'];
        let s1 = lm.score_zh_char('码', ContextToken::Zh('写'), ContextToken::Zh('代'), &tail2, 2, &dict);
        let s2 = lm2.score_zh_char('码', ContextToken::Zh('写'), ContextToken::Zh('代'), &tail2, 2, &d2);
        assert!((s1 - s2).abs() < 1e-3);
        assert!((lm.eos_ln_prob_3g('码', &dict) - lm2.eos_ln_prob_3g('码', &d2)).abs() < 1e-3);
        assert!((lm2.cross_left_bonus(ContextToken::Zh('写')) - lm.cross_left_bonus(ContextToken::Zh('写'))).abs() < 1e-3);
        assert!((lm2.cross_right_bonus(ContextToken::En, '的') - lm.cross_right_bonus(ContextToken::En, '的')).abs() < 1e-3);

        let lm_kn = ZhLm::from_tsv(SAMPLE_LM_KN_TSV);
        let kn_path = temp_path("roundtrip_kn");
        write_compiled(&kn_path, &dict, &lexicon, &lm_kn).unwrap();
        let (d_kn, _, lm_kn2) = load_compiled(&kn_path).unwrap();
        let _ = fs::remove_file(&kn_path);
        assert!(lm_kn.has_kn_meta() && lm_kn2.has_kn_meta());
        assert_eq!((lm_kn2.bigram_count, lm_kn2.trigram_count, lm_kn2.phrase_count), (lm_kn.bigram_count, lm_kn.trigram_count, lm_kn.phrase_count));
        for ch in ['的', '写', '代', '码', '不'] {
            let (m1, m2) = (lm_kn.char_lm_meta(ch, &dict), lm_kn2.char_lm_meta(ch, &d_kn));
            for (a, b) in [(m1.ln_true_u, m2.ln_true_u), (m1.ln_kn_u, m2.ln_kn_u), (m1.ln_bow1, m2.ln_bow1), (m1.ln_bos_bi, m2.ln_bos_bi), (m1.ln_eos, m2.ln_eos)] {
                assert!((a - b).abs() < 1e-3);
            }
            assert!((lm_kn.eos_ln_prob_3g(ch, &dict) - lm_kn2.eos_ln_prob_3g(ch, &d_kn)).abs() < 1e-3);
        }
        for (ch, p2, p1, tail, tlen) in [
            ('写', ContextToken::Bos, ContextToken::Bos, ['\0'; 4], 0u8),
            ('码', ContextToken::Zh('写'), ContextToken::Zh('代'), tail2, 2u8),
            ('码', ContextToken::Bos, ContextToken::Zh('代'), ['代', '\0', '\0', '\0'], 1u8),
            ('的', ContextToken::Bos, ContextToken::Zh('写'), ['写', '\0', '\0', '\0'], 1u8),
        ] {
            assert!((lm_kn.score_zh_char(ch, p2, p1, &tail, tlen, &dict) - lm_kn2.score_zh_char(ch, p2, p1, &tail, tlen, &d_kn)).abs() < 1e-3);
        }

        let mut cruise_yaml = String::from("...\n");
        for rank in 1..=3505usize {
            cruise_yaml.push_str(&format!("{}\t{}\txyzw\n", char::from_u32(0x4E00 + rank as u32).unwrap(), 50_000 - rank));
        }
        let cruise_dict = TigerDict::from_yaml(&cruise_yaml).unwrap();
        let cruise_path = temp_path("cruise_flag");
        write_compiled(&cruise_path, &cruise_dict, &lexicon, &lm).unwrap();
        let (cd2, _, _) = load_compiled(&cruise_path).unwrap();
        let _ = fs::remove_file(&cruise_path);

        let (ch_3500, ch_3501) = (char::from_u32(0x4E00 + 3500).unwrap(), char::from_u32(0x4E00 + 3501).unwrap());
        assert!(!cd2.active_entries("xy", false).find(|(_, e)| e.ch == ch_3500).unwrap().1.cruise_only_prefix);
        assert!(cd2.active_entries("xy", false).find(|(_, e)| e.ch == ch_3501).unwrap().1.cruise_only_prefix);
        assert_eq!(cd2.lookup_char_info(ch_3501, false).unwrap().codes.len(), 1);
        assert!(cd2.lookup_char_info(ch_3501, true).unwrap().codes.iter().any(|b| b.code == "xy"));
    }

    #[test]
    fn mapped_tables_stay_mapped_and_preserve_compound_bridges() {
        let dict = TigerDict::from_yaml("...\n甲\t100\taa\n乙\t90\taa\n丙\t80\taa\n丁\t100\tbb\n戊\t90\tbb\n己\t80\tbb\n𠀀\t50\tcccc\n").unwrap();
        let lexicon = EnglishLexicon::from_tsv(SAMPLE_EN_TSV);
        let mut lm = ZhLm::from_tsv("U\t𠀀\t-7.125\nB\t𠀀甲\t-2.25\nT\t𠀀甲乙\t-1.75\nW\t丙己\t2.0\nW\t𠀀甲乙\t1.25\n");
        lm.build_compound2_index(&dict);
        let path = temp_path("mapped_indexes");
        write_compiled(&path, &dict, &lexicon, &lm).unwrap();
        verify_compiled_checksum(&path).unwrap();
        let (d, _, mut mapped) = load_compiled(&path).unwrap();
        mapped.build_compound2_index(&d);
        assert!(mapped.char_meta.owned.get().is_none());
        assert_eq!(mapped.unigram_ln_prob('𠀀', &d), -7.125);
        assert_eq!(mapped.bigrams.lookup(&('𠀀', '甲')), Some(-2.25));
        assert_eq!(mapped.trigrams.lookup(&('𠀀', '甲', '乙')), Some(-1.75));
        assert_eq!(mapped.words_short.lookup(&['𠀀', '甲', '乙', '\0', '\0']), Some(1.25));
        assert!((mapped.pair_cohesion('丙', '己') - lm.pair_cohesion('丙', '己')).abs() < 1e-3);
        assert!(!mapped.lookup_compound2(*b"aabb").is_empty());
        assert_eq!(mapped.lookup_compound2(*b"aabb"), lm.lookup_compound2(*b"aabb"));
        for field_is_owned in [mapped.char_meta.owned.get().is_some(), mapped.bigrams.owned.get().is_some(),
            mapped.trigrams.owned.get().is_some(), mapped.words_short.owned.get().is_some(), mapped.pair_cohesion.owned.get().is_some()] {
            assert!(!field_is_owned);
        }
        let reencoded = temp_path("mapped_reencoded");
        write_compiled(&reencoded, &d, &lexicon, &mapped).unwrap();
        let (_, _, again) = load_compiled_from_bytes(&fs::read(&reencoded).unwrap()).unwrap();
        assert_eq!(again.lookup_compound2(*b"aabb"), lm.lookup_compound2(*b"aabb"));
        mapped.ingest_rime_phrase_dict("...\n甲丙\t1000\taaaa\n");
        mapped.build_compound2_index(&d);
        assert!(mapped.words_short.lookup(&['甲', '丙', '\0', '\0', '\0']).is_some());
        assert_eq!(mapped.bigrams.lookup(&('𠀀', '甲')), Some(-2.25));
        fs::remove_file(path).unwrap(); fs::remove_file(reencoded).unwrap();
    }

    #[test]
    fn test_v4_quantization_precision_and_supplementary_plane_roundtrip() {
        let dict = TigerDict::from_yaml(concat!(
            "...\n",
            "𠀀\t50000\taaaa\n",
            "𠀁\t40000\tbbbb\n",
            "甲\t30000\taa\n",
            "乙\t20000\tbb\n",
            "丙\t10000\tcc\n",
            "丁\t9000\tdd\n",
        )).unwrap();
        let lexicon = EnglishLexicon::from_tsv(SAMPLE_EN_TSV);
        let lm_tsv = concat!(
            "U\t𠀀\t-18.42\t-14.25\t-5.11\t-17.88\t-11.33\n",
            "U\t𠀁\t-9.15\t-8.44\t-1.82\t-10.22\t-4.77\n",
            "U\t甲\t-3.12\t-3.95\t-0.45\t-4.10\t-1.25\n",
            "U\t乙\t-6.78\t-7.12\t-2.34\t-8.90\t-6.11\n",
            "B\t𠀀𠀁\t-15.75\nB\t𠀀甲\t-4.123\nB\t甲乙\t-0.812\n",
            "T\t𠀀𠀁甲\t-12.345\nT\t𠀀甲乙\t-3.456\nT\t甲乙丙\t-0.987\n",
            "W\t𠀀𠀁\t0.65\nW\t𠀀甲\t1.42\nW\t甲乙\t2.35\n",
            "W\t𠀀𠀁甲\t0.95\nW\t𠀀甲乙丙\t1.77\nW\t𠀀甲乙丙丁\t2.48\n",
            "X\tL\t𠀀\t0.35\nX\tL\t甲\t1.45\n",
            "X\tR\t𠀁\t0.25\nX\tR\t乙\t1.65\n",
        );
        let lm = ZhLm::from_tsv(lm_tsv);
        let path = temp_path("v4_quant_supp");
        write_compiled(&path, &dict, &lexicon, &lm).unwrap();
        let raw = fs::read(&path).unwrap();
        let (d2, _, mut lm2) = load_compiled_from_bytes(&raw).unwrap();
        let _ = fs::remove_file(&path);

        // Dict supplementary-plane roundtrip
        assert!(d2.contains_char('𠀀') && d2.contains_char('𠀁'));
        assert_eq!(d2.char_meta('𠀀').map(|m| m.max_weight), Some(50000));
        assert_eq!(d2.lookup_char_info('𠀀', false).unwrap().codes[0].code, "aaaa");
        assert!(d2.lookup_char_info('𠀀', true).unwrap().codes.iter().any(|c| c.code == "aa"));

        // Multi-row quantization accuracy < 5e-4 across all LM tables
        for ch in ['𠀀', '𠀁', '甲', '乙'] {
            let (m1, m2) = (lm.char_lm_meta(ch, &dict), lm2.char_lm_meta(ch, &d2));
            for (a, b) in [
                (m1.ln_true_u, m2.ln_true_u), (m1.ln_kn_u, m2.ln_kn_u), (m1.ln_bow1, m2.ln_bow1),
                (m1.ln_bos_bi, m2.ln_bos_bi), (m1.ln_eos, m2.ln_eos),
            ] {
                assert!((a - b).abs() < 5e-4, "char_meta diff for {ch}: {a} vs {b}");
            }
        }
        // Character in LM vocab (from W/T) but absent from U must still fall back to dict meta!
        assert!(lm2.char_meta.lookup(&'丙').is_none());

        for pair in [('𠀀', '𠀁'), ('𠀀', '甲'), ('甲', '乙')] {
            let (a, b) = (lm.bigrams.lookup(&pair).unwrap(), lm2.bigrams.lookup(&pair).unwrap());
            assert!((a - b).abs() < 5e-4, "bigram diff for {pair:?}: {a} vs {b}");
        }
        for tri in [('𠀀', '𠀁', '甲'), ('𠀀', '甲', '乙'), ('甲', '乙', '丙')] {
            let (a, b) = (lm.trigrams.lookup(&tri).unwrap(), lm2.trigrams.lookup(&tri).unwrap());
            assert!((a - b).abs() < 5e-4, "trigram diff for {tri:?}: {a} vs {b}");
        }
        for wkey in [
            ['𠀀', '𠀁', '\0', '\0', '\0'],
            ['𠀀', '甲', '\0', '\0', '\0'],
            ['甲', '乙', '\0', '\0', '\0'],
            ['𠀀', '𠀁', '甲', '\0', '\0'],
            ['𠀀', '甲', '乙', '丙', '\0'],
            ['𠀀', '甲', '乙', '丙', '丁'],
        ] {
            let (a, b) = (lm.words_short.lookup(&wkey).unwrap(), lm2.words_short.lookup(&wkey).unwrap());
            assert!((a - b).abs() < 5e-4, "words_short diff for {wkey:?}: {a} vs {b}");
        }
        for c in ['𠀀', '甲'] {
            let (a, b) = (lm.x_left.lookup(&c).unwrap(), lm2.x_left.lookup(&c).unwrap());
            assert!((a - b).abs() < 5e-4);
        }
        for c in ['𠀁', '乙'] {
            let (a, b) = (lm.x_right.lookup(&c).unwrap(), lm2.x_right.lookup(&c).unwrap());
            assert!((a - b).abs() < 5e-4);
        }
        assert!((lm.pair_cohesion('𠀀', '甲') - lm2.pair_cohesion('𠀀', '甲')).abs() < 5e-4);
        assert!((lm.max_pair_cohesion('𠀀') - lm2.max_pair_cohesion('𠀀')).abs() < 5e-4);

        // Zero HashMap materialization before mutation
        assert!(lm2.char_meta.owned.get().is_none());
        assert!(lm2.bigrams.owned.get().is_none());
        assert!(lm2.trigrams.owned.get().is_none());
        assert!(lm2.words_short.owned.get().is_none());
        assert!(lm2.pair_cohesion.owned.get().is_none());

        // Re-compile directly from mapped ZhLm (still zero materialization) and verify
        let re_path = temp_path("v4_quant_supp_re");
        write_compiled(&re_path, &d2, &lexicon, &lm2).unwrap();
        assert!(lm2.words_short.owned.get().is_none());
        let (_, _, lm3) = load_compiled_from_bytes(&fs::read(&re_path).unwrap()).unwrap();
        let _ = fs::remove_file(&re_path);
        assert!((lm3.words_short.lookup(&['𠀀', '甲', '乙', '丙', '丁']).unwrap() - 2.48).abs() < 5e-4);
        assert!((lm3.words_short.lookup(&['𠀀', '𠀁', '\0', '\0', '\0']).unwrap() - 0.65).abs() < 5e-4);

        // Ingest Rime phrase dict with supplementary-plane word, then re-compile
        lm2.ingest_rime_phrase_dict("...\n𠀁丙丁\t50000\taaaa\n");
        assert!(lm2.words_short.lookup(&['𠀁', '丙', '丁', '\0', '\0']).is_some());
        let re2_path = temp_path("v4_quant_supp_re2");
        write_compiled(&re2_path, &d2, &lexicon, &lm2).unwrap();
        let (_, _, lm4) = load_compiled_from_bytes(&fs::read(&re2_path).unwrap()).unwrap();
        let _ = fs::remove_file(&re2_path);
        assert!(lm4.words_short.lookup(&['𠀁', '丙', '丁', '\0', '\0']).is_some());
        assert!((lm4.trigrams.lookup(&('𠀀', '𠀁', '甲')).unwrap() - (-12.345)).abs() < 5e-4);
    }

    #[test]
    fn test_real_data_v5_compiled_size_and_zero_copy() {
        let data_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if !data_dir.join("tigress.dict.yaml").is_file() {
            return;
        }
        let dict = TigerDict::from_yaml(&fs::read_to_string(data_dir.join("tigress.dict.yaml")).unwrap()).unwrap();
        let lexicon = EnglishLexicon::from_tsv(&fs::read_to_string(data_dir.join("en_lexicon.tsv")).unwrap());
        let mut lm = ZhLm::from_tsv(&fs::read_to_string(data_dir.join("zh_lm.tsv")).unwrap());
        if let Ok(ci) = fs::read_to_string(data_dir.join("tigress_ci.dict.yaml")) {
            lm.ingest_rime_phrase_dict(&ci);
        }
        lm.build_compound2_index(&dict);

        let path = temp_path("real_data_v5_size");
        let stats = write_compiled_for_dir(&path, &dict, &lexicon, &lm, &data_dir).unwrap();
        // v5 embeds roots + pinyin_lookup + quick_symbols (7.13 MB raw TSVs) AND compacts TigerDict,
        // keeping the entire all-in-one core.tigerdict under 10,500,000 bytes (down from 16.76 MB v4 + TSVs).
        assert!(
            stats.file_bytes <= 10_500_000,
            "v5 core.tigerdict exceeded 10,500,000 bytes: {} bytes",
            stats.file_bytes
        );

        let (d2, l2, lm2, comp) = load_compiled_with_companion(&path).unwrap();
        let _ = fs::remove_file(&path);
        // Probe lookups across all mapped tables and ensure zero HashMap materialization
        let (sample_tri_k, sample_tri_v) = lm.trigrams.items().into_iter().next().unwrap();
        assert!(d2.contains_char('的'));
        assert!(l2.exact("github").is_some());
        assert!(lm2.bigrams.lookup(&('中', '国')).is_some());
        assert!((lm2.trigrams.lookup(&sample_tri_k).unwrap() - sample_tri_v).abs() < 5e-4);
        assert!(lm2.words_short.lookup(&['代', '码', '\0', '\0', '\0']).is_some());
        assert!(lm2.words_short.lookup(&['输', '入', '法', '\0', '\0']).is_some());
        assert!(lm2.char_meta.owned.get().is_none());
        assert!(lm2.bigrams.owned.get().is_none());
        assert!(lm2.trigrams.owned.get().is_none());
        assert!(lm2.words_short.owned.get().is_none());
        assert!(lm2.pair_cohesion.owned.get().is_none());
        assert!(lm2.max_pair_cohesion_first.owned.get().is_none());
        assert!(lm2.x_left.owned.get().is_none());
        assert!(lm2.x_right.owned.get().is_none());

        // Verify embedded zero-copy companion tables
        let comp = comp.expect("expected embedded v5 companion tables");
        assert!(comp.pinyin_entry_count() > 90_000);
        assert!(comp.quick_symbol_count() >= 700);
        assert_eq!(comp.format_tiger_annotation("我"), "wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]");
        assert!(!comp.lookup_pinyin("nihao", 8).is_empty());
        assert!(!comp.lookup_symbols(";a", &[], 4).is_empty());
    }

    #[test]
    fn test_compiled_validation_errors() {
        let dict = TigerDict::from_yaml(SAMPLE_DICT_YAML).unwrap();
        let (lexicon, lm) = (EnglishLexicon::from_tsv(SAMPLE_EN_TSV), ZhLm::from_tsv(SAMPLE_LM_TSV));
        let path = temp_path("validate");
        write_compiled(&path, &dict, &lexicon, &lm).unwrap();
        let valid = fs::read(&path).unwrap();
        let _ = fs::remove_file(&path);

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(load_compiled_from_bytes(&bad_magic).err().unwrap().contains("magic"));

        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(load_compiled_from_bytes(&bad_ver).err().unwrap().contains("version"));

        assert!(load_compiled_from_bytes(&valid[..valid.len() - 1]).err().unwrap().contains("length mismatch"));

        let mut bad_crc = valid.clone();
        *bad_crc.last_mut().unwrap() ^= 0xff;
        assert!(load_compiled_from_bytes(&bad_crc).err().unwrap().contains("checksum mismatch"));

        // Table bounds are checked even for trusted local disk caches.
        let mut bad_count = valid.clone();
        bad_count[136..140].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(load_compiled_from_bytes(&bad_count).err().unwrap().contains("exceeds remaining payload"));
    }

    #[test]
    fn test_coarse_prefix_indexes_and_sharded_mapped_lookups() {
        // Build >= 1,400 chars/codes (exceeding the 1,024-row CoarseIndex threshold),
        // > 140 compound2 buckets (spanning >= 3 64-bucket blocks), and diverse EN words.
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        let mut en_tsv = String::new();

        // 1-letter codes at 'a', 'm', 'z' to test 1-letter O(1) lookup boundaries.
        yaml.push_str("一\t900000\ta\n中\t850000\tm\n在\t800000\tz\n");
        let mut cp = 0x4E00u32;
        let mut code2_chars: Vec<(String, char)> = Vec::new();
        for b0 in b'a'..=b'z' {
            for b1 in b'a'..=b'z' {
                if !(b0 - b'a').is_multiple_of(2) && (b1 - b'a') > 15 { continue; }
                let c2 = format!("{}{}", b0 as char, b1 as char);
                let mut rank_chars = Vec::new();
                for r in 0..3u32 {
                    while matches!(char::from_u32(cp), Some('一' | '中' | '在')) { cp += 1; }
                    let ch = char::from_u32(cp).unwrap();
                    cp += 1;
                    yaml.push_str(&format!("{ch}\t{}\t{c2}\n", 500_000 - (cp as usize - 0x4E00) * 10 - r as usize));
                    if r == 0 {
                        let c3 = format!("{c2}{}", (b'a' + (cp % 26) as u8) as char);
                        let c4 = format!("{c3}{}", (b'a' + ((cp + 7) % 26) as u8) as char);
                        yaml.push_str(&format!("{ch}\t256\t{c3}\n{ch}\t256\t{c4}\n"));
                    }
                    lm_tsv.push_str(&format!("U\t{ch}\t-6.5\n"));
                    rank_chars.push(ch);
                }
                // rank 3 char (index 2) is eligible for compound2 bridges.
                code2_chars.push((c2, rank_chars[2]));
            }
        }
        // Add > 140 compound2 entries across multiple 64-bucket blocks.
        for (i, (c2_a, ch_a)) in code2_chars.iter().take(150).enumerate() {
            let (c2_b, ch_b) = &code2_chars[(i * 3 + 1) % code2_chars.len()];
            let _ = (c2_a, c2_b);
            lm_tsv.push_str(&format!("W\t{ch_a}{ch_b}\t2.10\n"));
        }
        for w in [
            "a", "aa", "abacus", "az", "az-test", "azure", "b", "beta", "github", "rust", "z", "zz", "zztop",
        ] {
            en_tsv.push_str(&format!("{w}\t{w}\t-7.0\t1\n"));
        }

        let dict = TigerDict::from_yaml(&yaml).unwrap();
        let lexicon = EnglishLexicon::from_tsv(&en_tsv);
        let mut lm = ZhLm::from_tsv(&lm_tsv);
        lm.build_compound2_index(&dict);

        let path = temp_path("coarse_and_sharded");
        write_compiled(&path, &dict, &lexicon, &lm).unwrap();
        let (d2, l2, lm2) = load_compiled(&path).unwrap();
        let _ = fs::remove_file(&path);

        // Verify 1/2/3/4-letter active_entries parity & zero-copy DictEntryRef.
        for code in ["a", "m", "z", "aa", "ab", "az", "zz", "nonexistent", "qx", "a1", ""] {
            let exp: Vec<_> = dict.active_entries(code, true).map(|(r, e)| (r, e.ch, e.kind, e.is_explicit_short, e.cruise_only_prefix)).collect();
            let got: Vec<_> = d2.active_entries(code, true).map(|(r, e)| (r, e.ch, e.kind, e.is_explicit_short, e.cruise_only_prefix)).collect();
            assert_eq!(got, exp, "active_entries mismatch for {code:?}");
            let exp_p = dict.best_prefix_completion(code).map(|p| (p.ch, p.weight));
            let got_p = d2.best_prefix_completion(code).map(|p| (p.ch, p.weight));
            assert_eq!(got_p, exp_p, "best_prefix_completion mismatch for {code:?}");
        }
        // Verify CoarseIndex Table::find and Table::range on dict.meta & dict.chars (> 1,024 rows).
        for &(ref c2, ch) in code2_chars.iter().step_by(17) {
            assert_eq!(d2.contains_char(ch), dict.contains_char(ch));
            assert!((d2.fallback_unigram_ln_prob(ch) - dict.fallback_unigram_ln_prob(ch)).abs() < 1e-12);
            assert_eq!(d2.char_meta(ch).map(|m| m.max_weight), dict.char_meta(ch).map(|m| m.max_weight));
            assert_eq!(
                d2.lookup_char_info(ch, true).map(|i| i.codes.len()),
                dict.lookup_char_info(ch, true).map(|i| i.codes.len()),
                "char_items mismatch for {ch} ({c2})"
            );
        }
        assert!(!d2.contains_char('\u{0001}'));
        assert!(!d2.contains_char('\u{9FFF}'));
        assert!(d2.lookup_char_info('\u{9FFF}', true).is_none());

        // Verify Lexicon prefix2 + 8-entry block sharding.
        for q in ["a", "aa", "abacus", "ab", "az", "az-test", "azure", "b", "beta", "wf", "zz", "zztop", "zzz", ""] {
            assert_eq!(l2.exact(q).map(|e| e.surface.as_str()), lexicon.exact(q).map(|e| e.surface.as_str()), "exact {q:?}");
            assert_eq!(l2.has_prefix(q), lexicon.has_prefix(q), "has_prefix {q:?}");
        }

        // Verify sharded compound2 blocks (> 140 buckets across multiple 64-bucket blocks).
        let mut checked_non_empty = 0usize;
        for (i, (c2_a, _)) in code2_chars.iter().take(150).enumerate() {
            let (c2_b, _) = &code2_chars[(i * 3 + 1) % code2_chars.len()];
            let key4 = [c2_a.as_bytes()[0], c2_a.as_bytes()[1], c2_b.as_bytes()[0], c2_b.as_bytes()[1]];
            let exp = lm.lookup_compound2(key4);
            let got = lm2.lookup_compound2(key4);
            assert_eq!(got, exp, "compound2 mismatch at {i}");
            if !got.is_empty() { checked_non_empty += 1; }
        }
        assert!(checked_non_empty >= 140);
        assert!(lm2.lookup_compound2(*b"zzzz").is_empty());
    }
}
