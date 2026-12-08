//! Version 3 core assets. Fixed-width, sorted tables remain in the read-only mapping.
//! Only APIs returning Rust references materialize their referenced records, on demand.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::hash::Hash;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use tiger_mmap::MmapBytes;
use tiger_types::SpanKind;
use crate::dict::{DictEntry, TigerDict};
use crate::lexicon::EnglishLexicon;
use crate::lm::{CharLmMeta, Compound2Entry, ZhLm};

pub const MAGIC: &[u8; 8] = b"TGRDCT01";
pub const VERSION: u32 = 3;
const TABLE_COUNT: usize = 22;
const HEADER_SIZE: usize = 128 + TABLE_COUNT * 16;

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
fn read_le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

pub(crate) trait FixedKey: Fixed + Ord {
    fn first_u32(&self) -> Option<u32> { None }
    fn first_cp(&self) -> Option<u32> { None }
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering>;
    #[inline]
    fn cmp_row_after_first(row: &[u8], key: &Self) -> Option<Ordering> {
        Self::cmp_row(row, key)
    }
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
impl Fixed for char {
    const SIZE: usize = 4;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> { char::from_u32(u32::read(b)?) }
    #[inline]
    fn write(&self, out: &mut Vec<u8>) { (*self as u32).write(out); }
}
impl FixedKey for u32 {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(*self) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        (row.len() >= 4).then(|| read_le_u32(row).cmp(key))
    }
}
impl FixedKey for char {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(*self as u32) }
    #[inline] fn first_cp(&self) -> Option<u32> { Some(*self as u32) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        (row.len() >= 4).then(|| read_le_u32(row).cmp(&(*key as u32)))
    }
}
impl FixedKey for (char, char) {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(self.0 as u32) }
    #[inline] fn first_cp(&self) -> Option<u32> { Some(self.0 as u32) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        if row.len() < 8 { return None; }
        Some(read_le_u32(row).cmp(&(key.0 as u32)).then_with(|| read_le_u32(&row[4..]).cmp(&(key.1 as u32))))
    }
    #[inline]
    fn cmp_row_after_first(row: &[u8], key: &Self) -> Option<Ordering> {
        (row.len() >= 8).then(|| read_le_u32(&row[4..]).cmp(&(key.1 as u32)))
    }
}
impl FixedKey for (char, char, char) {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(self.0 as u32) }
    #[inline] fn first_cp(&self) -> Option<u32> { Some(self.0 as u32) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        if row.len() < 12 { return None; }
        Some(
            read_le_u32(row).cmp(&(key.0 as u32))
                .then_with(|| read_le_u32(&row[4..]).cmp(&(key.1 as u32)))
                .then_with(|| read_le_u32(&row[8..]).cmp(&(key.2 as u32))),
        )
    }
    #[inline]
    fn cmp_row_after_first(row: &[u8], key: &Self) -> Option<Ordering> {
        if row.len() < 12 { return None; }
        Some(
            read_le_u32(&row[4..]).cmp(&(key.1 as u32))
                .then_with(|| read_le_u32(&row[8..]).cmp(&(key.2 as u32))),
        )
    }
}
impl FixedKey for [char; 5] {
    #[inline] fn first_u32(&self) -> Option<u32> { Some(self[0] as u32) }
    #[inline] fn first_cp(&self) -> Option<u32> { Some(self[0] as u32) }
    #[inline]
    fn cmp_row(row: &[u8], key: &Self) -> Option<Ordering> {
        if row.len() < 20 { return None; }
        for (i, &c) in key.iter().enumerate() {
            let ord = read_le_u32(&row[i * 4..]).cmp(&(c as u32));
            if ord != Ordering::Equal { return Some(ord); }
        }
        Some(Ordering::Equal)
    }
    #[inline]
    fn cmp_row_after_first(row: &[u8], key: &Self) -> Option<Ordering> {
        if row.len() < 20 { return None; }
        for i in 1..5 {
            let ord = read_le_u32(&row[i * 4..]).cmp(&(key[i] as u32));
            if ord != Ordering::Equal { return Some(ord); }
        }
        Some(Ordering::Equal)
    }
}
impl<T: Fixed + Copy + Default, const N: usize> Fixed for [T; N] {
    const SIZE: usize = T::SIZE * N;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        let mut out = [T::default(); N];
        for (i, value) in out.iter_mut().enumerate() { *value = T::read(b.get(i * T::SIZE..)?)?; }
        Some(out)
    }
    fn write(&self, out: &mut Vec<u8>) { for v in self { v.write(out); } }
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
impl Fixed for CharLmMeta {
    const SIZE: usize = 40;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        if b.len() < 40 { return None; }
        Some(Self {
            ln_true_u: f64::from_le_bytes(b[0..8].try_into().ok()?),
            ln_kn_u: f64::from_le_bytes(b[8..16].try_into().ok()?),
            ln_bow1: f64::from_le_bytes(b[16..24].try_into().ok()?),
            ln_bos_bi: f64::from_le_bytes(b[24..32].try_into().ok()?),
            ln_eos: f64::from_le_bytes(b[32..40].try_into().ok()?),
        })
    }
    fn write(&self, out: &mut Vec<u8>) { for v in [self.ln_true_u, self.ln_kn_u, self.ln_bow1, self.ln_bos_bi, self.ln_eos] { v.write(out); } }
}
fn kind_byte(k: SpanKind) -> u8 {
    match k {
        SpanKind::Single1 => 0, SpanKind::Primary2 => 1, SpanKind::Stem2 => 2, SpanKind::Primary3 => 3,
        SpanKind::Primary4 => 4, SpanKind::Redundant3 => 5, SpanKind::Redundant4 => 6,
        SpanKind::EngAuto => 7, SpanKind::EngCap => 9, SpanKind::EngVerbatim => 10,
        SpanKind::PinyinLookup => 11, SpanKind::QuickSymbol => 12, SpanKind::CustomPhrase => 13, SpanKind::IncompleteTail => 14,
    }
}
#[inline]
fn read_kind(b: u8) -> Option<SpanKind> {
    Some(match b {
        0 => SpanKind::Single1, 1 => SpanKind::Primary2, 2 => SpanKind::Stem2, 3 => SpanKind::Primary3,
        4 => SpanKind::Primary4, 5 => SpanKind::Redundant3, 6 => SpanKind::Redundant4,
        7 => SpanKind::EngAuto, 9 => SpanKind::EngCap, 10 => SpanKind::EngVerbatim,
        11 => SpanKind::PinyinLookup, 12 => SpanKind::QuickSymbol, 13 => SpanKind::CustomPhrase, 14 => SpanKind::IncompleteTail, _ => return None,
    })
}
impl Fixed for DictEntry {
    const SIZE: usize = 22;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        if b.len() < 22 { return None; }
        let flags = b[5];
        if flags & !3 != 0 { return None; }
        Some(Self {
            ch: char::from_u32(read_le_u32(b))?,
            kind: read_kind(b[4])?,
            is_explicit_short: flags & 1 != 0,
            cruise_only_prefix: flags & 2 != 0,
            weight: u64::from_le_bytes(b[6..14].try_into().ok()?),
            file_order: usize::try_from(u64::from_le_bytes(b[14..22].try_into().ok()?)).ok()?,
        })
    }
    fn write(&self, out: &mut Vec<u8>) {
        self.ch.write(out); out.push(kind_byte(self.kind)); out.push(u8::from(self.is_explicit_short) | (u8::from(self.cruise_only_prefix) << 1));
        self.weight.write(out); (self.file_order as u64).write(out);
    }
}
impl Fixed for Compound2Entry {
    const SIZE: usize = 16;
    #[inline]
    fn read(b: &[u8]) -> Option<Self> {
        if b.len() < 16 || b[9] > 1 || b[13] > 1 { return None; }
        Some(Self {
            c1: char::from_u32(read_le_u32(b))?,
            c2: char::from_u32(read_le_u32(&b[4..]))?,
            kind1: read_kind(b[8])?,
            cruise_only1: b[9] != 0,
            dict_rank1: u16::from_le_bytes([b[10], b[11]]),
            kind2: read_kind(b[12])?,
            cruise_only2: b[13] != 0,
            dict_rank2: u16::from_le_bytes([b[14], b[15]]),
        })
    }
    fn write(&self, out: &mut Vec<u8>) {
        self.c1.write(out); self.c2.write(out); out.push(kind_byte(self.kind1)); out.push(u8::from(self.cruise_only1)); self.dict_rank1.write(out);
        out.push(kind_byte(self.kind2)); out.push(u8::from(self.cruise_only2)); self.dict_rank2.write(out);
    }
}

#[inline]
pub(crate) fn pack_code(s: &str) -> u32 {
    let mut bytes = [0; 4];
    if s.len() <= 4 { bytes[..s.len()].copy_from_slice(s.as_bytes()); }
    u32::from_be_bytes(bytes)
}
pub(crate) fn unpack_code(code: u32) -> String {
    let b = code.to_be_bytes();
    String::from_utf8_lossy(&b[..b.iter().position(|&v| v == 0).unwrap_or(4)]).into_owned()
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
    pub csr: Option<usize>,
    coarse: Option<Arc<OnceLock<CoarseIndex>>>,
}
impl Table {
    #[inline]
    pub fn row(&self, i: usize) -> Option<&[u8]> {
        if i >= self.count { return None; }
        let start = self.offset.checked_add(i.checked_mul(self.stride)?)?;
        self.bytes.get(start..start.checked_add(self.stride)?)
    }
    #[inline]
    pub fn read<T: Fixed>(&self, i: usize) -> Option<T> { T::read(self.row(i)?) }
    #[inline]
    pub fn read_u32(&self, i: usize) -> Option<u32> {
        let r = self.row(i)?;
        (r.len() >= 4).then(|| read_le_u32(r))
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
            samples.push(read_le_u32(&data[pos..]));
        }
        CoarseIndex { step, samples: samples.into_boxed_slice() }
    }
    #[inline]
    pub fn find_in_range<K: FixedKey>(&self, key: &K, mut lo: usize, hi: usize) -> Option<usize> {
        let mut hi = hi.min(self.count);
        if lo >= hi || self.stride < K::SIZE { return None; }
        let data = self.bytes.get(self.offset..self.offset + self.count * self.stride)?;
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
    pub fn find<K: FixedKey>(&self, key: &K) -> Option<usize> {
        if self.count == 0 || self.stride < K::SIZE { return None; }
        if let (Some(offset), Some(cp)) = (self.csr, key.first_cp()) {
            if cp < 65_536 {
                let csr_base = offset + cp as usize * 4;
                let pair = self.bytes.get(csr_base..csr_base + 8)?;
                let mut lo = read_le_u32(pair) as usize;
                let mut hi = read_le_u32(&pair[4..]) as usize;
                if lo >= hi || hi > self.count { return None; }
                let data = self.bytes.get(self.offset..self.offset + self.count * self.stride)?;
                let stride = self.stride;
                if hi - lo == 1 {
                    return (K::cmp_row(&data[lo * stride..], key)? == Ordering::Equal).then_some(lo);
                }
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let row = &data[mid * stride..];
                    match K::cmp_row_after_first(row, key)? {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => return (read_le_u32(row) == cp).then_some(mid),
                    }
                }
                return None;
            }
        }
        if let (Some(coarse_lock), Some(k0)) = (&self.coarse, key.first_u32()) {
            let idx = coarse_lock.get_or_init(|| self.build_coarse());
            let samples = &idx.samples;
            let b_lo = samples.partition_point(|&v| v < k0);
            if K::SIZE == 4 && b_lo < samples.len() && samples[b_lo] == k0 {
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
    #[inline]
    pub fn find_row<K: FixedKey>(&self, key: &K) -> Option<&[u8]> {
        let idx = self.find(key)?;
        let start = self.offset + idx * self.stride;
        self.bytes.get(start..start + self.stride)
    }
    #[inline]
    pub fn range(&self, key: u32) -> std::ops::Range<usize> {
        if self.count == 0 || self.stride < 4 { return 0..0; }
        let Some(data) = self.bytes.get(self.offset..self.offset + self.count * self.stride) else { return 0..0; };
        let stride = self.stride;
        let coarse = self.coarse.as_ref().map(|lock| lock.get_or_init(|| self.build_coarse()));
        let lower = |target: u64| {
            let (mut lo, mut hi) = if let Some(idx) = coarse {
                let b = idx.samples.partition_point(|&v| u64::from(v) < target);
                if b == 0 { return 0; }
                let lo = (b - 1) * idx.step + 1;
                let hi = if b < idx.samples.len() { b * idx.step } else { self.count };
                (lo, hi)
            } else {
                (0, self.count)
            };
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if u64::from(read_le_u32(&data[mid * stride..])) < target { lo = mid + 1; } else { hi = mid; }
            }
            lo
        };
        lower(u64::from(key))..lower(u64::from(key) + 1)
    }
}

/// Mutable constructors retain their hash maps; mapped lookups decode a single value.
/// Legacy map-reference accessors materialize only when explicitly requested.
#[derive(Debug)]
pub(crate) struct FrozenMap<K, V> {
    owned: OnceLock<HashMap<K, V>>, table: Option<Table>,
}
impl<K: Eq + Hash + FixedKey, V: Fixed + Copy> FrozenMap<K, V> {
    pub fn mapped(table: Table) -> Self { Self { owned: OnceLock::new(), table: Some(table) } }
    #[inline]
    pub fn lookup(&self, key: &K) -> Option<V> {
        if let Some(m) = self.owned.get() { return m.get(key).copied(); }
        let t = self.table.as_ref()?;
        V::read(t.find_row(key)?.get(K::SIZE..)?)
    }
    pub fn validate(&self) -> Result<(), String> {
        let Some(t) = &self.table else { return Ok(()); };
        let mut previous = None;
        for i in 0..t.count {
            let (key, _) = t.read::<(K,V)>(i).ok_or("Invalid compiled map record")?;
            if previous.as_ref().is_some_and(|p| p >= &key) { return Err("Unsorted compiled map keys".into()); }
            previous = Some(key);
        }
        Ok(())
    }
    pub fn len(&self) -> usize { self.owned.get().map_or_else(|| self.table.as_ref().map_or(0, |t| t.count), HashMap::len) }
    #[inline]
    pub fn contains_key(&self, key: &K) -> bool { self.lookup(key).is_some() }
    pub fn items(&self) -> Vec<(K, V)> where K: Clone {
        if let Some(m) = self.owned.get() { return m.iter().map(|(k,v)| (k.clone(), *v)).collect(); }
        self.table.as_ref().map_or_else(Vec::new, |t| (0..t.count).filter_map(|i| t.read(i)).collect())
    }
}
impl<K, V> From<HashMap<K, V>> for FrozenMap<K, V> {
    fn from(m: HashMap<K, V>) -> Self { Self { owned: OnceLock::from(m), table: None } }
}
impl<K: Eq + Hash + FixedKey, V: Fixed + Copy> Deref for FrozenMap<K, V> {
    type Target = HashMap<K, V>;
    fn deref(&self) -> &Self::Target {
        self.owned.get_or_init(|| self.table.as_ref().map_or_else(HashMap::new, |t| (0..t.count).filter_map(|i| t.read(i)).collect()))
    }
}
impl<K: Eq + Hash + FixedKey, V: Fixed + Copy> DerefMut for FrozenMap<K, V> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        let _ = <Self as Deref>::deref(self); self.table = None; self.owned.get_mut().unwrap()
    }
}
impl<'a, K: Eq + Hash + FixedKey, V: Fixed + Copy> IntoIterator for &'a FrozenMap<K, V> {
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
    fn map<K: FixedKey + Eq + Hash + Clone, V: Fixed + Copy>(&mut self, m: &FrozenMap<K,V>) {
        let mut rows = m.items(); rows.sort_unstable_by(|a,b| a.0.cmp(&b.0)); self.table(rows);
    }
}

const CORE_SOURCE_FILES: [&str; 4] = ["", "en_lexicon.tsv", "zh_lm.tsv", "tigress_ci.dict.yaml"];
const COMPANION_COUNT_FILES: [&str; 2] = ["pinyin_lookup.tsv", "quick_symbols.tsv"];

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

fn companion_fingerprint(data_dir: &Path) -> u64 {
    hash_file_sizes(data_dir, &COMPANION_COUNT_FILES).max(1)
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
    let mut w = Writer { data: vec![0; HEADER_SIZE], sections: Vec::new() };
    dict.encode_tables(&mut w.data, &mut w.sections);
    lexicon.encode_tables(&mut w.data, &mut w.sections);
    w.map(&lm.char_meta); w.map(&lm.bigrams); w.map(&lm.trigrams); w.map(&lm.words_short);
    w.map(&lm.x_left); w.map(&lm.x_right); w.map(&lm.pair_cohesion); w.map(&lm.max_pair_cohesion_first);
    let (directory, entries) = lm.compound2_tables(dict);
    w.table(directory); w.table(entries);
    // BMP row starts narrow each search to the successors of its first character.
    for section in [7, 8, 9, 10, 13] {
        let (offset, count, stride) = w.sections[section];
        let mut row = 0;
        let starts: Vec<u32> = (0..=65_536).map(|cp| {
            while row < count && u32::read(&w.data[offset + row * stride..]).unwrap() < cp { row += 1; }
            row as u32
        }).collect();
        w.table(starts);
    }
    assert_eq!(w.sections.len(), TABLE_COUNT);
    w.data[..8].copy_from_slice(MAGIC); put(&mut w.data, 8, VERSION);
    let payload_len = (w.data.len() - HEADER_SIZE) as u64;
    let checksum = fnv1a64(&w.data[HEADER_SIZE..]);
    put(&mut w.data, 12, payload_len); put(&mut w.data, 20, checksum);
    put(&mut w.data, 28, source_fingerprint(source_dir)); put(&mut w.data, 36, dict.total_char_weight);
    put(&mut w.data, 44, dict.char_count as u64); put(&mut w.data, 52, dict.code_entries as u64);
    put(&mut w.data, 60, lm.phrase_count as u64); w.data[68] = u8::from(lm.has_kn_meta());
    let companion = tiger_store::CompanionAssets::load_from_dir(source_dir);
    put(&mut w.data, 72, companion.pinyin_entry_count() as u64); put(&mut w.data, 80, companion.quick_symbol_count() as u64);
    put(&mut w.data, 88, companion_fingerprint(source_dir));
    for (i, &(offset, count, stride)) in w.sections.iter().enumerate() {
        let pos = 128 + i * 16;
        put(&mut w.data, pos, offset as u64); put(&mut w.data, pos + 8, count as u32); put(&mut w.data, pos + 12, stride as u32);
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
pub(crate) fn inspect_compiled_cache(path: &Path, data_dir: &Path, has_yaml_sources: bool) -> Option<Option<(usize, usize)>> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut h = [0; HEADER_SIZE]; file.read_exact(&mut h).ok()?;
    if &h[..8] != MAGIC || u32::read(&h[8..])? != VERSION { return None; }
    if has_yaml_sources
        && (u64::read(&h[28..])? != source_fingerprint(data_dir) || !is_compiled_cache_fresh(data_dir, path))
    {
        return None;
    }
    let pinyin = usize::try_from(u64::read(&h[72..])?).ok()?;
    let symbols = usize::try_from(u64::read(&h[80..])?).ok()?;
    let stored_comp_fp = u64::read(&h[88..])?;
    let companion_valid = stored_comp_fp != 0
        && stored_comp_fp == companion_fingerprint(data_dir)
        && !(pinyin == 0 && data_dir.join("pinyin_lookup.tsv").is_file())
        && (!has_yaml_sources || files_not_newer_than(data_dir, &COMPANION_COUNT_FILES, path));
    Some(companion_valid.then_some((pinyin, symbols)))
}
pub fn load_compiled(path: &Path) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    load_backing(Arc::new(MmapBytes::open_mmap(path)?), false)
}
pub fn load_compiled_from_bytes(bytes: &[u8]) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    header(bytes, true)?;
    load_backing(Arc::new(MmapBytes::from_vec(bytes.to_vec())), true)
}
fn load_backing(bytes: Arc<MmapBytes>, validate: bool) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    header(&bytes, false)?;
    let strides = [21,12,22,12,16,25,1,44,16,20,28,12,12,12,8,12,16,4,4,4,4,4];
    let mut tables = Vec::with_capacity(TABLE_COUNT);
    let mut end = HEADER_SIZE;
    for (i, expected_stride) in strides.into_iter().enumerate() {
        let pos = 128 + i * 16;
        let offset = usize::try_from(u64::read(&bytes[pos..]).unwrap()).map_err(|e| e.to_string())?;
        let count = u32::read(&bytes[pos + 8..]).unwrap() as usize;
        let stride = u32::read(&bytes[pos + 12..]).unwrap() as usize;
        let next = count.checked_mul(stride).and_then(|n| offset.checked_add(n)).ok_or("TGRDCT01 table overflow")?;
        if stride != expected_stride || offset != end || next > bytes.len() { return Err("TGRDCT01 table exceeds remaining payload".into()); }
        let coarse = (count >= 1024 && matches!(i, 0 | 1 | 3 | 4 | 11 | 12 | 14 | 15))
            .then(|| Arc::new(OnceLock::new()));
        tables.push(Table { bytes: Arc::clone(&bytes), offset, count, stride, csr: None, coarse }); end = next;
    }
    if end != bytes.len() { return Err("Unexpected trailing bytes in TGRDCT01".into()); }
    for (csr, section) in [7, 8, 9, 10, 13].into_iter().enumerate() {
        if tables[17 + csr].count != 65_537 { return Err("Invalid compiled BMP row directory".into()); }
        if validate {
            let source = &tables[section];
            let directory = &tables[17 + csr];
            let mut row = 0;
            for cp in 0..=65_536 {
                while row < source.count && source.read::<u32>(row).is_some_and(|v| v < cp) { row += 1; }
                if directory.read::<u32>(cp as usize) != Some(row as u32) { return Err("Invalid compiled BMP row start".into()); }
            }
        }
        tables[section].csr = Some(tables[17 + csr].offset);
    }
    tables.truncate(17);
    let mut t = tables.into_iter();
    let dict = TigerDict::from_mapped(t.by_ref().take(5).collect(), f64::read(&bytes[36..]).unwrap(), u64::read(&bytes[44..]).unwrap() as usize, u64::read(&bytes[52..]).unwrap() as usize, validate)?;
    let lexicon = EnglishLexicon::from_mapped(t.next().unwrap(), t.next().unwrap(), validate)?;
    let lm = ZhLm::from_mapped(t.collect(), bytes[68] != 0, u64::read(&bytes[60..]).unwrap() as usize, validate)?;
    Ok((dict, lexicon, lm))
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
        assert!(l2.has_prefix("gith"));

        assert!(!lm.has_kn_meta() && !lm2.has_kn_meta() && !lm2.has_fivegram());
        assert_eq!((lm2.bigram_count, lm2.trigram_count, lm2.phrase_count), (lm.bigram_count, lm.trigram_count, lm.phrase_count));
        let tail2 = ['写', '代', '\0', '\0'];
        let s1 = lm.score_zh_char('码', ContextToken::Zh('写'), ContextToken::Zh('代'), &tail2, 2, &dict);
        let s2 = lm2.score_zh_char('码', ContextToken::Zh('写'), ContextToken::Zh('代'), &tail2, 2, &d2);
        assert!((s1 - s2).abs() < 1e-12);
        assert!((lm.eos_ln_prob_3g('码', &dict) - lm2.eos_ln_prob_3g('码', &d2)).abs() < 1e-12);
        assert!((lm2.cross_left_bonus(ContextToken::Zh('写')) - lm.cross_left_bonus(ContextToken::Zh('写'))).abs() < 1e-12);
        assert!((lm2.cross_right_bonus(ContextToken::En, '的') - lm.cross_right_bonus(ContextToken::En, '的')).abs() < 1e-12);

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
                assert!((a - b).abs() < 1e-12);
            }
            assert!((lm_kn.eos_ln_prob_3g(ch, &dict) - lm_kn2.eos_ln_prob_3g(ch, &d_kn)).abs() < 1e-12);
        }
        for (ch, p2, p1, tail, tlen) in [
            ('写', ContextToken::Bos, ContextToken::Bos, ['\0'; 4], 0u8),
            ('码', ContextToken::Zh('写'), ContextToken::Zh('代'), tail2, 2u8),
            ('码', ContextToken::Bos, ContextToken::Zh('代'), ['代', '\0', '\0', '\0'], 1u8),
            ('的', ContextToken::Bos, ContextToken::Zh('写'), ['写', '\0', '\0', '\0'], 1u8),
        ] {
            assert!((lm_kn.score_zh_char(ch, p2, p1, &tail, tlen, &dict) - lm_kn2.score_zh_char(ch, p2, p1, &tail, tlen, &d_kn)).abs() < 1e-12);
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
        assert_eq!(mapped.pair_cohesion('丙', '己'), lm.pair_cohesion('丙', '己'));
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
            let exp: Vec<_> = dict.active_entries(code, true).map(|(r, e)| (r, e.ch, e.kind, e.weight)).collect();
            let got: Vec<_> = d2.active_entries(code, true).map(|(r, e)| (r, e.ch, e.kind, e.weight)).collect();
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
