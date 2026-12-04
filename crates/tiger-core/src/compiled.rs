//! Compiled `.tigerdict` (`TGRDCT01`) binary asset encoder and `mmap`-backed decoder
//! (`#![forbid(unsafe_code)]`).
//!
//! Format layout (little-endian):
//! - Header (28 bytes):
//!   - `[0..8]`   Magic: `b"TGRDCT01"`
//!   - `[8..12]`  Version: `u32` (`2`)
//!   - `[12..20]` Payload length in bytes: `u64`
//!   - `[20..28]` FNV-1a 64-bit checksum of payload: `u64`
//! - Payload:
//!   1. `TigerDict` tables (`total_char_weight`, `char_count`, `code_entries`, `char_meta`,
//!      `by_code`, `prefix_map`; `by_char` is reconstructed on load)
//!   2. `EnglishLexicon` entries (trie + length buckets are rebuilt on load)
//!   3. `ZhLm` tables (`phrase_count`, `has_kn_meta`, `char_meta`, `bigrams`, `trigrams`,
//!      `words_short`, `x_left`, `x_right`; optional `FivegramLm` lives in its own `TCSKNM03`
//!      mmap file)

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use tiger_mmap::MmapBytes;
use tiger_types::SpanKind;

use crate::dict::{CharMeta, DictEntry, PrefixCompletion, TigerDict};
use crate::lexicon::{EnEntry, EnglishLexicon};
use crate::lm::{CharLmMeta, ZhLm};

pub const MAGIC: &[u8; 8] = b"TGRDCT01";
pub const VERSION: u32 = 2;
const HEADER_SIZE: usize = 28;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledStats {
    pub file_bytes: usize,
    pub tiger_chars: usize,
    pub en_words: usize,
    pub zh_bigrams: usize,
    pub zh_trigrams: usize,
    pub zh_phrases: usize,
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Serialize `TigerDict`, `EnglishLexicon`, and `ZhLm` (excluding optional `FivegramLm`)
/// into a validated `TGRDCT01` binary file at `path`.
pub fn write_compiled(
    path: &Path,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
) -> Result<CompiledStats, String> {
    let mut payload = Vec::with_capacity(256 * 1024);
    encode_dict(&mut payload, dict)?;
    encode_lexicon(&mut payload, lexicon)?;
    encode_lm(&mut payload, lm)?;

    let checksum = fnv1a64(&payload);
    let payload_len = payload.len() as u64;

    let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&payload);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed creating parent directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }

    fs::write(path, &out)
        .map_err(|e| format!("Failed writing compiled dict {}: {e}", path.display()))?;

    Ok(CompiledStats {
        file_bytes: out.len(),
        tiger_chars: dict.char_count,
        en_words: lexicon.word_count(),
        zh_bigrams: lm.bigram_count,
        zh_trigrams: lm.trigram_count,
        zh_phrases: lm.phrase_count,
    })
}

/// Memory-map a `.tigerdict` (`TGRDCT01`) binary cache, verify magic, version, length, and
/// FNV-1a checksum, and decode `(TigerDict, EnglishLexicon, ZhLm)`.
pub fn load_compiled(path: &Path) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    let mapped = MmapBytes::open_mmap(path)?;
    load_compiled_from_bytes(mapped.as_slice())
}

/// Validate and decode a `TGRDCT01` byte slice directly.
pub fn load_compiled_from_bytes(
    bytes: &[u8],
) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    if bytes.len() < HEADER_SIZE {
        return Err(format!(
            "Truncated TGRDCT01 header: expected at least {HEADER_SIZE} bytes, got {}",
            bytes.len()
        ));
    }
    if &bytes[0..8] != MAGIC {
        return Err("Invalid TGRDCT01 magic header".to_string());
    }

    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != VERSION {
        return Err(format!("Unsupported TGRDCT01 version: {version}"));
    }

    let payload_len = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);
    let expected_checksum = u64::from_le_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
    ]);

    let expected_total = usize::try_from(payload_len)
        .ok()
        .and_then(|len| HEADER_SIZE.checked_add(len))
        .ok_or_else(|| "TGRDCT01 payload length overflow".to_string())?;
    if bytes.len() != expected_total {
        return Err(format!(
            "TGRDCT01 length mismatch: header declares {expected_total} bytes, actual {}",
            bytes.len()
        ));
    }

    let payload = &bytes[HEADER_SIZE..];
    let actual_checksum = fnv1a64(payload);
    if actual_checksum != expected_checksum {
        return Err(format!(
            "TGRDCT01 FNV-1a checksum mismatch: expected 0x{expected_checksum:016x}, got 0x{actual_checksum:016x}"
        ));
    }

    let mut reader = BinReader::new(payload);
    let dict = decode_dict(&mut reader)?;
    let lexicon = decode_lexicon(&mut reader)?;
    let lm = decode_lm(&mut reader)?;

    if reader.remaining() != 0 {
        return Err(format!(
            "Unexpected trailing bytes in TGRDCT01 payload: {} bytes remaining",
            reader.remaining()
        ));
    }

    Ok((dict, lexicon, lm))
}

// ---------------------------------------------------------------------------
// Low-level little-endian binary writer & bounds-checked reader
// ---------------------------------------------------------------------------

#[inline]
fn write_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

#[inline]
fn write_bool(buf: &mut Vec<u8>, v: bool) {
    buf.push(u8::from(v));
}

#[inline]
fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_char(buf: &mut Vec<u8>, c: char) {
    write_u32(buf, c as u32);
}

fn write_len_u32(buf: &mut Vec<u8>, len: usize, label: &str) -> Result<(), String> {
    let n = u32::try_from(len).map_err(|_| format!("{label} exceeds u32::MAX ({len})"))?;
    write_u32(buf, n);
    Ok(())
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> Result<(), String> {
    write_len_u32(buf, s.len(), "string length")?;
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn write_opt_str(buf: &mut Vec<u8>, opt: Option<&str>) -> Result<(), String> {
    match opt {
        Some(s) => {
            write_u8(buf, 1);
            write_str(buf, s)
        }
        None => {
            write_u8(buf, 0);
            Ok(())
        }
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "TGRDCT01 cursor overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "Unexpected EOF in TGRDCT01 payload at offset {} (needed {n} bytes, {} remaining)",
                self.pos,
                self.remaining()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_exact(1)?[0])
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, String> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("Invalid boolean tag in TGRDCT01: {other}")),
        }
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_exact(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_char(&mut self) -> Result<char, String> {
        let cp = self.read_u32()?;
        char::from_u32(cp)
            .ok_or_else(|| format!("Invalid Unicode scalar value in TGRDCT01: 0x{cp:x}"))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_exact(len)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|e| format!("Invalid UTF-8 string in TGRDCT01: {e}"))?;
        Ok(s.to_string())
    }

    fn read_opt_string(&mut self) -> Result<Option<String>, String> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_string()?)),
            other => Err(format!("Invalid Option tag in TGRDCT01: {other}")),
        }
    }
}

#[inline]
fn encode_span_kind(kind: SpanKind) -> u8 {
    match kind {
        SpanKind::Single1 => 0,
        SpanKind::Primary2 => 1,
        SpanKind::Stem2 => 2,
        SpanKind::Primary3 => 3,
        SpanKind::Primary4 => 4,
        SpanKind::Redundant3 => 5,
        SpanKind::Redundant4 => 6,
        SpanKind::EngAuto => 7,
        SpanKind::EngTypo => 8,
        SpanKind::EngCap => 9,
        SpanKind::EngVerbatim => 10,
        SpanKind::PinyinLookup => 11,
        SpanKind::QuickSymbol => 12,
        SpanKind::CustomPhrase => 13,
        SpanKind::IncompleteTail => 14,
    }
}

#[inline]
fn decode_span_kind(tag: u8) -> Result<SpanKind, String> {
    match tag {
        0 => Ok(SpanKind::Single1),
        1 => Ok(SpanKind::Primary2),
        2 => Ok(SpanKind::Stem2),
        3 => Ok(SpanKind::Primary3),
        4 => Ok(SpanKind::Primary4),
        5 => Ok(SpanKind::Redundant3),
        6 => Ok(SpanKind::Redundant4),
        7 => Ok(SpanKind::EngAuto),
        8 => Ok(SpanKind::EngTypo),
        9 => Ok(SpanKind::EngCap),
        10 => Ok(SpanKind::EngVerbatim),
        11 => Ok(SpanKind::PinyinLookup),
        12 => Ok(SpanKind::QuickSymbol),
        13 => Ok(SpanKind::CustomPhrase),
        14 => Ok(SpanKind::IncompleteTail),
        other => Err(format!("Invalid SpanKind tag in TGRDCT01: {other}")),
    }
}

const ENTRY_FLAG_EXPLICIT_SHORT: u8 = 0x01;
const ENTRY_FLAG_CRUISE_ONLY_PREFIX: u8 = 0x02;
const ENTRY_KNOWN_FLAGS: u8 = ENTRY_FLAG_EXPLICIT_SHORT | ENTRY_FLAG_CRUISE_ONLY_PREFIX;

// ---------------------------------------------------------------------------
// Section 1: TigerDict
// ---------------------------------------------------------------------------

fn encode_dict(buf: &mut Vec<u8>, dict: &TigerDict) -> Result<(), String> {
    write_f64(buf, dict.total_char_weight());
    write_u64(buf, dict.char_count as u64);
    write_u64(buf, dict.code_entries as u64);

    // char_meta (sorted by char for deterministic output)
    let mut meta_items: Vec<(char, &CharMeta)> =
        dict.char_meta_map().iter().map(|(&c, m)| (c, m)).collect();
    meta_items.sort_unstable_by_key(|(c, _)| *c);
    write_len_u32(buf, meta_items.len(), "char_meta count")?;
    for (ch, meta) in meta_items {
        write_char(buf, ch);
        write_u64(buf, meta.max_weight);
        write_bool(buf, meta.is_one_jian);
        write_opt_str(buf, meta.one_jian_code.as_deref())?;
        write_opt_str(buf, meta.stem2.as_deref())?;
    }

    // by_code (sorted by code; each bucket preserves its pre-sorted rank order)
    let mut code_buckets: Vec<(&String, &Vec<DictEntry>)> = dict.by_code().iter().collect();
    code_buckets.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    write_len_u32(buf, code_buckets.len(), "by_code count")?;
    for (code, entries) in code_buckets {
        write_str(buf, code)?;
        write_len_u32(buf, entries.len(), "code bucket entry count")?;
        for entry in entries {
            let flags = (if entry.is_explicit_short {
                ENTRY_FLAG_EXPLICIT_SHORT
            } else {
                0
            }) | (if entry.cruise_only_prefix {
                ENTRY_FLAG_CRUISE_ONLY_PREFIX
            } else {
                0
            });
            write_char(buf, entry.ch);
            write_u8(buf, encode_span_kind(entry.kind));
            write_u8(buf, flags);
            write_u64(buf, entry.weight);
            write_u64(buf, entry.file_order as u64);
        }
    }

    // prefix_map (sorted by prefix)
    let mut prefixes: Vec<(&String, &PrefixCompletion)> = dict.prefix_map().iter().collect();
    prefixes.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    write_len_u32(buf, prefixes.len(), "prefix_map count")?;
    for (prefix, comp) in prefixes {
        write_str(buf, prefix)?;
        write_char(buf, comp.ch);
        write_u64(buf, comp.weight);
    }

    Ok(())
}

fn decode_dict(r: &mut BinReader<'_>) -> Result<TigerDict, String> {
    let total_char_weight = r.read_f64()?;
    let char_count = usize::try_from(r.read_u64()?)
        .map_err(|_| "char_count exceeds usize::MAX".to_string())?;
    let code_entries = usize::try_from(r.read_u64()?)
        .map_err(|_| "code_entries exceeds usize::MAX".to_string())?;

    let meta_len = r.read_u32()? as usize;
    let mut char_meta = HashMap::with_capacity(meta_len);
    for _ in 0..meta_len {
        let ch = r.read_char()?;
        let max_weight = r.read_u64()?;
        let is_one_jian = r.read_bool()?;
        let one_jian_code = r.read_opt_string()?;
        let stem2 = r.read_opt_string()?;
        char_meta.insert(
            ch,
            CharMeta {
                max_weight,
                is_one_jian,
                one_jian_code,
                stem2,
            },
        );
    }

    let bucket_len = r.read_u32()? as usize;
    let mut by_code = HashMap::with_capacity(bucket_len);
    for _ in 0..bucket_len {
        let code = r.read_string()?;
        let entry_len = r.read_u32()? as usize;
        let mut entries = Vec::with_capacity(entry_len);
        for _ in 0..entry_len {
            let ch = r.read_char()?;
            let kind = decode_span_kind(r.read_u8()?)?;
            let flags = r.read_u8()?;
            if (flags & !ENTRY_KNOWN_FLAGS) != 0 {
                return Err(format!("Invalid DictEntry flags in TGRDCT01: 0x{flags:02x}"));
            }
            let is_explicit_short = (flags & ENTRY_FLAG_EXPLICIT_SHORT) != 0;
            let cruise_only_prefix = (flags & ENTRY_FLAG_CRUISE_ONLY_PREFIX) != 0;
            let weight = r.read_u64()?;
            let file_order = usize::try_from(r.read_u64()?)
                .map_err(|_| "file_order exceeds usize::MAX".to_string())?;
            entries.push(DictEntry {
                ch,
                kind,
                is_explicit_short,
                cruise_only_prefix,
                weight,
                file_order,
            });
        }
        by_code.insert(code, entries);
    }

    let prefix_len = r.read_u32()? as usize;
    let mut prefix_map = HashMap::with_capacity(prefix_len);
    for _ in 0..prefix_len {
        let prefix = r.read_string()?;
        let ch = r.read_char()?;
        let weight = r.read_u64()?;
        prefix_map.insert(prefix, PrefixCompletion { ch, weight });
    }

    Ok(TigerDict::from_compiled_parts(
        by_code,
        char_meta,
        prefix_map,
        total_char_weight,
        char_count,
        code_entries,
    ))
}

// ---------------------------------------------------------------------------
// Section 2: EnglishLexicon
// ---------------------------------------------------------------------------

fn encode_lexicon(buf: &mut Vec<u8>, lexicon: &EnglishLexicon) -> Result<(), String> {
    let entries = lexicon.entries();
    write_len_u32(buf, entries.len(), "en_lexicon entry count")?;
    for entry in entries {
        write_str(buf, &entry.lower)?;
        write_str(buf, &entry.surface)?;
        write_f64(buf, entry.log_prob);
        write_bool(buf, entry.is_tech);
    }
    Ok(())
}

fn decode_lexicon(r: &mut BinReader<'_>) -> Result<EnglishLexicon, String> {
    let count = r.read_u32()? as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let lower = r.read_string()?;
        let surface = r.read_string()?;
        let log_prob = r.read_f64()?;
        let is_tech = r.read_bool()?;
        entries.push(EnEntry {
            lower,
            surface,
            log_prob,
            is_tech,
        });
    }
    Ok(EnglishLexicon::from_entries(entries))
}

// ---------------------------------------------------------------------------
// Section 3: ZhLm (excluding optional FivegramLm)
// ---------------------------------------------------------------------------

fn encode_char_f64_map(
    buf: &mut Vec<u8>,
    map: &HashMap<char, f64>,
    label: &str,
) -> Result<(), String> {
    let mut items: Vec<(char, f64)> = map.iter().map(|(&c, &v)| (c, v)).collect();
    items.sort_unstable_by_key(|(c, _)| *c);
    write_len_u32(buf, items.len(), label)?;
    for (c, v) in items {
        write_char(buf, c);
        write_f64(buf, v);
    }
    Ok(())
}

fn decode_char_f64_map(r: &mut BinReader<'_>) -> Result<HashMap<char, f64>, String> {
    let count = r.read_u32()? as usize;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let c = r.read_char()?;
        let v = r.read_f64()?;
        map.insert(c, v);
    }
    Ok(map)
}

fn encode_lm(buf: &mut Vec<u8>, lm: &ZhLm) -> Result<(), String> {
    write_u64(buf, lm.phrase_count as u64);
    write_bool(buf, lm.has_kn_meta());

    let mut char_meta: Vec<(char, CharLmMeta)> =
        lm.char_meta_map().iter().map(|(&c, &m)| (c, m)).collect();
    char_meta.sort_unstable_by_key(|(c, _)| *c);
    write_len_u32(buf, char_meta.len(), "zh_char_meta count")?;
    for (c, m) in char_meta {
        write_char(buf, c);
        write_f64(buf, m.ln_true_u);
        write_f64(buf, m.ln_kn_u);
        write_f64(buf, m.ln_bow1);
        write_f64(buf, m.ln_bos_bi);
        write_f64(buf, m.ln_eos);
    }

    let mut bigrams: Vec<((char, char), f64)> =
        lm.bigrams().iter().map(|(&k, &v)| (k, v)).collect();
    bigrams.sort_unstable_by_key(|(k, _)| *k);
    write_len_u32(buf, bigrams.len(), "zh_bigrams count")?;
    for ((c1, c2), v) in bigrams {
        write_char(buf, c1);
        write_char(buf, c2);
        write_f64(buf, v);
    }

    let mut trigrams: Vec<((char, char, char), f64)> =
        lm.trigrams().iter().map(|(&k, &v)| (k, v)).collect();
    trigrams.sort_unstable_by_key(|(k, _)| *k);
    write_len_u32(buf, trigrams.len(), "zh_trigrams count")?;
    for ((c1, c2, c3), v) in trigrams {
        write_char(buf, c1);
        write_char(buf, c2);
        write_char(buf, c3);
        write_f64(buf, v);
    }

    let mut words: Vec<([char; 5], f64)> =
        lm.words_short().iter().map(|(&k, &v)| (k, v)).collect();
    words.sort_unstable_by_key(|(k, _)| *k);
    write_len_u32(buf, words.len(), "zh_words_short count")?;
    for (key, v) in words {
        let len = key.iter().take_while(|&&c| c != '\0').count();
        write_u8(buf, len as u8);
        for &c in &key[..len] {
            write_char(buf, c);
        }
        write_f64(buf, v);
    }

    encode_char_f64_map(buf, lm.x_left(), "zh_x_left count")?;
    encode_char_f64_map(buf, lm.x_right(), "zh_x_right count")?;

    Ok(())
}

fn decode_lm(r: &mut BinReader<'_>) -> Result<ZhLm, String> {
    let phrase_count = usize::try_from(r.read_u64()?)
        .map_err(|_| "phrase_count exceeds usize::MAX".to_string())?;
    let has_kn_meta = r.read_bool()?;

    let char_meta_len = r.read_u32()? as usize;
    let mut char_meta = HashMap::with_capacity(char_meta_len);
    for _ in 0..char_meta_len {
        let c = r.read_char()?;
        let ln_true_u = r.read_f64()?;
        let ln_kn_u = r.read_f64()?;
        let ln_bow1 = r.read_f64()?;
        let ln_bos_bi = r.read_f64()?;
        let ln_eos = r.read_f64()?;
        char_meta.insert(
            c,
            CharLmMeta {
                ln_true_u,
                ln_kn_u,
                ln_bow1,
                ln_bos_bi,
                ln_eos,
            },
        );
    }

    let bigram_len = r.read_u32()? as usize;
    let mut bigrams = HashMap::with_capacity(bigram_len);
    for _ in 0..bigram_len {
        let c1 = r.read_char()?;
        let c2 = r.read_char()?;
        let v = r.read_f64()?;
        bigrams.insert((c1, c2), v);
    }

    let trigram_len = r.read_u32()? as usize;
    let mut trigrams = HashMap::with_capacity(trigram_len);
    for _ in 0..trigram_len {
        let c1 = r.read_char()?;
        let c2 = r.read_char()?;
        let c3 = r.read_char()?;
        let v = r.read_f64()?;
        trigrams.insert((c1, c2, c3), v);
    }

    let words_len = r.read_u32()? as usize;
    let mut words_short = HashMap::with_capacity(words_len);
    for _ in 0..words_len {
        let klen = r.read_u8()? as usize;
        if klen > 5 {
            return Err(format!("Invalid words_short key length in TGRDCT01: {klen}"));
        }
        let mut key = ['\0'; 5];
        for slot in key.iter_mut().take(klen) {
            *slot = r.read_char()?;
        }
        let v = r.read_f64()?;
        words_short.insert(key, v);
    }

    let x_left = decode_char_f64_map(r)?;
    let x_right = decode_char_f64_map(r)?;

    Ok(ZhLm::from_compiled_parts(
        char_meta,
        has_kn_meta,
        bigrams,
        trigrams,
        words_short,
        x_left,
        x_right,
        phrase_count,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::ContextToken;

    const SAMPLE_DICT_YAML: &str = "\
name: tigress
version: \"2026.08.14\"
columns:
  - text
  - weight
  - code
  - stem
...
的\t10359470\tu\tun
的\t256\tuni
的\t256\tunid
不\t3217018\tc\tcb
不\t256\tcb
层\t61523\tcb
写\t109315\twf
写\t256\twfa
写\t256\twfaf
代\t249263\tjp
码\t19839\tmn
";

    const SAMPLE_EN_TSV: &str = "\
# lower_key\tsurface\tlog_prob\tis_tech
rust\trust\t-7.6\t1
github\tGitHub\t-7.2\t1
review\treview\t-6.9\t1
";

    const SAMPLE_LM_TSV: &str = "\
U\t的\t-3.2
U\t写\t-7.3
U\t代\t-6.8
U\t码\t-7.8
B\t代码\t-0.9
T\t写代码\t-1.4
W\t代码\t2.0
W\t超级长词测试六字\t1.5
X\tL\t写\t0.9
X\tR\t的\t1.0
";

    const SAMPLE_LM_KN_TSV: &str = "\
U\t的\t-3.2\t-4.1\t-0.85\t-5.5\t-2.1
U\t写\t-7.3\t-8.0\t-1.15\t-6.2\t-3.8
U\t代\t-6.8\t-7.6\t-0.95\t-6.9\t-4.2
U\t码\t-7.8\t-8.4\t-1.25\t-8.1\t-2.9
B\t代码\t-0.9
T\t写代码\t-1.4
W\t代码\t2.0
W\t超级长词测试六字\t1.5
X\tL\t写\t0.9
X\tR\t的\t1.0
";

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "tiger_compiled_{name}_{}.tigerdict",
            std::process::id()
        ));
        p
    }

    #[test]
    fn test_compiled_roundtrip_via_mmap() {
        let dict = TigerDict::from_yaml(SAMPLE_DICT_YAML).expect("dict parse");
        let lexicon = EnglishLexicon::from_tsv(SAMPLE_EN_TSV);
        let lm = ZhLm::from_tsv(SAMPLE_LM_TSV);

        let path = temp_path("roundtrip");
        let stats = write_compiled(&path, &dict, &lexicon, &lm).expect("write_compiled");
        assert!(stats.file_bytes > HEADER_SIZE);
        assert_eq!(stats.tiger_chars, dict.char_count);
        assert_eq!(stats.en_words, lexicon.word_count());
        assert_eq!(stats.zh_bigrams, lm.bigram_count);
        assert_eq!(stats.zh_trigrams, lm.trigram_count);
        assert_eq!(stats.zh_phrases, lm.phrase_count);

        let (d2, l2, lm2) = load_compiled(&path).expect("load_compiled");
        let _ = fs::remove_file(&path);

        // Verify TigerDict equivalence
        assert_eq!(d2.char_count, dict.char_count);
        assert_eq!(d2.code_entries, dict.code_entries);
        assert_eq!(
            d2.lookup_char_info('的', true).unwrap().codes.len(),
            dict.lookup_char_info('的', true).unwrap().codes.len()
        );
        assert_eq!(
            d2.optimal_sentence_code('不', false),
            dict.optimal_sentence_code('不', false)
        );
        assert_eq!(
            d2.best_prefix_completion("w").map(|c| (c.ch, c.weight)),
            dict.best_prefix_completion("w").map(|c| (c.ch, c.weight))
        );
        assert!(
            (d2.fallback_unigram_ln_prob('写') - dict.fallback_unigram_ln_prob('写')).abs()
                < 1e-12
        );

        // Verify EnglishLexicon equivalence (including rebuilt trie & typo recovery)
        assert_eq!(l2.word_count(), lexicon.word_count());
        assert_eq!(l2.exact("github").map(|e| e.surface.as_str()), Some("GitHub"));
        assert!(l2.has_prefix("gith"));
        let typos = l2.typo_candidates("reivew", 3);
        assert_eq!(typos.first().map(|(e, _)| e.lower.as_str()), Some("review"));

        // Verify ZhLm equivalence (3-col legacy)
        assert!(!lm.has_kn_meta());
        assert!(!lm2.has_kn_meta());
        assert_eq!(lm2.bigram_count, lm.bigram_count);
        assert_eq!(lm2.trigram_count, lm.trigram_count);
        assert_eq!(lm2.phrase_count, lm.phrase_count);
        assert!(!lm2.has_fivegram());
        let s1 = lm.score_zh_char(
            '码',
            ContextToken::Zh('写'),
            ContextToken::Zh('代'),
            &['写', '代', '\0', '\0'],
            2,
            &dict,
        );
        let s2 = lm2.score_zh_char(
            '码',
            ContextToken::Zh('写'),
            ContextToken::Zh('代'),
            &['写', '代', '\0', '\0'],
            2,
            &d2,
        );
        assert!((s1 - s2).abs() < 1e-12);
        assert!((lm.eos_ln_prob_3g('码', &dict) - lm2.eos_ln_prob_3g('码', &d2)).abs() < 1e-12);
        assert!(
            (lm2.cross_left_bonus(ContextToken::Zh('写'))
                - lm.cross_left_bonus(ContextToken::Zh('写')))
            .abs()
                < 1e-12
        );
        assert!(
            (lm2.cross_right_bonus(ContextToken::En, '的')
                - lm.cross_right_bonus(ContextToken::En, '的'))
            .abs()
                < 1e-12
        );

        // Verify 7-col KN ZhLm round-trip parity (< 1e-12)
        let lm_kn = ZhLm::from_tsv(SAMPLE_LM_KN_TSV);
        assert!(lm_kn.has_kn_meta());
        let kn_path = temp_path("roundtrip_kn");
        write_compiled(&kn_path, &dict, &lexicon, &lm_kn).expect("write_compiled kn");
        let (d_kn, _, lm_kn2) = load_compiled(&kn_path).expect("load_compiled kn");
        let _ = fs::remove_file(&kn_path);

        assert!(lm_kn2.has_kn_meta());
        assert_eq!(lm_kn2.bigram_count, lm_kn.bigram_count);
        assert_eq!(lm_kn2.trigram_count, lm_kn.trigram_count);
        assert_eq!(lm_kn2.phrase_count, lm_kn.phrase_count);
        for ch in ['的', '写', '代', '码', '不'] {
            let m1 = lm_kn.char_lm_meta(ch, &dict);
            let m2 = lm_kn2.char_lm_meta(ch, &d_kn);
            assert!((m1.ln_true_u - m2.ln_true_u).abs() < 1e-12);
            assert!((m1.ln_kn_u - m2.ln_kn_u).abs() < 1e-12);
            assert!((m1.ln_bow1 - m2.ln_bow1).abs() < 1e-12);
            assert!((m1.ln_bos_bi - m2.ln_bos_bi).abs() < 1e-12);
            assert!((m1.ln_eos - m2.ln_eos).abs() < 1e-12);
            assert!(
                (lm_kn.eos_ln_prob_3g(ch, &dict) - lm_kn2.eos_ln_prob_3g(ch, &d_kn)).abs() < 1e-12
            );
        }
        // BOS, observed trigram, observed bigram, and unobserved backoff parity
        let cases = [
            ('写', ContextToken::Bos, ContextToken::Bos, ['\0'; 4], 0u8),
            (
                '码',
                ContextToken::Zh('写'),
                ContextToken::Zh('代'),
                ['写', '代', '\0', '\0'],
                2u8,
            ),
            (
                '码',
                ContextToken::Bos,
                ContextToken::Zh('代'),
                ['代', '\0', '\0', '\0'],
                1u8,
            ),
            (
                '的',
                ContextToken::Bos,
                ContextToken::Zh('写'),
                ['写', '\0', '\0', '\0'],
                1u8,
            ),
        ];
        for (ch, prev2, prev1, tail, tlen) in cases {
            let a = lm_kn.score_zh_char(ch, prev2, prev1, &tail, tlen, &dict);
            let b = lm_kn2.score_zh_char(ch, prev2, prev1, &tail, tlen, &d_kn);
            assert!((a - b).abs() < 1e-12, "KN score mismatch for {ch}: {a} vs {b}");
        }

        // Verify `cruise_only_prefix` bitflag round-trips through TGRDCT01 mmap
        let mut cruise_yaml = String::from("...\n");
        for rank in 1..=3505usize {
            let ch = char::from_u32(0x4E00 + rank as u32).unwrap();
            let w = 50_000usize - rank;
            cruise_yaml.push_str(&format!("{ch}\t{w}\txyzw\n"));
        }
        let cruise_dict = TigerDict::from_yaml(&cruise_yaml).expect("cruise dict");
        let cruise_path = temp_path("cruise_flag");
        write_compiled(&cruise_path, &cruise_dict, &lexicon, &lm).expect("write cruise dict");
        let (cd2, _, _) = load_compiled(&cruise_path).expect("load cruise dict");
        let _ = fs::remove_file(&cruise_path);

        let ch_3500 = char::from_u32(0x4E00 + 3500).unwrap();
        let ch_3501 = char::from_u32(0x4E00 + 3501).unwrap();
        let xy_entries = cd2.by_code().get("xy").expect("xy bucket");
        assert!(
            !xy_entries
                .iter()
                .find(|e| e.ch == ch_3500)
                .unwrap()
                .cruise_only_prefix
        );
        assert!(
            xy_entries
                .iter()
                .find(|e| e.ch == ch_3501)
                .unwrap()
                .cruise_only_prefix
        );
        assert_eq!(cd2.lookup_char_info(ch_3501, false).unwrap().codes.len(), 1);
        assert!(cd2
            .lookup_char_info(ch_3501, true)
            .unwrap()
            .codes
            .iter()
            .any(|b| b.code == "xy"));
    }

    #[test]
    fn test_compiled_validation_errors() {
        let dict = TigerDict::from_yaml(SAMPLE_DICT_YAML).expect("dict parse");
        let lexicon = EnglishLexicon::from_tsv(SAMPLE_EN_TSV);
        let lm = ZhLm::from_tsv(SAMPLE_LM_TSV);

        let path = temp_path("validate");
        write_compiled(&path, &dict, &lexicon, &lm).expect("write_compiled");
        let valid_bytes = fs::read(&path).expect("read compiled");
        let _ = fs::remove_file(&path);

        // 1. Bad magic
        let mut bad_magic = valid_bytes.clone();
        bad_magic[0] = b'X';
        assert!(load_compiled_from_bytes(&bad_magic)
            .err()
            .expect("bad magic should fail")
            .contains("magic"));

        // 2. Bad version
        let mut bad_ver = valid_bytes.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(load_compiled_from_bytes(&bad_ver)
            .err()
            .expect("bad version should fail")
            .contains("version"));

        // 3. Truncated payload / length mismatch
        let truncated = &valid_bytes[..valid_bytes.len() - 1];
        assert!(load_compiled_from_bytes(truncated)
            .err()
            .expect("truncated payload should fail")
            .contains("length mismatch"));

        // 4. Corrupted payload byte -> checksum mismatch
        let mut bad_crc = valid_bytes.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xff;
        assert!(load_compiled_from_bytes(&bad_crc)
            .err()
            .expect("corrupted checksum should fail")
            .contains("checksum mismatch"));
    }
}
