use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use tiger_types::CustomPhraseEntry;

use crate::{PinyinCandidate, RootEntry, SymbolCandidate};

/// Shared immutable byte buffer (e.g. `Arc<MmapBytes>` or `Arc<Vec<u8>>`) enabling zero-copy
/// companion reads straight out of a compiled `core.tigerdict` v5 mapping without crate coupling.
pub type SharedBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

#[derive(Clone)]
struct SharedSlice {
    bytes: SharedBytes,
    offset: usize,
    len: usize,
}

impl SharedSlice {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &(*self.bytes).as_ref()[self.offset..self.offset + self.len]
    }
}

impl fmt::Debug for SharedSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSlice")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

const COMP_MAGIC: &[u8; 8] = b"TGRCMP01";
const COMP_VERSION: u32 = 1;
const COMP_SECTION_COUNT: usize = 15;
const COMP_SOURCE_HASHES_OFFSET: usize = 32;
const COMP_SECTIONS_OFFSET: usize = COMP_SOURCE_HASHES_OFFSET + 24;
const COMP_HEADER_SIZE: usize = COMP_SECTIONS_OFFSET + COMP_SECTION_COUNT * 8;
const MAX_COMP_INDEX_COUNT: u32 = 0x00FF_FFFF;

const FLAG_HAS_ROOTS: u32 = 1 << 0;
const FLAG_HAS_PINYIN: u32 = 1 << 1;
const FLAG_HAS_QUICK_SYMBOLS: u32 = 1 << 2;

const ROOT_BLOCK: usize = 32;
const PY_BLOCK: usize = 16;
const ABBR_BLOCK: usize = 32;

const CODE24_MAX: u32 = 27 * 27 * 27 * 27; // 531_441
const ROOT_TAG_MOD: u32 = 31;
const ROOT_FALLBACK_SENTINEL: u32 = 0x00FF_FFFF;
const SHORT_FALLBACK_BIT: u32 = 0x0080_0000;
const TOK_1B_CUTOFF: u16 = 240;
const TOK_2B_LIMIT: u16 = TOK_1B_CUTOFF + 15 * 256; // 4080

const OV_ROOTS: u8 = 1 << 0;
const OV_PINYIN: u8 = 1 << 1;
const OV_SYMBOLS: u8 = 1 << 2;
const OV_ALL: u8 = OV_ROOTS | OV_PINYIN | OV_SYMBOLS;

#[derive(Debug, Clone)]
struct PinyinRecord {
    pinyin: TextRange,
    text: TextRange,
    weight: u64,
    tone_pinyin: TextRange,
    char_len: u16,
}

#[derive(Debug, Clone, Copy)]
struct TextRange {
    start: u32,
    len: u32,
}
impl TextRange {
    fn insert(arena: &mut String, text: &str) -> Self {
        let range = Self {
            start: u32::try_from(arena.len()).expect("companion arena exceeds 4 GiB"),
            len: u32::try_from(text.len()).expect("companion text exceeds 4 GiB"),
        };
        arena.push_str(text);
        range
    }
    fn get(self, arena: &str) -> &str {
        &arena[self.start as usize..self.start as usize + self.len as usize]
    }
}
impl PinyinRecord {
    fn pinyin<'a>(&self, arena: &'a str) -> &'a str {
        self.pinyin.get(arena)
    }
    fn text<'a>(&self, arena: &'a str) -> &'a str {
        self.text.get(arena)
    }
    fn tone_pinyin<'a>(&self, arena: &'a str) -> &'a str {
        self.tone_pinyin.get(arena)
    }
}

#[derive(Debug, Clone)]
struct QuickSymbolRecord {
    trigger: String,
    surface: String,
    label: String,
    sort_order: i32,
}

/// Disk assets stay unopened until a companion feature is requested. Compiled v5
/// `core.tigerdict` files embed zero-copy `TGRCMP01` tables so startup and lookups
/// never parse TSVs or materialize 100k-entry `HashMap`s unless overridden on disk.
#[derive(Debug, Clone)]
pub struct CompanionAssets {
    embedded: Option<Arc<MappedCompanion>>,
    data_dir: Option<PathBuf>,
    override_mask: u8,
    parsed: OnceLock<ParsedCompanion>,
    counts: OnceLock<(usize, usize)>,
}

impl CompanionAssets {
    pub fn empty() -> Self {
        Self::initialized(ParsedCompanion::empty())
    }

    pub fn from_strs(roots: &str, symbols: &str, pinyin: &str) -> Self {
        Self::initialized(ParsedCompanion::from_strs(roots, symbols, pinyin))
    }

    /// Build from in-memory TSV overrides, falling back to `embedded` for any empty TSV string.
    pub fn from_strs_with_fallback(
        roots: &str,
        symbols: &str,
        pinyin: &str,
        embedded: Option<CompanionAssets>,
    ) -> Self {
        let ov_roots = !roots.is_empty();
        let ov_pinyin = !pinyin.is_empty();
        let ov_symbols = !symbols.is_empty();
        let override_mask = (u8::from(ov_roots) * OV_ROOTS)
            | (u8::from(ov_pinyin) * OV_PINYIN)
            | (u8::from(ov_symbols) * OV_SYMBOLS);
        let emb = embedded.and_then(|c| c.embedded);
        if override_mask == 0 {
            if let Some(mc) = emb {
                let counts = (mc.pinyin_count, mc.quick_symbol_count);
                return Self {
                    embedded: Some(mc),
                    data_dir: None,
                    override_mask: 0,
                    parsed: OnceLock::new(),
                    counts: OnceLock::from(counts),
                };
            }
            return Self::empty();
        }
        let parsed = ParsedCompanion::from_strs(roots, symbols, pinyin);
        let pinyin_cnt = if ov_pinyin {
            parsed.pinyin_entries.len()
        } else {
            emb.as_ref().map_or(0, |m| m.pinyin_count)
        };
        let sym_cnt = if ov_symbols {
            parsed.quick_symbols.len()
        } else {
            emb.as_ref()
                .map_or_else(|| default_quick_symbols().len(), |m| m.quick_symbol_count)
        };
        Self {
            embedded: emb,
            data_dir: None,
            override_mask,
            parsed: OnceLock::from(parsed),
            counts: OnceLock::from((pinyin_cnt, sym_cnt)),
        }
    }

    fn initialized(parsed: ParsedCompanion) -> Self {
        let counts = (parsed.pinyin_entries.len(), parsed.quick_symbols.len());
        Self {
            embedded: None,
            data_dir: None,
            override_mask: OV_ALL,
            parsed: OnceLock::from(parsed),
            counts: OnceLock::from(counts),
        }
    }

    pub fn load_from_dir(data_dir: &Path) -> Self {
        Self {
            embedded: None,
            data_dir: Some(data_dir.to_path_buf()),
            override_mask: OV_ALL,
            parsed: OnceLock::new(),
            counts: OnceLock::new(),
        }
    }

    pub fn load_from_dir_with_counts(data_dir: &Path, pinyin: usize, symbols: usize) -> Self {
        if pinyin == 0 && data_dir.join("pinyin_lookup.tsv").is_file() {
            return Self::load_from_dir(data_dir);
        }
        Self {
            embedded: None,
            data_dir: Some(data_dir.to_path_buf()),
            override_mask: OV_ALL,
            parsed: OnceLock::new(),
            counts: OnceLock::from((pinyin, symbols)),
        }
    }

    /// Mount zero-copy `TGRCMP01` companion tables directly from a shared backing buffer.
    pub fn from_compiled_slice(
        bytes: SharedBytes,
        offset: usize,
        len: usize,
        validate: bool,
    ) -> Result<Self, String> {
        let backing = (*bytes).as_ref();
        let end = offset
            .checked_add(len)
            .ok_or_else(|| "TGRCMP01 slice offset overflow".to_string())?;
        if end > backing.len() {
            return Err("TGRCMP01 slice out of bounds".into());
        }
        let mc = Arc::new(MappedCompanion::from_slice(
            SharedSlice { bytes, offset, len },
            validate,
        )?);
        let counts = (mc.pinyin_count, mc.quick_symbol_count);
        Ok(Self {
            embedded: Some(mc),
            data_dir: None,
            override_mask: 0,
            parsed: OnceLock::new(),
            counts: OnceLock::from(counts),
        })
    }

    /// Use any companion `.tsv` files present on disk in `data_dir` whose content differs from
    /// the embedded per-file hashes as overrides, keeping embedded zero-copy tables for any
    /// absent or byte-identical `.tsv` file.
    pub fn with_disk_overrides(data_dir: &Path, embedded: Option<CompanionAssets>) -> Self {
        let emb_hashes = embedded
            .as_ref()
            .and_then(|c| c.embedded.as_ref())
            .map_or([0u64; 3], |m| m.source_hashes);
        let needs_override = |name: &str, emb_hash: u64| -> bool {
            let Some(disk_hash) = hash_file_nonzero(&data_dir.join(name)) else {
                return false;
            };
            !(emb_hash != 0 && disk_hash == emb_hash)
        };
        let ov_roots = needs_override("tiger_roots.tsv", emb_hashes[0]);
        let ov_pinyin = needs_override("pinyin_lookup.tsv", emb_hashes[1]);
        let ov_symbols = needs_override("quick_symbols.tsv", emb_hashes[2]);
        let override_mask = (u8::from(ov_roots) * OV_ROOTS)
            | (u8::from(ov_pinyin) * OV_PINYIN)
            | (u8::from(ov_symbols) * OV_SYMBOLS);
        if override_mask == 0 {
            return embedded.unwrap_or_else(|| Self::load_from_dir(data_dir));
        }
        let emb = embedded.and_then(|c| c.embedded);
        Self {
            embedded: emb,
            data_dir: Some(data_dir.to_path_buf()),
            override_mask,
            parsed: OnceLock::new(),
            counts: OnceLock::new(),
        }
    }

    /// Non-zero FNV-1a content hash for raw companion TSV bytes (always `>= 1`).
    pub fn content_hash(bytes: &[u8]) -> u64 {
        hash_bytes_nonzero(bytes)
    }

    /// Streaming non-zero FNV-1a content hash of a companion file on disk, or `None` if absent.
    pub fn file_content_hash(path: &Path) -> Option<u64> {
        hash_file_nonzero(path)
    }

    /// Returns the raw zero-copy `TGRCMP01` bytes when backed purely by an embedded blob with
    /// no active overrides.
    pub fn compiled_bytes(&self) -> Option<&[u8]> {
        if self.override_mask == 0 {
            self.embedded.as_ref().map(|m| m.data.as_slice())
        } else {
            None
        }
    }

    /// Returns the per-file `[roots, pinyin, symbols]` content hashes from the embedded
    /// `TGRCMP01` header when backed purely by an embedded blob with no active overrides.
    pub fn embedded_source_hashes(&self) -> Option<[u64; 3]> {
        if self.override_mask == 0 {
            self.embedded.as_ref().map(|m| m.source_hashes)
        } else {
            None
        }
    }

    /// Encode raw TSV contents into a compact zero-copy `TGRCMP01` binary blob, returning
    /// `(blob_bytes, pinyin_entry_count, quick_symbol_count)`.
    pub fn encode_from_strs(
        roots_tsv: &str,
        quick_symbols_tsv: &str,
        pinyin_tsv: &str,
    ) -> Result<(Vec<u8>, usize, usize), String> {
        let source_hashes = [
            if roots_tsv.is_empty() { 0 } else { hash_bytes_nonzero(roots_tsv.as_bytes()) },
            if pinyin_tsv.is_empty() { 0 } else { hash_bytes_nonzero(pinyin_tsv.as_bytes()) },
            if quick_symbols_tsv.is_empty() {
                0
            } else {
                hash_bytes_nonzero(quick_symbols_tsv.as_bytes())
            },
        ];
        encode_companion_blob(roots_tsv, quick_symbols_tsv, pinyin_tsv, source_hashes)
    }

    /// Encode raw TSV contents with explicit per-file `[roots, pinyin, symbols]` content hashes.
    pub fn encode_from_strs_with_hashes(
        roots_tsv: &str,
        quick_symbols_tsv: &str,
        pinyin_tsv: &str,
        source_hashes: [u64; 3],
    ) -> Result<(Vec<u8>, usize, usize), String> {
        encode_companion_blob(roots_tsv, quick_symbols_tsv, pinyin_tsv, source_hashes)
    }

    fn parsed(&self) -> &ParsedCompanion {
        self.parsed.get_or_init(|| {
            let dir = self
                .data_dir
                .as_deref()
                .expect("uninitialized in-memory companion");
            let read = |flag: u8, name: &str| {
                if self.override_mask & flag != 0 {
                    fs::read_to_string(dir.join(name)).unwrap_or_default()
                } else {
                    String::new()
                }
            };
            ParsedCompanion::from_strs(
                &read(OV_ROOTS, "tiger_roots.tsv"),
                &read(OV_SYMBOLS, "quick_symbols.tsv"),
                &read(OV_PINYIN, "pinyin_lookup.tsv"),
            )
        })
    }

    fn counts(&self) -> (usize, usize) {
        *self.counts.get_or_init(|| {
            let dir = self
                .data_dir
                .as_deref()
                .expect("uninitialized in-memory companion");
            let pinyin = if self.override_mask & OV_PINYIN != 0 {
                count_records(&dir.join("pinyin_lookup.tsv"), true)
            } else {
                self.embedded.as_ref().map_or(0, |m| m.pinyin_count)
            };
            let symbols = if self.override_mask & OV_SYMBOLS != 0 {
                let s = count_records(&dir.join("quick_symbols.tsv"), false);
                if s == 0 { default_quick_symbols().len() } else { s }
            } else {
                self.embedded
                    .as_ref()
                    .map_or_else(|| default_quick_symbols().len(), |m| m.quick_symbol_count)
            };
            (pinyin, symbols)
        })
    }

    pub fn pinyin_entry_count(&self) -> usize {
        self.counts().0
    }
    pub fn quick_symbol_count(&self) -> usize {
        self.counts().1
    }

    pub fn root_info(&self, ch: char) -> Option<RootEntry> {
        if self.override_mask & OV_ROOTS == 0 {
            return self.embedded.as_ref().and_then(|m| m.root_info(ch));
        }
        self.parsed().root_info(ch).cloned()
    }

    pub fn format_tiger_annotation(&self, text: &str) -> String {
        if self.override_mask & OV_ROOTS == 0 {
            return self
                .embedded
                .as_ref()
                .map_or_else(String::new, |m| m.format_tiger_annotation(text));
        }
        self.parsed().format_tiger_annotation(text)
    }

    pub fn lookup_pinyin(&self, query: &str, limit: usize) -> Vec<PinyinCandidate> {
        if self.override_mask & OV_PINYIN == 0 {
            return self.embedded.as_ref().map_or_else(Vec::new, |m| {
                m.lookup_pinyin_impl(query, limit, limit, |t| self.format_tiger_annotation(t))
            });
        }
        self.parsed()
            .lookup_pinyin_impl(query, limit, limit, |t| self.format_tiger_annotation(t))
    }

    pub fn lookup_pinyin_all_exact(
        &self,
        query: &str,
        fallback_limit: usize,
    ) -> Vec<PinyinCandidate> {
        if self.override_mask & OV_PINYIN == 0 {
            return self.embedded.as_ref().map_or_else(Vec::new, |m| {
                m.lookup_pinyin_impl(query, usize::MAX, fallback_limit, |t| {
                    self.format_tiger_annotation(t)
                })
            });
        }
        self.parsed().lookup_pinyin_impl(query, usize::MAX, fallback_limit, |t| {
            self.format_tiger_annotation(t)
        })
    }

    pub fn lookup_symbols(
        &self,
        trigger: &str,
        custom: &[CustomPhraseEntry],
        limit: usize,
    ) -> Vec<SymbolCandidate> {
        if self.override_mask & OV_SYMBOLS == 0 {
            if let Some(m) = &self.embedded {
                return m.lookup_symbols(trigger, custom, limit);
            }
            return ParsedCompanion::empty().lookup_symbols(trigger, custom, limit);
        }
        self.parsed().lookup_symbols(trigger, custom, limit)
    }

    pub fn expand_macros(template: &str) -> String {
        expand_macros_now(template)
    }
}

fn count_records(path: &Path, pinyin: bool) -> usize {
    let Ok(file) = fs::File::open(path) else { return 0 };
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut count = 0;
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Err(_) => return 0,
            Ok(_) => {}
        }
        let row = line
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..]);
        if row.is_empty() || row.starts_with('#') {
            continue;
        }
        let mut parts = row.split('\t');
        if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
            let b = if pinyin {
                b.trim().trim_start_matches('\u{feff}')
            } else {
                b.trim_start_matches('\u{feff}')
            };
            if !a.trim().is_empty() && !b.is_empty() {
                count += 1;
            }
        }
    }
    count
}

// ============================================================================
// Zero-copy binary TGRCMP01 encoder & reader
// ============================================================================

#[inline]
fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn hash_bytes_nonzero(bytes: &[u8]) -> u64 {
    fnv1a64_update(0xcbf2_9ce4_8422_2325, bytes).max(1)
}

fn hash_file_nonzero(path: &Path) -> Option<u64> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut buf = [0u8; 16 * 1024];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => h = fnv1a64_update(h, &buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(h.max(1))
}

#[inline]
fn read_le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn read_le_u24(b: &[u8]) -> u32 {
    u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16)
}

#[inline]
fn write_le_u24(v: u32, out: &mut Vec<u8>) {
    out.extend_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8]);
}

#[inline]
fn read_le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[inline]
fn read_le_i32(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn write_varint(mut v: usize, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Option<usize> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(*pos)?;
        *pos = pos.checked_add(1)?;
        let low = usize::from(b & 0x7F);
        let shifted = low.checked_shl(shift)?;
        if (shifted >> shift) != low {
            return None;
        }
        val |= shifted;
        if b & 0x80 == 0 {
            return Some(val);
        }
        shift += 7;
        if shift >= usize::BITS {
            return None;
        }
    }
}

#[inline]
fn write_tok_id(id: u16, out: &mut Vec<u8>) {
    if id < TOK_1B_CUTOFF {
        out.push(id as u8);
    } else if id < TOK_2B_LIMIT {
        let d = id - TOK_1B_CUTOFF;
        out.push(TOK_1B_CUTOFF as u8 + (d >> 8) as u8);
        out.push((d & 0xFF) as u8);
    } else {
        out.push(255);
        out.extend_from_slice(&id.to_le_bytes());
    }
}

#[inline]
fn read_tok_id(buf: &[u8], pos: &mut usize) -> Option<u16> {
    let b0 = *buf.get(*pos)?;
    *pos = pos.checked_add(1)?;
    if u16::from(b0) < TOK_1B_CUTOFF {
        Some(u16::from(b0))
    } else if b0 < 255 {
        let b1 = *buf.get(*pos)?;
        *pos = pos.checked_add(1)?;
        Some(TOK_1B_CUTOFF + (u16::from(b0 - TOK_1B_CUTOFF as u8) << 8) + u16::from(b1))
    } else {
        let end = pos.checked_add(2)?;
        let pair = buf.get(*pos..end)?;
        *pos = end;
        Some(u16::from_le_bytes([pair[0], pair[1]]))
    }
}

#[inline]
fn try_pack_code24(s: &str) -> Option<u32> {
    if s.is_empty() {
        return Some(0);
    }
    let bytes = s.as_bytes();
    if bytes.len() > 4 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let mut d = [0u32; 4];
    for (i, &b) in bytes.iter().enumerate() {
        d[i] = u32::from(b - b'a' + 1);
    }
    Some(((d[0] * 27 + d[1]) * 27 + d[2]) * 27 + d[3])
}

#[inline]
fn unpack_code24(mut v: u32) -> Option<String> {
    if v == 0 {
        return Some(String::new());
    }
    if v >= CODE24_MAX {
        return None;
    }
    let d3 = (v % 27) as u8;
    v /= 27;
    let d2 = (v % 27) as u8;
    v /= 27;
    let d1 = (v % 27) as u8;
    v /= 27;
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
    Some(out)
}

fn encode_string_pool(strings: &[String]) -> (Vec<u8>, Vec<u8>) {
    if strings.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut offsets = Vec::with_capacity((strings.len() + 1) * 4);
    let mut bytes = Vec::new();
    for s in strings {
        offsets.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        bytes.extend_from_slice(s.as_bytes());
    }
    offsets.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    (offsets, bytes)
}

fn encode_companion_blob(
    roots_tsv: &str,
    quick_symbols_tsv: &str,
    pinyin_tsv: &str,
    source_hashes: [u64; 3],
) -> Result<(Vec<u8>, usize, usize), String> {
    let parsed_roots = if roots_tsv.is_empty() {
        HashMap::new()
    } else {
        parse_tiger_roots(roots_tsv)
    };
    let parsed_syms = if quick_symbols_tsv.is_empty() {
        Vec::new()
    } else {
        parse_quick_symbols(quick_symbols_tsv)
    };
    let has_custom_syms = !parsed_syms.is_empty();
    let quick_symbol_count = if has_custom_syms {
        parsed_syms.len()
    } else {
        default_quick_symbols().len()
    };

    let mut py_arena = String::with_capacity(pinyin_tsv.len());
    let mut pinyin_entries = if pinyin_tsv.is_empty() {
        Vec::new()
    } else {
        parse_pinyin_lookup(pinyin_tsv, &mut py_arena)
    };
    pinyin_entries.sort_by(|a, b| {
        a.pinyin(&py_arena)
            .cmp(b.pinyin(&py_arena))
            .then_with(|| b.weight.cmp(&a.weight))
    });
    if pinyin_entries.len() > 0x00FF_FFFF {
        return Err("Pinyin entry count exceeds 24-bit index limit".into());
    }

    // 1. Build frequency-sorted shared pools for split tokens and tone syllables.
    let mut split_freq: HashMap<&str, usize> = HashMap::new();
    let mut tone_freq: HashMap<&str, usize> = HashMap::new();
    let mut sorted_roots: Vec<(char, &RootEntry)> =
        parsed_roots.iter().map(|(&c, r)| (c, r)).collect();
    sorted_roots.sort_unstable_by_key(|&(c, _)| c);
    for &(_, r) in &sorted_roots {
        for tok in r.annotated_split.split_whitespace() {
            *split_freq.entry(tok).or_insert(0) += 1;
        }
        for tok in r.tone_pinyin.split_whitespace() {
            *tone_freq.entry(tok).or_insert(0) += 1;
        }
    }
    for rec in &pinyin_entries {
        for tok in rec.tone_pinyin(&py_arena).split_whitespace() {
            *tone_freq.entry(tok).or_insert(0) += 1;
        }
    }

    let mut split_items: Vec<(&str, usize)> = split_freq.into_iter().collect();
    split_items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    if split_items.len() > usize::from(u16::MAX) {
        return Err("Too many unique root split tokens for TGRCMP01".into());
    }
    let split_strings: Vec<String> = split_items.iter().map(|&(s, _)| s.to_string()).collect();
    let split_id_map: HashMap<&str, u16> = split_items
        .iter()
        .enumerate()
        .map(|(i, &(s, _))| (s, i as u16))
        .collect();

    let mut tone_items: Vec<(&str, usize)> = tone_freq.into_iter().collect();
    tone_items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    if tone_items.len() > usize::from(u16::MAX) {
        return Err("Too many unique tone pinyin tokens for TGRCMP01".into());
    }
    let tone_strings: Vec<String> = tone_items.iter().map(|&(s, _)| s.to_string()).collect();
    let tone_id_map: HashMap<&str, u16> = tone_items
        .iter()
        .enumerate()
        .map(|(i, &(s, _))| (s, i as u16))
        .collect();

    let mut fb_codes: Vec<String> = Vec::new();
    let mut fb_code_map: HashMap<String, u32> = HashMap::new();
    let mut intern_fb_code = |s: &str| -> Result<u32, String> {
        if let Some(&id) = fb_code_map.get(s) {
            return Ok(id);
        }
        let id = fb_codes.len() as u32;
        if id >= SHORT_FALLBACK_BIT {
            return Err("Fallback code table overflow".into());
        }
        fb_codes.push(s.to_string());
        fb_code_map.insert(s.to_string(), id);
        Ok(id)
    };

    // 2. Encode roots: contiguous Unicode runs + 32-row block offsets + compact payload.
    let mut root_runs = Vec::new();
    let mut root_block_offsets = Vec::new();
    let mut root_payload = Vec::new();
    if !sorted_roots.is_empty() {
        if sorted_roots.len() > 0x00FF_FFFF {
            return Err("Root entry count exceeds 24-bit index limit".into());
        }
        let mut run_start_cp = sorted_roots[0].0 as u32;
        let mut run_start_row = 0u32;
        let mut prev_cp = run_start_cp;
        for (i, &(ch, _)) in sorted_roots.iter().enumerate().skip(1) {
            let cp = ch as u32;
            if cp != prev_cp + 1 {
                write_le_u24(run_start_cp, &mut root_runs);
                write_le_u24(run_start_row, &mut root_runs);
                run_start_cp = cp;
                run_start_row = i as u32;
            }
            prev_cp = cp;
        }
        write_le_u24(run_start_cp, &mut root_runs);
        write_le_u24(run_start_row, &mut root_runs);

        for (idx, &(_, entry)) in sorted_roots.iter().enumerate() {
            if idx % ROOT_BLOCK == 0 {
                root_block_offsets.extend_from_slice(&(root_payload.len() as u32).to_le_bytes());
            }
            let fc = entry.full_code.as_str();
            let sc = entry.short_code.as_str();
            let split_toks: Vec<u16> = entry
                .annotated_split
                .split_whitespace()
                .map(|t| split_id_map[t])
                .collect();
            let tone_toks: Vec<u16> = entry
                .tone_pinyin
                .split_whitespace()
                .map(|t| tone_id_map[t])
                .collect();

            let short_mode: u8 = if sc.is_empty() {
                0
            } else if sc == fc {
                1
            } else if fc.starts_with(sc) && sc.len() == 1 && sc.is_ascii() {
                2
            } else if fc.starts_with(sc) && sc.len() == 2 && sc.is_ascii() {
                3
            } else if fc.starts_with(sc) && sc.len() == 3 && sc.is_ascii() {
                4
            } else {
                5
            };

            let slen = split_toks.len();
            let tlen = tone_toks.len();

            if let Some(fc24) = try_pack_code24(fc) {
                let fast_tag: Option<u32> = if short_mode == 1 && tlen <= 1 && (1..=6).contains(&slen) {
                    Some((tlen as u32) * 6 + (slen as u32 - 1))
                } else if short_mode == 3 && tlen <= 1 && (1..=6).contains(&slen) {
                    Some(12 + (tlen as u32) * 6 + (slen as u32 - 1))
                } else if short_mode == 4 && tlen <= 1 && (2..=4).contains(&slen) {
                    Some(24 + (tlen as u32) * 3 + (slen as u32 - 2))
                } else {
                    None
                };
                if let Some(tag) = fast_tag {
                    write_le_u24(fc24 * ROOT_TAG_MOD + tag, &mut root_payload);
                } else {
                    write_le_u24(fc24 * ROOT_TAG_MOD + 30, &mut root_payload);
                    write_root_escape_tail(
                        short_mode,
                        sc,
                        slen,
                        tlen,
                        &mut intern_fb_code,
                        &mut root_payload,
                    )?;
                }
            } else {
                let fb_id = intern_fb_code(fc)?;
                write_le_u24(ROOT_FALLBACK_SENTINEL, &mut root_payload);
                write_le_u24(fb_id, &mut root_payload);
                write_root_escape_tail(
                    short_mode,
                    sc,
                    slen,
                    tlen,
                    &mut intern_fb_code,
                    &mut root_payload,
                )?;
            }

            for id in split_toks {
                write_tok_id(id, &mut root_payload);
            }
            for id in tone_toks {
                write_tok_id(id, &mut root_payload);
            }
        }
    }

    // 3. Encode pinyin records (16-row front-coded blocks + root-dedup tone_pinyin).
    let has_roots = !sorted_roots.is_empty();
    let mut py_block_offsets = Vec::new();
    let mut py_payload = Vec::new();

    // Also compute valid_syllables and abbr_index identically to ParsedCompanion::from_strs.
    let mut valid_syllables = builtin_pinyin_syllables();
    let mut extra_syls_set: HashSet<String> = HashSet::new();
    for rec in &pinyin_entries {
        if rec.char_len == 1 {
            let py = rec.pinyin(&py_arena);
            if py.len() >= 2 || matches!(py, "a" | "e" | "o") {
                if valid_syllables.insert(py.to_string()) {
                    extra_syls_set.insert(py.to_string());
                }
            }
        }
    }

    let mut abbr_map: HashMap<String, Vec<u32>> = HashMap::new();
    for (idx, rec) in pinyin_entries.iter().enumerate() {
        if rec.char_len >= 2 {
            if let Some(abbr) = compute_phrase_abbreviation(rec, &py_arena, &valid_syllables)
                .filter(|a| a.len() >= 2)
            {
                abbr_map.entry(abbr).or_default().push(idx as u32);
            }
        }
    }
    for indices in abbr_map.values_mut() {
        indices.sort_by(|&a, &b| {
            pinyin_entries[b as usize]
                .weight
                .cmp(&pinyin_entries[a as usize].weight)
        });
    }

    // Precompute root first-tone lookup for root-dedup tone_pinyin check.
    let matches_root_tone = |text: &str, char_len: u16, tone_pinyin: &str| -> bool {
        if !has_roots || tone_pinyin.is_empty() {
            return false;
        }
        if char_len == 1 {
            let Some(ch) = text.chars().next() else { return false };
            parsed_roots
                .get(&ch)
                .is_some_and(|r| r.tone_pinyin == tone_pinyin)
        } else {
            let mut tone_iter = tone_pinyin.split_whitespace();
            let mut count = 0usize;
            for ch in text.chars() {
                let Some(r) = parsed_roots.get(&ch) else { return false };
                let Some(first_t) = r.tone_pinyin.split_whitespace().next() else { return false };
                if tone_iter.next() != Some(first_t) {
                    return false;
                }
                count += 1;
            }
            count == usize::from(char_len) && tone_iter.next().is_none()
        }
    };

    let mut prev_py = "";
    for (idx, rec) in pinyin_entries.iter().enumerate() {
        let local_idx = idx % PY_BLOCK;
        if local_idx == 0 {
            py_block_offsets.extend_from_slice(&(py_payload.len() as u32).to_le_bytes());
            prev_py = "";
        }
        let py = rec.pinyin(&py_arena);
        let text = rec.text(&py_arena);
        let tone = rec.tone_pinyin(&py_arena);

        let same_py = local_idx > 0 && py == prev_py;
        let tone_from_root = matches_root_tone(text, rec.char_len, tone);
        let text_is_3x = text.len() == usize::from(rec.char_len) * 3;
        let cl_tag: u8 = match rec.char_len {
            1 => 0,
            2 => 1,
            3 => 2,
            _ => 3,
        };
        let w = rec.weight;
        let w_tag: u8 = if w == 0 {
            0
        } else if w <= u64::from(u8::MAX) {
            1
        } else if w <= u64::from(u16::MAX) {
            2
        } else if w <= 0x00FF_FFFF {
            3
        } else if w <= u64::from(u32::MAX) {
            4
        } else {
            5
        };

        let flags = u8::from(same_py)
            | (u8::from(tone_from_root) << 1)
            | (u8::from(text_is_3x) << 2)
            | (cl_tag << 3)
            | (w_tag << 5);
        py_payload.push(flags);

        if !same_py {
            if local_idx == 0 {
                write_varint(py.len(), &mut py_payload);
                py_payload.extend_from_slice(py.as_bytes());
            } else {
                let lcp = common_prefix_bytes(prev_py.as_bytes(), py.as_bytes()).min(255);
                py_payload.push(lcp as u8);
                write_varint(py.len() - lcp, &mut py_payload);
                py_payload.extend_from_slice(&py.as_bytes()[lcp..]);
            }
        }
        prev_py = py;

        if cl_tag == 3 {
            write_varint(usize::from(rec.char_len), &mut py_payload);
        }
        if !text_is_3x {
            write_varint(text.len(), &mut py_payload);
        }
        py_payload.extend_from_slice(text.as_bytes());

        match w_tag {
            0 => {}
            1 => py_payload.push(w as u8),
            2 => py_payload.extend_from_slice(&(w as u16).to_le_bytes()),
            3 => write_le_u24(w as u32, &mut py_payload),
            4 => py_payload.extend_from_slice(&(w as u32).to_le_bytes()),
            _ => py_payload.extend_from_slice(&w.to_le_bytes()),
        }

        if !tone_from_root {
            let tone_toks: Vec<u16> = tone.split_whitespace().map(|t| tone_id_map[t]).collect();
            write_varint(tone_toks.len(), &mut py_payload);
            for id in tone_toks {
                write_tok_id(id, &mut py_payload);
            }
        }
    }

    // 4. Encode extra_valid_syls (sorted).
    let mut extra_syls: Vec<String> = extra_syls_set.into_iter().collect();
    extra_syls.sort_unstable();
    let mut extra_valid_syls_bytes = Vec::new();
    for s in &extra_syls {
        write_varint(s.len(), &mut extra_valid_syls_bytes);
        extra_valid_syls_bytes.extend_from_slice(s.as_bytes());
    }

    // 5. Encode abbr_index (32-key front-coded blocks + u24 record indices).
    let mut abbr_entries: Vec<(String, Vec<u32>)> = abbr_map.into_iter().collect();
    abbr_entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut abbr_block_offsets = Vec::new();
    let mut abbr_payload = Vec::new();
    let mut prev_abbr = "";
    for (idx, (key, indices)) in abbr_entries.iter().enumerate() {
        let local_idx = idx % ABBR_BLOCK;
        if local_idx == 0 {
            abbr_block_offsets.extend_from_slice(&(abbr_payload.len() as u32).to_le_bytes());
            write_varint(key.len(), &mut abbr_payload);
            abbr_payload.extend_from_slice(key.as_bytes());
        } else {
            let lcp = common_prefix_bytes(prev_abbr.as_bytes(), key.as_bytes()).min(255);
            abbr_payload.push(lcp as u8);
            write_varint(key.len() - lcp, &mut abbr_payload);
            abbr_payload.extend_from_slice(&key.as_bytes()[lcp..]);
        }
        prev_abbr = key.as_str();
        write_varint(indices.len(), &mut abbr_payload);
        for &rec_idx in indices {
            write_le_u24(rec_idx, &mut abbr_payload);
        }
    }

    // 6. Encode quick_symbols.
    let mut quick_symbols_bytes = Vec::new();
    for sym in &parsed_syms {
        write_varint(sym.trigger.len(), &mut quick_symbols_bytes);
        quick_symbols_bytes.extend_from_slice(sym.trigger.as_bytes());
        write_varint(sym.surface.len(), &mut quick_symbols_bytes);
        quick_symbols_bytes.extend_from_slice(sym.surface.as_bytes());
        write_varint(sym.label.len(), &mut quick_symbols_bytes);
        quick_symbols_bytes.extend_from_slice(sym.label.as_bytes());
        quick_symbols_bytes.extend_from_slice(&sym.sort_order.to_le_bytes());
    }

    // 7. Assemble TGRCMP01 container.
    let (split_off, split_bytes) = encode_string_pool(&split_strings);
    let (tone_off, tone_bytes) = encode_string_pool(&tone_strings);
    let (fb_off, fb_bytes) = encode_string_pool(&fb_codes);

    let section_blobs: [&[u8]; COMP_SECTION_COUNT] = [
        &split_off,
        &split_bytes,
        &tone_off,
        &tone_bytes,
        &fb_off,
        &fb_bytes,
        &root_runs,
        &root_block_offsets,
        &root_payload,
        &py_block_offsets,
        &py_payload,
        &extra_valid_syls_bytes,
        &abbr_block_offsets,
        &abbr_payload,
        &quick_symbols_bytes,
    ];

    let total_payload: usize = section_blobs.iter().map(|s| s.len()).sum();
    let total_len = COMP_HEADER_SIZE + total_payload;
    if total_len > u32::MAX as usize {
        return Err("TGRCMP01 exceeds 4 GiB limit".into());
    }

    let mut out = Vec::with_capacity(total_len);
    out.resize(COMP_HEADER_SIZE, 0);
    let mut section_meta = [(0u32, 0u32); COMP_SECTION_COUNT];
    for (i, blob) in section_blobs.iter().enumerate() {
        section_meta[i] = (out.len() as u32, blob.len() as u32);
        out.extend_from_slice(blob);
    }

    let flags = (if has_roots { FLAG_HAS_ROOTS } else { 0 })
        | (if !pinyin_entries.is_empty() { FLAG_HAS_PINYIN } else { 0 })
        | (if has_custom_syms { FLAG_HAS_QUICK_SYMBOLS } else { 0 });

    out[0..8].copy_from_slice(COMP_MAGIC);
    out[8..12].copy_from_slice(&COMP_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&flags.to_le_bytes());
    out[16..20].copy_from_slice(&(sorted_roots.len() as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(pinyin_entries.len() as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(parsed_syms.len() as u32).to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes());
    for (i, &h) in source_hashes.iter().enumerate() {
        let p = COMP_SOURCE_HASHES_OFFSET + i * 8;
        out[p..p + 8].copy_from_slice(&h.to_le_bytes());
    }
    for (i, &(off, len)) in section_meta.iter().enumerate() {
        let p = COMP_SECTIONS_OFFSET + i * 8;
        out[p..p + 4].copy_from_slice(&off.to_le_bytes());
        out[p + 4..p + 8].copy_from_slice(&len.to_le_bytes());
    }

    Ok((out, pinyin_entries.len(), quick_symbol_count))
}

fn write_root_escape_tail(
    short_mode: u8,
    sc: &str,
    slen: usize,
    tlen: usize,
    intern_fb_code: &mut impl FnMut(&str) -> Result<u32, String>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let hdr = short_mode | ((tlen.min(3) as u8) << 3) | ((slen.min(7) as u8) << 5);
    out.push(hdr);
    if short_mode == 5 {
        if let Some(sc24) = try_pack_code24(sc) {
            write_le_u24(sc24, out);
        } else {
            let fb = intern_fb_code(sc)?;
            write_le_u24(SHORT_FALLBACK_BIT | fb, out);
        }
    }
    if slen >= 7 {
        write_varint(slen, out);
    }
    if tlen >= 3 {
        write_varint(tlen, out);
    }
    Ok(())
}

#[inline]
fn common_prefix_bytes(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug)]
struct MappedCompanion {
    data: SharedSlice,
    flags: u32,
    roots_count: usize,
    pinyin_count: usize,
    stored_quick_symbols_count: usize,
    quick_symbol_count: usize,
    source_hashes: [u64; 3],
    sections: [(usize, usize); COMP_SECTION_COUNT],
}

#[derive(Debug, Clone)]
struct DecodedPinyinRow {
    pinyin: String,
    text: String,
    weight: u64,
    tone_pinyin: String,
    char_len: u16,
}

impl MappedCompanion {
    fn from_slice(data: SharedSlice, validate: bool) -> Result<Self, String> {
        let bytes = data.as_slice();
        if bytes.len() < COMP_HEADER_SIZE {
            return Err("Truncated TGRCMP01 header".into());
        }
        if &bytes[0..8] != COMP_MAGIC {
            return Err("Invalid TGRCMP01 magic".into());
        }
        if read_le_u32(&bytes[8..12]) != COMP_VERSION {
            return Err("Unsupported TGRCMP01 version".into());
        }
        let flags = read_le_u32(&bytes[12..16]);
        let roots_count_u32 = read_le_u32(&bytes[16..20]);
        let pinyin_count_u32 = read_le_u32(&bytes[20..24]);
        let stored_quick_symbols_count = read_le_u32(&bytes[24..28]) as usize;
        if read_le_u32(&bytes[28..32]) != 0 {
            return Err("Non-zero reserved field in TGRCMP01 header".into());
        }
        if roots_count_u32 > MAX_COMP_INDEX_COUNT {
            return Err("TGRCMP01 roots_count exceeds 24-bit index limit".into());
        }
        if pinyin_count_u32 > MAX_COMP_INDEX_COUNT {
            return Err("TGRCMP01 pinyin_count exceeds 24-bit index limit".into());
        }
        let roots_count = roots_count_u32 as usize;
        let pinyin_count = pinyin_count_u32 as usize;

        let mut source_hashes = [0u64; 3];
        for (i, slot) in source_hashes.iter_mut().enumerate() {
            let p = COMP_SOURCE_HASHES_OFFSET + i * 8;
            *slot = read_le_u64(&bytes[p..p + 8]);
        }

        let mut sections = [(0usize, 0usize); COMP_SECTION_COUNT];
        let mut expected_off = COMP_HEADER_SIZE;
        for (i, slot) in sections.iter_mut().enumerate() {
            let p = COMP_SECTIONS_OFFSET + i * 8;
            let off = read_le_u32(&bytes[p..p + 4]) as usize;
            let len = read_le_u32(&bytes[p + 4..p + 8]) as usize;
            let end = off
                .checked_add(len)
                .ok_or_else(|| "TGRCMP01 section overflow".to_string())?;
            if off != expected_off || end > bytes.len() {
                return Err("TGRCMP01 section bounds mismatch".into());
            }
            *slot = (off, len);
            expected_off = end;
        }
        if expected_off != bytes.len() {
            return Err("Unexpected trailing bytes in TGRCMP01".into());
        }

        // Unconditionally enforce structural block-table invariants for both validate=true and false.
        let expected_root_blocks = roots_count.div_ceil(ROOT_BLOCK);
        if expected_root_blocks.checked_mul(4) != Some(sections[7].1) {
            return Err("TGRCMP01 root block offset count mismatch".into());
        }
        let expected_py_blocks = pinyin_count.div_ceil(PY_BLOCK);
        if expected_py_blocks.checked_mul(4) != Some(sections[9].1) {
            return Err("TGRCMP01 pinyin block offset count mismatch".into());
        }
        if !sections[12].1.is_multiple_of(4) {
            return Err("TGRCMP01 invalid abbr block offsets".into());
        }

        let quick_symbol_count =
            if flags & FLAG_HAS_QUICK_SYMBOLS != 0 && stored_quick_symbols_count > 0 {
                stored_quick_symbols_count
            } else {
                default_quick_symbols().len()
            };

        let mc = Self {
            data,
            flags,
            roots_count,
            pinyin_count,
            stored_quick_symbols_count,
            quick_symbol_count,
            source_hashes,
            sections,
        };
        if validate {
            mc.validate()?;
        }
        Ok(mc)
    }

    #[inline]
    fn sec(&self, idx: usize) -> &[u8] {
        let (off, len) = self.sections[idx];
        &self.data.as_slice()[off..off + len]
    }

    fn validate_pool(&self, off_sec: usize, bytes_sec: usize) -> Result<usize, String> {
        let offs = self.sec(off_sec);
        let pool = self.sec(bytes_sec);
        if offs.is_empty() {
            return if pool.is_empty() {
                Ok(0)
            } else {
                Err("TGRCMP01 non-empty pool with empty offsets".into())
            };
        }
        if offs.len() < 8 || !offs.len().is_multiple_of(4) {
            return Err("TGRCMP01 invalid pool offsets length".into());
        }
        let pool_str = std::str::from_utf8(pool)
            .map_err(|_| "TGRCMP01 invalid UTF-8 in string pool".to_string())?;
        let count = offs.len() / 4 - 1;
        let mut prev = 0usize;
        for i in 0..=count {
            let v = read_le_u32(&offs[i * 4..]) as usize;
            if (i == 0 && v != 0) || v < prev || v > pool.len() || !pool_str.is_char_boundary(v) {
                return Err("TGRCMP01 invalid string pool offset".into());
            }
            prev = v;
        }
        if prev != pool.len() {
            return Err("TGRCMP01 string pool sentinel mismatch".into());
        }
        Ok(count)
    }

    fn validate(&self) -> Result<(), String> {
        self.validate_pool(0, 1)?;
        self.validate_pool(2, 3)?;
        self.validate_pool(4, 5)?;

        // Validate root_runs & root_block_offsets
        let runs = self.sec(6);
        let root_blocks = self.sec(7);
        let root_payload = self.sec(8);
        if self.roots_count == 0 {
            if !runs.is_empty() || !root_blocks.is_empty() {
                return Err("TGRCMP01 non-empty root tables with 0 count".into());
            }
        } else {
            if runs.is_empty() || !runs.len().is_multiple_of(6) {
                return Err("TGRCMP01 invalid root runs table".into());
            }
            let n_runs = runs.len() / 6;
            let mut prev_end_cp: Option<u32> = None;
            for i in 0..n_runs {
                let start_cp = read_le_u24(&runs[i * 6..]);
                let start_row = read_le_u24(&runs[i * 6 + 3..]) as usize;
                let next_row = if i + 1 < n_runs {
                    read_le_u24(&runs[(i + 1) * 6 + 3..]) as usize
                } else {
                    self.roots_count
                };
                if (i == 0 && start_row != 0) || next_row <= start_row || next_row > self.roots_count {
                    return Err("TGRCMP01 invalid root run row range".into());
                }
                let run_len = (next_row - start_row) as u32;
                if prev_end_cp.is_some_and(|pe| start_cp <= pe) {
                    return Err("TGRCMP01 unsorted or overlapping root runs".into());
                }
                prev_end_cp = Some(start_cp.saturating_add(run_len - 1));
            }
            let expected_blocks = self.roots_count.div_ceil(ROOT_BLOCK);
            if expected_blocks.checked_mul(4) != Some(root_blocks.len()) {
                return Err("TGRCMP01 root block offset count mismatch".into());
            }
            let mut prev = 0usize;
            for b in 0..expected_blocks {
                let off = read_le_u32(&root_blocks[b * 4..b * 4 + 4]) as usize;
                if (b == 0 && off != 0) || off < prev || off > root_payload.len() {
                    return Err("TGRCMP01 invalid root block offset".into());
                }
                prev = off;
            }
        }

        // Validate py_block_offsets
        let py_blocks = self.sec(9);
        let py_payload = self.sec(10);
        let expected_py_blocks = self.pinyin_count.div_ceil(PY_BLOCK);
        if expected_py_blocks.checked_mul(4) != Some(py_blocks.len()) {
            return Err("TGRCMP01 pinyin block offset count mismatch".into());
        }
        let mut prev_py = 0usize;
        for b in 0..expected_py_blocks {
            let off = read_le_u32(&py_blocks[b * 4..b * 4 + 4]) as usize;
            if (b == 0 && off != 0) || off < prev_py || off > py_payload.len() {
                return Err("TGRCMP01 invalid pinyin block offset".into());
            }
            prev_py = off;
        }

        // Validate extra_valid_syls
        let extra = self.sec(11);
        let mut pos = 0usize;
        while pos < extra.len() {
            let len = read_varint(extra, &mut pos)
                .ok_or_else(|| "TGRCMP01 truncated extra_valid_syls".to_string())?;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| "TGRCMP01 extra_valid_syls overflow".to_string())?;
            let slice = extra
                .get(pos..end)
                .ok_or_else(|| "TGRCMP01 extra_valid_syls out of bounds".to_string())?;
            std::str::from_utf8(slice)
                .map_err(|_| "TGRCMP01 invalid UTF-8 in extra_valid_syls".to_string())?;
            pos = end;
        }

        // Validate abbr_block_offsets and abbr_payload
        let abbr_blocks = self.sec(12);
        let abbr_payload = self.sec(13);
        if !abbr_blocks.len().is_multiple_of(4) {
            return Err("TGRCMP01 invalid abbr block offsets".into());
        }
        if abbr_blocks.is_empty() && !abbr_payload.is_empty() {
            return Err("TGRCMP01 non-empty abbr_payload with empty abbr_blocks".into());
        }
        let n_abbr_blocks = abbr_blocks.len() / 4;
        let mut prev_ab = 0usize;
        for b in 0..n_abbr_blocks {
            let off = read_le_u32(&abbr_blocks[b * 4..b * 4 + 4]) as usize;
            if (b == 0 && off != 0) || off < prev_ab || off > abbr_payload.len() {
                return Err("TGRCMP01 invalid abbr block offset".into());
            }
            prev_ab = off;
        }
        let mut prev_abbr_key: Option<String> = None;
        let mut abbr_key = String::new();
        for b in 0..n_abbr_blocks {
            let mut apos = read_le_u32(&abbr_blocks[b * 4..b * 4 + 4]) as usize;
            let block_end = if b + 1 < n_abbr_blocks {
                read_le_u32(&abbr_blocks[(b + 1) * 4..(b + 1) * 4 + 4]) as usize
            } else {
                abbr_payload.len()
            };
            let block_slice = &abbr_payload[..block_end];
            let mut local_idx = 0usize;
            while apos < block_end {
                if local_idx >= ABBR_BLOCK {
                    return Err("TGRCMP01 abbr block exceeds ABBR_BLOCK entries".into());
                }
                if local_idx == 0 {
                    let len = read_varint(block_slice, &mut apos)
                        .ok_or_else(|| "TGRCMP01 truncated abbr key length".to_string())?;
                    let end = apos
                        .checked_add(len)
                        .filter(|&e| e <= block_end)
                        .ok_or_else(|| "TGRCMP01 abbr key out of bounds".to_string())?;
                    let s = std::str::from_utf8(&block_slice[apos..end])
                        .map_err(|_| "TGRCMP01 invalid UTF-8 in abbr key".to_string())?;
                    if !s.is_ascii() {
                        return Err("TGRCMP01 non-ASCII abbr key".into());
                    }
                    abbr_key.clear();
                    abbr_key.push_str(s);
                    apos = end;
                } else {
                    let lcp = usize::from(
                        *block_slice
                            .get(apos)
                            .ok_or_else(|| "TGRCMP01 truncated abbr lcp".to_string())?,
                    );
                    apos += 1;
                    let slen = read_varint(block_slice, &mut apos)
                        .ok_or_else(|| "TGRCMP01 truncated abbr suffix length".to_string())?;
                    let end = apos
                        .checked_add(slen)
                        .filter(|&e| e <= block_end)
                        .ok_or_else(|| "TGRCMP01 abbr suffix out of bounds".to_string())?;
                    let suf = std::str::from_utf8(&block_slice[apos..end])
                        .map_err(|_| "TGRCMP01 invalid UTF-8 in abbr suffix".to_string())?;
                    if !suf.is_ascii() {
                        return Err("TGRCMP01 non-ASCII abbr suffix".into());
                    }
                    if lcp > abbr_key.len() || !abbr_key.is_char_boundary(lcp) {
                        return Err("TGRCMP01 invalid abbr lcp".into());
                    }
                    abbr_key.truncate(lcp);
                    abbr_key.push_str(suf);
                    apos = end;
                }
                if let Some(prev) = &prev_abbr_key {
                    if abbr_key.as_str() <= prev.as_str() {
                        return Err("TGRCMP01 unsorted or duplicate abbr keys".into());
                    }
                }
                match &mut prev_abbr_key {
                    Some(p) => {
                        p.clear();
                        p.push_str(&abbr_key);
                    }
                    None => prev_abbr_key = Some(abbr_key.clone()),
                }

                let cnt = read_varint(block_slice, &mut apos)
                    .ok_or_else(|| "TGRCMP01 truncated abbr index count".to_string())?;
                let idx_end = cnt
                    .checked_mul(3)
                    .and_then(|n| apos.checked_add(n))
                    .filter(|&e| e <= block_end)
                    .ok_or_else(|| "TGRCMP01 abbr index list out of bounds".to_string())?;
                for i in 0..cnt {
                    let p = apos + i * 3;
                    let rec_idx = read_le_u24(&block_slice[p..p + 3]) as usize;
                    if rec_idx >= self.pinyin_count {
                        return Err("TGRCMP01 abbr record index out of range".into());
                    }
                }
                apos = idx_end;
                local_idx += 1;
            }
            if local_idx == 0 {
                return Err("TGRCMP01 empty abbr block".into());
            }
        }

        // Validate quick_symbols
        let qs = self.sec(14);
        let mut qpos = 0usize;
        let mut qcount = 0usize;
        while qpos < qs.len() {
            for _ in 0..3 {
                let slen = read_varint(qs, &mut qpos)
                    .ok_or_else(|| "TGRCMP01 truncated quick_symbols".to_string())?;
                let end = qpos
                    .checked_add(slen)
                    .ok_or_else(|| "TGRCMP01 quick_symbols overflow".to_string())?;
                let s = qs
                    .get(qpos..end)
                    .ok_or_else(|| "TGRCMP01 quick_symbols out of bounds".to_string())?;
                std::str::from_utf8(s)
                    .map_err(|_| "TGRCMP01 invalid UTF-8 in quick_symbols".to_string())?;
                qpos = end;
            }
            let next_qpos = qpos
                .checked_add(4)
                .filter(|&e| e <= qs.len())
                .ok_or_else(|| "TGRCMP01 truncated quick_symbols sort_order".to_string())?;
            qpos = next_qpos;
            qcount += 1;
        }
        if qcount != self.stored_quick_symbols_count {
            return Err("TGRCMP01 quick_symbols count mismatch".into());
        }

        Ok(())
    }

    #[inline]
    fn pool_str(&self, off_sec: usize, bytes_sec: usize, id: usize) -> Option<&str> {
        let offs = self.sec(off_sec);
        let p = id.checked_mul(4)?;
        let p4 = p.checked_add(4)?;
        let p8 = p.checked_add(8)?;
        let s = read_le_u32(offs.get(p..p4)?) as usize;
        let e = read_le_u32(offs.get(p4..p8)?) as usize;
        let slice = self.sec(bytes_sec).get(s..e)?;
        std::str::from_utf8(slice).ok()
    }

    #[inline]
    fn split_tok(&self, id: u16) -> Option<&str> {
        self.pool_str(0, 1, usize::from(id))
    }

    #[inline]
    fn tone_tok(&self, id: u16) -> Option<&str> {
        self.pool_str(2, 3, usize::from(id))
    }

    #[inline]
    fn fb_code(&self, id: u32) -> Option<&str> {
        self.pool_str(4, 5, id as usize)
    }

    fn find_root_row(&self, ch: char) -> Option<usize> {
        if self.roots_count == 0 {
            return None;
        }
        let runs = self.sec(6);
        let n_runs = runs.len() / 6;
        let target = ch as u32;
        let mut lo = 0usize;
        let mut hi = n_runs;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let start_cp = read_le_u24(runs.get(mid * 6..mid * 6 + 3)?);
            if start_cp <= target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let run_idx = lo - 1;
        let base = run_idx * 6;
        let start_cp = read_le_u24(runs.get(base..base + 3)?);
        let start_row = read_le_u24(runs.get(base + 3..base + 6)?) as usize;
        let next_row = if run_idx + 1 < n_runs {
            let nbase = (run_idx + 1) * 6;
            read_le_u24(runs.get(nbase + 3..nbase + 6)?) as usize
        } else {
            self.roots_count
        };
        let delta = target.checked_sub(start_cp)? as usize;
        let avail = next_row.checked_sub(start_row)?;
        (delta < avail).then(|| start_row.checked_add(delta)).flatten()
    }

    fn decode_root_at_row(&self, row_idx: usize) -> Option<RootEntry> {
        if row_idx >= self.roots_count {
            return None;
        }
        let block_idx = row_idx / ROOT_BLOCK;
        let in_block = row_idx % ROOT_BLOCK;
        let blocks = self.sec(7);
        let bp = block_idx.checked_mul(4)?;
        let bp4 = bp.checked_add(4)?;
        let mut pos = read_le_u32(blocks.get(bp..bp4)?) as usize;
        let payload = self.sec(8);

        for step in 0..=in_block {
            let head_end = pos.checked_add(3)?;
            let head = read_le_u24(payload.get(pos..head_end)?);
            pos = head_end;
            let (full_code_opt, short_mode, short_inline, slen, tlen) =
                if head == ROOT_FALLBACK_SENTINEL {
                    let fb_end = pos.checked_add(3)?;
                    let fb_id = read_le_u24(payload.get(pos..fb_end)?);
                    pos = fb_end;
                    let (sm, si, sl, tl) = parse_root_escape_tail(payload, &mut pos)?;
                    (Some(Err(fb_id)), sm, si, sl, tl)
                } else {
                    let fc24 = head / ROOT_TAG_MOD;
                    let tag = head % ROOT_TAG_MOD;
                    if tag < 12 {
                        let tl = (tag / 6) as usize;
                        let sl = (tag % 6) as usize + 1;
                        (Some(Ok(fc24)), 1u8, None, sl, tl)
                    } else if tag < 24 {
                        let rem = tag - 12;
                        let tl = (rem / 6) as usize;
                        let sl = (rem % 6) as usize + 1;
                        (Some(Ok(fc24)), 3u8, None, sl, tl)
                    } else if tag < 30 {
                        let rem = tag - 24;
                        let tl = (rem / 3) as usize;
                        let sl = (rem % 3) as usize + 2;
                        (Some(Ok(fc24)), 4u8, None, sl, tl)
                    } else {
                        let (sm, si, sl, tl) = parse_root_escape_tail(payload, &mut pos)?;
                        (Some(Ok(fc24)), sm, si, sl, tl)
                    }
                };

            if step < in_block {
                for _ in 0..slen {
                    read_tok_id(payload, &mut pos)?;
                }
                for _ in 0..tlen {
                    read_tok_id(payload, &mut pos)?;
                }
                continue;
            }

            let full_code = match full_code_opt? {
                Ok(fc24) => unpack_code24(fc24)?,
                Err(fb_id) => self.fb_code(fb_id)?.to_string(),
            };
            let short_code = match short_mode {
                0 => String::new(),
                1 => full_code.clone(),
                2 => full_code.get(..1).unwrap_or("").to_string(),
                3 => full_code.get(..2).unwrap_or("").to_string(),
                4 => full_code.get(..3).unwrap_or("").to_string(),
                5 => {
                    let raw = short_inline?;
                    if raw & SHORT_FALLBACK_BIT != 0 {
                        self.fb_code(raw & !SHORT_FALLBACK_BIT)?.to_string()
                    } else {
                        unpack_code24(raw)?
                    }
                }
                _ => return None,
            };

            let mut annotated_split = String::new();
            for i in 0..slen {
                let tok = self.split_tok(read_tok_id(payload, &mut pos)?)?;
                if i > 0 {
                    annotated_split.push(' ');
                }
                annotated_split.push_str(tok);
            }
            let mut tone_pinyin = String::new();
            for i in 0..tlen {
                let tok = self.tone_tok(read_tok_id(payload, &mut pos)?)?;
                if i > 0 {
                    tone_pinyin.push(' ');
                }
                tone_pinyin.push_str(tok);
            }

            return Some(RootEntry {
                full_code,
                short_code,
                annotated_split,
                tone_pinyin,
            });
        }
        None
    }

    fn root_info(&self, ch: char) -> Option<RootEntry> {
        let row = self.find_root_row(ch)?;
        self.decode_root_at_row(row)
    }

    fn root_first_tone(&self, ch: char) -> Option<String> {
        let info = self.root_info(ch)?;
        info.tone_pinyin
            .split_whitespace()
            .next()
            .map(str::to_string)
    }

    fn format_tiger_annotation(&self, text: &str) -> String {
        format_tiger_annotation_with(text, |ch| self.root_info(ch))
    }

    fn block_first_pinyin(&self, block_idx: usize) -> Option<&str> {
        let blocks = self.sec(9);
        let payload = self.sec(10);
        let bp = block_idx.checked_mul(4)?;
        let bp4 = bp.checked_add(4)?;
        let mut pos = read_le_u32(blocks.get(bp..bp4)?) as usize;
        let _flags = *payload.get(pos)?;
        pos = pos.checked_add(1)?;
        let py_len = read_varint(payload, &mut pos)?;
        let end = pos.checked_add(py_len)?;
        std::str::from_utf8(payload.get(pos..end)?).ok()
    }

    fn decode_pinyin_row_at(
        &self,
        payload: &[u8],
        pos: &mut usize,
        local_idx: usize,
        prev_py: &mut String,
        need_tone: bool,
    ) -> Option<DecodedPinyinRow> {
        let flags = *payload.get(*pos)?;
        *pos = pos.checked_add(1)?;
        let same_py = flags & 0x01 != 0;
        let tone_from_root = flags & 0x02 != 0;
        let text_is_3x = flags & 0x04 != 0;
        let cl_tag = (flags >> 3) & 0x03;
        let w_tag = (flags >> 5) & 0x07;

        if !same_py {
            if local_idx == 0 {
                let py_len = read_varint(payload, pos)?;
                let end = pos.checked_add(py_len)?;
                let s = std::str::from_utf8(payload.get(*pos..end)?).ok()?;
                prev_py.clear();
                prev_py.push_str(s);
                *pos = end;
            } else {
                let lcp = usize::from(*payload.get(*pos)?);
                *pos = pos.checked_add(1)?;
                let suf_len = read_varint(payload, pos)?;
                let end = pos.checked_add(suf_len)?;
                let suf = std::str::from_utf8(payload.get(*pos..end)?).ok()?;
                if lcp > prev_py.len() || !prev_py.is_char_boundary(lcp) {
                    return None;
                }
                prev_py.truncate(lcp);
                prev_py.push_str(suf);
                *pos = end;
            }
        }

        let char_len: u16 = match cl_tag {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => read_varint(payload, pos)?.min(usize::from(u16::MAX)) as u16,
        };
        let text_len = if text_is_3x {
            usize::from(char_len).checked_mul(3)?
        } else {
            read_varint(payload, pos)?
        };
        let text_end = pos.checked_add(text_len)?;
        let text = std::str::from_utf8(payload.get(*pos..text_end)?).ok()?.to_string();
        *pos = text_end;

        let weight: u64 = match w_tag {
            0 => 0,
            1 => {
                let v = u64::from(*payload.get(*pos)?);
                *pos = pos.checked_add(1)?;
                v
            }
            2 => {
                let end = pos.checked_add(2)?;
                let v = u64::from(read_le_u16(payload.get(*pos..end)?));
                *pos = end;
                v
            }
            3 => {
                let end = pos.checked_add(3)?;
                let v = u64::from(read_le_u24(payload.get(*pos..end)?));
                *pos = end;
                v
            }
            4 => {
                let end = pos.checked_add(4)?;
                let v = u64::from(read_le_u32(payload.get(*pos..end)?));
                *pos = end;
                v
            }
            5 => {
                let end = pos.checked_add(8)?;
                let b = payload.get(*pos..end)?;
                let v = u64::from_le_bytes(b.try_into().ok()?);
                *pos = end;
                v
            }
            _ => return None,
        };

        let tone_pinyin = if tone_from_root {
            if need_tone {
                self.reconstruct_root_tone(&text, char_len)
            } else {
                String::new()
            }
        } else {
            let tlen = read_varint(payload, pos)?;
            if need_tone && tlen > 0 {
                let mut tp = String::new();
                for i in 0..tlen {
                    let tok = self.tone_tok(read_tok_id(payload, pos)?)?;
                    if i > 0 {
                        tp.push(' ');
                    }
                    tp.push_str(tok);
                }
                tp
            } else {
                for _ in 0..tlen {
                    read_tok_id(payload, pos)?;
                }
                String::new()
            }
        };

        Some(DecodedPinyinRow {
            pinyin: prev_py.clone(),
            text,
            weight,
            tone_pinyin,
            char_len,
        })
    }

    fn reconstruct_root_tone(&self, text: &str, char_len: u16) -> String {
        if char_len == 1 {
            return text
                .chars()
                .next()
                .and_then(|ch| self.root_info(ch))
                .map(|r| r.tone_pinyin)
                .unwrap_or_default();
        }
        let mut out = String::new();
        for (i, ch) in text.chars().enumerate() {
            if let Some(t) = self.root_first_tone(ch) {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(&t);
            }
        }
        out
    }

    fn decode_pinyin_by_index(&self, rec_idx: usize) -> Option<DecodedPinyinRow> {
        if rec_idx >= self.pinyin_count {
            return None;
        }
        let block_idx = rec_idx / PY_BLOCK;
        let in_block = rec_idx % PY_BLOCK;
        let blocks = self.sec(9);
        let payload = self.sec(10);
        let bp = block_idx.checked_mul(4)?;
        let bp4 = bp.checked_add(4)?;
        let mut pos = read_le_u32(blocks.get(bp..bp4)?) as usize;
        let mut prev_py = String::new();
        for step in 0..=in_block {
            let row = self.decode_pinyin_row_at(
                payload,
                &mut pos,
                step,
                &mut prev_py,
                step == in_block,
            )?;
            if step == in_block {
                return Some(row);
            }
        }
        None
    }

    fn scan_exact_and_prefix(&self, clean: &str, collect_prefix: bool) -> (Vec<DecodedPinyinRow>, Vec<DecodedPinyinRow>) {
        if self.pinyin_count == 0 {
            return (Vec::new(), Vec::new());
        }
        let blocks = self.sec(9);
        let n_blocks = blocks.len() / 4;
        let payload = self.sec(10);

        let mut lo = 0usize;
        let mut hi = n_blocks;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let first = self.block_first_pinyin(mid).unwrap_or("");
            if first < clean {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start_block = lo.saturating_sub(1);
        let mut exact = Vec::new();
        let mut prefix = Vec::new();

        for b in start_block..n_blocks {
            let Some(bp) = b.checked_mul(4) else { break };
            let Some(bp4) = bp.checked_add(4) else { break };
            let Some(off_bytes) = blocks.get(bp..bp4) else { break };
            let mut pos = read_le_u32(off_bytes) as usize;
            let block_rows = self
                .pinyin_count
                .saturating_sub(b.saturating_mul(PY_BLOCK))
                .min(PY_BLOCK);
            let mut prev_py = String::new();
            for local_idx in 0..block_rows {
                let Some(row) = self.decode_pinyin_row_at(payload, &mut pos, local_idx, &mut prev_py, true) else {
                    return (exact, prefix);
                };
                match row.pinyin.as_str().cmp(clean) {
                    Ordering::Less => {}
                    Ordering::Equal => exact.push(row),
                    Ordering::Greater => {
                        if collect_prefix && row.pinyin.starts_with(clean) {
                            prefix.push(row);
                        } else {
                            return (exact, prefix);
                        }
                    }
                }
            }
        }
        (exact, prefix)
    }

    fn single_char_records_for_syl(&self, syl: &str) -> Vec<DecodedPinyinRow> {
        let (exact, _) = self.scan_exact_and_prefix(syl, false);
        exact.into_iter().filter(|r| r.char_len == 1).collect()
    }

    fn is_valid_syllable(&self, s: &str) -> bool {
        if BUILTIN_PINYIN_SYLLABLES.binary_search(&s).is_ok() {
            return true;
        }
        let extra = self.sec(11);
        let mut pos = 0usize;
        while pos < extra.len() {
            let Some(len) = read_varint(extra, &mut pos) else { break };
            let Some(end) = pos.checked_add(len) else { break };
            let Some(slice) = extra.get(pos..end) else { break };
            pos = end;
            if slice == s.as_bytes() {
                return true;
            }
        }
        false
    }

    fn lookup_abbr_indices(&self, abbr: &str) -> Vec<u32> {
        let blocks = self.sec(12);
        let n_blocks = blocks.len() / 4;
        if n_blocks == 0 {
            return Vec::new();
        }
        let payload = self.sec(13);

        let block_first_key = |b: usize| -> Option<&str> {
            let bp = b.checked_mul(4)?;
            let bp4 = bp.checked_add(4)?;
            let mut pos = read_le_u32(blocks.get(bp..bp4)?) as usize;
            let len = read_varint(payload, &mut pos)?;
            let end = pos.checked_add(len)?;
            std::str::from_utf8(payload.get(pos..end)?).ok()
        };

        let mut lo = 0usize;
        let mut hi = n_blocks;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if block_first_key(mid).unwrap_or("") <= abbr {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return Vec::new();
        }
        let b = lo - 1;
        let Some(bp) = b.checked_mul(4) else { return Vec::new() };
        let Some(bp4) = bp.checked_add(4) else { return Vec::new() };
        let Some(off_b) = blocks.get(bp..bp4) else { return Vec::new() };
        let mut pos = read_le_u32(off_b) as usize;
        let block_end = if b + 1 < n_blocks {
            let Some(np) = (b + 1).checked_mul(4) else { return Vec::new() };
            let Some(np4) = np.checked_add(4) else { return Vec::new() };
            let Some(noff_b) = blocks.get(np..np4) else { return Vec::new() };
            (read_le_u32(noff_b) as usize).min(payload.len())
        } else {
            payload.len()
        };
        let block_slice = &payload[..block_end];
        let mut key = String::new();
        let mut local_idx = 0usize;
        while pos < block_end && local_idx < ABBR_BLOCK {
            if local_idx == 0 {
                let Some(len) = read_varint(block_slice, &mut pos) else { break };
                let Some(end) = pos.checked_add(len).filter(|&e| e <= block_end) else { break };
                let Some(s) = block_slice.get(pos..end).and_then(|b| std::str::from_utf8(b).ok()) else { break };
                key.clear();
                key.push_str(s);
                pos = end;
            } else {
                let Some(&lcp_b) = block_slice.get(pos) else { break };
                pos = match pos.checked_add(1) {
                    Some(next) => next,
                    None => break,
                };
                let lcp = usize::from(lcp_b);
                let Some(slen) = read_varint(block_slice, &mut pos) else { break };
                let Some(end) = pos.checked_add(slen).filter(|&e| e <= block_end) else { break };
                let Some(suf) = block_slice.get(pos..end).and_then(|b| std::str::from_utf8(b).ok()) else { break };
                if lcp > key.len() || !key.is_char_boundary(lcp) {
                    break;
                }
                key.truncate(lcp);
                key.push_str(suf);
                pos = end;
            }
            let Some(cnt) = read_varint(block_slice, &mut pos) else { break };
            let Some(end) = cnt
                .checked_mul(3)
                .and_then(|n| pos.checked_add(n))
                .filter(|&e| e <= block_end)
            else {
                break;
            };
            match key.as_str().cmp(abbr) {
                Ordering::Less => pos = end,
                Ordering::Equal => {
                    let mut out = Vec::with_capacity(cnt);
                    for i in 0..cnt {
                        let idx_off = pos + i * 3;
                        let Some(entry) = block_slice.get(idx_off..idx_off + 3) else { break };
                        out.push(read_le_u24(entry));
                    }
                    return out;
                }
                Ordering::Greater => break,
            }
            local_idx += 1;
        }
        Vec::new()
    }

    fn lookup_pinyin_impl(
        &self,
        query: &str,
        exact_limit: usize,
        fallback_limit: usize,
        annotate: impl Fn(&str) -> String,
    ) -> Vec<PinyinCandidate> {
        if exact_limit == 0 && fallback_limit == 0 {
            return Vec::new();
        }
        let Some((clean, explicit_parts)) = normalize_pinyin_query(query) else {
            return Vec::new();
        };
        let has_explicit_parts = !explicit_parts.is_empty();

        let (exact_rows, mut prefix_rows) = self.scan_exact_and_prefix(&clean, true);
        let cap_hint = exact_rows
            .len()
            .min(exact_limit)
            .max(fallback_limit.min(32));
        let mut results: Vec<PinyinCandidate> = Vec::with_capacity(cap_hint);
        let mut seen: HashSet<String> = HashSet::with_capacity(cap_hint.saturating_mul(2));

        let push_row = |rec: &DecodedPinyinRow,
                        cap: usize,
                        res: &mut Vec<PinyinCandidate>,
                        seen: &mut HashSet<String>| {
            if res.len() < cap && seen.insert(rec.text.clone()) {
                res.push(PinyinCandidate {
                    text: rec.text.clone(),
                    pinyin: rec.pinyin.clone(),
                    tone_pinyin: rec.tone_pinyin.clone(),
                    weight: rec.weight,
                    tiger_hint: annotate(&rec.text),
                });
            }
        };

        if has_explicit_parts {
            let expected = explicit_parts.len() as u16;
            for rec in exact_rows.iter().filter(|r| r.char_len == expected) {
                push_row(rec, exact_limit, &mut results, &mut seen);
                if results.len() >= exact_limit {
                    return results;
                }
            }
        }
        for rec in &exact_rows {
            push_row(rec, exact_limit, &mut results, &mut seen);
            if results.len() >= exact_limit {
                return results;
            }
        }
        if results.len() >= fallback_limit {
            return results;
        }

        prefix_rows.sort_by(|a, b| b.weight.cmp(&a.weight));
        for rec in &prefix_rows {
            push_row(rec, fallback_limit, &mut results, &mut seen);
            if results.len() >= fallback_limit {
                return results;
            }
        }

        if exact_rows.len() < 3 && results.len() < fallback_limit {
            let segmented = if (2..=4).contains(&explicit_parts.len())
                && explicit_parts.iter().all(|p| self.is_valid_syllable(p))
            {
                Some(explicit_parts)
            } else {
                segment_pinyin_pred(&clean, |s| self.is_valid_syllable(s))
                    .filter(|s| (2..=4).contains(&s.len()))
            };
            if let Some(syls) = segmented {
                let first_cands = self.single_char_records_for_syl(&syls[0]);
                if let Some(composed) =
                    self.synthesize_composed_candidate(&syls, &first_cands, &clean, &annotate)
                {
                    if seen.insert(composed.text.clone()) {
                        results.push(composed);
                    }
                }
                for rec in first_cands.iter().take(6) {
                    if results.len() >= fallback_limit {
                        break;
                    }
                    push_row(rec, fallback_limit, &mut results, &mut seen);
                }
            }
        }

        if results.len() < fallback_limit && clean.len() >= 2 && !has_explicit_parts {
            let abbr_hits = self.lookup_abbr_indices(&clean);
            for rec_idx in abbr_hits {
                if results.len() >= fallback_limit {
                    break;
                }
                if let Some(rec) = self.decode_pinyin_by_index(rec_idx as usize) {
                    push_row(&rec, fallback_limit, &mut results, &mut seen);
                }
            }
        }
        results
    }

    fn synthesize_composed_candidate(
        &self,
        syls: &[String],
        first_cands: &[DecodedPinyinRow],
        clean_pinyin: &str,
        annotate: &impl Fn(&str) -> String,
    ) -> Option<PinyinCandidate> {
        let mut composed_text = String::new();
        let mut composed_tones = Vec::with_capacity(syls.len());
        let mut min_weight = u64::MAX;

        for (pos, syl) in syls.iter().enumerate() {
            let owned_cands;
            let candidates: &[DecodedPinyinRow] = if pos == 0 {
                first_cands
            } else {
                owned_cands = self.single_char_records_for_syl(syl);
                &owned_cands
            };
            if candidates.is_empty() {
                return None;
            }
            let chosen = candidates
                .iter()
                .find(|rec| {
                    primary_toneless_reading(&rec.tone_pinyin).is_some_and(|p| p == syl.as_str())
                        && !(pos > 0 && is_modal_particle(&rec.text))
                })
                .or_else(|| {
                    candidates
                        .iter()
                        .find(|rec| !(pos > 0 && is_modal_particle(&rec.text)))
                })
                .unwrap_or(&candidates[0]);

            composed_text.push_str(&chosen.text);
            composed_tones.push(
                chosen
                    .tone_pinyin
                    .split_whitespace()
                    .next()
                    .unwrap_or(&chosen.pinyin)
                    .to_string(),
            );
            min_weight = min_weight.min(chosen.weight);
        }

        let tiger_hint = annotate(&composed_text);
        Some(PinyinCandidate {
            text: composed_text,
            pinyin: clean_pinyin.to_string(),
            tone_pinyin: composed_tones.join(" "),
            weight: (min_weight / 2).max(1),
            tiger_hint,
        })
    }

    fn lookup_symbols(
        &self,
        trigger_prefix: &str,
        custom: &[CustomPhraseEntry],
        limit: usize,
    ) -> Vec<SymbolCandidate> {
        if self.flags & FLAG_HAS_QUICK_SYMBOLS == 0 || self.stored_quick_symbols_count == 0 {
            return lookup_symbols_with_slice(
                trigger_prefix,
                custom,
                &default_quick_symbols(),
                limit,
            );
        }
        if limit == 0 || trigger_prefix.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<SymbolCandidate> = Vec::with_capacity(limit.min(32));
        let mut seen: HashSet<(String, String)> = HashSet::new();
        push_custom_symbols(trigger_prefix, custom, limit, &mut out, &mut seen);
        if out.len() >= limit {
            return out;
        }

        let qs = self.sec(14);
        let mut pos = 0usize;
        let mut idx = 0usize;
        let mut b_exact: Vec<(usize, i32, &str, &str, &str)> = Vec::new();
        let mut b_prefix: Vec<(usize, i32, &str, &str, &str)> = Vec::new();
        while pos < qs.len() {
            let Some(tlen) = read_varint(qs, &mut pos) else { break };
            let Some(tend) = pos.checked_add(tlen) else { break };
            let Some(trigger) = qs.get(pos..tend).and_then(|b| std::str::from_utf8(b).ok()) else { break };
            pos = tend;
            let Some(slen) = read_varint(qs, &mut pos) else { break };
            let Some(send) = pos.checked_add(slen) else { break };
            let Some(surface) = qs.get(pos..send).and_then(|b| std::str::from_utf8(b).ok()) else { break };
            pos = send;
            let Some(llen) = read_varint(qs, &mut pos) else { break };
            let Some(lend) = pos.checked_add(llen) else { break };
            let Some(label) = qs.get(pos..lend).and_then(|b| std::str::from_utf8(b).ok()) else { break };
            pos = lend;
            let Some(oend) = pos.checked_add(4) else { break };
            let Some(ord_b) = qs.get(pos..oend) else { break };
            let sort_order = read_le_i32(ord_b);
            pos = oend;
            if trigger == trigger_prefix {
                b_exact.push((idx, sort_order, trigger, surface, label));
            } else if trigger.starts_with(trigger_prefix) {
                b_prefix.push((idx, sort_order, trigger, surface, label));
            }
            idx += 1;
        }
        b_exact.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        b_prefix.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        for (_, _, trigger, surface_raw, label) in b_exact.into_iter().chain(b_prefix) {
            if out.len() >= limit {
                return out;
            }
            let surface = expand_macros_now(surface_raw);
            if seen.insert((trigger.to_string(), surface.clone())) {
                out.push(SymbolCandidate {
                    trigger: trigger.to_string(),
                    surface,
                    label: label.to_string(),
                    is_custom: false,
                });
            }
        }
        out
    }
}

fn parse_root_escape_tail(
    payload: &[u8],
    pos: &mut usize,
) -> Option<(u8, Option<u32>, usize, usize)> {
    let hdr = *payload.get(*pos)?;
    *pos = pos.checked_add(1)?;
    let short_mode = hdr & 0x07;
    let mut tlen = usize::from((hdr >> 3) & 0x03);
    let mut slen = usize::from((hdr >> 5) & 0x07);
    let short_inline = if short_mode == 5 {
        let end = pos.checked_add(3)?;
        let v = read_le_u24(payload.get(*pos..end)?);
        *pos = end;
        Some(v)
    } else {
        None
    };
    if slen == 7 {
        slen = read_varint(payload, pos)?;
    }
    if tlen == 3 {
        tlen = read_varint(payload, pos)?;
    }
    Some((short_mode, short_inline, slen, tlen))
}

fn normalize_pinyin_query(query: &str) -> Option<(String, Vec<String>)> {
    let mut raw_clean = String::with_capacity(query.len());
    for ch in query.chars() {
        if ch.is_ascii_alphabetic() {
            raw_clean.push(ch.to_ascii_lowercase());
        } else if matches!(ch, 'ü' | 'Ü') {
            raw_clean.push('v');
        } else if ch == '\'' && !raw_clean.is_empty() && !raw_clean.ends_with('\'') {
            raw_clean.push('\'');
        }
    }
    let raw_clean = raw_clean.trim_matches('\'');
    if raw_clean.is_empty() {
        return None;
    }
    let explicit_parts: Vec<String> = if raw_clean.contains('\'') {
        raw_clean
            .split('\'')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    } else {
        Vec::new()
    };
    let clean: String = raw_clean.chars().filter(|&c| c != '\'').collect();
    if clean.is_empty() {
        return None;
    }
    Some((clean, explicit_parts))
}

fn format_tiger_annotation_with(text: &str, lookup: impl Fn(char) -> Option<RootEntry>) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() == 1 {
        let Some(info) = lookup(chars[0]) else { return String::new() };
        let code_part = format_code_pair(&info.short_code, &info.full_code);
        let py = info.tone_pinyin.split_whitespace().next().unwrap_or("");
        let parts: Vec<&str> = [py, &code_part, &info.annotated_split]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        return parts.join(" · ");
    }

    let mut per_char = Vec::with_capacity(chars.len().min(4) + 1);
    let mut any_found = false;
    for &ch in chars.iter().take(4) {
        if let Some(info) = lookup(ch) {
            any_found = true;
            let code_part = format_code_pair(&info.short_code, &info.full_code);
            let split = truncate_split_tokens(&info.annotated_split, 3);
            per_char.push(if split.is_empty() {
                format!("{ch}[{code_part}]")
            } else {
                format!("{ch}[{code_part}: {split}]")
            });
        } else if is_cjk_char(ch) {
            per_char.push(ch.to_string());
        }
    }
    if !any_found {
        return String::new();
    }
    if chars.len() > 4 {
        per_char.push("…".to_string());
    }
    per_char.join(" · ")
}

fn push_custom_symbols(
    trigger_prefix: &str,
    custom: &[CustomPhraseEntry],
    limit: usize,
    out: &mut Vec<SymbolCandidate>,
    seen: &mut HashSet<(String, String)>,
) {
    let (mut c_exact, mut c_prefix) = (Vec::new(), Vec::new());
    for e in custom
        .iter()
        .filter(|e| e.enabled && (e.code.starts_with(';') || e.code.starts_with('/')))
    {
        if e.code == trigger_prefix {
            c_exact.push(e);
        } else if e.code.starts_with(trigger_prefix) {
            c_prefix.push(e);
        }
    }
    c_exact.sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.id.cmp(&b.id)));
    c_prefix.sort_by(|a, b| {
        a.sort_order
            .cmp(&b.sort_order)
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.id.cmp(&b.id))
    });

    for e in c_exact.into_iter().chain(c_prefix) {
        if out.len() >= limit {
            return;
        }
        let surface = expand_macros_now(&e.content);
        if seen.insert((e.code.clone(), surface.clone())) {
            let label = if e.comment.is_empty() {
                format!("自定义 {}", e.code)
            } else {
                e.comment.clone()
            };
            out.push(SymbolCandidate {
                trigger: e.code.clone(),
                surface,
                label,
                is_custom: true,
            });
        }
    }
}

fn lookup_symbols_with_slice(
    trigger_prefix: &str,
    custom: &[CustomPhraseEntry],
    quick_symbols: &[QuickSymbolRecord],
    limit: usize,
) -> Vec<SymbolCandidate> {
    if limit == 0 || trigger_prefix.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<SymbolCandidate> = Vec::with_capacity(limit.min(32));
    let mut seen: HashSet<(String, String)> = HashSet::new();
    push_custom_symbols(trigger_prefix, custom, limit, &mut out, &mut seen);
    if out.len() >= limit {
        return out;
    }

    let (mut b_exact, mut b_prefix) = (Vec::new(), Vec::new());
    for (idx, sym) in quick_symbols.iter().enumerate() {
        if sym.trigger == trigger_prefix {
            b_exact.push((idx, sym));
        } else if sym.trigger.starts_with(trigger_prefix) {
            b_prefix.push((idx, sym));
        }
    }
    b_exact.sort_by(|a, b| a.1.sort_order.cmp(&b.1.sort_order).then_with(|| a.0.cmp(&b.0)));
    b_prefix.sort_by(|a, b| a.1.sort_order.cmp(&b.1.sort_order).then_with(|| a.0.cmp(&b.0)));

    for (_, sym) in b_exact.into_iter().chain(b_prefix) {
        if out.len() >= limit {
            return out;
        }
        let surface = expand_macros_now(&sym.surface);
        if seen.insert((sym.trigger.clone(), surface.clone())) {
            out.push(SymbolCandidate {
                trigger: sym.trigger.clone(),
                surface,
                label: sym.label.clone(),
                is_custom: false,
            });
        }
    }
    out
}

// ============================================================================
// ParsedCompanion (in-memory TSV path for disk overrides & unit tests)
// ============================================================================

#[derive(Debug, Clone)]
struct ParsedCompanion {
    arena: String,
    roots: HashMap<char, RootEntry>,
    pinyin_entries: Vec<PinyinRecord>,
    single_char_by_syl: HashMap<String, Vec<u32>>,
    valid_syllables: HashSet<String>,
    abbr_index: HashMap<String, Vec<u32>>,
    quick_symbols: Vec<QuickSymbolRecord>,
}

impl ParsedCompanion {
    pub fn empty() -> Self {
        Self {
            arena: String::new(),
            roots: HashMap::new(),
            pinyin_entries: Vec::new(),
            single_char_by_syl: HashMap::new(),
            valid_syllables: builtin_pinyin_syllables(),
            abbr_index: HashMap::new(),
            quick_symbols: default_quick_symbols(),
        }
    }

    pub fn from_strs(roots_tsv: &str, quick_symbols_tsv: &str, pinyin_tsv: &str) -> Self {
        let roots = if roots_tsv.is_empty() {
            HashMap::new()
        } else {
            parse_tiger_roots(roots_tsv)
        };
        let parsed_syms = if quick_symbols_tsv.is_empty() {
            Vec::new()
        } else {
            parse_quick_symbols(quick_symbols_tsv)
        };
        let quick_symbols = if parsed_syms.is_empty() {
            default_quick_symbols()
        } else {
            parsed_syms
        };

        let mut arena = String::with_capacity(pinyin_tsv.len());
        let mut pinyin_entries = if pinyin_tsv.is_empty() {
            Vec::new()
        } else {
            parse_pinyin_lookup(pinyin_tsv, &mut arena)
        };
        pinyin_entries.sort_by(|a, b| {
            a.pinyin(&arena)
                .cmp(b.pinyin(&arena))
                .then_with(|| b.weight.cmp(&a.weight))
        });

        let mut valid_syllables = builtin_pinyin_syllables();
        let mut single_char_by_syl: HashMap<String, Vec<u32>> = HashMap::new();
        for (idx, rec) in pinyin_entries.iter().enumerate() {
            if rec.char_len == 1 {
                if rec.pinyin(&arena).len() >= 2 || matches!(rec.pinyin(&arena), "a" | "e" | "o") {
                    valid_syllables.insert(rec.pinyin(&arena).to_string());
                }
                single_char_by_syl
                    .entry(rec.pinyin(&arena).to_string())
                    .or_default()
                    .push(idx as u32);
            }
        }

        let mut abbr_index: HashMap<String, Vec<u32>> = HashMap::new();
        for (idx, rec) in pinyin_entries.iter().enumerate() {
            if rec.char_len >= 2 {
                if let Some(abbr) = compute_phrase_abbreviation(rec, &arena, &valid_syllables)
                    .filter(|a| a.len() >= 2)
                {
                    abbr_index.entry(abbr).or_default().push(idx as u32);
                }
            }
        }
        for indices in abbr_index.values_mut() {
            indices.sort_by(|&a, &b| {
                pinyin_entries[b as usize]
                    .weight
                    .cmp(&pinyin_entries[a as usize].weight)
            });
        }

        Self {
            arena,
            roots,
            pinyin_entries,
            single_char_by_syl,
            valid_syllables,
            abbr_index,
            quick_symbols,
        }
    }

    pub fn root_info(&self, ch: char) -> Option<&RootEntry> {
        self.roots.get(&ch)
    }

    pub fn format_tiger_annotation(&self, text: &str) -> String {
        format_tiger_annotation_with(text, |ch| self.roots.get(&ch).cloned())
    }

    fn lookup_pinyin_impl(
        &self,
        query: &str,
        exact_limit: usize,
        fallback_limit: usize,
        annotate: impl Fn(&str) -> String,
    ) -> Vec<PinyinCandidate> {
        if exact_limit == 0 && fallback_limit == 0 {
            return Vec::new();
        }
        let Some((clean, explicit_parts)) = normalize_pinyin_query(query) else {
            return Vec::new();
        };

        let exact_start = self
            .pinyin_entries
            .partition_point(|e| e.pinyin(&self.arena) < clean.as_str());
        let exact_end = self.pinyin_entries[exact_start..]
            .partition_point(|e| e.pinyin(&self.arena) == clean.as_str())
            + exact_start;
        let exact_slice = &self.pinyin_entries[exact_start..exact_end];

        let cap_hint = exact_slice
            .len()
            .min(exact_limit)
            .max(fallback_limit.min(32));
        let mut results: Vec<PinyinCandidate> = Vec::with_capacity(cap_hint);
        let mut seen: HashSet<String> = HashSet::with_capacity(cap_hint * 2);
        let push_rec = |rec: &PinyinRecord,
                        cap: usize,
                        res: &mut Vec<PinyinCandidate>,
                        seen: &mut HashSet<String>| {
            if res.len() < cap && seen.insert(rec.text(&self.arena).to_string()) {
                res.push(self.to_pinyin_candidate(rec, &annotate));
            }
        };

        if !explicit_parts.is_empty() {
            let expected = explicit_parts.len() as u16;
            for rec in exact_slice.iter().filter(|r| r.char_len == expected) {
                push_rec(rec, exact_limit, &mut results, &mut seen);
                if results.len() >= exact_limit {
                    return results;
                }
            }
        }
        for rec in exact_slice {
            push_rec(rec, exact_limit, &mut results, &mut seen);
            if results.len() >= exact_limit {
                return results;
            }
        }
        if results.len() >= fallback_limit {
            return results;
        }

        let mut prefix_indices: Vec<usize> = self.pinyin_entries[exact_end..]
            .iter()
            .take_while(|rec| rec.pinyin(&self.arena).starts_with(&clean))
            .enumerate()
            .map(|(off, _)| exact_end + off)
            .collect();
        prefix_indices
            .sort_by(|&a, &b| self.pinyin_entries[b].weight.cmp(&self.pinyin_entries[a].weight));
        for idx in prefix_indices {
            push_rec(&self.pinyin_entries[idx], fallback_limit, &mut results, &mut seen);
            if results.len() >= fallback_limit {
                return results;
            }
        }

        if exact_slice.len() < 3 && results.len() < fallback_limit {
            let segmented = if (2..=4).contains(&explicit_parts.len())
                && explicit_parts
                    .iter()
                    .all(|p| self.valid_syllables.contains(p.as_str()))
            {
                Some(explicit_parts.clone())
            } else {
                segment_pinyin(&clean, &self.valid_syllables)
                    .filter(|s| (2..=4).contains(&s.len()))
            };
            if let Some(syls) = segmented {
                if let Some(composed) =
                    self.synthesize_composed_candidate(&syls, &clean, &annotate)
                {
                    if seen.insert(composed.text.clone()) {
                        results.push(composed);
                    }
                }
                if let Some(first_indices) = self.single_char_by_syl.get(&syls[0]) {
                    for &idx in first_indices.iter().take(6) {
                        if results.len() >= fallback_limit {
                            break;
                        }
                        push_rec(
                            &self.pinyin_entries[idx as usize],
                            fallback_limit,
                            &mut results,
                            &mut seen,
                        );
                    }
                }
            }
        }

        if results.len() < fallback_limit && clean.len() >= 2 && explicit_parts.is_empty() {
            if let Some(abbr_hits) = self.abbr_index.get(&clean) {
                for &idx in abbr_hits {
                    if results.len() >= fallback_limit {
                        break;
                    }
                    push_rec(
                        &self.pinyin_entries[idx as usize],
                        fallback_limit,
                        &mut results,
                        &mut seen,
                    );
                }
            }
        }
        results
    }

    pub fn lookup_symbols(
        &self,
        trigger_prefix: &str,
        custom: &[CustomPhraseEntry],
        limit: usize,
    ) -> Vec<SymbolCandidate> {
        lookup_symbols_with_slice(trigger_prefix, custom, &self.quick_symbols, limit)
    }

    fn to_pinyin_candidate(
        &self,
        rec: &PinyinRecord,
        annotate: &impl Fn(&str) -> String,
    ) -> PinyinCandidate {
        PinyinCandidate {
            text: rec.text(&self.arena).to_string(),
            pinyin: rec.pinyin(&self.arena).to_string(),
            tone_pinyin: rec.tone_pinyin(&self.arena).to_string(),
            weight: rec.weight,
            tiger_hint: annotate(rec.text(&self.arena)),
        }
    }

    fn synthesize_composed_candidate(
        &self,
        syls: &[String],
        clean_pinyin: &str,
        annotate: &impl Fn(&str) -> String,
    ) -> Option<PinyinCandidate> {
        let mut composed_text = String::new();
        let mut composed_tones = Vec::with_capacity(syls.len());
        let mut min_weight = u64::MAX;

        for (pos, syl) in syls.iter().enumerate() {
            let candidates = self.single_char_by_syl.get(syl)?;
            if candidates.is_empty() {
                return None;
            }
            let chosen_idx = candidates
                .iter()
                .copied()
                .find(|&idx| {
                    let rec = &self.pinyin_entries[idx as usize];
                    primary_toneless_reading(rec.tone_pinyin(&self.arena))
                        .is_some_and(|p| p == syl.as_str())
                        && !(pos > 0 && is_modal_particle(rec.text(&self.arena)))
                })
                .or_else(|| {
                    candidates.iter().copied().find(|&idx| {
                        !(pos > 0 && is_modal_particle(self.pinyin_entries[idx as usize].text(&self.arena)))
                    })
                })
                .unwrap_or(candidates[0]);

            let rec = &self.pinyin_entries[chosen_idx as usize];
            composed_text.push_str(rec.text(&self.arena));
            composed_tones.push(
                rec.tone_pinyin(&self.arena)
                    .split_whitespace()
                    .next()
                    .unwrap_or(rec.pinyin(&self.arena))
                    .to_string(),
            );
            min_weight = min_weight.min(rec.weight);
        }

        let tiger_hint = annotate(&composed_text);
        Some(PinyinCandidate {
            text: composed_text,
            pinyin: clean_pinyin.to_string(),
            tone_pinyin: composed_tones.join(" "),
            weight: (min_weight / 2).max(1),
            tiger_hint,
        })
    }
}

fn format_code_pair(short_code: &str, full_code: &str) -> String {
    if short_code.is_empty() || short_code == full_code {
        full_code.to_string()
    } else if full_code.is_empty() {
        short_code.to_string()
    } else {
        format!("{short_code}/{full_code}")
    }
}

fn truncate_split_tokens(annotated_split: &str, max_tokens: usize) -> String {
    let tokens: Vec<&str> = annotated_split.split_whitespace().collect();
    if tokens.len() <= max_tokens {
        annotated_split.to_string()
    } else {
        format!("{}…", tokens[..max_tokens].join(" "))
    }
}

fn is_modal_particle(text: &str) -> bool {
    matches!(text, "吗" | "嘛" | "呢" | "吧" | "啊" | "呀" | "啦" | "哦" | "呗")
}

pub(crate) fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3007}' | '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2CEAF}' | '\u{2CEB0}'..='\u{2EBEF}' | '\u{2EBF0}'..='\u{2EE5F}'
            | '\u{2F800}'..='\u{2FA1F}' | '\u{30000}'..='\u{323AF}'
    )
}

fn strip_tone_char(ch: char) -> Option<char> {
    match ch {
        'a'..='z' => Some(ch),
        'A'..='Z' => Some(ch.to_ascii_lowercase()),
        'ā' | 'á' | 'ǎ' | 'à' => Some('a'),
        'ē' | 'é' | 'ě' | 'è' | 'ê' => Some('e'),
        'ī' | 'í' | 'ǐ' | 'ì' => Some('i'),
        'ō' | 'ó' | 'ǒ' | 'ò' => Some('o'),
        'ū' | 'ú' | 'ǔ' | 'ù' => Some('u'),
        'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ü' => Some('v'),
        'ń' | 'ň' | 'ǹ' => Some('n'),
        'ḿ' => Some('m'),
        _ => None,
    }
}

fn primary_toneless_reading(tone_pinyin: &str) -> Option<String> {
    let out: String = tone_pinyin
        .split_whitespace()
        .next()?
        .chars()
        .filter_map(strip_tone_char)
        .collect();
    (!out.is_empty()).then_some(out)
}

fn compute_phrase_abbreviation(
    rec: &PinyinRecord,
    arena: &str,
    valid_syllables: &HashSet<String>,
) -> Option<String> {
    let tone_parts: Vec<&str> = rec.tone_pinyin(arena).split_whitespace().collect();
    if tone_parts.len() == rec.char_len as usize {
        if let Some(abbr) = tone_parts
            .iter()
            .map(|p| p.chars().next().and_then(strip_tone_char))
            .collect::<Option<String>>()
        {
            if rec
                .pinyin(arena)
                .starts_with(abbr.chars().next().unwrap_or('\0'))
            {
                return Some(abbr);
            }
        }
    }
    let syls = segment_pinyin(rec.pinyin(arena), valid_syllables)?;
    (syls.len() >= 2).then(|| syls.into_iter().map(|s| s.chars().next()).collect())?
}

fn segment_pinyin(s: &str, valid_syllables: &HashSet<String>) -> Option<Vec<String>> {
    segment_pinyin_pred(s, |cand| valid_syllables.contains(cand))
}

fn segment_pinyin_pred(s: &str, is_valid: impl Fn(&str) -> bool) -> Option<Vec<String>> {
    if s.is_empty() || !s.is_ascii() {
        return None;
    }
    let (mut out, mut failed_mask) = (Vec::with_capacity(4), 0u64);
    segment_backtrack(s, 0, &is_valid, &mut out, &mut failed_mask)
        .then(|| out.into_iter().map(str::to_string).collect())
}

fn segment_backtrack<'a>(
    s: &'a str,
    pos: usize,
    is_valid: &impl Fn(&str) -> bool,
    out: &mut Vec<&'a str>,
    failed: &mut u64,
) -> bool {
    if pos == s.len() {
        return true;
    }
    if pos < 64 && (*failed & (1u64 << pos)) != 0 {
        return false;
    }
    for len in (1..=(s.len() - pos).min(6)).rev() {
        let cand = &s[pos..pos + len];
        if (len > 1 || matches!(cand, "a" | "e" | "o")) && is_valid(cand) {
            out.push(cand);
            if segment_backtrack(s, pos + len, is_valid, out, failed) {
                return true;
            }
            out.pop();
        }
    }
    if pos < 64 {
        *failed |= 1u64 << pos;
    }
    false
}

fn tsv_rows(raw: &str) -> impl Iterator<Item = &str> {
    raw.lines()
        .map(|l| l.trim_start_matches('\u{feff}').trim_end_matches(&['\r', '\n'][..]))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
}

fn normalize_whitespace_field(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut prev_space = false;
    let mut needs_norm = false;
    for ch in trimmed.chars() {
        if ch == ' ' {
            if prev_space {
                needs_norm = true;
                break;
            }
            prev_space = true;
        } else if ch.is_whitespace() {
            needs_norm = true;
            break;
        } else {
            prev_space = false;
        }
    }
    if !needs_norm {
        return trimmed.to_string();
    }
    let mut out = String::with_capacity(trimmed.len());
    for (i, tok) in trimmed.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

fn parse_tiger_roots(raw: &str) -> HashMap<char, RootEntry> {
    let mut map = HashMap::with_capacity(108_000);
    for line in tsv_rows(raw) {
        let mut cols = line.split('\t');
        let Some(ch_str) = cols.next() else { continue };
        let mut chars = ch_str.chars();
        let (Some(ch), None) = (chars.next(), chars.next()) else { continue };
        map.entry(ch).or_insert(RootEntry {
            full_code: cols.next().unwrap_or("").trim().to_string(),
            short_code: cols.next().unwrap_or("").trim().to_string(),
            annotated_split: normalize_whitespace_field(cols.next().unwrap_or("")),
            tone_pinyin: normalize_whitespace_field(cols.next().unwrap_or("")),
        });
    }
    map
}

fn parse_pinyin_lookup(raw: &str, arena: &mut String) -> Vec<PinyinRecord> {
    let mut entries = Vec::with_capacity(100_000);
    for line in tsv_rows(raw) {
        let mut cols = line.split('\t');
        let (Some(py_raw), Some(text_raw)) = (cols.next(), cols.next()) else { continue };
        let (pinyin, text) = (
            py_raw.trim().to_ascii_lowercase(),
            text_raw.trim().trim_start_matches('\u{feff}').to_string(),
        );
        if pinyin.is_empty() || text.is_empty() {
            continue;
        }
        let weight = cols
            .next()
            .and_then(|w| w.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let tone_pinyin = normalize_whitespace_field(cols.next().unwrap_or(""));
        let char_len = text.chars().count().min(u16::MAX as usize) as u16;
        entries.push(PinyinRecord {
            pinyin: TextRange::insert(arena, &pinyin),
            text: TextRange::insert(arena, &text),
            weight,
            tone_pinyin: TextRange::insert(arena, &tone_pinyin),
            char_len,
        });
    }
    entries
}

fn parse_quick_symbols(raw: &str) -> Vec<QuickSymbolRecord> {
    let mut list = Vec::with_capacity(720);
    for line in tsv_rows(raw) {
        let mut cols = line.split('\t');
        let (Some(trig), Some(surf)) = (cols.next(), cols.next()) else { continue };
        let (trigger, surface) = (
            trig.trim().to_string(),
            surf.trim_start_matches('\u{feff}').to_string(),
        );
        if trigger.is_empty() || surface.is_empty() {
            continue;
        }
        let label = cols.next().unwrap_or("").trim().to_string();
        let sort_order = cols
            .next()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(10);
        list.push(QuickSymbolRecord {
            trigger,
            surface,
            label,
            sort_order,
        });
    }
    list
}

fn default_quick_symbols() -> Vec<QuickSymbolRecord> {
    [
        ("/rq", "{DATE_ISO}", "当前日期 (YYYY-MM-DD)", 1),
        ("/rq", "{DATE_CN}", "中文日期 (YYYY年MM月DD日)", 2),
        ("/rq", "{DATE_COMPACT}", "紧凑日期 (YYYYMMDD)", 3),
        ("/sj", "{TIME_HM}", "当前时间 (HH:MM)", 1),
        ("/sj", "{TIME_HMS}", "精确时间 (HH:MM:SS)", 2),
        ("/dt", "{DATETIME_ISO}", "日期时间", 1),
        ("/xq", "{WEEKDAY_CN}", "当前星期 (星期X)", 1),
        ("/xq", "{WEEKDAY_ZHOU}", "当前周几 (周X)", 2),
        (";a", "！", "虎码快符 ;a", 2),
        (";b", "》", "虎码快符 ;b", 3),
        (";c", "】", "虎码快符 ;c", 4),
        (";d", "、", "虎码快符 ;d", 5),
        (";e", "（", "虎码快符 ;e", 6),
        (";f", "“", "虎码快符 ;f", 7),
        (";g", "”", "虎码快符 ;g", 8),
        (";h", "『", "虎码快符 ;h", 9),
        (";i", "——", "虎码快符 ;i", 10),
        (";j", "』", "虎码快符 ;j", 11),
        (";k", "￥", "虎码快符 ;k", 12),
        (";l", "%", "虎码快符 ;l", 13),
        (";m", "」", "虎码快符 ;m", 14),
        (";n", "「", "虎码快符 ;n", 15),
        (";o", "〖", "虎码快符 ;o", 16),
        (";p", "〗", "虎码快符 ;p", 17),
        (";q", "：“", "虎码快符 ;q", 18),
        (";r", "）", "虎码快符 ;r", 19),
        (";s", "……", "虎码快符 ;s", 20),
        (";t", "→", "虎码快符 ;t", 21),
        (";u", "~", "虎码快符 ;u", 22),
        (";v", "《", "虎码快符 ;v", 23),
        (";w", "？", "虎码快符 ;w", 24),
        (";x", "【", "虎码快符 ;x", 25),
        (";y", "·", "虎码快符 ;y", 26),
        (";z", "|", "虎码快符 ;z", 27),
        (";;", "：", "双击分号快符", 1),
        (";", "：", "分号快符 (空格直出)", 1),
        ("/dui", "✅", "符号 /dui", 10),
        ("/cuo", "❌", "符号 /cuo", 10),
        ("/pi", "π", "符号 /pi", 10),
    ]
    .into_iter()
    .map(|(t, s, l, o)| QuickSymbolRecord {
        trigger: t.to_string(),
        surface: s.to_string(),
        label: l.to_string(),
        sort_order: o,
    })
    .collect()
}

const BUILTIN_PINYIN_SYLLABLES: &[&str] = &[
    "a", "ai", "an", "ang", "ao", "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi",
    "bian", "biao", "bie", "bin", "bing", "bo", "bu", "ca", "cai", "can", "cang", "cao", "ce",
    "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong",
    "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou",
    "cu", "cuan", "cui", "cun", "cuo", "da", "dai", "dan", "dang", "dao", "de", "dei", "den",
    "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui",
    "dun", "duo", "e", "ei", "en", "eng", "er", "fa", "fan", "fang", "fei", "fen", "feng", "fiao",
    "fo", "fou", "fu", "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong",
    "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo", "ha", "hai", "han", "hang",
    "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui",
    "hun", "huo", "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju",
    "juan", "jue", "jun", "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong",
    "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo", "la", "lai", "lan", "lang",
    "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu",
    "lo", "long", "lou", "lu", "luan", "lue", "lun", "luo", "lv", "lve", "ma", "mai", "man",
    "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu",
    "mo", "mou", "mu", "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian",
    "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nue", "nuo", "nv",
    "nve", "o", "ou", "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian",
    "piao", "pie", "pin", "ping", "po", "pou", "pu", "qi", "qia", "qian", "qiang", "qiao", "qie",
    "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun", "ran", "rang", "rao", "re", "ren",
    "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo", "sa", "sai", "san",
    "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei",
    "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun",
    "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo", "ta", "tai", "tan", "tang",
    "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan",
    "tui", "tun", "tuo", "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu", "xi", "xia",
    "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan",
    "yue", "yun", "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai",
    "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua",
    "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui",
    "zun", "zuo",
];

fn builtin_pinyin_syllables() -> HashSet<String> {
    BUILTIN_PINYIN_SYLLABLES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

pub(crate) fn expand_macros_now(template: &str) -> String {
    if !template.contains('{') {
        template.to_string()
    } else {
        expand_macros_at(template, crate::now_unix_secs() as i64)
    }
}

pub(crate) fn expand_macros_at(template: &str, unix_secs: i64) -> String {
    if !template.contains('{') {
        return template.to_string();
    }
    let local_secs = unix_secs + 8 * 3600;
    let (days, rem) = (
        local_secs.div_euclid(86_400),
        local_secs.rem_euclid(86_400) as u32,
    );
    let (hour, minute, second) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let (year, month, day) = civil_from_days(days);
    let wd = ["一", "二", "三", "四", "五", "六", "日"][(days + 3).rem_euclid(7) as usize];

    let mut out = template.to_string();
    for (pat, val) in [
        ("{DATE_ISO}", format!("{year:04}-{month:02}-{day:02}")),
        ("{DATE_CN}", format!("{year:04}年{month:02}月{day:02}日")),
        ("{DATE_COMPACT}", format!("{year:04}{month:02}{day:02}")),
        ("{TIME_HM}", format!("{hour:02}:{minute:02}")),
        ("{TIME_HMS}", format!("{hour:02}:{minute:02}:{second:02}")),
        (
            "{DATETIME_ISO}",
            format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}"),
        ),
        ("{WEEKDAY_CN}", format!("星期{wd}")),
        ("{WEEKDAY_ZHOU}", format!("周{wd}")),
    ] {
        if out.contains(pat) {
            out = out.replace(pat, &val);
        }
    }
    out
}

fn civil_from_days(days_since_unix_epoch: i64) -> (i32, u32, u32) {
    let z = days_since_unix_epoch + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    ((y + i64::from(m <= 2)) as i32, m as u32, d as u32)
}

#[cfg(test)]
mod lazy_tests {
    use super::*;

    #[test]
    fn builtin_syllables_table_is_strictly_sorted() {
        assert!(BUILTIN_PINYIN_SYLLABLES.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn startup_counts_do_not_initialize_companion_indexes() {
        let dir = std::env::temp_dir().join(format!("tiger_lazy_companion_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let pinyin =
            "# comment\n\u{feff}ni\t你\t100\tnǐ\r\nNIHAO\t你好\t90\tnǐ hǎo\ninvalid\nempty\t \n\n";
        let symbols = "# comment\n/a\t甲\tlabel\t1\ninvalid\n\t乙\n";
        fs::write(dir.join("pinyin_lookup.tsv"), pinyin).unwrap();
        fs::write(dir.join("quick_symbols.tsv"), symbols).unwrap();
        fs::write(dir.join("tiger_roots.tsv"), "你\tjxy\tjx\t人 尔\tnǐ\n").unwrap();
        let lazy = CompanionAssets::load_from_dir(&dir);
        let owned = CompanionAssets::from_strs("你\tjxy\tjx\t人 尔\tnǐ\n", symbols, pinyin);
        assert_eq!(lazy.pinyin_entry_count(), owned.pinyin_entry_count());
        assert_eq!(lazy.quick_symbol_count(), owned.quick_symbol_count());
        assert!(lazy.parsed.get().is_none());
        let a = lazy.lookup_pinyin("nihao", 5);
        let b = owned.lookup_pinyin("nihao", 5);
        assert_eq!(
            a.iter()
                .map(|c| (&c.text, &c.tone_pinyin, c.weight, &c.tiger_hint))
                .collect::<Vec<_>>(),
            b.iter()
                .map(|c| (&c.text, &c.tone_pinyin, c.weight, &c.tiger_hint))
                .collect::<Vec<_>>()
        );
        assert!(lazy.parsed.get().is_some());
        assert_eq!(lazy.root_info('你').unwrap().full_code, "jxy");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cached_counts_do_not_open_companion_files() {
        let lazy = CompanionAssets::load_from_dir_with_counts(
            Path::new("/nonexistent/tiger-companion"),
            123,
            456,
        );
        assert_eq!(
            (lazy.pinyin_entry_count(), lazy.quick_symbol_count()),
            (123, 456)
        );
        assert!(lazy.parsed.get().is_none());
        assert!(CompanionAssets::empty().parsed.get().is_some());
    }

    #[test]
    fn compiled_companion_roundtrip_edge_cases() {
        let roots = concat!(
            "你\tjxy\tjx\t人[j] 尔[xy]\tnǐ\n",
            "好\tfz\tfz\t女[f] 子[z]\thǎo hào\n",
            "𠀀\tABC12\tXY\t一[a] 二[b] 三[c] 四[d] 五[e] 六[f] 七[g] 八[h]\tyī èr sān sì\n",
            "饕\tdfaq\tdf\t号[d] 食[f] 珍[a] 骨[q]\ttāo\n",
            "餮\tgjeq\tgj\t夕[g] 匕[j] 食[e] 骨[q]\ttiè\n",
            "虎\tabcd\txy\t虍[ab] 几[cd]\thǔ\n",
        );
        let symbols = "/a\t甲\t测试甲\t1\n/ab\t乙\t测试乙\t2\n";
        let pinyin = concat!(
            "ni\t你\t5000000000\tnǐ\n",
            "hao\t好\t1000\thǎo\n",
            "nihao\t你好\t900\tnǐ hǎo\n",
            "taotie\t饕餮\t800\ttāo tiè\n",
            "tao\t饕\t700\ttāo\n",
            "tie\t餮\t600\ttiè\n",
            "hu\t虎\t500\thǔ\n",
            "huma\t虎码\t0\thǔ mǎ\n",
            "ma\t码\t400\tmǎ\n",
            "xyz\t𠀀\t10\tyī\n",
        );

        let (blob, py_cnt, sym_cnt) =
            CompanionAssets::encode_from_strs(roots, symbols, pinyin).unwrap();
        let owned = CompanionAssets::from_strs(roots, symbols, pinyin);
        let shared: SharedBytes = Arc::new(blob);
        let len = (*shared).as_ref().len();
        let mapped = CompanionAssets::from_compiled_slice(shared, 0, len, true).unwrap();

        assert_eq!((mapped.pinyin_entry_count(), mapped.quick_symbol_count()), (py_cnt, sym_cnt));
        assert_eq!((py_cnt, sym_cnt), (owned.pinyin_entry_count(), owned.quick_symbol_count()));
        assert!(mapped.parsed.get().is_none());

        for ch in ['你', '好', '𠀀', '饕', '餮', '虎', '无'] {
            let a = mapped.root_info(ch);
            let b = owned.root_info(ch);
            assert_eq!(
                a.map(|r| (r.full_code, r.short_code, r.annotated_split, r.tone_pinyin)),
                b.map(|r| (r.full_code, r.short_code, r.annotated_split, r.tone_pinyin)),
                "root mismatch for {ch}"
            );
        }
        for txt in ["你", "饕餮", "虎", "你好饕餮虎", "无"] {
            assert_eq!(mapped.format_tiger_annotation(txt), owned.format_tiger_annotation(txt));
        }
        for q in ["ni", "nihao", "ni'hao", "taotie", "tt", "nh", "huma", "tao", "n", "xyz", "nope"] {
            let a = mapped.lookup_pinyin(q, 10);
            let b = owned.lookup_pinyin(q, 10);
            assert_eq!(
                a.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                b.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                "lookup_pinyin mismatch for {q}"
            );
        }
        assert_eq!(
            mapped.lookup_symbols("/a", &[], 5).iter().map(|s| (&s.trigger, &s.surface, &s.label)).collect::<Vec<_>>(),
            owned.lookup_symbols("/a", &[], 5).iter().map(|s| (&s.trigger, &s.surface, &s.label)).collect::<Vec<_>>(),
        );
        assert!(mapped.parsed.get().is_none());
    }

    #[test]
    fn real_data_compiled_companion_exact_parity_and_size() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if !data_dir.join("tiger_roots.tsv").is_file() {
            return;
        }
        let roots = fs::read_to_string(data_dir.join("tiger_roots.tsv")).unwrap();
        let symbols = fs::read_to_string(data_dir.join("quick_symbols.tsv")).unwrap();
        let pinyin = fs::read_to_string(data_dir.join("pinyin_lookup.tsv")).unwrap();

        let (blob, py_cnt, sym_cnt) =
            CompanionAssets::encode_from_strs(&roots, &symbols, &pinyin).unwrap();
        assert!(
            blob.len() < 2_500_000,
            "TGRCMP01 unexpectedly large: {} bytes",
            blob.len()
        );

        let owned = CompanionAssets::from_strs(&roots, &symbols, &pinyin);
        let shared: SharedBytes = Arc::new(blob);
        let len = (*shared).as_ref().len();
        let mapped = CompanionAssets::from_compiled_slice(shared, 0, len, true).unwrap();

        assert_eq!(mapped.pinyin_entry_count(), owned.pinyin_entry_count());
        assert_eq!(mapped.quick_symbol_count(), owned.quick_symbol_count());
        assert_eq!((py_cnt, sym_cnt), (owned.pinyin_entry_count(), owned.quick_symbol_count()));

        for ch in ['我', '一', '的', '你', '虎', '饕', '餮', '𠀀', '龥'] {
            let a = mapped.root_info(ch);
            let b = owned.root_info(ch);
            assert_eq!(
                a.map(|r| (r.full_code, r.short_code, r.annotated_split, r.tone_pinyin)),
                b.map(|r| (r.full_code, r.short_code, r.annotated_split, r.tone_pinyin)),
                "root_info mismatch for {ch}"
            );
        }
        for txt in ["我", "一", "饕餮", "你好世界虎码", "不存在的字"] {
            assert_eq!(mapped.format_tiger_annotation(txt), owned.format_tiger_annotation(txt));
        }
        for q in [
            "nihao", "taotie", "tao'tie", "xi'an", "huma", "tt", "nh", "tao", "s", "shurufa", "zhongguo", "lv", "nv",
        ] {
            let a = mapped.lookup_pinyin(q, 20);
            let b = owned.lookup_pinyin(q, 20);
            assert_eq!(
                a.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                b.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                "lookup_pinyin mismatch for {q}"
            );
        }
        for q in ["tao", "s", "ni"] {
            let a = mapped.lookup_pinyin_all_exact(q, 64);
            let b = owned.lookup_pinyin_all_exact(q, 64);
            assert_eq!(
                a.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                b.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                "lookup_pinyin_all_exact mismatch for {q}"
            );
        }
        for trig in [";", ";;", ";a", "/rq", "/dui", "/pi", "/x"] {
            let a = mapped.lookup_symbols(trig, &[], 20);
            let b = owned.lookup_symbols(trig, &[], 20);
            assert_eq!(
                a.iter().map(|s| (&s.trigger, &s.surface, &s.label, s.is_custom)).collect::<Vec<_>>(),
                b.iter().map(|s| (&s.trigger, &s.surface, &s.label, s.is_custom)).collect::<Vec<_>>(),
                "lookup_symbols mismatch for {trig}"
            );
        }
        assert!(mapped.parsed.get().is_none());
    }

    fn build_raw_tgrcmp01(
        flags: u32,
        roots_count: u32,
        pinyin_count: u32,
        qs_count: u32,
        source_hashes: [u64; 3],
        sections: [&[u8]; COMP_SECTION_COUNT],
    ) -> Vec<u8> {
        let total_payload: usize = sections.iter().map(|s| s.len()).sum();
        let mut out = vec![0u8; COMP_HEADER_SIZE];
        out.reserve(total_payload);
        let mut meta = [(0u32, 0u32); COMP_SECTION_COUNT];
        for (i, sec) in sections.iter().enumerate() {
            meta[i] = (out.len() as u32, sec.len() as u32);
            out.extend_from_slice(sec);
        }
        out[0..8].copy_from_slice(COMP_MAGIC);
        out[8..12].copy_from_slice(&COMP_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&roots_count.to_le_bytes());
        out[20..24].copy_from_slice(&pinyin_count.to_le_bytes());
        out[24..28].copy_from_slice(&qs_count.to_le_bytes());
        out[28..32].copy_from_slice(&0u32.to_le_bytes());
        for (i, &h) in source_hashes.iter().enumerate() {
            let p = COMP_SOURCE_HASHES_OFFSET + i * 8;
            out[p..p + 8].copy_from_slice(&h.to_le_bytes());
        }
        for (i, &(off, len)) in meta.iter().enumerate() {
            let p = COMP_SECTIONS_OFFSET + i * 8;
            out[p..p + 4].copy_from_slice(&off.to_le_bytes());
            out[p + 4..p + 8].copy_from_slice(&len.to_le_bytes());
        }
        out
    }

    #[test]
    fn crafted_tgrcmp01_rejects_oversized_counts_and_bad_block_tables() {
        let empty: [&[u8]; COMP_SECTION_COUNT] = [&[]; COMP_SECTION_COUNT];
        for &(roots_cnt, py_cnt) in &[
            (0u32, 0xFFFF_FFF1u32),
            (0xFFFF_FFF1u32, 0u32),
            (0u32, 0x0100_0000u32),
            (0x0100_0000u32, 0u32),
        ] {
            let blob = build_raw_tgrcmp01(0, roots_cnt, py_cnt, 0, [0; 3], empty);
            let len = blob.len();
            let shared: SharedBytes = Arc::new(blob);
            assert!(
                CompanionAssets::from_compiled_slice(shared.clone(), 0, len, true).is_err(),
                "validate=true must reject roots={roots_cnt:#x} py={py_cnt:#x}"
            );
            assert!(
                CompanionAssets::from_compiled_slice(shared, 0, len, false).is_err(),
                "validate=false must reject roots={roots_cnt:#x} py={py_cnt:#x}"
            );
        }

        // Unaligned abbr_blocks (len % 4 != 0) must be rejected unconditionally.
        let mut secs = empty;
        secs[12] = &[0u8; 3];
        let blob = build_raw_tgrcmp01(0, 0, 0, 0, [0; 3], secs);
        let len = blob.len();
        let shared: SharedBytes = Arc::new(blob);
        assert!(CompanionAssets::from_compiled_slice(shared.clone(), 0, len, true).is_err());
        assert!(CompanionAssets::from_compiled_slice(shared, 0, len, false).is_err());
    }

    #[test]
    fn crafted_tgrcmp01_abbr_overflow_and_oob_offsets_are_safe() {
        // 1. Huge abbr count (usize::MAX / 2) in abbr_payload with matching key "tt".
        let mut abbr_payload = Vec::new();
        write_varint(2, &mut abbr_payload);
        abbr_payload.extend_from_slice(b"tt");
        write_varint(usize::MAX / 2, &mut abbr_payload);
        abbr_payload.extend_from_slice(&[0u8; 6]);
        let abbr_blocks = 0u32.to_le_bytes();

        let mut secs: [&[u8]; COMP_SECTION_COUNT] = [&[]; COMP_SECTION_COUNT];
        secs[12] = &abbr_blocks;
        secs[13] = &abbr_payload;
        let blob = build_raw_tgrcmp01(FLAG_HAS_PINYIN, 0, 0, 0, [0; 3], secs);
        let len = blob.len();
        let shared: SharedBytes = Arc::new(blob);
        assert!(CompanionAssets::from_compiled_slice(shared.clone(), 0, len, true).is_err());
        let unval = CompanionAssets::from_compiled_slice(shared, 0, len, false).unwrap();
        assert!(unval.lookup_pinyin("tt", 10).is_empty());

        // 2. Out-of-bounds abbr_blocks offsets (0x7FFF_FFFF) as both start and next block end.
        let mut oob_blocks = Vec::new();
        oob_blocks.extend_from_slice(&0u32.to_le_bytes());
        oob_blocks.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        secs[12] = &oob_blocks;
        let blob2 = build_raw_tgrcmp01(FLAG_HAS_PINYIN, 0, 0, 0, [0; 3], secs);
        let len2 = blob2.len();
        let shared2: SharedBytes = Arc::new(blob2);
        assert!(CompanionAssets::from_compiled_slice(shared2.clone(), 0, len2, true).is_err());
        let unval2 = CompanionAssets::from_compiled_slice(shared2, 0, len2, false).unwrap();
        assert!(unval2.lookup_pinyin("tt", 10).is_empty());
        assert!(unval2.lookup_pinyin("zz", 10).is_empty());

        // 3. Single OOB block start offset 0x7FFF_FFFF.
        let oob_single = 0x7FFF_FFFFu32.to_le_bytes();
        secs[12] = &oob_single;
        let blob3 = build_raw_tgrcmp01(FLAG_HAS_PINYIN, 0, 0, 0, [0; 3], secs);
        let len3 = blob3.len();
        let shared3: SharedBytes = Arc::new(blob3);
        assert!(CompanionAssets::from_compiled_slice(shared3.clone(), 0, len3, true).is_err());
        let unval3 = CompanionAssets::from_compiled_slice(shared3, 0, len3, false).unwrap();
        assert!(unval3.lookup_pinyin("tt", 10).is_empty());

        // 4. Valid abbr syntax but rec_idx >= pinyin_count -> validate=true rejects.
        let mut bad_idx_payload = Vec::new();
        write_varint(2, &mut bad_idx_payload);
        bad_idx_payload.extend_from_slice(b"tt");
        write_varint(1, &mut bad_idx_payload);
        write_le_u24(5, &mut bad_idx_payload);
        secs[12] = &abbr_blocks;
        secs[13] = &bad_idx_payload;
        let blob4 = build_raw_tgrcmp01(FLAG_HAS_PINYIN, 0, 0, 0, [0; 3], secs);
        let len4 = blob4.len();
        let shared4: SharedBytes = Arc::new(blob4);
        assert!(CompanionAssets::from_compiled_slice(shared4.clone(), 0, len4, true).is_err());
        let unval4 = CompanionAssets::from_compiled_slice(shared4, 0, len4, false).unwrap();
        assert!(unval4.lookup_pinyin("tt", 10).is_empty());
    }

    #[test]
    fn crafted_tgrcmp01_huge_varint_lengths_never_panic() {
        // Huge varint lengths near usize::MAX in extra_valid_syls, abbr_payload, and quick_symbols.
        let mut huge_extra = Vec::new();
        write_varint(usize::MAX - 1, &mut huge_extra);
        huge_extra.extend_from_slice(b"ab");

        let mut huge_abbr = Vec::new();
        write_varint(usize::MAX, &mut huge_abbr);
        huge_abbr.extend_from_slice(b"ab");
        let abbr_blocks = 0u32.to_le_bytes();

        let mut huge_qs = Vec::new();
        write_varint(usize::MAX - 2, &mut huge_qs);
        huge_qs.extend_from_slice(b"/a");

        let mut secs: [&[u8]; COMP_SECTION_COUNT] = [&[]; COMP_SECTION_COUNT];
        secs[11] = &huge_extra;
        secs[12] = &abbr_blocks;
        secs[13] = &huge_abbr;
        secs[14] = &huge_qs;

        let blob = build_raw_tgrcmp01(
            FLAG_HAS_PINYIN | FLAG_HAS_QUICK_SYMBOLS,
            0,
            0,
            1,
            [0; 3],
            secs,
        );
        let len = blob.len();
        let shared: SharedBytes = Arc::new(blob);
        assert!(CompanionAssets::from_compiled_slice(shared.clone(), 0, len, true).is_err());
        let unval = CompanionAssets::from_compiled_slice(shared, 0, len, false).unwrap();
        assert!(unval.lookup_pinyin("qxzz", 10).is_empty());
        assert!(unval.lookup_symbols("/a", &[], 10).is_empty());

        // Also test huge suffix length in abbr_payload (local_idx == 1) and huge surface/label len in quick_symbols.
        let mut huge_abbr_suf = Vec::new();
        write_varint(2, &mut huge_abbr_suf);
        huge_abbr_suf.extend_from_slice(b"aa");
        write_varint(0, &mut huge_abbr_suf);
        huge_abbr_suf.push(1); // lcp = 1
        write_varint(usize::MAX - 1, &mut huge_abbr_suf);
        huge_abbr_suf.extend_from_slice(b"z");

        let mut huge_qs2 = Vec::new();
        write_varint(2, &mut huge_qs2);
        huge_qs2.extend_from_slice(b"/a");
        write_varint(usize::MAX, &mut huge_qs2);

        secs[13] = &huge_abbr_suf;
        secs[14] = &huge_qs2;
        let blob2 = build_raw_tgrcmp01(
            FLAG_HAS_PINYIN | FLAG_HAS_QUICK_SYMBOLS,
            0,
            0,
            1,
            [0; 3],
            secs,
        );
        let len2 = blob2.len();
        let shared2: SharedBytes = Arc::new(blob2);
        assert!(CompanionAssets::from_compiled_slice(shared2.clone(), 0, len2, true).is_err());
        let unval2 = CompanionAssets::from_compiled_slice(shared2, 0, len2, false).unwrap();
        assert!(unval2.lookup_pinyin("az", 10).is_empty());
        assert!(unval2.lookup_symbols("/a", &[], 10).is_empty());
    }

    #[test]
    fn mapped_vs_parsed_apostrophe_and_whitespace_parity() {
        let roots = concat!(
            "你\tjxy\tjx\t人[j]   尔[xy]\tnǐ\n",
            "好\tfz\tfz\t女[f] \u{000C} 子[z]\thǎo   hào\n",
            "饕\tdfaq\tdf\t号[d]  食[f]  珍[a]  骨[q]\ttāo\n",
            "餮\tgjeq\tgj\t夕[g] 匕[j] 食[e] 骨[q]\ttiè\n",
        );
        let pinyin = concat!(
            "ni\t你\t1000\tnǐ\n",
            "hao\t好\t900\thǎo\n",
            "nihao\t你好\t850\tnǐ   hǎo\n",
            "taotie\t饕餮\t800\ttāo  \u{000C}  tiè\n",
            "tao\t饕\t700\ttāo\n",
            "tie\t餮\t600\ttiè\n",
        );
        let (blob, _, _) = CompanionAssets::encode_from_strs(roots, "", pinyin).unwrap();
        let owned = CompanionAssets::from_strs(roots, "", pinyin);
        let shared: SharedBytes = Arc::new(blob);
        let len = (*shared).as_ref().len();
        let mapped = CompanionAssets::from_compiled_slice(shared, 0, len, true).unwrap();

        // Whitespace normalization parity
        for ch in ['你', '好', '饕', '餮'] {
            let a = mapped.root_info(ch).unwrap();
            let b = owned.root_info(ch).unwrap();
            assert_eq!((a.annotated_split, a.tone_pinyin), (b.annotated_split, b.tone_pinyin));
        }
        assert_eq!(owned.root_info('你').unwrap().annotated_split, "人[j] 尔[xy]");
        assert_eq!(owned.root_info('好').unwrap().tone_pinyin, "hǎo hào");

        // Apostrophe parity: trailing/leading apostrophe queries must still match abbreviations.
        for q in ["tt'", "nh'", "'nh", "'tt'", "ni'hao", "tao'tie", "tt", "nh"] {
            let a = mapped.lookup_pinyin(q, 10);
            let b = owned.lookup_pinyin(q, 10);
            assert_eq!(
                a.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                b.iter().map(|c| (&c.text, &c.pinyin, &c.tone_pinyin, c.weight, &c.tiger_hint)).collect::<Vec<_>>(),
                "apostrophe parity mismatch for {q:?}"
            );
        }
        assert_eq!(mapped.lookup_pinyin("tt'", 5)[0].text, "饕餮");
        assert_eq!(mapped.lookup_pinyin("nh'", 5)[0].text, "你好");
        assert_eq!(mapped.lookup_pinyin("'nh", 5)[0].text, "你好");
        assert_eq!(mapped.lookup_pinyin("ni'hao", 5)[0].text, "你好");
        assert_eq!(mapped.lookup_pinyin("taotie", 5)[0].tone_pinyin, "tāo tiè");
    }

    #[test]
    fn disk_overrides_parse_only_modified_tsv_and_detect_same_len_edits() {
        let dir = std::env::temp_dir().join(format!(
            "tiger_selective_override_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let roots = "你\tjxy\tjx\t人[j] 尔[xy]\tnǐ\n";
        let symbols = "/a\t甲\t测试甲\t1\n";
        let pinyin_v1 = "ni\t你\t100\tnǐ\n";
        let pinyin_v2 = "ni\t拟\t100\tnǐ\n"; // exact same byte length!
        assert_eq!(pinyin_v1.len(), pinyin_v2.len());

        let (blob, _, _) = CompanionAssets::encode_from_strs(roots, symbols, pinyin_v1).unwrap();
        let shared: SharedBytes = Arc::new(blob);
        let len = (*shared).as_ref().len();
        let embedded = CompanionAssets::from_compiled_slice(shared, 0, len, true).unwrap();

        fs::write(dir.join("tiger_roots.tsv"), roots).unwrap();
        fs::write(dir.join("quick_symbols.tsv"), symbols).unwrap();
        fs::write(dir.join("pinyin_lookup.tsv"), pinyin_v1).unwrap();

        // All 3 files identical -> zero overrides!
        let unchanged = CompanionAssets::with_disk_overrides(&dir, Some(embedded.clone()));
        assert_eq!(unchanged.override_mask, 0);
        assert!(unchanged.compiled_bytes().is_some());

        // Same-byte-length edit to ONLY pinyin_lookup.tsv -> only OV_PINYIN is overridden!
        fs::write(dir.join("pinyin_lookup.tsv"), pinyin_v2).unwrap();
        let partial = CompanionAssets::with_disk_overrides(&dir, Some(embedded));
        assert_eq!(partial.override_mask, OV_PINYIN);
        assert!(partial.compiled_bytes().is_none());
        // Roots & symbols queries stay on embedded zero-copy tables without initializing `parsed`.
        assert_eq!(partial.root_info('你').unwrap().full_code, "jxy");
        assert_eq!(partial.lookup_symbols("/a", &[], 4)[0].surface, "甲");
        assert!(partial.parsed.get().is_none());
        // Pinyin query picks up the same-byte-length disk edit!
        assert_eq!(partial.lookup_pinyin("ni", 5)[0].text, "拟");
        assert!(partial.parsed.get().is_some());

        fs::remove_dir_all(&dir).unwrap();
    }
}
