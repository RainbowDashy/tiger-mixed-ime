//! Compiled `.tigerdict` (`TGRDCT01` v2, little-endian) binary asset encoder and `mmap` reader:
//! 28-byte header (`b"TGRDCT01"`, `u32` version, `u64` payload len, `u64` FNV-1a64 checksum)
//! followed by serialized `TigerDict`, `EnglishLexicon`, and `ZhLm` tables.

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
const ENTRY_FLAG_EXPLICIT_SHORT: u8 = 0x01;
const ENTRY_FLAG_CRUISE_ONLY_PREFIX: u8 = 0x02;
const ENTRY_KNOWN_FLAGS: u8 = ENTRY_FLAG_EXPLICIT_SHORT | ENTRY_FLAG_CRUISE_ONLY_PREFIX;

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
    bytes.iter().fold(FNV1A_OFFSET_BASIS, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV1A_PRIME))
}

pub fn write_compiled(
    path: &Path,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
) -> Result<CompiledStats, String> {
    let mut w = BinWriter(Vec::with_capacity(256 * 1024));
    encode_dict(&mut w, dict)?;
    encode_lexicon(&mut w, lexicon)?;
    encode_lm(&mut w, lm)?;

    let payload = w.0;
    let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&fnv1a64(&payload).to_le_bytes());
    out.extend_from_slice(&payload);

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating parent directory {}: {e}", parent.display()))?;
    }
    fs::write(path, &out).map_err(|e| format!("Failed writing compiled dict {}: {e}", path.display()))?;

    Ok(CompiledStats {
        file_bytes: out.len(),
        tiger_chars: dict.char_count,
        en_words: lexicon.word_count(),
        zh_bigrams: lm.bigram_count,
        zh_trigrams: lm.trigram_count,
        zh_phrases: lm.phrase_count,
    })
}

pub fn load_compiled(path: &Path) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    load_compiled_from_bytes(MmapBytes::open_mmap(path)?.as_slice())
}

pub fn load_compiled_from_bytes(bytes: &[u8]) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
    if bytes.len() < HEADER_SIZE {
        return Err(format!("Truncated TGRDCT01 header: expected at least {HEADER_SIZE} bytes, got {}", bytes.len()));
    }
    if &bytes[0..8] != MAGIC {
        return Err("Invalid TGRDCT01 magic header".to_string());
    }
    let mut hdr = BinReader { data: &bytes[8..HEADER_SIZE], pos: 0 };
    let version = hdr.u32()?;
    if version != VERSION {
        return Err(format!("Unsupported TGRDCT01 version: {version}"));
    }
    let (payload_len, expected_checksum) = (hdr.u64()?, hdr.u64()?);
    let expected_total = usize::try_from(payload_len)
        .ok()
        .and_then(|len| HEADER_SIZE.checked_add(len))
        .ok_or_else(|| "TGRDCT01 payload length overflow".to_string())?;
    if bytes.len() != expected_total {
        return Err(format!("TGRDCT01 length mismatch: header declares {expected_total} bytes, actual {}", bytes.len()));
    }

    let payload = &bytes[HEADER_SIZE..];
    let actual_checksum = fnv1a64(payload);
    if actual_checksum != expected_checksum {
        return Err(format!("TGRDCT01 FNV-1a checksum mismatch: expected 0x{expected_checksum:016x}, got 0x{actual_checksum:016x}"));
    }

    let mut r = BinReader { data: payload, pos: 0 };
    let out = (decode_dict(&mut r)?, decode_lexicon(&mut r)?, decode_lm(&mut r)?);
    if r.remaining() != 0 {
        return Err(format!("Unexpected trailing bytes in TGRDCT01 payload: {} bytes remaining", r.remaining()));
    }
    Ok(out)
}

struct BinWriter(Vec<u8>);

impl BinWriter {
    fn u8(&mut self, v: u8) { self.0.push(v); }
    fn bool(&mut self, v: bool) { self.0.push(u8::from(v)); }
    fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn u64(&mut self, v: u64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn f64(&mut self, v: f64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn char(&mut self, c: char) { self.u32(c as u32); }

    fn len(&mut self, len: usize, label: &str) -> Result<(), String> {
        self.u32(u32::try_from(len).map_err(|_| format!("{label} exceeds u32::MAX ({len})"))?);
        Ok(())
    }

    fn str(&mut self, s: &str) -> Result<(), String> {
        self.len(s.len(), "string length")?;
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }

    fn opt_str(&mut self, opt: Option<&str>) -> Result<(), String> {
        match opt {
            Some(s) => { self.u8(1); self.str(s) }
            None => { self.u8(0); Ok(()) }
        }
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn remaining(&self) -> usize { self.data.len().saturating_sub(self.pos) }

    fn exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "TGRDCT01 cursor overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!("Unexpected EOF in TGRDCT01 payload at offset {} (needed {n} bytes, {} remaining)", self.pos, self.remaining()));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.exact(N)?.try_into().map_err(|_| "slice len mismatch".to_string())
    }

    fn u8(&mut self) -> Result<u8, String> { Ok(self.exact(1)?[0]) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.array::<4>()?)) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.array::<8>()?)) }
    fn f64(&mut self) -> Result<f64, String> { Ok(f64::from_le_bytes(self.array::<8>()?)) }

    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("Invalid boolean tag in TGRDCT01: {other}")),
        }
    }

    fn usize_u64(&mut self, label: &str) -> Result<usize, String> {
        usize::try_from(self.u64()?).map_err(|_| format!("{label} exceeds usize::MAX"))
    }

    fn char(&mut self) -> Result<char, String> {
        let cp = self.u32()?;
        char::from_u32(cp).ok_or_else(|| format!("Invalid Unicode scalar value in TGRDCT01: 0x{cp:x}"))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        std::str::from_utf8(self.exact(len)?).map(str::to_string).map_err(|e| format!("Invalid UTF-8 string in TGRDCT01: {e}"))
    }

    fn opt_string(&mut self) -> Result<Option<String>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.string()?)),
            other => Err(format!("Invalid Option tag in TGRDCT01: {other}")),
        }
    }

    fn checked_count(&mut self, min_elem_bytes: usize, label: &str) -> Result<usize, String> {
        let count = self.u32()? as usize;
        if count > self.remaining() / min_elem_bytes.max(1) {
            return Err(format!("TGRDCT01 {label} count {count} exceeds remaining payload ({} bytes)", self.remaining()));
        }
        Ok(count)
    }
}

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
        SpanKind::EngCap => 9,
        SpanKind::EngVerbatim => 10,
        SpanKind::PinyinLookup => 11,
        SpanKind::QuickSymbol => 12,
        SpanKind::CustomPhrase => 13,
        SpanKind::IncompleteTail => 14,
    }
}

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
        9 => Ok(SpanKind::EngCap),
        10 => Ok(SpanKind::EngVerbatim),
        11 => Ok(SpanKind::PinyinLookup),
        12 => Ok(SpanKind::QuickSymbol),
        13 => Ok(SpanKind::CustomPhrase),
        14 => Ok(SpanKind::IncompleteTail),
        other => Err(format!("Invalid SpanKind tag in TGRDCT01: {other}")),
    }
}

fn encode_dict(w: &mut BinWriter, dict: &TigerDict) -> Result<(), String> {
    w.f64(dict.total_char_weight);
    w.u64(dict.char_count as u64);
    w.u64(dict.code_entries as u64);

    let mut meta_items: Vec<(char, &CharMeta)> = dict.char_meta.iter().map(|(&c, m)| (c, m)).collect();
    meta_items.sort_unstable_by_key(|(c, _)| *c);
    w.len(meta_items.len(), "char_meta count")?;
    for (ch, meta) in meta_items {
        w.char(ch);
        w.u64(meta.max_weight);
        w.bool(meta.is_one_jian);
        w.opt_str(meta.one_jian_code.as_deref())?;
        w.opt_str(meta.stem2.as_deref())?;
    }

    let mut code_buckets: Vec<(&String, &Vec<DictEntry>)> = dict.by_code.iter().collect();
    code_buckets.sort_unstable_by_key(|(a, _)| *a);
    w.len(code_buckets.len(), "by_code count")?;
    for (code, entries) in code_buckets {
        w.str(code)?;
        w.len(entries.len(), "code bucket entry count")?;
        for entry in entries {
            let flags = (if entry.is_explicit_short { ENTRY_FLAG_EXPLICIT_SHORT } else { 0 })
                | (if entry.cruise_only_prefix { ENTRY_FLAG_CRUISE_ONLY_PREFIX } else { 0 });
            w.char(entry.ch);
            w.u8(encode_span_kind(entry.kind));
            w.u8(flags);
            w.u64(entry.weight);
            w.u64(entry.file_order as u64);
        }
    }

    let mut prefixes: Vec<(&String, &PrefixCompletion)> = dict.prefix_map.iter().collect();
    prefixes.sort_unstable_by_key(|(a, _)| *a);
    w.len(prefixes.len(), "prefix_map count")?;
    for (prefix, comp) in prefixes {
        w.str(prefix)?;
        w.char(comp.ch);
        w.u64(comp.weight);
    }
    Ok(())
}

fn decode_dict(r: &mut BinReader<'_>) -> Result<TigerDict, String> {
    let total_char_weight = r.f64()?;
    let (char_count, code_entries) = (r.usize_u64("char_count")?, r.usize_u64("code_entries")?);

    let meta_len = r.checked_count(15, "char_meta")?;
    let mut char_meta = HashMap::with_capacity(meta_len);
    for _ in 0..meta_len {
        char_meta.insert(r.char()?, CharMeta {
            max_weight: r.u64()?, is_one_jian: r.bool()?,
            one_jian_code: r.opt_string()?, stem2: r.opt_string()?,
        });
    }

    let bucket_len = r.checked_count(8, "by_code")?;
    let mut by_code = HashMap::with_capacity(bucket_len);
    for _ in 0..bucket_len {
        let code = r.string()?;
        let entry_len = r.checked_count(22, "code bucket entries")?;
        let mut entries = Vec::with_capacity(entry_len);
        for _ in 0..entry_len {
            let (ch, kind, flags) = (r.char()?, decode_span_kind(r.u8()?)?, r.u8()?);
            if (flags & !ENTRY_KNOWN_FLAGS) != 0 {
                return Err(format!("Invalid DictEntry flags in TGRDCT01: 0x{flags:02x}"));
            }
            entries.push(DictEntry {
                ch, kind,
                is_explicit_short: (flags & ENTRY_FLAG_EXPLICIT_SHORT) != 0,
                cruise_only_prefix: (flags & ENTRY_FLAG_CRUISE_ONLY_PREFIX) != 0,
                weight: r.u64()?, file_order: r.usize_u64("file_order")?,
            });
        }
        by_code.insert(code, entries);
    }

    let prefix_len = r.checked_count(16, "prefix_map")?;
    let mut prefix_map = HashMap::with_capacity(prefix_len);
    for _ in 0..prefix_len {
        prefix_map.insert(r.string()?, PrefixCompletion { ch: r.char()?, weight: r.u64()? });
    }

    Ok(TigerDict::from_compiled_parts(by_code, char_meta, prefix_map, total_char_weight, char_count, code_entries))
}

fn encode_lexicon(w: &mut BinWriter, lexicon: &EnglishLexicon) -> Result<(), String> {
    w.len(lexicon.entries.len(), "en_lexicon entry count")?;
    for entry in &lexicon.entries {
        w.str(&entry.lower)?;
        w.str(&entry.surface)?;
        w.f64(entry.log_prob);
        w.bool(entry.is_tech);
    }
    Ok(())
}

fn decode_lexicon(r: &mut BinReader<'_>) -> Result<EnglishLexicon, String> {
    let count = r.checked_count(17, "en_lexicon")?;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        entries.push(EnEntry { lower: r.string()?, surface: r.string()?, log_prob: r.f64()?, is_tech: r.bool()? });
    }
    Ok(EnglishLexicon::from_entries(entries))
}

fn encode_char_f64_map(w: &mut BinWriter, map: &HashMap<char, f64>, label: &str) -> Result<(), String> {
    let mut items: Vec<(char, f64)> = map.iter().map(|(&c, &v)| (c, v)).collect();
    items.sort_unstable_by_key(|(c, _)| *c);
    w.len(items.len(), label)?;
    for (c, v) in items {
        w.char(c);
        w.f64(v);
    }
    Ok(())
}

fn decode_char_f64_map(r: &mut BinReader<'_>) -> Result<HashMap<char, f64>, String> {
    let count = r.checked_count(12, "char_f64_map")?;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        map.insert(r.char()?, r.f64()?);
    }
    Ok(map)
}

fn encode_lm(w: &mut BinWriter, lm: &ZhLm) -> Result<(), String> {
    w.u64(lm.phrase_count as u64);
    w.bool(lm.has_kn_meta());

    let mut char_meta: Vec<(char, CharLmMeta)> = lm.char_meta_map().iter().map(|(&c, &m)| (c, m)).collect();
    char_meta.sort_unstable_by_key(|(c, _)| *c);
    w.len(char_meta.len(), "zh_char_meta count")?;
    for (c, m) in char_meta {
        w.char(c);
        for v in [m.ln_true_u, m.ln_kn_u, m.ln_bow1, m.ln_bos_bi, m.ln_eos] {
            w.f64(v);
        }
    }

    let mut bigrams: Vec<((char, char), f64)> = lm.bigrams().iter().map(|(&k, &v)| (k, v)).collect();
    bigrams.sort_unstable_by_key(|(k, _)| *k);
    w.len(bigrams.len(), "zh_bigrams count")?;
    for ((c1, c2), v) in bigrams {
        w.char(c1);
        w.char(c2);
        w.f64(v);
    }

    let mut trigrams: Vec<((char, char, char), f64)> = lm.trigrams().iter().map(|(&k, &v)| (k, v)).collect();
    trigrams.sort_unstable_by_key(|(k, _)| *k);
    w.len(trigrams.len(), "zh_trigrams count")?;
    for ((c1, c2, c3), v) in trigrams {
        for c in [c1, c2, c3] {
            w.char(c);
        }
        w.f64(v);
    }

    let mut words: Vec<([char; 5], f64)> = lm.words_short().iter().map(|(&k, &v)| (k, v)).collect();
    words.sort_unstable_by_key(|(k, _)| *k);
    w.len(words.len(), "zh_words_short count")?;
    for (key, v) in words {
        let len = key.iter().take_while(|&&c| c != '\0').count();
        w.u8(len as u8);
        for &c in &key[..len] {
            w.char(c);
        }
        w.f64(v);
    }

    encode_char_f64_map(w, lm.x_left(), "zh_x_left count")?;
    encode_char_f64_map(w, lm.x_right(), "zh_x_right count")
}

fn decode_lm(r: &mut BinReader<'_>) -> Result<ZhLm, String> {
    let (phrase_count, has_kn_meta) = (r.usize_u64("phrase_count")?, r.bool()?);

    let char_meta_len = r.checked_count(44, "zh_char_meta")?;
    let mut char_meta = HashMap::with_capacity(char_meta_len);
    for _ in 0..char_meta_len {
        char_meta.insert(r.char()?, CharLmMeta {
            ln_true_u: r.f64()?, ln_kn_u: r.f64()?, ln_bow1: r.f64()?,
            ln_bos_bi: r.f64()?, ln_eos: r.f64()?,
        });
    }

    let bigram_len = r.checked_count(16, "zh_bigrams")?;
    let mut bigrams = HashMap::with_capacity(bigram_len);
    for _ in 0..bigram_len {
        bigrams.insert((r.char()?, r.char()?), r.f64()?);
    }

    let trigram_len = r.checked_count(20, "zh_trigrams")?;
    let mut trigrams = HashMap::with_capacity(trigram_len);
    for _ in 0..trigram_len {
        trigrams.insert((r.char()?, r.char()?, r.char()?), r.f64()?);
    }

    let words_len = r.checked_count(9, "zh_words_short")?;
    let mut words_short = HashMap::with_capacity(words_len);
    for _ in 0..words_len {
        let klen = r.u8()? as usize;
        if klen > 5 {
            return Err(format!("Invalid words_short key length in TGRDCT01: {klen}"));
        }
        let mut key = ['\0'; 5];
        for slot in key.iter_mut().take(klen) {
            *slot = r.char()?;
        }
        words_short.insert(key, r.f64()?);
    }

    Ok(ZhLm::from_compiled_parts(
        char_meta, has_kn_meta, bigrams, trigrams, words_short,
        decode_char_f64_map(r)?, decode_char_f64_map(r)?, phrase_count,
    ))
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
        let xy = cd2.by_code.get("xy").unwrap();
        assert!(!xy.iter().find(|e| e.ch == ch_3500).unwrap().cruise_only_prefix);
        assert!(xy.iter().find(|e| e.ch == ch_3501).unwrap().cruise_only_prefix);
        assert_eq!(cd2.lookup_char_info(ch_3501, false).unwrap().codes.len(), 1);
        assert!(cd2.lookup_char_info(ch_3501, true).unwrap().codes.iter().any(|b| b.code == "xy"));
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

        // Corrupt count with re-signed FNV-1a checksum must fail cleanly without OOM panic.
        let mut oom_payload = valid[HEADER_SIZE..].to_vec();
        oom_payload[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut oom_file = Vec::with_capacity(HEADER_SIZE + oom_payload.len());
        oom_file.extend_from_slice(MAGIC);
        oom_file.extend_from_slice(&VERSION.to_le_bytes());
        oom_file.extend_from_slice(&(oom_payload.len() as u64).to_le_bytes());
        oom_file.extend_from_slice(&fnv1a64(&oom_payload).to_le_bytes());
        oom_file.extend_from_slice(&oom_payload);
        assert!(load_compiled_from_bytes(&oom_file).err().unwrap().contains("exceeds remaining payload"));
    }
}
